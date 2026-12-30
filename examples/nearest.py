"""Nearest-point distances between two point clouds with a grid (examples/points.nova, pipeline grid_distance).

    import nearest
    find = nearest.Nearest()                  # or Nearest(gpu=nova_gpu.Gpu()) for the GPU
    dist = find(p, r)                         # p: float32 (N, 3), r: float32 (M, 3) -> float32 (N,): distance from each point of p to the nearest point of r
    dist = find(p, r, max_dist=3.0)           # only up to 3 units: further points get infinity (as CloudCompare's "max distance" or SciPy's distance_upper_bound)

The answer is exact. The grid has square cells of size h (seen from above), and each point looks at the 3 x 3 cells around its own;
for deep clouds the cells are cubes and each point looks at 3 x 3 x 3 cells. Any point outside those cells is more than h away, so an answer of at most h is the true nearest point.
Points without such an answer (in empty areas) are calculated again with wider cells, then by comparing them with every point of r.
That last step is slow when many points are far from r, for example two flight lines that overlap only in part: then give max_dist,
and the cells only grow until they are max_dist wide, which keeps the answer exact.
NumPy only sorts the cell numbers; Nova fills the grid and searches it."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import nova

def order_of(cell, cells):
    """Indexes that sort the cell numbers. Two passes of NumPy's radix sort on 16 bits, which is much quicker than a general sort."""
    if cells <= 65536: return np.argsort(cell.astype(np.uint16), kind="stable")
    o = np.argsort((cell & 0xffff).astype(np.uint16), kind="stable")
    return o[np.argsort((cell[o] >> 16).astype(np.uint16), kind="stable")]

class Nearest:
    def __init__(self, gpu=None, per_cell=3.0, tune=True, sort=True):
        """per_cell: the average number of points of r in a cell. tune: try many versions on the first call and keep the fastest.
        sort: put the points of p in the order of the grid's cells before the search, so that neighbouring threads read the same cells."""
        prog = nova.load(os.path.join(HERE, "points.nova")); self.per_cell, self.tune, self.sort, self.tuned = per_cell, tune, sort, set()
        self.pairs = 4e9 if gpu is not None else 1e8         # how many pairs are quicker to compare one by one than to sort r again
        names = ("grid_distance", "grid_distance3", "cloud_distance")
        if gpu is None: self.grid, self.grid3, self.all = (prog[n] for n in names)
        else:
            import nova_gpu
            self.grid, self.grid3, self.all = (nova_gpu.GpuPipeline(gpu, prog[n].P) for n in names)

    def __call__(self, p, r, level=0, max_dist=None):
        p, r = np.ascontiguousarray(p, np.float32), np.ascontiguousarray(r, np.float32)
        if len(r) == 0 or (max_dist is not None and max_dist < 0): return np.full(len(p), np.inf, np.float32)
        if len(p) == 0: return np.zeros(0, np.float32)
        per_cell = self.per_cell*8**level           # each extra level has cells about 2.8 times as wide
        lo = np.array([min(r[:, a].min(), p[:, a].min()) for a in range(3)], np.float64)        # the grid covers both clouds (one column at a time is much quicker)
        size = np.array([max(r[:, a].max(), p[:, a].max()) for a in range(3)], np.float64) - lo
        w, d, t = (max(float(v), 1e-9) for v in size)
        # Square columns (seen from above) suit flat clouds such as airborne LiDAR, even on hilly ground; cubes suit thick ones.
        # A sample of r tells which: how far apart in height are the points of one column, compared with its width?
        deep = False
        if len(r) > 64:
            s = r[::max(1, len(r)//20000)]; hs = float(np.sqrt(w*d*per_cell/len(s))); n = int(w/hs) + 1
            c = ((s[:, 1] - np.float32(lo[1]))*np.float32(1/hs)).astype(np.int64)*n + ((s[:, 0] - np.float32(lo[0]))*np.float32(1/hs)).astype(np.int64)
            o = np.argsort(c.astype(np.uint16) if c.max() < 65536 else c, kind="stable"); c, z = c[o], s[o, 2]; first = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])        # 16-bit keys: NumPy's quick radix sort
            spread = np.maximum.reduceat(z, first) - np.minimum.reduceat(z, first); deep = float(np.median(spread)) > 3*hs
        if deep: h = float((w*d*t*per_cell/len(r))**(1/3)); h = max(h, w/2000, d/2000, t/2000, 1e-6)
        else: h = max(float(np.sqrt(w*d*per_cell/len(r))), w/4000, d/4000, 1e-6)
        if level == 0: self.h0 = h
        elif max_dist is not None: h = max(max_dist/0.995, self.h0)        # cells just wide enough for max_dist, at once for the points left after the first pass
        n = [int(v/h) + 1 for v in (w, d, t)]; gx, gy = n[0], n[1]; gz = n[2] if deep else 1
        def cells(q):
            c = [np.minimum(((q[:, a] - np.float32(lo[a]))*np.float32(1/h)).astype(np.int32), n[a] - 1) for a in range(3 if deep else 2)]
            return c[1]*gx + c[0] + (c[2]*(gx*gy) if deep else 0)
        cell = cells(r); order = order_of(cell, gx*gy*gz).astype(np.int32); count = np.bincount(cell, minlength=gx*gy*gz).astype(np.int32)
        start = (np.cumsum(count) - count).astype(np.int32); slots = np.arange(int(count.max()), dtype=np.int32)
        # Only points with a point of r in the cells around them need the search: the others (far from r, as where two flight lines don't overlap) go on at once
        occ = (count > 0).reshape(gz, gy, gx); pad = np.pad(occ, 1); near = np.zeros_like(occ)
        for a in (range(3) if deep else (1,)):
            for b in range(3):
                for c in range(3): near |= pad[a:a + gz, b:b + gy, c:c + gx]
        live = np.flatnonzero(near.ravel()[cells(p)]); dist = np.full(len(p), np.inf, np.float32)
        if self.sort and len(live):          # neighbouring threads then read the same cells. Blocks of 2^k cells per side are enough, and need only one pass of the radix sort
            k = 0
            while ((gx - 1 >> k) + 1)*((gy - 1 >> k) + 1)*((gz - 1 >> k) + 1) > 65536: k += 1
            bx, by = (gx - 1 >> k) + 1, (gy - 1 >> k) + 1; pl = p[live]
            c = [np.minimum(((pl[:, a] - np.float32(lo[a]))*np.float32(1/h)).astype(np.int32), n[a] - 1) >> k for a in range(3 if deep else 2)]
            key = c[1]*bx + c[0] + (c[2]*(bx*by) if deep else 0); live = live[np.argsort(key.astype(np.uint16), kind="stable")]
        if len(live):
            q = p[live]; got = np.empty(len(live), np.float32); x0, y0, z0, h32 = np.float32(lo[0]), np.float32(lo[1]), np.float32(lo[2]), np.float32(h)
            pipe, args = (self.grid3, (q, r, order, start, count, slots, x0, y0, z0, h32, gx, gy, gz, got)) if deep else (self.grid, (q, r, order, start, count, slots, x0, y0, h32, gx, gy, got))
            if self.tune and (deep, level) not in self.tuned and len(q) >= 10000: pipe.tune(*args); self.tuned.add((deep, level))
            pipe(*args); dist[live] = got
        # Not sure yet: an answer further than h may miss a nearer point outside the cells read. The margin of 0.5 % covers 32-bit rounding,
        # which may put a point lying on a cell border into the neighbouring cell (at most a few 1e-4 of a cell, with up to 4000 cells per side).
        far = np.flatnonzero(~(dist <= h*0.995))
        if level == 0: self.checked = len(far)
        if len(far) and max_dist is not None and h*0.995 >= max_dist: dist[far] = np.inf        # nothing within max_dist: every point that close was in the cells read
        elif len(far):
            if max_dist is not None or (level < 2 and len(far)*len(r) > self.pairs): rest = self(p[far], r, level + 1, max_dist)       # again with wider cells, unless comparing with every point is quick
            else:
                rest = np.empty(len(far), np.float32)
                for i in range(0, len(far), 65536):            # compare with every point of r, in parts so that the GPU's memory is enough
                    part = far[i:i + 65536]; got = np.empty(len(part), np.float32); self.all(np.ascontiguousarray(p[part]), r, got); rest[i:i + len(part)] = got
            dist[far] = rest
        if max_dist is not None and level == 0: dist[dist > max_dist] = np.inf
        return dist

if __name__ == "__main__":
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0); p, r = (rng.random((20000, 3))*[100, 100, 10]).astype("f4"), (rng.random((30000, 3))*[100, 100, 10]).astype("f4")
    d = Nearest()(p, r); print("largest difference from SciPy:", float(np.abs(d - cKDTree(r).query(p)[0]).max()))
