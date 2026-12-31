"""Data larger than memory: runs a pipeline part by part, with the same result as on everything at once.

    prog["terrain"].by_tiles(heights, 30.0, *sun, slope, light)      # memory-mapped arrays (np.memmap, np.load(..., mmap_mode="r")), or
    with Raster("dem.tif") as z, Raster.create("tri.tif", like=z) as out: prog["tri_map"].by_tiles(z, out)          # GeoTIFF files (needs GDAL for Python)

It also works for a GpuPipeline, when the data doesn't fit in the GPU's memory. Inputs and outputs can be anything with a shape and a dtype that gives and takes
NumPy arrays for a[y0:y1, x0:x1].

Nova finds out by itself how far the results look (reach): the parts overlap by that much. A size can only be cut when every step looks at a fixed distance along it.
Outputs of += / max= / min=, such as statistics by zone, are put together from the parts."""
import concurrent.futures, itertools, os
import nova
from nova import ArrT

class Reach:
    """For every size of a pipeline: halo[size] = (cells needed before, cells needed after), or why[size] = the reason why it can't be cut."""
    def __init__(self, P):
        self.P, self.why = P, {}; need = {n: {} for n in P.arr}; adds = {}
        for t in P.arr.values(): self.once(t.dims)
        for n in reversed(P.order):
            inst, ivs, e = P.funcs[n]
            if n in P.scatter:
                run = {v: inst.d(d) for v, d in inst.k.ivs.items()}; adds[n] = set(run.values()); exprs = [e, *P.scatter[n][1]]
                for d in P.arr[n].dims: self.block(d, f"'{n}' is added to at calculated places")
                if any(n in P.funcs[m][0].reads for m in P.order):
                    for d in run.values(): self.block(d, f"'{n}' is only complete after all of it, and a later step reads '{n}'")
            else: run = dict(zip(ivs, P.arr[n].dims)); exprs = [e]
            self.once(run.values()); self.found = []; self.inst, self.run = inst, run
            for x in exprs: self.value(x, {})
            for m, d, lo, hi in self.found:
                a, b = need[n].get(d, (0, 0)); c, f = need[m].get(d, (0, 0)); need[m][d] = min(c, a + lo), max(f, b + hi)
        far = {d: (-min((r[d][0] for r in need.values() if d in r), default=0), max((r[d][1] for r in need.values() if d in r), default=0)) for d in P.dims}
        for n, ds in adds.items():
            for d in ds:
                if d in far and far[d] != (0, 0): self.block(d, f"'{n}' adds up values that look at their neighbours, and cells where parts overlap would count twice")
        self.adds, self.halo = adds, {d: r for d, r in far.items() if d not in self.why}
    def block(self, d, reason):
        if isinstance(d, str): self.why.setdefault(d, reason)
    def once(self, dims):
        dims = [d for d in dims if isinstance(d, str)]
        for d in dims:
            if dims.count(d) > 1: self.block(d, "one array or step uses this size twice")

    def value(self, e, sums):
        """Visit an expression. sums: the variables of the sums around it, with their range (or None when it depends on a size)."""
        k = self.inst.k
        if e.op == "var":
            if e.val in self.run: self.block(self.run[e.val], f"kernel '{k.fn.name}' calculates with the position '{e.val}'")
            elif e.val in k.locals: self.value(k.locals[e.val], {})
            elif e.val in k.dims and e.val not in sums: self.block(self.inst.d(e.val), f"kernel '{k.fn.name}' calculates with the size '{e.val}'")
        elif e.op in nova.REDUCE.values():
            n, lo, hi = e.val; hi = self.inst.d(hi); self.block(hi, f"kernel '{k.fn.name}' goes over all of it for one result")
            self.value(e.a[0], {**sums, n: (lo, hi - 1) if isinstance(hi, int) else None})
        elif e.op == "read":
            if k.arrays[e.val[0]].mut: return           # another result of this kernel at the same position; it is visited by itself
            a = self.inst.arr[e.val[0]]
            for x, d in zip(e.a, self.P.arr[a].dims):
                r = self.offset(x, sums)
                if r and r[0] is not None and self.run[r[0]] == d: self.found.append((a, d, r[1], r[2]))
                else: self.block(d, f"kernel '{k.fn.name}' reads '{a}' at a place that is not a fixed distance away"); self.value(x, sums)
        else:
            for x in e.a: self.value(x, sums)
    def offset(self, x, sums):
        """(position variable or None, lowest and highest distance from it), or None"""
        if x.op == "lit": return None, x.val, x.val
        if x.op == "var":
            if x.val in sums: return sums[x.val] and (None, *sums[x.val])
            if x.val in self.run: return x.val, 0, 0
            return self.offset(self.inst.k.locals[x.val], {}) if x.val in self.inst.k.locals else None
        if x.op == "neg": r = self.offset(x.a[0], sums); return r and r[0] is None and (None, -r[2], -r[1]) or None
        if x.op == "bin" and x.val in "+-":
            a, b = (self.offset(y, sums) for y in x.a)
            if not a or not b or (b[0] is not None and (a[0] is not None or x.val == "-")): return None
            return (a[0] or b[0], a[1] + b[1], a[2] + b[2]) if x.val == "+" else (a[0], a[1] - b[2], a[2] - b[1])

def reach(P): return Reach(P)

def item(t): return nova.ctypes.sizeof(nova.CT[t.elem])
def parts(P, far, dims, memory, tile=None):
    """How to cut: {size: length of a part}. The first sizes are cut first, so that parts of a raster are whole rows if possible (files are read fastest that way)."""
    if tile is not None:
        for d, n in tile.items():
            if d not in dims: raise ValueError(f"'{d}' is not a size of {P.name}; it has: {', '.join(dims)}")
            if d not in far.halo and n < dims[d]: raise ValueError(f"{P.name} can't be cut along {d}: {far.why[d]}")
            if not isinstance(n, int) or n < 1: raise ValueError(f"the length of a part must be a whole number from 1, not {n!r}")
        return {d: min(n, dims[d]) for d, n in tile.items() if d in far.halo}
    cut = {d: dims[d] for d in P.dims if d in far.halo}
    def need(cut):          # every array, also the temporaries, which the GPU keeps in its memory
        total = 0
        for n, t in P.arr.items():
            size = item(t)
            for d in t.dims: size *= min(dims[d], cut[d] + sum(far.halo[d])) if d in cut else dims.get(d, d)
            total += size
        return total
    for least in (256, 1):                  # 256: the usual blocks of a GeoTIFF; smaller parts only if nothing else is left
        for d in cut:
            while need(cut) > memory and cut[d] > least: n = (cut[d] + 1)//2; cut[d] = max(least, n - n % 256 if n > 256 else n)
    if need(cut) > memory:
        why = "; ".join(f"{d} = {dims[d]} stays whole: {w}" for d, w in far.why.items() if d in dims)
        raise MemoryError(f"{P.name} needs {need(cut)/1e6:.0f} MB for its smallest part, but only {memory/1e6:.0f} MB may be used. {why}")
    return cut

def add_up(op, whole, part):
    """Put a part's result of += / max= / min= into the whole one, as nova_put_* does it: never NaN from max= and min=, and -0 below +0."""
    import numpy as np
    if op == "sum":
        if whole.dtype.kind != "i": whole += part; return
        s = whole.astype("i8") + part
        if ((s >= 2**31) | (s < -2**31)).any(): raise OverflowError("a count or a sum of whole numbers is too large for i32: add up f64 values instead")
        whole[...] = s; return
    take = part > whole if op == "rmax" else part < whole; zero = (part == whole) & (whole == 0); r = np.where(take, part, whole)
    if whole.dtype.kind == "f": r = np.where(zero, whole + part if op == "rmax" else -(-whole - part), r)
    whole[...] = r

def overlap(a, b):
    """Do two arguments share memory, or a part of one file?"""
    import mmap, numpy as np
    if a is b: return True
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.may_share_memory(a, b): return True
    f, g = (getattr(x, "path", None) or getattr(x, "filename", None) for x in (a, b))         # a Raster, or an np.memmap
    if not isinstance(f, (str, os.PathLike)) or not isinstance(g, (str, os.PathLike)) or not (os.path.exists(f) and os.path.exists(g) and os.path.samefile(f, g)): return False
    m, n = (getattr(x, "_mmap", None) for x in (a, b))
    if m is None or n is None: return True
    (p, q), (r, s) = ((x.offset, x.offset - x.offset % mmap.ALLOCATIONGRANULARITY + len(x._mmap)) for x in (a, b)); return p < s and r < q       # the bytes that each map covers

def by_tiles(f, args, memory=2**30, tile=None, log=None):
    """f: a nova.Compiled or a nova_gpu.GpuPipeline. memory: about how many bytes the parts may use together (three are alive at a time: one is read, one calculated, one written).
    tile: how to cut, such as {"H": 1024, "W": 1024}, instead of memory. log(done, all): called after each part."""
    import numpy as np
    P = f.P; far = reach(P); names = list(P.params); given = dict(zip(names, args)); dims = {}
    if len(args) != len(names): raise TypeError(f"{P.name} takes {len(names)} arguments")
    arrays = {n: t for n, t in P.params.items() if isinstance(t, ArrT)}
    for n, t in arrays.items():
        a = given[n]
        if not hasattr(a, "shape") or not hasattr(a, "dtype") or np.dtype(a.dtype) != nova.np_dtype(t.elem) or len(a.shape) != len(t.dims):
            raise TypeError(f"'{n}' must have a shape and a dtype matching {t}" + (f", not {a.dtype} {tuple(a.shape)}" if hasattr(a, "shape") and hasattr(a, "dtype") else ""))
        nova.fit_shape(dims, n, t, tuple(a.shape))
    outs = [n for n, t in arrays.items() if t.mut]
    for o in outs:
        for n in arrays:
            if n != o and overlap(given[o], given[n]): raise ValueError(f"output '{o}' overlaps '{n}': a part would read what another part has already written")
    cut = parts(P, far, dims, memory/3, tile); cut = {d: n for d, n in cut.items() if n < dims[d]}
    made = {P.alias.get(n, n): n for n in P.outs}; adds = {o: (P.scatter[made[o]][0], far.adds[made[o]]) for o in outs if made[o] in P.scatter}
    where = lambda t, at: tuple(slice(*at[d]) if d in at else slice(None) for d in t.dims)
    whole = {n: np.ascontiguousarray(given[n][where(t, {})]) for n, t in arrays.items() if not t.mut and not set(t.dims) & set(cut)}       # read once
    total = {o: None for o in adds}; todo = []
    for starts in itertools.product(*(range(0, dims[d], n) for d, n in cut.items())):
        core = {d: (s, min(s + cut[d], dims[d])) for d, s in zip(cut, starts)}
        todo.append((core, {d: (max(0, a - far.halo[d][0]), min(dims[d], b + far.halo[d][1])) for d, (a, b) in core.items()}))
    def read(at): return {n: whole[n] if n in whole else np.ascontiguousarray(given[n][where(t, at)]) for n, t in arrays.items() if not t.mut}
    def write(core, at, res):
        for o, r in res.items():
            t = arrays[o]; inside = tuple(slice(core[d][0] - at[d][0], core[d][1] - at[d][0]) if d in core else slice(None) for d in t.dims); given[o][where(t, core)] = r[inside]
    with concurrent.futures.ThreadPoolExecutor(1) as reader, concurrent.futures.ThreadPoolExecutor(1) as writer:
        after = reader.submit(read, todo[0][1]); writing = None
        try:
            for i, (core, at) in enumerate(todo):
                got = after.result(); after = reader.submit(read, todo[i+1][1]) if i + 1 < len(todo) else None
                res = {o: np.empty([at[d][1] - at[d][0] if d in at else dims.get(d, d) for d in arrays[o].dims], nova.np_dtype(arrays[o].elem)) for o in outs}
                f(*(got[n] if n in got else res[n] if n in res else given[n] for n in names)); del got
                for o, (op, over) in adds.items():
                    r = res.pop(o)
                    if any(core[d][0] for d in core if d not in over): continue        # this part repeats the same positions
                    if total[o] is None: total[o] = r
                    else: add_up(op, total[o], r)
                if writing: writing.result()
                writing = writer.submit(write, core, at, {o: r for o, r in res.items() if set(arrays[o].dims) & set(cut) or i == 0}); del res       # an output that isn't cut is the same in every part
                if log: log(i + 1, len(todo))
            writing.result()
        finally: reader.shutdown(cancel_futures=True); writer.shutdown()
    for o, r in total.items(): given[o][...] = r

class Raster:
    """One band of a file that GDAL can read, as an array for by_tiles: r[y0:y1, x0:x1] reads or writes that part only. GDAL for Python is needed (package python3-gdal)."""
    TYPES = {"uint8": "GDT_Byte", "int16": "GDT_Int16", "uint16": "GDT_UInt16", "int32": "GDT_Int32", "float32": "GDT_Float32", "float64": "GDT_Float64"}
    def __init__(self, path, band=1, write=False):
        gdal = self.gdal(); self.data = gdal.OpenEx(os.fspath(path), gdal.OF_RASTER | (gdal.OF_UPDATE if write else 0)); self.use(path, band)
    @staticmethod
    def gdal():
        try: from osgeo import gdal
        except ImportError: raise ImportError("reading and writing raster files needs GDAL for Python (on Debian or Ubuntu: sudo apt install python3-gdal)") from None
        gdal.UseExceptions(); return gdal
    def use(self, path, band):
        import numpy as np
        self.path, self.band = os.fspath(path), self.data.GetRasterBand(band); self.shape = self.data.RasterYSize, self.data.RasterXSize
        gdal = self.gdal(); names = {getattr(gdal, v): k for k, v in self.TYPES.items()}; kind = self.band.DataType
        if kind not in names: raise TypeError(f"{self.path} holds {gdal.GetDataTypeName(kind)} values, which Nova has no type for")
        self.dtype, self.nodata = np.dtype(names[kind]), self.band.GetNoDataValue()
    @classmethod
    def create(cls, path, like, dtype="float32", nodata=None):
        """A new GeoTIFF with the size, place and projection of another Raster."""
        import numpy as np
        gdal = cls.gdal(); r = cls.__new__(cls); H, W = like.shape
        if os.path.exists(path) and os.path.samefile(path, like.path): raise ValueError(f"{path} is the file that is being read")
        r.data = gdal.GetDriverByName("GTiff").Create(os.fspath(path), W, H, 1, getattr(gdal, cls.TYPES[np.dtype(dtype).name]), ["COMPRESS=DEFLATE", "TILED=YES", "NUM_THREADS=ALL_CPUS", "BIGTIFF=IF_SAFER"])
        if like.data.GetGeoTransform(can_return_null=True): r.data.SetGeoTransform(like.data.GetGeoTransform())
        r.data.SetProjection(like.data.GetProjection())
        if nodata is not None: r.data.GetRasterBand(1).SetNoDataValue(nodata)
        r.use(path, 1); return r
    def window(self, k):
        k = k if isinstance(k, tuple) else (k,); k = [slice(None)]*2 if k == (Ellipsis,) else [*k, *[slice(None)]*(2 - len(k))]
        if len(k) != 2 or not all(isinstance(s, slice) and s.step in (None, 1) for s in k): raise IndexError("a Raster takes two plain ranges, such as r[0:100, 50:80]")
        (y0, y1, _), (x0, x1, _) = (s.indices(n) for s, n in zip(k, self.shape)); return x0, y0, max(0, x1 - x0), max(0, y1 - y0)
    def __getitem__(self, k): return self.band.ReadAsArray(*self.window(k))
    def __setitem__(self, k, a):
        import numpy as np
        x, y, w, h = self.window(k); self.band.WriteArray(np.broadcast_to(np.asarray(a, self.dtype), (h, w)), x, y)
    def close(self): self.band = self.data = None          # GDAL writes what is left and closes the file
    def __enter__(self): return self
    def __exit__(self, *_): self.close()
