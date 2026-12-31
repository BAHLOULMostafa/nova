"""Run: python3 bench/cores.py [rounds=5] [relief] [nodata] [four]    How much of Nova's lead over GDAL is only the number of threads?
The same maps with exactly the same number of threads for every tool: 1, then 4, then 8, calculation only (the map is in memory, no files).
  relief: slope and hillshade.   nodata: the same, 8.6 % of the cells missing.   four: aspect, TRI, TPI and roughness.
The number is fixed by each tool's settings and by pinning the process to the same CPUs; no tool may choose another number.
gdaldem has no threads of its own, so with 4 or 8 threads the map is cut into 1, 2 or 4 strips per thread, and the threads run gdaldem on them (the fastest counts).
The strips are cut before the timing, and joining the results is not timed. Every tool makes new output arrays in each call.
Nova and Numba can also write into existing arrays: the rows "reusing arrays" show that, which GDAL and terrio can't do.
Each tool runs alone in its own process, the tools take turns, and every result is checked against NumPy in 64-bit. CORES_QUICK=1 uses 1024 x 1024 cells."""
import json, os, statistics, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench"]
from others import WORK, clock, small
from terrain import CELL, SUN, answer, hills
SIDE = 1024 if os.environ.get("CORES_QUICK") else 8192; ND = -9999.0; FOUR = ("aspect", "tri", "tpi", "roughness")
TOOLS = {"Nova": ("nova_", sys.executable), "Numba, one loop written by hand": ("numba_", small), "terrio 0.16.1": ("terrio_", small), "GDAL 3.8.4 (gdaldem)": ("gdal_", "/usr/bin/python3.12"),
         "reusing arrays: Nova": ("nova_:keep", sys.executable), "reusing arrays: Numba": ("numba_:keep", small)}          # the others can't write into existing arrays
def one_per_core():
    """the first logical CPU of each core (a core with two threads counts as two logical CPUs)"""
    return sorted({min(int(x) for x in open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(",")) for c in os.sched_getaffinity(0)})
if sys.argv[1:2] == ["worker"]: CPUS = {int(sys.argv[-2]): set(map(int, sys.argv[-1].split(",")))}
else: ALL, CORES = sorted(os.sched_getaffinity(0)), one_per_core(); CPUS = {1: {CORES[-2:][0]}, len(CORES): set(CORES), len(ALL): set(ALL)}          # on our laptop: 1, 4 and 8 threads
ENV = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
LABEL = {n: f"{n} thread{'s' if n > 1 else ''} on {min(n, len(CORES))} core{'s' if n > 1 else ''}" for n in CPUS} if sys.argv[1:2] != ["worker"] else {}
path = lambda n: f"{WORK}/cores_{n}{SIDE}.npy"

def prepare(tasks):
    import numpy as np
    import geo
    z = hills((SIDE, SIDE)); np.save(path("z_relief"), z)
    if "relief" in tasks: np.save(path("want_relief"), answer(z, False))
    if "four" in tasks:
        f = z.copy(); f[100:140, 100:140] = 800.0; np.save(path("z_four"), f); e = np.ones((SIDE, SIDE), "u2"); w = geo.terrain_answers(f, e, e)
        for t in FOUR: np.save(path("want_" + t), w[t])
    if "nodata" in tasks:
        r = np.random.default_rng(4); z[r.random(z.shape) < .02] = ND       # the holes of bench/files.py
        for _ in range(40 if SIDE >= 8192 else 4): y, x = r.integers(0, SIDE, 2); z[max(0, y - 150):y + 150, max(0, x - 200):x + 200] = ND
        np.save(path("z_nodata"), z); p = np.pad(z.astype("f8"), 1, mode="edge"); c = p[1:-1, 1:-1]; k = 1/(8*CELL)
        def n(j, i): v = p[1+j:1+j+SIDE, 1+i:1+i+SIDE]; return np.where(v == ND, c, v)
        gx = ((n(-1, -1) - n(-1, 1)) + 2*(n(0, -1) - n(0, 1)) + (n(1, -1) - n(1, 1)))*k; gy = ((n(1, -1) - n(-1, -1)) + 2*(n(1, 0) - n(-1, 0)) + (n(1, 1) - n(-1, 1)))*k; s = gx*gx + gy*gy
        np.save(path("want_nodata"), np.stack([np.where(c == ND, ND, 100*np.sqrt(s)), np.where(c == ND, 0, 1 + 254*np.maximum((SUN[2] + gx*SUN[0] + gy*SUN[1])/np.sqrt(1 + s), 0))]).astype("f4"))

def check(task, got):
    import numpy as np
    if task == "four":
        import geo
        want = {t: np.load(path("want_" + t)) for t in FOUR}; want["all four"] = want; d = geo.terrain_ok("all four", got, want); assert d <= geo.TOL["all four"], f"wrong result, off by {d}"; return
    d = np.abs(np.stack([np.asarray(a, "f4") for a in got]) - np.load(path("want_" + task), mmap_mode="r"))[:, 2:-2, 2:-2]; assert d[0].max() < .05 and d[1].max() < .55, f"wrong result, off by {d[0].max()} and {d[1].max()}"

NEW = not (sys.argv[1:2] == ["worker"] and sys.argv[2].endswith(":keep"))          # every tool makes new output arrays in each call, except in the rows "reusing arrays"
def new_outputs(fill, count, shape):
    """like GDAL and terrio: each call frees the last maps and makes new ones"""
    import numpy as np
    keep = []
    def go(): keep.clear(); keep.extend(np.empty(shape, "f4") for _ in range(count)); fill(keep)
    return go, lambda: list(keep)
# Each tool: {version: (run, get the maps)}. n: the number of CPUs it may use.
def nova_(task, z, n):
    import numpy as np, nova
    f = nova.load(ROOT + "/examples/" + ("geo" if task == "four" else "terrain") + ".nova")[{"relief": "relief", "nodata": "relief_nodata", "four": "all_maps"}[task]]
    o = np.zeros((4 if task == "four" else 2, *z.shape), "f4"); a = (z, *o) if task == "four" else (z, CELL, *SUN, *([ND] if task == "nodata" else []), *o)
    keep = f"{WORK}/cores_tuned_{task}_{n}_{SIDE}.json"          # tuned in the first round; the later rounds use the same version
    if os.path.exists(keep): p, th, fl, band, mm = json.load(open(keep)); f.set(p, th, tuple(fl), band, tuple(map(tuple, mm)))
    else: f.tune(*a, reps=3); f.set(f.plan, n, f.flags, f.band, f.mm); json.dump([sorted(f.plan), f.threads, f.flags, f.band, f.mm], open(keep, "w"))
    if NEW: fixed = a[:len(a) - len(o)]; return {f"kept: {sorted(f.plan)}, band {f.band}": new_outputs(lambda out: f(*fixed, *out), len(o), z.shape)}
    return {f"kept: {sorted(f.plan)}, band {f.band}": (lambda: f(*a), lambda: o)}

def numba_(task, z, n):
    import math, numba as nb, numpy as np
    F = np.float32; J = nb.njit(parallel=True, fastmath=True); I = nb.njit(inline="always", fastmath=True)
    if task == "four":
        import geo
        e = np.ones((4, 4), "u2"); g = geo.numba("terrain", (z, e, e)); next(g); (run, get), = next(g)["all four"].values()
        if NEW: run, get = new_outputs(lambda out: geo.numba.allfour(z, *out), 4, z.shape)
    else:
        o = np.zeros((2, *z.shape), "f4"); k, e, m, u = F(1/(8*CELL)), *map(F, SUN); T, ONE, HUN, L, ZERO, no = map(F, (2, 1, 100, 254, 0, ND))
        @I
        def cell(a0, a1, a2, b0, b2, c0, c1, c2, k, e, m, u):
            gx = ((a0-a2) + T*(b0-b2) + (c0-c2))*k; gy = ((c0-a0) + T*(c1-a1) + (c2-a2))*k; q = gx*gx + gy*gy; return HUN*np.sqrt(q), ONE + L*max((u + gx*e + gy*m)/np.sqrt(ONE + q), ZERO)
        @I
        def full(a0, a1, a2, b0, b1, b2, c0, c1, c2, k, e, m, u): return cell(a0, a1, a2, b0, b2, c0, c1, c2, k, e, m, u)
        @I
        def fix(v, c): return c if v == no else v
        @I
        def holes(a0, a1, a2, b0, b1, b2, c0, c1, c2, k, e, m, u):
            s, l = cell(fix(a0, b1), fix(a1, b1), fix(a2, b1), fix(b0, b1), fix(b2, b1), fix(c0, b1), fix(c1, b1), fix(c2, b1), k, e, m, u); return (no if b1 == no else s), (ZERO if b1 == no else l)
        one = holes if task == "nodata" else full
        @J
        def maps(z, so, lo, k, e, m, u):
            H, W = z.shape
            for y in nb.prange(H):
                a, b, c, s, l = z[max(y-1, 0)], z[y], z[min(y+1, H-1)], so[y], lo[y]; w = W-2
                a0, a1, a2, b0, b1, b2, c0, c1, c2, S, G = a[:w], a[1:w+1], a[2:w+2], b[:w], b[1:w+1], b[2:w+2], c[:w], c[1:w+1], c[2:w+2], s[1:w+1], l[1:w+1]
                for x in range(w): S[x], G[x] = one(a0[x], a1[x], a2[x], b0[x], b1[x], b2[x], c0[x], c1[x], c2[x], k, e, m, u)
                for x in (0, W-1): p, q = max(x-1, 0), min(x+1, W-1); s[x], l[x] = one(a[p], a[x], a[q], b[p], b[x], b[q], c[p], c[x], c[q], k, e, m, u)
        run, get = new_outputs(lambda out: maps(z, *out, k, e, m, u), 2, z.shape) if NEW else (lambda: maps(z, o[0], o[1], k, e, m, u), lambda: o)
    def with_threads(t):
        def go(): nb.set_num_threads(t); run()
        return go
    return {f"{t} threads": (with_threads(t), get) for t in (n,)}

def terrio_(task, z, n):
    import terrio as T
    d = T.Raster.from_array(z, transform=(0, CELL, 0, 0, 0, -CELL), crs="EPSG:32632", **(dict(nodata=ND) if task == "nodata" else {})); keep = {}
    runs = [("aspect", {}), ("TRI", dict(alg="Riley")), ("TPI", {}), ("roughness", {})] if task == "four" else [("slope", dict(percent=True, compute_edges=True)), ("hillshade", dict(azimuth=315, altitude=45, compute_edges=True))]
    def go():
        for m, kw in runs: keep[m] = T.dem(d, m, **kw)
    return {"one call per map": (go, lambda: [keep[m].read(1) for m, _ in runs])}

def gdal_(task, z, n):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from osgeo import gdal
    gdal.UseExceptions(); H, W = z.shape
    runs = [("aspect", {}), ("TRI", dict(alg="Riley")), ("TPI", {}), ("roughness", {})] if task == "four" else [("slope", dict(slopeFormat="percent", computeEdges=True)), ("hillshade", dict(azimuth=315, altitude=45, computeEdges=True))]
    def version(parts):
        strips = []
        for i in range(parts):
            y0, y1 = H*i//parts, H*(i+1)//parts; a, b = max(0, y0-1), min(H, y1+1); d = gdal.GetDriverByName("MEM").Create("", W, b-a, 1, gdal.GDT_Float32); d.SetGeoTransform((0, CELL, 0, -a*CELL, 0, -CELL))
            if task == "nodata": d.GetRasterBand(1).SetNoDataValue(ND)
            d.GetRasterBand(1).WriteArray(z[a:b]); strips.append((d, y0-a, y1-a))
        keep = {}; pool = ThreadPoolExecutor(min(parts, n))
        def one(i, m, kw): keep[i, m] = gdal.DEMProcessing("", strips[i][0], m, format="MEM", **kw)
        def go(): keep.clear(); [f.result() for f in [pool.submit(one, i, m, kw) for m, kw in runs for i in range(parts)]]
        return go, lambda: [np.concatenate([keep[i, m].ReadAsArray()[p:q] for i, (_, p, q) in enumerate(strips)]) for m, _ in runs]
    return {f"{p} strips" if p > 1 else "whole map": version(p) for p in ((1,) if n == 1 else (n, 2*n, 4*n))}

def worker(tool, task, n):
    import numpy as np
    os.sched_setaffinity(0, CPUS[n])          # before the tools start their threads
    z = np.load(path("z_" + task)); best = None
    for how, (run, get) in globals()[tool.split(":")[0]](task, z, n).items():
        run(); check(task, get()); t = [clock(run) for _ in range(2)]
        while sum(t) < .6: t.append(clock(run))
        best = min(best or (1e9, ""), (statistics.median(t)*1e3, how))
    print(json.dumps(best))

def main():
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 5); tasks = [t for t in ("relief", "nodata", "four") if t in sys.argv] or ["relief", "nodata", "four"]
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    prepare(tasks)
    for task in tasks:
        for n in CPUS:
            if os.path.exists(k := f"{WORK}/cores_tuned_{task}_{n}_{SIDE}.json"): os.remove(k)
        got = {}
        for r in range(rounds):
            for name, (fn, py) in list(TOOLS.items())[::-1 if r % 2 else 1]:
                for n in CPUS:
                    p = subprocess.run([py, "-W", "ignore", __file__, "worker", fn, task, str(n), ",".join(map(str, sorted(CPUS[n])))], capture_output=True, text=True, env={**os.environ, **{k: str(n) for k in ENV}})
                    if p.returncode: print(f"  {name}, {n} failed: {(p.stderr.strip().splitlines() or ['?'])[-1][:300]}", flush=True); continue
                    got.setdefault((name, n), []).append(json.loads(p.stdout.strip().splitlines()[-1]))
        print(f"\n{ {'relief': 'slope and hillshade', 'nodata': 'slope and hillshade, 8.6 % of the cells missing', 'four': 'aspect, TRI, TPI and roughness'}[task]}, {SIDE} x {SIDE} cells, calculation only")
        for n in CPUS:
            print("  " + LABEL[n]); base = statistics.median(x[0] for x in got["Nova", n])
            for (name, _), v in sorted(((k, v) for k, v in got.items() if k[1] == n), key=lambda q: statistics.median(x[0] for x in q[1])):
                m = statistics.median(x[0] for x in v); print(f"    {name:34s}{m:9.1f} ms  {m/base:6.2f}x Nova's time   (rounds {', '.join('%.1f' % x[0] for x in v)})  {v[-1][1]}")
        sys.stdout.flush()
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3], int(sys.argv[4])) if sys.argv[1:2] == ["worker"] else main()
