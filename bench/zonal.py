"""Run: python3 bench/zonal.py [rounds=2] [task names] [engines=a,b]    Statistics by zone and histograms on real rasters (bench/realraster.py makes them):
the 8192 x 8192 cells (10 m) of Sentinel-2 tile 32TLR in the Alps, with Copernicus elevation and ESA WorldCover land cover on the same grid.
Tasks:
  zonal       for each land-cover class: number of cells, sum, smallest and largest elevation (examples/zonal.nova, zonal_stats)
  ndvi_zonal  the same for the vegetation index, calculated from the stored 16-bit red and near-infrared bands; cells without signal are left out (ndvi_by_zone)
  histogram   elevation in bins of 10 m from 0 to 5000 m (histogram)
Each tool runs alone in its own process, and every result is checked against NumPy in 64-bit first.
A time is one call from Python until the result is ready, with the rasters already in memory (on the GPU for GPU tools).
terrio's zonal statistics take polygons: the land-cover raster is turned into polygons with terrio's polygonize and merged into one shape per class
by its dissolve, before timing (not timed). GDAL 3.8 has no zonal statistics and terrio no histogram.
ZONAL_QUICK=1 uses a 1024 x 1024 corner, to check every tool quickly."""
import json, os, statistics, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench"]
from others import WORK, clock, small
DATA = os.environ.get("ZONAL_DATA", WORK + "/s2/alps8192.npz"); QUICK = bool(os.environ.get("ZONAL_QUICK"))
Z, LO, WIDTH, B = 101, 0.0, 10.0, 500; ND = -9999.0
TASKS = ["zonal", "ndvi_zonal", "histogram"]
ENGINES = [("nova_cpu", sys.executable), ("nova_gpu", sys.executable), ("numpy", small), ("scipy", small), ("numba", small), ("cupy", small), ("xrspatial_cpu", small), ("xrspatial_gpu", small), ("gdal", "/usr/bin/python3.12"), ("terrio", small)]
CAP = os.environ.get("ZONAL_CAP", "14G")

def load(keys):
    import numpy as np
    f = np.load(DATA); return {k: (np.ascontiguousarray(f[k][:1024, :1024]) if QUICK else f[k]) for k in keys}
NEED = {"zonal": ("zone", "z"), "ndvi_zonal": ("zone", "red", "nir"), "histogram": ("z",)}
def ndvi(xp, red, nir):
    r, q = red.astype(xp.float32), nir.astype(xp.float32); s = r + q
    with (xp.errstate(all="ignore") if xp.__name__ == "numpy" else _nothing()): return xp.where(s > 0, (q - r)/s, xp.float32(ND))
class _nothing:
    def __enter__(self): pass
    def __exit__(self, *a): pass
def answer(task, D):
    """count, sum (64-bit), smallest and largest value of each zone; or the histogram"""
    import numpy as np
    if task == "histogram":
        z = D["z"].astype("f8"); b = np.floor((z - LO)/WIDTH); ok = (b >= 0) & (b < B); return np.bincount(b[ok].astype(np.int64), minlength=B)
    v = D["z"] if task == "zonal" else ndvi(np, D["red"], D["nir"]); ok = (v != ND) & ~np.isnan(v); zz = D["zone"][ok].astype(np.int64); v = v[ok]
    n = np.bincount(zz, minlength=Z); s = np.bincount(zz, v.astype("f8"), minlength=Z)
    lo = np.full(Z, np.inf, "f4"); np.minimum.at(lo, zz, v); hi = np.full(Z, -np.inf, "f4"); np.maximum.at(hi, zz, v); return n, s, lo, hi
def wrong(task, got, want):
    """the share of zones (or of cells, for the histogram) that are wrong. Counts, smallest and largest values must be exact; sums may be off by 1e-5 of their size,
    because xarray-spatial adds 32-bit values in 32 bits (about 3e-8 off here); the other tools add in 64 bits."""
    import numpy as np
    if task == "histogram": g = np.asarray(got, "i8"); return float(np.abs(g - want).sum()/2/max(1, want.sum()))
    n, s, lo, hi = (np.asarray(a) for a in got); wn, ws, wl, wh = want; some = wn > 0
    ok = (n == wn) & (~some | ((np.abs(s - ws) <= 1e-5*np.maximum(1, np.abs(ws))) & (lo == wl) & (hi == wh)))
    return float(np.mean(~ok))

# ---------------- engines: each yields its version, then {task: {name: (run and wait, get the result)}}
def nova_calls(D, task):
    import numpy as np
    if task == "histogram": c = np.zeros(B, "i4"); return "histogram", (D["z"], LO, WIDTH, c), lambda: c
    o = (np.zeros(Z, "i4"), np.zeros(Z, "f8"), np.zeros(Z, "f4"), np.zeros(Z, "f4"))
    if task == "zonal": return "zonal_stats", (D["zone"], D["z"], ND, *o), lambda: o
    return "ndvi_by_zone", (D["red"], D["nir"], D["zone"], *o), lambda: o
def nova_cpu(D, task):
    import nova
    yield "Nova (CPU, C with OpenMP)"; name, args, get = nova_calls(D, task); f = nova.load(ROOT + "/examples/zonal.nova")[name]; f.tune(*args, reps=3)
    yield {task: {"Nova, CPU": (lambda: f(*args), get)}}
def nova_gpu(D, task):
    import nova, nova_gpu as NG
    yield "Nova (GPU)"; gpu = NG.Gpu(cublas=False); name, args, get = nova_calls(D, task); p = NG.GpuPipeline(gpu, nova.load(ROOT + "/examples/zonal.nova")[name].P); p.tune(*args)
    with p.bind(*args) as b:
        b.upload(); yield {task: {"Nova, GPU": (b.run, lambda: (b.download(), get())[1])}}
def numpy(D, task):
    import numpy as np
    yield f"NumPy {np.__version__} (bincount and ufunc.at)"; keep = {}
    def run(): keep["r"] = answer_np(np, D, task)
    yield {task: {"NumPy": (run, lambda: keep["r"])}}
def answer_np(xp, D, task):
    """the best plain array version: bincount for counts and sums, ufunc.at (NumPy) or scatter_min / scatter_max (CuPy) for the extremes"""
    if task == "histogram":
        b = xp.floor((D["z"] - xp.float32(LO))/xp.float32(WIDTH)); ok = (b >= 0) & (b < B); return xp.bincount(xp.where(ok, b, B).astype(xp.int32).ravel(), minlength=B + 1)[:B]
    v = D["z"] if task == "zonal" else ndvi(xp, D["red"], D["nir"]); ok = (v != xp.float32(ND)) & ~xp.isnan(v)
    zz = xp.where(ok, D["zone"].astype(xp.int32), Z).ravel(); v = v.ravel()
    n = xp.bincount(zz, minlength=Z + 1)[:Z]; s = xp.bincount(zz, v.astype(xp.float64), minlength=Z + 1)[:Z]
    lo = xp.full(Z + 1, xp.inf, xp.float32); hi = xp.full(Z + 1, -xp.inf, xp.float32)
    if xp.__name__ == "numpy": xp.minimum.at(lo, zz, v); xp.maximum.at(hi, zz, v)
    else:
        import cupyx; cupyx.scatter_min(lo, zz, v); cupyx.scatter_max(hi, zz, v)
    return n, s, lo[:Z], hi[:Z]
def scipy(D, task):
    import numpy as np, scipy as S
    from scipy import ndimage as nd
    yield f"SciPy {S.__version__} (ndimage)"; keep = {}
    if task == "histogram":
        def run(): keep["r"] = nd.histogram(D["z"], LO, LO + B*WIDTH, B)
        yield {task: {"SciPy ndimage.histogram": (run, lambda: keep["r"])}}; return
    idx = np.arange(Z)
    def run():
        v = D["z"] if task == "zonal" else ndvi(np, D["red"], D["nir"]); lab = np.where((v != ND) & ~np.isnan(v), D["zone"].astype(np.int32), -1)
        n = nd.sum_labels(np.ones_like(lab, np.int32), lab, idx); s = nd.sum_labels(v.astype("f8"), lab, idx)
        keep["r"] = (n, s, np.where(n > 0, nd.minimum(v, lab, idx), np.inf), np.where(n > 0, nd.maximum(v, lab, idx), -np.inf))
    yield {task: {"SciPy ndimage sum_labels, minimum, maximum": (run, lambda: keep["r"])}}
def numba(D, task):
    import numpy as np, numba as nb
    yield f"Numba {nb.__version__}"; T = nb.config.NUMBA_NUM_THREADS
    @nb.njit(parallel=True, cache=True)
    def zonal(zone, v, T, nd, n, s, lo, hi):          # every thread has its own small tables, combined at the end
        H, W = v.shape; Z = n.shape[0]; tn = np.zeros((T, Z), np.int64); ts = np.zeros((T, Z)); tl = np.full((T, Z), np.inf, np.float32); th = np.full((T, Z), -np.inf, np.float32)
        for t in nb.prange(T):
            for y in range(t*H//T, (t + 1)*H//T):
                for x in range(W):
                    a = v[y, x]
                    if a != nd and a == a:
                        z = zone[y, x]; tn[t, z] += 1; ts[t, z] += a
                        if a < tl[t, z]: tl[t, z] = a
                        if a > th[t, z]: th[t, z] = a
        for z in range(Z):
            n[z] = tn[:, z].sum(); s[z] = ts[:, z].sum(); lo[z] = tl[:, z].min(); hi[z] = th[:, z].max()
    @nb.njit(parallel=True, cache=True)
    def ndvi_zonal(zone, red, nir, T, n, s, lo, hi):
        H, W = red.shape; Z = n.shape[0]; tn = np.zeros((T, Z), np.int64); ts = np.zeros((T, Z)); tl = np.full((T, Z), np.inf, np.float32); th = np.full((T, Z), -np.inf, np.float32)
        for t in nb.prange(T):
            for y in range(t*H//T, (t + 1)*H//T):
                for x in range(W):
                    r = np.float32(red[y, x]); q = np.float32(nir[y, x])
                    if r + q > 0:
                        a = (q - r)/(q + r); z = zone[y, x]; tn[t, z] += 1; ts[t, z] += a
                        if a < tl[t, z]: tl[t, z] = a
                        if a > th[t, z]: th[t, z] = a
        for z in range(Z):
            n[z] = tn[:, z].sum(); s[z] = ts[:, z].sum(); lo[z] = tl[:, z].min(); hi[z] = th[:, z].max()
    @nb.njit(parallel=True, cache=True)
    def hist(v, lo, width, T, out):
        H, W = v.shape; B = out.shape[0]; t_ = np.zeros((T, B), np.int64)
        for t in nb.prange(T):
            for y in range(t*H//T, (t + 1)*H//T):
                for x in range(W):
                    b = np.floor((v[y, x] - lo)/width)
                    if b >= 0 and b < B: t_[t, int(b)] += 1
        for b in range(B): out[b] = t_[:, b].sum()
    f = np.float32; o = (np.zeros(Z, np.int64), np.zeros(Z), np.zeros(Z, "f4"), np.zeros(Z, "f4")); h = np.zeros(B, np.int64)
    run = {"zonal": lambda: zonal(D["zone"], D["z"], T, f(ND), *o), "ndvi_zonal": lambda: ndvi_zonal(D["zone"], D["red"], D["nir"], T, *o),
           "histogram": lambda: hist(D["z"], f(LO), f(WIDTH), T, h)}[task]
    yield {task: {f"Numba, {T} threads with their own tables": (run, lambda: h if task == "histogram" else o)}}
def cupy(D, task):
    import cupy as cp
    yield f"CuPy {cp.__version__} (bincount, cupyx.scatter_min and scatter_max)"; G = {k: cp.asarray(v) for k, v in D.items()}; keep = {}; wait = cp.cuda.Device().synchronize
    def run(): keep["r"] = answer_np(cp, G, task); wait()
    get = lambda: cp.asnumpy(keep["r"]) if task == "histogram" else tuple(cp.asnumpy(a) for a in keep["r"])
    yield {task: {"CuPy": (run, get)}}
def xrspatial_cpu(D, task): yield from xrspatial(D, task, False)
def xrspatial_gpu(D, task): yield from xrspatial(D, task, True)
def xrspatial(D, task, gpu):
    import numpy as np, xarray as xr, xrspatial as X
    from xrspatial import zonal as ZS
    yield f"xarray-spatial {X.__version__}"; xp = __import__("cupy") if gpu else np; keep = {}; wait = (lambda: xp.cuda.Device().synchronize()) if gpu else (lambda: None)
    if task == "histogram": yield {}; return
    da = lambda a: xr.DataArray(xp.asarray(a), dims=("y", "x"))
    zones = da(D["zone"].astype("f4" if gpu else "i4")); G = {k: xp.asarray(v) for k, v in D.items()}
    def run():
        v = G["z"] if task == "zonal" else ndvi(xp, G["red"], G["nir"]); v = xp.where(xp.isnan(v), xp.float32(ND), v)
        keep["r"] = ZS.stats(zones, xr.DataArray(v, dims=("y", "x")), stats_funcs=["count", "sum", "min", "max"], nodata_values=ND); wait()
    def get():
        df = keep["r"]; df = df.to_pandas() if hasattr(df, "to_pandas") else df; n, s = np.zeros(Z, "i8"), np.zeros(Z); lo, hi = np.full(Z, np.inf, "f4"), np.full(Z, -np.inf, "f4")
        for _, r in df.iterrows():
            z = int(r["zone"]); n[z], s[z], lo[z], hi[z] = r["count"], r["sum"], r["min"], r["max"]
        return n, s, lo, hi
    yield {task: {f"xarray-spatial zonal.stats ({'CuPy' if gpu else 'NumPy'})": (run, get)}}
def gdal(D, task):
    from osgeo import gdal as G
    G.UseExceptions(); yield f"GDAL {G.__version__}"
    if task != "histogram": yield {}; return
    from osgeo import gdal_array; keep = {}
    def run():          # a new in-memory dataset on the same array each time (no copy), because GDAL keeps a band's histogram once calculated
        d = gdal_array.OpenArray(D["z"]); keep["r"] = d.GetRasterBand(1).GetHistogram(LO, LO + B*WIDTH, B, include_out_of_range=0, approx_ok=0)
    yield {task: {"GDAL GetHistogram (in-memory raster)": (run, lambda: keep["r"])}}

def terrio(D, task):
    import numpy as np, terrio as T
    yield f"terrio {T.__version__}"
    if task == "histogram": yield {}; return
    tr = (300000.0, 10.0, 0.0, 5094880.0, 0.0, -10.0); crs = "EPSG:32632"         # the grid of bench/realraster.py
    zones = T.dissolve(T.polygonize(T.Raster.from_array(D["zone"], tr, crs=crs), field="zone"), fields=["zone"]); keep = {}
    def stats(v): return T.zonal_stats(zones, T.Raster.from_array(v, tr, crs=crs, nodata=ND), stats=["count", "sum", "min", "max"])
    if task == "zonal":
        def run(): keep["r"] = stats(D["z"])
        who = "terrio zonal_stats (polygons of each class, made before)"
    else:
        def run(): keep["r"] = stats(ndvi(np, D["red"], D["nir"]))
        who = "NumPy NDVI, then terrio zonal_stats (polygons made before)"
    def get():
        c = keep["r"].columns(); n, s = np.zeros(Z, "i8"), np.zeros(Z); lo, hi = np.full(Z, np.inf, "f4"), np.full(Z, -np.inf, "f4")
        for z, a, b, l, h in zip(c["zone"], c["raster1_b1_count"], c["raster1_b1_sum"], c["raster1_b1_min"], c["raster1_b1_max"]):
            if a: n[z], s[z], lo[z], hi[z] = a, b, l, h
        return n, s, lo, hi
    yield {task: {who: (run, get)}}

# ---------------- running
def worker(engine, task):
    import numpy as np
    D = load(NEED[task]); want = answer(task, D)
    g = globals()[engine](D, task); print(json.dumps(dict(version=next(g))), flush=True)
    for found in g:
        for t, versions in found.items():
            for who, (run, get) in versions.items():
                try:
                    run(); d = wrong(t, get(), want)
                    if d > (1e-6 if t == "histogram" else 0): print(json.dumps(dict(task=t, who=who, bad=d)), flush=True); continue
                    ts = [clock(run) for _ in range(3)]
                    while sum(ts) < 1.5 and len(ts) < 15: ts.append(clock(run))
                    print(json.dumps(dict(task=t, who=who, ms=statistics.median(ts)*1e3, off=d)), flush=True)
                except Exception as e: print(json.dumps(dict(task=t, who=who, error=f"{type(e).__name__}: {str(e)[:200]}")), flush=True)

def main():
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2); tasks = [t for t in TASKS if t in sys.argv] or TASKS; names = {}
    only = next((a[8:].split(",") for a in sys.argv if a.startswith("engines=")), None); got, notes = {}, {}
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for rnd in range(rounds):
        for e, py in ENGINES[::-1 if rnd % 2 else 1]:
            if only and e not in only: continue
            for task in tasks:
                cap = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={CAP}", "-p", "MemorySwapMax=0"] if CAP else []
                p = subprocess.run(cap + [py, __file__, "worker", e, task], capture_output=True, text=True)
                if p.returncode: notes.setdefault(task, {})[e] = "failed: " + (p.stderr.strip().splitlines() or ['?'])[-1][:200]
                for l in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")):
                    if "ms" in l: got.setdefault(l["task"], {}).setdefault(l["who"], []).append(l["ms"])
                    elif "task" in l: notes.setdefault(l["task"], {})[l["who"]] = f"wrong in {l['bad']:.4%}" if "bad" in l else l["error"]
                    else: names[e] = l["version"]
    side = "1024 x 1024" if QUICK else "8192 x 8192"
    for task in tasks:
        g = got.get(task, {}); print(f"\n{task}, {side} cells")
        if g: best = min(statistics.mean(v) for v in g.values())
        for who, v in sorted(g.items(), key=lambda q: statistics.mean(q[1])): m = statistics.mean(v); print(f"  {who:56s}{m:10.2f} ms  {m/best:6.2f}x the best   (rounds {', '.join('%.2f' % x for x in v)})")
        for who, why in notes.get(task, {}).items(): print(f"  {who:56s} not timed: {why}")
        sys.stdout.flush()
    print("\n" + "\n".join(sorted(set(names.values()))))
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3]) if sys.argv[1:2] == ["worker"] else main()
