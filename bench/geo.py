"""Run: python3 bench/geo.py [terrain] [points] [rounds=2]    Geospatial work: Nova against GDAL and other tools.
terrain: aspect, TRI, TPI and roughness (like gdaldem) and NDVI (like gdal_calc.py), from examples/geo.nova.
points:  point clouds from examples/points.nova: move and crop, height above ground from a DEM, and cloud-to-cloud distance.
Each tool runs alone in its own process, for several rounds, and every result is checked against NumPy in 64-bit first.
A time is one call from Python until the result is ready, with the data already in memory (on the GPU for GPU tools). Files and compiling are not included.
Needs the environments of bench/others.py and bench/terrain.py, plus in .venv-compare/small: pip install open3d laspy. GDAL comes from Ubuntu (python3-gdal)."""
import json, math, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench", ROOT + "/examples"]
from others import WORK, clock, small
SIDES = [4096, 8192]; POINTS = 10_000_000; PAIRS = [(50_000, 50_000, "box"), (200_000, 200_000, "box"), (1_000_000, 1_000_000, "box"), (1_000_000, 1_000_000, "flat")]; CELL = 1.0
if os.environ.get("GEO_QUICK"): SIDES, POINTS, PAIRS = [600], 300_000, [(4000, 4000, "box"), (9000, 9000, "flat")]       # a quick check of every tool
DEM = os.environ.get("GEO_DEM")          # a real elevation map instead of the made-up one: a square float32 .npy file (the bands stay made-up)
if DEM:          # or an .npz file with real z, red and nir bands of the same grid (bench/realraster.py)
    import numpy as _np; _f = _np.load(DEM, mmap_mode="r"); SIDES = [int((_f["z"] if DEM.endswith(".npz") else _f).shape[0])]
TAG = "real" if DEM and DEM.endswith(".npz") else ""
ENGINES = {"terrain": [("nova_cpu", sys.executable), ("nova_gpu", sys.executable), ("gdal", "/usr/bin/python3.12"), ("terrio", small), ("numpy", small), ("numba", small), ("cupy", small)],
           "points": [("nova_cpu", sys.executable), ("nova_gpu", sys.executable), ("numpy", small), ("scipy", small), ("numba", small), ("open3d_cpu", small), ("open3d_gpu", small), ("cupy", small)]}

# ---------------- data and 64-bit answers
def terrain_data(side):
    import numpy as np
    from terrain import hills
    if DEM and DEM.endswith(".npz"): f = np.load(DEM); return f["z"].astype("f4"), f["red"], f["nir"]
    if DEM: z = np.load(DEM).astype("f4")
    else: z = hills((side, side)); z[100:140, 100:140] = 800.0            # a flat field, where aspect is -9999
    r = np.random.default_rng(3); y, x = np.mgrid[0:side, 0:side].astype("f4")
    red = (1500 + 1000*np.sin(x/97)*np.cos(y/61) + r.random((side, side))*300).astype("u2"); nir = (3000 + 2000*np.cos(x/53 + y/89) + r.random((side, side))*300).astype("u2"); red[:3, :3] = nir[:3, :3] = 0
    return z, red, nir
def terrain_answers(z, red, nir):
    """In 64-bit, for the cells inside the border ring (gdaldem leaves the ring empty). Aspect's sums are 32-bit like GDAL's, so that flat cells agree."""
    import numpy as np
    w = lambda dy, dx: z[1 + dy:z.shape[0] - 1 + dy, 1 + dx:z.shape[1] - 1 + dx]
    dx = (w(-1, 1) + w(0, 1) + w(0, 1) + w(1, 1)) - (w(-1, -1) + w(0, -1) + w(0, -1) + w(1, -1)); dy = (w(1, -1) + w(1, 0) + w(1, 0) + w(1, 1)) - (w(-1, -1) + w(-1, 0) + w(-1, 0) + w(-1, 1))
    a = np.degrees(np.arctan2(dy.astype("f8"), -dx.astype("f8"))); a = np.where(a > 90, 450 - a, 90 - a); a = np.where((dx == 0) & (dy == 0), -9999, np.where(a == 360, 0, a))
    c = w(0, 0).astype("f8"); n = [w(j, k).astype("f8") for j in (-1, 0, 1) for k in (-1, 0, 1)]
    tri = np.sqrt(sum((v - c)**2 for v in n)); tpi = c - (sum(n) - c)/8; rough = np.max(n, 0) - np.min(n, 0)
    R, N = red.astype("f8"), nir.astype("f8"); s = R + N
    with np.errstate(all="ignore"): ndvi = np.where(s == 0, -9999, (N - R)/s)
    return dict(aspect=a, tri=tri, tpi=tpi, roughness=rough, ndvi=ndvi[1:-1, 1:-1])
def ring(a): return a[..., 1:-1, 1:-1]
def terrain_ok(task, got, want):
    import numpy as np
    if task == "all four": return max(terrain_ok(t, g, want[t]) for t, g in zip(("aspect", "tri", "tpi", "roughness"), got))
    got = ring(np.asarray(got, "f8")); d = np.abs(got - want)
    if task == "aspect": flat = want == -9999; d = np.where(flat | (got == -9999), np.where(flat == (got == -9999), 0, 1e9), np.minimum(d, 360 - d))
    return float(d.max())
TOL = {"aspect": .01, "tri": .002, "tpi": .002, "roughness": .002, "ndvi": 1e-6, "all four": .01}

def points_data():
    import numpy as np
    r = np.random.default_rng(5); side = 4096; dem = (np.add.outer(np.sin(np.arange(side)/300)*40, np.cos(np.arange(side)/200)*30) + 200).astype("f4")
    p = np.empty((POINTS, 3), "f4"); p[:, 0] = r.random(POINTS)*side; p[:, 1] = r.random(POINTS)*side; p[:, 2] = 230 + r.random(POINTS)*60
    a = .3; m = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], "f4"); t = np.array([100, -50, 2], "f4")
    lo, hi = np.array([500, 500, 240], "f4"), np.array([3000, 3500, 280], "f4"); x0, y0 = CELL/2, side*CELL - CELL/2
    return dict(p=p, m=m, t=t, lo=lo, hi=hi, dem=dem, x0=x0, y0=y0)
def pair_data(n, m, kind):
    """box: points filling a box of 200 x 200 x 20 m. flat: like airborne LiDAR of 1 x 1 km, two scans of the same hilly ground, 2 m up and down."""
    import numpy as np
    r = np.random.default_rng(n + (kind == "flat")); s = [200, 200, 20] if kind == "box" else [1000, 1000, 0]
    a, b = (r.random((n, 3))*s).astype("f4"), (r.random((m, 3))*s).astype("f4")
    if kind == "flat":
        for c in (a, b): c[:, 2] = 30*np.sin(c[:, 0]/90)*np.cos(c[:, 1]/70) + r.random(len(c))*2
    return a, b

# ---------------- engines: each yields its version, then {task: {name: (run and wait, get the result)}}
def nova_cpu(part, D):
    import numpy as np, nova
    yield "Nova (CPU, C with OpenMP)"; N = "Nova, CPU"
    if part == "terrain":
        z, red, nir = D; geo = nova.load(ROOT + "/examples/geo.nova"); out = {}
        for task, name, args in [("aspect", "aspect_map", (z,)), ("tri", "tri_map", (z,)), ("tpi", "tpi_map", (z,)), ("roughness", "roughness_map", (z,)), ("ndvi", "ndvi_map", (red, nir))]:
            o = np.zeros(z.shape, "f4"); f = geo[name]; a = (*args, o); f.tune(*a, reps=3); out[task] = {"Nova, CPU": (lambda f=f, a=a: f(*a), lambda o=o: o)}
        os_ = np.zeros((4, *z.shape), "f4"); f = geo["all_maps"]; a = (z, *os_); f.tune(*a, reps=3); out["all four"] = {"Nova, CPU": (lambda: f(*a), lambda: os_)}; yield out
    else:
        pts = nova.load(ROOT + "/examples/points.nova"); out = {}
        if isinstance(D, dict):
            d = D; q = np.zeros_like(d["p"]); keep = np.zeros(len(d["p"]), "u1"); f = pts["move_and_crop"]; a = (d["p"], d["m"], d["t"], d["lo"], d["hi"], q, keep); f.tune(*a, reps=3)
            out["move and crop"] = {"Nova, CPU": (lambda: f(*a), lambda: (q, keep))}
            h = np.zeros(len(d["p"]), "f4"); g = pts["height_above_ground"]; b = (d["p"], d["dem"], d["x0"], d["y0"], CELL, h); g.tune(*b, reps=3); out["height above ground"] = {"Nova, CPU": (lambda: g(*b), lambda: h)}
        else:
            p, r = D
            import nearest
            find = nearest.Nearest(); out["cloud distance"] = {"Nova, CPU (grid)": (lambda: find(p, r), lambda: find(p, r))}
            if len(p) <= 50_000: dist = np.zeros(len(p), "f4"); f = pts["cloud_distance"]; a = (p, r, dist); out["cloud distance"]["Nova, CPU (every pair)"] = (lambda: f(*a), lambda: dist)
        yield out

def nova_gpu(part, D):
    import numpy as np, nova, nova_gpu as NG
    yield "Nova (GPU)"
    gpu = NG.Gpu(cublas=False); prog = nova.load(ROOT + "/examples/" + ("geo" if part == "terrain" else "points") + ".nova")
    def one(task, name, args):        # one task at a time, and its GPU memory is freed before the next: 8192 x 8192 maps don't all fit in 4 GB
        p = NG.GpuPipeline(gpu, prog[name].P); p.tune(*args); outs = [a for a, t in zip(args, p.P.params.values()) if not isinstance(t, str) and t.mut]
        with p.bind(*args) as b:
            b.upload(); yield {task: {"Nova, GPU": (b.run, lambda: (b.download(), outs[0] if len(outs) == 1 else outs)[1])}}
        p.close()
    if part == "terrain":
        z, red, nir = D
        for task, name, args in [("aspect", "aspect_map", (z,)), ("tri", "tri_map", (z,)), ("tpi", "tpi_map", (z,)), ("roughness", "roughness_map", (z,)), ("ndvi", "ndvi_map", (red, nir))]:
            yield from one(task, name, (*args, np.zeros(z.shape, "f4")))
        yield from one("all four", "all_maps", (z, *np.zeros((4, *z.shape), "f4")))
    elif isinstance(D, dict):
        d = D; yield from one("move and crop", "move_and_crop", (d["p"], d["m"], d["t"], d["lo"], d["hi"], np.zeros_like(d["p"]), np.zeros(len(d["p"]), "u1")))
        yield from one("height above ground", "height_above_ground", (d["p"], d["dem"], d["x0"], d["y0"], CELL, np.zeros(len(d["p"]), "f4")))
    else:
        import nearest
        p, r = D; find = nearest.Nearest(gpu=gpu); keep = {}
        def run(): keep["d"] = find(p, r)
        yield {"cloud distance": {"Nova, GPU (grid, with copies to and from the GPU)": (run, lambda: keep["d"])}}
        if len(p) <= 200_000:
            for x in one("cloud distance", "cloud_distance", (p, r, np.zeros(len(p), "f4"))): yield {"cloud distance": {"Nova, GPU (every pair)": x["cloud distance"]["Nova, GPU"]}}

def gdal(part, D):
    import numpy as np
    from osgeo import gdal as G
    from osgeo_utils.gdal_calc import Calc
    G.UseExceptions(); yield f"GDAL {G.__version__} (gdaldem and gdal_calc.py)"; z, red, nir = D; H, W = z.shape; keep = {}
    def mem(a, t):
        d = G.GetDriverByName("MEM").Create("", W, H, 1, t); d.SetGeoTransform((0, 30, 0, 0, 0, -30)); d.GetRasterBand(1).WriteArray(a); return d
    d = mem(z, G.GDT_Float32); files = []
    for n, a in (("red", red), ("nir", nir)): f = f"{WORK}/geo_{n}.tif"; G.GetDriverByName("GTiff").CreateCopy(f, mem(a, G.GDT_UInt16)); files.append(f)
    def dem(mode, **kw):
        def run(): keep[mode] = G.DEMProcessing("", d, mode, format="MEM", **kw)
        return run, lambda: keep[mode].ReadAsArray()
    out = {"aspect": {"gdaldem aspect": dem("aspect")}, "tri": {"gdaldem TRI": dem("TRI", alg="Riley")}, "tpi": {"gdaldem TPI": dem("TPI")}, "roughness": {"gdaldem roughness": dem("roughness")}}
    runs = [out[t][n][0] for t, n in (("aspect", "gdaldem aspect"), ("tri", "gdaldem TRI"), ("tpi", "gdaldem TPI"), ("roughness", "gdaldem roughness"))]
    out["all four"] = {"gdaldem, 4 runs": (lambda: [r() for r in runs], lambda: [keep[m].ReadAsArray() for m in ("aspect", "TRI", "TPI", "roughness")])}
    calc = "numpy.where(A.astype(numpy.float32) + B == 0, -9999, (B.astype(numpy.float32) - A) / (B.astype(numpy.float32) + A))"
    def nd(): keep["ndvi"] = Calc(calc=calc, A=files[0], B=files[1], outfile="", format="MEM", type="Float32", quiet=True)
    out["ndvi"] = {"gdal_calc.py (reads 2 GeoTIFF files)": (nd, lambda: keep["ndvi"].ReadAsArray())}; yield out

def terrio(part, D):
    """terrio (terrio.dev): gdaldem and gdal_calc.py rewritten in Rust, all cores. Rasters made from the arrays in memory; reading results back is not timed, as for GDAL."""
    import numpy as np, terrio as T
    yield f"terrio {T.__version__} (Rust, all cores)"; z, red, nir = D; keep = {}
    mem = lambda a: T.Raster.from_array(a, transform=(0, 30, 0, 0, 0, -30), crs="EPSG:32632")
    d, A, B = mem(z), mem(red), mem(nir)
    def dem(mode, **kw):
        def run(): keep[mode] = T.dem(d, mode, **kw)
        return run, lambda: keep[mode].read(1)
    out = {"aspect": {"terrio dem aspect": dem("aspect")}, "tri": {"terrio dem TRI": dem("TRI", alg="Riley")}, "tpi": {"terrio dem TPI": dem("TPI")}, "roughness": {"terrio dem roughness": dem("roughness")}}
    runs = [out[t][n][0] for t, n in (("aspect", "terrio dem aspect"), ("tri", "terrio dem TRI"), ("tpi", "terrio dem TPI"), ("roughness", "terrio dem roughness"))]
    out["all four"] = {"terrio dem, 4 runs": (lambda: [r() for r in runs], lambda: [keep[m].read(1) for m in ("aspect", "TRI", "TPI", "roughness")])}
    calc = "numpy.where(A.astype(numpy.float32) + B == 0, -9999, (B.astype(numpy.float32) - A) / (B.astype(numpy.float32) + A))"
    def nd(): keep["ndvi"] = T.calc(calc, A=A, B=B, type="Float32")
    out["ndvi"] = {"terrio calc (arrays in memory)": (nd, lambda: keep["ndvi"].read(1))}; yield out

def terrain_numpy(z, red, nir, xp):
    """The same calculations as array expressions, for NumPy and CuPy. 32-bit, like Nova."""
    w = lambda dy, dx: z[1 + dy:z.shape[0] - 1 + dy, 1 + dx:z.shape[1] - 1 + dx]
    def pad(a): b = xp.full(z.shape, -9999, "f4"); b[1:-1, 1:-1] = a; return b
    def aspect():
        dx = (w(-1, 1) + w(0, 1) + w(0, 1) + w(1, 1)) - (w(-1, -1) + w(0, -1) + w(0, -1) + w(1, -1)); dy = (w(1, -1) + w(1, 0) + w(1, 0) + w(1, 1)) - (w(-1, -1) + w(-1, 0) + w(-1, 0) + w(-1, 1))
        a = xp.arctan2(dy, -dx)*xp.float32(57.29578); a = xp.where(a > 90, 450 - a, 90 - a); return pad(xp.where((dx == 0) & (dy == 0), -9999, xp.where(a == 360, 0, a)))
    def tri():
        c = w(0, 0); s = xp.zeros_like(c)
        for j in (-1, 0, 1):
            for k in (-1, 0, 1): d = w(j, k) - c; s += d*d
        return pad(xp.sqrt(s))
    def tpi(): return pad(w(0, 0) - (w(-1, -1) + w(-1, 0) + w(-1, 1) + w(0, -1) + w(0, 1) + w(1, -1) + w(1, 0) + w(1, 1))/xp.float32(8))
    def rough():
        hi = w(-1, -1).copy(); lo = hi.copy()
        for j in (-1, 0, 1):
            for k in (-1, 0, 1): xp.maximum(hi, w(j, k), out=hi); xp.minimum(lo, w(j, k), out=lo)
        return pad(hi - lo)
    def ndvi():
        r, n = red.astype("f4"), nir.astype("f4"); s = n + r
        return xp.where(s == 0, xp.float32(-9999), (n - r)/xp.where(s == 0, 1, s))
    return dict(aspect=aspect, tri=tri, tpi=tpi, roughness=rough, ndvi=ndvi)

def numpy(part, D):
    import numpy as np
    yield f"NumPy {np.__version__}"
    if part == "terrain":
        f = terrain_numpy(*D, np); keep = {}
        def one(t):
            def run(): keep[t] = f[t]()
            return run, lambda: keep[t]
        out = {t: {"NumPy": one(t)} for t in f}
        out["all four"] = {"NumPy": (lambda: keep.update({t: f[t]() for t in ("aspect", "tri", "tpi", "roughness")}), lambda: [keep[t] for t in ("aspect", "tri", "tpi", "roughness")])}; yield out
    elif isinstance(D, dict):
        d = D; keep = {}
        def mc(): q = d["p"] @ d["m"].T + d["t"]; keep["mc"] = (q, ((q >= d["lo"]) & (q <= d["hi"])).all(1))
        def hag():
            p, dem = d["p"], d["dem"]; fx = (p[:, 0] - d["x0"])/CELL; fy = (d["y0"] - p[:, 1])/CELL; c, r = np.floor(fx), np.floor(fy); tx, ty = fx - c, fy - r
            H, W = dem.shape; c0, r0 = np.clip(c.astype("i4"), 0, W - 1), np.clip(r.astype("i4"), 0, H - 1); c1, r1 = np.clip(c.astype(int) + 1, 0, W - 1), np.clip(r.astype(int) + 1, 0, H - 1)
            top = dem[r0, c0] + (dem[r0, c1] - dem[r0, c0])*tx; low = dem[r1, c0] + (dem[r1, c1] - dem[r1, c0])*tx; keep["h"] = p[:, 2] - (top + (low - top)*ty)
        yield {"move and crop": {"NumPy": (mc, lambda: keep["mc"])}, "height above ground": {"NumPy": (hag, lambda: keep["h"])}}
    else: yield {}

def scipy(part, D):
    import numpy as np, scipy as S
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    yield f"SciPy {S.__version__}"; keep = {}
    if isinstance(D, dict):
        d = D
        def hag(): p = d["p"]; keep["h"] = p[:, 2] - map_coordinates(d["dem"], [(d["y0"] - p[:, 1])/CELL, (p[:, 0] - d["x0"])/CELL], order=1, mode="nearest")
        yield {"height above ground": {"SciPy map_coordinates": (hag, lambda: keep["h"])}}
    else:
        p, r = D
        def c2c(): keep["d"] = cKDTree(r).query(p, workers=-1)[0]
        yield {"cloud distance": {"SciPy cKDTree, all cores (with building the tree)": (c2c, lambda: keep["d"])}}

def numba(part, D):
    import numpy as np, numba as nb
    yield f"Numba {nb.__version__} (all cores)"; keep = {}
    if part == "terrain":
        z, red, nir = D
        @nb.njit(parallel=True, fastmath=False, cache=True)
        def allfour(z, a, t1, t2, t3):
            H, W = z.shape
            for y in nb.prange(1, H - 1):
                for x in range(1, W - 1):
                    w0, w1, w2, w3, w4, w5, w6, w7, w8 = z[y-1, x-1], z[y-1, x], z[y-1, x+1], z[y, x-1], z[y, x], z[y, x+1], z[y+1, x-1], z[y+1, x], z[y+1, x+1]
                    dx = (w2 + w5 + w5 + w8) - (w0 + w3 + w3 + w6); dy = (w6 + w7 + w7 + w8) - (w0 + w1 + w1 + w2)
                    if dx == 0 and dy == 0: a[y, x] = -9999
                    else:
                        v = math.atan2(dy, -dx)*np.float32(57.29578); v = 450 - v if v > 90 else 90 - v; a[y, x] = 0 if v == 360 else v
                    t1[y, x] = math.sqrt((w0-w4)**2 + (w1-w4)**2 + (w2-w4)**2 + (w3-w4)**2 + (w5-w4)**2 + (w6-w4)**2 + (w7-w4)**2 + (w8-w4)**2)
                    t2[y, x] = w4 - (w0 + w1 + w2 + w3 + w5 + w6 + w7 + w8)/np.float32(8)
                    t3[y, x] = max(w0, w1, w2, w3, w4, w5, w6, w7, w8) - min(w0, w1, w2, w3, w4, w5, w6, w7, w8)
        @nb.njit(parallel=True, cache=True)
        def ndvi(red, nir, o):
            H, W = red.shape
            for y in nb.prange(H):
                for x in range(W):
                    r, n = np.float32(red[y, x]), np.float32(nir[y, x]); o[y, x] = -9999 if n + r == 0 else (n - r)/(n + r)
        o = np.zeros((4, *z.shape), "f4"); n_ = np.zeros(z.shape, "f4"); numba.allfour = allfour          # for bench/cores.py
        yield {"all four": {"Numba, all four in one loop": (lambda: allfour(z, *o), lambda: o)}, "ndvi": {"Numba": (lambda: ndvi(red, nir, n_), lambda: n_)}}
    elif isinstance(D, dict):
        d = D
        @nb.njit(parallel=True, cache=True)
        def mc(p, m, t, lo, hi, q, k):
            for i in nb.prange(len(p)):
                ok = True
                for c in range(3):
                    v = m[c, 0]*p[i, 0] + m[c, 1]*p[i, 1] + m[c, 2]*p[i, 2] + t[c]; q[i, c] = v; ok = ok and lo[c] <= v <= hi[c]
                k[i] = ok
        @nb.njit(parallel=True, cache=True)
        def hag(p, dem, x0, y0, cell, h):
            H, W = dem.shape
            for i in nb.prange(len(p)):
                fx = (p[i, 0] - x0)/cell; fy = (y0 - p[i, 1])/cell; c, r = math.floor(fx), math.floor(fy); tx, ty = fx - c, fy - r
                c0, r0 = min(max(int(c), 0), W - 1), min(max(int(r), 0), H - 1); c1, r1 = min(max(int(c) + 1, 0), W - 1), min(max(int(r) + 1, 0), H - 1)
                top = dem[r0, c0] + (dem[r0, c1] - dem[r0, c0])*tx; low = dem[r1, c0] + (dem[r1, c1] - dem[r1, c0])*tx; h[i] = p[i, 2] - (top + (low - top)*ty)
        q = np.zeros_like(d["p"]); k = np.zeros(len(q), np.bool_); h = np.zeros(len(q), "f4")
        yield {"move and crop": {"Numba": (lambda: mc(d["p"], d["m"], d["t"], d["lo"], d["hi"], q, k), lambda: (q, k))},
               "height above ground": {"Numba": (lambda: hag(d["p"], d["dem"], np.float32(d["x0"]), np.float32(d["y0"]), np.float32(CELL), h), lambda: h)}}
    else: yield {}

def open3d_cpu(part, D): yield from open3d(D, "CPU:0")
def open3d_gpu(part, D): yield from open3d(D, "CUDA:0")
def open3d(D, dev):
    import numpy as np, open3d as o3d
    yield f"Open3D {o3d.__version__}"; core = o3d.core; device = core.Device(dev); keep = {}; gpu = dev.startswith("CUDA")
    wait = core.cuda.synchronize if gpu else (lambda: None); name = "Open3D, GPU" if gpu else "Open3D, CPU"
    if isinstance(D, dict):
        d = D; pc = o3d.t.geometry.PointCloud(core.Tensor(d["p"], device=device)); T = np.eye(4, dtype="f4"); T[:3, :3] = d["m"]; T[:3, 3] = d["t"]; T = core.Tensor(T, device=device)
        box = o3d.t.geometry.AxisAlignedBoundingBox(core.Tensor(d["lo"], device=device), core.Tensor(d["hi"], device=device))
        def mc(): q = pc.clone().transform(T); keep["q"] = q; keep["c"] = q.crop(box); wait()
        yield {"move and crop": {name + " (transform, then crop: returns the points inside)": (mc, lambda: ("open3d", keep["q"].point.positions.cpu().numpy(), len(keep["c"].point.positions)))}}
    else:
        p, r = D
        if gpu:
            def c2c(): s = core.nns.NearestNeighborSearch(core.Tensor(r, device=device)); s.knn_index(); i, dd = s.knn_search(core.Tensor(p, device=device), 1); keep["d"] = dd; wait()
            yield {"cloud distance": {name + " (nearest-neighbour search, with building the index)": (c2c, lambda: np.sqrt(keep["d"].cpu().numpy()[:, 0]))}}
        else:
            a, b = o3d.geometry.PointCloud(), o3d.geometry.PointCloud(); a.points = o3d.utility.Vector3dVector(p.astype("f8")); b.points = o3d.utility.Vector3dVector(r.astype("f8"))
            def c2c(): keep["d"] = np.asarray(a.compute_point_cloud_distance(b))
            yield {"cloud distance": {name + " (compute_point_cloud_distance, KD-tree)": (c2c, lambda: keep["d"])}}

def cupy(part, D):
    import numpy as np, cupy as cp
    yield f"CuPy {cp.__version__}"; keep = {}; wait = cp.cuda.Device().synchronize
    if part == "terrain":
        z, red, nir = (cp.asarray(a) for a in D); f = terrain_numpy(z, red, nir, cp)
        def one(t):
            def run(): keep[t] = f[t](); wait()
            return run, lambda: cp.asnumpy(keep[t])
        out = {t: {"CuPy, array expressions": one(t)} for t in f}
        def four(): keep.update({t: f[t]() for t in ("aspect", "tri", "tpi", "roughness")}); wait()
        out["all four"] = {"CuPy, array expressions": (four, lambda: [cp.asnumpy(keep[t]) for t in ("aspect", "tri", "tpi", "roughness")])}; yield out
    elif isinstance(D, dict):
        d = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in D.items()}
        def mc(): q = d["p"] @ d["m"].T + d["t"]; keep["mc"] = (q, ((q >= d["lo"]) & (q <= d["hi"])).all(1)); wait()
        def hag():
            p, dem = d["p"], d["dem"]; fx = (p[:, 0] - d["x0"])/CELL; fy = (d["y0"] - p[:, 1])/CELL; c, r = cp.floor(fx), cp.floor(fy); tx, ty = fx - c, fy - r
            H, W = dem.shape; c0, r0 = cp.clip(c.astype("i4"), 0, W - 1), cp.clip(r.astype("i4"), 0, H - 1); c1, r1 = cp.clip(c.astype("i4") + 1, 0, W - 1), cp.clip(r.astype("i4") + 1, 0, H - 1)
            top = dem[r0, c0] + (dem[r0, c1] - dem[r0, c0])*tx; low = dem[r1, c0] + (dem[r1, c1] - dem[r1, c0])*tx; keep["h"] = p[:, 2] - (top + (low - top)*ty); wait()
        yield {"move and crop": {"CuPy, array expressions": (mc, lambda: tuple(cp.asnumpy(x) for x in keep["mc"]))}, "height above ground": {"CuPy, array expressions": (hag, lambda: cp.asnumpy(keep["h"]))}}
    else: yield {}

# ---------------- checking and timing
def points_ok(task, got, D):
    import numpy as np
    if task == "cloud distance":
        p, r = D; want = np.load(f"{WORK}/geo_c2c_{CASE}.npy"); return float(np.abs(np.asarray(got, "f8") - want).max())
    d = D; p = d["p"].astype("f8")
    if task == "move and crop":
        q = p @ d["m"].T.astype("f8") + d["t"]; inside = ((q >= d["lo"]) & (q <= d["hi"])).all(1)
        if isinstance(got[0], str): _, g, n = got; return max(float(np.abs(g - q).max()), abs(n - int(inside.sum()))/1e3)       # 1e3 points on the box's surface may round either way
        g, k = got; return max(float(np.abs(np.asarray(g, "f8") - q).max()), float((np.asarray(k, bool) != inside).sum())/1e3)
    dem = d["dem"].astype("f8"); fx = (p[:, 0] - d["x0"])/CELL; fy = (d["y0"] - p[:, 1])/CELL; c, r = np.floor(fx), np.floor(fy); tx, ty = fx - c, fy - r; H, W = dem.shape
    c0, r0 = np.clip(c.astype(int), 0, W - 1), np.clip(r.astype(int), 0, H - 1); c1, r1 = np.clip(c.astype(int) + 1, 0, W - 1), np.clip(r.astype(int) + 1, 0, H - 1)
    top = dem[r0, c0] + (dem[r0, c1] - dem[r0, c0])*tx; low = dem[r1, c0] + (dem[r1, c1] - dem[r1, c0])*tx; return float(np.abs(np.asarray(got, "f8") - (p[:, 2] - (top + (low - top)*ty))).max())
PTOL = {"move and crop": .002, "height above ground": .001, "cloud distance": .001}

def worker(engine, part, case):
    import numpy as np
    if part == "terrain":
        side = SIDES[case]; D = tuple(np.load(f"{WORK}/geo_{n}{TAG}{side}.npy") for n in ("z", "red", "nir")); want = {t: np.load(f"{WORK}/geo_ans_{t}{TAG}{side}.npy") for t in TOL if t != "all four"}; want["all four"] = want
        check = lambda task, got: terrain_ok(task, got, want[task]); tol = TOL
    elif case == 0: D = dict(np.load(f"{WORK}/geo_points.npz")); D["x0"], D["y0"] = float(D["x0"]), float(D["y0"]); check = lambda task, got: points_ok(task, got, D); tol = PTOL
    else: global CASE; CASE = case - 1; D = pair_data(*PAIRS[case - 1]); check = lambda task, got: points_ok(task, got, D); tol = PTOL
    g = globals()[engine](part, D); print(json.dumps(dict(version=next(g))), flush=True)
    for tasks in g:
        for task, versions in tasks.items():
            for who, (run, get) in versions.items():
                run(); d = check(task, get()); assert d <= tol[task], f"{who} gives a wrong {task}: off by {d}"
                t = [clock(run) for _ in range(3)]
                while sum(t) < 1.5 and len(t) < 15: t.append(clock(run))
                print(json.dumps(dict(task=task, who=who, ms=statistics.median(t)*1e3, off=d)), flush=True)

def main():
    import numpy as np
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2); parts = [p for p in ENGINES if p in sys.argv] or list(ENGINES); names = {}
    only = next((a[8:].split(",") for a in sys.argv if a.startswith("engines=")), None)          # engines=terrio,nova_cpu runs only those tools
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for part in parts:
        if part == "terrain":
            cases = list(range(len(SIDES)))
            for side in SIDES:
                D = terrain_data(side); [np.save(f"{WORK}/geo_{n}{TAG}{side}.npy", a) for n, a in zip(("z", "red", "nir"), D)]; [np.save(f"{WORK}/geo_ans_{t}{TAG}{side}.npy", a) for t, a in terrain_answers(*D).items()]
        else:
            np.savez(f"{WORK}/geo_points.npz", **points_data()); cases = list(range(len(PAIRS) + 1))
            from scipy.spatial import cKDTree
            for i, pr in enumerate(PAIRS): p, r = pair_data(*pr); np.save(f"{WORK}/geo_c2c_{i}.npy", cKDTree(r.astype("f8")).query(p.astype("f8"), workers=-1)[0])
        for case in cases:
            got = {}
            for rnd in range(rounds):
                for e, py in ENGINES[part][::-1 if rnd % 2 else 1]:
                    if only and e not in only: continue
                    p = subprocess.run([py, __file__, "worker", e, part, str(case)], capture_output=True, text=True)
                    if p.returncode: print(f"  {e} failed: {(p.stderr.strip().splitlines() or ['?'])[-1][:300]}", flush=True)
                    for l in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")):
                        if "task" in l: got.setdefault(l["task"], {}).setdefault(l["who"], []).append(l["ms"])
                        else: names[e] = l["version"]
            what = f"{SIDES[case]} x {SIDES[case]} cells" if part == "terrain" else f"{POINTS:,} points" if case == 0 else "{:,} points against {:,}, {}".format(*PAIRS[case - 1])
            for task, g in got.items():
                print(f"\n{task}, {what}"); best = min(statistics.mean(v) for v in g.values())
                for who, v in sorted(g.items(), key=lambda q: statistics.mean(q[1])): m = statistics.mean(v); print(f"  {who:62s}{m:10.2f} ms  {m/best:6.2f}x the best   (rounds {', '.join('%.2f' % x for x in v)})")
                sys.stdout.flush()
    print("\n" + "\n".join(sorted(set(names.values()))))
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3], int(sys.argv[4])) if sys.argv[1:2] == ["worker"] else main()
