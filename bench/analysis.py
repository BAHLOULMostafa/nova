"""Run: python3 bench/analysis.py [rounds=2] [task names]    Everyday GIS analysis: Nova (examples/analysis.nova) against GDAL, xarray-spatial and others.
Tasks: spectral (NDWI, SAVI, EVI, NBR), focal (5 x 5 mean, min, max), downsample (2 x 2 average), upsample (bilinear, 2x),
d8 (flow direction), curvature (total, profile, plan) and suitability (slope, elevation and NDVI scored and combined).
Each tool runs alone in its own process, for several rounds, and every result is checked against NumPy in 64-bit first.
A time is one call from Python until the result is ready, with the data already in memory (on the GPU for GPU tools). Files and compiling are not included.
ANALYSIS_QUICK=1 uses a small map, to check every tool quickly.
Needs, in .venv-compare/small: pip install xarray-spatial pysheds (and the tools of bench/geo.py). GDAL comes from Ubuntu (python3-gdal)."""
import json, math, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench", ROOT + "/examples"]
from others import WORK, clock, small
SIDES = [4096, 8192]; CELL = 10.0
if os.environ.get("ANALYSIS_QUICK"): SIDES = [700]
DEM = os.environ.get("ANALYSIS_DEM")          # a real elevation map instead of the made-up one: a square float32 .npy file with 30 m cells (the bands stay made-up)
if DEM:
    import numpy as _np; SIDES = [int(_np.load(DEM, mmap_mode="r").shape[0])]; CELL = 30.0
REAL = os.environ.get("ANALYSIS_REAL")        # real rasters: an .npz file with z, blue, green, red, nir and swir of the same square grid of 10 m cells (bench/realraster.py)
if REAL:
    import numpy as _np; SIDES = [int(_np.load(REAL, mmap_mode="r")["z"].shape[0])]; CELL = 10.0
TAG = "real" if REAL else ""
CAP = os.environ.get("ANALYSIS_CAP", "14G")          # memory for each tool's process (systemd-run); empty: no limit
TASKS = ["spectral", "focal", "downsample", "upsample", "d8", "curvature", "suitability"]
ENGINES = [("nova_cpu", sys.executable), ("nova_gpu", sys.executable), ("gdal", "/usr/bin/python3.12"), ("terrio", small), ("numpy", small), ("scipy", small), ("opencv", small),
           ("numba", small), ("cupy", small), ("xrspatial_cpu", small), ("xrspatial_gpu", small), ("pysheds", small)]

# ---------------- data, and the calculations as array expressions: in 64-bit for the answers, in 32-bit for NumPy and CuPy
def make_data(side):
    import numpy as np
    import importlib.util
    spec = importlib.util.spec_from_file_location("bench_terrain", os.path.join(ROOT, "bench", "terrain.py")); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    if REAL:
        f = np.load(REAL); return {k: f[k] for k in ("z", "blue", "green", "red", "nir", "swir")}
    if DEM: z = np.load(DEM).astype("f4")
    else: z = T.hills((side, side)); z[100:140, 100:140] = 800.0            # a flat field: no flow direction, no profile or plan curvature
    r = np.random.default_rng(4); y, x = np.mgrid[0:side, 0:side].astype("f4")
    def band(base, amp, fx, fy): return (base + amp*np.sin(x/fx + 1)*np.cos(y/fy) + r.random((side, side), "f4")*300).clip(0, 10000).astype("u2")
    bands = [band(800, 500, 71, 43), band(1100, 700, 59, 97), band(1500, 1000, 97, 61), band(3000, 2000, 53, 89), band(2200, 1200, 37, 131)]
    for b in bands: b[:3, :3] = 0                                     # no signal: -9999 in the ratios
    return dict(z=z, blue=bands[0], green=bands[1], red=bands[2], nir=bands[3], swir=bands[4])

def calc(xp, D, task, ft):
    """task's result from the arrays in D, with xp (NumPy or CuPy) in the type ft. Edges repeat the nearest cell, like Nova's .edge."""
    f = lambda v: ft(v)
    z = D["z"].astype(ft) if task != "spectral" else None
    def win(a, r):
        p = xp.pad(a, r, mode="edge"); H, W = a.shape; return lambda dy, dx: p[r + dy:r + dy + H, r + dx:r + dx + W]
    with (xp.errstate(all="ignore") if xp.__name__ == "numpy" else _nothing()):
        if task == "spectral":
            b, g, r, n, s = (D[k].astype(ft)*f(0.0001) for k in ("blue", "green", "red", "nir", "swir"))
            e = n + f(6)*r - f(7.5)*b + f(1)
            return (xp.where(g + n == 0, f(-9999), (g - n)/(g + n)), f(1.5)*(n - r)/(n + r + f(0.5)), xp.where(e == 0, f(-9999), f(2.5)*(n - r)/e), xp.where(n + s == 0, f(-9999), (n - s)/(n + s)))
        if task == "focal":
            w = win(z, 2); ws = [w(j, k) for j in range(-2, 3) for k in range(-2, 3)]
            m = ws[0].copy()
            for v in ws[1:]: m += v
            lo, hi = ws[0], ws[0]
            for v in ws[1:]: lo, hi = xp.minimum(lo, v), xp.maximum(hi, v)
            return m*f(0.04), lo, hi
        if task == "downsample": return ((z[0::2, 0::2] + z[0::2, 1::2]) + (z[1::2, 0::2] + z[1::2, 1::2]))*f(0.25)
        if task == "upsample":
            H, W = z.shape; fy = xp.arange(2*H, dtype=ft)*f(0.5) - f(0.25); fx = xp.arange(2*W, dtype=ft)*f(0.5) - f(0.25)
            r0 = xp.floor(fy).astype(xp.int64); c0 = xp.floor(fx).astype(xp.int64); ty = (fy - xp.floor(fy))[:, None]; tx = (fx - xp.floor(fx))[None]
            R0, R1 = xp.clip(r0, 0, H - 1)[:, None], xp.clip(r0 + 1, 0, H - 1)[:, None]; C0, C1 = xp.clip(c0, 0, W - 1)[None], xp.clip(c0 + 1, 0, W - 1)[None]
            top = z[R0, C0] + (z[R0, C1] - z[R0, C0])*tx; low = z[R1, C0] + (z[R1, C1] - z[R1, C0])*tx; return top + (low - top)*ty
        if task == "d8":
            w = win(z, 1); s = f(0.70710678); c = w(0, 0)
            d = [c - w(0, 1), (c - w(1, 1))*s, c - w(1, 0), (c - w(1, -1))*s, c - w(0, -1), (c - w(-1, -1))*s, c - w(-1, 0), (c - w(-1, 1))*s]
            best, code = d[0], xp.ones(z.shape, xp.uint8)
            for k in range(1, 8): up = d[k] > best; code = xp.where(up, xp.uint8(1 << k), code); best = xp.maximum(best, d[k])
            return xp.where(best > 0, code, xp.uint8(0))
        if task in ("curvature", "suitability"):
            w = win(z, 1); c = w(0, 0)
        if task == "curvature":
            l2 = f(CELL*CELL); d = ((w(0, -1) + w(0, 1))*f(0.5) - c)/l2; e = ((w(-1, 0) + w(1, 0))*f(0.5) - c)/l2
            ff = ((w(-1, 1) + w(1, -1)) - (w(-1, -1) + w(1, 1)))/(f(4)*l2); g = (w(0, 1) - w(0, -1))/f(2*CELL); h = (w(-1, 0) - w(1, 0))/f(2*CELL); s = g*g + h*h
            return (f(-200)*(d + e), xp.where(s == 0, f(0), f(-200)*(d*g*g + e*h*h + ff*g*h)/s), xp.where(s == 0, f(0), f(200)*(d*h*h + e*g*g - ff*g*h)/s))
        if task == "suitability":
            gx = ((w(-1, 1) + f(2)*w(0, 1) + w(1, 1)) - (w(-1, -1) + f(2)*w(0, -1) + w(1, -1)))/f(8*CELL); gy = ((w(1, -1) + f(2)*w(1, 0) + w(1, 1)) - (w(-1, -1) + f(2)*w(-1, 0) + w(-1, 1)))/f(8*CELL)
            slope = xp.arctan(xp.sqrt(gx*gx + gy*gy))*f(57.29578)
            r, n = D["red"].astype(ft), D["nir"].astype(ft); v = xp.where(n + r == 0, f(0), (n - r)/(n + r))
            ss = xp.where(slope < 5, f(5), xp.where(slope < 10, f(4), xp.where(slope < 15, f(3), xp.where(slope < 25, f(2), f(1)))))
            es = xp.where(c < 200, f(2), xp.where(c < 600, f(5), xp.where(c < 1000, f(3), f(1))))
            vs = xp.where(v < 0.1, f(1), xp.where(v < 0.3, f(3), xp.where(v < 0.6, f(5), f(2))))
            return xp.where(slope > 30, f(0), f(0.5)*ss + f(0.3)*es + f(0.2)*vs)
class _nothing:
    def __enter__(self): pass
    def __exit__(self, *a): pass

# ---------------- checking: the share of cells (inside a 2-cell border) whose error is too large; classes (d8, suitability) may differ only at near-ties
RTOL = {"spectral": 2e-4, "focal": 1e-5, "downsample": 1e-5, "upsample": 1e-5, "d8": 0, "curvature": 2e-3, "suitability": 1e-4}
SHARE = {"d8": 1e-4, "suitability": 1e-4, "spectral": 5e-4}       # 32-bit sums can turn a near-tie or a cell on a class limit either way; EVI's denominator can be almost 0
def wrong(task, got, want):
    import numpy as np
    if isinstance(want, tuple): return max(wrong(task, g, w) for g, w in zip(got, want))
    got = np.asarray(got); H = want.shape[0]; bad = 0
    for a in range(2, H - 2, 512):          # in blocks of rows: whole 64-bit copies of an 16384 x 16384 map would need many GB
        b = min(a + 512, H - 2); g, w = got[a:b, 2:-2].astype("f8"), want[a:b, 2:-2]
        e = ~(np.abs(g - w) <= RTOL[task]*np.maximum(1, np.abs(w)) + (0.05 if task == "curvature" else 0))      # curvature: 0.05 / 100 m of absolute slack, for flat cells
        e &= ~((w == -9999) & np.isnan(g))          # "no signal" may be NaN instead of -9999
        bad += int(e.sum())
    return bad/max(1, (H - 4)*(want.shape[1] - 4))

def d8_wrong(got, want, z):
    """Like wrong(), but a different direction counts as right when its drop equals the best drop: tools break exact ties in different orders."""
    import numpy as np
    got = np.asarray(got); H, W = z.shape; ys, xs = np.nonzero(got[2:-2, 2:-2] != want[2:-2, 2:-2]); ys += 2; xs += 2
    step = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
    def drop(code):
        dy = np.array([step.get(int(c), (0, 0))[0] for c in code], dtype=np.int64); dx = np.array([step.get(int(c), (0, 0))[1] for c in code], dtype=np.int64)
        return (z[ys, xs].astype("f8") - z[ys + dy, xs + dx])/np.where(dy*dx != 0, np.sqrt(2), 1.0)
    tie = (got[ys, xs] != 0) & (want[ys, xs] != 0) & (np.abs(drop(got[ys, xs]) - drop(want[ys, xs])) <= 1e-6*np.maximum(1, np.abs(drop(want[ys, xs]))))
    return float((~tie).sum())/((H - 4)*(W - 4))

# ---------------- engines: each yields its version, then {task: {name: (run and wait, get the result)}}
def nova_cpu(D, tasks):
    import numpy as np, nova
    yield "Nova (CPU, C with OpenMP)"; prog = nova.load(ROOT + "/examples/analysis.nova"); out = {}
    for t, (name, args, outs) in nova_calls(D, tasks).items():
        f = prog[name]; f.tune(*args, reps=3); out[t] = {"Nova, CPU": (lambda f=f, a=args: f(*a), lambda o=outs: o[0] if len(o) == 1 else tuple(o))}
    yield out
def nova_calls(D, tasks):
    import numpy as np
    z = D["z"]; H, W = z.shape; o = lambda *s, t="f4": np.zeros(s or (H, W), t); calls = {}
    for t in tasks:
        if t == "spectral": outs = [o() for _ in range(4)]; calls[t] = ("spectral", (D["blue"], D["green"], D["red"], D["nir"], D["swir"], *outs), outs)
        if t == "focal": outs = [o() for _ in range(3)]; calls[t] = ("focal_stats", (z, *outs), outs)
        if t == "downsample": outs = [o(H//2, W//2)]; calls[t] = ("downsample", (z, *outs), outs)
        if t == "upsample": outs = [o(2*H, 2*W)]; calls[t] = ("upsample", (z, *outs), outs)
        if t == "d8": outs = [o(t="u1")]; calls[t] = ("flow_direction", (z, *outs), outs)
        if t == "curvature": outs = [o() for _ in range(3)]; calls[t] = ("curvatures", (z, CELL, *outs), outs)
        if t == "suitability": outs = [o()]; calls[t] = ("suitability", (z, D["red"], D["nir"], CELL, *outs), outs)
    return calls

def nova_gpu(D, tasks):
    import nova, nova_gpu as NG
    yield "Nova (GPU)"; gpu = NG.Gpu(cublas=False); prog = nova.load(ROOT + "/examples/analysis.nova")
    for t, (name, args, outs) in nova_calls(D, tasks).items():          # one task at a time, and its GPU memory is freed before the next
        p = NG.GpuPipeline(gpu, prog[name].P); p.tune(*args)
        with p.bind(*args) as b:
            b.upload(); yield {t: {"Nova, GPU": (b.run, lambda b=b, o=outs: (b.download(), o[0] if len(o) == 1 else tuple(o))[1])}}
        p.close()

def gdal(D, tasks):
    import numpy as np
    from osgeo import gdal as G
    from osgeo_utils.gdal_calc import Calc
    G.UseExceptions(); yield f"GDAL {G.__version__} (gdal_calc.py, gdal.Translate, gdaldem)"; z = D["z"]; H, W = z.shape; keep = {}; out = {}
    def mem(a, t=G.GDT_Float32):
        d = G.GetDriverByName("MEM").Create("", a.shape[1], a.shape[0], 1, t); d.SetGeoTransform((0, CELL, 0, 0, 0, -CELL)); d.GetRasterBand(1).WriteArray(a); return d
    dz = mem(z); B = {k: mem(D[k], G.GDT_UInt16) for k in ("blue", "green", "red", "nir", "swir") if k in D}
    get = lambda k: (lambda: keep[k].ReadAsArray() if not isinstance(keep[k], list) else tuple(x.ReadAsArray() for x in keep[k]))
    R = lambda L: f"({L}.astype(numpy.float32)*numpy.float32(0.0001))"; A, B_, C = R("A"), R("B"), R("C")
    if "spectral" in tasks:
        e = f"({B_} + 6*{C} - numpy.float32(7.5)*{A} + 1)"          # A blue, B nir, C red
        sx = [(f"numpy.where({A} + {B_} == 0, -9999, ({A} - {B_})/({A} + {B_}))", ("green", "nir")),
              (f"numpy.float32(1.5)*({A} - {B_})/({A} + {B_} + numpy.float32(0.5))", ("nir", "red")),
              (f"numpy.where({e} == 0, -9999, numpy.float32(2.5)*({B_} - {C})/{e})", ("blue", "nir", "red")),
              (f"numpy.where({A} + {B_} == 0, -9999, ({A} - {B_})/({A} + {B_}))", ("nir", "swir"))]
        def spectral(): keep["s"] = [Calc(calc=c, outfile="", format="MEM", type="Float32", quiet=True, **{k: B[n] for k, n in zip("ABC", names)}) for c, names in sx]
        out["spectral"] = {"gdal_calc.py, 4 runs": (spectral, get("s"))}
    if "downsample" in tasks:
        def down(): keep["d"] = G.Translate("", dz, format="MEM", width=W//2, height=H//2, resampleAlg="average")
        out["downsample"] = {"gdal.Translate (average)": (down, get("d"))}
    if "upsample" in tasks:
        def up(): keep["u"] = G.Translate("", dz, format="MEM", width=2*W, height=2*H, resampleAlg="bilinear")
        out["upsample"] = {"gdal.Translate (bilinear)": (up, get("u"))}
    if "suitability" in tasks:
        ex = ("numpy.where(A > 30, 0, numpy.float32(0.5)*numpy.select([A < 5, A < 10, A < 15, A < 25], [5, 4, 3, 2], 1) + numpy.float32(0.3)*numpy.select([B < 200, B < 600, B < 1000], [2, 5, 3], 1)"
              " + numpy.float32(0.2)*numpy.select([V < 0.1, V < 0.3, V < 0.6], [1, 3, 5], 2))").replace("V", "numpy.where(D.astype(numpy.float32) + C == 0, 0, (D.astype(numpy.float32) - C)/(D.astype(numpy.float32) + C))")
        def suit():
            s = G.DEMProcessing("", dz, "slope", format="MEM", computeEdges=True)
            keep["t"] = Calc(calc=ex, A=s, B=dz, C=B["red"], D=B["nir"], outfile="", format="MEM", type="Float32", quiet=True)
        out["suitability"] = {"gdaldem slope, then gdal_calc.py": (suit, get("t"))}
    yield out

def terrio(D, tasks):
    """terrio (terrio.dev): a GDAL-like library in Rust, all cores. Rasters made from the arrays in memory; reading the result back is not timed, as for GDAL."""
    import numpy as np, terrio as T
    yield f"terrio {T.__version__} (Rust, all cores)"; z = D["z"]; keep = {}; out = {}
    mem = lambda a: T.Raster.from_array(a, transform=(0, CELL, 0, 0, 0, -CELL), crs="EPSG:32632")
    dz = mem(z); B = {k: mem(D[k]) for k in ("blue", "green", "red", "nir", "swir") if k in D}
    get = lambda k: (lambda: keep[k].read(1) if keep[k].count == 1 else tuple(keep[k].read(i + 1) for i in range(keep[k].count)))
    R = lambda L: f"({L}.astype(numpy.float32)*numpy.float32(0.0001))"; Bl, G_, Re, N, S = R("BL"), R("GR"), R("RE"), R("NI"), R("SW")
    if "spectral" in tasks:
        e = f"({N} + 6*{Re} - numpy.float32(7.5)*{Bl} + 1)"
        ex = [f"numpy.where({G_} + {N} == 0, -9999, ({G_} - {N})/({G_} + {N}))", f"numpy.float32(1.5)*({N} - {Re})/({N} + {Re} + numpy.float32(0.5))",
              f"numpy.where({e} == 0, -9999, numpy.float32(2.5)*({N} - {Re})/{e})", f"numpy.where({N} + {S} == 0, -9999, ({N} - {S})/({N} + {S}))"]
        def spectral(): keep["s"] = T.calc(ex, type="Float32", BL=B["blue"], GR=B["green"], RE=B["red"], NI=B["nir"], SW=B["swir"])
        out["spectral"] = {"terrio calc (4 bands, one call)": (spectral, get("s"))}
    H, W = z.shape
    if "downsample" in tasks:
        def down(): keep["d"] = T.translate(dz, outsize=(W//2, H//2), resampling="average")
        out["downsample"] = {"terrio translate (average)": (down, get("d"))}
    if "upsample" in tasks:
        def up(): keep["u"] = T.translate(dz, outsize=(2*W, 2*H), resampling="bilinear")
        out["upsample"] = {"terrio translate (bilinear)": (up, get("u"))}
    if "suitability" in tasks:
        sel = lambda x, cut, val, other: "".join(f"numpy.where({x} < {c}, {v}, " for c, v in zip(cut, val)) + str(other) + ")"*len(cut)      # numpy.select, which terrio's calc lacks
        V = "numpy.where(D.astype(numpy.float32) + C == 0, 0, (D.astype(numpy.float32) - C)/(D.astype(numpy.float32) + C))"
        ex = (f"numpy.where(A > 30, 0, numpy.float32(0.5)*{sel('A', (5, 10, 15, 25), (5, 4, 3, 2), 1)} + numpy.float32(0.3)*{sel('B', (200, 600, 1000), (2, 5, 3), 1)}"
              f" + numpy.float32(0.2)*{sel(V, (0.1, 0.3, 0.6), (1, 3, 5), 2)})")
        def suit(): keep["t"] = T.calc(ex, type="Float32", A=T.dem(dz, "slope", compute_edges=True), B=dz, C=B["red"], D=B["nir"])
        out["suitability"] = {"terrio dem slope, then calc": (suit, get("t"))}
    yield out

def numpy(D, tasks):
    import numpy as np
    yield f"NumPy {np.__version__} (array expressions, 32-bit)"; keep = {}
    def one(t):
        def run(): keep.clear(); keep[t] = calc(np, D, t, np.float32)
        return run, lambda: keep[t]
    yield {t: {"NumPy": one(t)} for t in tasks}

def scipy(D, tasks):
    import numpy as np, scipy as S
    from scipy import ndimage as nd
    yield f"SciPy {S.__version__} (scipy.ndimage)"; z = D["z"]; keep = {}; out = {}
    if "focal" in tasks:
        def focal(): keep["f"] = (nd.uniform_filter(z, 5, mode="nearest"), nd.minimum_filter(z, 5, mode="nearest"), nd.maximum_filter(z, 5, mode="nearest"))
        out["focal"] = {"SciPy ndimage (uniform, minimum and maximum filters)": (focal, lambda: keep["f"])}
    if "upsample" in tasks:
        def up(): keep["u"] = nd.zoom(z, 2, order=1, mode="nearest", grid_mode=True)
        out["upsample"] = {"SciPy ndimage.zoom (order 1)": (up, lambda: keep["u"])}
    yield out

def opencv(D, tasks):
    import numpy as np, cv2
    yield f"OpenCV {cv2.__version__} ({cv2.getNumThreads()} threads)"; z = D["z"]; H, W = z.shape; keep = {}; out = {}; k = np.ones((5, 5), np.uint8)
    if "focal" in tasks:
        def focal(): keep["f"] = (cv2.blur(z, (5, 5), borderType=cv2.BORDER_REPLICATE), cv2.erode(z, k, borderType=cv2.BORDER_REPLICATE), cv2.dilate(z, k, borderType=cv2.BORDER_REPLICATE))
        out["focal"] = {"OpenCV (blur, erode and dilate)": (focal, lambda: keep["f"])}
    if "downsample" in tasks:
        def down(): keep["d"] = cv2.resize(z, (W//2, H//2), interpolation=cv2.INTER_AREA)
        out["downsample"] = {"OpenCV resize (INTER_AREA)": (down, lambda: keep["d"])}
    if "upsample" in tasks:
        def up(): keep["u"] = cv2.resize(z, (2*W, 2*H), interpolation=cv2.INTER_LINEAR)
        out["upsample"] = {"OpenCV resize (INTER_LINEAR)": (up, lambda: keep["u"])}
    yield out

def cupy(D, tasks):
    import numpy as np, cupy as cp
    from cupyx.scipy import ndimage as nd
    yield f"CuPy {cp.__version__}"; G = {k: cp.asarray(v) for k, v in D.items() if k != "z" or tasks != ["spectral"]}; keep = {}; wait = cp.cuda.Device().synchronize
    get = lambda t: (lambda: tuple(cp.asnumpy(x) for x in keep[t]) if isinstance(keep[t], tuple) else cp.asnumpy(keep[t]))
    def one(t):
        def run(): keep.clear(); cp.get_default_memory_pool().free_all_blocks(); keep[t] = calc(cp, G, t, np.float32); wait()
        return run, get(t)
    out = {t: {"CuPy, array expressions": one(t)} for t in tasks}
    if "focal" in tasks:
        z = G["z"]
        def focal(): keep["f2"] = (nd.uniform_filter(z, 5, mode="nearest"), nd.minimum_filter(z, 5, mode="nearest"), nd.maximum_filter(z, 5, mode="nearest")); wait()
        out["focal"]["CuPy, cupyx.scipy.ndimage filters"] = (focal, get("f2"))
    yield out

def numba(D, tasks):
    import numpy as np, numba as nb
    yield f"Numba {nb.__version__} (all cores)"; keep = {}; out = {}; z = D["z"]; H, W = z.shape; f4 = np.float32
    @nb.njit
    def at(a, y, x): return a[min(max(y, 0), a.shape[0] - 1), min(max(x, 0), a.shape[1] - 1)]
    if "spectral" in tasks:
        @nb.njit(parallel=True, cache=True)
        def spectral(bl, gr, re, ni, sw, o1, o2, o3, o4):
            for y in nb.prange(bl.shape[0]):
                for x in range(bl.shape[1]):
                    b, g, r, n, s = f4(bl[y, x])*f4(1e-4), f4(gr[y, x])*f4(1e-4), f4(re[y, x])*f4(1e-4), f4(ni[y, x])*f4(1e-4), f4(sw[y, x])*f4(1e-4)
                    o1[y, x] = -9999 if g + n == 0 else (g - n)/(g + n); o2[y, x] = f4(1.5)*(n - r)/(n + r + f4(0.5))
                    e = n + f4(6)*r - f4(7.5)*b + f4(1); o3[y, x] = -9999 if e == 0 else f4(2.5)*(n - r)/e; o4[y, x] = -9999 if n + s == 0 else (n - s)/(n + s)
        osp = [np.zeros_like(z) for _ in range(4)]; asp = (D["blue"], D["green"], D["red"], D["nir"], D["swir"], *osp)
        out["spectral"] = {"Numba": (lambda: spectral(*asp), lambda: tuple(osp))}
    if "focal" in tasks:
        @nb.njit(parallel=True, cache=True)
        def focal(z, m, lo, hi):
            for y in nb.prange(z.shape[0]):
                for x in range(z.shape[1]):
                    s = f4(0); a = b = at(z, y - 2, x - 2)
                    for j in range(-2, 3):
                        for k in range(-2, 3): v = at(z, y + j, x + k); s += v; a = min(a, v); b = max(b, v)
                    m[y, x] = s*f4(0.04); lo[y, x] = a; hi[y, x] = b
        ofo = [np.zeros_like(z) for _ in range(3)]; out["focal"] = {"Numba": (lambda: focal(z, *ofo), lambda: tuple(ofo))}
    if "downsample" in tasks:
        @nb.njit(parallel=True, cache=True)
        def down(z, o):
            for y in nb.prange(o.shape[0]):
                for x in range(o.shape[1]): o[y, x] = ((z[2*y, 2*x] + z[2*y, 2*x + 1]) + (z[2*y + 1, 2*x] + z[2*y + 1, 2*x + 1]))*f4(0.25)
        od = np.zeros((H//2, W//2), "f4"); out["downsample"] = {"Numba": (lambda: down(z, od), lambda: od)}
    if "upsample" in tasks:
        @nb.njit(parallel=True, cache=True)
        def up(z, o):
            for y in nb.prange(o.shape[0]):
                fy = f4(y)*f4(0.5) - f4(0.25); r = int(math.floor(fy)); ty = fy - f4(math.floor(fy))
                for x in range(o.shape[1]):
                    fx = f4(x)*f4(0.5) - f4(0.25); c = int(math.floor(fx)); tx = fx - f4(math.floor(fx))
                    top = at(z, r, c) + (at(z, r, c + 1) - at(z, r, c))*tx; low = at(z, r + 1, c) + (at(z, r + 1, c + 1) - at(z, r + 1, c))*tx; o[y, x] = top + (low - top)*ty
        ou = np.zeros((2*H, 2*W), "f4"); out["upsample"] = {"Numba": (lambda: up(z, ou), lambda: ou)}
    if "d8" in tasks:
        @nb.njit(parallel=True, cache=True)
        def d8(z, o):
            H, W = z.shape; s = f4(0.70710678)
            for y in nb.prange(H):
                u, v = max(y - 1, 0), min(y + 1, H - 1)
                for x in range(W):
                    l, r = max(x - 1, 0), min(x + 1, W - 1); c = z[y, x]
                    d = (c - z[y, r], (c - z[v, r])*s, c - z[v, x], (c - z[v, l])*s, c - z[y, l], (c - z[u, l])*s, c - z[u, x], (c - z[u, r])*s)
                    best = d[0]; code = 1
                    if d[1] > best: best = d[1]; code = 2
                    if d[2] > best: best = d[2]; code = 4
                    if d[3] > best: best = d[3]; code = 8
                    if d[4] > best: best = d[4]; code = 16
                    if d[5] > best: best = d[5]; code = 32
                    if d[6] > best: best = d[6]; code = 64
                    if d[7] > best: best = d[7]; code = 128
                    o[y, x] = code if best > 0 else 0
        o8 = np.zeros(z.shape, "u1"); out["d8"] = {"Numba": (lambda: d8(z, o8), lambda: o8)}
    if "curvature" in tasks:
        @nb.njit(parallel=True, cache=True)
        def curv(z, cell, t, p, q):
            H, W = z.shape; l2 = cell*cell
            for y in nb.prange(H):
                u, v = max(y - 1, 0), min(y + 1, H - 1)
                for x in range(W):
                    l, r = max(x - 1, 0), min(x + 1, W - 1); c = z[y, x]
                    d = ((z[y, l] + z[y, r])*f4(0.5) - c)/l2; e = ((z[u, x] + z[v, x])*f4(0.5) - c)/l2
                    f = ((z[u, r] + z[v, l]) - (z[u, l] + z[v, r]))/(f4(4)*l2)
                    g = (z[y, r] - z[y, l])/(f4(2)*cell); h = (z[u, x] - z[v, x])/(f4(2)*cell); s = g*g + h*h
                    t[y, x] = f4(-200)*(d + e)
                    p[y, x] = f4(0) if s == 0 else f4(-200)*(d*g*g + e*h*h + f*g*h)/s
                    q[y, x] = f4(0) if s == 0 else f4(200)*(d*h*h + e*g*g - f*g*h)/s
        oc = [np.zeros_like(z) for _ in range(3)]; out["curvature"] = {"Numba": (lambda: curv(z, f4(CELL), *oc), lambda: tuple(oc))}
    if "suitability" in tasks:
        @nb.njit(parallel=True, cache=True)
        def suit(z, red, nir, cell, o):
            H, W = z.shape
            for y in nb.prange(H):
                u, v = max(y - 1, 0), min(y + 1, H - 1)
                for x in range(W):
                    l, r = max(x - 1, 0), min(x + 1, W - 1)
                    gx = ((z[u, r] + f4(2)*z[y, r] + z[v, r]) - (z[u, l] + f4(2)*z[y, l] + z[v, l]))/(f4(8)*cell)
                    gy = ((z[v, l] + f4(2)*z[v, x] + z[v, r]) - (z[u, l] + f4(2)*z[u, x] + z[u, r]))/(f4(8)*cell)
                    sl = math.atan(math.sqrt(gx*gx + gy*gy))*f4(57.29578); el = z[y, x]; rr = f4(red[y, x]); n = f4(nir[y, x]); w = f4(0) if n + rr == 0 else (n - rr)/(n + rr)
                    ss = 5 if sl < 5 else 4 if sl < 10 else 3 if sl < 15 else 2 if sl < 25 else 1
                    es = 2 if el < 200 else 5 if el < 600 else 3 if el < 1000 else 1
                    vs = 1 if w < 0.1 else 3 if w < 0.3 else 5 if w < 0.6 else 2
                    o[y, x] = f4(0) if sl > 30 else f4(0.5)*ss + f4(0.3)*es + f4(0.2)*vs
        os_ = np.zeros_like(z); out["suitability"] = {"Numba": (lambda: suit(z, D["red"], D["nir"], f4(CELL), os_), lambda: os_)}
    yield out

def xrspatial_cpu(D, tasks): yield from xrspatial(D, tasks, False)
def xrspatial_gpu(D, tasks): yield from xrspatial(D, tasks, True)
def xrspatial(D, tasks, gpu):
    import numpy as np, xarray as xr, xrspatial as X
    from xrspatial import multispectral as M, focal as F
    xp = __import__("cupy") if gpu else np; wait = (lambda: xp.cuda.Device().synchronize()) if gpu else (lambda: None)
    yield f"xarray-spatial {X.__version__} ({'GPU, CuPy' if gpu else 'CPU, Numba'})"; keep = {}; out = {}; name = "xarray-spatial, " + ("GPU" if gpu else "CPU")
    host = lambda a: a.get() if gpu else a
    def da(a): return xr.DataArray(xp.asarray(a), dims=("y", "x"), coords=dict(y=np.arange(a.shape[0])*-CELL, x=np.arange(a.shape[1])*CELL))
    z = da(D["z"]) if tasks != ["spectral"] else None; bands = {k: da(D[k]) for k in ("blue", "green", "red", "nir", "swir") if k in D and "spectral" in tasks}
    get = lambda t: (lambda: tuple(np.asarray(host(x.data)) for x in keep[t]) if isinstance(keep[t], tuple) else np.asarray(host(keep[t].data)))
    if "spectral" in tasks:
        def spectral():
            b, g, r, n, s = (x*np.float32(1e-4) for x in (bands[k] for k in ("blue", "green", "red", "nir", "swir")))       # reflectance, like the others
            keep["s"] = (X.ndwi(g, n), X.savi(n, r, soil_factor=0.5), X.evi(n, r, b), X.nbr(n, s)); [x.data for x in keep["s"]]; wait()
        out["spectral"] = {name: (spectral, get("s"))}
    if "focal" in tasks:
        k = np.ones((5, 5))
        def focal(): keep["f"] = F.focal_stats(z, k, stats_funcs=["mean", "min", "max"], boundary="nearest"); keep["f"].data; wait()
        out["focal"] = {name: (focal, lambda: tuple(np.asarray(host(keep["f"].data[i])) for i in range(3)))}
    if "downsample" in tasks:
        def down(): keep["d"] = X.resample(z, scale_factor=0.5, method="average"); keep["d"].data; wait()
        out["downsample"] = {name: (down, get("d"))}
    if "upsample" in tasks:
        def up(): keep["u"] = X.resample(z, scale_factor=2.0, method="bilinear"); keep["u"].data; wait()
        out["upsample"] = {name: (up, get("u"))}
    if "d8" in tasks:
        def d8(): keep["8"] = X.flow_direction(z, boundary="nearest"); keep["8"].data; wait()
        out["d8"] = {name: (d8, lambda: np.nan_to_num(np.asarray(host(keep["8"].data))).astype("u1"))}
    if "curvature" in tasks:
        def curv(): keep["c"] = X.curvature(z, boundary="nearest"); keep["c"].data; wait()
        out["curvature"] = {name + " (total only)": (curv, get("c"))}
    yield out

def pysheds(D, tasks):
    import numpy as np, pysheds as P
    from pysheds.view import Raster, ViewFinder
    from pysheds.grid import Grid
    yield f"pysheds {P.__version__}"; keep = {}
    if "d8" not in tasks: yield {}; return
    z = D["z"].astype("f8")       # pysheds works in 64-bit
    vf = ViewFinder(affine=__import__("affine").Affine(CELL, 0, 0, 0, -CELL, 0), shape=z.shape, nodata=np.nan); dem = Raster(z, viewfinder=vf); grid = Grid(viewfinder=vf)
    dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
    def d8(): keep["8"] = grid.flowdir(dem, dirmap=dirmap, flats=0, pits=0, nodata_out=np.uint8(0))
    yield {"d8": {"pysheds flowdir (64-bit)": (d8, lambda: np.asarray(keep["8"]).astype("u1"))}}

# ---------------- running
def worker(engine, case, tasks):
    import numpy as np
    side = SIDES[case]; f = np.load(f"{WORK}/analysis{TAG}{side}.npz"); kept = {}
    need = {"z"} | ({"blue", "green", "red", "nir", "swir"} if "spectral" in tasks else set()) | ({"red", "nir"} if "suitability" in tasks else set())
    D = {k: f[k] for k in need}          # only what these tasks read: at 8192 x 8192 the bands take 670 MB
    def answer(t):          # only one task's 64-bit answer in memory at a time: at 8192 x 8192 they take several GB together
        if t not in kept:
            kept.clear(); a = np.load(f"{WORK}/analysis_ans_{t}{TAG}{side}.npz"); kept[t] = a["a0"] if len(a.files) == 1 else tuple(a[f"a{i}"] for i in range(len(a.files)))
        return kept[t]
    g = globals()[engine](D, tasks); print(json.dumps(dict(version=next(g))), flush=True)
    for found in g:
        for task, versions in found.items():
            for who, (run, get) in versions.items():
                try:
                    run(); w = answer(task)
                    if who.endswith("(total only)"): w = w[0]
                    got = get(); d = wrong(task, got, w) if task != "d8" else d8_wrong(got, w, D["z"])
                    if d > SHARE.get(task, 0): print(json.dumps(dict(task=task, who=who, bad=d)), flush=True); continue
                    t = [clock(run) for _ in range(3)]
                    while sum(t) < 1.5 and len(t) < 15: t.append(clock(run))
                    print(json.dumps(dict(task=task, who=who, ms=statistics.median(t)*1e3, off=d)), flush=True)
                except Exception as e: print(json.dumps(dict(task=task, who=who, error=f"{type(e).__name__}: {str(e)[:200]}")), flush=True)

def main():
    import numpy as np
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2); tasks = [t for t in TASKS if t in sys.argv] or TASKS; names = {}
    sides = next(([int(x) for x in a[6:].split(",")] for a in sys.argv if a.startswith("sides=")), SIDES)
    only = next((a[8:].split(",") for a in sys.argv if a.startswith("engines=")), None)
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for case, side in enumerate(SIDES):
        if side not in sides: continue
        files = [f"{WORK}/analysis{TAG}{side}.npz"] + [f"{WORK}/analysis_ans_{t}{TAG}{side}.npz" for t in tasks]
        if not all(os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(__file__) for f in files):        # the data and answers only change with this file
            D = make_data(side); np.savez(files[0], **D)
            for t in tasks:
                a = calc(np, D, t, np.float64); a = a if isinstance(a, tuple) else (a,); np.savez(f"{WORK}/analysis_ans_{t}{TAG}{side}.npz", **{f"a{i}": x for i, x in enumerate(a)}); del a
            del D
        got = {}; notes = {}
        for rnd in range(rounds):
            for e, py in ENGINES[::-1 if rnd % 2 else 1]:
                if only and e not in only: continue
                for task in tasks:          # one process per tool and task: only that task's data is in memory (CPU and GPU)
                    cap = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={CAP}", "-p", "MemorySwapMax=0"] if CAP else []        # a tool that needs more stops alone
                    p = subprocess.run(cap + [py, __file__, "worker", e, str(case), task], capture_output=True, text=True)
                    if p.returncode in (-9, 137): notes.setdefault(task, {})[e] = f"stopped: needed more than {CAP} of memory"
                    elif p.returncode: notes.setdefault(task, {})[e] = "failed: " + (p.stderr.strip().splitlines() or ['?'])[-1][:200]
                    for l in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")):
                        if "ms" in l: got.setdefault(l["task"], {}).setdefault(l["who"], []).append(l["ms"])
                        elif "task" in l: notes.setdefault(l["task"], {})[l["who"]] = f"wrong in {l['bad']:.2%} of cells" if "bad" in l else l["error"]
                        else: names[e] = l["version"]
        for task in tasks:
            g = got.get(task, {}); print(f"\n{task}, {side} x {side} cells")
            if g: best = min(statistics.mean(v) for v in g.values())
            for who, v in sorted(g.items(), key=lambda q: statistics.mean(q[1])): m = statistics.mean(v); print(f"  {who:62s}{m:10.2f} ms  {m/best:6.2f}x the best   (rounds {', '.join('%.2f' % x for x in v)})")
            for who, why in notes.get(task, {}).items(): print(f"  {who:62s} not timed: {why}")
            sys.stdout.flush()
    print("\n" + "\n".join(sorted(set(names.values()))))
if __name__ == "__main__": worker(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")) if sys.argv[1:2] == ["worker"] else main()
