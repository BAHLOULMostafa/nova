"""by_tiles: data larger than memory, part by part. Run: python3 tests/test_tiles.py       (the GeoTIFF and GPU parts are skipped without GDAL or a GPU)
Every example program and random programs must give the same result in parts as at once: whole numbers, max= and min= exactly, decimals up to rounding."""
import glob, itertools, os, random, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_WAIT_POLICY", "passive"); os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import nova, nova_tiles
from nova_tiles import Raster, reach
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
def refuses(kind, f, words, what):
    try: f()
    except kind as e: ok(words in str(e), f"{what}: the message is '{e}'")
    else: ok(False, f"{what}: not refused")
def same(a, b): return np.array_equal(a, b) if a.dtype.kind in "iu" else np.allclose(a.astype("f8"), b.astype("f8"), rtol=2e-5 if a.dtype != "f2" else 4e-3, atol=2e-5, equal_nan=True)

# ---- 1. how far results look
ex = {os.path.basename(p)[:-5]: nova.load(p) for p in sorted(glob.glob(ROOT + "/examples/*.nova")) if "unsafe" not in p}
for f, p, halo in (("terrain", "relief", 1), ("terrain", "terrain", 3), ("geo", "tri_map", 1), ("analysis", "focal_stats", 2), ("geo", "ndvi_map", 0), ("image", "edges", 3), ("zonal", "ndvi_by_zone", 0)):
    ok(reach(ex[f].pipelines[p]).halo == {"H": (halo, halo), "W": (halo, halo)}, f"{p} looks {halo} cells far")
ok(set(reach(ex["image"].pipelines["matmul"]).halo) == {"N", "M"} and set(reach(ex["ai"].pipelines["softmax"]).halo) == {"N"}, "matrices are cut along rows and columns, softmax along rows")
def P(body, params="a: Gpu[f32, H, W], o: mut Gpu[f32, H, W]", call="a, o"): return nova.Program(f"kernel k({params}) {{ {body} }}\npipeline p({params}) {{ k({call}) }}")["p"]
r = reach(P("o[y, x] = a.edge[y-4, x] + a.edge[y+1, x+2]").P).halo; ok(r == {"H": (4, 1), "W": (0, 2)}, f"before and after are kept apart: {r}")
r = reach(P("let q = y + 2 o[y, x] = sum(k in 0..5) a.edge[q - k, x]").P).halo; ok(r["H"] == (2, 2), f"through a let and a short sum: {r}")
for body, sizes, words in (("o[y, x] = a[y, x] + f32(y)", "H", "position 'y'"), ("o[y, x] = a[y, x] / f32(W)", "W", "size 'W'"), ("o[y, x] = a.edge[2*y, x]", "H", "fixed distance"), ("o[y, x] = a[0, x]", "H", "fixed distance"),
                           ("o[y, x] = a.edge[i32(a[y, x]), x]", "H", "fixed distance"), ("o[y, x] = sum(k in 0..W) a[y, k]", "W", "all of it"), ("o[y, x] = a.edge[x, y]", "HW", "fixed distance"), ("o[y, x] = a.edge[H - 1 - y, x]", "H", "fixed distance")):
    f = P(body); r = reach(f.P); ok(set(r.why) == set(sizes) and any(words in w for w in r.why.values()), f"{body}: {r.why}")
    z = np.ones((9, 9), "f4"); refuses(ValueError, lambda: f.by_tiles(z, z.copy(), tile={sizes[0]: 4}), "can't be cut along " + sizes[0], body)
sq = nova.Program("kernel k(a: Gpu[f32, N, N], o: mut Gpu[f32, N, N]) { o[y, x] = a[y, x] }\npipeline p(a: Gpu[f32, N, N], o: mut Gpu[f32, N, N]) { k(a, o) }")["p"]; ok("twice" in reach(sq.P).why["N"], "one size used twice")
two = nova.Program("""kernel slope(a: Gpu[f32, H, W], s: mut Gpu[f32, H, W]) { s[y, x] = a.edge[y+1, x] - a[y, x] }
kernel add(s: Gpu[f32, H, W], n: mut Gpu[i32, B]) { n[i32(s[y, x])] += 1 }
pipeline p(a: Gpu[f32, H, W], n: mut Gpu[i32, B]) { let s: Gpu[f32, H, W] slope(a, s) add(s, n) }""")["p"]
r = reach(two.P); ok("count twice" in r.why["H"] and r.halo == {"W": (0, 0)}, f"adding up values that look at their neighbours: {r.why}")
ok("later step" in reach(ex["lidar"].pipelines["surfaces"]).why["N"], "a step after an adding step")

# ---- 2. every example program, whole and in parts
SIZE = dict(H=37, W=50, N=41, M=23, K=17, Z=9, B=12, C=8, G=65, R=30, H2=18, W2=25); rng = np.random.default_rng(5); done = []
def arguments(p):
    a = []
    for n, t in p.params.items():
        if isinstance(t, str): a.append(1.5 if t in nova.FLOATS else 1); continue
        sh = [d if isinstance(d, int) else SIZE[d] for d in t.dims]; ty = nova.np_dtype(t.elem)
        a.append(np.full(sh, 3, ty) if t.mut else (rng.random(sh)*20 - 2).astype(ty) if ty.kind == "f" else rng.integers(0, 12, sh).astype(ty))
    return a
def compare(run, p, tiles, what):
    a = arguments(p); names = list(p.params); outs = [i for i, t in enumerate(p.params.values()) if not isinstance(t, str) and t.mut]; run(*a); want = {i: a[i].copy() for i in outs}
    for tile in tiles:
        for i in outs: a[i][...] = 7
        run.by_tiles(*a, tile=tile)
        for i in outs: ok(same(a[i], want[i]), f"{what}, {names[i]}, parts {tile}")
def cuts(p):
    h = list(reach(p).halo); return [{d: s for d, s in zip(h, c)} for c in ([1]*3, [7, 5, 3], [16, 64, 9], [64, 11, 64], [1000]*3)] + [{h[0]: 10}] if h else []
for f, prog in ex.items():
    for n, p in prog.pipelines.items():
        if "bf16" in n or "cell_start" in str(p.params) or n.startswith("grid_distance"): continue          # bf16 needs another package; the grid programs need a real grid
        if cuts(p): compare(prog[n], p, cuts(p), f"{f}.{n}"); done.append(n)
print(f"{len(done)} example programs give the same results in parts of any size: {', '.join(done)}")

# ---- 3. random programs: chains of steps that look up to 4 cells far, in any direction
pick = random.Random(3)
def step(k, a, extra):
    terms = [f"{pick.choice(('0.5', '0.25', '-0.75'))} * {pick.choice(a)}.edge[y + {pick.randint(-4, 4)}, x + {pick.randint(-4, 4)}]".replace("+ -", "- ") for _ in range(pick.randint(1, 4))]
    if extra: terms.append(f"max(k in 0..{pick.randint(2, 4)}) a.edge[y + k, x - k]")
    return " + ".join(terms)
for i in range(30):
    n = pick.randint(1, 4); src, call = "", ""
    for k in range(n):
        reads = ["a"] + [f"t{j}" for j in range(k)]; ps = ", ".join(f"{r}: Gpu[f32, H, W]" for r in reads); out = "o" if k == n-1 else f"t{k}"
        src += f"kernel k{k}({ps}, r: mut Gpu[f32, H, W]) {{ r[y, x] = {step(k, reads, pick.random() < .4)} }}\n"; call += (f"let {out}: Gpu[f32, H, W] " if k < n-1 else "") + f"k{k}({', '.join(reads)}, {out}) "
    f = nova.Program(src + f"pipeline p(a: Gpu[f32, H, W], o: mut Gpu[f32, H, W]) {{ {call} }}")["p"]
    compare(f, f.P, [{"H": 1, "W": 1} if i < 4 else {"H": 13, "W": 50}, {"H": 6, "W": 9}, {"W": 7}], src)
print("30 random programs too")

# ---- 4. put together from parts: -0 and +0, NaN, nothing at all, counts that are too large
z = P("hi[i32(h[i])] max= a[i] lo[i32(h[i])] min= a[i]", "a: Gpu[f32, N], h: Gpu[i32, N], hi: mut Gpu[f32, M], lo: mut Gpu[f32, M]", "a, h, hi, lo")
a = np.array([-0., 0., np.nan, 0., -0., -0., 5, -3], "f4"); h = np.array([0, 0, 1, 2, 2, 3, 4, 4], "i4")
want = [np.zeros(6, "f4") for _ in range(2)]; z(a, h, *want)
for n in (1, 2, 3, 5):
    got = [np.zeros(6, "f4") for _ in range(2)]; z.by_tiles(a, h, *got, tile={"N": n}); ok(all(g.tobytes() == w.tobytes() for g, w in zip(got, want)), f"max= and min= in parts of {n}: {got} {want}")
c = P("n[0*i32(a[i])] += i32(a[i])", "a: Gpu[f32, N], n: mut Gpu[i32, M]", "a, n"); big = np.full(4, 2.0**30, "f4")
refuses(OverflowError, lambda: c.by_tiles(big, np.zeros(1, "i4"), tile={"N": 1}), "too large for i32", "a sum too large for i32"); n = np.zeros(1, "i4"); c.by_tiles(-big[:2], n, tile={"N": 1}); ok(n[0] == -2**31, "the smallest i32 is fine")
mixed = nova.Program("""kernel g(a: Gpu[f32, N], n: mut Gpu[i32, B]) { n[i32(a[i])] += 1 }
kernel h(b: Gpu[f32, M], m: mut Gpu[i32, C]) { m[i32(b[i])] += 1 }
pipeline p(a: Gpu[f32, N], b: Gpu[f32, M], n: mut Gpu[i32, B], m: mut Gpu[i32, C]) { g(a, n) h(b, m) }""")["p"]; compare(mixed, mixed.P, [{"N": 5}, {"M": 4}, {"N": 9, "M": 6}], "two separate adding steps")

# ---- 5. how to cut from the memory that may be used
t = ex["terrain"]["terrain"]; far = reach(t.P); dims = {"H": 100000, "W": 60000}
c = nova_tiles.parts(t.P, far, dims, 2**30); ok(c["W"] == 60000 and c["H"] % 256 == 0 and 256 <= c["H"] < 100000, f"whole rows first: {c}")
c = nova_tiles.parts(t.P, far, dims, 2**24); ok(c["H"] == 256 and c["W"] < 60000 and c["W"] % 256 == 0, f"then columns: {c}"); ok(nova_tiles.parts(t.P, far, {"H": 50, "W": 60}, 2**30) == {"H": 50, "W": 60}, "small data stays whole")
refuses(MemoryError, lambda: nova_tiles.parts(ex["ai"].pipelines["softmax"], reach(ex["ai"].pipelines["softmax"]), {"N": 10, "K": 10**8}, 10**6), "K = 100000000 stays whole", "one row is too large")
seen = []; a = np.zeros((900, 500), "f4"); ex["geo"]["tri_map"].by_tiles(a, a.copy(), memory=3*2**20, log=lambda i, n: seen.append((i, n))); ok(len(seen) > 1 and seen[-1][0] == seen[-1][1] == len(seen), f"log is called for every part: {seen}")

# ---- 6. wrong arguments, and errors on the way
tri = ex["geo"]["tri_map"]; a = np.random.default_rng(2).random((60, 40), "f4"); o = np.zeros_like(a)
refuses(ValueError, lambda: tri.by_tiles(a, a), "overlaps", "input and output are one array"); b = np.zeros((90, 40), "f4"); refuses(ValueError, lambda: tri.by_tiles(b[:60], b[30:]), "overlaps", "they share a part")
refuses(TypeError, lambda: tri.by_tiles(a.astype("f8"), o), "'z' must have", "another type"); refuses(TypeError, lambda: tri.by_tiles(a, o[:50]), "doesn't match", "another shape"); refuses(TypeError, lambda: tri.by_tiles(a), "takes 2", "too few")
refuses(ValueError, lambda: tri.by_tiles(a, o, tile={"Q": 3}), "not a size", "an unknown size"); refuses(ValueError, lambda: tri.by_tiles(a, o, tile={"H": 0}), "from 1", "no length")
class Slow:
    """array-like that fails at one part"""
    def __init__(self, a, bad=None): self.a, self.bad, self.shape, self.dtype = a, bad, a.shape, a.dtype
    def __getitem__(self, k):
        if k[0].start == self.bad: raise OSError("disk error")
        return self.a[k]
    def __setitem__(self, k, v):
        if k[0].start == self.bad: raise OSError("disk full")
        self.a[k] = v
tri(a, o); want = o.copy(); o[:] = 0; tri.by_tiles(Slow(a), Slow(o), tile={"H": 10}); ok(same(o, want), "any object that gives and takes parts")
for bad in (10, 50): refuses(OSError, lambda: tri.by_tiles(a, Slow(o, bad), tile={"H": 10}), "disk full", f"writing fails at row {bad}")
refuses(OSError, lambda: tri.by_tiles(Slow(a, 49), o, tile={"H": 10}), "disk error", "reading fails")

with tempfile.TemporaryDirectory() as tmp:
    # ---- 7. memory-mapped files
    f = tmp + "/a.npy"; np.save(f, a); m = np.load(f, mmap_mode="r"); q = np.lib.format.open_memmap(tmp + "/o.npy", "w+", "f4", a.shape); tri.by_tiles(m, q, tile={"H": 17, "W": 11}); q.flush(); ok(same(np.load(tmp + "/o.npy"), want), "memory-mapped files")
    w = np.load(f, mmap_mode="r+"); refuses(ValueError, lambda: tri.by_tiles(m, w), "overlaps", "two maps of one file")
    raw = tmp + "/both"; a.tofile(raw); open(raw, "ab").write(bytes(a.nbytes)); i, j = np.memmap(raw, "f4", "r", 0, a.shape), np.memmap(raw, "f4", "r+", a.nbytes, a.shape); tri.by_tiles(i, j, tile={"H": 17}); ok(same(np.array(j), want), "two separate places of one file")
    # ---- 8. GeoTIFF files
    try: Raster.gdal()
    except ImportError: print("no GDAL for Python: GeoTIFF files are skipped")
    else:
        gdal = Raster.gdal(); d = gdal.GetDriverByName("GTiff").Create(tmp + "/z.tif", 300, 290, 2, gdal.GDT_Float32, ["TILED=YES", "BLOCKXSIZE=64", "BLOCKYSIZE=64"]); d.SetGeoTransform((5e5, 30, 0, 4e6, 0, -30)); z = np.random.default_rng(4).random((290, 300), "f4")*900
        d.GetRasterBand(1).WriteArray(z*0); d.GetRasterBand(2).WriteArray(z); d.GetRasterBand(2).SetNoDataValue(-9999); d = None; want = np.zeros_like(z); tri(z, want)
        with Raster(tmp + "/z.tif", band=2) as src:
            ok(src.shape == (290, 300) and src.dtype == "f4" and src.nodata == -9999 and np.array_equal(src[5:9, 280:], z[5:9, 280:]), "a part of a band")
            with Raster.create(tmp + "/t.tif", like=src, nodata=-1) as out: tri.by_tiles(src, out, tile={"H": 100, "W": 77})
            refuses(ValueError, lambda: Raster.create(tmp + "/z.tif", like=src), "being read", "the output is the input"); refuses(ValueError, lambda: tri.by_tiles(src, Raster(tmp + "/z.tif", 1, write=True)), "overlaps", "another band of the same file")
            refuses(IndexError, lambda: src[3], "two plain ranges", "one row"); refuses(IndexError, lambda: src[::2, :], "two plain ranges", "every second row")
        with Raster(tmp + "/t.tif") as got: ok(same(got[...], want) and got.nodata == -1 and got.data.GetGeoTransform()[0] == 5e5, "a GeoTIFF from a GeoTIFF, in its place")
        e = gdal.GetDriverByName("GTiff").Create(tmp + "/c.tif", 5, 5, 1, gdal.GDT_CFloat32); e = None; refuses(TypeError, lambda: Raster(tmp + "/c.tif"), "no type for", "complex numbers"); print("GeoTIFF files too")

import nova_gpu
try: gpu = nova_gpu.Gpu(cublas=False)
except nova_gpu.GpuError as e: print(f"no GPU ({e}): its part is skipped")
else:
    for f, n in (("terrain", "terrain"), ("geo", "all_maps"), ("zonal", "zonal_stats"), ("image", "prepare"), ("image", "matmul"), ("ai", "softmax"), ("points", "height_above_ground")):
        pipe = nova_gpu.GpuPipeline(gpu, ex[f].pipelines[n]); compare(pipe, pipe.P, cuts(pipe.P)[1:5], f"GPU {n}"); pipe.close()
    pipe = nova_gpu.GpuPipeline(gpu, ex["geo"].pipelines["tri_map"]); pipe.by_tiles(a, o, memory=2**20); w = np.zeros_like(a); tri(a, w); ok(same(o, w), "GPU, cut by memory"); pipe.close(); print(f"{gpu.name}: the same")
print(f"all {passed} tile checks passed")
