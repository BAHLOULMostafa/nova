"""Run: python3 bench/terrain.py [gpu] [cpu] [gdal] [rounds=2]    Terrain maps (smoothing, slope, hillshade): Nova against other tools.
Each tool runs alone in its own process, for several rounds. Its versions are all checked against NumPy in 64-bit, and only the fastest one counts.
A time is one call from Python until the result is ready. Reading files, copies to the GPU and compiling are not included, except "copies" in the last lines.
Needs the environments of bench/others.py, plus in .venv-compare/small: pip install cupy-cuda12x "nvidia-cuda-runtime-cu12==12.4.*" "nvidia-cuda-nvrtc-cu12==12.4.*" opencv-python-headless. GDAL comes from Ubuntu (python3-gdal)."""
import json, math, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench"]
from others import WORK, big, clock, measure, small
SIZES = [(2048, 2048), (8192, 8192)] if not os.environ.get("TERRAIN_QUICK") else [(600, 600)]; CELL = 30.; A, Z = math.radians(315), math.radians(45); SUN = (math.sin(A)*math.cos(Z), math.cos(A)*math.cos(Z), math.sin(Z))
ENGINES = {"gpu": [("nova", sys.executable, {}), ("cupy", small, {}), ("taichi", small, {}), ("jax", big, {"XLA_FLAGS": f"--xla_gpu_cuda_data_dir={ROOT}/.venv-compare/cuda-jax"})],
           "cpu": [("nova", sys.executable, {}), ("numba", small, {}), ("opencv", small, {}), ("scipy", small, {})], "gdal": [("nova", sys.executable, {}), ("gdal", "/usr/bin/python3.12", {}), ("terrio", small, {})]}

def hills(shape, seed=0):
    """A made-up landscape: waves of many sizes, 0 to about 3000 metres high, with a little noise."""
    import numpy as np
    r = np.random.default_rng(seed); H, W = shape; y, x = np.arange(H, dtype="f4")[:, None], np.arange(W, dtype="f4")[None]; z = np.zeros(shape, "f4")
    for k in range(9):
        f = 2*math.pi*1.8**k/4096; a, p, q = r.random(3)*6.28; u, v = f*math.cos(a), f*math.sin(a)       # sin(ux + vy) from one row and one column, which is quick
        z += np.float32(700/1.7**k)*(np.sin(u*x + p)*np.cos(v*y + q) + np.cos(u*x + p)*np.sin(v*y + q))
    z -= z.min(); z += r.random(shape, "f4")*2; return z
def answer(z, smooth=True):
    import numpy as np
    H, W = z.shape; pad = lambda a, y, x: np.pad(a, ((y, y), (x, x)), mode="edge"); b = z.astype("f8")
    if smooth: b = pad(b, 0, 2); b = sum(b[:, k:k+W] for k in range(5))*.2; b = pad(b, 2, 0); b = sum(b[k:k+H] for k in range(5))*.2
    p = pad(b, 1, 1); s = p[:-2] + 2*p[1:-1] + p[2:]; gx = (s[:, :-2] - s[:, 2:])/(8*CELL); s = p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]; gy = (s[2:] - s[:-2])/(8*CELL); s = gx*gx + gy*gy
    return np.stack([100*np.sqrt(s), 1 + 254*np.maximum((SUN[2] + gx*SUN[0] + gy*SUN[1])/np.sqrt(1 + s), 0)]).astype("f4")

def nova_(dev, z):
    import numpy as np, nova
    name = "relief" if dev == "gdal" else "terrain"; prog = nova.load(ROOT + "/examples/terrain.nova")[name]; o = np.zeros((2, *z.shape), "f4"); args = (z, CELL, *SUN, o[0], o[1])
    yield "Nova"
    if dev != "gpu":
        first = nova.load(ROOT + "/examples/terrain.nova")[name]; yield {"Nova, not tuned": {"default": (lambda: first(*args), lambda: o)}}
        prog.tune(*args, reps=3); yield {"Nova": {str((sorted(prog.plan), prog.threads, prog.band)): (lambda: prog(*args), lambda: o)}}; return
    import gpu_kernels, nova_gpu
    gpu = nova_gpu.Gpu(cublas=False)
    for who in ("Nova, not tuned", "Nova"):
        p = nova_gpu.GpuPipeline(gpu, prog.P)
        if who == "Nova": p.tune(*args)
        with p.bind(*args) as b:
            b.upload(); yield {who: {str(p.config): (b.run, lambda: (b.download(), o)[1])}}
            if who == "Nova": yield {"Nova, with both copies": {str(p.config): (lambda: (b.upload(), b.run(), b.download()), lambda: o)}}
        p.close()

HAND = """
#define C(v, n) ((v) < 0 ? 0 : (v) >= (n) ? (n)-1 : (v))
#define AT int x = blockIdx.x*blockDim.x + threadIdx.x, y = blockIdx.y*blockDim.y + threadIdx.y; if (x >= W || y >= H) return;
__device__ __forceinline__ void last(float gx, float gy, float e, float n, float u, float* __restrict__ s, float* __restrict__ l, int i) {
  float q = gx*gx + gy*gy; s[i] = 100.f*sqrtf(q); l[i] = 1.f + 254.f*fmaxf((u + gx*e + gy*n)/sqrtf(1.f + q), 0.f); }
extern "C" __global__ void bx(const float* __restrict__ z, float* __restrict__ o, int H, int W) { AT const float* r = z + (size_t)y*W;
  o[(size_t)y*W + x] = (r[C(x-2,W)] + r[C(x-1,W)] + r[x] + r[C(x+1,W)] + r[C(x+2,W)])*.2f; }
extern "C" __global__ void by(const float* __restrict__ z, float* __restrict__ o, int H, int W) { AT
  o[y*W + x] = (z[C(y-2,H)*W + x] + z[C(y-1,H)*W + x] + z[y*W + x] + z[C(y+1,H)*W + x] + z[C(y+2,H)*W + x])*.2f; }
extern "C" __global__ void slope(const float* __restrict__ z, float* __restrict__ s, float* __restrict__ l, int H, int W, float k, float e, float n, float u) { AT
  const float *a = z + C(y-1,H)*W, *b = z + y*W, *c = z + C(y+1,H)*W; int p = C(x-1,W), q = C(x+1,W);
  last(((a[p]-a[q]) + 2.f*(b[p]-b[q]) + (c[p]-c[q]))*k, ((c[p]-a[p]) + 2.f*(c[x]-a[x]) + (c[q]-a[q]))*k, e, n, u, s, l, y*W + x); }
// smoothing down the columns, slope and light in one step: 21 values are read, and the sums of each column are shared
extern "C" __global__ void both(const float* __restrict__ z, float* __restrict__ s, float* __restrict__ l, int H, int W, float k, float e, float n, float u) { AT
  int r[7]; for (int j = 0; j < 7; j++) r[j] = C(y+j-3, H)*W; int up = C(y-1,H), dn = C(y+1,H); float v[3][3]; const int c[3] = {C(x-1,W), x, C(x+1,W)};
  if (y > 0 && y < H-1) for (int j = 0; j < 3; j++) { float t[7]; for (int i = 0; i < 7; i++) t[i] = z[r[i] + c[j]]; float m = t[2]+t[3]+t[4]; v[0][j] = (t[0]+t[1]+m)*.2f; v[1][j] = (t[1]+m+t[5])*.2f; v[2][j] = (m+t[5]+t[6])*.2f; }
  else for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) { int m = i == 0 ? up : i == 1 ? y : dn; float t = 0; for (int d = -2; d < 3; d++) t += z[C(m+d,H)*W + c[j]]; v[i][j] = t*.2f; }
  last(((v[0][0]-v[0][2]) + 2.f*(v[1][0]-v[1][2]) + (v[2][0]-v[2][2]))*k, ((v[2][0]-v[0][0]) + 2.f*(v[2][1]-v[0][1]) + (v[2][2]-v[0][2]))*k, e, n, u, s, l, y*W + x); }
"""
def cupy_(dev, z):
    import numpy as np, cupy as cp, cupyx.scipy.ndimage as nd
    yield f"CuPy {cp.__version__}"; H, W = z.shape; g = cp.asarray(z); O = cp.empty((2, H, W), "f4"); R = {}; f = np.float32; k, (e, n, u) = f(1/(8*CELL)), map(f, SUN); wait = cp.cuda.get_current_stream().synchronize; get = lambda: cp.asnumpy(O)
    def tail(gx, gy, e, n, u): s = gx*gx + gy*gy; return f(100)*cp.sqrt(s), f(1) + f(254)*cp.maximum((u + gx*e + gy*n)/cp.sqrt(f(1) + s), f(0))
    fused = cp.fuse(tail)
    def lib(t):
        b = nd.uniform_filter(g, 5, mode="nearest"); gx = nd.sobel(b, 1, mode="nearest")*-k; gy = nd.sobel(b, 0, mode="nearest")*k; O[0], O[1] = t(gx, gy, e, n, u); wait()
    def lib2(): t = cp.ones(5, "f4")/f(5); b = nd.correlate1d(nd.correlate1d(g, t, 1, mode="nearest"), t, 0, mode="nearest"); gx = nd.sobel(b, 1, mode="nearest")*-k; gy = nd.sobel(b, 0, mode="nearest")*k; O[0], O[1] = fused(gx, gy, e, n, u); wait()
    R["uniform_filter and sobel"] = lambda: lib(tail), get; R["the same, last step fused"] = lambda: lib(fused), get; R["correlate1d and sobel, fused"] = lib2, get
    m = cp.RawModule(code=HAND, options=("-use_fast_math",)); K = {x: m.get_function(x) for x in ("bx", "by", "slope", "both")}; a, b = cp.empty((H, W), "f4"), cp.empty((H, W), "f4"); i = np.int32; hand = {}
    for bl in ((32, 8), (128, 2), (64, 4), (16, 16), (256, 1), (32, 32), (128, 8)):
        G = (-(-W//bl[0]), -(-H//bl[1]))        # CuPy counts blocks here, not threads
        def three(G=G, bl=bl): K["bx"](G, bl, (g, a, i(H), i(W))); K["by"](G, bl, (a, b, i(H), i(W))); K["slope"](G, bl, (b, O[0], O[1], i(H), i(W), k, e, n, u)); wait()
        def two(G=G, bl=bl): K["bx"](G, bl, (g, a, i(H), i(W))); K["both"](G, bl, (a, O[0], O[1], i(H), i(W), k, e, n, u)); wait()
        hand[f"3 steps, block {bl}"] = three, get; hand[f"2 steps, block {bl}"] = two, get
    yield {"CuPy": R}; cp.get_default_memory_pool().free_all_blocks(); yield {"hand-written CUDA (compiled by CuPy)": hand}

def taichi_(dev, z):
    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache_file_path=WORK, log_level=ti.ERROR, fast_math=True, device_memory_GB=.2); yield f"Taichi {ti.__version__[0]}.{ti.__version__[1]}.{ti.__version__[2]}"; H, W = z.shape; V = {}; N = ti.types.ndarray(dtype=ti.f32, ndim=2); F = ti.f32
    g, a, b, s, l = (ti.ndarray(ti.f32, (H, W)) for _ in range(5)); g.from_numpy(z)
    @ti.func
    def cl(v, n): return ti.min(ti.max(v, 0), n-1)
    @ti.func
    def out(s: ti.template(), l: ti.template(), y, x, gx, gy, e, n, u): q = gx*gx + gy*gy; s[y, x] = 100.*ti.sqrt(q); l[y, x] = 1. + 254.*ti.max((u + gx*e + gy*n)/ti.sqrt(1. + q), 0.)
    def make(bl):
        @ti.kernel
        def kx(z: N, o: N):
            ti.loop_config(block_dim=bl)
            for y, x in o: o[y, x] = (z[y, cl(x-2, o.shape[1])] + z[y, cl(x-1, o.shape[1])] + z[y, x] + z[y, cl(x+1, o.shape[1])] + z[y, cl(x+2, o.shape[1])])*.2
        @ti.kernel
        def ky(z: N, o: N):
            ti.loop_config(block_dim=bl)
            for y, x in o: o[y, x] = (z[cl(y-2, o.shape[0]), x] + z[cl(y-1, o.shape[0]), x] + z[y, x] + z[cl(y+1, o.shape[0]), x] + z[cl(y+2, o.shape[0]), x])*.2
        @ti.kernel
        def ks(z: N, s: N, l: N, k: F, e: F, n: F, u: F):
            ti.loop_config(block_dim=bl)
            for y, x in z:
                t, d, p, q = cl(y-1, z.shape[0]), cl(y+1, z.shape[0]), cl(x-1, z.shape[1]), cl(x+1, z.shape[1])
                out(s, l, y, x, ((z[t, p]-z[t, q]) + 2.*(z[y, p]-z[y, q]) + (z[d, p]-z[d, q]))*k, ((z[d, p]-z[t, p]) + 2.*(z[d, x]-z[t, x]) + (z[d, q]-z[t, q]))*k, e, n, u)
        @ti.kernel
        def kb(z: N, s: N, l: N, k: F, e: F, n: F, u: F):
            ti.loop_config(block_dim=bl)
            for y, x in z:
                v = ti.Matrix.zero(F, 3, 3)
                for i in ti.static(range(3)):
                    for j in ti.static(range(3)):
                        m = cl(y+i-1, z.shape[0]); c = cl(x+j-1, z.shape[1])
                        for d in ti.static(range(-2, 3)): v[i, j] += z[cl(m+d, z.shape[0]), c]*.2
                out(s, l, y, x, ((v[0, 0]-v[0, 2]) + 2.*(v[1, 0]-v[1, 2]) + (v[2, 0]-v[2, 2]))*k, ((v[2, 0]-v[0, 0]) + 2.*(v[2, 1]-v[0, 1]) + (v[2, 2]-v[0, 2]))*k, e, n, u)
        c = (1/(8*CELL), *SUN)
        return (lambda: (kx(g, a), ky(a, b), ks(b, s, l, *c), ti.sync())), (lambda: (kx(g, a), kb(a, s, l, *c), ti.sync()))
    import numpy as np
    for bl in (64, 128, 256, 512): t, w = make(bl); get = lambda: np.stack([s.to_numpy(), l.to_numpy()]); V[f"3 steps, block {bl}"] = t, get; V[f"2 steps, block {bl}"] = w, get
    yield {"Taichi": V}

def jax_(dev, z):
    import jax, jax.numpy as J, numpy as np
    from jax import lax
    yield f"JAX {jax.__version__}"; H, W = z.shape; g = J.asarray(z); keep = {}
    def pad(a, y, x): return J.pad(a, ((y, y), (x, x)), mode="edge")
    def tail(b): p = pad(b, 1, 1); s = p[:-2] + 2*p[1:-1] + p[2:]; gx = (s[:, :-2] - s[:, 2:])/(8*CELL); s = p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]; gy = (s[2:] - s[:-2])/(8*CELL); s = gx*gx + gy*gy; return 100*J.sqrt(s), 1 + 254*J.maximum((SUN[2] + gx*SUN[0] + gy*SUN[1])/J.sqrt(1 + s), 0)
    @jax.jit
    def slices(z): b = pad(z, 0, 2); b = sum(b[:, k:k+W] for k in range(5))*.2; b = pad(b, 2, 0); return tail(sum(b[k:k+H] for k in range(5))*.2)
    @jax.jit
    def window(z): return tail(lax.reduce_window(pad(z, 2, 2), 0., lax.add, (5, 5), (1, 1), "VALID")*.04)
    @jax.jit
    def index(z):
        y, x = J.arange(H), J.arange(W); Y = lambda a, d: a[J.clip(y + d, 0, H-1)]; X = lambda a, d: a[:, J.clip(x + d, 0, W-1)]; b = sum(X(z, d) for d in range(-2, 3))*.2; return tail(sum(Y(b, d) for d in range(-2, 3))*.2)
    def run(f):
        def r(): keep.clear(); keep["o"] = jax.block_until_ready(f(g))
        return r
    yield {"JAX": {n: (run(f), lambda: np.stack([np.asarray(x) for x in keep["o"]])) for n, f in (("slices", slices), ("reduce_window", window), ("index lists", index))}}

def numba_(dev, z):
    import numba as nb, numpy as np
    yield f"Numba {nb.__version__}"; f = np.float32; J = nb.njit(parallel=True, fastmath=True); FN = nb.njit(inline="always", fastmath=True); H, W = z.shape; O = np.zeros((2, H, W), "f4"); a, b = np.zeros((H, W), "f4"), np.zeros((H, W), "f4"); K = (f(1/(8*CELL)), *map(f, SUN)); T, F5, ONE, HUN, L, ZERO = map(f, (2, .2, 1, 100, 254, 0))
    @FN
    def cl(v, n): return min(max(v, 0), n-1)
    @FN
    def rowx(g, o, W):
        n = W-4; p, q, r, s, t, d = g[:n], g[1:n+1], g[2:n+2], g[3:n+3], g[4:n+4], o[2:n+2]
        for x in range(n): d[x] = (p[x] + q[x] + r[x] + s[x] + t[x])*F5
        for x in (0, 1, W-2, W-1): o[x] = (g[cl(x-2, W)] + g[cl(x-1, W)] + g[x] + g[cl(x+1, W)] + g[cl(x+2, W)])*F5
    @FN
    def rowy(p, q, r, s, t, o, W):
        for x in range(W): o[x] = (p[x] + q[x] + r[x] + s[x] + t[x])*F5
    @FN
    def cell(a0, a1, a2, b0, b2, c0, c1, c2, k, e, n, u):
        gx = ((a0-a2) + T*(b0-b2) + (c0-c2))*k; gy = ((c0-a0) + T*(c1-a1) + (c2-a2))*k; q = gx*gx + gy*gy; return HUN*np.sqrt(q), ONE + L*max((u + gx*e + gy*n)/np.sqrt(ONE + q), ZERO)
    @FN
    def rows(a, b, c, s, l, k, e, n, u, W):
        m = W-2; a0, a1, a2, b0, b2, c0, c1, c2, S, G = a[:m], a[1:m+1], a[2:m+2], b[:m], b[2:m+2], c[:m], c[1:m+1], c[2:m+2], s[1:m+1], l[1:m+1]
        for x in range(m): S[x], G[x] = cell(a0[x], a1[x], a2[x], b0[x], b2[x], c0[x], c1[x], c2[x], k, e, n, u)
        for x in (0, W-1): p, q = cl(x-1, W), cl(x+1, W); s[x], l[x] = cell(a[p], a[x], a[q], b[p], b[q], c[p], c[x], c[q], k, e, n, u)
    @J
    def steps(z, a, b, s, l, k, e, n, u):
        H, W = z.shape
        for y in nb.prange(H): rowx(z[y], a[y], W)
        for y in nb.prange(H): rowy(a[cl(y-2, H)], a[cl(y-1, H)], a[y], a[cl(y+1, H)], a[cl(y+2, H)], b[y], W)
        for y in nb.prange(H): rows(b[cl(y-1, H)], b[y], b[cl(y+1, H)], s[y], l[y], k, e, n, u, W)
    @J
    def expert(z, s, l, k, e, n, u, parts):       # all steps together; only the last few rows of each step are kept, so everything stays in the cache
        H, W = z.shape
        for c in nb.prange(parts):
            X = np.empty((8, W), np.float32); Y = np.empty((4, W), np.float32); y0 = H*c//parts; y1 = H*(c+1)//parts; i = max(0, y0-3); j = max(0, y0-1)
            for y in range(y0, y1):
                while j <= min(H-1, y+1):
                    while i <= min(H-1, j+2): rowx(z[i], X[i & 7], W); i += 1
                    rowy(X[cl(j-2, H) & 7], X[cl(j-1, H) & 7], X[j & 7], X[cl(j+1, H) & 7], X[cl(j+2, H) & 7], Y[j & 3], W); j += 1
                rows(Y[cl(y-1, H) & 3], Y[y & 3], Y[cl(y+1, H) & 3], s[y], l[y], k, e, n, u, W)
    V = {}
    for t in (4, 8):
        def go(fn, *x, t=t): nb.set_num_threads(t); fn(*x)
        V[f"steps, {t} threads"] = lambda go=go: go(steps, z, a, b, O[0], O[1], *K), lambda: O
        for p in (t, 4*t): V[f"merged by hand, {t} threads, {p} parts"] = lambda go=go, p=p: go(expert, z, O[0], O[1], *K, p), lambda: O
    @J
    def tail(gx, gy, s, l, e, n, u):
        for y in nb.prange(gx.shape[0]):
            for x in range(gx.shape[1]): q = gx[y, x]*gx[y, x] + gy[y, x]*gy[y, x]; s[y, x] = HUN*np.sqrt(q); l[y, x] = ONE + L*max((u + gx[y, x]*e + gy[y, x]*n)/np.sqrt(ONE + q), ZERO)
    numba_.tail = tail, K; yield {"Numba": V}

def opencv_(dev, z):
    import cv2, numpy as np
    n = numba_(dev, z[:16, :16]); next(n); next(n); tail, (k, *sun) = numba_.tail; yield f"OpenCV {cv2.__version__}"; H, W = z.shape; O = np.zeros((2, H, W), "f4"); a, gx, gy = (np.zeros((H, W), "f4") for _ in range(3)); B = cv2.BORDER_REPLICATE; e, m, u = map(float, sun)
    def grads(): cv2.blur(z, (5, 5), a, borderType=B); cv2.Sobel(a, cv2.CV_32F, 1, 0, gx, 3, -float(k), 0, B); cv2.Sobel(a, cv2.CV_32F, 0, 1, gy, 3, float(k), 0, B)
    def mixed(): grads(); tail(gx, gy, O[0], O[1], *sun)
    def alone(): grads(); s = cv2.magnitude(gx, gy); cv2.multiply(s, 100., O[0]); t = cv2.addWeighted(gx, e*254, gy, m*254, u*254); q = cv2.sqrt(cv2.add(cv2.multiply(s, s), 1.)); cv2.divide(t, q, t); cv2.max(t, 0., t); cv2.add(t, 1., O[1])
    yield {"OpenCV": {"OpenCV only": (alone, lambda: O)}, "OpenCV + Numba": {"last step in Numba": (mixed, lambda: O)}}

def scipy_(dev, z):
    import numpy as np, scipy, scipy.ndimage as nd
    yield f"SciPy {scipy.__version__}"; f = np.float32; k = f(1/(8*CELL)); e, n, u = map(f, SUN); keep = {}
    def go(): b = nd.uniform_filter(z, 5, mode="nearest"); gx = nd.sobel(b, 1, mode="nearest")*-k; gy = nd.sobel(b, 0, mode="nearest")*k; s = gx*gx + gy*gy; keep["o"] = f(100)*np.sqrt(s), f(1) + f(254)*np.maximum((u + gx*e + gy*n)/np.sqrt(1 + s), 0)
    yield {"NumPy + SciPy (1 thread)": {"uniform_filter and sobel": (go, lambda: np.stack(keep["o"]))}}

def gdal_(dev, z):
    import numpy as np
    from osgeo import gdal
    gdal.UseExceptions(); yield f"GDAL {gdal.__version__}"; H, W = z.shape; d = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Float32); d.SetGeoTransform((0, CELL, 0, 0, 0, -CELL)); d.GetRasterBand(1).WriteArray(z); keep = {}
    def go(): keep["s"] = gdal.DEMProcessing("", d, "slope", format="MEM", slopeFormat="percent", computeEdges=True); keep["l"] = gdal.DEMProcessing("", d, "hillshade", format="MEM", azimuth=315, altitude=45, computeEdges=True)
    yield {"GDAL (1 thread)": {"slope and hillshade": (go, lambda: np.stack([keep[k].ReadAsArray().astype("f4") for k in "sl"]))}}

def terrio_(dev, z):
    import numpy as np, terrio as T
    yield f"terrio {T.__version__} (Rust, all cores)"; d = T.Raster.from_array(z, transform=(0, CELL, 0, 0, 0, -CELL), crs="EPSG:32632"); keep = {}
    def go(): keep["s"] = T.dem(d, "slope", percent=True, compute_edges=True); keep["l"] = T.dem(d, "hillshade", azimuth=315, altitude=45, compute_edges=True)
    yield {"terrio (all cores)": {"slope and hillshade": (go, lambda: np.stack([keep[k].read(1).astype("f4") for k in "sl"]))}}

def worker(engine, dev, size):
    import numpy as np
    z = np.load(f"{WORK}/terrain_z{size}.npy"); want = np.load(f"{WORK}/terrain_{'relief' if dev == 'gdal' else 'full'}{size}.npy"); g = globals()[engine + "_"](dev, z); print(json.dumps(dict(version=next(g))), flush=True)
    for part in g:
        for who, v in part.items():
            if engine in ("gdal", "terrio"):        # GDAL rounds the light to whole numbers and treats the border differently
                (run, get), = v.values(); t = [clock(run) for _ in range(4)][1:]; d = np.abs(get() - want)[:, 2:-2, 2:-2]; assert d[0].max() < .05 and d[1].max() < .55, (d[0].max(), d[1].max()); r = dict(ms=statistics.median(t)*1e3, how="slope and hillshade")
            else: r = measure(v, want, .05)
            print(json.dumps(dict(who=who, **{k: r[k] for k in ("ms", "how")}, failed=r.get("failed"))), flush=True)

def main():
    import numpy as np
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2); devs = [d for d in ENGINES if d in sys.argv] or list(ENGINES); names = {}
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for i, s in enumerate(SIZES):
        z = hills(s); np.save(f"{WORK}/terrain_z{i}.npy", z); np.save(f"{WORK}/terrain_full{i}.npy", answer(z)); np.save(f"{WORK}/terrain_relief{i}.npy", answer(z, False)); del z
        for dev in devs:
            got = {}
            for r in range(rounds):
                for e, py, env in ENGINES[dev][::-1 if r % 2 else 1]:
                    p = subprocess.run([py, __file__, "worker", e, dev, str(i)], capture_output=True, text=True, env={**os.environ, **env}); lines = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
                    if p.returncode: print(f"  {e} failed: {(p.stderr.strip().splitlines() or ['?'])[-1][:300]}", flush=True)
                    for l in lines:
                        if "who" in l: got.setdefault(l["who"], []).append(l)
                        else: names[e] = l["version"]
            base = statistics.mean(x["ms"] for x in got["Nova"]); print(f"\n{dev}, {s[0]} x {s[1]} cells" + (" (no smoothing)" if dev == "gdal" else ""))
            for who, g in sorted(got.items(), key=lambda q: statistics.mean(x["ms"] for x in q[1])): m = statistics.mean(x["ms"] for x in g); print(f"  {who:38s}{m:9.3f} ms  {m/base:6.2f}x Nova's time  (rounds {', '.join('%.3f' % x['ms'] for x in g)})  {g[-1]['how'][:90]}" + (f"  did not run: {g[0]['failed'][0]}" if g[0].get("failed") else ""))
            sys.stdout.flush()
    print("\n" + ", ".join(names.values()))
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3], int(sys.argv[4])) if sys.argv[1:2] == ["worker"] else main()
