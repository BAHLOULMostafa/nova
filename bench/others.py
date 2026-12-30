"""Run: python3 bench/others.py [gpu] [cpu] [prepare] [edges] [matmul] [rounds=3]    Nova against Numba, JAX, Taichi and Triton.
Each tool runs alone in its own process, and the tools take turns for several rounds. A tool gets several versions of the same work
(simple steps, steps merged by hand, block sizes, thread counts), every result is checked against NumPy, and only its fastest version counts.
A time is one call from Python until the result is ready. On the GPU the arrays are already there, so copies are not included. Compiling is not included.
The other tools live in two separate environments (about 8 GB). These versions work with a CUDA 12.4 driver and Python 3.12:
  .venv-compare/small: pip install numba==0.68.1 numba-cuda==0.30.4 "cuda-bindings<13" taichi==1.7.4 scipy "numpy<2.5"
  .venv-compare/big:   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126      (brings triton)
                       pip install numpy jax==0.12.2 jaxlib==0.12.2 jax-cuda12-plugin==0.12.2
Without a CUDA toolkit in the usual place, two folders of links help: .venv-compare/cuda-home (Ubuntu's libnvvm and libdevice, for numba-cuda) and
.venv-compare/cuda-jax (ptxas and libdevice from the triton package, for JAX)."""
import json, os, pickle, statistics, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
WORK = ROOT + "/.venv-compare/work"; os.makedirs(WORK, exist_ok=True)       # every cache and temporary file stays on this disk, not in the home folder or /tmp
os.environ.update(TMPDIR=WORK, NOVA_CACHE=WORK + "/nova", TRITON_HOME=WORK, TRITON_CACHE_DIR=WORK + "/triton", NUMBA_CACHE_DIR=WORK + "/numba", XDG_CACHE_HOME=WORK, CUPY_CACHE_DIR=WORK, TI_CACHE_HOME=WORK, CUDA_CACHE_PATH=WORK + "/nv", PYTHONDONTWRITEBYTECODE="1")
HD, UHD = (1080, 1920), (2160, 3840)
JOBS = [("prepare", HD), ("prepare", UHD), ("edges", HD), ("edges", UHD), ("matmul", 512), ("matmul", 1024), ("matmul", 2048)]
if os.environ.get("OTHERS_JOBS"): JOBS = [j for j in JOBS if j[0] in os.environ["OTHERS_JOBS"].split(",")]
small, big = (f"{ROOT}/.venv-compare/{x}/bin/python" for x in ("small", "big"))
ENGINES = {"gpu": [("nova", sys.executable, {}), ("numba", small, {"CUDA_HOME": ROOT + "/.venv-compare/cuda-home"}), ("taichi", small, {}), ("jax", big, {"XLA_FLAGS": f"--xla_gpu_cuda_data_dir={ROOT}/.venv-compare/cuda-jax", "PATH": f"{ROOT}/.venv-compare/cuda-jax/bin:{os.environ['PATH']}"}), ("triton", big, {})],
           "cpu": [("nova", sys.executable, {}), ("numba", small, {}), ("taichi", small, {}), ("taichi", small, {"TI_CPU_MAX_NUM_THREADS": "4"}), ("jax", big, {"JAX_PLATFORMS": "cpu"})]}

def clock(f): t = time.perf_counter(); f(); return time.perf_counter() - t
def data(name, size):
    import numpy as np
    rng = np.random.default_rng(0)
    if name == "matmul":
        a, b = rng.random((size, size), "f4"), rng.random((size, size), "f4"); return (a, b), a.astype("f8") @ b.astype("f8"), 2e-6*size
    H, W = size
    if name == "prepare": a = rng.integers(0, 256, (3, H, W), dtype=np.uint8); return (a,), (np.sqrt(np.clip((a/255. - .5)*1.3 + .5, 0, 1)) - .4)*2, 2e-5
    p = lambda a, y, x: np.pad(a, ((y, y), (x, x)), mode="edge"); rgb = rng.random((3, H, W), "f4"); r = rgb.astype("f8"); g = .299*r[0] + .587*r[1] + .114*r[2]
    bx = sum(p(g, 0, 2)[:, k:k+W] for k in range(5))*.2; by = p(sum(p(bx, 2, 0)[k:k+H] for k in range(5))*.2, 1, 1)
    return (rgb,), np.sqrt((by[1:-1, 2:] - by[1:-1, :-2])**2 + (by[2:, 1:-1] - by[:-2, 1:-1])**2), 2e-5

def measure(versions, want, tol):
    """versions: name -> (run and wait, get the result). Check all, then let the three quickest take turns."""
    import numpy as np
    quick = {}; bad = []
    for n, (run, get) in versions.items():
        try: first = clock(run)
        except Exception as e: bad.append(f"{n}: {type(e).__name__} {str(e)[:150]}"); continue
        d = float(np.abs(np.asarray(get(), "f8") - want).max()); assert d <= tol, f"{n} gives a wrong result, off by {d}"
        t = [clock(run)]
        while first < .3 and len(t) < 4 or (sum(t) < .03 and len(t) < 30): t.append(clock(run))
        quick[n] = min(t)
    if not quick: raise RuntimeError("no version works: " + "; ".join(bad))
    t = {n: [] for n in sorted(quick, key=quick.get)[:3] if quick[n] < 2*min(quick.values())}; end = time.perf_counter() + .8; slow = min(quick.values()) > .2
    for n in t:
        for _ in range(0 if slow else 3): versions[n][0]()
    while min(map(len, t.values())) < (3 if slow else 7) or time.perf_counter() < end:
        for n in t: slow or versions[n][0](); t[n].append(clock(versions[n][0]))      # one call before each timed one, so every version starts from its own cache
    n = min(t, key=lambda n: statistics.median(t[n])); return dict(ms=statistics.median(t[n])*1e3, how=n, tried=len(quick), failed=bad)

# ---------------------------------------------------------------- Nova
def nova_(dev):
    import numpy as np, nova
    prog = nova.load(ROOT + "/examples/image.nova"); gpu = None; memo = os.environ.get("NOVA_MEMO", "") and os.environ["NOVA_MEMO"] + dev; tuned = pickle.load(open(memo, "rb")) if os.path.exists(memo) else {}
    def once(key, choose):       # tuned in the first round only
        if key not in tuned:
            tuned[key] = choose()
            if memo: pickle.dump(tuned, open(memo, "wb"))
        return tuned[key]
    if dev == "gpu": import gpu_kernels, nova_gpu; gpu = nova_gpu.Gpu(); yield f"Nova on {gpu.name}"
    else: yield "Nova"
    while True:
        name, ins, shape = yield
        o = np.zeros(shape, "f4"); args = (*ins, *((1.3, .4, 2.) if name == "prepare" else ()), o); P = prog[name].P; out = {}
        if dev == "cpu":
            def choose(): c = prog[name].tune(*args, reps=2 if name == "matmul" and shape[0] > 1000 else 5); return c.plan, c.threads, c.flags, c.band, c.mm
            for who, c in (("nova, not tuned", prog[name]), ("nova", prog[name].set(*once((name, shape), choose)))): out[who] = {str(who): (lambda c=c: c(*args), lambda: o)}
        else:
            def choose(): p = nova_gpu.GpuPipeline(gpu, P).tune(*args, configs=gpu_kernels.configs(P)); return p.config, p.block
            ps = {"nova, not tuned": nova_gpu.GpuPipeline(gpu, P), "nova": nova_gpu.GpuPipeline(gpu, P).set(*once((name, shape), choose))}
            if name == "matmul" and gpu.cublas: ps["cuBLAS, called by nova"] = nova_gpu.GpuPipeline(gpu, P, config=dict(plan=(), mm="cublas"))
            for who, p in ps.items():
                b = p.bind(*args); b.upload(); out[who] = {str(p.config): (b.run, lambda b=b: (b.download(), o)[1])}
        yield out

# ---------------------------------------------------------------- Numba
def numba_(dev):
    import numba as nb, numpy as np
    from math import sqrt
    f = np.float32; Z, H5, ONE, TWO, D, C, M, R, G, B, F5 = map(f, (0, .5, 1, 2, 255, 1.3, .4, .299, .587, .114, .2))
    if dev == "gpu":
        from numba import cuda
        import numba_cuda; yield f"Numba {nb.__version__}, numba-cuda {numba_cuda.__version__}"; J = cuda.jit(fastmath=True); FN = cuda.jit(device=True, inline="always", fastmath=True)
        @J
        def prep(a, o):
            i = cuda.grid(1)
            if i < a.size: v = (f(a[i])/D - H5)*C + H5; o[i] = (sqrt(min(max(v, Z), ONE)) - M)*TWO
        @J
        def s1(a, o):
            i = cuda.grid(1)
            if i < a.size: o[i] = f(a[i])/D
        @J
        def s2(a, o):
            i = cuda.grid(1)
            if i < a.size: o[i] = (a[i] - H5)*C + H5
        @J
        def s3(a, o):
            i = cuda.grid(1)
            if i < a.size: o[i] = min(max(a[i], Z), ONE)
        @J
        def s4(a, o):
            i = cuda.grid(1)
            if i < a.size: o[i] = sqrt(a[i])
        @J
        def s5(a, o):
            i = cuda.grid(1)
            if i < a.size: o[i] = (a[i] - M)*TWO
        @FN
        def cl(v, n): return np.uint32(min(max(v, 0), n-1))        # unsigned, so Numba leaves out its check for negative indexes
        @FN
        def gr(p, y, x): return R*p[0, y, x] + G*p[1, y, x] + B*p[2, y, x]
        @FN
        def by_(b, y, x, H): return (b[cl(y-2, H), x] + b[cl(y-1, H), x] + b[y, x] + b[cl(y+1, H), x] + b[cl(y+2, H), x])*F5
        @J
        def gray(p, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: o[y, x] = gr(p, y, x)
        @J
        def blurx(g, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: o[y, x] = (g[y, cl(x-2, W)] + g[y, cl(x-1, W)] + g[y, x] + g[y, cl(x+1, W)] + g[y, cl(x+2, W)])*F5
        @J
        def grayx(p, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: o[y, x] = (gr(p, y, cl(x-2, W)) + gr(p, y, cl(x-1, W)) + gr(p, y, x) + gr(p, y, cl(x+1, W)) + gr(p, y, cl(x+2, W)))*F5
        @J
        def blury(b, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: o[y, x] = by_(b, y, x, H)
        @J
        def grad(b, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: u = b[y, cl(x+1, W)] - b[y, cl(x-1, W)]; v = b[cl(y+1, H), x] - b[cl(y-1, H), x]; o[y, x] = sqrt(u*u + v*v)
        @J
        def ygrad(b, o):
            x, y = cuda.grid(2); x = np.uint32(x); y = np.uint32(y); H, W = o.shape
            if x < W and y < H: u = by_(b, y, cl(x+1, W), H) - by_(b, y, cl(x-1, W), H); v = by_(b, cl(y+1, H), x, H) - by_(b, cl(y-1, H), x, H); o[y, x] = sqrt(u*u + v*v)
        @J
        def mul(a, b, o):
            j, i = cuda.grid(2); i = np.uint32(i); j = np.uint32(j)
            if i < o.shape[0] and j < o.shape[1]:
                s = Z
                for k in range(np.uint32(b.shape[0])): s += a[i, k]*b[k, j]
                o[i, j] = s
        while True:
            name, ins, shape = yield
            I = [cuda.to_device(x) for x in ins]; o = cuda.device_array(shape, "f4"); v = {}
            if name == "prepare":
                n = o.size; a1, o1 = I[0].reshape(n), o.reshape(n); T = [cuda.device_array(n, "f4") for _ in range(2)]
                for bl in (64, 128, 256, 512):
                    g = -(-n//bl)
                    def m(g=g, bl=bl): prep[g, bl](a1, o1); cuda.synchronize()
                    def s(g=g, bl=bl):
                        for k, x, y in ((s1, a1, T[0]), (s2, T[0], T[1]), (s3, T[1], T[0]), (s4, T[0], T[1]), (s5, T[1], o1)): k[g, bl](x, y)
                        cuda.synchronize()
                    v[f"merged by hand, block {bl}"] = m, lambda: o.copy_to_host(); v[f"steps, block {bl}"] = s, lambda: o.copy_to_host()
            else:
                T = [cuda.device_array(shape, "f4") for _ in range(3)]
                chains = {"simple loop": [(mul, *I, o)]} if name == "matmul" else {"4 steps": [(gray, I[0], T[0]), (blurx, T[0], T[1]), (blury, T[1], T[2]), (grad, T[2], o)],
                    "3 steps": [(gray, I[0], T[0]), (blurx, T[0], T[1]), (ygrad, T[1], o)], "2 steps, merged by hand": [(grayx, I[0], T[1]), (ygrad, T[1], o)]}
                for cn, ch in chains.items():
                    for bl in ((32, 8), (128, 2), (64, 4), (16, 16), (256, 1), (32, 32)):
                        if name == "matmul" and shape[0] > 1500 and bl != (32, 32): continue
                        def r(ch=ch, bl=bl, g=(-(-shape[1]//bl[0]), -(-shape[0]//bl[1]))):
                            for k, *a in ch: k[g, bl](*a)
                            cuda.synchronize()
                        v[f"{cn}, block {bl}"] = r, lambda: o.copy_to_host()
            yield {"numba": v}
    yield f"Numba {nb.__version__}, parallel=True, fastmath=True"; J = nb.njit(parallel=True, fastmath=True); FN = nb.njit(inline="always", fastmath=True)
    @J
    def prep(a, o):
        for i in nb.prange(a.size): v = (f(a[i])/D - H5)*C + H5; o[i] = (np.sqrt(min(max(v, Z), ONE)) - M)*TWO
    @J
    def arrays(a, o): o[:] = (np.sqrt(np.minimum(np.maximum((a.astype(np.float32)/D - H5)*C + H5, Z), ONE)) - M)*TWO
    @FN
    def cl(v, n): return min(max(v, 0), n-1)
    @FN
    def rowx(g, o, W):
        n = W-4; a, b, c, d, e, q = g[:n], g[1:n+1], g[2:n+2], g[3:n+3], g[4:n+4], o[2:n+2]      # slices, so Numba leaves out its check for negative indexes
        for x in range(n): q[x] = (a[x] + b[x] + c[x] + d[x] + e[x])*F5
        for x in (0, 1, W-2, W-1): o[x] = (g[cl(x-2, W)] + g[cl(x-1, W)] + g[x] + g[cl(x+1, W)] + g[cl(x+2, W)])*F5
    @FN
    def rowy(b, y, o, H, W):
        p, q, r, s, t = b[cl(y-2, H)], b[cl(y-1, H)], b[y], b[cl(y+1, H)], b[cl(y+2, H)]
        for x in range(W): o[x] = (p[x] + q[x] + r[x] + s[x] + t[x])*F5
    @FN
    def rowg(u, m, d, o, W):
        n = W-2; r, l, d1, u1, q = m[2:n+2], m[:n], d[1:n+1], u[1:n+1], o[1:n+1]
        for x in range(n): a = r[x] - l[x]; b = d1[x] - u1[x]; q[x] = np.sqrt(a*a + b*b)
        for x in (0, W-1): a = m[cl(x+1, W)] - m[cl(x-1, W)]; b = d[x] - u[x]; o[x] = np.sqrt(a*a + b*b)
    @J
    def steps(p, g, bx, by, o):
        H, W = o.shape
        for y in nb.prange(H):
            for x in range(W): g[y, x] = R*p[0, y, x] + G*p[1, y, x] + B*p[2, y, x]
        for y in nb.prange(H): rowx(g[y], bx[y], W)
        for y in nb.prange(H): rowy(bx, y, by[y], H, W)
        for y in nb.prange(H): rowg(by[cl(y-1, H)], by[y], by[cl(y+1, H)], o[y], W)
    @J
    def expert(p, bx, o, parts):       # the same idea as edges_hand in steps.c: only a few rows of the last blur are kept
        H, W = o.shape
        for c in nb.prange(parts):
            t = np.empty(W, np.float32)
            for y in range(H*c//parts, H*(c+1)//parts):
                q, r, s = p[0, y], p[1, y], p[2, y]
                for x in range(W): t[x] = R*q[x] + G*r[x] + B*s[x]
                rowx(t, bx[y], W)
        for c in nb.prange(parts):
            t = np.empty((3, W), np.float32); y0 = H*c//parts; y1 = H*(c+1)//parts
            rowy(bx, cl(y0-1, H), t[(y0-1) % 3], H, W); rowy(bx, y0, t[y0 % 3], H, W)
            for y in range(y0, y1): rowy(bx, cl(y+1, H), t[(y+1) % 3], H, W); rowg(t[(y-1) % 3], t[y % 3], t[(y+1) % 3], o[y], W)
    @nb.njit(fastmath=True)
    def dot(a, b, o): np.dot(a, b, o)
    while True:
        name, ins, shape = yield
        o = np.zeros(shape, "f4"); T = [np.ones(shape, "f4") for _ in range(3)] if name == "edges" else []; v = {}
        def th(n, g):
            def r(): nb.set_num_threads(n); g()
            return r
        for n in sorted({nb.config.NUMBA_NUM_THREADS, max(1, nb.config.NUMBA_NUM_THREADS//2)}):
            if name == "prepare": a1, o1 = ins[0].reshape(-1), o.reshape(-1); w = {"merged by hand": lambda: prep(a1, o1), "array style": lambda: arrays(a1, o1)}
            elif name == "edges": w = {"steps": lambda: steps(ins[0], *T, o), "expert version": lambda n=n: expert(ins[0], T[0], o, n), "expert version, small parts": lambda n=n: expert(ins[0], T[0], o, 4*n)}
            else: w = {}
            for k, g in w.items(): v[f"{k}, {n} threads"] = th(n, g), lambda: o
        if name == "matmul": v["np.dot (SciPy's OpenBLAS)"] = lambda: dot(*ins, o), lambda: o
        yield {"numba": v}

# ---------------------------------------------------------------- Taichi
def taichi_(dev):
    import taichi as ti, numpy as np
    ti.init(arch=ti.cuda if dev == "gpu" else ti.cpu, log_level=ti.ERROR, offline_cache=False, **(dict(device_memory_GB=2) if dev == "gpu" else {}))
    want = ti.cuda if dev == "gpu" else ti.x64; assert ti.cfg.arch == want, ti.cfg.arch
    yield f"Taichi {'.'.join(map(str, ti.__version__))}, {ti.cfg.arch}"
    def make(ann, bd):
        u8, f3, f2 = ann(ti.u8, 3), ann(ti.f32, 3), ann(ti.f32, 2)
        @ti.func
        def cl(v, n): return ti.min(ti.max(v, 0), n-1)
        @ti.func
        def gr(p: ti.template(), y, x): return .299*p[0, y, x] + .587*p[1, y, x] + .114*p[2, y, x]
        @ti.func
        def ay(b: ti.template(), y, x, H): return (b[cl(y-2, H), x] + b[cl(y-1, H), x] + b[y, x] + b[cl(y+1, H), x] + b[cl(y+2, H), x])*.2
        @ti.kernel
        def prep(a: u8, o: f3):
            ti.loop_config(block_dim=bd)
            for I in ti.grouped(o): o[I] = (ti.sqrt(ti.min(ti.max((ti.cast(a[I], ti.f32)/255. - .5)*1.3 + .5, 0.), 1.)) - .4)*2.
        @ti.kernel
        def steps(p: f3, g: f2, bx: f2, by: f2, o: f2):
            H, W = o.shape
            ti.loop_config(block_dim=bd)
            for y, x in o: g[y, x] = gr(p, y, x)
            ti.loop_config(block_dim=bd)
            for y, x in o: bx[y, x] = (g[y, cl(x-2, W)] + g[y, cl(x-1, W)] + g[y, x] + g[y, cl(x+1, W)] + g[y, cl(x+2, W)])*.2
            ti.loop_config(block_dim=bd)
            for y, x in o: by[y, x] = ay(bx, y, x, H)
            ti.loop_config(block_dim=bd)
            for y, x in o: u = by[y, cl(x+1, W)] - by[y, cl(x-1, W)]; v = by[cl(y+1, H), x] - by[cl(y-1, H), x]; o[y, x] = ti.sqrt(u*u + v*v)
        @ti.kernel
        def merged(p: f3, bx: f2, o: f2):
            H, W = o.shape
            ti.loop_config(block_dim=bd)
            for y, x in o: bx[y, x] = (gr(p, y, cl(x-2, W)) + gr(p, y, cl(x-1, W)) + gr(p, y, x) + gr(p, y, cl(x+1, W)) + gr(p, y, cl(x+2, W)))*.2
            ti.loop_config(block_dim=bd)
            for y, x in o: u = ay(bx, y, cl(x+1, W), H) - ay(bx, y, cl(x-1, W), H); v = ay(bx, cl(y+1, H), x, H) - ay(bx, cl(y-1, H), x, H); o[y, x] = ti.sqrt(u*u + v*v)
        @ti.kernel
        def mul(a: f2, b: f2, o: f2):
            ti.loop_config(block_dim=bd)
            for i, j in o:
                s = 0.
                for k in range(b.shape[0]): s += a[i, k]*b[k, j]
                o[i, j] = s
        @ti.kernel
        def mulr(a: f2, b: f2, o: f2):      # row order, better for CPUs
            for i in range(o.shape[0]):
                for j in range(o.shape[1]): o[i, j] = 0.
                for k in range(b.shape[0]):
                    s = a[i, k]
                    for j in range(o.shape[1]): o[i, j] += s*b[k, j]
        @ti.kernel
        def prepr(a: u8, o: f3):            # the *r versions: threads take whole rows, better for CPUs
            for c, y in ti.ndrange(o.shape[0], o.shape[1]):
                for x in range(o.shape[2]): o[c, y, x] = (ti.sqrt(ti.min(ti.max((ti.cast(a[c, y, x], ti.f32)/255. - .5)*1.3 + .5, 0.), 1.)) - .4)*2.
        @ti.kernel
        def stepsr(p: f3, g: f2, bx: f2, by: f2, o: f2):
            for y in range(o.shape[0]):
                for x in range(o.shape[1]): g[y, x] = gr(p, y, x)
                for x in range(o.shape[1]): W = o.shape[1]; bx[y, x] = (g[y, cl(x-2, W)] + g[y, cl(x-1, W)] + g[y, x] + g[y, cl(x+1, W)] + g[y, cl(x+2, W)])*.2
            for y in range(o.shape[0]):
                for x in range(o.shape[1]): by[y, x] = ay(bx, y, x, o.shape[0])
            for y in range(o.shape[0]):
                for x in range(o.shape[1]): H, W = o.shape; u = by[y, cl(x+1, W)] - by[y, cl(x-1, W)]; v = by[cl(y+1, H), x] - by[cl(y-1, H), x]; o[y, x] = ti.sqrt(u*u + v*v)
        return prep, steps, merged, mul, mulr, prepr, stepsr
    kinds = {"fields": (lambda t, n: ti.template(), lambda t, s: ti.field(t, s)), "ndarrays": (lambda t, n: ti.types.ndarray(t, n), lambda t, s: ti.ndarray(t, s))}
    K = {(k, bd): make(kinds[k][0], bd) for k in kinds for bd in ((64, 128, 256, 512) if dev == "gpu" else (128,))}
    while True:
        name, ins, shape = yield
        v = {}
        for k in kinds:
            new = kinds[k][1]; I = [new(ti.u8 if x.dtype == np.uint8 else ti.f32, x.shape) for x in ins]; o = new(ti.f32, shape); T = [new(ti.f32, shape) for _ in range(3)] if name == "edges" else []
            for x, y in zip(I, ins): x.from_numpy(y)
            for (kk, bd), (prep, steps, merged, mul, mulr, prepr, stepsr) in K.items():
                if kk != k: continue
                w = {"merged by hand": (prep, *I, o)} if name == "prepare" else {"steps": (steps, *I, *T, o), "2 steps, merged by hand": (merged, *I, T[0], o)} if name == "edges" else {"simple loop": (mul, *I, o), **({"row order": (mulr, *I, o)} if dev == "cpu" else {})}
                if dev == "cpu" and name != "matmul": w["row order"] = (prepr, *I, o) if name == "prepare" else (stepsr, *I, *T, o)
                if name == "matmul" and (dev == "cpu" and shape[0] > 600 or dev == "gpu" and shape[0] > 1500 and bd != 256): del w["simple loop"]
                for n, (g, *a) in w.items():
                    def r(g=g, a=a): g(*a); ti.sync()
                    v[f"{n}, {k}" + (f", block {bd}" if dev == "gpu" else "")] = r, lambda o=o: o.to_numpy()
        yield {"taichi": v}

# ---------------------------------------------------------------- JAX
def jax_(dev):
    import jax, jax.numpy as jnp
    from jax import lax
    assert jax.default_backend() == dev, jax.default_backend(); yield f"JAX {jax.__version__} on {jax.devices()[0]}"
    def prep(a):
        a = a.astype(jnp.float32)/255.; a = (a - .5)*1.3 + .5; a = jnp.minimum(jnp.maximum(a, 0.), 1.); return (jnp.sqrt(a) - .4)*2.
    def gray(p): return .299*p[0] + .587*p[1] + .114*p[2]
    def pad(a, y, x): return jnp.pad(a, ((y, y), (x, x)), mode="edge")
    def grad(b): p = pad(b, 1, 1); u = p[1:-1, 2:] - p[1:-1, :-2]; v = p[2:, 1:-1] - p[:-2, 1:-1]; return jnp.sqrt(u*u + v*v)
    def slices(p):
        g = gray(p); H, W = g.shape; q = pad(g, 0, 2); b = sum(q[:, k:k+W] for k in range(5))*.2; q = pad(b, 2, 0); return grad(sum(q[k:k+H] for k in range(5))*.2)
    def window(p):
        add = lambda a, d: lax.reduce_window(a, 0., lax.add, d, (1, 1), "VALID")*.2
        return grad(add(pad(add(pad(gray(p), 0, 2), (1, 5)), 2, 0), (5, 1)))
    def index(p):
        g = gray(p); H, W = g.shape; X, Y = jnp.arange(W), jnp.arange(H); x = lambda a, k: a[:, jnp.clip(X+k, 0, W-1)]; y = lambda a, k: a[jnp.clip(Y+k, 0, H-1)]
        b = sum(x(g, k) for k in range(-2, 3))*.2; b = sum(y(b, k) for k in range(-2, 3))*.2; u = x(b, 1) - x(b, -1); v = y(b, 1) - y(b, -1); return jnp.sqrt(u*u + v*v)
    F = {"prepare": {"jit": prep}, "edges": {"jit, slices": slices, "jit, reduce_window": window, "jit, clipped indexes": index}, "matmul": {"jit, @": lambda a, b: a @ b}}
    while True:
        name, ins, shape = yield
        I = [jax.device_put(x) for x in ins]; v = {}
        for n, f in F[name].items():
            g = jax.jit(f); s = {}
            def plain(g=g, s=s): s["o"] = g(*I).block_until_ready()
            h = jax.jit(lambda old, *a, f=f: f(*a), donate_argnums=0, keep_unused=True); t = {"o": jnp.zeros(shape, "f4")}
            def reuse(h=h, t=t): t["o"] = h(t["o"], *I).block_until_ready()
            v[n] = plain, lambda s=s: s["o"]; v[n + ", output memory reused"] = reuse, lambda t=t: t["o"]
        yield {"jax": v}

# ---------------------------------------------------------------- Triton
def triton_(dev):
    import torch, triton, triton.language as tl
    yield f"Triton {triton.__version__}, PyTorch {torch.__version__} on {torch.cuda.get_device_name()}"
    sys.path.insert(0, ROOT + "/bench"); import others_triton as K
    while True:
        name, ins, shape = yield
        I = [torch.from_numpy(x).cuda() for x in ins]; o = torch.zeros(shape, dtype=torch.float32, device="cuda"); T = [torch.zeros(shape, dtype=torch.float32, device="cuda") for _ in range(2)] if name == "edges" else []; v = {}
        def add(n, f):
            def r(): f(); torch.cuda.synchronize()
            v[n] = r, lambda: o.cpu().numpy()
        if name == "prepare":
            for bl in (128, 256, 512, 1024, 2048, 4096):
                for w in (1, 2, 4, 8, 16):
                    if bl//(32*w) >= 1: add(f"block {bl}, {w} warps", lambda bl=bl, w=w, g=(-(-o.numel()//bl),): K.prep[g](I[0], o, 1.3, .4, 2., o.numel(), bl, num_warps=w))
        elif name == "edges":
            H, W = shape
            for bh, bw in ((1, 128), (1, 256), (1, 1024), (4, 64), (8, 32), (8, 64), (16, 64), (32, 32)):
                for w in (1, 4, 8):
                    if bh*bw < 32*w: continue
                    g = (-(-W//bw), -(-H//bh))
                    add(f"2 steps, tile {bh}x{bw}, {w} warps", lambda bh=bh, bw=bw, w=w, g=g: (K.gray_x[g](I[0], T[0], H, W, bh, bw, num_warps=w), K.y_grad[g](T[0], o, H, W, bh, bw, num_warps=w)))
                    add(f"3 steps, tile {bh}x{bw}, {w} warps", lambda bh=bh, bw=bw, w=w, g=g: (K.gray[g](I[0], T[0], H, W, bh, bw, num_warps=w), K.blur_x[g](T[0], T[1], H, W, bh, bw, num_warps=w), K.y_grad[g](T[1], o, H, W, bh, bw, num_warps=w)))
        else:
            n = shape[0]
            for bm, bn in ((64, 32), (64, 64), (128, 64), (64, 128), (128, 128), (256, 64)):
                for bk in (16, 32, 64):
                    for w in (2, 4, 8): add(f"tile {bm}x{bn}x{bk}, {w} warps", lambda bm=bm, bn=bn, bk=bk, w=w, g=(-(-n//bm), -(-n//bn)): K.mul[g](*I, o, n, n, n, bm, bn, bk, num_warps=w))
        yield {"triton": v}

def worker(engine, dev):
    it = globals()[engine + "_"](dev); title = next(it); res = {}
    for name, size in JOBS:
        if (engine, dev, name, size) == ("taichi", "cpu", "matmul", 2048): continue        # only a plain loop, which takes far too long
        ins, want, tol = data(name, size); next(it); t = time.time(); got = it.send((name, ins, want.shape))
        for who, versions in got.items(): res[f"{name} {size}|{who}"] = r = measure(versions, want, tol); print(f"  {name} {size} {who}: {r['ms']:.3f} ms  {r['how']}  (of {r['tried']}{', failed: ' + '; '.join(r['failed'][:2]) if r['failed'] else ''}; {time.time()-t:.0f} s)", file=sys.stderr, flush=True)
    print(json.dumps([title, res]))

def main():
    global JOBS
    av = sys.argv[1:]; want = [a for a in av if a in ("prepare", "edges", "matmul")]
    if want: os.environ["OTHERS_JOBS"] = ",".join(want); JOBS = [j for j in JOBS if j[0] in want]
    rounds = int(next((a[7:] for a in av if a.startswith("rounds=")), 3)); os.environ["NOVA_MEMO"] = tempfile.mkdtemp() + "/tuned"; devs = [d for d in ("gpu", "cpu") if d in av] or ["gpu", "cpu"]
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for dev in devs:
        all_, how, titles = {}, {}, {}
        for r in range(rounds):
            es = ENGINES[dev]; es = es[r % len(es):] + es[:r % len(es)]
            for i, (e, py, env) in enumerate(es):
                p = subprocess.run([py, os.path.abspath(__file__), "worker", e, dev], env={**os.environ, **env}, capture_output=True, text=True)
                if p.returncode: print(f"{e} failed:\n{p.stderr[-1500:]}"); continue
                title, res = json.loads(p.stdout.strip().splitlines()[-1]); titles[title] = 1
                for k, v in res.items(): all_.setdefault(k, {}).setdefault(str(env), []).append(v["ms"]); how[k, str(env)] = v["how"]
        print(f"\n{dev.upper()}: " + "; ".join(titles) + f"\nmedian ms of {rounds} rounds (lowest-highest)")
        for name, size in JOBS:
            print(f"\n{name} {size}"); row = {}
            for k, by in all_.items():
                if k.startswith(f"{name} {size}|"): env = min(by, key=lambda e: statistics.median(by[e])); row[k.split("|")[1]] = (statistics.median(by[env]), min(by[env]), max(by[env]), how[k, env])
            for who, (m, lo, hi, h) in sorted(row.items(), key=lambda x: x[1][0]): print(f"  {who:24s}{m:10.3f}  ({lo:.3f}-{hi:.3f})  {m/row['nova'][0]:6.2f}x Nova's time   {h}")
if __name__ == "__main__": worker(*sys.argv[2:4]) if sys.argv[1:2] == ["worker"] else main()
