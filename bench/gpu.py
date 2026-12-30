"""Run: python3 bench/gpu.py [prepare] [edges] [matmul]    Nova on a real NVIDIA GPU against hand-written CUDA (hand.cu), and cuBLAS if it is installed.
Every version's result is checked before it is timed. All plans and block sizes are tried quickly, then the finalists take turns.
"Nova, simple" is the plain code of nova.emit_cuda with its best plan and block size. "Nova" is tuned, and may use cuBLAS for matrices if that is faster. "Nova, own engine" is tuned without cuBLAS. "Nova, not tuned" is what you get without tune().
"calculate" is the time to start the kernels and wait for them, with the arrays already on the GPU.
"with copies" adds copying the inputs in and the result out (ordinary NumPy memory). Allocating GPU memory is in neither."""
import ctypes, functools, itertools, os, shutil, statistics, subprocess, sys, tempfile, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import gpu_kernels, nova, nova_gpu
JOBS = [("prepare", (1080, 1920)), ("prepare", (2160, 3840)), ("edges", (1080, 1920)), ("edges", (2160, 3840)), *(("matmul", n) for n in (128, 256, 384, 512, 768, 1000, 1024, 1500, 2000, 2048, 3000))]
prog = nova.load(ROOT + "/examples/image.nova")
def every_plan(P): return [frozenset(c) for r in range(len(P.temps)+1) for c in itertools.combinations(P.temps, r)]
def data(name, size):
    rng = np.random.default_rng(0)
    if name == "matmul": return rng.random((size, size), "f4"), rng.random((size, size), "f4"), np.zeros((size, size), "f4")
    H, W = size
    if name == "edges": return rng.random((3, H, W), "f4"), np.zeros((H, W), "f4")
    return rng.integers(0, 256, (3, H, W), dtype=np.uint8), 1.3, .4, 2., np.zeros((3, H, W), "f4")
def clock(f): t = time.perf_counter(); f(); return time.perf_counter() - t
def median(f, seconds, least=5):
    f(); r = []; end = time.perf_counter() + seconds
    while len(r) < least or time.perf_counter() < end: r.append(clock(f))
    return statistics.median(r)

WANT = sys.argv[1:]
if WANT: JOBS = [j for j in JOBS if j[0] in WANT]
gpu = nova_gpu.Gpu(); print(f"{gpu.name}, {gpu.arch}\n")
def hand_modules():
    """The hand-written kernels, compiled by clang like Nova's, and by nvcc if it is already installed. The better one counts."""
    src = open(ROOT + "/bench/hand.cu").read(); mods = {"clang": gpu.module(nova_gpu.compile_ptx(src, gpu.arch))}
    if shutil.which("nvcc"):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(["nvcc", "-ptx", "-O3", "-arch=" + gpu.arch, "-allow-unsupported-compiler", ROOT + "/bench/hand.cu", "-o", tmp + "/h.ptx"], capture_output=True, text=True)
            if r.returncode == 0: mods["nvcc"] = gpu.module(open(tmp + "/h.ptx").read())
            else: print("nvcc could not compile hand.cu, so only clang is used:", r.stderr.strip()[:300])
    return mods
MODS = hand_modules(); print("hand-written CUDA compiled with:", ", ".join(MODS))
HAND = {"prepare": {"1 step": ["h_prepare"]}, "matmul": {"simple": ["h_mul"], "tiled": ["h_mul_tiled"]},
        "edges": {"4 steps": ["h_gray", "h_blur_x", "h_blur_y", "h_grad"], "3 steps": ["h_gray", "h_blur_x", "h_blur_y_grad"], "2 steps": ["h_gray_blur_x", "h_blur_y_grad"]}}

class Cublas:
    """NVIDIA's own matrix library, if it is already installed. It works in the same GPU context."""
    def __init__(self):
        self.lib = ctypes.CDLL("libcublas.so.12"); self.h = ctypes.c_void_p(); self.one, self.zero = ctypes.c_float(1), ctypes.c_float(0)
        v = ctypes.c_int(); assert self.lib.cublasCreate_v2(ctypes.byref(self.h)) == 0; self.lib.cublasGetVersion_v2(self.h, ctypes.byref(v)); self.version = v.value
    def prepare(self, n, a, b, o):   # cuBLAS stores matrices by column, so it calculates the same thing with a and b swapped
        I, U, r = ctypes.c_int, nova_gpu.U64, ctypes.byref
        go = functools.partial(self.lib.cublasSgemm_v2, self.h, I(0), I(0), I(n), I(n), I(n), r(self.one), U(b), I(n), U(a), I(n), r(self.zero), U(o), I(n))
        def run():
            if go(): raise RuntimeError("cuBLAS error")
            gpu.sync()
        return run
try: CUBLAS = Cublas(); print("cuBLAS version:", CUBLAS.version)
except OSError: CUBLAS = None; print("cuBLAS was not found, so it is left out")

class Hand:
    """Runs a chain of hand-written kernels on the arrays of a Nova binding (same input and output memory)."""
    def __init__(self, cc, names, name, size, b):
        self.b = b; I = ctypes.c_int; U = nova_gpu.U64; F = ctypes.c_float; p = {n: v + b.guard for n, v in b.mem.items()}; self.tmp = []; self.steps = []
        fs = [gpu.function(MODS[cc], n) for n in names]; self.max = min(map(gpu.max_threads, fs))
        if name == "prepare": n = 3*size[0]*size[1]; self.steps = [(fs[0], (n, 1, 1), [I(n), U(p["img"]), F(1.3), F(.4), F(2), U(p["result"])])]
        elif name == "matmul": self.steps = [(fs[0], (size, size, 1), [I(size)]*3 + [U(p["a"]), U(p["b"]), U(p["out"])])]
        else:
            H, W = size; self.tmp = [gpu.alloc(H*W*4) for _ in fs[1:]]; chain = [p["rgb"], *self.tmp, p["out"]]
            self.steps = [(f, (W, H, 1), [I(H), I(W), U(chain[i]), U(chain[i+1])]) for i, f in enumerate(fs)]
    def prepare(self, block):         # like Nova, the arguments are made ready before the clock starts
        starts = [gpu.prepare(f, work, block, args) for f, work, args in self.steps]
        def run():
            for start in starts: start()
            gpu.sync()
        return run
    def close(self):
        for t in self.tmp: gpu.free(t)

P = {n: prog[n].P for n in HAND}; allplans = {n: every_plan(p) for n, p in P.items()}
names = dict.fromkeys(j[0] for j in JOBS)
nova_gpu.precompile(gpu, [(P[n], dict(plan=pl, simple=True)) for n in names for pl in allplans[n]] + [(P[n], c) for n in names for c in gpu_kernels.configs(P[n])])
pipes = {n: [nova_gpu.GpuPipeline(gpu, P[n], pl, simple=True) for pl in allplans[n]] for n in names}
for name, size in JOBS:
    args = data(name, size); out = args[-1]; ref = np.zeros_like(out); prog[name](*args[:-1], ref); tol = 1e-5 if name != "matmul" else 2e-6*size
    def checked(run, b, what):
        for n in b.outs: gpu.fill(b.mem[n] + b.guard, 0xA5, b.size[n])
        run(); b.download(); d = float(np.abs(out - ref).max()); assert d <= tol, f"{what} gives a wrong result, off by {d}"
    cand = {}; again = {}
    for pipe in pipes[name]:
        b = pipe.bind(*args); b.upload()      # one plan at a time: all of them together would not fit in GPU memory
        for bl in nova_gpu.BLOCKS[2]:
            if not pipe.fits(bl) or (name == "matmul" and size > 1500 and bl != (32, 32, 1)): continue      # the slow versions get one block size at large sizes
            run = lambda b=b, bl=bl: b.run(bl); key = ("Nova, simple", f"keeps {', '.join(sorted(pipe.plan)) or 'nothing'}; block {bl[0]}x{bl[1]}")
            checked(run, b, key); cand[key] = (min(clock(run) for _ in range(3)), None, None); again[key] = (pipe, bl)
        b.close()
    first = nova_gpu.GpuPipeline(gpu, P[name]); tuned = nova_gpu.GpuPipeline(gpu, P[name]).tune(*args)       # tune() checks its versions against each other, and the winner is checked below
    show = lambda c, bl: f"keeps {', '.join(sorted(c['plan'])) or 'nothing'}; " + (f"tile {c['tile']}" if "tile" in c else ("calls cuBLAS" if c["mm"] == "cublas" else f"matrix engine {dict(c['mm'])}") if "mm" in c else f"{c.get('unroll')} per thread; block {bl[0] if bl else 'default'}")
    own = nova_gpu.GpuPipeline(gpu, P[name]).tune(*args, configs=gpu_kernels.configs(P[name])) if name == "matmul" else None
    for who, p in (("Nova", tuned), ("Nova, own engine", own), ("Nova, not tuned", first)):
        if not p: continue
        key = (who, show(p.config, p.block)); cand[key] = (0, None, None); again[key] = (p, p.block)
    b0 = pipes[name][0].bind(*args); b0.upload(); opened = [b0]; hands = []
    for cc, (kind, names) in itertools.product(MODS, HAND[name].items()):
        h = Hand(cc, names, name, size, b0); hands.append(h)
        for bl in nova_gpu.BLOCKS[1] if name == "prepare" else [(32, 32, 1)] if kind == "tiled" or (name == "matmul" and size > 1500) else nova_gpu.BLOCKS[2]:
            if bl[0]*bl[1] > h.max: continue
            run = h.prepare(bl); who = "CUDA, tiled" if kind == "tiled" else "CUDA by hand"; key = (who, f"{kind}; block {bl[0]}x{bl[1]}; {cc}")
            checked(run, b0, key); cand[key] = (min(clock(run) for _ in range(5)), run, b0)
    if name == "matmul" and CUBLAS:
        run = CUBLAS.prepare(size, *(b0.mem[x] + b0.guard for x in ("a", "b", "out"))); key = ("cuBLAS", ""); checked(run, b0, key); cand[key] = (min(clock(run) for _ in range(5)), run, b0)
    final = {}       # the three quickest of each kind take turns, so noise and heat are shared
    for who in dict.fromkeys(k[0] for k in cand): final.update({k: [] for k in sorted((k for k in cand if k[0] == who), key=lambda k: cand[k][0])[:3]})
    for k in final:
        if k in again:
            pipe, bl = again[k]; b = pipe.bind(*args); b.upload(); opened.append(b); run = lambda b=b, bl=bl: b.run(bl); checked(run, b, k); cand[k] = (0, run, b)
    end = time.perf_counter() + 1.5; n = 0
    while n < 9 or (time.perf_counter() < end and n < 200):
        n += 1
        for k in final: final[k].append(clock(cand[k][1]))
    print(f"\n{name} {'x'.join(map(str, size[::-1])) if isinstance(size, tuple) else size}: {len(cand) + tuned.tried} versions checked and tried, {n} rounds for the finalists")
    res = {}
    for who in dict.fromkeys(k[0] for k in final):
        k = min((k for k in final if k[0] == who), key=lambda k: statistics.median(final[k])); t = sorted(final[k]); _, run, b = cand[k]
        def full(): b.upload(); run(); b.download()
        res[who] = statistics.median(t); w = median(full, .15)
        print(f"  {who:16s} calculate {res[who]*1e3:8.3f} ms (middle half {t[n//4]*1e3:.3f}-{t[3*n//4]*1e3:.3f})   with copies {w*1e3:8.3f} ms   {k[1]}")
    for h in hands: h.close()
    for b in opened: b.close()
    tuned.close(); first.close(); own and own.close()
