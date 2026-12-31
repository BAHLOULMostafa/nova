"""Run: python3 tests/test_gpu.py [prepare] [edges] [matmul] [rows] [math] [other]    (no names: everything)
Checks Nova's results on a real NVIDIA GPU against the CPU. Needs clang and the driver, not the CUDA toolkit.
NumPy versions written separately are the reference, and Nova's own CPU code must agree too. Outputs start as garbage and
every GPU array has guard bytes around it, so missing writes and stray writes are both caught."""
import itertools, os, sys
os.environ.setdefault("OMP_WAIT_POLICY", "passive"); os.environ.setdefault("OMP_NUM_THREADS", "2")     # so several test runs can share the CPU
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import gpu_kernels, nova, nova_gpu
CTN = {"f32": np.float32, "f64": np.float64}
rng = np.random.default_rng(2); passed = skipped = 0; worst = {}; PARTS = sys.argv[1:] or ["prepare", "edges", "matmul", "rows", "math", "other"]
if set(PARTS) - {"prepare", "edges", "matmul", "rows", "math", "other"}: sys.exit("unknown part")
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
gpu = nova_gpu.Gpu(); print(f"{gpu.name}, {gpu.arch}")
prog = nova.load(os.path.join(ROOT, "examples", "image.nova"))
def plans(P): return [c for r in range(len(P.temps)+1) for c in itertools.combinations(P.temps, r)]

def check(name, pipe, args, wants, blocks, tol):
    """Run on the GPU with every block size and compare each output with every reference."""
    global skipped
    outs = [a for a, t in zip(args, pipe.P.params.values()) if not isinstance(t, str) and t.mut]
    with pipe.bind(*args, guard=256) as b:
        b.upload()
        for bl in blocks:
            if bl and not pipe.fits(bl): skipped += 1; continue
            for n in b.outs: gpu.fill(b.mem[n] + b.guard, 0xA5, b.size[n])
            for o in outs: o.view(np.uint8)[...] = 0x5A
            b.run(bl); b.download(); what = f"{name} {args[0].shape} {pipe.config} block {bl}"
            for want in wants:
                for o, w in zip(outs, want):
                    d = float(np.max(np.abs(o.astype("f8") - w))); ok(d <= tol, f"{what}: differs by {d}")
                    worst[name] = max(worst.get(name, 0), d)
            ok(b.guards_ok(), what + ": wrote outside an array")

def np_prepare(img, k, mean, scale): return (np.sqrt(np.clip((img/255. - .5)*k + .5, 0, 1)) - mean)*scale
def np_edges(rgb):
    pad = lambda a, y, x: np.pad(a, ((y, y), (x, x)), mode="edge"); rgb = rgb.astype("f8")
    g = .299*rgb[0] + .587*rgb[1] + .114*rgb[2]; H, W = g.shape
    bx = sum(pad(g, 0, 2)[:, k:k+W] for k in range(5)) * .2
    by = sum(pad(bx, 2, 0)[k:k+H] for k in range(5)) * .2
    p = pad(by, 1, 1); return np.sqrt((p[1:-1, 2:]-p[1:-1, :-2])**2 + (p[2:, 1:-1]-p[:-2, 1:-1])**2)

# ---- 1. the examples: every version the tuner may choose, and the simple generator, with block sizes that do and don't divide the image
SHAPES = [(1, 1), (1, 7), (5, 3), (33, 65), (200, 301)]
for name in ("prepare", "edges"):
    if name not in PARTS: continue
    P = prog[name].P; cfgs = gpu_kernels.configs(P) + [dict(plan=pl, simple=True) for pl in plans(P)]; nova_gpu.precompile(gpu, [(P, c) for c in cfgs]); cases = []
    for H, W in SHAPES:
        if name == "prepare": a = (rng.integers(0, 256, (3, H, W), dtype=np.uint8), 1.3, .4, 2.); o = np.zeros((3, H, W), "f4"); ref = np_prepare(*a)
        else: a = (rng.random((3, H, W), dtype=np.float32),); o = np.zeros((H, W), "f4"); ref = np_edges(*a)
        cpu = np.zeros_like(o); prog[name](*a, cpu); cases.append(((*a, o), [[ref], [cpu]]))
    for c in cfgs:
        pipe = nova_gpu.GpuPipeline(gpu, P, config=c)
        if not pipe.usable(): skipped += 1; pipe.close(); continue
        for a, wants in cases: check(name, pipe, a, wants, pipe.blocks() if a[-1].shape[-1] == 65 else pipe.blocks()[:2], 1e-5)
        pipe.close()

# ---- 2. matrix multiplication: every setting of the engine, on awkward shapes
if "matmul" in PARTS:
    def mat(ty): return nova.Program(f"""kernel m(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], o: mut Gpu[{ty}, N, M]) {{ o[i, j] = sum(k in 0..K) a[i, k] * b[k, j] }}
pipeline p(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], o: mut Gpu[{ty}, N, M]) {{ m(a, b, o) }}""")["p"]
    for ty in ("f32", "f64"):
        c = mat(ty); P = c.P; cfgs = gpu_kernels.configs(P)[::1 if ty == "f32" else 5] + [dict(plan=(), simple=True)] + [dict(plan=(), mm="cublas")]*bool(gpu.cublas); nova_gpu.precompile(gpu, [(P, x) for x in cfgs]); cases = []
        for n, k, m in [(1, 1, 1), (3, 2, 5), (17, 1, 47), (1, 300, 100), (57, 130, 49), (211, 97, 1), (64, 8, 64), (129, 17, 65), (256, 256, 256), (513, 520, 97), (100, 9, 1100)]:
            a, b = (rng.random(s).astype(CTN[ty])-.5 for s in ((n, k), (k, m))); o = np.zeros((n, m), CTN[ty]); cpu = o.copy(); c(a, b, cpu); cases.append(((a, b, o), [[a.astype("f8") @ b.astype("f8")], [cpu]]))
        for x in cfgs:
            pipe = nova_gpu.GpuPipeline(gpu, P, config=x)
            if not pipe.usable(): skipped += 1; pipe.close(); continue
            for a, wants in cases: check("matmul " + ty, pipe, a, wants, pipe.blocks()[:2], 1e-4 if ty == "f32" else 1e-12)
            pipe.close()
    # matrix steps between ordinary steps: each step must see the finished result of the step before it, and the tuner may pick any version
    c = nova.Program("""kernel half(a: Gpu[f32, N, K], o: mut Gpu[f32, N, K]) { o[i, j] = a[i, j] * 0.5 + 1.0 }
kernel m(a: Gpu[f32, N, K], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { o[i, j] = sum(k in 0..K) a[i, k] * b[k, j] }
kernel add(a: Gpu[f32, N, M], o: mut Gpu[f32, N, M]) { o[i, j] = a[i, j] - 3.0 }
pipeline p(a: Gpu[f32, N, K], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { let h: Gpu[f32, N, K]  let t: Gpu[f32, N, M]  half(a, h)  m(h, b, t)  add(t, o) }""")["p"]
    a, b = rng.random((301, 90), "f4") - .5, rng.random((90, 215), "f4") - .5; o = np.zeros((301, 215), "f4"); cpu = o.copy(); c(a, b, cpu)
    # a multiplication plus a row, with every setting of the engine
    for ty in ("f32", "f64"):
        c2 = nova.Program(f"""kernel m(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], d: Gpu[{ty}, M], o: mut Gpu[{ty}, N, M]) {{ o[i, j] = d[j] + (sum(k in 0..K) a[i, k] * b[k, j]) }}
pipeline p(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], d: Gpu[{ty}, M], o: mut Gpu[{ty}, N, M]) {{ m(a, b, d, o) }}""")["p"]
        cfgs = gpu_kernels.configs(c2.P, bool(gpu.cublas)); ok(len(cfgs) > 20 and all("mm" in x and x["mm"] != "cublas" for x in cfgs), "adding a row uses Nova's engine"); nova_gpu.precompile(gpu, [(c2.P, x) for x in cfgs]); sums = []
        for n_, k_, m_ in ((1, 1, 1), (130, 17, 129), (257, 100, 300)):
            a_, b_, d_ = (rng.random(s).astype(CTN[ty]) - .5 for s in ((n_, k_), (k_, m_), (m_,))); o_ = np.zeros((n_, m_), CTN[ty]); cpu_ = o_.copy(); c2(a_, b_, d_, cpu_); sums.append(((a_, b_, d_, o_), [[a_.astype("f8") @ b_ + d_], [cpu_]]))
        for x in cfgs:
            pipe = nova_gpu.GpuPipeline(gpu, c2.P, config=x)
            for a_, wants_ in sums: check("matmul plus a row " + ty, pipe, a_, wants_, pipe.blocks()[:1], 1e-4 if ty == "f32" else 1e-12)
            pipe.close()
    every = gpu_kernels.configs(c.P, bool(gpu.cublas)); two = [next(x for x in every if x["plan"] == {"h", "t"} and (x.get("mm") == "cublas") == lib) for lib in [False] + [True]*bool(gpu.cublas)]
    for x in two:
        pipe = nova_gpu.GpuPipeline(gpu, c.P, config=x); check("matmul in a chain", pipe, (a, b, o), [[(a.astype("f8")*.5 + 1) @ b - 3], [cpu]], pipe.blocks()[:3], 1e-4); pipe.close()
    pipe = nova_gpu.GpuPipeline(gpu, c.P).tune(a, b, o, configs=two); pipe(a, b, o); ok(np.abs(o - cpu).max() < 1e-4, "tuned chain"); pipe.close()
    off = nova_gpu.Gpu.__new__(nova_gpu.Gpu); off.want_cublas = False; ok(off.cublas is None, "cuBLAS can be turned off")
    print("cuBLAS:", f"version {gpu.cublas.version} checked" if gpu.cublas else "not found, so its checks are left out")

# ---- sums, averages and maximums over rows: the examples, and random programs in every version
if "rows" in PARTS:
    ai = nova.load(os.path.join(ROOT, "examples", "ai.nova"))
    for name in ("softmax", "softmax_back", "layer_norm"):
        c = ai[name]; P = c.P; cfgs = gpu_kernels.configs(P) + [dict(plan=nova.default_plan(P), simple=True)]; nova_gpu.precompile(gpu, [(P, x) for x in cfgs]); cases = []; ok(sum("rows" in x for x in cfgs) >= 8, "row versions exist")
        for n, k in [(1, 1), (3, 5), (70, 31), (9, 257), (130, 128), (5, 3000)]:
            x = ((rng.random((n, k)) - .5)*20).astype("f4"); X = x.astype("f8"); e = np.exp(X - X.max(1, keepdims=True)); y = e/e.sum(1, keepdims=True); g = rng.random((n, k), "f4"); w, b = rng.random(k, "f4"), rng.random(k, "f4")
            a, ref = {"softmax": ((x,), y), "softmax_back": ((y.astype("f4"), g), y*(g - (y*g).sum(1, keepdims=True))), "layer_norm": ((x, w, b, 1e-5), (X - X.mean(1, keepdims=True))/np.sqrt(X.var(1, keepdims=True) + 1e-5)*w + b)}[name]
            o = np.zeros((n, k), "f4"); cpu = o.copy(); c(*a, cpu); cases.append(((*a, o), [[ref], [cpu]]))
        for x in cfgs:
            pipe = nova_gpu.GpuPipeline(gpu, P, config=x)
            for a, wants in cases: check(name, pipe, a, wants, pipe.blocks()[:2], 1e-5)
            pipe.close()
    # softmax with -inf (masked values, whole masked rows) and +inf: NaN in the same places as the simple CPU version
    P = ai["softmax"].P
    for k in (5, 64, 300, 3000):
        x = rng.standard_normal((5, k)).astype("f4"); x[0] = -np.inf; x[1, ::2] = -np.inf; x[2, 1] = np.inf; x[3, :k//2] = -np.inf; cpu = np.zeros_like(x); ai["softmax"](x, cpu)
        for c in [c for c in gpu_kernels.configs(P) if "rows" in c]:
            o = np.zeros_like(x); p = nova_gpu.GpuPipeline(gpu, P, config=c); p(x, o); p.close(); nan = np.isnan(cpu)
            ok((np.isnan(o) == nan).all() and np.abs(o[~nan] - cpu[~nan]).max() <= 1e-6, f"softmax with infinities, {k} values, {c}: {o[:4, :4]} instead of {cpu[:4, :4]}")
    # matrix multiplications and sums down a column must not use the row code, which is very slow for them
    col = nova.Program("""kernel c(a: Gpu[f32, N, M], s: mut Gpu[f32, M]) { s[j] = sum(k in 0..N) a[k, j] }
pipeline p(a: Gpu[f32, N, M], s: mut Gpu[f32, M]) { c(a, s) }
kernel t(a: Gpu[f32, K, N], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { o[i, j] = sum(k in 0..K) a[k, i] * b[k, j] }
pipeline q(a: Gpu[f32, K, N], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { t(a, b, o) }""")
    for c in (col["p"], col["q"], prog["matmul"], prog["edges"], prog["prepare"]): ok(not any("rows" in x for x in [gpu_kernels.default(c.P), *gpu_kernels.configs(c.P)]), "row code used for " + c.P.name)
    for c in (prog["matmul"], prog["edges"], prog["prepare"], col["q"], ai["softmax"]): ok(not any("cols" in x for x in [gpu_kernels.default(c.P), *gpu_kernels.configs(c.P)]), "column code used for " + c.P.name)
    ok("cols" in gpu_kernels.default(col["p"].P), "column sums use the column code without tuning")
    for ty in ("f32", "f64"):
        c = nova.Program(f"""kernel c(a: Gpu[{ty}, N, M], b: Gpu[{ty}, N, M], m: Gpu[{ty}, N], w: Gpu[{ty}, M], s: mut Gpu[{ty}, M], z: mut Gpu[{ty}, M], q: mut Gpu[i32, M]) {{
  s[j] = sum(i in 0..N) (a[i, j] - m[i]) * b[i, j]  z[j] = (max(i in 0..N) b[i, j]) * w[j] - (sum(i in 0..N) a[i, j]) / {ty}(N)  q[j] = min(i in 0..N) i32(a[i, j] * 100.0) }}
kernel h(a: Gpu[{ty}, N, M], o: mut Gpu[{ty}, N, M]) {{ o[i, j] = a[i, j] * 2.0 }}
kernel e(s: Gpu[{ty}, M], a: Gpu[{ty}, N, M], o: mut Gpu[{ty}, N, M]) {{ o[i, j] = a[i, j] - s[j] }}
pipeline p(a: Gpu[{ty}, N, M], b: Gpu[{ty}, N, M], m: Gpu[{ty}, N], w: Gpu[{ty}, M], z: mut Gpu[{ty}, M], q: mut Gpu[i32, M], o: mut Gpu[{ty}, N, M]) {{ let d: Gpu[{ty}, N, M]  let s: Gpu[{ty}, M]  h(a, d)  c(d, b, m, w, s, z, q)  e(s, a, o) }}""")["p"]
        cfgs = gpu_kernels.configs(c.P); nova_gpu.precompile(gpu, [(c.P, x) for x in cfgs]); ok(sum("cols" in x for x in cfgs) >= 9, "column versions exist"); cases = []
        for n, m in [(1, 1), (3, 200), (257, 5), (300, 129), (2000, 40)]:
            a, b, r, w = (rng.random(s).astype(CTN[ty]) - .5 for s in ((n, m), (n, m), (n,), (m,))); outs = [np.zeros(m, CTN[ty]), np.zeros(m, "i4"), np.zeros((n, m), CTN[ty])]; cpu = [x.copy() for x in outs]; c(a, b, r, w, *cpu)
            A, B = a.astype("f8")*2, b.astype("f8"); ref = [B.max(0)*w - A.mean(0), cpu[1], a - ((A - r.astype("f8")[:, None])*B).sum(0)]; cases.append(((a, b, r, w, *outs), [ref, cpu]))
        for x in cfgs:
            pipe = nova_gpu.GpuPipeline(gpu, c.P, config=x)
            for a, wants in cases: check("columns " + ty, pipe, a, wants, pipe.blocks()[:1], 2e-4 if ty == "f32" else 1e-11)
            pipe.close()
    ok("rows" in gpu_kernels.default(ai["softmax"].P), "softmax uses the row code without tuning")
    import random
    R = random.Random(3); used = 0; programs = []
    for case in range(24):
        two = R.random() < .4; ty = R.choice(["f32", "f32", "f64"]); D, I = ("N, M", "i, j") if two else ("N", "i"); src = ""; rows, full = [], ["a", "b"]; steps = []; lets = ""; n = R.randint(3, 6)
        for s in range(n):
            last = s == n-1; one = not last and R.random() < .6; use = R.sample(rows, min(len(rows), 2)); f = R.choice(full); g = R.choice(full)
            el = f"{f}[{I}, k]" + (f" * {g}[{I}, k]" if R.random() < .4 else "") + (" + w[k]" if R.random() < .3 else "") + (f" + {f}.edge[{I}, k + 1]" if f in "ab" and R.random() < .3 else "") + "".join(f" {R.choice('+-')} {r}[{I}]" for r in use)
            if one: e = f"({R.choice(['sum', 'max', 'min'])}(k in 0..K) ({el})) * 0.01" + (f" + (sum(k in 0..K) abs({g}[{I}, k])) / {ty}(K)" if R.random() < .5 else "") + "".join(f" - {r}[{I}] * 0.1" for r in use)
            else: e = f"exp(min({el}, 1.0)) * 0.1 - {g}[{I}, k]"
            o = "o" if last else ("p" if one and not any("p" in x for x in rows) and R.random() < .5 else f"t{s}"); arrays = list(dict.fromkeys(["a", "b", *use, f, g])); T = lambda x: f"Gpu[{ty}, {D}]" if x in rows or (x == o and one) else f"Gpu[{ty}, {D}, K]"
            src += f"kernel k{s}({', '.join(f'{x}: {T(x)}' for x in arrays)}, w: Gpu[{ty}, K], {o}: mut {T(o)}) {{ {o}[{I}{'' if one else ', k'}] = {e} }}\n"; steps.append(f"k{s}({', '.join(arrays)}, w, {o})")
            if o[0] == "t": lets += f"let {o}: {T(o)}\n"
            (rows if one else full).append(o)
        P_ = "p" in rows; src += f"pipeline p(a: Gpu[{ty}, {D}, K], b: Gpu[{ty}, {D}, K], w: Gpu[{ty}, K], {f'p: mut Gpu[{ty}, {D}], ' if P_ else ''}o: mut Gpu[{ty}, {D}, K]) {{ {lets}{' '.join(steps)} }}"
        c = nova.Program(src)["p"]; P = c.P; cfgs = [x for x in gpu_kernels.configs(P) if "rows" in x or x["plan"] == nova.default_plan(P)]; k = R.sample(cfgs, min(12, len(cfgs))); programs.append((c, src, two, ty, P_, k)); used += sum("rows" in x for x in k)
    nova_gpu.precompile(gpu, [(c.P, x) for c, *_, k in programs for x in k])
    for c, src, two, ty, P_, k in programs:
        for sh in ([(2, 3, 5), (4, 7, 300)] if two else [(1, 1), (9, 70), (40, 257)]):
            a, b, w = (rng.random(s).astype(CTN[ty]) - .5 for s in (sh, sh, sh[-1:])); outs = [np.zeros(s, CTN[ty]) for s in [sh[:-1]]*P_ + [sh]]; ref = [x.copy() for x in outs]; c(a, b, w, *ref)
            for x in k: pipe = nova_gpu.GpuPipeline(gpu, c.P, config=x); check("random rows " + ty, pipe, (a, b, w, *outs), [ref], pipe.blocks()[:1], 2e-4 if ty == "f32" else 1e-11); pipe.close()
    ok(used > 40, "enough random programs use the row code"); print(f"{len(programs)} random programs with sums, {used} versions with the row code")

# ---- exp, log, sin, cos and pow: accuracy in units of the last digit, for ordinary numbers, all other bit patterns and special values
if "math" in PARTS:
    N = 1 << 20; special = [0, -0., 1, -1, 2, -2, 3, -3, .5, -.5, np.inf, -np.inf, np.nan, 1e-40, -1e-40, 1e30, -1e30, 1e22, 71476.5, 1e5]
    for ty, limit in (("f32", 3.), ("f64", 3.)):
        t = CTN[ty]; exact = np.float64 if ty == "f32" else np.longdouble; sp = np.array([*special, np.finfo(t).max, np.finfo(t).tiny], t); m = len(sp)**2
        bits = np.concatenate([np.repeat(sp, len(sp)), np.frombuffer(rng.bytes((N-m)*t().itemsize), t)]); power = np.concatenate([np.tile(sp, len(sp)), (rng.random(N-m)*20 - 10).astype(t)]); near = (rng.random(N)*160 - 80).astype(t)
        for f, inputs in [(f, [(near,), (bits,), ((rng.random(N) + .5).astype(t),)]) for f in ("exp", "log", "sin", "cos")] + [("atan2", [(bits, power), (near, (rng.random(N) - .5).astype(t)), (rng.standard_normal(N).astype(t), rng.standard_normal(N).astype(t))])] + [("pow", [(np.abs(near), power), (bits, power), (rng.integers(-20, 20, N).astype(t), rng.integers(-9, 9, N).astype(t))])]:
            arg = "a[i], b[i]" if f in ("pow", "atan2") else "a[i]"; c = nova.Program(f"kernel k(a: Gpu[{ty}, N], b: Gpu[{ty}, N], o: mut Gpu[{ty}, N]) {{ o[i] = {f}({arg}) }}\npipeline p(a: Gpu[{ty}, N], b: Gpu[{ty}, N], o: mut Gpu[{ty}, N]) {{ k(a, b, o) }}")["p"]; pipe = nova_gpu.GpuPipeline(gpu, c.P)
            for v in inputs:
                o = np.zeros(N, t); pipe(v[0], v[-1], o)
                with np.errstate(all="ignore"):
                    w = (np.power if f == "pow" else np.arctan2 if f == "atan2" else getattr(np, f))(*[x.astype(exact) for x in v]); r = w.astype(t); fin = np.isfinite(r) & np.isfinite(o); d = float((np.abs(o.astype(exact) - w)[fin] / np.spacing(np.abs(r[fin]))).max())
                ok(d <= limit, f"{f} {ty}: off by {d} units in the last digit"); ok(((o == r) | (np.isnan(o) & np.isnan(r)))[~fin].all(), f"{f} {ty}: special values"); worst[f"{f} {ty} (last digits)"] = max(worst.get(f"{f} {ty} (last digits)", 0), d)
            pipe.close()

# ---- 3. number conversions, which behave differently on GPUs if the generated code is careless
if "other" in PARTS:
    P = nova.Program("""kernel k(a: Gpu[f32, N], o: mut Gpu[u8, N], p: mut Gpu[i32, N], q: mut Gpu[i32, N]) {
      o[i] = u8(a[i])  p[i] = i32(a[i])  q[i] = i32(a[i]) + 1 }
    pipeline p(a: Gpu[f32, N], o: mut Gpu[u8, N], p: mut Gpu[i32, N], q: mut Gpu[i32, N]) { k(a, o, p, q) }""")["p"].P
    x = np.array([-5, 0, 3.9, 255, 300, 1e20, -1e20, np.nan, np.inf]*50, np.float32); r = [np.zeros(450, t) for t in ("u1", "i4", "i4")]; M, m = 2**31-1, -2**31
    want = [np.array(w*50) for w in ([0, 0, 3, 255, 255, 255, 0, 0, 255], [-5, 0, 3, 255, 300, M, m, 0, M], [-4, 1, 4, 256, 301, m, m+1, 1, m])]
    pipe = nova_gpu.GpuPipeline(gpu, P); check("conversions", pipe, (x, *r), [want], nova_gpu.BLOCKS[1], 0)
    # very tall arrays: more than 65535 blocks along y, so the kernels must loop (every version, and the simple one)
    tall = nova.Program("""kernel t(p: Gpu[f32, N, 3], q: mut Gpu[f32, N, 3]) { q[i, c] = p[i, 0] * f32(c + 1) + p.edge[i + 1, c] }
    kernel s(p: Gpu[f32, N, 3], q: mut Gpu[f32, N, 3]) { q[i, c] = p.edge[i - 1, c] + p.edge[i + 1, c] + p[i, c] }
    kernel m(p: Gpu[f32, N, 3], q: mut Gpu[f32, 3]) { q[c] = sum(k in 0..N) p[k, c] }
    pipeline a(p: Gpu[f32, N, 3], q: mut Gpu[f32, N, 3]) { t(p, q) }
    pipeline b(p: Gpu[f32, N, 3], q: mut Gpu[f32, N, 3]) { let u: Gpu[f32, N, 3]  s(p, u)  s(u, q) }
    pipeline c(p: Gpu[f32, N, 3], q: mut Gpu[f32, 3]) { m(p, q) }""")
    n = 3_000_000; p = (rng.random((n, 3)) - .5).astype("f4"); e = np.concatenate([p[1:], p[-1:]]); s_ = lambda a: np.concatenate([a[:1], a[:-1]]) + np.concatenate([a[1:], a[-1:]]) + a
    for name, want, tol in (("a", p[:, :1]*np.arange(1, 4) + e, 1e-6), ("b", s_(s_(p.astype("f8"))), 1e-5), ("c", p.astype("f8").sum(0), 2e-2)):
        P = tall[name].P
        for c in gpu_kernels.configs(P) + [dict(plan=nova.default_plan(P), simple=True)]:
            pipe = nova_gpu.GpuPipeline(gpu, P, config=c); o = np.zeros(want.shape, "f4")
            for bl in pipe.blocks()[:3]:
                if bl and not pipe.fits(bl): continue
                o[...] = 0; pipe(p, o, block=bl) if bl else pipe(p, o); ok(np.abs(o - want).max() <= tol, f"tall array {name} {c} block {bl}: off by {np.abs(o - want).max()}")
            pipe.close()
    sys.path.insert(0, ROOT + "/tests"); import terrain_ref as TR
    # geospatial products and point clouds (examples/geo.nova, examples/points.nova): a sample of the versions the tuner may try
    import geo_ref as GR
    geo, pts = nova.load(ROOT + "/examples/geo.nova"), nova.load(ROOT + "/examples/points.nova"); R_ = np.random.default_rng(4)
    z = TR.heights((150, 233), 3); z[:3, :4] = 100.0; A, T, I, Rg = GR.terrain(z)
    for c in R_.permutation(gpu_kernels.configs(geo["all_maps"].P))[:12].tolist() + [dict(plan=nova.default_plan(geo["all_maps"].P), simple=True)]:
        pipe = nova_gpu.GpuPipeline(gpu, geo["all_maps"].P, config=c); o = [np.zeros(z.shape, "f4") for _ in range(4)]; pipe(z, *o); pipe.close()
        ok(GR.aspect_close(o[0], A) and np.allclose(o[1], T, atol=2e-3) and np.allclose(o[2], I, atol=2e-3) and np.allclose(o[3], Rg, atol=2e-3), f"all_maps on the GPU, {c}")
    red, nir = (R_.integers(0, 65536, (70, 90)).astype("u2") for _ in range(2)); red[0, 0] = nir[0, 0] = 0; o = np.zeros(red.shape, "f4")
    pipe = nova_gpu.GpuPipeline(gpu, geo["ndvi_map"].P); pipe(red, nir, o); pipe.close(); ok(np.allclose(o, GR.ndvi(red, nir), atol=1e-6), "ndvi_map on the GPU")
    n = 5000; p = (R_.random((n, 3))*[120, 90, 30] - [10, 5, 0]).astype("f4"); ref = (R_.random((777, 3))*[100, 80, 30]).astype("f4"); dem = (R_.random((9, 11))*20).astype("f4")
    m = np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]], "f4"); t = np.array([3, -4, 1], "f4"); lo, hi = np.array([0, 0, 5], "f4"), np.array([60, 70, 25], "f4")
    Q, IN, HAG, DIST = GR.points(p, m, t, lo, hi, dem, 5.0, 85.0, 10.0, ref); near = (np.abs(Q - lo) < 1e-3).any(1) | (np.abs(Q - hi) < 1e-3).any(1)
    for name, args, test in (("move_and_crop", lambda: (p, m, t, lo, hi, np.zeros_like(p), np.zeros(n, "u1")), lambda a: np.allclose(a[5], Q, atol=1e-4) and ((a[6] == 1) == IN)[~near].all()),
                             ("height_above_ground", lambda: (p, dem, 5.0, 85.0, 10.0, np.zeros(n, "f4")), lambda a: np.allclose(a[5], HAG, atol=1e-4)),
                             ("cloud_distance", lambda: (p, ref, np.zeros(n, "f4")), lambda a: np.allclose(a[2], DIST, atol=1e-4))):
        P = pts[name].P
        for c in R_.permutation(gpu_kernels.configs(P))[:8].tolist() + [dict(plan=nova.default_plan(P), simple=True)]:
            pipe = nova_gpu.GpuPipeline(gpu, P, config=c); a = args(); pipe(*a); pipe.close(); ok(test(a), f"{name} on the GPU, {c}")
    # everyday GIS analysis (examples/analysis.nova), a sample of the versions the tuner may try
    sys.path.insert(0, ROOT + "/bench"); import analysis as AN
    an = nova.load(ROOT + "/examples/analysis.nova"); shape = (150, 234); D = dict(z=TR.heights(shape, 5, holes=False)); D["z"][:2, :3] = 50.0
    for k in ("blue", "green", "red", "nir", "swir"): D[k] = R_.integers(0, 10000, shape).astype("u2"); D[k][0, 0] = 0
    for t, (name, args, outs) in AN.nova_calls(D, AN.TASKS).items():
        want = AN.calc(np, D, t, np.float64)
        for c in R_.permutation(gpu_kernels.configs(an[name].P))[:6].tolist() + [dict(plan=nova.default_plan(an[name].P), simple=True)]:
            for o in outs: o[...] = 0
            pipe = nova_gpu.GpuPipeline(gpu, an[name].P, config=c); pipe(*args); pipe.close(); wrong = AN.wrong(t, outs[0] if len(outs) == 1 else tuple(outs), want)
            ok(wrong <= AN.SHARE.get(t, 0), f"analysis {t} on the GPU, {c}: wrong in {wrong:.2%} of cells")
    sys.path.insert(0, ROOT + "/examples"); import nearest
    find = nearest.Nearest(gpu=gpu)
    for p_, r_ in GR.nearest_cases(np.random.default_rng(12)):
        ok(np.allclose(find(p_, r_), GR.nearest_ref(p_, r_), rtol=1e-5, atol=1e-5), f"nearest on the GPU, {len(p_)} against {len(r_)}")
    # terrain maps with missing cells, in every version the tuner may try
    tp = nova.load(ROOT + "/examples/terrain.nova")
    for name in ("relief_nodata", "terrain_nodata"):
        P = tp[name].P; cfgs = gpu_kernels.configs(P); nova_gpu.precompile(gpu, [(P, c) for c in cfgs]); cases = []
        for shape in [(1, 1), (5, 3), (70, 45), (300, 517)]:
            z = TR.heights(shape, shape[0]); o = [np.zeros(shape, "f4") for _ in range(2)]; cpu = [x.copy() for x in o]; tp[name](z, TR.CELL, *TR.SUN, TR.ND, *cpu)
            cases.append(((z, TR.CELL, *TR.SUN, TR.ND, *o), [list(TR.reference(z, name.startswith("terrain"), TR.ND)), cpu]))
        for c in cfgs:
            pipe = nova_gpu.GpuPipeline(gpu, P, config=c)
            if not pipe.usable(): skipped += 1; pipe.close(); continue       # too many registers for its block, as in tune()
            for a_, wants_ in cases: check(name, pipe, a_, wants_, pipe.blocks()[:2], 2e-3)
            pipe.close()

    # division by a constant must give exactly the CPU's result for every u8 value
    for d in ("255.0", "3.0", "7.0", "0.1", "1000.0", "256.0"):
        c = nova.Program(f"""kernel k(a: Gpu[u8, N], o: mut Gpu[f32, N]) {{ o[i] = f32(a[i]) / {d} }}
pipeline p(a: Gpu[u8, N], o: mut Gpu[f32, N]) {{ k(a, o) }}""")["p"]
        x = np.arange(256, dtype=np.uint8); o = np.zeros(256, "f4"); pipe = nova_gpu.GpuPipeline(gpu, c.P); pipe(x, o); ok(np.array_equal(o, x.astype("f4") / np.float32(d)), "division by " + d); pipe.close()
    # 64-bit indexes, normally used only for huge arrays
    c = prog["edges"]; a = rng.random((3, 90, 170), "f4"); w, o = np.zeros((90, 170), "f4"), np.zeros((90, 170), "f4"); c(a, w)
    for cfg in (dict(plan=("g", "bx", "by"), tile=(32, 32, 32, 8)), dict(plan=("bx",), unroll=4)):
        pipe = nova_gpu.GpuPipeline(gpu, c.P, config=cfg); ok(pipe.narrow, "32-bit indexes are used"); pipe.launches, pipe.fns, pipe.narrow = pipe.build(True); pipe(a, o); ok(np.abs(o - w).max() < 1e-5, "64-bit indexes"); pipe.close()
    # the tuner gives the arrays back unchanged and the tuned pipeline is right
    pipe = nova_gpu.GpuPipeline(gpu, c.P); o[:] = 7; pipe.tune(a, o, configs=[dict(plan=("bx",), unroll=u) for u in (1, 4)]); ok((o == 7).all(), "tune leaves the output alone"); pipe(a, o); ok(np.abs(o - w).max() < 1e-5, "tuned edges"); pipe.close()

    # ---- 4. bad calls are refused before the GPU is used
    e = nova_gpu.GpuPipeline(gpu, prog["edges"].P); z = np.zeros((4, 8, 8), "f4")
    for bad in [(z[:3], np.zeros((8, 9), "f4")), (z[:3].astype("f8"), np.zeros((8, 8), "f4")), (np.zeros((3, 0, 8), "f4"), np.zeros((0, 8), "f4"))]:
        try: e(*bad); ok(False, "unsafe call accepted")
        except (TypeError, nova_gpu.GpuError): ok(True, "")
print("largest difference from the CPU:", ", ".join(f"{n} {d:.1e}" for n, d in worst.items()))
print(f"all {passed} GPU checks passed ({', '.join(PARTS)}); {skipped} runs skipped because the kernel is too large for that block size")
