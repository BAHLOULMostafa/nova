"""+=, max= and min= at calculated places (scatter). Run: python3 tests/test_scatter.py
Every version (CPU with own copies or atomic operations, any number of threads, CUDA in emulation, the real GPU) must match NumPy's ufunc.at,
exactly for max=, min= and whole numbers, and up to rounding for sums of decimals, whose order changes with the threads."""
import ctypes, os, random, subprocess, sys, tempfile
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import nova
import concurrent.futures
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
def prebuild(jobs):
    """Run GCC for many versions at once, 4 at a time. The tests then find them in the cache."""
    codes = {nova.emit_c(P, **kw) for P, kw in jobs}
    with concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as ex: list(ex.map(nova.build, codes))
def report(): print(f"all {passed} scatter checks passed")

# ---- 1. programs that must be rejected
S = "kernel k(a: Gpu[f32, N], h: Gpu[i32, N], o: mut Gpu[%s, M]) { %s }"
BAD = [
 (S % ("f32", "o[h[i]] = a[i]"), "data race"),
 (S % ("u8", "o[h[i]] += 1"), "need an f32, f64 or i32"),
 (S % ("f32", "o[h[i]] += h[i]"), "expected f32"),
 (S % ("f32", "o[a[i]] += a[i]"), "expected i32"),
 (S % ("f32", "o[h[i]] += a[i] let z = o[0]"), "other threads"),
 (S % ("f32", "o[h[i], 0] += a[i]"), "2 indexes"),
 (S % ("f32", "o[h[i]] += a[i] o[h[i]] max= a[i]"), "written twice"),
 (S % ("f32", "o[h[i]] += a[i + 1]"), "outside"),
 ("kernel k(a: Gpu[f32, N], o: mut Gpu[f32, M]) { o[0] += 1.0 }", "plain position"),
 ("kernel k(a: Gpu[f32, N], b: Gpu[f32, M], o: mut Gpu[f32, M]) { o[0] += a[i] + b[i] }", "shape mismatch"),
 ("kernel k(a: Gpu[f32, N], h: Gpu[i32, N], o: mut Gpu[f32, M], p: mut Gpu[f32, N]) { o[h[i]] += a[i] p[i] = a[i] }", "both writes"),
 ("kernel k(a: Gpu[f32, N], h: Gpu[i32, N], o: Gpu[f32, M]) { o[h[i]] += a[i] }", "read-only"),
]
for src, why in BAD:
    try: nova.Program(src); ok(False, "accepted: " + src)
    except nova.NovaError as e: ok(why in e.msg, f"{src}\n  gave: {e.msg}\n  wanted: {why}"); e.show(src)

# ---- 2. random programs against NumPy
R = random.Random(11); rng = np.random.default_rng(5)
NP = {"f32": np.float32, "f64": np.float64, "i32": np.int32}
START = {"+": 0, "max": -np.inf, "min": np.inf}
def case(k):
    two = R.random() < .4; P = "[i, j]" if two else "[i]"; shape = (R.randint(1, 300), R.randint(1, 150)) if two else (R.choice([R.randint(1, 3000), R.randint(33000, 60000)]),)
    ty = R.choice(["f32", "f64", "i32"]); op = R.choice(["+", "max", "min"]); nd = R.choice([1, 2, 3])
    dims = {1: ["M"], 2: ["H", "W"], 3: [2, "H", "W"]}[nd]; size = {"M": R.randint(1, 300), "H": R.randint(1, 40), "W": R.randint(1, 40)}
    a = rng.normal(0, 3, shape).astype("f4"); a.flat[::R.randint(5, 50)] = np.nan
    pre = R.random() < .5; src_a = "b" if pre else "a"; A = a * np.float32(2) if pre else a
    hs = [rng.integers(-2, (d if isinstance(d, int) else size[d]) + 2, shape).astype("i4") for d in dims]
    idx, ref = [], []
    for n, d in enumerate(dims):
        c = R.random()
        if d == 2: idx.append(f"if h{n}{P} > 0 {{ 1 }} else {{ 0 }}"); ref.append(np.where(hs[n] > 0, 1, 0))
        elif c < .5: idx.append(f"h{n}{P}"); ref.append(hs[n])
        elif c < .8:
            f = np.floor(A * np.float32(4)); idx.append(f"i32(floor({src_a}{P} * 4.0))"); ref.append(np.where(np.isnan(f), 0, f).astype(np.int64))
        else: idx.append(f"h{n}{P} + 1"); ref.append(hs[n] + 1)
    if ty == "f32": val, v = R.choice([(f"{src_a}{P}", A), (f"{src_a}{P} * 2.0 - 1.0", A * np.float32(2) - np.float32(1))])
    elif ty == "f64": val, v = f"f64({src_a}{P}) * 0.5", A.astype("f8") * 0.5
    else: val, v = R.choice([(f"h0{P}", hs[0]), ("1", np.ones(shape, "i4")), (f"i32(floor({src_a}{P}))", np.where(np.isnan(A), 0, np.floor(A)).astype("i4"))])
    post = R.random() < .5; D = ", ".join(map(str, dims)); I = "ijk"[:len(shape)]; T = f"Gpu[{ty}, {D}]"; ivs = ", ".join(["e", "f", "g"][:nd])
    one = "1.0" if ty != "i32" else "1"; one = "1.0" if ty == "f32" else one; one = f"f64(1.0)" if ty == "f64" else one
    arrs = f"a: Gpu[f32, {', '.join(['N', 'K'][:len(shape)])}]"; hdecl = "".join(f", h{n}: Gpu[i32, {', '.join(['N', 'K'][:len(shape)])}]" for n in range(nd))
    src = f"kernel pre({arrs}, b: mut Gpu[f32, {', '.join(['N', 'K'][:len(shape)])}]) {{ b{P} = a{P} * 2.0 }}\n" if pre else ""
    src += f"kernel sc({arrs.replace('a:', src_a + ':')}{hdecl}, o: mut {T}) {{\n  let v = {val}\n  o[{', '.join(idx)}] {op}= v\n}}\n"
    if post: src += f"kernel post(o: {T}, q: mut {T}) {{ q[{ivs}] = o[{ivs}] + {one} }}\n"
    hs_args = "".join(f", h{n}" for n in range(nd)); out = "q" if post else "o"
    src += f"pipeline p({arrs}{hdecl}, {out}: mut {T}) {{\n" + (f"  let b: Gpu[f32, {', '.join(['N', 'K'][:len(shape)])}]\n  pre(a, b)\n" if pre else "")
    src += (f"  let o: {T}\n" if post else "") + f"  sc({src_a}{hs_args}, o)\n" + ("  post(o, q)\n" if post else "") + "}"
    oshape = tuple(d if isinstance(d, int) else size[d] for d in dims)
    keep = np.ones(shape, bool)
    for r_, s_ in zip(ref, oshape): keep &= (r_ >= 0) & (r_ < s_)
    vals = v[keep]; where = tuple(r_[keep] for r_ in ref)
    if op != "+" and ty != "i32": ok_ = ~np.isnan(vals); vals = vals[ok_]; where = tuple(w[ok_] for w in where)
    st = START[op]; st = (np.iinfo("i4").min if op == "max" else np.iinfo("i4").max) if ty == "i32" and op != "+" else st
    want = np.full(oshape, st, NP[ty]); {"+": np.add, "max": np.maximum, "min": np.minimum}[op].at(want, where, vals.astype(NP[ty]))
    scale = np.zeros(oshape); np.add.at(scale, where, np.abs(vals.astype("f8")))
    if post: want = (want + NP[ty](1)).astype(NP[ty])
    args = [a] + hs + [np.zeros(oshape, NP[ty])]
    return dict(src=src, args=args, want=want, scale=scale, exact=op != "+" or ty == "i32", name=f"case {k}: {op}= {ty}, {len(shape)}-D positions, {nd}-D output" + ", fused step before" * pre + ", step after" * post)
def same(got, c, strict=False):
    if c["exact"] or strict: return np.array_equal(got, c["want"], equal_nan=True)
    return np.allclose(got, c["want"], rtol=0, atol=0, equal_nan=True) or bool(np.all(np.isclose(got, c["want"], rtol=1e-5, equal_nan=True) | (np.abs(got.astype("f8") - c["want"]) <= 1e-5 * c["scale"] + 1e-6)))
def big(k, ty, op, M, shape):
    """outputs too large for the GPU's copies in shared memory, so that those versions add to them directly; and long runs of the same place"""
    P = "[i, j]" if len(shape) == 2 else "[i]"; a = rng.normal(0, 3, shape).astype("f4"); a.flat[::7] = np.nan
    h = np.where(rng.random(shape) < .7, np.arange(a.size).reshape(shape) // 50 % (M + 6) - 3, rng.integers(-3, M + 3, shape)).astype("i4")
    D = ", ".join(["N", "K"][:len(shape)]); val, v = ("f64(a" + P + ")", a.astype("f8")) if ty == "f64" else ("a" + P, a)
    src = f"kernel sc(a: Gpu[f32, {D}], h: Gpu[i32, {D}], o: mut Gpu[{ty}, M]) {{\n  o[h{P}] {op}= {val}\n}}\npipeline p(a: Gpu[f32, {D}], h: Gpu[i32, {D}], o: mut Gpu[{ty}, M]) {{ sc(a, h, o) }}"
    keep = (h >= 0) & (h < M); vals, where = v[keep], h[keep]
    if op != "+": ok_ = ~np.isnan(vals); vals, where = vals[ok_], where[ok_]
    want = np.full(M, START[op], NP[ty]); {"+": np.add, "max": np.maximum, "min": np.minimum}[op].at(want, where, vals); scale = np.zeros(M); np.add.at(scale, where, np.abs(vals.astype("f8")))
    return dict(src=src, args=[a, h, np.zeros(M, NP[ty])], want=want, scale=scale, exact=op != "+", name=f"big case {k}: {op}= {ty} into {M} places, {len(shape)}-D positions")
cases = [case(k) for k in range(int(os.environ.get("NOVA_FUZZ", 40)))] + [big(0, "f32", "max", 20000, (200000,)), big(1, "f64", "+", 5000, (300, 700)), big(2, "f32", "min", 2000, (257, 999))]
for c in cases: c["c"] = nova.Program(c["src"])["p"]
versions = [(pl, th, sp) for th in (1, 3) for sp in (0, 1, 2) for pl in (None, "all")]
prebuild([(c["c"].P, dict(plan=c["c"].P.temps if pl else None, threads=th, mm=(("scatter", sp),))) for c in cases for pl, th, sp in versions])
for c in cases:
    for pl, th, sp in versions:
        comp = c["c"]; comp.set(comp.P.temps if pl else None, th, (), None, (("scatter", sp),)); out = c["args"][-1]; out[...] = 7
        comp(*c["args"]); ok(same(out, c, th == 1), f"{c['name']}, plan {pl}, {th} threads, spread {sp}\n{c['src']}")
print(f"{len(cases)} random scatter programs match NumPy on the CPU, in {len(versions)} versions each")

# Block by block (few places, such as statistics by zone) must give the same bits as one by one: runs of one place and noise, -0 and +0, NaN, places outside, rows of any length
zones = nova.load(ROOT + "/examples/zonal.nova"); quick = 0
for H, W in ((1, 40000), (37, 1003), (300, 530), (40001, 1), (5000, 15)):
    v = (rng.random((H, W), "f4")*100 - 5).astype("f4"); v[::7, ::5] = np.nan; v[H//3:H//2] = 0; v[H//3:H//2, ::2] = -0.0; v[:, W//2:W//2 + 40] = -9999
    for name, zone in (("patches", (np.arange(H)[:, None]//9 + np.arange(W)//23) % 13), ("noise", rng.integers(0, 13, (H, W))), ("one zone", np.full((H, W), 3))):
        zone = zone.astype("u1")
        for th in (1, 3):
            res = []
            for block in (0, 1):
                o = [np.zeros(11, "i4"), np.zeros(11), np.zeros(11, "f4"), np.zeros(11, "f4")]; h = np.zeros(37, "i4"); mm = (("scatter", 1), ("block", block))
                zones["zonal_stats"].set(None, th, (), None, mm)(zone, v, -9999.0, *o); zones["histogram"].set(None, th, (), None, mm)(v, 0.0, 2.0, h); res.append(b"".join(q.tobytes() for q in (*o, h)))
            ok(res[0] == res[1], f"block by block, {H} x {W}, {name}, {th} threads"); quick += 1
ok("nv_few" in nova.emit_c(zones["zonal_stats"].P) and "nv_few" not in nova.emit_c(zones["zonal_stats"].P, mm=(("block", 0),)), "both versions exist"); print(f"adding block by block gives the same bits, {quick} times")

# OpenMP may start fewer threads than asked (OMP_THREAD_LIMIT): the copies of the threads that never ran must not be added.
# Also shapes with fewer rows than threads, in 2 to 4 dimensions: every cell must be counted exactly once.
FEWER = """
import sys; sys.path.insert(0, sys.argv[1])
import nova, numpy as np
two = nova.Program("kernel k(a: Gpu[i32, H, W], o: mut Gpu[i32, N]) { o[a[y, x]] += 1 }\\npipeline p(a: Gpu[i32, H, W], o: mut Gpu[i32, N]) { k(a, o) }")["p"]
three = nova.Program("kernel k(a: Gpu[i32, C, H, W], o: mut Gpu[i32, N]) { o[a[c, y, x]] += 1 }\\npipeline p(a: Gpu[i32, C, H, W], o: mut Gpu[i32, N]) { k(a, o) }")["p"]
four = nova.Program("kernel k(a: Gpu[i32, D, C, H], b: Gpu[i32, W], o: mut Gpu[i32, N]) { o[a[d, c, y] + b[x]] += 1 }\\npipeline p(a: Gpu[i32, D, C, H], b: Gpu[i32, W], o: mut Gpu[i32, N]) { k(a, b, o) }")["p"]
bad = 0
for sp in (1, 2):
    for f, shapes in ((two, ((300, 301), (1, 90001), (2, 50001), (90001, 1))), (three, ((3, 5, 7001), (1, 2, 50001), (41, 43, 47))), (four, ((3, 2, 5, 3001), (7, 1, 3, 4001)))):
        f.set(None, 8, (), None, (("scatter", sp),))
        for sh in shapes:
            a = np.random.default_rng(1).integers(-2, 70, sh).astype("i4"); args = [a] if len(sh) < 4 else [a[..., 0].copy(), a[0, 0, 0].copy()]; p = a if len(sh) < 4 else args[0][..., None] + args[1]; want = np.bincount(p[(p >= 0) & (p < 60)], minlength=60)
            for _ in range(5):
                junk = [np.full(n, 123456, "i4") for n in (60, 92, 420, 644, 676) for _ in range(20)]; del junk       # so that memory from malloc is not zero
                o = np.full(60, 7, "i4"); f(*args, o); bad += int((o != want).any())
print(bad)
"""
for limit in (None, "1", "3"):
    env = {k: v for k, v in os.environ.items() if k != "OMP_THREAD_LIMIT"} | ({"OMP_THREAD_LIMIT": limit} if limit else {})
    r = subprocess.run([sys.executable, "-c", FEWER, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))], env=env, text=True, capture_output=True)
    ok(r.returncode == 0 and r.stdout.strip() == "0", f"8 threads asked, limit {limit}: {r.stdout.strip()} wrong results {r.stderr[-300:]}")
print("fewer threads than asked, and shapes with few rows: every value is added exactly once")

# ---- 3. the order of -0 and +0, NaN, and nothing at all
src = """kernel k(a: Gpu[f32, N], h: Gpu[i32, N], hi: mut Gpu[f32, M], lo: mut Gpu[f32, M], n: mut Gpu[i32, M], s: mut Gpu[f64, M]) {
  hi[h[i]] max= a[i]
  lo[h[i]] min= a[i]
  n[h[i]] += 1
  s[h[i]] += f64(a[i])
}
pipeline p(a: Gpu[f32, N], h: Gpu[i32, N], hi: mut Gpu[f32, M], lo: mut Gpu[f32, M], n: mut Gpu[i32, M], s: mut Gpu[f64, M]) { k(a, h, hi, lo, n, s) }"""
zero = nova.Program(src)["p"]; a = np.tile(np.array([-0.0, 0.0, np.nan, -0.0], "f4"), 20000); h = np.tile(np.array([0, 0, 1, 2], "i4"), 20000)
def zero_check(run, what):
    hi, lo, s = np.full(4, 5, "f4"), np.full(4, 5, "f4"), np.full(4, 5, "f8"); n = np.full(4, 5, "i4"); run(a, h, hi, lo, n, s)
    ok(list(np.signbit(hi[:3])) == [False, True, True] and hi[1] == -np.inf and list(np.signbit(lo[:3])) == [True, False, True] and lo[1] == np.inf, f"{what}: max=/min= of -0, +0 and NaN: {hi} {lo}")
    ok(list(n) == [40000, 20000, 20000, 0] and np.isnan(s[1]) and s[0] == 0 and s[3] == 0 and hi[3] == -np.inf and lo[3] == np.inf, f"{what}: counts, NaN sums and empty places")
for th in (1, 3):
    for sp in (1, 2): zero.set(None, th, (), None, (("scatter", sp),)); zero_check(zero, f"CPU, {th} threads, spread {sp}")
cases.append(dict(c=zero, zero=True, name="-0, +0 and NaN"))

# ---- 4. the tuner tries both ways of spreading the work and keeps the result right
c = cases[0]; c["c"].tune(*c["args"], reps=2); out = c["args"][-1]; out[...] = 7; c["c"](*c["args"]); ok(same(out, c), "tuned " + c["name"])
ok(any(dict(k[4]).get("scatter") == 2 for k in c["c"].tried) and any(dict(k[4]).get("scatter") == 1 for k in c["c"].tried), "the tuner tries both ways")

# ---- 5. generated CUDA code: run in emulation, and compile for a real NVIDIA target
def ptr(a): return ctypes.c_void_p(a.ctypes.data)
emu = [c for c in cases if not c.get("zero")][:16]
with tempfile.TemporaryDirectory() as tmp:
    code = nova.CUDA_HEAD + nova.HELPERS + 'extern "C" {\n' + "\n".join(nova.emit_cuda(c["c"].P, None, f"_{i}", 0, head=False) for i, c in enumerate(emu)) + "\n}"
    open(tmp + "/t.cu", "w").write(code); open(tmp + "/cuda_runtime.h", "w").write(open(os.path.join(ROOT, "nova_include", "cuda_stub.h")).read())
    open(tmp + "/math.h", "w").write(open(os.path.join(ROOT, "nova_include", "math_stub.h")).read())
    ptx = subprocess.Popen(["clang++", "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_75", "-nocudainc", "-nocudalib", "-Wno-unknown-cuda-version", "-O2", "-S", "-I", tmp, tmp + "/t.cu", "-o", tmp + "/t.ptx"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    r = subprocess.run(["g++", "-O1", "-x", "c++", "-DNOVA_EMULATE", "-I", ROOT, "-shared", "-fPIC", tmp + "/t.cu", "-o", tmp + "/t.so"], capture_output=True, text=True)
    ok(r.returncode == 0, "emulated CUDA build\n" + r.stderr[:2000]); lib = ctypes.CDLL(tmp + "/t.so")
    for i, c in enumerate(emu):
        P = c["c"].P; dims = nova.match(P, c["args"]); out = c["args"][-1]; out[...] = 7
        rc = lib[f"nova_p_{i}"](*[ctypes.c_int64(dims[d]) for d in P.dims], *[ptr(x) for x in c["args"]]); ok(rc == 0 and same(out, c, True), f"CUDA emulation: {c['name']}\n{c['src']}")
    err = ptx.communicate()[1]; ok(ptx.returncode == 0, "NVIDIA PTX build\n" + err[:3000])
    t = open(tmp + "/t.ptx").read(); ok("atom.global" in t or "red.global" in t, "the PTX uses the GPU's atomic operations")
print(f"{len(emu)} of them also match in CUDA emulation; the PTX builds")

# ---- 6. the real GPU, if there is one: the simple and the fast generator, every version the tuner may try
import nova_gpu, gpu_kernels
try: gpu = nova_gpu.Gpu()
except nova_gpu.GpuError as e: print("no GPU test:", e)
else:
    ran = 0; todo = [(c, cfg) for c in cases for cfg in [dict(plan=c["c"].P.temps, simple=True)] + gpu_kernels.configs(c["c"].P)]
    nova_gpu.precompile(gpu, [(c["c"].P, cfg) for c, cfg in todo])
    for c, cfg in todo:
        g = nova_gpu.GpuPipeline(gpu, c["c"].P, config=cfg)
        if c.get("zero"): zero_check(g, f"GPU {cfg}")
        else: out = c["args"][-1]; out[...] = 7; g(*c["args"]); ok(same(out, c), f"GPU {cfg}: {c['name']}\n{c['src']}")
        g.close(); ran += 1
    print(f"and on {gpu.name}, in {ran} versions")
    for c in [c for c in cases if not c.get("zero")][:6]:          # the tuner also tries other block sizes: every one must keep the result
        g = nova_gpu.GpuPipeline(gpu, c["c"].P); g.tune(*c["args"]); out = c["args"][-1]; out[...] = 7; g(*c["args"]); ok(same(out, c), f"tuned on the GPU: {c['name']}\n{c['src']}"); g.close()
report()
