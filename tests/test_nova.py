"""Run: python3 tests/test_nova.py"""
import concurrent.futures, ctypes, itertools, os, random, subprocess, sys, tempfile
os.environ.setdefault("OMP_WAIT_POLICY", "passive"); os.environ.setdefault("OMP_NUM_THREADS", "2")     # so several test runs can share the CPU
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova
CTN = {'f32': np.float32, 'f64': np.float64}
rng = np.random.default_rng(1); passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
def prebuild(jobs):
    """Run GCC for many versions at once, 4 at a time. The tests then find them in the cache."""
    codes = set()       # different settings can give the same code
    for P, kw in jobs:
        try: codes.add(nova.emit_c(P, **kw))
        except nova.TooBig: pass
    with concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as ex: list(ex.map(nova.build, codes))
def close(a, b): return np.allclose(a, b, rtol=2e-4, atol=2e-4)

# ---- 1. programs that must be rejected, each with the expected reason
K = "kernel k(a: Gpu[f32, N], out: mut Gpu[f32, N]) { %s }"
P = "kernel k(a: Gpu[f32, N], out: mut Gpu[f32, N]) { out[i] = a[i] }\nkernel two(a: Gpu[f32, N], b: Gpu[f32, N], out: mut Gpu[f32, N]) { out[i] = a[i] + b[i] }\n"
BAD = [
 (K % "out[0] = a[0]", "data race"), (K % "out[i / 2] = a[i]", "data race"), (K % "out[i + 1] = a[i]", "data race"),
 ("kernel k(a: Gpu[f32, N], h: Gpu[i32, N], out: mut Gpu[f32, N]) { out[h[i]] = a[i] }", "data race"),
 ("kernel k(a: Gpu[f32, N, N], out: mut Gpu[f32, N, N]) { out[i, i] = a[i, i] }", "used twice"),
 ("kernel k(o: mut Gpu[f32, N], p: mut Gpu[f32, N, M]) { p[i, j] = 1.0 o[i] = 2.0 }", "data race"),
 (K % "out[i] = a[i] let z = out.edge[i + 1]", "data race"), (K % "out[i] = out[i]", "before it is written"),
 (K % "out[i] = a[i + 1]", "outside"), (K % "out[i] = a[i - 1]", "outside"), (K % "out[i] = a[1]", "outside"),
 (K % "out[i] = sum(k in 0..3) a[k]", "outside"), (K % "a[i] = 1.0", "read-only"),
 ("kernel k(a: Gpu[f32, N], out: mut Gpu[f32, M]) { out[i] = a[i] }", "outside"),
 ("kernel k(a: Gpu[f32, 3, N], out: mut Gpu[f32, N]) { out[i] = a[3, i] }", "outside"),
 ("kernel k(a: Cpu[f32, N], out: mut Gpu[f32, N]) { out[i] = a[i] }", "CPU memory"),
 (K % "out[i] = i", "expected f32"), (K % "out[i] = a[i] + i", "expected f32"), (K % "let z = i / 0 out[i] = a[i]", "positive constant"),
 (K % "let z = i / i out[i] = a[i]", "positive constant"), (K % "out[i] = b[i]", "not an array"), (K % "out[i] = q", "not defined"),
 (K % "let int = 1.0 out[i] = a[i]", "reserved"), (K % "out[i] = a[i] ?", "unexpected character"), (K % "out[i] = if a[i] { 1.0 } else { 2.0 }", "expected bool"),
 (P + "pipeline p(x: Cpu[f32, N], o: mut Gpu[f32, N]) { k(x, o) }", "CPU memory"),
 (P + "pipeline p(x: Gpu[f32, N], y: Gpu[f32, M], o: mut Gpu[f32, N]) { two(x, y, o) }", "shape mismatch"),
 (P + "pipeline p(x: Gpu[f64, N], o: mut Gpu[f32, N]) { k(x, o) }", "needs Gpu"),
 (P + "pipeline p(x: Gpu[f32, N], o: mut Gpu[f32, N]) { k(x, o) k(x, o) }", "written twice"),
 (P + "pipeline p(x: Gpu[f32, N], o: mut Gpu[f32, N]) { let t: Gpu[f32, N] k(t, o) }", "before it is written"),
 (P + "pipeline p(x: Gpu[f32, N], o: mut Gpu[f32, N]) { let t: Gpu[f32, N] k(x, t) }", "never written"),
]
for src, why in BAD:
    try: nova.Program(src); ok(False, "accepted: " + src)
    except nova.NovaError as e: ok(why in e.msg, f"{src}\n  gave: {e.msg}\n  wanted: {why}"); e.show(src)

# ---- 2. the example against separate NumPy versions, for every plan
prog = nova.load(os.path.join(ROOT, "examples", "image.nova"))
def plans(P): return [c for r in range(len(P.temps)+1) for c in itertools.combinations(P.temps, r)]
def np_edges(rgb):
    pad = lambda a, y, x: np.pad(a, ((y, y), (x, x)), mode="edge")
    g = .299*rgb[0] + .587*rgb[1] + .114*rgb[2]; H, W = g.shape
    bx = sum(pad(g, 0, 2)[:, k:k+W] for k in range(5)) * .2
    by = sum(pad(bx, 2, 0)[k:k+H] for k in range(5)) * .2
    p = pad(by, 1, 1); return np.sqrt((p[1:-1, 2:]-p[1:-1, :-2])**2 + (p[2:, 1:-1]-p[:-2, 1:-1])**2)
prebuild([(prog["prepare"].P, dict(plan=pl)) for pl in plans(prog["prepare"].P)[::5]] + [(prog["edges"].P, dict(plan=pl, band=bd)) for pl in plans(prog["edges"].P) for bd in (0, 1, 32)])
for H, W in [(1, 1), (1, 7), (5, 3), (2, 2), (33, 65), (200, 301)]:
    img = rng.integers(0, 256, (3, H, W), dtype=np.uint8); rgb = rng.random((3, H, W), dtype=np.float32)
    want = (np.sqrt(np.clip((img/255. - .5)*1.3 + .5, 0, 1)) - .4)*2.; c = prog["prepare"]
    for pl in plans(c.P)[::5]:
        o = np.zeros((3, H, W), np.float32); c.set(pl)(img, 1.3, .4, 2., o); ok(close(o, want), f"prepare {H}x{W} {pl}")
    c = prog["edges"]
    for pl in plans(c.P):
        for bd in (0, 1, 32):
            o = np.zeros((H, W), np.float32); c.set(pl, band=bd)(rgb, o); ok(close(o, np_edges(rgb)), f"edges {H}x{W} {pl} band {bd}")
a, b = rng.random((37, 51), dtype=np.float32), rng.random((51, 29), dtype=np.float32); o = np.zeros((37, 29), np.float32)
prog["matmul"](a, b, o); ok(close(o, a @ b), "matmul")

# the matrix engine: many shapes and settings, with guard values around the output to catch stray writes
def mat(ty, order): return nova.Program(f"""kernel m(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], o: mut Gpu[{ty}, N, M]) {{ o[i, j] = sum(k in 0..K) {order} }}
pipeline p(a: Gpu[{ty}, N, K], b: Gpu[{ty}, K, M], o: mut Gpu[{ty}, N, M]) {{ m(a, b, o) }}""")["p"]
SH = [(1, 1, 1), (3, 2, 5), (8, 8, 8), (14, 40, 32), (17, 1, 47), (1, 300, 100), (90, 1, 3), (100, 100, 100), (57, 130, 49), (29, 700, 33), (211, 97, 1), (300, 41, 1700), (513, 520, 97)]
def setting(wide, pack, th): return dict(threads=th, mm=(("wide", wide), ("pack", pack), ("kc", 128), ("mc", 3), ("split", 0)))
prebuild([(mat(ty, "a[i, k] * b[k, j]").P, setting(*x)) for ty in ("f32", "f64") for x in itertools.product((True, False), (0, 1, 2, None), (1, 3))])
for ty in ("f32", "f64"):
    ok("nv_matmul(N, K, M, a, b, o)" in nova.emit_c(mat(ty, "b[k, j] * a[i, k]").P), "matrix multiplication is recognized")
    for wide in (True, False):
        for pack in (0, 1, 2, None):
            for th in (1, 3):
                c = mat(ty, "a[i, k] * b[k, j]").set(**setting(wide, pack, th))
                for n, k, m in SH:
                    dt = CTN[ty]; a, b = rng.random((n, k)).astype(dt)-.5, rng.random((k, m)).astype(dt)-.5; g = np.full(n*m+128, 7, dt); o = g[64:64+n*m].reshape(n, m)
                    c(a, b, o); w = a.astype("f8") @ b.astype("f8")
                    ok(np.allclose(o, w, atol=1e-4 if ty == "f32" else 1e-11, rtol=0) and (g[:64] == 7).all() and (g[-64:] == 7).all(), f"matmul {ty} {n}x{k}x{m} wide={wide} pack={pack} threads={th}")
for order in ("a[k, i] * b[k, j]", "a[i, k] * b[j, k]"):       # transposed forms must not be mistaken for the plain one
    src = f"kernel m(a: Gpu[f32, N, N], b: Gpu[f32, N, N], o: mut Gpu[f32, N, N]) {{ o[i, j] = sum(k in 0..N) {order} }}\npipeline p(a: Gpu[f32, N, N], b: Gpu[f32, N, N], o: mut Gpu[f32, N, N]) {{ m(a, b, o) }}"
    a, b = rng.random((21, 21), "f4"), rng.random((21, 21), "f4"); o = np.zeros((21, 21), "f4"); nova.Program(src)["p"](a, b, o)
    ok(close(o, a.T @ b if "k, i" in order else a @ b.T), "transposed " + order)

# matrix steps next to ordinary steps of the same size: they must keep the matrix engine, not be merged into a plain loop or cut into bands
KS = """kernel half(a: Gpu[f32, N, K], o: mut Gpu[f32, N, K]) { o[i, j] = a[i, j] * 0.5 + 1.0 }
kernel m(a: Gpu[f32, N, K], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { o[i, j] = sum(k in 0..K) a[i, k] * b[k, j] }
kernel add(a: Gpu[f32, N, M], o: mut Gpu[f32, N, M]) { o[i, j] = a[i, j] - 3.0 }
pipeline p(a: Gpu[f32, N, K], b: Gpu[f32, K, M], o: mut Gpu[f32, N, M]) { %s }"""
CHAINS = [nova.Program(KS % s)["p"] for s in ("let t: Gpu[f32, N, M]  m(a, b, t)  add(t, o)", "let h: Gpu[f32, N, K]  let t: Gpu[f32, N, M]  half(a, h)  m(h, b, t)  add(t, o)")]
prebuild([(c.P, dict(plan=pl, band=bd)) for c in CHAINS for pl in plans(c.P) for bd in (0, 8)])
for c, f in zip(CHAINS, (lambda a: a, lambda a: a*.5 + 1)):
    ok("if (nv_matmul(" in nova.emit_c(c.P), "a matrix step in a chain uses the engine without tuning")
    ok("if (nv_matmul(" in nova.emit_c(c.P, c.P.temps, band=8), "a matrix step in a chain uses the engine when bands are asked for")
    for n, k, m in ((1, 1, 1), (40, 40, 40), (57, 130, 49), (130, 20, 211)):
        a, b = rng.random((n, k), "f4") - .5, rng.random((k, m), "f4") - .5; w = f(a.astype("f8")) @ b - 3
        for pl in plans(c.P):
            for bd in (0, 8): o = np.full((n, m), 7, "f4"); c.set(pl, band=bd); c(a, b, o); ok(np.abs(o - w).max() < 1e-4, f"matrix chain {n}x{k}x{m} {pl} band {bd}")

# sums, averages and maximums over rows and columns, followed by steps that use them
prog_ai = nova.load(os.path.join(ROOT, "examples", "ai.nova")); COL = nova.Program("""kernel r(a: Gpu[f32, N, M], h: mut Gpu[f32, N], l: mut Gpu[f32, N], n: mut Gpu[i32, N]) { h[i] = max(k in 0..M) a[i, k]  l[i] = min(k in 0..M) a[i, k]  n[i] = max(k in 0..M) i32(a[i, k] * 100.0) }
kernel c(a: Gpu[f32, N, M], s: mut Gpu[f32, M], z: mut Gpu[f32, M]) { s[j] = sum(k in 0..N) a[k, j]  z[j] = max(k in 0..4) min(max(a.edge[k, j], -0.1), 0.1) }
kernel t(a: Gpu[f32, N, M], w: mut Gpu[f32, 1]) { w[i] = sum(y in 0..N) sum(x in 0..M) a[y, x] }
pipeline p(a: Gpu[f32, N, M], h: mut Gpu[f32, N], l: mut Gpu[f32, N], n: mut Gpu[i32, N], s: mut Gpu[f32, M], z: mut Gpu[f32, M], w: mut Gpu[f32, 1]) { r(a, h, l, n)  c(a, s, z)  t(a, w) }""")["p"]
for n, m in ((1, 1), (3, 5), (70, 9), (9, 1000), (300, 257)):
    x = (rng.random((n, m), "f4") - .5)*20; X = x.astype("f8"); o = np.zeros((n, m), "f4"); e = np.exp(X - X.max(1, keepdims=True)); y = e/e.sum(1, keepdims=True); g = rng.random((n, m), "f4"); w, b = rng.random(m, "f4"), rng.random(m, "f4")
    prog_ai["softmax"](x, o); ok(np.abs(o - y).max() < 2e-6, f"softmax {n}x{m}"); prog_ai["softmax_back"](y.astype("f4"), g, o); ok(np.abs(o - y*(g - (y*g).sum(1, keepdims=True))).max() < 2e-6, "softmax_back")
    prog_ai["layer_norm"](x, w, b, 1e-5, o); ok(np.abs(o - ((X - X.mean(1, keepdims=True))/np.sqrt(X.var(1, keepdims=True) + 1e-5)*w + b)).max() < 1e-5, "layer_norm")
    r = [np.zeros(k, t) for k, t in ((n, "f4"), (n, "f4"), (n, "i4"), (m, "f4"), (m, "f4"), (1, "f4"))]; COL(x, *r); T = [X[min(k, n-1)] for k in range(4)]
    for got, want in zip(r, (X.max(1), X.min(1), (x*np.float32(100)).astype("i4").max(1), X.sum(0), np.clip(T, -.1, .1).max(0), X.sum())): ok(np.abs(got - want).max() <= 2e-6*max(1, np.abs(X).sum()), f"sums over rows and columns {n}x{m}")
ok("#pragma omp simd reduction(max:" in nova.emit_c(prog_ai["softmax"].P), "sums along a row use vector instructions")
ok(all(set(k[0]) >= {"top", "s"} for k in prog_ai["softmax"].tune(rng.random((64, 32), "f4"), np.zeros((64, 32), "f4"), reps=1).tried), "the tuner always stores sums")

# exp and log are Nova's own on the CPU too
one = lambda f: nova.Program(f"kernel k(a: Gpu[f32, N], o: mut Gpu[f32, N]) {{ o[i] = {f}(a[i]) }}\npipeline p(a: Gpu[f32, N], o: mut Gpu[f32, N]) {{ k(a, o) }}")["p"]
x = np.concatenate([np.frombuffer(rng.bytes(4 << 20), "f4"), np.array([0, -0., 1, np.inf, -np.inf, np.nan, 1e-45, 88.7, 88.8, -103, -104], "f4"), rng.random(1 << 18, "f4")*200 - 100])
with np.errstate(all="ignore"):
    for f in ("exp", "log"):
        o = np.zeros_like(x); one(f)(x, o); w = getattr(np, f)(x.astype("f8")); s = w.astype("f4"); fin = np.isfinite(s) & np.isfinite(o)
        ok((np.abs(o - w)[fin] <= 1.5*np.spacing(np.abs(s[fin]))).all() and ((o == s) | (np.isnan(o) & np.isnan(s)))[~fin].all(), f + " is accurate for all kinds of numbers")

# ---- 3. unsafe calls are refused at run time
buf = np.zeros((4, 8, 8), np.float32); f = prog["edges"]
for bad in [lambda: f(buf[:3], buf[2]), lambda: f(buf[:3], np.zeros((8, 9), np.float32)), lambda: f(buf[:3].astype("f8"), np.zeros((8, 8), "f4")),
            lambda: f(np.zeros((3, 0, 8), "f4"), np.zeros((0, 8), "f4"))]:
    try: bad(); ok(False, "unsafe call accepted")
    except (RuntimeError, TypeError): ok(True, "")

# ---- 4. number conversions
c = nova.Program("""kernel k(a: Gpu[f32, N], o: mut Gpu[u8, N], p: mut Gpu[i32, N], q: mut Gpu[i32, N]) {
  o[i] = u8(a[i])  p[i] = i32(a[i])  q[i] = i32(a[i]) + 1 }
pipeline p(a: Gpu[f32, N], o: mut Gpu[u8, N], p: mut Gpu[i32, N], q: mut Gpu[i32, N]) { k(a, o, p, q) }""")["p"]
x = np.array([-5, 0, 3.9, 255, 300, 1e20, -1e20, np.nan, np.inf]*5, np.float32); r = [np.zeros(45, t) for t in ("u1", "i4", "i4")]; c(x, *r)
M, m = 2**31-1, -2**31
ok(list(r[0][:9]) == [0, 0, 3, 255, 255, 255, 0, 0, 255], "to u8"); ok(list(r[1][:9]) == [-5, 0, 3, 255, 300, M, m, 0, M], "to i32")
ok(list(r[2][:9]) == [-4, 1, 4, 256, 301, m, m+1, 1, m], "i32 addition wraps")

# ---- 5. random programs: every version must match a slow, simple interpreter
def interp(P, vals, dims, sca):
    sz = lambda d: dims[d] if isinstance(d, str) else d
    out = {}
    def get(n): return out[n] if n in out else vals[n]
    for n in P.order:
        inst, ivs, e = P.funcs[n]; shape = [sz(d) for d in P.arr[n].dims]; r = np.zeros(shape)
        def ev(e, env):
            o, a = e.op, e.a
            if o == "lit": return e.val
            if o == "var":
                if e.val in env: return env[e.val]
                if e.val in inst.sca: v = inst.sca[e.val]; return v.val if v.op == "lit" else sca[v.val]
                return ev(inst.k.locals[e.val], env)
            if o == "neg": return -ev(a[0], env)
            if o == "if": return ev(a[1], env) if ev(a[0], env) else ev(a[2], env)
            if o == "bin":
                l, r_ = ev(a[0], env), ev(a[1], env)
                return {"+": lambda: l+r_, "-": lambda: l-r_, "*": lambda: l*r_, "/": lambda: l/r_, "<": lambda: l < r_, ">": lambda: l > r_}[e.val]()
            if o in ("sum", "rmax", "rmin"): return {"sum": sum, "rmax": max, "rmin": min}[o](ev(a[0], {**env, e.val[0]: k}) for k in range(e.val[1], sz(inst.d(e.val[2]))))
            if o == "call": return {"min": min, "max": max, "abs": abs, "f32": float}[e.val](*[ev(x, env) for x in a])
            if inst.k.arrays[e.val[0]].mut: return ev(inst.k.writes[e.val[0]][1], env)     # its own output, at the same place
            A = get(inst.arr[e.val[0]]); return float(A[tuple(min(max(ev(x, env), 0), s-1) for x, s in zip(a, A.shape))])
        for ix in np.ndindex(*shape): r[ix] = ev(e, dict(zip(ivs, ix)))
        out[n] = r
    return out
R = random.Random(7)
def rexpr(depth, two):
    if depth == 0 or R.random() < .15:
        c = R.random(); arr = R.choice("ab")
        if c < .2: return f"{R.uniform(-1, 1):.3f}"
        if c < .3: return "s"
        if c < .4: return "f32(y - x) * 0.01"
        if c < .6: return f"{arr}[y, x]"
        if c < .68 and two: return f"{arr}[x, y]"
        off = lambda v: f"{v} {R.choice('+-')} {R.randint(1, 3)}" if R.random() < .8 else R.choice([v, "0", f"{v} * 2", "x + y"])
        return f"{arr}.edge[{off('y')}, {off('x')}]"
    e = lambda: rexpr(depth-1, two)
    return R.choice([lambda: f"({e()} + {e()})", lambda: f"({e()} - {e()})", lambda: f"({e()} * {e()})", lambda: f"min({e()}, {e()})", lambda: f"abs({e()})",
        lambda: f"(if {e()} < {e()} {{ {e()} }} else {{ {e()} }})", lambda: f"((sum(k in -1..2) {R.choice('ab')}.edge[y + k, x - k]) * 0.3)",
        lambda: f"((sum(k in 0..{'N' if two else 'M'}) {R.choice('ab')}[y, k]) * 0.05)",
        lambda: f"({R.choice(['max', 'min'])}(k in 0..{'N' if two else 'M'}) {R.choice('ab')}[y, k])"])()
cuda_cases = []
for case in range(int(os.environ.get("NOVA_FUZZ", 15))):     # more programs: NOVA_FUZZ=60
    two = R.random() < .5; D = "N, N" if two else "N, M"; src = ""; nk = R.randint(2, 4)
    for k in range(nk):
        src += f"kernel k{k}(a: Gpu[f32, {D}], b: Gpu[f32, {D}], s: f32, o: mut Gpu[f32, {D}], p: mut Gpu[f32, {D}]) {{\n let w = {rexpr(1, two)}\n o[y, x] = w * 0.5 + {rexpr(2, two)}\n p[y, x] = min(w, 1.0) - o[y, x] * 0.5 }}\n"
    src += f"pipeline p(a: Gpu[f32, {D}], c: Cpu[f32, {D}], s: f32, o: mut Gpu[f32, {D}], p: mut Cpu[f32, {D}]) {{ let b = upload(c)\n"; have = ["a", "b"]
    for k in range(nk):
        last = k == nk-1; o_, p_ = ("o", "last") if last else (f"t{k}", f"u{k}")
        src += (f"let {p_}: Gpu[f32, {D}]\n" if last else f"let {o_}: Gpu[f32, {D}] let {p_}: Gpu[f32, {D}]\n") + f"k{k}({have[-1]}, {R.choice(have)}, s, {o_}, {p_})\n"; have += [o_, p_]
    src += "download(last, p) }"
    n, mm = R.randint(1, 9), R.randint(1, 40); mm = n if two else mm
    A, B = (rng.random((n, mm), dtype=np.float32)-.5 for _ in "ab"); c = nova.Program(src)["p"]
    want = interp(c.P, {"a": A, "b": B}, {"N": n, "M": mm}, {"s": .7}); alls = plans(c.P)
    if len(alls) > 4: alls = [alls[0], alls[-1]] + R.sample(alls[1:-1], 2)
    prebuild([(c.P, dict(plan=pl, band=bd)) for pl in alls for bd in (0, 1, 3)])
    for pl in alls:
        o, p = np.zeros((n, mm), "f4"), np.zeros((n, mm), "f4")
        try: nova.groups(c.P, set(c.P.outs) | set(pl)); c.set(pl)
        except nova.TooBig: continue
        for bd in (0, 1, 3):
            c.set(pl, band=bd); o[:] = p[:] = 9; c(A, B, .7, o, p); ok(close(o, want["o"]) and close(p, want["last"]), f"random program, plan {pl}, band {bd}\n{src}")
        if case < 12: cuda_cases.append((c.P, pl, (A, B, .7), want))

# ---- 6. generated CUDA code: run in emulation, and compile for a real NVIDIA target
def ptr(a): return ctypes.c_void_p(a.ctypes.data)
with tempfile.TemporaryDirectory() as tmp:
    code = nova.CUDA_HEAD + nova.HELPERS + 'extern "C" {\n' + "\n".join(nova.emit_cuda(P, pl, f"_{i}", i, head=False) for i, (P, pl, _, _) in enumerate(cuda_cases))
    for i, n in enumerate(prog.pipelines): code += "\n" + nova.emit_cuda(prog.pipelines[n], None, "", 0, head=False)
    code += "\n}"; src = os.path.join(tmp, "t.cu"); open(src, "w").write(code)
    stub = os.path.join(tmp, "cuda_runtime.h"); open(stub, "w").write(open(os.path.join(ROOT, "nova_include", "cuda_stub.h")).read())
    open(os.path.join(tmp, "math.h"), "w").write(open(os.path.join(ROOT, "nova_include", "math_stub.h")).read())
    ptx = subprocess.Popen(["clang++", "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_80", "-nocudainc", "-nocudalib", "-Wno-unknown-cuda-version", "-O2", "-S", "-I", tmp, src, "-o", tmp + "/t.ptx"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)      # runs next to the g++ build
    r = subprocess.run(["g++", "-O1", "-x", "c++", "-DNOVA_EMULATE", "-I", ROOT, "-shared", "-fPIC", src, "-o", tmp + "/t.so"], capture_output=True, text=True)
    ok(r.returncode == 0, "emulated CUDA build\n" + r.stderr[:2000]); lib = ctypes.CDLL(tmp + "/t.so")
    for i, (P, pl, (A, B, s), want) in enumerate(cuda_cases):
        o, p = np.zeros(A.shape, "f4"), np.zeros(A.shape, "f4"); dims = [ctypes.c_int64(A.shape["NM".index(d)]) for d in P.dims]
        rc = lib[f"nova_p_{i}"](*dims, ptr(A), ptr(B), ctypes.c_float(s), ptr(o), ptr(p)); ok(rc == 0 and close(o, want["o"]) and close(p, want["last"]), f"CUDA emulation {i}")
    rgb = rng.random((3, 70, 90), dtype=np.float32); o = np.zeros((70, 90), "f4")
    ok(lib.nova_edges(ctypes.c_int64(70), ctypes.c_int64(90), ptr(rgb), ptr(o)) == 0 and close(o, np_edges(rgb)), "CUDA edges in emulation")
    err = ptx.communicate()[1]
    ok(ptx.returncode == 0, "NVIDIA PTX build\n" + err[:3000]); ok(open(tmp + "/t.ptx").read().count(".entry") >= len(cuda_cases) + 3, "PTX kernels")

# the header the GPU code is compiled with, for several kinds of GPU: newer clang versions refuse __shfl_xor_sync unless the PTX version is raised
import nova_gpu
SHFL = '#include <cuda_runtime.h>\nextern "C" __global__ void k(float* a, int* b, double* c) { a[0] = __shfl_xor_sync(~0u, a[1], 1); b[0] = __shfl_xor_sync(~0u, b[1], 1); c[0] = __shfl_xor_sync(~0u, c[1], 1); }\n'
for arch in ("sm_70", "sm_75", "sm_80", "sm_89", "sm_90"):
    try: text = nova_gpu.compile_ptx(SHFL, arch)
    except nova_gpu.GpuError as e: ok(False, f"PTX for {arch}: {e}")
    ok(text.count("shfl.sync") >= 4, f"PTX for {arch} has the shuffles")

# ---- 7. the same random programs on a real GPU, if there is one (tests/test_gpu.py checks the examples)
try: gpu = nova_gpu.Gpu()
except nova_gpu.GpuError as e: print("no GPU test:", e)
else:
    import gpu_kernels
    def versions(P, pl):     # the simple generator, several results per thread, and tiles in shared memory (rotating through their sizes)
        c = [dict(plan=pl, simple=True), dict(plan=pl, unroll=4)] + [dict(plan=pl, tile=t) for t in gpu_kernels.TILES[len(pl) % 3::3]]
        return [x for x in c if x.get("simple") or gpu_kernels.emit(P, x)]
    big = []                 # large enough for the code without edge checks; the CPU code, tested above, is the reference
    for P, pl, (A, B, s), _ in cuda_cases:
        sh = (131, 131) if len(P.dims) == 1 else (75, 181); a, b = (rng.random(sh, "f4")-.5 for _ in "ab"); w = [np.zeros(sh, "f4") for _ in "op"]
        nova.Compiled(None, P, P.temps, band=0)(a, b, s, *w); big.append((a, b, s, w))
    nova_gpu.precompile(gpu, [(P, c) for P, pl, _, _ in cuda_cases for c in versions(P, pl)]); ran = tiles = 0
    for i, (P, pl, (A, B, s), want) in enumerate(cuda_cases):
        for cfg in versions(P, pl):
            g = nova_gpu.GpuPipeline(gpu, P, config=cfg)
            if not g.usable(): g.close(); continue
            o, p = np.full(A.shape, 9, "f4"), np.full(A.shape, 9, "f4"); g(A, B, s, o, p); ok(close(o, want["o"]) and close(p, want["last"]), f"random program {i} on the GPU: {cfg}")
            a, b, _, w = big[i]; o, p = np.full(a.shape, 9, "f4"), np.full(a.shape, 9, "f4"); g(a, b, s, o, p); ok(close(o, w[0]) and close(p, w[1]), f"large random program {i} on the GPU: {cfg}")
            g.close(); ran += 1; tiles += "tile" in cfg
    print(f"{len(cuda_cases)} random programs also match on {gpu.name}, in {ran} versions ({tiles} with tiles)")
# ---- terrain maps (examples/terrain.nova), with and without missing cells, also in tiles
sys.path.insert(0, os.path.join(ROOT, "tests")); sys.path.insert(0, os.path.join(ROOT, "examples")); import terrain, terrain_ref as TR
tp = nova.load(os.path.join(ROOT, "examples", "terrain.nova"))
for name in ("relief", "terrain", "relief_nodata", "terrain_nodata"):
    c = tp[name]; P = c.P; missing = "nodata" in name; smooth = name.startswith("terrain")
    for shape in [(1, 1), (1, 5), (4, 3), (40, 61), (150, 233)]:
        z = TR.heights(shape, len(shape) + shape[0], missing)
        if shape == (1, 1) and missing: z[:] = TR.ND
        want = TR.reference(z, smooth, TR.ND if missing else None)
        for pl in plans(P)[::3]:
            o = [np.zeros(shape, "f4") for _ in range(2)]; c.set(pl)(z, TR.CELL, *TR.SUN, *((TR.ND,) if missing else ()), *o)
            ok(np.allclose(o[0], want[0], rtol=1e-4, atol=1e-3) and np.allclose(o[1], want[1], atol=1e-3), f"{name} {shape} {pl}")
            if missing: ok(((o[0] == -9999) == (z == TR.ND)).all() and ((o[1] == 0) == (z == TR.ND)).all(), f"{name} keeps missing cells {shape}")
z = TR.heights((300, 410), 5); z[np.random.default_rng(5).random(z.shape) < .01] = np.nan
for smooth in (False, True):
    m = terrain.Maps(TR.CELL, smooth, float("nan")); whole = m(z); ok(np.isnan(z).any(), "the caller's array is not changed")
    for size in (1, 7, 64, 299, 1000):
        got = [np.full(z.shape, 5., "f4") for _ in range(2)]
        def write(y, x, s, l): got[0][y:y+s.shape[0], x:x+s.shape[1]] = s; got[1][y:y+s.shape[0], x:x+s.shape[1]] = l
        terrain.by_tiles(m, *z.shape, size, lambda y, x, h, w: z[y:y+h, x:x+w], write)
        ok(all(np.allclose(g, w, rtol=1e-6, atol=1e-4) for g, w in zip(got, whole)) and ((got[0] == -9999) == np.isnan(z)).all(), f"tiles of {size} give the whole map's result, smooth={smooth}")
# ---- geospatial products (examples/geo.nova) and point clouds (examples/points.nova)
import geo_ref as GR
geo, pts = nova.load(os.path.join(ROOT, "examples", "geo.nova")), nova.load(os.path.join(ROOT, "examples", "points.nova"))
analysis_prog = nova.load(os.path.join(ROOT, "examples", "analysis.nova"))
for shape in [(1, 1), (2, 7), (40, 61), (150, 233)]:
    z = TR.heights(shape, shape[0]); z[:min(3, shape[0]), :min(4, shape[1])] = 100.0        # a flat corner
    A, T, I, R = GR.terrain(z); outs = [np.zeros(shape, "f4") for _ in range(4)]
    for pl in plans(geo["all_maps"].P)[::4]:
        geo["all_maps"].set(pl)(z, *outs); ok(GR.aspect_close(outs[0], A) and np.allclose(outs[1], T, atol=2e-3) and np.allclose(outs[2], I, atol=2e-3) and np.allclose(outs[3], R, atol=2e-3), f"all_maps {shape} {pl}")
    for name, want in (("tri_map", T), ("tpi_map", I), ("roughness_map", R)): o = np.zeros(shape, "f4"); geo[name](z, o); ok(np.allclose(o, want, atol=2e-3), f"{name} {shape}")
    o = np.zeros(shape, "f4"); geo["aspect_map"](z, o); ok(GR.aspect_close(o, A), f"aspect_map {shape}")
    red, nir = (np.random.default_rng(k).integers(0, 65536, shape).astype("u2") for k in (1, 2)); red.flat[0] = nir.flat[0] = 0; o = np.zeros(shape, "f4"); geo["ndvi_map"](red, nir, o)
    ok(np.allclose(o, GR.ndvi(red, nir), atol=1e-6), f"ndvi_map {shape}")
rng_p = np.random.default_rng(9)
for n in (1, 7, 1000):
    p = (rng_p.random((n, 3))*[120, 90, 30] - [10, 5, 0]).astype("f4"); ref = (rng_p.random((n + 3, 3))*[100, 80, 30]).astype("f4"); dem = (rng_p.random((9, 11))*20).astype("f4")
    m = np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]], "f4"); t = np.array([3, -4, 1], "f4"); lo, hi = np.array([0, 0, 5], "f4"), np.array([60, 70, 25], "f4")
    Q, IN, HAG, DIST = GR.points(p, m, t, lo, hi, dem, 5.0, 85.0, 10.0, ref)
    q, keep = np.zeros_like(p), np.zeros(n, "u1"); pts["move_and_crop"](p, m, t, lo, hi, q, keep); near = (np.abs(Q - lo) < 1e-3).any(1) | (np.abs(Q - hi) < 1e-3).any(1)
    ok(np.allclose(q, Q, atol=1e-4) and ((keep == 1) == IN)[~near].all(), f"move_and_crop {n}")
    h = np.zeros(n, "f4"); pts["height_above_ground"](p, dem, 5.0, 85.0, 10.0, h); ok(np.allclose(h, HAG, atol=1e-4), f"height_above_ground {n}")
    d = np.zeros(n, "f4"); pts["cloud_distance"](p, ref, d); ok(np.allclose(d, DIST, atol=1e-4), f"cloud_distance {n}")
# everyday GIS analysis (examples/analysis.nova) against the 64-bit NumPy versions in bench/analysis.py, also in row bands and with one thread,
# and with the column tables and row work turned off (the plain loops)
sys.path.insert(0, os.path.join(ROOT, "bench")); import analysis as AN
for shape in [(2, 8), (40, 62), (150, 234)]:
    R_ = np.random.default_rng(shape[0]); D = dict(z=TR.heights(shape, shape[0], holes=False)); D["z"][:2, :3] = 50.0
    for k in ("blue", "green", "red", "nir", "swir"): D[k] = R_.integers(0, 10000, shape).astype("u2"); D[k][0, 0] = 0
    for t, (name, args, outs) in AN.nova_calls(D, AN.TASKS).items():
        want = AN.calc(np, D, t, np.float64)
        for opt in (dict(), dict(band=8), dict(threads=1), "plain"):
            if opt == "plain": nova.COL_TABLES = nova.ROW_HOIST = False; f = analysis_prog[name].set()
            else: f = analysis_prog[name].set(**opt)
            for o in outs: o[...] = 0
            f(*args); nova.COL_TABLES = nova.ROW_HOIST = True; got = outs[0] if len(outs) == 1 else tuple(outs)
            wrong = AN.wrong(t, got, want) if min(shape) > 4 else 0.0
            ok(wrong <= AN.SHARE.get(t, 0), f"analysis {t} {shape} {opt}: wrong in {wrong:.2%} of cells")
    # the whole map, border included, against the same calculation in 32-bit
    for t, (name, args, outs) in AN.nova_calls(D, AN.TASKS).items():
        analysis_prog[name].set()(*args); w32 = AN.calc(np, D, t, np.float32); w32 = w32 if isinstance(w32, tuple) else (w32,)
        ok(all(np.allclose(np.asarray(o, "f8"), np.asarray(w, "f8"), rtol=1e-4, atol=1e-3) for o, w in zip(outs, w32)) or t in ("d8", "suitability", "spectral"), f"analysis {t} {shape}, whole map")

# nearest-point distances with a grid (examples/nearest.py): exact, also with clusters, empty areas and far queries
import nearest
for sort, pairs in ((True, 1e8), (False, 1e8), (True, 0)):          # pairs=0: points without a sure answer always get a grid with wider cells
    find = nearest.Nearest(sort=sort); find.pairs = pairs
    for p, r in GR.nearest_cases(np.random.default_rng(11)):
        d = find(p, r); ok(np.allclose(d, GR.nearest_ref(p, r), rtol=1e-5, atol=1e-5), f"nearest {len(p)} against {len(r)}, sort={sort}, pairs={pairs}")

# the cache of compiled code: only a safe folder, and one file name per CPU and compiler
import tempfile, stat
def refused():
    try: nova.cache_dir(); return False
    except RuntimeError: return True
old_cache, old_target, old_getuid = nova.CACHE, nova.target, os.getuid
with tempfile.TemporaryDirectory() as t:
    try:
        nova.CACHE = os.path.join(t, "a", "nova"); ok(nova.cache_dir() == nova.CACHE and stat.S_IMODE(os.stat(nova.CACHE).st_mode) & 0o077 == 0, "a new cache is closed to other users")
        name = nova.library("int f;"); ok(os.path.dirname(name) == nova.CACHE and name == nova.library("int f;"), "the same code gives the same file name")
        ok(len({name, nova.library("int g;"), nova.library("int f;", ("-O2",))}) == 3, "other code or flags give another name")
        nova.target = lambda: "#define __AVX512F__ 1\n" + old_target(); ok(nova.library("int f;") != name, "another CPU gives another name"); nova.target = old_target
        os.chmod(nova.CACHE, 0o777); ok(refused(), "refuses a cache everyone can write to"); os.chmod(nova.CACHE, 0o700); ok(not refused(), "accepts it when closed again")
        os.getuid = lambda: old_getuid() + 1; ok(refused(), "refuses another user's cache"); os.getuid = old_getuid
        link = os.path.join(t, "link"); os.symlink(nova.CACHE, link); nova.CACHE = link; ok(refused(), "refuses a link")
        nova.CACHE = os.path.join(t, "file"); open(nova.CACHE, "w").close()
        try: nova.cache_dir(); ok(False, "refuses a file")
        except (RuntimeError, OSError): ok(True, "refuses a file")
    finally: nova.CACHE, nova.target, os.getuid = old_cache, old_target, old_getuid
ok("__VERSION__" in nova.target(), "the target names the compiler's version")
# ---- clear messages for common mistakes, instead of a Python traceback
try: prog["edgez"]; ok(False, "an unknown pipeline")
except KeyError as e: ok("edgez" in str(e) and "prepare, edges" in str(e), "an unknown pipeline: the message names the ones that exist")
ok(repr(prog["edges"]) == "<Nova pipeline edges(rgb: Gpu[f32, 3, H, W], out: mut Gpu[f32, H, W])>", "a pipeline shows its arguments")
old_path = os.environ["PATH"]
try: os.environ["PATH"] = os.devnull; nova.gcc(["--version"]); ok(False, "without gcc")
except RuntimeError as e: ok("needs the C compiler gcc" in str(e), "without gcc, the message says what to install")
finally: os.environ["PATH"] = old_path
import contextlib, io
def command(*a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out): return nova.main(list(a)), out.getvalue()
image = os.path.join(ROOT, "examples", "image.nova")
for a, code, words in ((("check", image), 0, "ok:"), (("check", "no-such-file.nova"), 1, "cannot read no-such-file.nova"), (("check", os.path.join(ROOT, "paper", "nova.pdf")), 1, "not a text file"),
                       (("tune", image, "edgez"), 2, "choose a pipeline"), *(((("tune", image, "edges", "H=64", x), 2, f"'{x}' is not a size") for x in ("W=abc", "W=0", "W=-5", "W", "Q=4")))):
    got = command(*a); ok(got[0] == code and words in got[1], f"nova {' '.join(a)}: {got}")

# ---- outputs written past the caches (large ones, with several threads) must be the same as with normal writes: every type, row length and starting address, and nothing outside the output
rng_ = np.random.default_rng(7); far = 0
for ty, ex in (("f32", "a.edge[y, x-1] + a[y, x]"), ("f64", "f64(a[y, x]) * 0.1"), ("i32", "i32(a[y, x] * 9.0)"), ("u8", "u8(a[y, x] * 9.0)"), ("f16", "f16(a[y, x])")):
    p = nova.Program(f"kernel k(a: Gpu[f32, H, W], o: mut Gpu[{ty}, H, W], q: mut Gpu[f32, H, W]) {{ o[y, x] = {ex} q[y, x] = a[y, x] * 2.0 }}\npipeline p(a: Gpu[f32, H, W], o: mut Gpu[{ty}, H, W], q: mut Gpu[f32, H, W]) {{ k(a, o, q) }}")["p"]
    for H, W, skip in ((40, 1, 0), (33, 7, 1), (9, 1023, 3), (5, 1026, 5), (3, 4099, 2)):
        a = rng_.random((H, W), "f4")*20; res = []
        for stream in (0, 1):
            mem = [np.full(H*W + 40, 7, d) for d in (nova.np_dtype(ty), "f4")]; p.set(None, 3, (), None, (("stream", stream),))(a, *(m[skip:skip + H*W].reshape(H, W) for m in mem)); res.append(b"".join(m.tobytes() for m in mem))
        ok(res[0] == res[1], f"written past the caches: {ty}, {H} x {W}, {skip} values from the start"); far += 1
hills = nova.load(os.path.join(ROOT, "examples", "terrain.nova")); z = rng_.random((130, 2100), "f4")*900
for name in ("relief", "terrain"):
    for band in (0, 16):
        res = []
        for stream in (0, 1): o = [np.zeros_like(z) for _ in range(2)]; hills[name].set(None, 3, (), band, (("stream", stream),))(z, 30.0, -0.5, 0.5, 0.7, *o); res.append(o)
        ok(all(np.array_equal(b, c) for b, c in zip(*res)), f"written past the caches: {name}, {band} rows at a time"); far += 1
print(f"writing past the caches gives the same bits, {far} times")
print(f"all {passed} checks passed")
