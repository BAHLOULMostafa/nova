"""Run: python3 tests/test_types.py [cpu] [gpu]    The 16-bit types (f16, bf16, i16, u16) and every conversion, on the CPU and the GPU.
Each conversion is compared with NumPy, or with an exact calculation in Python for bf16, which NumPy doesn't have.
The values include every 16-bit number, every halfway point between two neighbours (where the rounding rule matters) and values just beside them."""
import os, sys
from fractions import Fraction
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova
PARTS = sys.argv[1:] or ["cpu", "gpu"]
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1

# ---- programs that must be refused
K = "kernel k(a: Gpu[%s, N], out: mut Gpu[%s, N]) { %s }"
BAD = [(K % ("f16", "f16", "out[i] = a[i] + a[i]"), "f16 values directly"), (K % ("f16", "f32", "out[i] = if a[i] > a[i] { 1.0 } else { 0.0 }"), "f16 values directly"),
       (K % ("f16", "f16", "out[i] = 1.0"), "expected f16"), (K % ("bf16", "bf16", "out[i] = 0"), "expected bf16"), (K % ("f16", "f16", "out[i] = -a[i]"), "negate"),
       (K % ("i16", "i16", "out[i] = a[i] * 2"), "arithmetic on i16"), (K % ("u16", "f32", "out[i] = sqrt(a[i])"), "needs"), (K % ("i16", "i16", "out[i] = 40000"), "doesn't fit in i16"),
       (K % ("u16", "u16", "out[i] = -1"), "fit"), ("kernel k(a: Gpu[f16, N, K], out: mut Gpu[f16, N]) { out[i] = sum(k in 0..K) a[i, k] }", "add up f16"),
       ("kernel k(a: Gpu[f32, N], h: f16, out: mut Gpu[f32, N]) { out[i] = a[i] }", "single value can't be f16"),
       ("kernel k(a: Gpu[f32, N], h: i16, out: mut Gpu[f32, N]) { out[i] = a[i] }", "single value can't be i16")]
for src, why in BAD:
    try: nova.Program(src); ok(False, "accepted: " + src)
    except nova.NovaError as e: ok(why in e.msg, f"{src}\n  gave: {e.msg}\n  wanted: {why}")
GOOD = [K % ("f16", "f16", "out[i] = a[i]"), K % ("u16", "i32", "out[i] = if a[i] == 0 { 1 } else { i32(a[i]) * 2 }"), K % ("f16", "bf16", "out[i] = bf16(f32(a[i]) * 2.0)"),
        K % ("bf16", "bf16", "out[i] = if i % 2 == 0 { a[i] } else { bf16(0.5) }"), K % ("i16", "u16", "out[i] = u16(a[i])"), K % ("f16", "f16", "out[i] = a.edge[i + 1]")]
for src in GOOD: nova.Program(src); ok(True, "")

# ---- exact rounding, for the reference
def round_bits(x, mant, emin, emax):
    """x rounded to the nearest number with `mant` bits (ties to even), exponents from emin to emax, as a Fraction or +-inf."""
    if x == 0 or x != x or abs(x) == float("inf"): return x
    f = Fraction(x); s = -1 if f < 0 else 1; f = abs(f); e = f.numerator.bit_length() - f.denominator.bit_length()
    if Fraction(2)**e > f: e -= 1
    e = max(e, emin); q = f / Fraction(2)**(e - mant + 1); n, r = divmod(q.numerator, q.denominator); r = Fraction(r, q.denominator)
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2): n += 1
    v = n * Fraction(2)**(e - mant + 1)
    return s * float("inf") if v >= Fraction(2)**(emax + 1) else s * v
def to_bf16(x):
    r = round_bits(float(x), 8, -126, 127)
    if r != r: return np.uint16(0x7fc0)
    return np.array(float(r), np.float32).view(np.uint32) >> 16 if r != 0 else np.uint16(0x8000 if np.signbit(x) else 0)

def values():
    """f32 and f64 test values: every f16 and bf16 number, their halfway points, values beside them, and special values."""
    h = np.arange(65536, dtype=np.uint16); f16 = h.view(np.float16).astype(np.float64); b16 = (h.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    out = []
    for t in (f16, b16):
        t = np.sort(t[np.isfinite(t)]); mid = (t[1:] + t[:-1])/2; out += [t, mid, mid*(1 + 2.**-40), mid*(1 - 2.**-40), np.nextafter(mid.astype(np.float32), np.inf).astype(np.float64)]
    sp = np.array([0., -0., np.inf, -np.inf, np.nan, 65504, 65519.99, 65520, -65520, 1e-8, 2.**-24, 2.**-25, 2.**-25*1.0000001, 3e38, -3e38, 1e300, -1e300, 5e-324,
                   32767.5, 32768, -32768.5, -32769, 65535.9, 65536, -0.5, 0.99, 255.5, 1e10, -1e10, 2.**31, -2.**31 - 1])
    return np.concatenate(out + [sp, np.random.default_rng(0).standard_normal(5000)*np.exp(np.random.default_rng(1).uniform(-30, 30, 5000))])

def same(got, want, what):
    """Equal values, with NaN equal to NaN; for 16-bit decimals the bits are compared too (so -0 and 0 differ)."""
    g, w = np.asarray(got), np.asarray(want)
    if g.dtype in (np.float16, np.float32, np.float64):
        nan = np.isnan(g.astype("f8")) & np.isnan(w.astype("f8")); bad = ~nan & ((g.astype("f8") != w.astype("f8")) | (np.signbit(g) != np.signbit(w)))
    else: bad = g != w
    ok(not bad.any(), f"{what}: {bad.sum()} wrong, such as {g[bad][:3]} instead of {w[bad][:3]} for inputs at {np.nonzero(bad)[0][:3]}")

SRC = """
kernel from32(a: Gpu[f32, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) {
    h[i] = f16(a[i])  b[i] = bf16(a[i])  s[i] = i16(a[i])  u[i] = u16(a[i]) }
kernel from64(a: Gpu[f64, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) {
    h[i] = f16(a[i])  b[i] = bf16(a[i])  s[i] = i16(a[i])  u[i] = u16(a[i]) }
kernel back(h: Gpu[f16, N], b: Gpu[bf16, N], s: Gpu[i16, N], u: Gpu[u16, N], hf: mut Gpu[f32, N], hd: mut Gpu[f64, N], bf: mut Gpu[f32, N], hi: mut Gpu[i32, N],
            hs: mut Gpu[i16, N], hu: mut Gpu[u8, N], bh: mut Gpu[f16, N], hb: mut Gpu[bf16, N], sf: mut Gpu[f32, N], su: mut Gpu[u16, N], us: mut Gpu[i16, N], uh: mut Gpu[f16, N], s8: mut Gpu[u8, N]) {
    hf[i] = f32(h[i])  hd[i] = f64(h[i])  bf[i] = f32(b[i])  hi[i] = i32(h[i])  hs[i] = i16(h[i])  hu[i] = u8(h[i])  bh[i] = f16(b[i])  hb[i] = bf16(h[i])
    sf[i] = f32(s[i])  su[i] = u16(s[i])  us[i] = i16(u[i])  uh[i] = f16(u[i])  s8[i] = u8(s[i]) }
kernel ints(a: Gpu[i32, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) {
    h[i] = f16(a[i])  b[i] = bf16(a[i])  s[i] = i16(a[i])  u[i] = u16(a[i]) }
pipeline p32(a: Gpu[f32, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) { from32(a, h, b, s, u) }
pipeline p64(a: Gpu[f64, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) { from64(a, h, b, s, u) }
pipeline pback(h: Gpu[f16, N], b: Gpu[bf16, N], s: Gpu[i16, N], u: Gpu[u16, N], hf: mut Gpu[f32, N], hd: mut Gpu[f64, N], bf: mut Gpu[f32, N], hi: mut Gpu[i32, N],
            hs: mut Gpu[i16, N], hu: mut Gpu[u8, N], bh: mut Gpu[f16, N], hb: mut Gpu[bf16, N], sf: mut Gpu[f32, N], su: mut Gpu[u16, N], us: mut Gpu[i16, N], uh: mut Gpu[f16, N], s8: mut Gpu[u8, N]) {
    back(h, b, s, u, hf, hd, bf, hi, hs, hu, bh, hb, sf, su, us, uh, s8) }
pipeline pints(a: Gpu[i32, N], h: mut Gpu[f16, N], b: mut Gpu[bf16, N], s: mut Gpu[i16, N], u: mut Gpu[u16, N]) { ints(a, h, b, s, u) }
// a stencil on f16 data, calculated in f32, with smoothing tiles on the GPU
kernel blur(a: Gpu[f16, H, W], out: mut Gpu[f16, H, W]) { out[y, x] = f16((sum(k in -2..3) (f32(a.edge[y + k, x]) + f32(a.edge[y, x + k]))) * 0.1) }
pipeline pblur(a: Gpu[f16, H, W], out: mut Gpu[f16, H, W]) { blur(a, out) }
"""
prog = nova.Program(SRC); BF = nova.np_dtype("bf16")
def bfv(u): return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)       # bf16 bits as f32 values, so any NaN equals any NaN
def sat(v, lo, hi, dt): v = np.asarray(v, "f8"); return np.where(np.isnan(v), 0, np.clip(np.trunc(np.nan_to_num(v, nan=0, posinf=hi, neginf=lo)), lo, hi)).astype(dt)
def bf16_ref(v): return np.array([to_bf16(x) for x in v], np.uint16)
def runs(run):
    """run(pipeline, arrays) calls a pipeline on the CPU or the GPU. Checks every conversion."""
    v64 = values(); v32 = v64.astype(np.float32); n = len(v64)
    bits = np.arange(65536, dtype=np.uint16); h16 = bits.view(np.float16); b16 = bits.view(BF); s16 = bits.view(np.int16); u16 = bits
    ref32b = bf16_ref(v32.astype("f8")); ref64b = bf16_ref(v64)
    same(bfv(ref32b), v32.astype(BF).astype(np.float32), "the exact bf16 reference equals ml_dtypes")
    for src, name in ((v32, "p32"), (v64, "p64")):
        o = [np.zeros(n, t) for t in (np.float16, BF, np.int16, np.uint16)]; run(name, (src, *o))
        same(o[0], src.astype(np.float16), f"{src.dtype} to f16"); same(bfv(o[1].view(np.uint16)), bfv(ref32b if src.dtype == np.float32 else ref64b), f"{src.dtype} to bf16")
        same(o[2], sat(src, -32768, 32767, np.int16), f"{src.dtype} to i16"); same(o[3], sat(src, 0, 65535, np.uint16), f"{src.dtype} to u16")
    o = [np.zeros(65536, t) for t in (np.float32, np.float64, np.float32, np.int32, np.int16, np.uint8, np.float16, BF, np.float32, np.uint16, np.int16, np.float16, np.uint8)]
    run("pback", (h16, b16, s16, u16, *o)); hf = h16.astype("f8"); bf = (bits.astype(np.uint32) << 16).view(np.float32)
    same(o[0], h16.astype(np.float32), "f16 to f32"); same(o[1], h16.astype(np.float64), "f16 to f64"); same(o[2], bf, "bf16 to f32")
    same(o[3], sat(hf, -2**31, 2**31 - 1, np.int32), "f16 to i32"); same(o[4], sat(hf, -32768, 32767, np.int16), "f16 to i16"); same(o[5], sat(hf, 0, 255, np.uint8), "f16 to u8")
    same(o[6], bf.astype(np.float16), "bf16 to f16"); same(bfv(o[7].view(np.uint16)), bfv(bf16_ref(hf)), "f16 to bf16"); same(o[8], s16.astype(np.float32), "i16 to f32")
    same(o[9], np.clip(s16, 0, 65535).astype(np.uint16), "i16 to u16"); same(o[10], np.clip(u16, -32768, 32767).astype(np.int16), "u16 to i16"); same(o[11], u16.astype(np.float16), "u16 to f16")
    same(o[12], np.clip(s16, 0, 255).astype(np.uint8), "i16 to u8")
    ii = np.concatenate([np.arange(-70000, 70000, 7), [2**31 - 1, -2**31, 2049, 2051, 16777217, 16777219, 65519, 65520, 2**24 + 1]]).astype(np.int32); o = [np.zeros(len(ii), t) for t in (np.float16, BF, np.int16, np.uint16)]
    run("pints", (ii, *o)); same(o[0], ii.astype(np.float64).astype(np.float16), "i32 to f16"); same(bfv(o[1].view(np.uint16)), bfv(bf16_ref(ii.astype("f8"))), "i32 to bf16")
    same(o[2], np.clip(ii, -32768, 32767).astype(np.int16), "i32 to i16"); same(o[3], np.clip(ii, 0, 65535).astype(np.uint16), "i32 to u16")
    for H, W in ((1, 1), (5, 3), (70, 131)):
        a = (np.random.default_rng(H).standard_normal((H, W))*100).astype(np.float16); o = np.zeros((H, W), np.float16); run("pblur", (a, o))
        p = np.pad(a.astype(np.float32), 2, mode="edge"); want = ((sum(p[k:k+H, 2:2+W] for k in range(5)) + sum(p[2:2+H, k:k+W] for k in range(5)))*np.float32(.1)).astype(np.float16)
        ok(np.abs(o.astype("f8") - want.astype("f8")).max() <= np.abs(want.astype("f8")).max()*2**-10, f"f16 blur {H}x{W}")

if "cpu" in PARTS:
    runs(lambda name, args: prog[name](*args)); print("CPU: all conversions equal NumPy and the exact reference")
if "gpu" in PARTS:
    try: import nova_gpu, gpu_kernels; gpu = nova_gpu.Gpu()
    except Exception as e: print("no GPU, so the GPU part is skipped:", e); gpu = None
    if gpu:
        pipes = {}; seen = 0
        def gpu_run(name, args):
            global seen
            P = prog[name].P
            for c in gpu_kernels.configs(P)[:4] + [None]:
                p = nova_gpu.GpuPipeline(gpu, P, config=c); outs = [a.copy() for a, t in zip(args, P.params.values()) if not isinstance(t, str) and t.mut]
                p(*args); seen += 1
                cpu = [a.copy() for a in outs]; prog[name](*[*args[:len(args) - len(outs)], *cpu])
                for g, w in zip([a for a, t in zip(args, P.params.values()) if not isinstance(t, str) and t.mut], cpu): same(bfv(g.view(np.uint16)) if g.dtype == BF else g, bfv(w.view(np.uint16)) if w.dtype == BF else w, f"{name} GPU {c} equals CPU")
                p.close()
        runs(gpu_run); print(f"GPU ({gpu.name}): the same, bit for bit, in {seen} versions")
print(f"all {passed} type checks passed")
