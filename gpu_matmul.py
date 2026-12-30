"""Nova's matrix multiplication kernel for NVIDIA GPUs: c[N, M] = a[N, K] * b[K, M], all stored by row. With plus=True it also adds d[M] to every row.

Each thread keeps an mr x nr tile of the result in registers. A block of ty x tx threads works on one (ty*mr) x (tx*nr) tile.
Panels of kb columns of a and kb rows of b are copied to shared memory, which every thread of the block reads four values at a time.
While one panel is used, the next is requested a few values at a time and stored a few steps later, so nobody waits for memory.
Blocks run in strips that are `strip` blocks wide, so blocks that run together share rows of a and columns of b in the GPU's cache."""
SHAPES = ((32, 4, 32, 4), (16, 16, 16, 4), (16, 8, 16, 4), (32, 4, 16, 4), (16, 8, 20, 4), (32, 8, 8, 4), (16, 8, 8, 4), (16, 4, 8, 4), (8, 8, 4, 4), (16, 8, 4, 4))
SETTINGS = [dict(tx=tx, ty=ty, mr=mr, nr=nr, kb=kb, strip=st) for tx, ty, mr, nr in SHAPES for kb in (8, 16) for st in (2, 4, 12)]
DEFAULT = dict(tx=16, ty=8, mr=16, nr=4, kb=8, strip=4)
PAD = 4
STEP = 4                                                   # steps of k that are unrolled together

def shared_bytes(s, size=4): return 2 * s["kb"] * (s["ty"]*s["mr"] + PAD + s["tx"]*s["nr"]) * size
def block(s): return (s["tx"], s["ty"], 1)
def grid(s, n, m): return (-(-n // (s["ty"]*s["mr"])) * -(-m // (s["tx"]*s["nr"])), 1, 1)

def fits(s):
    T = s["tx"]*s["ty"]; TM, TN = s["ty"]*s["mr"], s["tx"]*s["nr"]
    return T % s["kb"] == 0 and T % TN == 0 and TM*STEP % T == 0 and TN*STEP % T == 0 and s["kb"] % STEP == 0

def kernel(name, cty="float", plus=False, **s):
    s = {**DEFAULT, **s}; tx, ty, mr, nr, kb, strip = (s[k] for k in ("tx", "ty", "mr", "nr", "kb", "strip")); T = tx*ty; TM, TN = ty*mr, tx*nr; V = 4 if cty == "float" else 2
    assert fits(s); ga, gb = TM*STEP//T, TN*STEP//T; steps = kb//STEP; L = []; w = L.append; el = lambda v, i: f"{v}{i//V}.{'xyzw'[i%V]}"
    w(f"typedef {cty} {name}_v __attribute__((ext_vector_type({V})));")
    w(f"__global__ void {name}(int64_t N, int64_t K, int64_t M, const {cty}* __restrict__ a, const {cty}* __restrict__ b, {cty}* __restrict__ c{f', const {cty}* __restrict__ d' if plus else ''}) {{")
    w(f"    __shared__ __attribute__((aligned(16))) {cty} sa[2][{kb}][{TM+PAD}], sb[2][{kb}][{TN}];     // the {PAD} unused values per row of sa let 32 threads store to 32 different memory banks")
    w(f"    const int tx = threadIdx.x, ty = threadIdx.y, t = ty * {tx} + tx, n = (int)N, m = (int)M, kk = (int)K, bi = (n + {TM-1}) / {TM}, bj = (m + {TN-1}) / {TN};")
    w(f"    const int id = blockIdx.x, s = id / ({strip} * bi), rest = id - s * {strip} * bi, wide = bj - s * {strip} < {strip} ? bj - s * {strip} : {strip};")
    w(f"    const int i0 = rest / wide * {TM}, j0 = (s * {strip} + rest % wide) * {TN};")
    # value l of thread t: row t/kb + l*(T/kb), column t%kb of a panel of a; row t/TN + l*(T/TN), column t%TN of a panel of b
    w(f"    const int ar = t / {kb}, ak = t % {kb}, bk = t / {TN}, bq = t % {TN}; const bool inside = i0 + {TM} <= n && j0 + {TN} <= m;")
    w(f"    const int64_t da = K * {T//kb}, db = M * {T//TN}; const {cty} *pa = a + (i0 + ar) * K + ak, *pb = b + bk * M + j0 + bq;")
    def slow(v, l, k0):      # outside the matrices the value is zero
        if v == "a": return f"i0 + ar + ({l}) * {T//kb} < n && {k0} + ak < kk ? a[(i0 + ar + ({l}) * {T//kb}) * K + {k0} + ak] : 0"
        return f"j0 + bq < m && {k0} + bk + ({l}) * {T//TN} < kk ? b[({k0} + bk + ({l}) * {T//TN}) * M + j0 + bq] : 0"
    def at(v, l, h): return f"sa[{h}][ak][ar + ({l}) * {T//kb}]" if v == "a" else f"sb[{h}][bk + ({l}) * {T//TN}][bq]"
    for v, cnt in (("a", ga*steps), ("b", gb*steps)): w(f"    _Pragma(\"unroll\") for (int l = 0; l < {cnt}; l++) {at(v, 'l', 0)} = {slow(v, 'l', '0')};")
    w("    __syncthreads();")
    w(f"    {cty} " + ", ".join(f"c{i}_{j} = 0" for i in range(mr) for j in range(nr)) + ";")
    w(f"    for (int k0 = 0, h = 0; k0 < kk; k0 += {kb}, h ^= 1) {{\n        const int k1 = k0 + {kb}; const bool quick = inside && k1 + {kb} <= kk; pa += {kb}; pb += {kb} * M;")
    late = [("a", x, ga) for x in range(ga)] + [("b", x, gb) for x in range(gb)]; names = ", ".join(f"w{v}{x}" for v, x, _ in late)
    w(f"        {cty} {names};")
    def ask(p):
        w("            if (quick) { " + " ".join(f"w{v}{x} = p{v}[{p*g + x} * d{v}];" for v, x, g in late) + " }")
        w("            else { " + " ".join(f"w{v}{x} = {slow(v, p*g + x, 'k1')};" for v, x, g in late) + " }")
    for p in range(steps):
        w("        {")
        if p: w("            " + " ".join(f"{at(v, (p-1)*g + x, 'h ^ 1')} = w{v}{x};" for v, x, g in late))
        ask(p)
        for q in range(STEP):
            w("            {")
            for v, cnt, pos, src in (("x", mr, f"ty * {mr}", "sa"), ("y", nr, f"tx * {nr}", "sb")):
                for z in range(0, cnt, V): w(f"            const {name}_v {v}{z//V} = *(const {name}_v*)&{src}[h][{p*STEP + q}][{pos} + {z}];")
            for i in range(mr): w("            " + " ".join(f"c{i}_{j} += {el('x', i)} * {el('y', j)};" for j in range(nr)))
            w("            }")
        w("        }")
    w("        " + " ".join(f"{at(v, (steps-1)*g + x, 'h ^ 1')} = w{v}{x};" for v, x, g in late) + "\n        __syncthreads();\n    }")
    w(f"    const int j = j0 + tx * {nr};")
    if plus:
        for j in range(nr): w(f"    if (j + {j} < m) {{ const {cty} e = d[j + {j}]; " + " ".join(f"c{i}_{j} += e;" for i in range(mr)) + " }")
    for i in range(mr):
        w(f"    {{ const int i = i0 + ty * {mr} + {i}; if (i < n) {{ {cty}* o = c + i * M + j; if (j + {nr-1} < m) {{ " + " ".join(f"o[{j}] = c{i}_{j};" for j in range(nr)) + " }")
        w("        else { " + " ".join(f"if (j + {j} < m) o[{j}] = c{i}_{j};" for j in range(nr)) + " } } }")
    w("}")
    return "\n".join(L)
