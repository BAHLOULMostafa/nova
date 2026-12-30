"""Nova's fast GPU code generator. nova.emit_cuda stays as the simple version. This one adds:
- tiles: one kernel does all steps for a small tile, with the temporaries in shared memory instead of GPU memory
- several neighbouring results per thread (unroll), and one long loop when a step only reads the same position
- a second copy of the code without edge checks, for tiles and threads that are far from the edges
- 32-bit indexes when every index is known to fit
- u8 divided by a constant without a division, only when all 256 results are exactly equal
- rows: one kernel does sums, averages and maximums over a row together with the steps that use them. The threads of a block share one row, or every 32 threads have their own row.
- columns: sums down a column are done in slices of rows by many blocks, and a second small kernel combines the slices
- the matrix engine in gpu_matmul.py
A config is a dict: plan, and either tile=(width, height, threads x, threads y), rows=(threads per row, unroll, rows per block[, reads kept per thread, values per read, largest value and sum in one pass]) or unroll=1/2/4 with cols=(threads, rows per slice), and mm=settings for matrices.
mm="cublas" gives the matrix multiplications to NVIDIA's cuBLAS instead, and all other steps stay Nova's."""
import itertools, re
from fractions import Fraction
import gpu_matmul, nova
from nova import ELEMS, Body, Idx, carr, csize, t_c
TILES = [(32, 32, 32, 8), (64, 32, 64, 8), (128, 16, 32, 8), (64, 16, 32, 8), (32, 16, 32, 8), (64, 32, 32, 8)]
ROWS = [(t, u, 1) for t in (32, 64, 128, 256) for u in (1, 4)] + [(32, u, b) for b in (4, 8, 16) for u in (1, 4)]
ROWS += [(t, 1, 1, c, 1) for t in (64, 256) for c in (4, 16)] + [(32, 1, b, 2, 1) for b in (4, 8)]      # rows that fit are kept in registers and read only once
ROWS += [(t, 1, 1, c, v) for t in (64, 128, 256) for c in (1, 2) for v in (2, 4, 8)] + [(32, 1, b, c, v) for b in (4, 8) for c in (1, 2) for v in (2, 4)]   # the same, several values per read
ROWS += [(t, 1, 128 // t, c, v) for t in (4, 8, 16) for c in (1, 2, 4) for v in (2, 4, 8)]           # short rows: several rows share a warp of 32 threads
ROWS += [(t, 1, 1, c, v) for t in (96, 192, 384) for c in (1, 2) for v in (4, 8)]                  # rows such as 768 or 3072 values, without idle threads
ROWS += [(t, u, 1, 0, 1, 1) for t in (128, 256) for u in (1, 4)]                                         # long rows: softmax's largest value and sum in one pass
COLS = [(t, s) for t in (64, 128, 256) for s in (16, 64, 256)]
SHARED = 48 * 1024

def f32(x):
    import numpy as np
    return float(np.float32(float(x)))
def exact_reciprocal(d):
    """(hi, lo) so that fmaf(x, hi, x*lo) equals x/d for every u8 x, lo = 0 if one multiplication is enough, or None."""
    if not d or d != d or abs(d) in (float("inf"),) or not 1e-30 < abs(d) < 1e30: return None
    d = f32(d); hi = f32(1/Fraction(d)); lo = f32(1/Fraction(d) - Fraction(hi)); want = [f32(Fraction(x)/Fraction(d)) for x in range(256)]
    if [f32(x*Fraction(hi)) for x in range(256)] == want: return hi, 0.0
    if [f32(x*Fraction(hi) + Fraction(f32(x*Fraction(lo)))) for x in range(256)] == want: return hi, lo

class GpuBody(Body):
    def __init__(self, P, stored, shared=None, middle=None):
        super().__init__(P, stored); self.shared, self.dynamic, self.far = shared, False, []       # shared: names kept in shared memory
        self.middle, self.span = middle, [[0, 0], [0, 0]]       # middle: the sizes, when edge checks are left out; span: how far that code reaches
        self.axis = {"nv_i0": (0, 0, 0), "nv_i1": (1, 0, 0)}                                        # variable -> axis, lowest and highest distance
    def new(self, cty, s):
        if cty == "int64_t" and s.startswith("(int64_t)"): self.dynamic = True       # an index that is calculated from data or sizes
        return super().new(cty, s)
    def clamp(self, x, d):
        if self.middle and x.b in ("nv_i0", "nv_i1") and self.middle[int(x.b[-1])] == d:
            s = self.span[int(x.b[-1])]; s[0], s[1] = min(s[0], x.o), max(s[1], x.o); return x
        r = super().clamp(x, d)
        if r is not x and r.b is not None and x.b in self.axis: a, lo, hi = self.axis[x.b]; self.axis[r.b] = (a, min(0, lo+x.o), max(0, hi+x.o))
        return r
    def array(self, name, idx):
        ident = all(x.b == f"nv_i{k}" and x.o == 0 for k, x in enumerate(idx))
        if not self.shared or name not in self.shared or (name in self.group and ident): return super().array(name, idx)
        self.loads.append((name, ident)); r = []
        for k, x in enumerate(idx): a = self.axis.get(x.b); r.append((a[1]+x.o, a[2]+x.o) if a and a[0] == k else None)
        self.far.append((name, r)); return self.new(ELEMS[self.P.arr[name].elem], f"nv_s_{name}[{idx[0]} - nv_y_{name}][{idx[1]} - nv_x_{name}]")
    def ex(self, e, inst, env):
        if e.op == "bin" and e.val == "/" and e.ty == "f32" and e.a[1].op == "lit" and e.a[0].op == "call" and e.a[0].val == "f32" and e.a[0].a[0].ty == "u8":
            r = exact_reciprocal(e.a[1].val)
            if r:
                x = self.ex(e.a[0], inst, env); hi, lo = (nova.clit(v, "f32") for v in r)
                return self.new("float", f"fmaf({x}, {hi}, {x} * {lo})" if r[1] else f"{x} * {hi}")
        return super().ex(e, inst, env)

def make(P, stored, g, shared=None, middle=None):
    b = GpuBody(P, stored, shared, middle); b.group = set(g); idx = nova.start(b, P.arr[g[0]].dims); vals = []
    for n in g: inst, ivs, e = P.funcs[n]; vals.append((n, b.ex(e, inst, dict(zip(ivs, idx)))))
    for n, v in vals:
        flat = "nv_i0"
        for k, d in enumerate(P.arr[n].dims[1:], 1): flat = f"({flat}) * {csize(d)} + nv_i{k}"
        b.lines[0].append(f"nv_s_{n}[nv_i0 - nv_y_{n}][nv_i1 - nv_x_{n}] = {v};" if shared and n in shared else f"{carr(P, n)}[{flat}] = {v};")
    return b

def params(P, bodies, gs, shared=()):
    """Kernel parameters: declarations and names."""
    outs = [n for g in gs for n in g if n not in shared]; seen = {}
    for b in bodies:
        for n, _ in b.loads:
            if n not in shared and n not in outs: seen.setdefault(carr(P, n), f"const {t_c(P.arr[n])}* __restrict__ {carr(P, n)}")
    for n in outs: seen[carr(P, n)] = f"{t_c(P.arr[n])}* __restrict__ {carr(P, n)}"
    sca = [(n, t) for n, t in P.params.items() if isinstance(t, str)]
    return ", ".join([f"int64_t {d}" for d in P.dims] + list(seen.values()) + [f"{t_c(t)} {n}" for n, t in sca]), P.dims + list(seen) + [n for n, _ in sca]

def margins(P, gs, bodies):
    """How far around a tile each step must be calculated: [up, down, left, right], or None if tiles don't apply."""
    home = {n: g[0] for g in gs for n in g}; need = {g[0]: [0]*4 for g in gs}
    for g, b in reversed(list(zip(gs, bodies))):
        m = need[g[0]]
        for n, far in b.far:
            if n in g or None in far: return None
            t = need[home[n]]; (a, z), (l, r) = far
            for i, v in enumerate((m[0]-a, m[1]+z, m[2]-l, m[3]+r)): t[i] = max(t[i], v)
    return None if any(any(need[g[0]]) and any(n in P.outs for n in g) for g in gs) else need

def emit_tile(P, plan, tile, name):
    stored = set(P.outs) | set(plan); gs = nova.groups(P, stored); dims = P.arr[gs[0][0]].dims
    if not plan or len(dims) != 2 or any(P.arr[n].dims != dims for g in gs for n in g): return None
    bodies = [make(P, stored, g, plan) for g in gs]; need = margins(P, gs, bodies)
    if need is None: return None
    tw, th, X, Y = tile; H, W = map(csize, dims); L = []; w = L.append; T = X*Y; size = 0
    decl, names = params(P, bodies, gs, plan); w(f"__global__ void {name}({decl}) {{")
    w(f"    const int nv_t = threadIdx.y * {X} + threadIdx.x; const int64_t nv_x0 = (int64_t)blockIdx.x * {tw};")
    w(f"    for (int64_t nv_y0 = (int64_t)blockIdx.y * {th}; nv_y0 < {H}; nv_y0 += (int64_t)gridDim.y * {th}) {{     // a loop: at most 65535 blocks along y")
    for g in gs:
        u, d, l, r = need[g[0]]
        for n in g:
            if n in plan:
                size += (th+u+d) * (tw+l+r) * nova.SIZE[P.arr[n].elem] + 16
                w(f"    __shared__ {t_c(P.arr[n])} nv_s_{n}[{th+u+d}][{tw+l+r}]; const int64_t nv_y_{n} = nv_y0 - {u}, nv_x_{n} = nv_x0 - {l};")
    if size > SHARED: return None
    mids = [make(P, stored, g, plan, dims) for g in gs]; far = [0]*4
    for g, b in zip(gs, mids):
        m = need[g[0]]; (a, z), (l, r) = b.span
        for i, v in enumerate((m[0]-a, m[1]+z, m[2]-l, m[3]+r)): far[i] = max(far[i], v)
    def steps(bs, check):
        for i, (g, b) in enumerate(zip(gs, bs)):
            u, d, l, r = need[g[0]]; cols = tw+l+r
            if i: w("        __syncthreads();")
            w(f"        for (int nv_e = nv_t; nv_e < {(th+u+d)*cols}; nv_e += {T}) {{ // {', '.join(g)}")
            w(f"            const int64_t nv_i0 = nv_y0 - {u} + nv_e / {cols}, nv_i1 = nv_x0 - {l} + nv_e % {cols};")
            if check: w(f"            if (nv_i0 < 0 || nv_i0 >= {H} || nv_i1 < 0 || nv_i1 >= {W}) continue;")
            for x in b.lines[0]: w("            " + x)
            w("        }")
    w(f"    if (nv_y0 >= {far[0]} && nv_y0 + {th+far[1]} <= {H} && nv_x0 >= {far[2]} && nv_x0 + {tw+far[3]} <= {W}) {{"); steps(mids, False)
    w("    } else {"); steps(bodies, True); w("    }\n    __syncthreads(); }\n}"); up = lambda v, s: -(-v // s)
    return "\n".join(L), [(name, lambda num: (up(num(dims[1]), tw)*X, up(num(dims[0]), th)*Y, 1), (X, Y, 1), names, True)], any(b.dynamic for b in bodies)

class NoFit(Exception): pass
class RowBody(GpuBody):
    """Code for one row of emit_rows. outer: the code before and after the loops over the row. inner: the code inside a loop."""
    def __init__(self, P, stored, R, K, outer=None, cache=None):
        super().__init__(P, stored); self.R, self.K, self.outer, self.pending, self.loop, self.cache = R, K, outer, [], None, cache       # cache: input arrays kept in registers
        for k, d in enumerate([*R, K]): self.ext[f"nv_i{k}"] = d
        self.axis[f"nv_i{len(R)}"] = (len(R), 0, 0)
    def array(self, name, idx):
        if self.cache is not None and self.outer is not None and name not in self.P.funcs and self.P.arr[name].dims == [*self.R, self.K] \
                and [(x.b, x.o) for x in idx] == [(f"nv_i{k}", 0) for k in range(len(idx))]:
            self.cache.setdefault(name, None); self.loads.append((name, True)); self.bases.append([x.b for x in idx])
            return self.new(ELEMS[self.P.arr[name].elem], f"nv_c_{name}[nv_q]")
        if name in self.P.funcs and name in self.stored:
            own = [(x.b, x.o) for x in idx] == [(f"nv_i{k}", 0) for k in range(len(idx))]
            if not own: raise NoFit("a step reads another row, or another place in its row")
            if self.P.arr[name].dims == self.R: return f"nv_v_{name}"
            if self.outer is None: raise NoFit("one value of a row is used for the whole row")
        elif name in self.P.funcs and name not in self.stored and nova.long_loop(self.P, name): raise NoFit("a sum would be repeated")
        return super().array(name, idx)
    online = {}         # id of a sum(exp(a - top)) -> True, where top is the max of the same a in the same pass
    def ex(self, e, inst, env):
        if e.op in nova.REDUCE.values() and inst.d(e.val[2]) == self.K:
            if self.outer is not None or e.val[1] != 0: raise NoFit("a sum inside a sum")
            if id(e) in self.online:      # one pass for the largest value and the sum: the sum is scaled when the largest value grows
                v = self.loop.ex(e.a[0].a[0].a[0], inst, {**env, e.val[0]: Idx(f"nv_i{len(self.R)}")})
                top = [j for j, p in self.pending if p == ("rmax", e.ty, v)]
                if not top: raise NoFit("the largest value is not in this pass")
                self.n += 1; j = self.n; self.pending.append((j, ("online", e.ty, (v, top[0])))); return f"nv_r{j}"
            v = self.loop.ex(e.a[0], inst, {**env, e.val[0]: Idx(f"nv_i{len(self.R)}")})
            key = (e.op, e.ty, v)
            for j, p in self.pending:
                if p == key: return f"nv_r{j}"
            self.n += 1; j = self.n; self.pending.append((j, key)); return f"nv_r{j}"
        return super().ex(e, inst, env)

def emit_rows(P, plan, cfg, name):
    """One kernel for pipelines such as softmax: values per row (sums over K) and results per element, where nobody needs another row."""
    T, U, B, C, V, ON = (*cfg, *(0, 1, 0)[len(cfg) - 3:]); stored = set(P.outs) | set(plan); order = [n for n in P.order if n in stored]
    first = next((n for n in order if nova.long_loop(P, n)), None)
    if first is None or has_matmul(P, plan): return None         # the matrix engine is much faster
    assert B == 1 or T <= 32 and T * B % 32 == 0        # several rows per block only work without __syncthreads
    if T < 32 and not C: return None                    # rows shorter than a warp are only used when they are kept in registers
    R, K = P.arr[first].dims, nova.long_loop(P, first); full = [*R, K]; r = len(R)
    if any(P.arr[n].dims not in (R, full) for n in order) or R == full: return None
    def deps(n, seen):          # the stored arrays that n needs, also through steps that are merged into it
        for m in P.funcs[n][0].reads:
            if m in P.funcs and m not in seen: seen.add(m); m in stored or deps(m, seen)
        return seen
    pairs = online_pairs(P, order, R, K) if ON else {}
    if ON and not pairs: return None
    passes = []                 # steps share a loop over the row, unless one needs a finished sum of the other
    for n in order:
        d = deps(n, set())
        if passes and not any(m in d and P.arr[m].dims == R and pairs.get(n) != m for m in passes[-1]): passes[-1].append(n)
        else: passes.append([n])
    online = {id(P.funcs[n][2]): True for n in pairs}
    L = []; w = L.append; local = [n for n in plan if P.arr[n].dims == R]; ivs = [Idx(f"nv_i{k}") for k in range(r+1)]
    def build(cache):
        row = RowBody(P, stored, R, K, cache=cache); row.online = online; loops = []; done = 0; code = []
        for g in passes:
            loop = RowBody(P, stored, R, K, row, cache); loop.group = {n for n in g if P.arr[n].dims == full}
            if cache is not None and loops: loop.memo, loop.n = loops[-1].memo, loops[-1].n     # kept rows: a later pass reuses what an earlier pass calculated
            loops.append(loop); row.loop = loop; row.pending = []; tail = []; writes = []
            for n in g:
                inst, names, e = P.funcs[n]; one = P.arr[n].dims == R; v = (row if one else loop).ex(e, inst, dict(zip(names, ivs)))
                if one: tail.append((n, v))
                else: writes.append((n, v))
            code.append((g, loop, list(row.pending), row.lines[0][done:], tail, writes)); done = len(row.lines[0])
        return row, loops, code
    try:
        row, loops, code = build(None)
        if C: cache = {}; crow, cloops, ccode = build(cache)
    except NoFit: return None
    k = f"nv_i{r}"
    if any(k in b[:-1] for loop in loops for b in loop.bases): return None       # sums down a column: one thread per result is better there
    if C and not cache: return None                                              # nothing to keep
    decl, names = params(P, [*loops, row] + ([*cloops, crow] if C else []), passes, local); declared = set()
    def flat_of(dims):
        f = "nv_i0"
        for k, d in enumerate(dims[1:], 1): f = f"({f}) * {csize(d)} + nv_i{k}"
        return f
    if V > 1 and (V * max(nova.SIZE[P.arr[n].elem] for n in cache) > 16): return None      # a read is at most 16 bytes
    def place(): return f"((int64_t)nv_u * {T} + nv_t) * {V} + nv_v" if V > 1 else f"nv_t + nv_u * {T}"
    def each(ind, inner):         # every place this thread keeps; nv_q: its slot in the registers
        return [f"{ind}_Pragma(\"unroll\") for (int nv_u = 0; nv_u < {C}; nv_u++) _Pragma(\"unroll\") for (int nv_v = 0; nv_v < {V}; nv_v++) {{ const int nv_q = nv_u * {V} + nv_v; if ({place()} < {csize(K)}) {{",
                *inner, f"{ind}}} }}"]
    carry = {}          # kept rows: values of an earlier pass that a later pass uses, name -> type
    if C:
        made = {}
        for i, l in enumerate(cloops):
            for line in l.lines[0]:
                m = re.match(r"const (.+?) (nv_\d+) = ", line)
                if m: made[m.group(2)] = (i, m.group(1))
        for i, (g, l, pending, after, tail, writes) in enumerate(ccode):
            for line in [x.split(" = ", 1)[-1] for x in l.lines[0]] + [v for _, v in writes] + [x[2][0] if x[0] == 'online' else x[2] for _, x in pending]:
                for v in re.findall(r"\bnv_\d+\b", line):
                    if v in made and made[v][0] < i: carry[v] = made[v][1]
    def emit_body(code, kept):
      body = []; b = body.append
      if kept:
        for v, ty in carry.items(): b(f"    {ty} nv_m{v[3:]}[{C*V}];")
      if kept:          # read the row once into registers; only places below K are used
        for n in cache: b(f"    {ELEMS[P.arr[n].elem]} nv_c_{n}[{C*V}];")
        if V == 1: body.extend(each("    ", [f"        const int64_t nv_i{r} = {place()};"] + [f"        nv_c_{n}[nv_q] = {carr(P, n)}[{flat_of(full)}];" for n in cache]))
        else:
            for n in cache:
                ty = ELEMS[P.arr[n].elem]; vt = f"{ty} __attribute__((ext_vector_type({V})))"
                b(f"    _Pragma(\"unroll\") for (int nv_u = 0; nv_u < {C}; nv_u++) {{ const int64_t nv_i{r} = ((int64_t)nv_u * {T} + nv_t) * {V}; if (nv_i{r} < {csize(K)}) {{")
                b(f"        typedef {vt} nv_w; const nv_w nv_a = *(const nv_w*)&{carr(P, n)}[{flat_of(full)}];")
                b(f"        _Pragma(\"unroll\") for (int nv_v = 0; nv_v < {V}; nv_v++) nv_c_{n}[nv_u * {V} + nv_v] = nv_a[nv_v]; }} }}")
      for g, loop, pending, after, tail, writes in code:
        for j, (op, ty, v) in pending: b(f"    {ELEMS[ty]} nv_r{j} = {nova.start_value('sum' if op == 'online' else op, ty)};")
        def once(ind, at):
            b(f"{ind}const int64_t nv_i{r} = {at};")
            mine = {m.group(1) for l in loop.lines[0] for m in [re.match(r"const .+? (nv_\d+) = ", l)] if m} if kept else set()
            for v in carry if kept else ():
                if v not in mine and any(re.search(rf"\b{v}\b", l) for l in loop.lines[0] + [x for _, x in writes] + [x[2][0] if x[0] == 'online' else x[2] for _, x in pending]): b(f"{ind}const {carry[v]} {v} = nv_m{v[3:]}[nv_q];")
            for l in loop.lines[0]:
                b(ind + l)
                m = re.match(r"const .+? (nv_\d+) = ", l) if kept else None
                if m and m.group(1) in carry: b(f"{ind}nv_m{m.group(1)[3:]}[nv_q] = {m.group(1)};")
            paired = {v[1] for j, (op, ty, v) in pending if op == "online"}
            for j, (op, ty, v) in pending:
                if j in paired: continue
                if op == "online":
                    (x, t), E = v, ("nv_expf" if ty == "f32" else "exp")
                    b(f"{ind}if ({x} > nv_r{t}) {{ nv_r{j} = nv_r{j} * {E}(nv_r{t} - {x}) + {E}({x} - {x}); nv_r{t} = {x}; }} else nv_r{j} += nv_r{t} == -INFINITY ? 0 : {E}({x} - nv_r{t});")
                else: b(f"{ind}nv_r{j} = {nova.combine(op, f'nv_r{j}', v, ty)};")
            for n, v in writes:
                if kept and V > 1: b(f"{ind}nv_o_{n}[nv_q] = {v};")         # written below, several values at once
                else: b(f"{ind}{'if (nv_ok) ' if T < 32 else ''}{carr(P, n)}[{flat_of(full)}] = {v};")
        if (pending or writes) and kept:
            b(f"    // {', '.join(g)}")
            if V > 1:
                for n, _ in writes: b(f"    {ELEMS[P.arr[n].elem]} nv_o_{n}[{C*V}];")
            inner = []; b_, b = b, inner.append; once("        ", place()); b = b_; body.extend(each("    ", inner))
            for n, _ in writes if V > 1 else ():
                vt = f"{ELEMS[P.arr[n].elem]} __attribute__((ext_vector_type({V})))"
                b(f"    _Pragma(\"unroll\") for (int nv_u = 0; nv_u < {C}; nv_u++) {{ const int64_t nv_i{r} = ((int64_t)nv_u * {T} + nv_t) * {V}; if ({'nv_ok && ' if T < 32 else ''}nv_i{r} < {csize(K)}) {{")
                b(f"        typedef {vt} nv_w; nv_w nv_a; _Pragma(\"unroll\") for (int nv_v = 0; nv_v < {V}; nv_v++) nv_a[nv_v] = nv_o_{n}[nv_u * {V} + nv_v];")
                b(f"        *(nv_w*)&{carr(P, n)}[{flat_of(full)}] = nv_a; }} }}")
        elif pending or writes:
            b(f"    {{ int64_t nv_e = nv_t; // {', '.join(g)}")
            if U > 1: b(f"    for (; nv_e + {T*(U-1)} < {csize(K)}; nv_e += {T*U}) _Pragma(\"unroll\") for (int nv_u = 0; nv_u < {U}; nv_u++) {{"); once("        ", f"nv_e + nv_u * {T}"); b("    }")
            b(f"    for (; nv_e < {csize(K)}; nv_e += {T}) {{"); once("        ", "nv_e"); b("    } }")
        paired = {v[1]: j for j, (op, ty, v) in pending if op == "online"}
        def both(j, t, ty, m2, s2):         # join two (largest, sum) pairs
            E = "nv_expf" if ty == "f32" else "exp"
            return (f"{{ const {ELEMS[ty]} nv_m = nv_r{t} > {m2} ? nv_r{t} : {m2}; nv_r{j} = (nv_r{j} == 0 ? 0 : nv_r{j} * {E}(nv_r{t} - nv_m)) + "
                    f"({s2} == 0 ? 0 : {s2} * {E}({m2} - nv_m)); nv_r{t} = nv_m; }}")
        for j, (op, ty, v) in pending:
            if j in paired: continue
            if op == "online":
                t = v[1]; b(f"    for (int nv_o = {min(T, 32) // 2}; nv_o; nv_o >>= 1) {{ const {ELEMS[ty]} nv_x = __shfl_xor_sync(0xffffffffu, nv_r{t}, nv_o), nv_y = __shfl_xor_sync(0xffffffffu, nv_r{j}, nv_o); {both(j, t, ty, 'nv_x', 'nv_y')} }}")
            else: b(f"    for (int nv_o = {min(T, 32) // 2}; nv_o; nv_o >>= 1) {{ const {ELEMS[ty]} nv_x = __shfl_xor_sync(0xffffffffu, nv_r{j}, nv_o); nv_r{j} = {nova.combine(op, f'nv_r{j}', 'nv_x', ty)}; }}")
        if pending and T > 32:      # then the warps combine their results through shared memory
            for j, (op, ty, v) in pending:
                if j not in declared: declared.add(j); w(f"    __shared__ {ELEMS[ty]} nv_g{j}[{T//32}];")
                b(f"    if (nv_t % 32 == 0) nv_g{j}[nv_t / 32] = nv_r{j};")
            b("    __syncthreads();")
            for j, (op, ty, v) in pending:
                if j in paired: continue
                if op == "online": t = v[1]; b(f"    nv_r{t} = nv_g{t}[0]; nv_r{j} = nv_g{j}[0]; for (int nv_o = 1; nv_o < {T//32}; nv_o++) {both(j, t, ty, f'nv_g{t}[nv_o]', f'nv_g{j}[nv_o]')}")
                else: b(f"    nv_r{j} = nv_g{j}[0]; _Pragma(\"unroll\") for (int nv_o = 1; nv_o < {T//32}; nv_o++) nv_r{j} = {nova.combine(op, f'nv_r{j}', f'nv_g{j}[nv_o]', ty)};")
        for j, (op, ty, v) in pending:      # every value was -inf: exp(-inf - -inf) is NaN, as in the simple version
            if op == "online": b(f"    if (nv_r{v[1]} == -INFINITY && {csize(K)} > 0) nv_r{j} = nv_r{v[1]} - nv_r{v[1]};")       # -inf - -inf is NaN
        for l in after: b("    " + l)
        for n, v in tail:
            b(f"    const {t_c(P.arr[n])} nv_v_{n} = {v};")
            if n not in local: b(f"    if (nv_t == 0{' && nv_ok' if T < 32 else ''}) {carr(P, n)}[{flat_of(R)}] = nv_v_{n};")
      return body
    body = emit_body(code, False)
    if C:
        wrote = [n for g in passes for n in g if P.arr[n].dims == full and n in stored]
        if V > 1 and any(V * nova.SIZE[P.arr[n].elem] > 16 for n in wrote): return None
        fits = f"{csize(K)} <= {T*C*V}" + (f" && {csize(K)} % {V} == 0" if V > 1 else "") + "".join(f" && (uintptr_t){carr(P, n)} % {V * nova.SIZE[P.arr[n].elem]} == 0" for n in [*cache, *wrote] if V > 1)
        body = [f"  if ({fits}) {{     // the row fits in registers" + (", and wide reads are aligned" if V > 1 else "")] + emit_body(ccode, True) + ["  } else {"] + body + ["  }"]
    rows_ = ' * '.join(f'(int64_t){csize(d)}' for d in R)
    head = [f"__global__ void {name}({decl}) {{", "    const int nv_t = threadIdx.x; int64_t nv_row = blockIdx.x;" if B == 1 else
            f"    const int nv_t = threadIdx.x % 32; int64_t nv_row = (int64_t)blockIdx.x * {B} + threadIdx.x / 32; if (nv_row >= {rows_}) return;" if T == 32 else
            f"    const int nv_t = threadIdx.x % {T}; int64_t nv_row = (int64_t)blockIdx.x * {B} + threadIdx.x / {T}; const bool nv_ok = nv_row < {rows_}; if (!nv_ok) nv_row = {rows_} - 1;"
            "  // the warp stays whole for its shuffles: extra threads repeat the last row without writing"]
    index = [f"    const int64_t nv_i{k} = " + (f"nv_row % {csize(R[k])}; nv_row /= {csize(R[k])};" if k else "nv_row;") for k in reversed(range(r))]
    def work(num):
        n = 1
        for d in R: n *= num(d)
        return -(-n // B)*B*T, 1, 1
    return "\n".join(head + index + L + body + ["}"]), [(name, work, (T*B, 1, 1), names, True)], any(x.dynamic for x in [*loops, row])

def online_pairs(P, order, R, K):
    """Steps s = sum(k) exp(a - top[row]) where top = max(k) a, the same a: they can share one pass. Returns {s: top}."""
    def same(a, ia, b, ib, ren):
        if a.op != b.op or a.ty != b.ty or len(a.a) != len(b.a) or a.op in nova.REDUCE.values(): return False
        if a.op == "var":
            if a.val in ren or b.val in ren.values(): return ren.get(a.val) == b.val
            if a.val in ia.sca or b.val in ib.sca: return ia.sca.get(a.val, 0) == ib.sca.get(b.val, 1)
            return ia.d(a.val) == ib.d(b.val)
        if a.op == "read":
            if ia.arr.get(a.val[0], a.val[0]) != ib.arr.get(b.val[0], b.val[0]) or a.val[1:] != b.val[1:]: return False
        elif a.val != b.val: return False
        return all(same(x, ia, y, ib, ren) for x, y in zip(a.a, b.a))
    out = {}
    for t in order:
        it, nt, et = P.funcs[t]
        if P.arr[t].dims != R or et.op != "rmax" or et.ty not in nova.FLOATS or et.val[1] != 0 or it.d(et.val[2]) != K: continue
        for s in order:
            i_s, ns, es = P.funcs[s]
            if P.arr[s].dims != R or es.op != "sum" or es.ty != et.ty or es.val[1] != 0 or i_s.d(es.val[2]) != K: continue
            c = es.a[0]
            if not (c.op == "call" and c.val == "exp" and c.a[0].op == "bin" and c.a[0].val == "-"): continue
            a, r = c.a[0].a
            if r.op != "read" or i_s.arr.get(r.val[0], r.val[0]) != t or [x.op == "var" and x.val for x in r.a] != list(ns): continue
            if same(et.a[0], it, a, i_s, {**dict(zip(nt, ns)), et.val[0]: es.val[0]}): out[s] = t
    return out

class Scratch:
    """Extra GPU memory for a launch: `size(num)` values of type `elem`."""
    def __init__(self, name, elem, size): self.name, self.elem, self.size = name, elem, size

def emit_cols(P, stored, g, cfg, name):
    """Sums down the columns (or minimums, maximums): one result per column, from all rows."""
    T, S = cfg; R = P.arr[g[0]].dims; N = nova.long_loop(P, g[0])
    if len(R) != 1 or N is None: return None
    row = RowBody(P, stored, R, N); loop = RowBody(P, stored, R, N, row); row.loop = loop; tail = []
    try:
        for n in g: inst, names, e = P.funcs[n]; tail.append((n, row.ex(e, inst, dict(zip(names, [Idx("nv_i0")])))))
    except NoFit: return None
    if not row.pending or not any("nv_i1" in b for b in loop.bases) or any("nv_i1" in b[1:] for b in loop.bases): return None       # only real columns
    if any(n in P.funcs and P.arr[n].dims == R for n, _ in loop.loads): return None
    parts = lambda num: -(-num(N) // S); W = csize(R[0]); L = []; w = L.append
    scratch = [Scratch(f"{name}_p{j}", ty, lambda num: parts(num)*num(R[0])) for j, (op, ty, v) in row.pending]
    decl, names = params(P, [loop], []); extra = "".join(f", {ELEMS[ty]}* __restrict__ nv_p{j}" for j, (op, ty, v) in row.pending)
    w(f"__global__ void {name}({decl}{extra}) {{\n    const int64_t nv_i0 = (int64_t)blockIdx.x * {T} + threadIdx.x; if (nv_i0 >= {W}) return;")
    w(f"    for (int64_t nv_s = blockIdx.y; nv_s * {S} < {csize(N)}; nv_s += gridDim.y) {{ const int64_t nv_b = nv_s * {S};     // a loop: at most 65535 blocks along y")
    w(f"    const int64_t nv_z = nv_b + {S} < {csize(N)} ? nv_b + {S} : {csize(N)}; int64_t nv_i = nv_b;")
    for j, (op, ty, v) in row.pending: w(f"    {ELEMS[ty]} nv_r{j} = {nova.start_value(op, ty)};")
    def once(at):
        w(f"        const int64_t nv_i1 = {at};"); L.extend("        " + l for l in loop.lines[0])
        for j, (op, ty, v) in row.pending: w(f"        nv_r{j} = {nova.combine(op, f'nv_r{j}', v, ty)};")
    w('    for (; nv_i + 3 < nv_z; nv_i += 4) _Pragma("unroll") for (int nv_u = 0; nv_u < 4; nv_u++) {'); once("nv_i + nv_u"); w("    }")
    w("    for (; nv_i < nv_z; nv_i++) {"); once("nv_i"); w("    }")
    for j, _ in row.pending: w(f"    nv_p{j}[nv_s * {W} + nv_i0] = nv_r{j};")
    w("    }\n}"); decl2, names2 = params(P, [row], [g]); extra2 = extra.replace(f", ", ", const ")
    w(f"__global__ void {name}b({decl2}{extra2}) {{\n    const int64_t nv_i0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, nv_m = ((int64_t){csize(N)} + {S-1}) / {S}; if (nv_i0 >= {W}) return;")
    for j, (op, ty, v) in row.pending: w(f"    {ELEMS[ty]} nv_r{j} = nv_p{j}[nv_i0]; for (int64_t nv_s = 1; nv_s < nv_m; nv_s++) nv_r{j} = {nova.combine(op, f'nv_r{j}', f'nv_p{j}[nv_s * {W} + nv_i0]', ty)};")
    L.extend("    " + l for l in row.lines[0]); L.extend(f"    {carr(P, n)}[nv_i0] = {v};" for n, v in tail); w("}")
    a = (name, lambda num: (-(-num(R[0]) // T)*T, parts(num), 1), (T, 1, 1), names + scratch, True); b = (name + "b", lambda num: (num(R[0]), 1, 1), (128, 1, 1), names2 + scratch, True)
    return "\n".join(L), [a, b], loop.dynamic or row.dynamic

def emit_step(P, stored, g, unroll, name):
    b = make(P, stored, g); dims = P.arr[g[0]].dims; r = len(dims); L = []; w = L.append; decl, names = params(P, [b], [g])
    flat = "nv_i0"
    for k, d in enumerate(dims[1:], 1): flat = f"({flat}) * {csize(d)} + nv_i{k}"
    text = "\n".join("            " + l for l in b.lines[0]); one = text.replace(f"[{flat}]", "[nv_i]"); up = lambda v, s: -(-v // s)
    w(f"__global__ void {name}({decl}) {{")
    if r > 1 and "nv_i0" not in one and all(P.arr[n].dims == dims for n, _ in b.loads) and not any(f"nv_i{k}" in one for k in range(r)):
        total = " * ".join(f"(int64_t){csize(d)}" for d in dims); last, text, dims = "nv_i", one, None; w(f"    const int64_t nv_n = {total}, nv_b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * {unroll};"); end = "nv_n"
        full = list(P.arr[g[0]].dims)
        def work(num):
            n = 1
            for d in full: n *= num(d)
            return up(n, unroll), 1, 1
        bl = (128, 1, 1)
    else:
        for k in range(r-1):      # a loop, because the GPU allows at most 65535 blocks along y and z
            ax = "xyz"[r-1-k]; w(f"    for (int64_t nv_i{k} = (int64_t)blockIdx.{ax} * blockDim.{ax} + threadIdx.{ax}; nv_i{k} < {csize(dims[k])}; nv_i{k} += (int64_t)gridDim.{ax} * blockDim.{ax}) {{")
        last, end = f"nv_i{r-1}", csize(dims[-1]); w(f"    const int64_t nv_b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * {unroll};")
        def work(num, dims=tuple(dims)): s = [num(d) for d in reversed(dims)]; return (up(s[0], unroll), *s[1:], *[1]*(3-len(s)))
        bl = nova.BLOCKS[r][0]
    quick, cond = text, f"nv_b + {unroll} <= {end}"
    if r == 2 and dims:
        q = make(P, stored, g, None, dims); (a, z), (l, rt) = q.span; quick = "\n".join("            " + x for x in q.lines[0])
        cond = f"nv_i0 >= {-a} && nv_i0 + {z} < {csize(dims[0])} && nv_b >= {-l} && nv_b + {unroll+rt} <= {end}"
    w(f"    if ({cond}) {{\n        _Pragma(\"unroll\") for (int nv_u = 0; nv_u < {unroll}; nv_u++) {{ const int64_t {last} = nv_b + nv_u;\n{quick}\n        }}")
    w(f"    }} else for (int64_t {last} = nv_b; {last} < {end} && {last} < nv_b + {unroll}; {last}++) {{\n{text}\n    }}" + "}" * (r - 1 if dims else 0) + "\n}")
    return "\n".join(L), [(name, work, bl, names, False)], b.dynamic

SHARED_BLOCKS = 128      # the most blocks of 256 threads for a += step with runs (8 per multiprocessor on a 16-multiprocessor GPU); each thread then loops over its share of the positions
def flat_work(sizes, run):
    def work(num):
        n = 1
        for d in sizes: n *= num(d)
        return (max(1, min((n + run - 1)//run, SHARED_BLOCKS*256)), 1, 1)
    return work
def emit(P, cfg, wide=False):
    """Returns the kernels' code, the launches, and whether 32-bit indexes would be safe for ordinary sizes. None if this config doesn't fit the program."""
    plan = frozenset(cfg["plan"]); stored = set(P.outs) | plan; short = lambda c, dyn: c if wide or dyn else c.replace("int64_t", "int32_t")
    if P.scatter and (cfg.get("tile") or cfg.get("rows")): return None        # += / max= / min= steps run alone
    if cfg.get("tile"):
        r = emit_tile(P, plan, cfg["tile"], "nv_k0")
        return r and (short(r[0], r[2]), r[1], not r[2])
    if cfg.get("rows"):
        r = emit_rows(P, plan, cfg["rows"], "nv_k0")
        return r and (short(r[0], r[2]), r[1], not r[2])
    code, launches, narrow = [], [], True
    for i, g in enumerate(nova.groups(P, stored)):
        name = f"nv_k{i}"
        if g[0] in P.scatter:
            c, l = nova.scatter_cuda(P, stored, g, name, GpuBody, bool(cfg.get("shared")), cfg.get("run", 0)); code.append(c); narrow = False
            launches += [(n, flat_work(*ds[1:]) if ds[0] == "flat" else lambda num, ds=tuple(ds): tuple(map(num, ds)), bl, args, True) for n, ds, bl, args in l]; continue      # fixed blocks: extra threads along y would add twice
        m = nova.as_matmul(P, stored, g[0]) if len(g) == 1 else None
        if m and m[3] and cfg.get("mm") == "cublas": return None         # it can't add a row
        if m and cfg.get("mm") == "cublas":
            a, b, (n, k, c), _ = m; one = (1, 1, 1); launches.append(("cublas_" + P.arr[g[0]].elem, lambda num: one, one, [n, k, c, carr(P, a), carr(P, b), carr(P, g[0])], True)); continue
        if m:
            s = {**gpu_matmul.DEFAULT, **dict(cfg.get("mm") or {})}
            if gpu_matmul.shared_bytes(s, 8 if P.arr[g[0]].elem == "f64" else 4) > SHARED: return None
            a, b, (n, k, c), d = m; code.append(gpu_matmul.kernel(name, ELEMS[P.arr[g[0]].elem], plus=d is not None, **s))
            def work(num, s=s, n=n, c=c): return tuple(x*y for x, y in zip(gpu_matmul.grid(s, num(n), num(c)), gpu_matmul.block(s)))
            launches.append((name, work, gpu_matmul.block(s), [n, k, c, carr(P, a), carr(P, b), carr(P, g[0])] + [carr(P, d)]*(d is not None), True)); continue
        c, l, dyn = (cfg.get("cols") and emit_cols(P, stored, g, cfg["cols"], name)) or emit_step(P, stored, g, cfg.get("unroll", 4), name); code.append(short(c, dyn)); launches += l; narrow &= not dyn
    return "\n".join(code), launches, narrow

def plans(P):
    keep = nova.must_keep(P); T = [n for n in P.temps if n not in keep]
    if len(T) <= 5: return [keep | frozenset(c) for r in range(len(T)+1) for c in itertools.combinations(T, r)]
    return list({keep, frozenset(P.temps), nova.default_plan(P)})
def has_matmul(P, plan): return any(nova.as_matmul(P, set(P.outs) | set(plan), g[0]) for g in nova.groups(P, set(P.outs) | set(plan)) if len(g) == 1)
def has_cols(P, plan):
    stored = set(P.outs) | set(plan); return any(emit_cols(P, stored, g, COLS[0], "nv_k") for g in nova.groups(P, stored) if nova.long_loop(P, g[0]))
def default(P):
    plan = nova.default_plan(P)
    if has_cols(P, plan): return dict(plan=plan, unroll=2, cols=(128, 64))
    for c in (dict(plan=plan, rows=(32, 4, 4)), dict(plan=plan, tile=TILES[0])):
        try:
            if emit(P, c): return c
        except nova.TooBig: pass
    return dict(plan=plan, unroll=2)
def configs(P, cublas=False):
    """Every version the tuner may try. cublas: is cuBLAS available?"""
    out = []
    for p in plans(P):
        try: mats = has_matmul(P, p)
        except nova.TooBig: continue
        c = [dict(plan=p, unroll=u, mm=tuple(sorted(s.items()))) for u in (4,) for s in gpu_matmul.SETTINGS] + [dict(plan=p, unroll=4, mm="cublas")]*cublas if mats else [dict(plan=p, unroll=u) for u in (1, 2, 4)] + [dict(plan=p, tile=t) for t in TILES] + [dict(plan=p, rows=t) for t in ROWS] + ([dict(plan=p, unroll=4, cols=t) for t in COLS] if has_cols(P, p) else [])
        if P.scatter and not mats: c += [dict(plan=p, unroll=4, run=r, shared=sh) for r in (4, 8, 16) for sh in (0, 1)]
        for x in c:
            try:
                if emit(P, x): out.append(x)
            except nova.TooBig: pass
    return out
