"""Generates Nova's matrix multiplication engine: packed, cache-blocked, vectorized C.

Method: the published GotoBLAS / BLIS loop structure. Nova writes the innermost kernels itself,
in several shapes, and the tuner picks the shape and block size by timing them on your machine."""

SHAPES = {16: (14, 2), 8: (6, 2), 4: (6, 2)}        # float lanes -> (rows, vectors) held in registers
WIDE = {16: (8, 3), 8: (4, 3), 4: (4, 3)}

def kernel(mr, nv, packed, mask, vl):
    """C += A*B for mr rows and nv vectors of columns, everything kept in registers.
    With mask, the last vector is incomplete: only its first columns are read and written."""
    R, V = range(mr), range(nv); L = []; w = L.append; name = f"nv_k{'p' if packed else 'u'}{'m' if mask else ''}{mr}_{nv}"
    w(f"static void {name}(int64_t kc, const T* restrict a, int64_t as, const T* restrict b, int64_t bs, T* restrict c, int64_t cs, int add, int64_t nr) {{")
    if mask: w(f"    const NV_M m = (NV_M)((1u << (nr - {(nv-1)*vl})) - 1);")
    w("    " + " ".join(f"V c{r}_{v} = {{0}};" for r in R for v in V))
    w("    %sfor (int64_t j = 0; j < %d; j += NV_LINE) { %s }" % ("" if packed else "if (bs == NR) ", nv*vl, " ".join(f"__builtin_prefetch(c + {r} * cs + j, 1);" for r in R)))
    if not packed: w("    " + " ".join(f"const T* restrict a{r} = a + {r} * as;" for r in R))
    load = lambda p, v: f"NV_LOAD(m, {p})" if mask and v == nv-1 else f"*(const U*)({p})"
    w("    for (int64_t k = 0; k < kc; k++) {")
    w("        " + " ".join(f"const V b{v} = {load(f'b + {v} * VL', v)};" for v in V))
    w("        " + " ".join(f"__builtin_prefetch(b + 8 * bs + {v} * VL);" for v in V))
    for r in R:
        w(f"        {{ const T x = {f'a[{r}]' if packed else f'a{r}[k]'}; " + " ".join(f"c{r}_{v} += x * b{v};" for v in V) + " }")
    w(f"        b += bs;{' a += MR;' if packed else ''}\n    }}")
    for add in (1, 0):
        w("    if (add) {" if add else "    } else {")
        for r in R:
            for v in V:
                p = f"c + {r} * cs + {v} * VL"; x = f"c{r}_{v}" + (f" + {load(p, v)}" if add else "")
                w(f"        NV_STORE(m, {p}, {x});" if mask and v == nv-1 else f"        *(U*)({p}) = {x};")
    w("    }\n}"); return "\n".join(L)

def engine(ty, wide=True, kc=512, pack=None, threads=0, mc=32, split=1.5e6):
    """pack: 0 = copy nothing, 1 = copy the second matrix, 2 = copy both, None = decide by size.
    C source for: void nv_matmul(N, K, M, a, b, out) with row-major arrays."""
    f = ty == "f32"; out = [f"#define T {'float' if f else 'double'}", "#include <string.h>\n#include <sys/mman.h>"]
    for i, (lanes, test) in enumerate(((16, "defined(__AVX512F__)"), (8, "defined(__AVX2__) && defined(__FMA__)"), (4, None))):
        mr, nv = (WIDE if wide else SHAPES)[lanes]; vl = lanes if f else lanes // 2
        out.append(("#if " if i == 0 else "#elif ") + test if test else "#else")
        out.append(f"#define MR {mr}\n#define NV {nv}\n#define VL {vl}\n#define NR (NV * VL)\ntypedef T V __attribute__((vector_size({lanes*4})));\ntypedef T U __attribute__((vector_size({lanes*4}), aligned(sizeof(T)), may_alias));")
        out.append("typedef void (*nv_kfn)(int64_t, const T* restrict, int64_t, const T* restrict, int64_t, T* restrict, int64_t, int, int64_t);")
        out.append("#define NV_LINE %d" % (16 if f else 8)); mask = lanes == 16
        if mask:
            x, y = ("ps", "__mmask16") if f else ("pd", "__mmask8"); out.append(f"#include <immintrin.h>\n#define NV_MASKED 1\ntypedef {y} NV_M;\n#define NV_LOAD(m, p) ((V)_mm512_maskz_loadu_{x}(m, p))\n#define NV_STORE(m, p, v) _mm512_mask_storeu_{x}(p, m, v)")
        else: out.append("#define NV_MASKED 0")
        for p in (1, 0):
            for m in ((0, 1) if mask else (0,)):
                pre = f"nv_k{'p' if p else 'u'}{'m' if m else ''}"
                for r in range(1, mr+1): out += [kernel(r, v, p, m, vl) for v in range(1, nv+1)]
                out.append(f"static const nv_kfn nv_t{'p' if p else 'u'}{'m' if m else ''}[MR + 1][NV + 1] = {{{{0}}, " + ", ".join("{0, " + ", ".join(f"{pre}{r}_{v}" for v in range(1, nv+1)) + "}" for r in range(1, mr+1)) + "};")
        if not mask: out.append("#define nv_tpm nv_tp\n#define nv_tum nv_tu")
    out.append("#endif")
    out.append(f"#define KC {kc}\n#define NV_DIRECT {'(K * M <= 270000)' if pack is None else int(pack == 0)}\n#define NV_COPY_A {int(pack == 2)}\n#define NV_MC {mc}\n#define NV_SPLIT {split}\n#define NV_THREADS {threads or 'omp_get_max_threads()'}")
    out.append(r"""#define MC (MR * NV_MC)
#define NC (NR * 96)
static inline int64_t nv_min(int64_t a, int64_t b) { return a < b ? a : b; }
// One reusable work buffer. A second caller at the same moment simply gets its own.
typedef struct { size_t size; } nv_head;
static void* nv_pool = NULL;
static void* nv_take(size_t n) {
    n += 4096; void* p = __atomic_exchange_n(&nv_pool, NULL, __ATOMIC_ACQ_REL);
    if (p && ((nv_head*)p)->size >= n) return p;
    free(p); p = NULL; n = (n + (1 << 21) - 1) & ~(size_t)((1 << 21) - 1);
    if (posix_memalign(&p, 1 << 21, n)) return NULL;
    madvise(p, n, MADV_HUGEPAGE); ((nv_head*)p)->size = n; return p;
}
static void nv_give(void* p) { free(__atomic_exchange_n(&nv_pool, p, __ATOMIC_ACQ_REL)); }
static void __attribute__((destructor)) nv_drop(void) { nv_give(NULL); }

static void nv_pack_b(int64_t kc, int64_t nr, const T* restrict b, int64_t M, T* restrict p) {
    if (nr == NR) for (int64_t k = 0; k < kc; k++) for (int v = 0; v < NV; v++) *(U*)(p + k*NR + v*VL) = *(const U*)(b + k*M + v*VL);
    else for (int64_t k = 0; k < kc; k++) for (int64_t j = 0; j < NR; j++) p[k*NR + j] = j < nr ? b[k*M + j] : 0;
}
static void nv_pack_a(int64_t mc, int64_t kc, const T* restrict a, int64_t K, T* restrict p) {
    for (int64_t i = 0; i < mc; i += MR) { const int64_t mr = nv_min(MR, mc - i);
        for (int64_t k0 = 0; k0 < kc; k0 += 16) for (int64_t r = 0; r < mr; r++) { const T* s = a + (i + r)*K;
            for (int64_t k = k0; k < nv_min(k0 + 16, kc); k++) p[i*kc + k*MR + r] = s[k]; } }
}
// Splits n into even parts no larger than `step`, so there is never a tiny, slow leftover.
static inline int64_t nv_parts(int64_t n, int64_t step) { return (n + step - 1) / step; }
static inline int64_t nv_col(int64_t j, int64_t parts, int64_t M) { return nv_min(M, j * ((M + VL - 1) / VL) / parts * VL); }
static inline void nv_tile(const nv_kfn t[MR + 1][NV + 1], const nv_kfn tm[MR + 1][NV + 1], int64_t mr, int64_t nr, int64_t kc, const T* a, int64_t as, const T* b, int64_t bs, T* c, int64_t cs, int add) {
    if (nr % VL == 0) { t[mr][nr / VL](kc, a, as, b, bs, c, cs, add, nr); return; }
    const int nv = (int)((nr + VL - 1) / VL);
    if (NV_MASKED) { tm[mr][nv](kc, a, as, b, bs, c, cs, add, nr); return; }
    T tmp[MR * NR] __attribute__((aligned(64)));
    t[mr][nv](kc, a, as, b, bs, tmp, NR, 0, nr);
    for (int64_t r = 0; r < mr; r++) for (int64_t j = 0; j < nr; j++) c[r*cs + j] = add ? c[r*cs + j] + tmp[r*NR + j] : tmp[r*NR + j];
}
static __attribute__((noinline)) void nv_direct(int64_t N, int64_t K, int64_t M, const T* restrict a, const T* restrict b, T* restrict c) {
    // small: use the arrays where they are
    T last[NV_MASKED ? 1 : KC * NR] __attribute__((aligned(64)));
    const int64_t cp = nv_parts(M, NR), rp = nv_parts(N, MR);
    for (int64_t p = 0; p < K; p += KC) { const int64_t kc = nv_min(KC, K - p);
        for (int64_t jj = 0; jj < cp; jj++) { const int64_t j = nv_col(jj, cp, M), nr = nv_col(jj + 1, cp, M) - j; const T* q = b + p*M + j; int64_t qs = M;
            if (!NV_MASKED && nr % VL) { nv_pack_b(kc, nr, q, M, last); q = last; qs = NR; }
            for (int64_t ii = 0; ii < rp; ii++) { const int64_t i = ii * N / rp;
                nv_tile(nv_tu, nv_tum, (ii + 1) * N / rp - i, nr, kc, a + i*K + p, K, q, qs, c + i*M + j, M, p > 0); } } }
}
static int nv_matmul(int64_t N, int64_t K, int64_t M, const T* restrict a, const T* restrict b, T* restrict c) {
    const double work = (double)N * (double)K * (double)M;
    int nt = work > NV_SPLIT ? NV_THREADS : 1;
    if (NV_DIRECT) {
        const int64_t rp = nv_parts(N, MR); if (nt > rp) nt = (int)rp;
        if (nt < 2) { nv_direct(N, K, M, a, b, c); return 0; }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int t = 0; t < nt; t++) { const int64_t i = nv_min(N, t * rp / nt * MR), e = nv_min(N, (t + 1) * rp / nt * MR); nv_direct(e - i, K, M, a + i*K, b, c + i*M); }
        return 0;
    }
    const int64_t kcm = nv_min(KC, K), ncm = nv_min(NC, nv_parts(M, NR) * NR);
    if (nt > nv_parts(N, MR)) nt = (int)nv_parts(N, MR);
    const int64_t bl = nv_parts(nv_parts(N, MC), nt) * nt, mcm = (N / bl + 2 + MR - 1) / MR * MR + MR;    // same number of row blocks per thread
    const size_t bsz = (size_t)(kcm * ncm + 1024), asz = NV_COPY_A ? (size_t)(mcm * kcm + 1024) : 0;
    char* mem = nv_take((bsz + asz * (size_t)nt) * sizeof(T)); if (!mem) return 4;
    T* restrict pb = (T*)(mem + 4096);
    #pragma omp parallel num_threads(nt) if (nt > 1)
    { T* restrict pa = pb + bsz + asz * (size_t)omp_get_thread_num();
      for (int64_t jc = 0; jc < M; jc += NC) { const int64_t nc = nv_min(NC, M - jc), cp = nv_parts(nc, NR);
        for (int64_t p = 0; p < K; p += KC) { const int64_t kc = nv_min(KC, K - p);
            #pragma omp for schedule(static)
            for (int64_t jj = 0; jj < cp; jj++) { const int64_t j = nv_col(jj, cp, nc); nv_pack_b(kc, nv_col(jj + 1, cp, nc) - j, b + p*M + jc + j, M, pb + jj*NR*kc); }
            #pragma omp for schedule(dynamic)
            for (int64_t ib = 0; ib < bl; ib++) { const int64_t i = ib * N / bl, mc = (ib + 1) * N / bl - i, rp = nv_parts(mc, MR);
                for (int64_t ii = 0; ii < rp; ii++) { const int64_t ir = ii * mc / rp; if (NV_COPY_A) nv_pack_a((ii + 1) * mc / rp - ir, kc, a + (i + ir)*K + p, K, pa + ii*MR*kc); }
                for (int64_t jj = 0; jj < cp; jj++) { const int64_t j = nv_col(jj, cp, nc), nr = nv_col(jj + 1, cp, nc) - j;
                    for (int64_t ii = 0; ii < rp; ii++) { const int64_t ir = ii * mc / rp;
                        const T* q = pb + jj*NR*kc; T* o = c + (i + ir)*M + jc + j;
                        if (NV_COPY_A) nv_tile(nv_tp, nv_tpm, (ii + 1) * mc / rp - ir, nr, kc, pa + ii*MR*kc, 0, q, NR, o, M, p > 0);
                        else nv_tile(nv_tu, nv_tum, (ii + 1) * mc / rp - ir, nr, kc, a + (i + ir)*K + p, K, q, NR, o, M, p > 0); } } } } } }
    nv_give(mem); return 0;
}
#undef T
#undef V
#undef U
""")
    return "\n".join(out)
