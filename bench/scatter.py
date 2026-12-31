"""Adding steps (+=, max=, min=) on the CPU: Nova against Numba, and against an older nova.py.
    git show v1.0.0:nova.py > /tmp/old/nova.py        (optional; with matmul_gen.py and gpu_kernels.py from the same version next to it)
    python3 bench/scatter.py [OUT.json] [--old /tmp/old]
Synthetic data, 8192 x 8192 cells and 20 million points, made here. Every tool has the same number of threads. The versions take turns, in a new
order each round, so that a busy moment hits all of them; the median of the rounds is kept. Each result is checked against NumPy first.
Numba's loops are the ones of bench/zonal.py, with one table per thread; "Numba, padded" keeps the tables 128 bytes apart, as Nova does."""
import importlib.util, json, os, random, subprocess, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N, ND, LO, WIDTH, B, POINTS, G = 8192, -9999.0, 0.0, 10.0, 500, 20_000_000, 1024
NAMES = {11: "11 zones, numbered 0 to 10", 101: "land-cover codes, 10 to 100"}
SRC = """kernel grid(x: Gpu[f32, N], y: Gpu[f32, N], z: Gpu[f32, N], n: mut Gpu[i32, H, W], hi: mut Gpu[f32, H, W]) {
    n[i32(floor(y[i])), i32(floor(x[i]))] += 1
    hi[i32(floor(y[i])), i32(floor(x[i]))] max= z[i]
}
pipeline points(x: Gpu[f32, N], y: Gpu[f32, N], z: Gpu[f32, N], n: mut Gpu[i32, H, W], hi: mut Gpu[f32, H, W]) { grid(x, y, z, n, hi) }"""

def load(folder, name):
    """nova.py from a folder, as a module of its own"""
    sys.path.insert(0, folder); [sys.modules.pop(m, None) for m in ("matmul_gen", "gpu_kernels", "gpu_matmul")]
    spec = importlib.util.spec_from_file_location(name, os.path.join(folder, "nova.py")); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); sys.path.pop(0); return m

def data():
    r = np.random.default_rng(0); y, x = np.ogrid[0:N, 0:N]
    v = (1500 + 1200*np.sin(x/700)*np.cos(y/500)).astype("f4") + r.random((N, N), "f4")*20; v[:200, :600] = ND
    codes = {11: np.arange(11), 101: np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100])}       # 101 places, with the 11 class codes of ESA WorldCover
    zones = {z: np.kron(c[r.integers(0, 11, (N//16, N//16))].astype("u1"), np.ones((16, 16), "u1")) for z, c in codes.items()}       # patches of 16 x 16 cells
    return v, zones, [(r.random(POINTS, "f4")*(G - 1)).astype("f4") for _ in range(2)] + [r.random(POINTS, "f4")]

def numba_loops(T):
    import numba as nb
    nb.set_num_threads(T)
    @nb.njit(parallel=True)
    def zonal(zone, v, nd, T, pad, n, s, lo, hi):
        H, W = v.shape; Z = n.shape[0]; tn = np.zeros((T, Z + pad), np.int64); ts = np.zeros((T, Z + pad)); tl = np.full((T, Z + 2*pad), np.inf, np.float32); th = np.full((T, Z + 2*pad), -np.inf, np.float32)
        for t in nb.prange(T):
            for y in range(t*H//T, (t + 1)*H//T):
                for x in range(W):
                    a = v[y, x]
                    if a != nd and a == a:
                        z = zone[y, x]; tn[t, z] += 1; ts[t, z] += a
                        if a < tl[t, z]: tl[t, z] = a
                        if a > th[t, z]: th[t, z] = a
        for z in range(Z): n[z] = tn[:, z].sum(); s[z] = ts[:, z].sum(); lo[z] = tl[:, z].min(); hi[z] = th[:, z].max()
    @nb.njit(parallel=True)
    def hist(v, lo, width, T, out):
        H, W = v.shape; B = out.shape[0]; t_ = np.zeros((T, B), np.int64)
        for t in nb.prange(T):
            for y in range(t*H//T, (t + 1)*H//T):
                for x in range(W):
                    b = np.floor((v[y, x] - lo)/width)
                    if b >= 0 and b < B: t_[t, int(b)] += 1
        for b in range(B): out[b] = t_[:, b].sum()
    return zonal, hist

def versions(mods, D, T):
    """{task: {tool: (run, results)}}"""
    v, zones, pts = D; f = np.float32; out = {}
    for z, zone in zones.items():
        k = NAMES[z]; out[k] = {}
        for lab, m in mods.items():
            o = (np.zeros(z, "i4"), np.zeros(z), np.zeros(z, "f4"), np.zeros(z, "f4")); p = m.load(ROOT + "/examples/zonal.nova")["zonal_stats"].set(None, T); out[k][lab] = (lambda p=p, zone=zone, o=o: p(zone, v, ND, *o), o)
    out["histogram, 500 bins"] = {}; out["20 million points to 2 rasters"] = {}
    for lab, m in mods.items():
        c = np.zeros(B, "i4"); p = m.load(ROOT + "/examples/zonal.nova")["histogram"].set(None, T); out["histogram, 500 bins"][lab] = (lambda p=p, c=c: p(v, LO, WIDTH, c), (c,))
        o = (np.zeros((G, G), "i4"), np.zeros((G, G), "f4")); p = m.Program(SRC)["points"].set(None, T); out["20 million points to 2 rasters"][lab] = (lambda p=p, o=o: p(*pts, *o), o)
    try: zonal, hist = numba_loops(T)
    except ImportError: print("Numba is not installed: only Nova is timed"); return out
    for z, zone in zones.items():
        for lab, pad in (("Numba", 0), ("Numba, padded", 16)):
            o = (np.zeros(z, "i8"), np.zeros(z), np.zeros(z, "f4"), np.zeros(z, "f4")); out[NAMES[z]][lab] = (lambda zone=zone, o=o, pad=pad: zonal(zone, v, f(ND), T, pad, *o), o)
    c = np.zeros(B, "i8"); out["histogram, 500 bins"]["Numba"] = (lambda: hist(v, f(LO), f(WIDTH), T, c), (c,))
    return out

def answers(D):
    v, zones, (x, y, z) = D; ok = (v != ND); a = {}
    for k, zone in zones.items():
        q = zone[ok]; w = v[ok]; o = np.argsort(q, kind="stable"); n = np.bincount(q, minlength=k); at = np.r_[0, np.cumsum(n)[:-1]]; w = w[o]; some = n > 0; r = []
        for f, d, e in ((np.add, "f8", 0), (np.minimum, "f4", np.inf), (np.maximum, "f4", -np.inf)): u = np.full(k, e, d); u[some] = f.reduceat(w.astype(d), at[some]); r.append(u)
        a[NAMES[k]] = (n, *r)
    b = np.floor((v - np.float32(LO))/np.float32(WIDTH)); b = b[(b >= 0) & (b < B)].astype("i4"); a["histogram, 500 bins"] = (np.bincount(b, minlength=B),)
    c = y.astype("i4")*G + x.astype("i4"); o = np.argsort(c, kind="stable"); n = np.bincount(c, minlength=G*G); m = np.full(G*G, -np.inf, "f4"); at = np.r_[0, np.cumsum(n)[:-1]]; some = n > 0
    m[some] = np.maximum.reduceat(z[o], at[some]); a["20 million points to 2 rasters"] = (n.reshape(G, G), m.reshape(G, G)); return a

if __name__ == "__main__":
    av = sys.argv[1:]; old = av[av.index("--old") + 1] if "--old" in av else None; out = av[0] if av and av[0] != "--old" else None
    mods = {"Nova": load(ROOT, "nova_now")} | ({"Nova, older": load(old, "nova_old")} if old else {}); D = data(); want = answers(D); cores = len(os.sched_getaffinity(0)); res = {}
    for T in sorted({1, cores//2, cores}):
        V = versions(mods, D, T); ms = {(k, t): [] for k in V for t in V[k]}
        for k in V:
            for t, (run, got) in V[k].items():
                run(); assert all(np.allclose(g, w, rtol=1e-9) if g.dtype == "f8" else (g == w).all() for g, w in zip(got, want[k])), (k, t, T)
        jobs = list(ms)
        for r in range(3 if T == 1 else 11):
            random.Random(r).shuffle(jobs)
            for k, t in jobs: a = time.perf_counter(); V[k][t][0](); ms[k, t].append((time.perf_counter() - a)*1e3)
        res[T] = {k: {t: [round(x, 3) for x in ms[k, t]] for t in V[k]} for k in V}
        print(f"\n{T} thread{'s' if T > 1 else ''}, median ms:")
        for k in V: print(f"  {k:32}" + "  ".join(f"{t} {np.median(ms[k, t]):.1f}" for t in V[k]), flush=True)
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    if out: json.dump({"about": {"cpu": cpu, "threads": cores, "gcc": subprocess.run(["gcc", "-dumpfullversion"], text=True, capture_output=True).stdout.strip(), "numpy": np.__version__, "load at the end": os.getloadavg()[0], "date": time.strftime("%Y-%m-%d")}, "ms": res}, open(out, "w"), indent=1); print("wrote", out)
