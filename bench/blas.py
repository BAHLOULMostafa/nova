"""Run: python3 bench/blas.py    Matrix multiplication: Nova against OpenBLAS at its best settings.
Both engines are timed from C (blas_c.c). OpenBLAS picks its own code for this CPU, and gets its better result of 1 thread or all threads."""
import ctypes, glob, json, os, subprocess, sys, tempfile, time
cpus = len(os.sched_getaffinity(0)); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
SHAPES = [(n, n, n) for n in (8, 16, 32, 64, 100, 128, 200, 256, 384, 512, 768, 1024, 2048, 3000)] + [(1000, 64, 1000), (64, 1000, 64), (2000, 200, 100)]
ENGINES = ["OpenBLAS, 1 thread", "OpenBLAS, all", "Nova", "Nova, tuned"]; ROUNDS = 5

def worker(which, tmp):
    """One engine alone in its own process, so waiting threads of one engine can't slow down the other."""
    import numpy as np, nova
    L = ctypes.c_int64; ptr = lambda a: ctypes.c_void_p(a.ctypes.data); rng = np.random.default_rng(0); H = ctypes.CDLL(tmp + "/h.so"); out = []
    ob = ctypes.CDLL(glob.glob(os.path.dirname(np.__file__)+"/../numpy.libs/*openblas*")[0]); blas = ctypes.cast(ob.scipy_cblas_sgemm64_, ctypes.c_void_p)
    if which == -1:
        for f in (ob.scipy_openblas_get_config64_, ob.scipy_openblas_get_corename64_): f.restype = ctypes.c_char_p
        return print(ob.scipy_openblas_get_config64_().decode(), "| using:", ob.scipy_openblas_get_corename64_().decode(), "| CPUs:", cpus)
    memo = tmp + "/tuned.json"; tuned = json.load(open(memo)) if os.path.exists(memo) else {}
    for n, k, m in SHAPES:
        a, b = rng.random((n, k), "f4"), rng.random((k, m), "f4"); o = np.zeros((n, m), "f4"); f = None; w = n*k*m; key = f"{n},{k},{m}"
        if which >= 2:
            c = nova.load(ROOT + "/examples/image.nova")["matmul"]
            if which == 3:
                if key not in tuned: c.tune(a, b, o, reps=3 if w > 1e8 else 30); tuned[key] = [c.threads, list(c.flags), c.mm]
                c.set(threads=tuned[key][0], flags=tuned[key][1], mm=[tuple(x) for x in tuned[key][2]])
            f = ctypes.cast(c.f, ctypes.c_void_p)
        s = ctypes.c_double(); o[:] = 0
        H.one(int(which >= 2), f, blas, L(n), L(k), L(m), ptr(a), ptr(b), ptr(o), max(1, int(1e7/w)), 25 if w < 1e9 else 7, ctypes.byref(s))
        ob.scipy_openblas_set_num_threads64_(1); assert np.allclose(o, a.astype("f8") @ b, rtol=1e-4); ob.scipy_openblas_set_num_threads64_(cpus if which == 1 else 1)
        out.append(2*w/s.value/1e9)
    if which == 3: json.dump(tuned, open(memo, "w"))
    print(json.dumps(out))

if len(sys.argv) > 2: worker(int(sys.argv[1]), sys.argv[2]); sys.exit()
tmp = tempfile.mkdtemp(); subprocess.run(["gcc", "-O2", "-shared", "-fPIC", ROOT+"/bench/blas_c.c", "-o", tmp+"/h.so"], check=True)
def run(i):     # without settings that could slow OpenBLAS down
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENBLAS_", "OMP_", "GOTO_"))}; env["OPENBLAS_NUM_THREADS"] = str(cpus if i == 1 else 1)
    return subprocess.run([sys.executable, os.path.abspath(__file__), str(i), tmp], env=env, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
print(run(-1)); run(3); res = [[json.loads(run(i)) for i in range(4)] for _ in range(ROUNDS)]
print(f"\nBillion operations per second (higher is better), median of {ROUNDS} rounds, lowest-highest in brackets\n{'rows x inner x columns':>23}" + "".join(f"{e:>22}" for e in ENGINES) + "   tuned / best OpenBLAS")
for j, (n, k, m) in enumerate(SHAPES):
    v = [sorted(r[i][j] for r in res) for i in range(4)]; md = [x[ROUNDS//2] for x in v]
    print(f"{f'{n} x {k} x {m}':>23}" + "".join(f"{f'{x[ROUNDS//2]:.0f} ({x[0]:.0f}-{x[-1]:.0f})':>22}" for x in v) + f"{md[3]/max(md[:2]):>10.2f}x")
