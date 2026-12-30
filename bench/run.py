"""Run: python3 bench/run.py    Compares Nova with C, Rust and NumPy on this CPU."""
import ctypes, os, shutil, statistics, subprocess, sys, tempfile, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova
tmp = tempfile.mkdtemp(); here = os.path.join(ROOT, "bench"); libs = []
for i, fl in enumerate(([], ["-mprefer-vector-width=512"])):     # C gets the same compiler options as Nova, and the better of both
    subprocess.run(["gcc", *nova.CFLAGS, *fl, here+"/steps.c", "-o", f"{tmp}/c{i}.so", "-lm"], check=True); libs.append(ctypes.CDLL(f"{tmp}/c{i}.so"))
rs = []
if not shutil.which("rustc"): print("rustc was not found, so Rust is left out")
for i, fl in enumerate(([], ["-C", "target-feature=-prefer-256-bit"]) if shutil.which("rustc") else ()):
    subprocess.run(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", *fl, "--crate-type=cdylib", here+"/hand.rs", "-o", f"{tmp}/r{i}.so"], check=True, stderr=subprocess.DEVNULL); rs.append(ctypes.CDLL(f"{tmp}/r{i}.so"))
L, F, ptr = ctypes.c_long, ctypes.c_float, lambda a: ctypes.c_void_p(a.ctypes.data)
rng = np.random.default_rng(0); prog = nova.load(ROOT + "/examples/image.nova")
def compare(title, runs, out):
    """Take turns, so background noise hits everyone equally. Every result is checked against the first."""
    ref = None; best = {n: [] for n, _ in runs}
    for n, f in runs:
        out[:] = 0; f(); ref = out.copy() if ref is None else ref
        assert np.allclose(out, ref, atol=1e-3, rtol=1e-3), n + " gives a different result"
    for _ in range(25):
        for n, f in runs:
            f(); t = time.perf_counter(); f(); best[n].append(time.perf_counter()-t)
    med = {}
    for n, t in best.items(): k = n.split("#")[0]; med[k] = min(med.get(k, 9e9), statistics.median(t))
    base = med["Nova, tuned"]; print(f"\n{title}")
    for n, t in med.items(): print(f"  {n:34s}{t*1e3:9.2f} ms   {t/base:5.2f}x Nova's time")
for H, W in [(1080, 1920), (2160, 3840)]:
    img = rng.integers(0, 256, (3, H, W), dtype=np.uint8); T = [np.ones((3, H, W), "f4") for _ in range(4)]; o = np.zeros((3, H, W), "f4")
    a = (img, 1.3, .4, 2., o); nt = prog["prepare"].tune(*a); nd = prog["prepare"]; nk = prog["prepare"].set(nt.P.temps, band=0)
    def py(): np.multiply(np.sqrt(np.clip((img.astype("f4")/255 - .5)*1.3 + .5, 0, 1)) - .4, 2, out=o, casting="unsafe")
    runs = [("NumPy", py)]
    for i, l in enumerate(libs):
        runs += [(f"C, one loop per step#{i}", lambda l=l: l.prepare_steps(L(H), L(W), ptr(img), F(1.3), F(.4), F(2), *map(ptr, T), ptr(o))),
                 (f"C, merged by hand#{i}", lambda l=l: l.prepare_hand(L(H), L(W), ptr(img), F(1.3), F(.4), F(2), ptr(o)))]
    for i, l in enumerate(rs): runs.append((f"Rust, merged by hand#{i}", lambda l=l: l.rs_prepare(L(H), L(W), ptr(img), F(1.3), F(.4), F(2), ptr(o))))
    compare(f"Image preparation, {W}x{H}", runs + [("Nova, no merging", lambda: nk(*a)), ("Nova, not tuned", lambda: nd(*a)), ("Nova, tuned", lambda: nt(*a))], o)
    rgb = rng.random((3, H, W), dtype=np.float32); T = [np.ones((H, W), "f4") for _ in range(5)]; o = np.zeros((H, W), "f4")
    a = (rgb, o); nt = prog["edges"].tune(*a); nd = prog["edges"]; nk = prog["edges"].set(nt.P.temps, band=0); print(f"\n(tuned edge detection: keeps {sorted(nt.plan)}, {nt.band} rows at a time, {len(nt.tried)} versions tried)")
    runs = []
    for i, l in enumerate(libs):
        runs += [(f"C, one loop per step#{i}", lambda l=l: l.edges_steps(L(H), L(W), ptr(rgb), *map(ptr, T), ptr(o))),
                 (f"C, expert version#{i}", lambda l=l: l.edges_hand(L(H), L(W), ptr(rgb), ptr(T[0]), ptr(o)))]
    for i, l in enumerate(rs): runs.append((f"Rust, partly merged by hand#{i}", lambda l=l: l.rs_edges(L(H), L(W), ptr(rgb), ptr(T[0]), ptr(T[1]), ptr(o))))
    compare(f"Edge detection, {W}x{H}", runs + [("Nova, no merging", lambda: nk(*a)), ("Nova, not tuned", lambda: nd(*a)), ("Nova, tuned", lambda: nt(*a))], o)
