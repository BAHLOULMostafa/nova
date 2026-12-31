"""Run: python3 bench/gpus.py [task names] [rounds=3] [save=NAME] [other=FILE]    The same Nova programs on different NVIDIA GPUs.
Nova against CuPy, hand-written CUDA (bench/hand.cu, bench/terrain.py) and cuBLAS, and one more question: are the settings that
tune() finds on one GPU also good on another one? One script for a laptop and for a rented GPU: see "Several GPUs" in bench/README.md.

Tasks: prepare, edges (3840 x 2160 images), terrain (smoothing, slope, hillshade), maps (aspect, TRI, TPI, roughness; both 8192 x 8192 cells),
points (20 million points to four rasters) and matmul (4096 x 4096).

Nova is tuned first. Then the tools take turns for several rounds, each alone in its own process. Every version's result is checked against NumPy
before it is timed, and only the fastest version of the hand-written CUDA counts. A time is one call from Python until the GPU is done, with the arrays
already on the GPU: copies, compiling and tuning are not included. Nova never uses cuBLAS here.
save=NAME writes paper/results/gpus-NAME.json. other=FILE also runs Nova with the settings saved in that file, from another GPU.
Needs NumPy, clang, and CuPy with its CUDA libraries: pip install "cupy-cuda13x[ctk]" (cupy-cuda12x for an older driver). GPUS_QUICK=1: small sizes."""
import ast, json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench"]
from others import WORK, clock
import others, terrain, geo
QUICK = bool(os.environ.get("GPUS_QUICK")); SIDE, IMAGE, POINTS, GRID, MAT = (600, (270, 480), 200_000, 256, 512) if QUICK else (8192, (2160, 3840), 20_000_000, 2048, 4096)
TASKS = ["prepare", "edges", "terrain", "maps", "points", "matmul"]; ENGINES = ["nova", "cupy", "hand"]; ND = -9999.
SIZES = dict(prepare=f"{IMAGE[1]} x {IMAGE[0]}", edges=f"{IMAGE[1]} x {IMAGE[0]}", terrain=f"{SIDE} x {SIDE}", maps=f"{SIDE} x {SIDE}", points=f"{POINTS:,} points, {GRID} x {GRID} cells", matmul=f"{MAT} x {MAT}")
PROGRAMS = dict(prepare=("image", "prepare"), edges=("image", "edges"), terrain=("terrain", "terrain"), maps=("geo", "all_maps"), points=("lidar", "stats"), matmul=("image", "matmul"))

# ---------------- data and 64-bit answers, made once and kept in files
def files(task): return [f"{WORK}/gpus_{task}_{'quick' if QUICK else 'full'}_{x}.npz" for x in ("data", "want")]
def make(task):
    import numpy as np
    if task in ("prepare", "edges", "matmul"): D, want, _ = others.data(task, MAT if task == "matmul" else IMAGE); want = [want]
    elif task == "terrain": z = terrain.hills((SIDE, SIDE)); D, want = (z,), list(terrain.answer(z))
    elif task == "maps":
        z = terrain.hills((SIDE, SIDE)); z[100:140, 100:140] = 800; e = np.ones((SIDE, SIDE), "u2"); a = geo.terrain_answers(z, e, e); D, want = (z,), [a[k] for k in ("aspect", "tri", "tpi", "roughness")]
    else:
        r = np.random.default_rng(7); p = np.empty((POINTS, 3), "f4"); p[:, 0] = r.random(POINTS)*GRID; p[:, 1] = -r.random(POINTS)*GRID; p[:, 2] = 200 + 50*np.sin(p[:, 0]/90) + r.random(POINTS)*30
        # airborne scanners write points strip by strip, so neighbours in the file are neighbours on the ground
        p = p[np.lexsort((p[:, 0], np.floor(-p[:, 1]/4)))]; k = cells(np, p); z = p[:, 2]; n = np.bincount(k, minlength=GRID*GRID + 1)[:-1]; s = np.bincount(k, z.astype("f8"), minlength=GRID*GRID + 1)[:-1]
        hi = np.full(GRID*GRID + 1, -np.inf, "f4"); np.maximum.at(hi, k, z); lo = np.full(GRID*GRID + 1, np.inf, "f4"); np.minimum.at(lo, k, z); some = n > 0
        D, want = (p,), [a.reshape(GRID, GRID) for a in (np.where(some, lo[:-1], ND), np.where(some, hi[:-1], ND), np.where(some, s/np.maximum(n, 1), ND), n)]
    f, g = files(task); np.savez(g, *want); np.savez(f, *D)
def load(f):
    import numpy as np
    with np.load(f) as d: return [d[k] for k in d.files]
def cells(xp, p):        # as in bench/lidar.py; one extra place for points outside the grid
    r, c = xp.floor(-p[:, 1]).astype("i8"), xp.floor(p[:, 0]).astype("i8"); return xp.where((r >= 0) & (r < GRID) & (c >= 0) & (c < GRID), r*GRID + c, GRID*GRID)
TOL = dict(prepare=2e-5, edges=2e-5, terrain=.02, maps=.01, points=2e-3, matmul=2e-6*MAT)
def error(task, got, want):
    """the largest difference from the 64-bit answer"""
    import numpy as np
    if task == "maps": return geo.terrain_ok("all four", got, dict(zip(("aspect", "tri", "tpi", "roughness"), want)))
    return max(float(np.abs(np.asarray(g, "f8") - w).max()) for g, w in zip(got, want, strict=True))

# ---------------- timing
def timed(run):
    """The median of at least 15 calls and 0.6 seconds, after 0.3 seconds of calls that wake the GPU up."""
    end = time.perf_counter() + .3; run()
    while time.perf_counter() < end: run()
    t = []; end = time.perf_counter() + .6
    while len(t) < 15 or time.perf_counter() < end: t.append(clock(run))
    return statistics.median(t)*1e3
def say(**k): print(json.dumps(k), flush=True)
def check(task, who, get, want):
    d = error(task, get(), want); assert d <= TOL[task], f"{who} gives a wrong {task}: off by {d}"

# ---------------- Nova
def arguments(task, D):
    """the pipeline's arguments, and its outputs"""
    import numpy as np
    if task == "prepare": o = [np.zeros(D[0].shape, "f4")]; return (D[0], 1.3, .4, 2., *o), o
    if task == "edges": o = [np.zeros(D[0].shape[1:], "f4")]; return (D[0], *o), o
    if task == "matmul": o = [np.zeros(D[0].shape, "f4")]; return (*D, *o), o
    if task == "points": o = [np.zeros((GRID, GRID), "f4") for _ in range(4)]; return (D[0], 0., 0., 1., ND, *o), o
    o = [np.zeros(D[0].shape, "f4") for _ in range(2 if task == "terrain" else 4)]; return (D[0], *((terrain.CELL, *terrain.SUN) if task == "terrain" else ()), *o), o
def pack(config, block): return repr(({**config, "plan": sorted(config["plan"])}, block))
def unpack(s): c, b = ast.literal_eval(s); return {**c, "plan": frozenset(c["plan"])}, b
def pipeline(gpu, task, config=None):
    import nova, nova_gpu
    f, n = PROGRAMS[task]; return nova_gpu.GpuPipeline(gpu, nova.load(f"{ROOT}/examples/{f}.nova")[n].P, config=config)
def tune(tasks):
    import nova_gpu
    gpu = nova_gpu.Gpu(cublas=False)
    for task in tasks:
        a, _ = arguments(task, load(files(task)[0])); p = pipeline(gpu, task); t = time.perf_counter(); p.tune(*a); say(task=task, settings=pack(p.config, p.block), tried=p.tried, seconds=round(time.perf_counter() - t, 1)); p.close()
def nova(tasks, settings):
    """settings: {name of the version: {task: settings}}"""
    import nova_gpu
    gpu = nova_gpu.Gpu(cublas=False)
    for task in tasks:
        D, want = map(load, files(task)); a, o = arguments(task, D)
        for who in ("Nova, not tuned", *settings):
            if who != "Nova, not tuned" and task not in settings[who]: continue
            config, block = (None, None) if who == "Nova, not tuned" else unpack(settings[who][task]); p = pipeline(gpu, task, config)
            if block and not p.fits(block): say(task=task, who=who, failed="this block is too large for this GPU"); p.close(); continue
            p.block = block or p.block
            with p.bind(*a) as b:
                for x in o: x[...] = 7
                b.upload(); b.run(); b.download(); check(task, who, lambda: o, want); say(task=task, who=who, ms=timed(b.run))
            p.close()

# ---------------- CuPy, and cuBLAS through it
def cupy(tasks, _):
    import numpy as np, cupy as cp, cupyx, cupyx.scipy.ndimage as nd
    f = np.float32; wait = cp.cuda.Device().synchronize
    for task in tasks:
        D, want = map(load, files(task)); G = [cp.asarray(a) for a in D]; keep = {}; g = G[0]; who = "cuBLAS" if task == "matmul" else "CuPy"
        if task == "prepare":
            def prepare_all(a): return (cp.sqrt(cp.minimum(cp.maximum((a.astype("f4")/f(255) - f(.5))*f(1.3) + f(.5), f(0)), f(1))) - f(.4))*f(2)
            fused = cp.fuse(prepare_all); fns = {"fused": lambda: [fused(g)]}
        elif task == "edges":
            t = cp.full(5, .2, "f4")
            def gray(a, b, c): return f(.299)*a + f(.587)*b + f(.114)*c
            def strength(l, r, u, d): return cp.sqrt((r - l)**2 + (d - u)**2)
            gray, strength = cp.fuse(gray), cp.fuse(strength)
            def edges():
                b = nd.correlate1d(nd.correlate1d(gray(*g), t, 1, mode="nearest"), t, 0, mode="nearest"); p = cp.pad(b, 1, mode="edge"); return [strength(p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1])]
            fns = {"correlate1d, first and last steps fused": edges}
        elif task == "terrain": continue          # bench/terrain.py's own CuPy versions are used, in terrain_task below
        elif task == "maps": e = cp.ones((1, 1), "u2"); m = geo.terrain_numpy(g, e, e, cp); fns = {"array expressions": lambda: [m[k]() for k in ("aspect", "tri", "tpi", "roughness")]}
        elif task == "points":
            def points():
                N = GRID*GRID; k = cells(cp, g); z = g[:, 2]; n = cp.bincount(k, minlength=N + 1)[:N]; s = cp.bincount(k, z.astype("f8"), minlength=N + 1)[:N]
                hi = cp.full(N + 1, -cp.inf, "f4"); cupyx.scatter_max(hi, k, z); lo = cp.full(N + 1, cp.inf, "f4"); cupyx.scatter_min(lo, k, z); some = n > 0
                return [a.reshape(GRID, GRID) for a in (cp.where(some, lo[:N], f(ND)), cp.where(some, hi[:N], f(ND)), cp.where(some, s/cp.maximum(n, 1), ND).astype("f4"), n.astype("f4"))]
            fns = {"bincount, scatter_min, scatter_max": points}
        else: out = cp.empty(g.shape, "f4"); fns = {"matmul": lambda: [cp.matmul(G[0], G[1], out=out)]}
        for how, fn in fns.items():
            def run(fn=fn): keep["r"] = fn(); wait()
            run(); check(task, who, lambda: [cp.asnumpy(x) for x in keep["r"]], want); say(task=task, who=who, how=how, ms=timed(run))
        keep.clear(); del G, g, fns; cp.get_default_memory_pool().free_all_blocks()
    if "terrain" in tasks: terrain_task("CuPy")
def terrain_task(who):
    """bench/terrain.py has several CuPy and several hand-written versions of this task: check all, and report the fastest"""
    import numpy as np
    D, want = map(load, files("terrain")); g = terrain.cupy_("gpu", D[0]); next(g)
    for versions in g:
        for name, runs in versions.items():
            if (name == "CuPy") == (who == "CuPy"): best("terrain", who, runs, want)
def best(task, who, versions, want):
    """versions: name -> (run and wait, get the result). Check and try all, then time the two quickest."""
    quick = {}
    for n, (run, get) in versions.items(): run(); check(task, f"{who}, {n}", get, want); quick[n] = min(clock(run) for _ in range(5))
    ms = {n: timed(versions[n][0]) for n in sorted(quick, key=quick.get)[:2]}; n = min(ms, key=ms.get); say(task=task, who=who, how=n, ms=ms[n], tried=len(versions))

# ---------------- hand-written CUDA, compiled by NVIDIA's compiler (nvrtc, through CuPy)
def hand(tasks, _):
    """The image kernels take less than 0.1 ms on a fast GPU, so they are started like Nova's: with their arguments prepared before the clock starts."""
    import ctypes, cupy as cp, nova_gpu
    gpu = nova_gpu.Gpu(cublas=False); i, f, u = ctypes.c_int, ctypes.c_float, lambda a: nova_gpu.U64(a.data.ptr)
    def launch(steps):          # steps: (kernel, threads, block, arguments)
        starts = [gpu.prepare(ctypes.c_void_p(k.kernel.ptr), work, bl, a) for k, work, bl, a in steps]
        def run():
            for start in starts: start()
            gpu.sync()
        return run
    code = "typedef unsigned char uint8_t;\n" + "\n".join(l for l in open(ROOT + "/bench/hand.cu").read().splitlines() if not l.startswith("#include")); m = cp.RawModule(code=code, options=("-use_fast_math",)); K = m.get_function
    for task in tasks:
        if task not in ("prepare", "edges"): continue
        D, want = map(load, files(task)); g = cp.asarray(D[0]); H, W = g.shape[1:]; o = cp.empty(want[0].shape, "f4"); R = {}; get = lambda: [cp.asnumpy(o)]
        if task == "prepare":
            for b in (64, 128, 256, 512): R[f"block {b}"] = launch([(K("h_prepare"), (g.size, 1, 1), (b, 1, 1), [i(g.size), u(g), f(1.3), f(.4), f(2), u(o)])]), get
        else:
            t = [cp.empty((H, W), "f4") for _ in range(3)]
            for names in (["h_gray", "h_blur_x", "h_blur_y", "h_grad"], ["h_gray", "h_blur_x", "h_blur_y_grad"], ["h_gray_blur_x", "h_blur_y_grad"]):
                fs = [K(n) for n in names]; chain = [g, *t[:len(fs) - 1], o]
                for bl in ((32, 8), (128, 2), (64, 4), (16, 16), (256, 1), (32, 32), (8, 8)):
                    R[f"{len(fs)} steps, block {bl[0]}x{bl[1]}"] = launch([(fn, (W, H, 1), (*bl, 1), [i(H), i(W), u(chain[q]), u(chain[q + 1])]) for q, fn in enumerate(fs)]), get
        best(task, "CUDA by hand", R, want); del g, o, R; cp.get_default_memory_pool().free_all_blocks()
    if "terrain" in tasks: terrain_task("CUDA by hand")

# ---------------- the whole run
def about():
    import nova_gpu, numpy as np, cupy as cp, ctypes
    g = nova_gpu.Gpu(cublas=False); v = ctypes.c_int(); g.call("cuDriverGetVersion", ctypes.byref(v)); total = ctypes.c_size_t(); g.call("cuDeviceTotalMem_v2", ctypes.byref(total), ctypes.c_int(0))
    clang = subprocess.run(["clang++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    try: driver = open("/proc/driver/nvidia/version").read().split("  ")[1].split()[0]
    except (OSError, IndexError): driver = "?"
    if not driver[:1].isdigit(): driver = next((w for w in open("/proc/driver/nvidia/version").read().split() if w.count(".") in (1, 2) and w[0].isdigit()), "?")
    b = cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle())
    say(gpu=g.name, arch=g.arch, memory_gb=round(total.value/2**30, 1), driver=driver, cuda=f"{v.value//1000}.{v.value%1000//10}", clang=clang, cupy=cp.__version__, cublas=f"{b//10000}.{b//100%100}.{b%100}", numpy=np.__version__, python=sys.version.split()[0], date=time.strftime("%Y-%m-%d"))
def worker(*a):
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", *a], capture_output=True, text=True); r = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode: print(f"  {a[0]} failed: {(p.stderr.strip().splitlines() or ['?'])[-1][:400]}", flush=True)
    return r, p.returncode
def main():
    start = time.perf_counter(); opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); tasks = [t for t in TASKS if t in sys.argv[1:]] or TASKS; rounds = int(opt.get("rounds", 3)); note = lambda s: print(f"[{time.perf_counter() - start:6.0f} s] {s}", flush=True)
    r, bad = worker("about", "", ""); assert not bad, "CuPy, clang or the GPU does not work"; env = r[0]; print(", ".join(f"{k} {v}" for k, v in env.items()))
    if "other" in opt: old = json.load(open(opt["other"])); assert old["sizes"] == SIZES, "the other file has different sizes"
    for t in tasks:
        if not all(map(os.path.exists, files(t))): make(t)
    note("data and answers are ready"); r, bad = worker("tune", ",".join(tasks), ""); assert not bad, "tuning failed"
    tuned = {x["task"]: x for x in r}; note(f"tuned: {sum(x['tried'] for x in r)} versions in {sum(x['seconds'] for x in r):.0f} s, with compiling")
    sets = {"Nova, tuned": {t: x["settings"] for t, x in tuned.items()}}
    if "other" in opt: sets[f"Nova, tuned on {old['about']['gpu']}"] = {t: x["settings"] for t, x in old["tuned"].items() if t in tasks}
    got = {t: {} for t in tasks}; how = {}; failed = []
    for n in range(rounds):
        for e in ENGINES[::-1 if n % 2 else 1]:
            r, bad = worker(e, ",".join(tasks), json.dumps(sets)); failed += [e]*bool(bad)
            for x in r:
                if "ms" in x: got[x["task"]].setdefault(x["who"], []).append(round(x["ms"], 4)); how[x["task"] + ", " + x["who"]] = x.get("how")
                else: failed.append(x)
        note(f"round {n + 1} of {rounds}")
    for t in tasks:
        print(f"\n{t}, {SIZES[t]}"); v = {w: statistics.median(m) for w, m in got[t].items()}
        for w, m in sorted(v.items(), key=lambda x: x[1]): print(f"  {w:34s}{m:10.3f} ms {m/min(v.values()):7.2f}x the best   (rounds {', '.join('%.3f' % x for x in got[t][w])}){'   ' + how[t + ', ' + w] if how[t + ', ' + w] else ''}")
    if failed: print("\nfailed:", failed)
    if "save" in opt:
        f = f"{ROOT}/paper/results/gpus-{opt['save']}.json"
        with open(f, "w") as h: json.dump(dict(about=env, sizes=SIZES, rounds=rounds, ms=got, how=how, tuned=tuned, failed=failed), h, indent=1); h.write("\n")
        print("\nsaved in", os.path.relpath(f, ROOT))
    note("done")
if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        what, tasks, sets = sys.argv[2:5]; tasks = [t for t in tasks.split(",") if t]
        if what == "about": about()
        elif what == "tune": tune(tasks)
        else: dict(nova=nova, cupy=cupy, hand=hand)[what](tasks, json.loads(sets))
    else: main()
