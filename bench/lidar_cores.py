"""Run: python3 bench/lidar_cores.py [ign|autzen] [rounds=5] [grid] [surfaces] [hag] [c2c]    Real point clouds with exactly the same number of threads for every tool.
The same data, tasks, tools and checks as bench/lidar.py (run that one first: it prepares the data), CPU tools only. Every tool runs with 1, then 4, then 8 threads,
fixed by its settings and by pinning the process to the same CPUs. No tool may choose another number; "used" is its processor time divided by the elapsed time.
NumPy's functions, SciPy's map_coordinates and terrio's grid have no threads of their own. terrio's grid is therefore also run on bands of the map, one thread each
(cutting and joining are not timed), and the faster way counts. NumPy and map_coordinates are only run with 1 thread.
The points are in memory before the timing starts, and terrio's point cloud is built. Each tool runs alone in its own process and the tools take turns.
LIDAR_QUICK=1 uses every 20th point, to check every tool quickly."""
import json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench", ROOT + "/examples"]
os.environ.pop("LIDAR_COPIES", None)
import lidar
from others import WORK, small
TOOLS = [("Nova", "nova_cpu", sys.executable), ("Numba", "numba", small), ("NumPy", "numpy", small), ("SciPy", "scipy", small), ("terrio", "terrio", small), ("Open3D", "open3d_cpu", small)]
Q = "_q"*lidar.QUICK; WHAT = {"grid": "points to raster (min, max, mean, count)", "surfaces": "surface, ground, canopy height, density", "hag": "height above ground", "c2c": "distance between two flight lines"}
def one_per_core():
    """the first logical CPU of each core (a core with two threads counts as two logical CPUs)"""
    return sorted({min(int(x) for x in open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(",")) for c in os.sched_getaffinity(0)})
if sys.argv[1:2] == ["worker"]: CPUS = {int(sys.argv[-2]): set(map(int, sys.argv[-1].split(",")))}
else: ALL, CORES = sorted(os.sched_getaffinity(0)), one_per_core(); CPUS = {1: {CORES[-2:][0]}, len(CORES): set(CORES), len(ALL): set(ALL)}          # on our laptop: 1, 4 and 8 threads
ENV = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
LABEL = {n: f"{n} thread{'s' if n > 1 else ''} on {min(n, len(CORES))} core{'s' if n > 1 else ''}" for n in CPUS} if sys.argv[1:2] != ["worker"] else {}
tuned = lambda name, task, n: f"{WORK}/lidar_cores_{name}{Q}_{task}_{n}.json"

def nova(D, task, name, n):
    """Tuned for this number of cores in the first round; the later rounds use the same version."""
    if task == "c2c": g = lidar.nova_cpu(D, [task]); next(g); return next(x for x in g if task in x)[task]          # nearest.py tunes itself in its first call, which is not timed
    import nova as N
    file, fn, args, o = lidar.nova_calls(D, [task])[task]; f = N.load(f"{ROOT}/examples/{file}.nova")[fn]; keep = tuned(name, task, n)
    if os.path.exists(keep): p, th, fl, band, mm = json.load(open(keep)); f.set(p, th, tuple(fl), band, tuple(map(tuple, mm)))
    else: f.tune(*args, reps=3); f.set(f.plan, n, f.flags, f.band, f.mm); json.dump([sorted(f.plan), f.threads, f.flags, f.band, f.mm], open(keep, "w"))
    return {"Nova": (lambda: f(*args), lambda: o[0] if len(o) == 1 else tuple(o))}

def terrio_bands(D, task, n):
    """terrio's grid uses one core. So for "all cores" the map is also cut into n bands of rows, each with its own point cloud (made before the timing) and its own thread."""
    import numpy as np, terrio as T
    from concurrent.futures import ThreadPoolExecutor
    cell, H, W, _, _ = lidar.geo(D); X0, Y0 = float(D["geo"][0]), float(D["geo"][1]); p, cls, ND = D["p"], D["cls"], lidar.ND; row = np.floor(-p[:, 1].astype("f8")/cell); bands = []; keep = {}
    for i in range(n):
        a, b = H*i//n, H*(i+1)//n; m = (row >= a) & (row < b); q = p[m].astype("f8")
        bands.append((T.PointCloud.from_dict(dict(x=q[:, 0] + X0, y=q[:, 1] + Y0, z=q[:, 2], classification=cls[m])), (X0, Y0 - b*cell, X0 + (W - 1)*cell + cell/2, Y0 - a*cell - cell/2)))
    pool = ThreadPoolExecutor(n)
    def one(x):
        pc, b = x; kw = dict(bin_mode=True, bounds=b, ot="Float32")
        if task == "grid": R = pc.grid(cell, stat=["min", "max", "mean", "count"], nodata=ND, **kw); return [R.read(i) for i in range(1, 5)]
        top = pc.grid(cell, stat="max", nodata=ND, **kw).read(1); c = pc.grid(cell, stat="count", nodata=0, **kw).read(1); dtm = pc.filter(classes=[2]).grid(cell, stat="min", nodata=ND, **kw).read(1)
        ok = (top != ND) & (dtm != ND); return [top, dtm, np.where(ok, top - dtm, np.float32(ND)), c/np.float32(cell*cell)]
    def run(): keep["r"] = list(pool.map(one, bands))
    def get(): r = [np.concatenate(a) for a in zip(*keep["r"])]; return [np.where(np.isnan(a), ND, a) for a in r] if task == "grid" else r
    return {f"{n} bands": (run, get)}

def scipy_c2c(D, n):
    """as lidar.scipy, with n workers"""
    from scipy.spatial import cKDTree
    keep = {}
    def run(): keep["d"] = cKDTree(D["pb"]).query(D["pa"], distance_upper_bound=float(D["geo"][7]), workers=n)[0]
    return {"SciPy": (run, lambda: keep["d"])}

def worker(engine, name, task, n):
    os.sched_setaffinity(0, CPUS[n])          # before the tools start their threads
    import numpy as np
    f = np.load(f"{WORK}/lidar_{name}{Q}.npz"); D = {k: f[k] for k in (["geo"] + {"grid": ["p"], "surfaces": ["p", "cls"], "hag": ["p", "dem"], "c2c": ["pa", "pb"]}[task])}
    for k in ("p", "cls", "dem", "pa", "pb"): D.setdefault(k, np.zeros((1, 3), "f4") if k in ("p", "pa", "pb") else np.zeros((2, 2), "f4") if k == "dem" else np.zeros(len(D["p"]), "u1"))
    A = np.load(f"{WORK}/lidar_ans_{name}{Q}.npz"); best = None
    if engine == "nova_cpu": found = nova(D, task, name, n)
    elif engine == "scipy" and task == "c2c": found = scipy_c2c(D, n)
    else: g = getattr(lidar, engine)(D, [task]); next(g); found = next(x for x in g if task in x)[task]
    if engine == "terrio" and n > 1: found = {**found, **terrio_bands(D, task, n)}
    for run, get in found.values():
        run(); bad = lidar.wrong(task, get(), A); assert bad == 0, f"wrong result in {bad:.4%}"
        t, cpu = [], 0
        while len(t) < 2 or sum(t) < .6:
            c, a = time.process_time(), time.perf_counter(); run(); t.append(time.perf_counter() - a); cpu += time.process_time() - c
            if t[0] > 6: break          # very slow tools: one timed call per round
        best = min(best or (1e9, 0), (statistics.median(t)*1e3, cpu/sum(t)))
    print(json.dumps(best))

def main():
    name = next((a for a in sys.argv[1:] if a in lidar.SETS), "ign"); rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 5); tasks = [t for t in WHAT if t in sys.argv] or list(WHAT); start = time.perf_counter()
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    if not os.path.exists(f"{WORK}/lidar_ans_{name}{Q}.npz"): subprocess.run([small, ROOT + "/bench/lidar.py", "prepare", name], check=True)
    for task in tasks:
        for n in CPUS:
            if os.path.exists(k := tuned(name, task, n)): os.remove(k)
        got = {}
        for r in range(rounds):
            for tool, engine, py in TOOLS[::-1 if r % 2 else 1]:
                if task not in lidar.CAN[engine]: continue
                for n in CPUS:
                    if n > 1 and (tool == "NumPy" or (tool, task) == ("SciPy", "hag")): continue
                    p = subprocess.run([py, "-W", "ignore", __file__, "worker", engine, name, task, str(n), ",".join(map(str, sorted(CPUS[n])))], capture_output=True, text=True, env={**os.environ, **{k: str(n) for k in ENV}})
                    if p.returncode: print(f"  {tool}, {n} failed: {(p.stderr.strip().splitlines() or ['?'])[-1][:300]}", flush=True); continue
                    got.setdefault((tool, n), []).append(json.loads(p.stdout.strip().splitlines()[-1]))
        print(f"\n{WHAT[task]}, {name}, calculation only")
        for n in CPUS:
            print("  " + LABEL[n]); med = lambda v, i=0: statistics.median(x[i] for x in v); base = med(got["Nova", n])
            for (tool, _), v in sorted(((k, v) for k, v in got.items() if k[1] == n), key=lambda q: med(q[1])):
                print(f"    {tool:10s}{med(v):10.1f} ms  {med(v)/base:6.2f}x Nova's time   used {med(v, 1):4.1f}   (rounds {', '.join('%.1f' % x[0] for x in v)})")
        sys.stdout.flush()
    print(f"\nThe whole benchmark took {time.perf_counter() - start:.0f} s.")
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])) if sys.argv[1:2] == ["worker"] else main()
