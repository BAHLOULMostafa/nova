"""A whole job on the IGN tile: from the LAZ file to four rasters (smallest, largest and mean height, number of points; cells of 0.5 m) in NumPy arrays.
    .venv-compare/small/bin/python bench/lidar_job.py nova           Nova: examples/laz.py, then the GPU (copies included)
    .venv-compare/small/bin/python bench/lidar_job.py terrio8        terrio: read in 8 threads, one strip of the COPC tile each, then grid
    .venv-compare/small/bin/python bench/lidar_job.py terrio1        terrio: read_points (one core), then grid
Run each in its own process, one after the other. Each one saves its rasters, and "compare" checks that they agree.
Needs the data of python3 bench/lidar.py fetch ign and one run of bench/lidar.py ign (for the grid); the comparison environment has laspy and lazrs."""
import sys, time, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path[:0] = ["examples", ".", "bench"]
WORK = ".venv-compare/work"; which = sys.argv[1]; path = WORK + "/lidar/LHD_0940_6539.copc.laz"
if which == "compare":
    a, b, c = (np.load(f"{WORK}/job_{w}.npz") for w in ("nova", "terrio8", "terrio1"))
    for i, n in enumerate(("min", "max", "mean", "count")):
        x, y, z = a[f"arr_{i}"].astype("f8"), b[f"arr_{i}"].astype("f8"), c[f"arr_{i}"].astype("f8")
        print(f"{n:5s} largest difference: Nova - terrio strips {np.abs(x - y).max():.2g}, terrio strips - terrio one core {np.abs(y - z).max():.2g}")
    sys.exit()
X0, Y0, cell, H, W = [float(v) for v in np.load(WORK + "/lidar_ign.npz")["geo"][:5]]; H, W = int(H), int(W); ND = -9999.0
if which == "nova":
    import laz, nova, nova_gpu as NG
    g = NG.GpuPipeline(NG.Gpu(cublas=False), nova.load("examples/lidar.nova")["stats"].P)
    o = [np.zeros((H, W), "f4") for _ in range(4)]
    d = laz.read(path, ["classification"], X0, Y0); g.tune(d["p"], 0.0, 0.0, cell, ND, *o)   # compiling and tuning, before timing
    def job():
        d = laz.read(path, ["classification"], X0, Y0); o = [np.zeros((H, W), "f4") for _ in range(4)]
        g(d["p"], 0.0, 0.0, cell, ND, *o); return o
else:
    import terrio as T, concurrent.futures as cf
    b = (X0, Y0 - H*cell, X0 + (W - 1)*cell + cell/2, Y0 - cell/2)
    def cloud():
        if which == "terrio1": return T.read_points(path)
        f = T.open_points(path); bb = f.bounds; x0, y0, x1, y1 = bb[0], bb[1], bb[3], bb[4]; n = 8; e = [x0 + (x1 - x0)*i/n for i in range(n + 1)]
        part = lambda i: T.read_points(path, bounds=(e[i] - (i == 0), y0 - 1, e[i + 1] - 0.005 if i < n - 1 else x1 + 1, y1 + 1)).to_dict()
        with cf.ThreadPoolExecutor(n) as ex: ps = list(ex.map(part, range(n)))
        return T.PointCloud.from_dict({k: np.concatenate([q[k] for q in ps]) for k in ("x", "y", "z", "classification")})
    def job():
        R = cloud().grid(cell, stat=["min", "max", "mean", "count"], bin_mode=True, bounds=b, nodata=ND, ot="Float32"); return [R.read(i) for i in range(1, 5)]
ts = []
for _ in range(2):
    t0 = time.perf_counter(); o = job(); ts.append(time.perf_counter() - t0)
o = [np.where(np.isnan(a), ND, a) for a in o]; np.savez(f"{WORK}/job_{which}.npz", *o)
print(f"{which:8s} from the file to 4 rasters: {min(ts):.2f} s (rounds {', '.join('%.2f' % t for t in ts)})", flush=True)
