"""Run: python3 bench/lidar.py [autzen|ign] [rounds=2] [task names] [engines=a,b]    Real LiDAR point clouds: Nova against terrio, NumPy, SciPy, Numba, CuPy and Open3D.
First: python3 bench/lidar.py fetch autzen (or ign) downloads the data into .venv-compare/work/lidar and converts it with terrio. See bench/README.md.
Data:
  autzen: PDAL's Autzen Stadium cloud (Oregon, 10.65 million points, US feet), cells of 3 ft.
  ign:    one 1 km tile of France's IGN LiDAR HD (LHD_FXX_0940_6539, near Annecy, 52.96 million points, metres), the 0.5 m grid of IGN's own products.
Tasks:
  grid       smallest, largest and mean height and number of points in each cell (examples/lidar.nova, pipeline stats; terrio grid with bin_mode, as PDAL's writers.gdal)
  surfaces   surface model (highest point), ground model (lowest ground point), canopy height and point density, from one pass (pipeline surfaces)
  hag        height above ground of every point, from a ground model with bilinear interpolation (examples/points.nova)
  c2c        distance from every point of one flight line to the nearest point of another, exact, up to 10 ft (Autzen) or 3 m (IGN): further is infinity,
             as CloudCompare's maximum distance and SciPy's distance_upper_bound (examples/nearest.py, max_dist). The lines overlap only in part.
Each tool runs alone in its own process, and every result is checked against NumPy in 64-bit first.
A time is one call from Python until the result is ready, with the points already in memory (on the GPU for GPU tools; Nova's c2c includes its copies).
Reading the LAZ files and compiling are not included. LIDAR_QUICK=1 uses every 20th point, to check every tool quickly.
LIDAR_COPIES=1: every tool starts from NumPy arrays in normal memory and ends with NumPy results in normal memory, so the copies to and
from the GPU (Nova GPU, CuPy, Open3D GPU) and the building of terrio's point cloud are timed too; GPU times are also split into
copy in + calculation + copy out. The task "read" (not run by default) times reading the LAZ file itself: Nova's examples/laz.py, laspy and terrio."""
import json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench", ROOT + "/examples"]
from others import WORK, clock, small
L = WORK + "/lidar"; QUICK = bool(os.environ.get("LIDAR_QUICK")); COPIES = bool(os.environ.get("LIDAR_COPIES")); ND = -9999.0
PARTS = {}      # with LIDAR_COPIES: {tool: [{step: ms}, ...]}, the steps of each timed call
def step(rec, name, t0, wait=None):
    """adds the time since t0 to the step name of the record rec, and returns the time now"""
    if wait: wait()
    t = time.perf_counter(); rec[name] = rec.get(name, 0) + (t - t0)*1e3; return t
IGN_WMS = ("https://data.geopf.fr/wms-r/LHD_FXX_0940_6539_MNT_0M50_LAMB93_IGN69.tif?SERVICE=WMS&VERSION=1.3.0&EXCEPTIONS=text/xml&REQUEST=GetMap"
           "&LAYERS=IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93&FORMAT=image/geotiff&STYLES=&CRS=EPSG:2154&BBOX=939999.75,6538000.25,940999.75,6539000.25"
           "&WIDTH=2000&HEIGHT=2000&FILENAME=LHD_FXX_0940_6539_MNT_0M50_LAMB93_IGN69.tif")
SETS = {"autzen": dict(laz="autzen-classified.laz", npz="autzen.npz", cell=3.0, strips=(7330, 7331), maxd=10.0,
                       urls={"autzen-classified.laz": "https://github.com/PDAL/data/raw/main/autzen/autzen-classified.laz"},
                       fields=("x", "y", "z", "intensity", "return_number", "number_of_returns", "classification", "point_source_id", "gps_time")),
        "ign": dict(laz="LHD_0940_6539.copc.laz", npz="ign.npz", cell=0.5, strips=(3017, 3015), maxd=3.0, grid=(939999.75, 6539000.25, 2000, 2000), dtm="LHD_0940_6539_MNT.tif",
                    urls={"LHD_0940_6539.copc.laz": "https://data.geopf.fr/telechargement/download/LiDARHD-NUALID/NUALHD_1-0__LAZ_LAMB93_PK_2024-12-19/LHD_FXX_0940_6539_PTS_LAMB93_IGN69.copc.laz",
                          "LHD_0940_6539_MNT.tif": IGN_WMS},
                    fields=("x", "y", "z", "classification", "intensity", "return_number", "point_source_id"))}

def fetch(name):
    """downloads the files of a data set (if not there yet), then converts the LAZ file to an .npz file with terrio (in the comparison environment)"""
    import urllib.request
    S = SETS[name]; os.makedirs(L, exist_ok=True)
    for f, url in S["urls"].items():
        if os.path.exists(f"{L}/{f}"): print("already there:", f); continue
        print("downloading", f, "..."); req = urllib.request.Request(url, headers={"User-Agent": "nova-benchmark"})
        with urllib.request.urlopen(req) as r, open(f"{L}/{f}.part", "wb") as out:
            while True:
                b = r.read(1 << 20)
                if not b: break
                out.write(b)
        os.replace(f"{L}/{f}.part", f"{L}/{f}")
    code = (f"import numpy as np, terrio as T; d = T.read_points({L + '/' + S['laz']!r}).to_dict(); "
            f"np.savez({L + '/' + S['npz']!r}, **{{k: np.asarray(d[k]) for k in {S['fields']!r}}}); print('points:', len(d['x']))")
    print("converting", S["laz"], "with terrio ..."); subprocess.run([small, "-c", code], check=True)
TASKS = ["grid", "surfaces", "hag", "c2c"]; EXTRA = ["read"]
# the tasks each tool can do: other pairs are skipped
CAN = {"nova_cpu": TASKS, "nova_gpu": TASKS, "nova_read": ["read"], "laspy": ["read"], "terrio": ["grid", "surfaces", "read"], "numpy": ["grid", "surfaces", "hag"],
       "scipy": ["hag", "c2c"], "numba": ["grid", "surfaces", "hag"], "cupy": ["grid", "surfaces", "hag"], "open3d_cpu": ["c2c"], "open3d_gpu": ["c2c"]}
ENGINES = [("nova_cpu", sys.executable), ("nova_gpu", sys.executable), ("nova_read", small), ("laspy", small), ("terrio", small), ("numpy", small), ("scipy", small), ("numba", small), ("cupy", small), ("open3d_cpu", small), ("open3d_gpu", small)]
CAP = os.environ.get("LIDAR_CAP", "14G")
E = 0.005       # the grid is moved by half a centimetre, so that no point (stored to 0.01) lies exactly on a cell edge: 32 and 64-bit tools then agree on every cell

# ---------------- data: points in local coordinates (the grid's north-west corner is 0, 0), so that f32 keeps the centimetres
def prepare(name):
    import numpy as np
    S = SETS[name]; f = np.load(f"{L}/{S['npz']}"); x, y, z, cls, src = f["x"], f["y"], f["z"], f["classification"], f["point_source_id"]
    if QUICK: x, y, z, cls, src = (a[::20] for a in (x, y, z, cls, src))
    cell = S["cell"]
    if "grid" in S: gx, gy, W, H = S["grid"]; X0, Y0 = gx - E, gy + E
    else: X0, Y0 = x.min() - E, y.max() + E; W = int((x.max() - X0)//cell) + 1; H = int((Y0 - y.min())//cell) + 1
    lx, ly = x - X0, y - Y0; p = np.c_[lx, ly, z].astype("f4")
    # the 64-bit answers. Heights are compared as f32, as every tool gets them (terrio rounds its 64-bit results to f32 too)
    r = np.floor(-ly/cell).astype(np.int64); c = np.floor(lx/cell).astype(np.int64); inside = (r >= 0) & (r < H) & (c >= 0) & (c < W); k = (r*W + c)[inside]; z32 = p[inside, 2]
    n = np.bincount(k, minlength=H*W); s = np.bincount(k, z32.astype("f8"), minlength=H*W)
    hi = np.full(H*W, -np.inf, "f4"); np.maximum.at(hi, k, z32); lo = np.full(H*W, np.inf, "f4"); np.minimum.at(lo, k, z32)
    g = (cls[inside] == 2); gl = np.full(H*W, np.inf, "f4"); np.minimum.at(gl, k[g], z32[g])
    some, bare = n > 0, np.isfinite(gl); sh = (H, W); f4 = lambda a: a.astype("f4").reshape(sh)
    ans = dict(zmin=f4(np.where(some, lo, ND)), zmax=f4(np.where(some, hi, ND)), zmean=f4(np.where(some, s/np.maximum(n, 1), ND)), count=f4(n),
               dsm=f4(np.where(some, hi, ND)), dtm=f4(np.where(bare, gl, ND)), chm=f4(np.where(some & bare, hi - gl, ND)), density=f4(n.astype("f4")/np.float32(cell*cell)))
    # a ground model for the heights above ground: IGN's own (0.5 m, cell centres), or for Autzen the mean ground height per cell with holes filled from the nearest cell
    if "dtm" in S:
        import rasterio
        with rasterio.open(f"{L}/{S['dtm']}") as t: dem = t.read(1).astype("f8"); dem[dem == t.nodata] = np.nan; tr = t.transform
        dx0, dy0 = tr.c + tr.a/2 - X0, tr.f + tr.e/2 - Y0            # the centre of the first cell
    else:
        gs = np.bincount(k[g], z32[g].astype("f8"), minlength=H*W); gn = np.bincount(k[g], minlength=H*W); dem = np.where(gn > 0, gs/np.maximum(gn, 1), np.nan).reshape(sh)
        dx0, dy0 = cell/2, -cell/2
    if np.isnan(dem).any():
        from scipy.ndimage import distance_transform_edt
        dem = dem[tuple(distance_transform_edt(np.isnan(dem), return_distances=False, return_indices=True))]
    dem = dem.astype("f4"); dc = cell
    fx = (lx - dx0)/dc; fy = (dy0 - ly)/dc; c0 = np.floor(fx).astype(np.int64); r0 = np.floor(fy).astype(np.int64); tx, ty = fx - c0, fy - r0
    D = dem.astype("f8"); at = lambda rr, cc: D[np.clip(rr, 0, D.shape[0] - 1), np.clip(cc, 0, D.shape[1] - 1)]
    top = at(r0, c0) + (at(r0, c0 + 1) - at(r0, c0))*tx; low = at(r0 + 1, c0) + (at(r0 + 1, c0 + 1) - at(r0 + 1, c0))*tx; hag = z - (top + (low - top)*ty)
    a, b = S["strips"]; pa, pb = p[src == a], p[src == b]
    from scipy.spatial import cKDTree
    c2c = cKDTree(pb.astype("f8")).query(pa.astype("f8"), distance_upper_bound=S["maxd"], workers=-1)[0]
    np.savez(f"{WORK}/lidar_{name}{'_q' * QUICK}.npz", p=p, cls=cls.astype("u1"), dem=dem, pa=pa, pb=pb, geo=np.array([X0, Y0, cell, H, W, dx0, dy0, S["maxd"]]))
    np.savez(f"{WORK}/lidar_ans_{name}{'_q' * QUICK}.npz", hag=hag, c2c=c2c, **ans)
    return len(p), H, W

# ---------------- checking: the share of cells or points whose result is wrong
def wrong(task, got, A):
    """hag: f32 coordinates give errors of up to about 0.002 where the ground model jumps by tens of units between two cells (buildings, filled holes), in every tool."""
    import numpy as np
    if task in ("grid", "surfaces"):
        names = ("zmin", "zmax", "zmean", "count") if task == "grid" else ("dsm", "dtm", "chm", "density"); bad = 0
        for nm, g in zip(names, got):
            w = A[nm]; g = np.asarray(g, "f4")
            tol = 1e-6*np.maximum(1, np.abs(w)) if nm in ("zmean", "chm") else 0           # a mean of f32 heights (or a difference) may round the last bit either way
            bad = max(bad, float(np.mean(~(np.abs(g.astype("f8") - w) <= tol))))
        return bad
    if task == "read": return float(got)          # got: 1 if the reader gave other points than the prepared data (see same_points), else 0
    w = A[task]; g = np.asarray(got, "f8")
    return float(np.mean(~((np.abs(g - w) <= (5e-3 if task == "hag" else 1e-3)) | (np.isinf(g) & np.isinf(w)))))

# ---------------- engines: each yields its version, then {task: {name: (run and wait, get the result)}}
def geo(D):
    X0, Y0, cell, H, W, dx0, dy0, maxd = D["geo"]; return float(cell), int(H), int(W), float(dx0), float(dy0)
def outs(H, W, k=4):
    import numpy as np
    return [np.zeros((H, W), "f4") for _ in range(k)]
def nova_calls(D, tasks):
    import numpy as np
    cell, H, W, dx0, dy0 = geo(D); calls = {}
    if "grid" in tasks: o = outs(H, W); calls["grid"] = ("lidar", "stats", (D["p"], 0.0, 0.0, cell, ND, *o), o)
    if "surfaces" in tasks: o = outs(H, W); calls["surfaces"] = ("lidar", "surfaces", (D["p"], D["cls"], 0.0, 0.0, cell, ND, *o), o)
    if "hag" in tasks: o = [np.zeros(len(D["p"]), "f4")]; calls["hag"] = ("points", "height_above_ground", (D["p"], D["dem"], dx0, dy0, cell, *o), o)
    return calls
def nova_cpu(D, tasks):
    import nova
    yield "Nova (CPU, C with OpenMP)"; progs = {n: nova.load(f"{ROOT}/examples/{n}.nova") for n in ("lidar", "points")}; out = {}
    for t, (file, name, args, o) in nova_calls(D, tasks).items():
        f = progs[file][name]; f.tune(*args, reps=3); out[t] = {"Nova, CPU": (lambda f=f, a=args: f(*a), lambda o=o: o[0] if len(o) == 1 else tuple(o))}
    if "c2c" in tasks:
        import nearest
        find = nearest.Nearest(); find(D["pa"], D["pb"], max_dist=float(D["geo"][7])); keep = {}
        def c2c(): keep["d"] = find(D["pa"], D["pb"], max_dist=float(D["geo"][7]))
        out["c2c"] = {"Nova, CPU (grid search, examples/nearest.py)": (c2c, lambda: keep["d"])}
    yield out
def nova_gpu(D, tasks):
    import nova, nova_gpu as NG
    yield "Nova (GPU)"; gpu = NG.Gpu(cublas=False); gpu_wait = gpu.sync if hasattr(gpu, "sync") else None; progs = {n: nova.load(f"{ROOT}/examples/{n}.nova") for n in ("lidar", "points")}
    for t, (file, name, args, o) in nova_calls(D, tasks).items():
        p = NG.GpuPipeline(gpu, progs[file][name].P); p.tune(*args)
        with p.bind(*args) as b:
            if COPIES:
                def run(b=b):
                    r = {}; t0 = time.perf_counter(); b.upload(); t0 = step(r, "copy in", t0, gpu_wait); b.run(); t0 = step(r, "calculation", t0, gpu_wait)
                    b.download(); step(r, "copy out", t0); PARTS.setdefault("Nova, GPU (with copies)", []).append(r)
                yield {t: {"Nova, GPU (with copies)": (run, lambda o=o: o[0] if len(o) == 1 else tuple(o))}}
            else:
                b.upload(); yield {t: {"Nova, GPU": (b.run, lambda b=b, o=o: (b.download(), o[0] if len(o) == 1 else tuple(o))[1])}}
        p.close()
    if "c2c" in tasks:
        import nearest
        find = nearest.Nearest(gpu=gpu); find(D["pa"], D["pb"], max_dist=float(D["geo"][7])); keep = {}
        def c2c(): keep["d"] = find(D["pa"], D["pb"], max_dist=float(D["geo"][7]))
        yield {"c2c": {"Nova, GPU (grid search, with copies)": (c2c, lambda: keep["d"])}}

def laz_path(): return f"{L}/{SETS[NAME]['laz']}"
def same_points(p, D):
    """0 if p (all the file's points) equals the prepared points (every 20th with LIDAR_QUICK), else 1"""
    import numpy as np
    return float(not np.array_equal(p[::20] if QUICK else p, D["p"]))
def nova_read(D, tasks):
    """Nova's reader, examples/laz.py: all cores, only the fields needed, the records turned into local f32 points by a Nova kernel"""
    import laz, laspy
    yield f"Nova's examples/laz.py (laspy {laspy.__version__} with lazrs, parallel and selective; local points by a Nova kernel)"; keep = {}
    X0, Y0 = float(D["geo"][0]), float(D["geo"][1]); laz.read(laz_path(), ["classification"], X0, Y0)        # compiles the kernel once, before timing
    def read(): keep["d"] = laz.read(laz_path(), ["classification"], X0, Y0)
    yield {"read": {"Nova laz.read (points [N, 3] f32 + classes)": (read, lambda: same_points(keep["d"]["p"], D))}}
def laspy(D, tasks):
    """the usual way in Python: laspy.read (with lazrs installed it decodes on all cores, every field), then NumPy for the local f32 points"""
    import numpy as np, laspy as lp
    yield f"laspy {lp.__version__} with lazrs (laspy.read, then NumPy)"; keep = {}; X0, Y0 = float(D["geo"][0]), float(D["geo"][1])
    def read():
        las = lp.read(laz_path()); keep["p"] = np.c_[las.x - X0, las.y - Y0, las.z].astype("f4"); keep["c"] = np.asarray(las.classification)
    yield {"read": {"laspy.read + NumPy (points [N, 3] f32 + classes)": (read, lambda: same_points(keep["p"], D))}}

def terrio(D, tasks):
    import numpy as np, terrio as T
    yield f"terrio {T.__version__}" + (" (reading: read_points on one core, and in 8 threads over strips for COPC files)" if "read" in tasks else ""); cell, H, W, dx0, dy0 = geo(D); X0, Y0 = float(D["geo"][0]), float(D["geo"][1]); keep = {}
    if "read" in tasks:
        # terrio decodes a file on one core, whatever set_max_threads or RAYON_NUM_THREADS say. So it is also timed in 8 threads, each reading one
        # strip of the tile with bounds=: for a COPC file terrio then decodes only the parts of the file that meet the strip (8.6 s instead of 24 s
        # on the IGN tile; 4 or 16 strips were slower). For a plain LAZ file every thread decodes the whole file, which was slower, so it is not timed.
        # Both give the same f32 points and classes as the other readers, checked value by value (the strips in another order, so sorted).
        laz = laz_path(); f = T.open_points(laz); total = f.point_count
        def local(d): return np.c_[d["x"] - X0, d["y"] - Y0, d["z"]].astype("f4"), np.asarray(d["classification"])
        def read(): keep["r"] = local(T.read_points(laz).to_dict())
        def strips(n=8):
            import concurrent.futures as cf
            b = f.bounds; x0, y0, x1, y1 = b[0], b[1], b[3], b[4]; e = [x0 + (x1 - x0)*i/n for i in range(n + 1)]
            # points are stored to 0.01 here: strip i keeps x up to its right edge - 0.005, so no point is read twice
            part = lambda i: T.read_points(laz, bounds=(e[i] - (i == 0), y0 - 1, e[i + 1] - 0.005 if i < n - 1 else x1 + 1, y1 + 1)).to_dict()
            with cf.ThreadPoolExecutor(n) as ex: ps = list(ex.map(part, range(n)))
            keep["s"] = local({k: np.concatenate([q[k] for q in ps]) for k in ("x", "y", "z", "classification")})
        def same_set(p):
            if len(p) != total: return 1.0
            if QUICK: return 0.0
            o, r = np.lexsort(p.T[::-1]), np.lexsort(D["p"].T[::-1]); return float(not np.array_equal(p[o], D["p"][r]))
        out = {"terrio read_points + NumPy (points [N, 3] f32 + classes; one core)": (read, lambda: same_points(keep["r"][0], D))}
        if "copc" in str(f.format).lower():
            out["terrio read_points in 8 threads, one strip each (points [N, 3] f32 + classes)"] = (strips, lambda: same_set(keep["s"][0]))
        yield {"read": out}; return
    if not {"grid", "surfaces"} & set(tasks): yield {}; return
    # the same points as the others, at their real coordinates in 64-bit (the cloud is built before timing)
    def cloud(): p = D["p"].astype("f8"); return T.PointCloud.from_dict(dict(x=p[:, 0] + X0, y=p[:, 1] + Y0, z=p[:, 2], classification=D["cls"]))
    pc = None if COPIES else cloud(); tag = " (with building its point cloud)" if COPIES else ""
    b = (X0, Y0 - H*cell, X0 + (W - 1)*cell + cell/2, Y0 - cell/2)        # PDAL's grid: floor((max - min) / cell) + 1 cells each way
    def grid():
        r = {}; t0 = time.perf_counter(); pc_ = cloud() if COPIES else pc; t0 = step(r, "copy in", t0)
        R = pc_.grid(cell, stat=["min", "max", "mean", "count"], bin_mode=True, bounds=b, nodata=ND, ot="Float32"); keep["g"] = [R.read(i) for i in range(1, 5)]
        if COPIES: step(r, "calculation", t0); PARTS.setdefault("terrio grid, bin mode (as PDAL writers.gdal)" + tag, []).append(r)
    def surfaces():
        r = {}; t0 = time.perf_counter(); pc = cloud() if COPIES else pc0; t0 = step(r, "copy in", t0)
        top = pc.grid(cell, stat="max", bin_mode=True, bounds=b, nodata=ND, ot="Float32").read(1); n = pc.grid(cell, stat="count", bin_mode=True, bounds=b, nodata=0, ot="Float32").read(1)
        dtm = pc.filter(classes=[2]).grid(cell, stat="min", bin_mode=True, bounds=b, nodata=ND, ot="Float32").read(1)
        ok = (top != ND) & (dtm != ND); keep["s"] = (top, dtm, np.where(ok, top - dtm, np.float32(ND)), n/np.float32(cell*cell))
        if COPIES: step(r, "calculation", t0); PARTS.setdefault("terrio grid max, count, ground filter + grid min, NumPy for CHM" + tag, []).append(r)
    out = {}
    pc0 = pc
    if "grid" in tasks: out["grid"] = {"terrio grid, bin mode (as PDAL writers.gdal)" + tag: (grid, lambda: [np.where(np.isnan(a), ND, a) for a in keep["g"]])}
    if "surfaces" in tasks: out["surfaces"] = {"terrio grid max, count, ground filter + grid min, NumPy for CHM" + tag: (surfaces, lambda: keep["s"])}
    yield out

def np_cells(xp, p, cell, H, W):
    r = xp.floor(-p[:, 1]/xp.float32(cell)).astype(xp.int64); c = xp.floor(p[:, 0]/xp.float32(cell)).astype(xp.int64)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W); return xp.where(ok, r*W + c, H*W)          # outside: one extra place, dropped at the end
def numpy(D, tasks):
    import numpy as np
    yield f"NumPy {np.__version__} (bincount and ufunc.at)"; cell, H, W, dx0, dy0 = geo(D); p, cls = D["p"], D["cls"]; keep = {}; HW = H*W
    def grid():
        k = np_cells(np, p, cell, H, W); z = p[:, 2]; n = np.bincount(k, minlength=HW + 1)[:HW]; s = np.bincount(k, z, minlength=HW + 1)[:HW]
        hi = np.full(HW + 1, -np.inf, "f4"); np.maximum.at(hi, k, z); lo = np.full(HW + 1, np.inf, "f4"); np.minimum.at(lo, k, z); some = n > 0
        keep["g"] = tuple(a.reshape(H, W) for a in (np.where(some, lo[:HW], ND), np.where(some, hi[:HW], ND), np.where(some, s/np.maximum(n, 1), ND), n.astype("f4")))
    def surfaces():
        k = np_cells(np, p, cell, H, W); z = p[:, 2]; n = np.bincount(k, minlength=HW + 1)[:HW]
        hi = np.full(HW + 1, -np.inf, "f4"); np.maximum.at(hi, k, z); g = cls == 2; gl = np.full(HW + 1, np.inf, "f4"); np.minimum.at(gl, k[g], z[g])
        hi, gl = hi[:HW], gl[:HW]; some, bare = n > 0, np.isfinite(gl)
        keep["s"] = tuple(a.reshape(H, W) for a in (np.where(some, hi, ND), np.where(bare, gl, ND), np.where(some & bare, hi - gl, ND), n.astype("f4")/np.float32(cell*cell)))
    def hag(): keep["h"] = np_hag(np, p, D["dem"], dx0, dy0, cell)
    yield {"grid": {"NumPy": (grid, lambda: keep["g"])}, "surfaces": {"NumPy": (surfaces, lambda: keep["s"])}, "hag": {"NumPy": (hag, lambda: keep["h"])}}
def np_hag(xp, p, dem, dx0, dy0, cell):
    f = xp.float32; fx = (p[:, 0] - f(dx0))/f(cell); fy = (f(dy0) - p[:, 1])/f(cell); c = xp.floor(fx); r = xp.floor(fy); tx, ty = fx - c, fy - r
    c, r = c.astype(xp.int64), r.astype(xp.int64); H, W = dem.shape; at = lambda rr, cc: dem[xp.clip(rr, 0, H - 1), xp.clip(cc, 0, W - 1)]
    top = at(r, c) + (at(r, c + 1) - at(r, c))*tx; low = at(r + 1, c) + (at(r + 1, c + 1) - at(r + 1, c))*tx; return p[:, 2] - (top + (low - top)*ty)
def scipy(D, tasks):
    import numpy as np, scipy as S
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates
    yield f"SciPy {S.__version__}"; cell, H, W, dx0, dy0 = geo(D); keep = {}; p = D["p"]
    def hag(): keep["h"] = p[:, 2] - map_coordinates(D["dem"], [(np.float32(dy0) - p[:, 1])/np.float32(cell), (p[:, 0] - np.float32(dx0))/np.float32(cell)], order=1, mode="nearest")
    def c2c(): keep["d"] = cKDTree(D["pb"]).query(D["pa"], distance_upper_bound=float(D["geo"][7]), workers=-1)[0]
    yield {"hag": {"SciPy map_coordinates": (hag, lambda: keep["h"])}, "c2c": {"SciPy cKDTree with distance_upper_bound, all cores (with building the tree)": (c2c, lambda: keep["d"])}}

def numba(D, tasks):
    import numpy as np, numba as nb
    yield f"Numba {nb.__version__}"; cell, H, W, dx0, dy0 = geo(D); p, cls = D["p"], D["cls"]; T = nb.config.NUMBA_NUM_THREADS
    # its best: every thread fills its own grids from one part of the points, in parallel, then the grids are combined
    @nb.njit(parallel=True, fastmath=False, cache=True)
    def grid(p, cell, H, W, T, nd, zmin, zmax, zmean, count):
        lo = np.full((T, H*W), np.inf, np.float32); hi = np.full((T, H*W), -np.inf, np.float32); n = np.zeros((T, H*W), np.int32); s = np.zeros((T, H*W), np.float64); N = p.shape[0]
        for t in nb.prange(T):
            for i in range(t*N//T, (t + 1)*N//T):
                r = int(np.floor(-p[i, 1]/cell)); c = int(np.floor(p[i, 0]/cell))
                if r >= 0 and r < H and c >= 0 and c < W:
                    k = r*W + c; z = p[i, 2]; n[t, k] += 1; s[t, k] += z
                    if z < lo[t, k]: lo[t, k] = z
                    if z > hi[t, k]: hi[t, k] = z
        for k in nb.prange(H*W):
            a, b, m, q = np.inf, -np.inf, 0, 0.0
            for t in range(T): a = min(a, lo[t, k]); b = max(b, hi[t, k]); m += n[t, k]; q += s[t, k]
            r, c = k//W, k % W
            zmin[r, c] = a if m else nd; zmax[r, c] = b if m else nd; zmean[r, c] = q/m if m else nd; count[r, c] = m
    @nb.njit(parallel=True, cache=True)
    def surfaces(p, cls, cell, H, W, T, nd, dsm, dtm, chm, density):
        hi = np.full((T, H*W), -np.inf, np.float32); gl = np.full((T, H*W), np.inf, np.float32); n = np.zeros((T, H*W), np.int32); N = p.shape[0]
        for t in nb.prange(T):
            for i in range(t*N//T, (t + 1)*N//T):
                r = int(np.floor(-p[i, 1]/cell)); c = int(np.floor(p[i, 0]/cell))
                if r >= 0 and r < H and c >= 0 and c < W:
                    k = r*W + c; z = p[i, 2]; n[t, k] += 1
                    if z > hi[t, k]: hi[t, k] = z
                    if cls[i] == 2 and z < gl[t, k]: gl[t, k] = z
        for k in nb.prange(H*W):
            b, g, m = -np.inf, np.inf, 0
            for t in range(T): b = max(b, hi[t, k]); g = min(g, gl[t, k]); m += n[t, k]
            r, c = k//W, k % W
            dsm[r, c] = b if m else nd; dtm[r, c] = g if g < np.inf else nd; chm[r, c] = b - g if m and g < np.inf else nd; density[r, c] = np.float32(m)/np.float32(cell*cell)
    @nb.njit(parallel=True, cache=True)
    def hag(p, dem, x0, y0, cell, h):
        H, W = dem.shape
        for i in nb.prange(p.shape[0]):
            fx = (p[i, 0] - x0)/cell; fy = (y0 - p[i, 1])/cell; c = int(np.floor(fx)); r = int(np.floor(fy)); tx = fx - np.floor(fx); ty = fy - np.floor(fy)
            r0, r1, c0, c1 = min(max(r, 0), H - 1), min(max(r + 1, 0), H - 1), min(max(c, 0), W - 1), min(max(c + 1, 0), W - 1)
            top = dem[r0, c0] + (dem[r0, c1] - dem[r0, c0])*tx; low = dem[r1, c0] + (dem[r1, c1] - dem[r1, c0])*tx; h[i] = p[i, 2] - (top + (low - top)*ty)
    f = np.float32; g, s, h = outs(H, W), outs(H, W), np.zeros(len(p), "f4"); out = {}
    if "grid" in tasks: out["grid"] = {f"Numba, {T} threads with their own grids": (lambda: grid(p, f(cell), H, W, T, f(ND), *g), lambda: g)}
    if "surfaces" in tasks: out["surfaces"] = {f"Numba, {T} threads with their own grids": (lambda: surfaces(p, cls, f(cell), H, W, T, f(ND), *s), lambda: s)}
    if "hag" in tasks: out["hag"] = {"Numba, parallel": (lambda: hag(p, D["dem"], f(dx0), f(dy0), f(cell), h), lambda: h)}
    yield out

def cupy(D, tasks):
    import numpy as np, cupy as cp, cupyx
    yield f"CuPy {cp.__version__} (cupyx.scatter_max, scatter_min, bincount)"; cell, H, W, dx0, dy0 = geo(D); keep = {}; HW = H*W
    wait = cp.cuda.Device().synchronize; dev = None if COPIES else (cp.asarray(D["p"]), cp.asarray(D["cls"]), cp.asarray(D["dem"]))
    tag = " (with copies)" if COPIES else ""
    def timed(fn, key, label):
        """with COPIES: copy the inputs to the GPU, calculate, copy the results back, and keep the time of each step"""
        def run():
            r = {}; t0 = time.perf_counter(); a = dev or (cp.asarray(D["p"]), cp.asarray(D["cls"]), cp.asarray(D["dem"])); t0 = step(r, "copy in", t0, wait)
            fn(*a); t0 = step(r, "calculation", t0, wait)
            if COPIES:
                v = keep[key]; keep[key] = tuple(cp.asnumpy(x) for x in v) if isinstance(v, tuple) else cp.asnumpy(v); step(r, "copy out", t0); PARTS.setdefault(label + tag, []).append(r)
        return run
    def grid(p, cls, dem):
        k = np_cells(cp, p, cell, H, W); z = p[:, 2]; n = cp.bincount(k, minlength=HW + 1)[:HW]; s = cp.bincount(k, z.astype("f8"), minlength=HW + 1)[:HW]
        hi = cp.full(HW + 1, -cp.inf, "f4"); cupyx.scatter_max(hi, k, z); lo = cp.full(HW + 1, cp.inf, "f4"); cupyx.scatter_min(lo, k, z); some = n > 0
        keep["g"] = tuple(a.reshape(H, W) for a in (cp.where(some, lo[:HW], ND), cp.where(some, hi[:HW], ND), cp.where(some, s/cp.maximum(n, 1), ND), n.astype("f4"))); wait()
    def surfaces(p, cls, dem):
        k = np_cells(cp, p, cell, H, W); z = p[:, 2]; n = cp.bincount(k, minlength=HW + 1)[:HW]
        hi = cp.full(HW + 1, -cp.inf, "f4"); cupyx.scatter_max(hi, k, z); gl = cp.full(HW + 1, cp.inf, "f4"); cupyx.scatter_min(gl, cp.where(cls == 2, k, HW), z)
        hi, gl = hi[:HW], gl[:HW]; some, bare = n > 0, cp.isfinite(gl)
        keep["s"] = tuple(a.reshape(H, W) for a in (cp.where(some, hi, ND), cp.where(bare, gl, ND), cp.where(some & bare, hi - gl, ND), n.astype("f4")/np.float32(cell*cell))); wait()
    def hag(p, cls, dem):          # in pieces of 8 million points, so that the temporaries fit in the GPU's memory
        h = keep.get("hbuf"); h = keep.setdefault("hbuf", cp.empty(len(p), "f4")) if h is None else h; S = 1 << 23
        for i in range(0, len(p), S): h[i:i + S] = np_hag(cp, p[i:i + S], dem, dx0, dy0, cell)
        keep["h"] = h; wait()
    get = lambda key: lambda: tuple(cp.asnumpy(a) for a in keep[key]) if isinstance(keep[key], tuple) else cp.asnumpy(keep[key])
    yield {"grid": {"CuPy" + tag: (timed(grid, "g", "CuPy"), get("g"))}, "surfaces": {"CuPy" + tag: (timed(surfaces, "s", "CuPy"), get("s"))},
           "hag": {"CuPy, array expressions" + tag: (timed(hag, "h", "CuPy, array expressions"), get("h"))}}

def open3d_cpu(D, tasks): yield from open3d(D, tasks, "CPU:0")
def open3d_gpu(D, tasks): yield from open3d(D, tasks, "CUDA:0")
def open3d(D, tasks, dev):
    import numpy as np, open3d as o3d
    yield f"Open3D {o3d.__version__}"; m = float(D["geo"][7]); clamp = lambda d: np.where(d <= m, d, np.inf); core = o3d.core; device = core.Device(dev); keep = {}; name = "Open3D " + ("GPU" if dev.startswith("CUDA") else "CPU")
    if "c2c" not in tasks: yield {}; return
    if dev.startswith("CUDA"):
        def c2c():
            s = core.nns.NearestNeighborSearch(core.Tensor(D["pb"], device=device)); s.knn_index(); i, dd = s.knn_search(core.Tensor(D["pa"], device=device), 1); keep["d"] = dd; core.cuda.synchronize()
            if COPIES: keep["d"] = dd.cpu().numpy()
        back = lambda d: d if isinstance(d, np.ndarray) else d.cpu().numpy()
        yield {"c2c": {name + " (nearest-neighbour search, with building the index" + (", with copies)" if COPIES else ")"): (c2c, lambda: clamp(np.sqrt(back(keep["d"])[:, 0])))}}
    else:
        a, b = o3d.geometry.PointCloud(), o3d.geometry.PointCloud(); a.points = o3d.utility.Vector3dVector(D["pa"].astype("f8")); b.points = o3d.utility.Vector3dVector(D["pb"].astype("f8"))
        def c2c(): keep["d"] = clamp(np.asarray(a.compute_point_cloud_distance(b)))
        yield {"c2c": {name + " (compute_point_cloud_distance, KD-tree)": (c2c, lambda: keep["d"])}}

# ---------------- running
def worker(engine, name, tasks):
    global NAME; NAME = name
    import numpy as np
    f = np.load(f"{WORK}/lidar_{name}{'_q' * QUICK}.npz"); D = {k: f[k] for k in f.files}; A = np.load(f"{WORK}/lidar_ans_{name}{'_q' * QUICK}.npz")
    g = globals()[engine](D, tasks); print(json.dumps(dict(version=next(g))), flush=True)
    for found in g:
        for task, versions in found.items():
            if task not in tasks: continue
            for who, (run, get) in versions.items():
                try:
                    run(); d = wrong(task, get(), A)
                    if d > 0: print(json.dumps(dict(task=task, who=who, bad=d)), flush=True); continue
                    t = [clock(run) for _ in range(3)]
                    while sum(t) < 1.5 and len(t) < 15: t.append(clock(run))
                    parts = {k: statistics.median(r[k] for r in PARTS[who][-len(t):]) for k in PARTS[who][-1]} if PARTS.get(who) else None
                    print(json.dumps(dict(task=task, who=who, ms=statistics.median(t)*1e3, parts=parts)), flush=True)
                except Exception as e: print(json.dumps(dict(task=task, who=who, error=f"{type(e).__name__}: {str(e)[:200]}")), flush=True)

def main():
    import numpy as np
    name = next((a for a in sys.argv[1:] if a in SETS), "autzen"); rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2)
    start = time.perf_counter(); tasks = [t for t in TASKS + EXTRA if t in sys.argv] or TASKS; only = next((a[8:].split(",") for a in sys.argv if a.startswith("engines=")), None); names = {}
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    files = [f"{WORK}/lidar_{name}{'_q' * QUICK}.npz", f"{WORK}/lidar_ans_{name}{'_q' * QUICK}.npz"]
    if not all(os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(__file__) for f in files): subprocess.run([small, __file__, "prepare", name], check=True)       # needs SciPy and rasterio
    with np.load(files[0]) as f: N, (H, W), na, nb = len(f["p"]), map(int, f["geo"][3:5]), len(f["pa"]), len(f["pb"])
    print(f"{name}: {N} points, grid {H} x {W} cells of {SETS[name]['cell']}; c2c: {na} points against {nb}")
    print("Progress: each line is one tool and task, with its time; the full table comes at the end.")
    print("times: " + ("from NumPy arrays in memory to NumPy results in memory, copies to and from the GPU included" if COPIES else "data already in memory, on the GPU for GPU tools (LIDAR_COPIES=1 to include the copies)"))
    got, notes, parts = {}, {}, {}
    for rnd in range(rounds):
        for e, py in ENGINES[::-1 if rnd % 2 else 1]:
            if only and e not in only: continue
            for task in tasks:
                if task not in CAN[e]: continue
                print(f"[{time.perf_counter() - start:6.0f} s] round {rnd + 1}/{rounds}  {e:11s} {task:9s}", end="", flush=True); shown = []
                cap = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={CAP}", "-p", "MemorySwapMax=0"] if CAP else []
                p = subprocess.run(cap + [py, __file__, "worker", e, name, task], capture_output=True, text=True)
                if p.returncode in (-9, 137): notes.setdefault(task, {})[e] = f"stopped: needed more than {CAP} of memory"
                elif p.returncode: notes.setdefault(task, {})[e] = "failed: " + (p.stderr.strip().splitlines() or ['?'])[-1][:200]
                for l in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")):
                    if "ms" in l:
                        got.setdefault(l["task"], {}).setdefault(l["who"], []).append(l["ms"]); shown.append(f"{l['ms']:.1f} ms")
                        if l.get("parts"): parts.setdefault((l["task"], l["who"]), []).append(l["parts"])
                    elif "task" in l: notes.setdefault(l["task"], {})[l["who"]] = f"wrong in {l['bad']:.4%}" if "bad" in l else l["error"]; shown.append("not timed")
                    else: names[e] = l["version"]
                why = notes.get(task, {}).get(e)
                print("  " + (", ".join(shown) or (why or "nothing to time for this tool")), flush=True)
    for task in tasks:
        g = got.get(task, {}); print(f"\n{task}, {name}")
        if g: best = min(statistics.mean(v) for v in g.values())
        for who, v in sorted(g.items(), key=lambda q: statistics.mean(q[1])):
            m = statistics.mean(v); print(f"  {who:66s}{m:10.2f} ms  {m/best:6.2f}x the best   (rounds {', '.join('%.2f' % x for x in v)})")
            if (task, who) in parts:
                P = parts[(task, who)]; print(" " * 4 + " + ".join(f"{k} {statistics.mean(x[k] for x in P):.2f} ms" for k in P[0]))
        for who, why in notes.get(task, {}).items(): print(f"  {who:66s} not timed: {why}")
        sys.stdout.flush()
    print("\n" + "\n".join(sorted(set(names.values()))))
    print(f"\nThe whole benchmark took {time.perf_counter() - start:.0f} s (with checking every result, tuning and starting one process per tool and task).")
if __name__ == "__main__" and sys.argv[1:2] == ["fetch"]: fetch(sys.argv[2]); sys.exit()
if __name__ == "__main__" and sys.argv[1:2] == ["prepare"]: print("prepared:", prepare(sys.argv[2])); sys.exit()
if __name__ == "__main__": worker(sys.argv[2], sys.argv[3], sys.argv[4].split(",")) if sys.argv[1:2] == ["worker"] else main()
