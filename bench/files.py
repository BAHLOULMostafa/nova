"""Slope and hillshade from GeoTIFF files, like `gdaldem slope -p` and `gdaldem hillshade`: Nova, GDAL and terrio.

Two made-up maps of 8192 x 8192 cells (30 m, deflate-compressed tiled GeoTIFF): one full, one with 8.6 % missing cells.
1. The whole job: read the file, calculate, write two compressed GeoTIFF files. Each tool as people run it from the shell.
2. The calculation alone, map already in memory, each tool in its own process.
Then the maps are compared with GDAL's. Run with /usr/bin/python3.12 (GDAL). FILES_QUICK=1 uses 1024 x 1024 cells."""
import os, sys, json, subprocess, statistics, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench", ROOT + "/examples"]
WORK = os.environ.get("TMPDIR", ROOT + "/.venv-compare/work") + "/files"; os.makedirs(WORK, exist_ok=True)
SIDE = 1024 if os.environ.get("FILES_QUICK") else 8192; ND = -9999.0; CELL = 30.0; ROUNDS = 3
PY = "/usr/bin/python3.12"; TERRIO = ROOT + "/.venv-compare/small/bin/terrio"; SMALL = ROOT + "/.venv-compare/small/bin/python"
CO = ["-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "NUM_THREADS=ALL_CPUS"]

def make(name, holes):
    """The made-up map of bench/terrain.py, with or without missing cells, as a compressed tiled GeoTIFF."""
    path = f"{WORK}/{name}{SIDE}.tif"
    if os.path.exists(path): return path
    import numpy as np, importlib.util
    from osgeo import gdal, osr
    spec = importlib.util.spec_from_file_location("bench_terrain", ROOT + "/bench/terrain.py"); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    gdal.UseExceptions(); z = T.hills((SIDE, SIDE)); r = np.random.default_rng(4)
    if holes:
        z[r.random(z.shape) < .02] = ND
        for _ in range(40 * (SIDE // 8192 or 1) if SIDE >= 8192 else 4): y, x = r.integers(0, SIDE, 2); z[max(0, y - 150):y + 150, max(0, x - 200):x + 200] = ND
    s = osr.SpatialReference(); s.ImportFromEPSG(32633)
    d = gdal.GetDriverByName("GTiff").Create(path, SIDE, SIDE, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"]); d.SetGeoTransform((500000, CELL, 0, 5000000, 0, -CELL)); d.SetProjection(s.ExportToWkt())
    d.GetRasterBand(1).SetNoDataValue(ND); d.GetRasterBand(1).WriteArray(z); d = None
    return path

def jobs(src, tag):
    """The whole job for each tool: (name, list of commands, extra environment, slope file, hillshade file)."""
    o = f"{WORK}/{tag}"
    return [("GDAL 3.8.4, gdaldem (2 runs)", [["gdaldem", "slope", "-p", "-compute_edges", "-q", *CO, src, o + "_g_slope.tif"], ["gdaldem", "hillshade", "-compute_edges", "-q", *CO, src, o + "_g_hill.tif"]],
             {"GDAL_NUM_THREADS": "ALL_CPUS"}, o + "_g_slope.tif", o + "_g_hill.tif"),
            ("terrio 0.16.1, terrio dem (2 runs)", [[TERRIO, "dem", "slope", "-p", "--compute-edges", "--compress", "DEFLATE", "--tile-size", "256", src, o + "_t_slope.tif"],
                                                   [TERRIO, "dem", "hillshade", "--compute-edges", "--compress", "DEFLATE", "--tile-size", "256", src, o + "_t_hill.tif"]], {}, o + "_t_slope.tif", o + "_t_hill.tif"),
            ("Nova, CPU (examples/terrain.py)", [[PY, ROOT + "/examples/terrain.py", src, o + "_n", "--no-smooth"]], {}, o + "_n_slope.tif", o + "_n_hillshade.tif"),
            ("Nova, GPU (examples/terrain.py --gpu)", [[PY, ROOT + "/examples/terrain.py", src, o + "_m", "--no-smooth", "--gpu"]], {}, o + "_m_slope.tif", o + "_m_hillshade.tif")]

def whole(src, tag):
    got = {}
    for r in range(ROUNDS):
        for name, cmds, env, _, _ in jobs(src, tag)[::-1 if r % 2 else 1]:
            t = time.perf_counter()
            for c in cmds: subprocess.run(c, check=True, capture_output=True, env={**os.environ, **env})
            got.setdefault(name, []).append(time.perf_counter() - t)
    return got

def compare(src, tag):
    """Each tool's maps against GDAL's, inside the map (GDAL treats the outermost ring differently)."""
    import numpy as np
    from osgeo import gdal
    gdal.UseExceptions(); rd = lambda f: gdal.Open(f).ReadAsArray().astype("f8"); i = (slice(1, -1), slice(1, -1)); J = jobs(src, tag)
    gs, gh = rd(J[0][3]), rd(J[0][4]); out = []
    for name, _, _, fs, fh in J[1:]:
        s, h = rd(fs), rd(fh); ms, mg = s == ND, gs == ND; both = ~ms & ~mg
        out.append(f"  {name:38s} same missing cells: {bool((ms == mg)[i].all())}, slope max diff {np.abs(s - gs)[i][both[i]].max():.4f} (percent points), "
                   f"hillshade cells differing {100*(np.abs(h - gh)[i] > 0).mean():.4f} % by at most {int(np.abs(h - gh)[i].max())}")
    return out

def calc_worker(tool, src):
    """The calculation alone, the map in memory; prints the median of 5 runs after 2 warm-up runs."""
    import numpy as np
    if tool == "terrio":
        import terrio as T
        z = T.open_raster(src).read(1); d = T.Raster.from_array(z, transform=(500000, CELL, 0, 5000000, 0, -CELL), crs="EPSG:32633", nodata=ND)
        run = lambda: (T.dem(d, "slope", percent=True, compute_edges=True), T.dem(d, "hillshade", compute_edges=True))
    else:
        from osgeo import gdal
        gdal.UseExceptions(); z = gdal.Open(src).ReadAsArray()
        if tool == "gdal":
            m = gdal.GetDriverByName("MEM").Create("", z.shape[1], z.shape[0], 1, gdal.GDT_Float32); m.SetGeoTransform((500000, CELL, 0, 5000000, 0, -CELL)); m.GetRasterBand(1).WriteArray(z); m.GetRasterBand(1).SetNoDataValue(ND)
            run = lambda: (gdal.DEMProcessing("", m, "slope", format="MEM", slopeFormat="percent", computeEdges=True), gdal.DEMProcessing("", m, "hillshade", format="MEM", computeEdges=True))
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("nova_terrain", ROOT + "/examples/terrain.py"); terrain = importlib.util.module_from_spec(spec); spec.loader.exec_module(terrain)
            mp = terrain.Maps(CELL, False, ND, tool == "nova_gpu"); run = lambda: mp(z)          # prepared once, as a program would (includes a copy of the input and new outputs)
    t = []
    for k in range(7): a = time.perf_counter(); run(); t.append(time.perf_counter() - a)
    print(json.dumps(dict(ms=statistics.median(t[2:]) * 1e3)))

def calc(src):
    got = {}
    for r in range(ROUNDS):
        for name, py, tool in [("GDAL 3.8.4 (one core)", PY, "gdal"), ("terrio 0.16.1 (all cores)", SMALL, "terrio"), ("Nova, CPU", PY, "nova_cpu")][::-1 if r % 2 else 1]:
            p = subprocess.run([py, __file__, "worker", tool, src], capture_output=True, text=True)
            if p.returncode: print(f"  {name} failed: {p.stderr.strip().splitlines()[-1][:300]}"); continue
            got.setdefault(name, []).append(json.loads(p.stdout.strip().splitlines()[-1])["ms"] / 1e3)
    return got

def show(title, got, unit):
    print(f"\n{title}"); best = min(statistics.median(v) for v in got.values())
    for name, v in sorted(got.items(), key=lambda q: statistics.median(q[1])):
        m = statistics.median(v); f = (lambda x: f"{x:.2f} s") if unit == "s" else (lambda x: f"{x*1e3:.1f} ms")
        print(f"  {name:38s} {f(m):>10s}   {m/best:5.2f}x the best   (rounds {', '.join(f(x) for x in v)})")
    sys.stdout.flush()

def main():
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for tag, holes in (("full", False), ("holes", True)):
        src = make(f"dem_{tag}", holes)
        from osgeo import gdal
        z = gdal.Open(src).ReadAsArray(); what = f"{SIDE} x {SIDE} cells, " + (f"{100*(z == ND).mean():.1f} % missing" if holes else "no missing cells"); del z
        show(f"slope and hillshade, whole job with GeoTIFF files, {what}", whole(src, tag), "s")
        print("\n".join(compare(src, tag)))
        show(f"slope and hillshade, calculation only (map in memory), {what}", calc(src), "ms")
    v = subprocess.run([TERRIO, "--version"], capture_output=True, text=True).stdout.strip()
    print(f"\nGDAL {gdal.__version__} (gdaldem; GDAL_NUM_THREADS=ALL_CPUS for reading and compressing), {v}, Nova (examples/terrain.py, tiles of 4096)")

if __name__ == "__main__": calc_worker(sys.argv[2], sys.argv[3]) if sys.argv[1:2] == ["worker"] else main()
