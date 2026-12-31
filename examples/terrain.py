"""Slope and hillshade maps from elevation data, with examples/terrain.nova.

    python3 examples/terrain.py                          a made-up landscape, saved as hillshade.pgm and slope.pgm in the current folder
    python3 examples/terrain.py heights.tif out          your own elevation file, saved as out_slope.tif and out_hillshade.tif (needs GDAL for Python)

Options:
    --gpu         use the graphics card
    --no-smooth   skip the smoothing; the maps then equal "gdaldem slope -p -compute_edges" and "gdaldem hillshade -compute_edges"
    --cell=30     the size of a cell in metres (needed when the file uses degrees)
    --tile=4096   work on tiles of at most this many rows and columns, so maps larger than memory work too

Cells without data (the file's nodata value, or NaN) stay without data: slope gets -9999 and hillshade gets 0, like GDAL.
Tiles overlap by a few cells, so the result is the same as when the whole map is done at once."""
import math, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova, nova_tiles

SLOPE_NODATA, LIGHT_NODATA = -9999.0, 0

def sun(azimuth=315, altitude=45):
    """The direction of the light: east, north, up. Azimuth 315 means that it comes from the north-west."""
    a, h = math.radians(azimuth), math.radians(altitude); return math.sin(a)*math.cos(h), math.cos(a)*math.cos(h), math.sin(h)

class Maps:
    """Calculates slope (percent) and light (1 to 255) for arrays of heights. The first row is the most northern."""
    def __init__(self, cell, smooth=True, nodata=None, gpu=False):
        self.cell, self.nodata = cell, nodata; self.kind = "terrain" if smooth else "relief"
        self.missing = nodata is not None
        if self.missing and math.isnan(nodata): self.nodata = float(np.finfo(np.float32).min)      # NaN can't be compared, so it is replaced by a value no map uses
        run = nova.load(ROOT + "/examples/terrain.nova")[self.kind + "_nodata" * self.missing]
        self.reach = max(map(max, nova_tiles.reach(run.P).halo.values()))        # how far a result looks: slope 1 cell, smoothing 2 more
        if gpu: import nova_gpu; run = nova_gpu.GpuPipeline(nova_gpu.Gpu(), run.P)
        self.run = run
    def __call__(self, z):
        z = np.array(z, dtype="f4")              # a copy, so the caller's array stays unchanged
        if self.missing and self.nodata == float(np.finfo(np.float32).min): z[np.isnan(z)] = self.nodata
        slope, light = np.zeros_like(z), np.zeros_like(z)
        self.run(z, self.cell, *sun(), *((self.nodata,) if self.missing else ()), slope, light); return slope, light

def maps(z, cell, gpu=False, smooth=True, nodata=None):
    """For a whole array in memory. Returns slope and light."""
    return Maps(cell, smooth, nodata, gpu)(z)

def tiles(H, W, size):
    for y in range(0, H, size):
        for x in range(0, W, size): yield y, x, min(size, H - y), min(size, W - x)

def by_tiles(m, H, W, size, read, write):
    """read(y, x, h, w) gives heights; write(y, x, slope, light) stores results. Each tile is read with a border of m.reach cells,
    so its results are complete. Returns the time spent calculating, in seconds."""
    r = m.reach; work = 0
    for y, x, h, w in tiles(H, W, size):
        y0, x0 = max(0, y - r), max(0, x - r); y1, x1 = min(H, y + h + r), min(W, x + w + r)
        z = read(y0, x0, y1 - y0, x1 - x0); s = time.perf_counter(); slope, light = m(z); work += time.perf_counter() - s
        core = (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w)); write(y, x, slope[core], light[core])
    return work

def maps_file(src, out, cell=None, smooth=True, gpu=False, tile=4096):
    """Reads an elevation GeoTIFF (or any file GDAL reads) tile by tile and writes {out}_slope.tif and {out}_hillshade.tif."""
    from osgeo import gdal
    gdal.UseExceptions(); gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")       # all CPU cores read and compress
    d = gdal.Open(src); band = d.GetRasterBand(1); g = d.GetGeoTransform(); H, W = d.RasterYSize, d.RasterXSize
    if cell is None:
        if d.GetSpatialRef() and d.GetSpatialRef().IsGeographic(): sys.exit("this file uses degrees: add --cell=... with the size of a cell in metres, or change its projection first")
        if abs(abs(g[1]) - abs(g[5])) > 1e-9 * abs(g[1]): print("warning: the cells are not square; the east-west size is used")
        cell = abs(g[1])
    m = Maps(cell, smooth, band.GetNoDataValue(), gpu); outs = []
    for name, ty, nd in (("slope", gdal.GDT_Float32, SLOPE_NODATA), ("hillshade", gdal.GDT_Byte, LIGHT_NODATA)):        # like GDAL: hillshade as whole numbers 1 to 255
        o = gdal.GetDriverByName("GTiff").Create(f"{out}_{name}.tif", W, H, 1, ty, ["COMPRESS=DEFLATE", "TILED=YES", "NUM_THREADS=ALL_CPUS", "BIGTIFF=IF_SAFER"])
        o.SetGeoTransform(g); o.SetProjection(d.GetProjection()); o.GetRasterBand(1).SetNoDataValue(nd); outs.append(o)
    def write(y, x, slope, light): outs[0].GetRasterBand(1).WriteArray(slope, x, y); outs[1].GetRasterBand(1).WriteArray(np.rint(light).astype("u1"), x, y)
    t = time.perf_counter(); work = by_tiles(m, H, W, tile, lambda y, x, h, w: band.ReadAsArray(x, y, w, h), write); outs = None
    n = len(list(tiles(H, W, tile))); print(f"{H} x {W} cells in {n} tile{'s' * (n > 1)} on the {'GPU, with copies' if gpu else 'CPU'}: {(time.perf_counter() - t):.2f} s in all, of which {work*1e3:.0f} ms calculating")
    for name in ("slope", "hillshade"): print("saved", f"{out}_{name}.tif")

if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if not a.startswith("--")]; opt = lambda k, f: next((f(a[len(k) + 3:]) for a in sys.argv if a.startswith(f"--{k}=")), None)
    gpu, smooth = "--gpu" in sys.argv, "--no-smooth" not in sys.argv
    if files: maps_file(files[0], files[1] if len(files) > 1 else "terrain", opt("cell", float), smooth, gpu, opt("tile", int) or 4096)
    else:
        r = np.random.default_rng(3); n = 1024; y, x = np.mgrid[:n, :n]/n; z = np.zeros((n, n))
        for k in range(40): f = 2*math.pi*1.13**k; a, p = r.random(2)*2*math.pi; z += 500/1.13**k*np.sin(f*(x*math.cos(a) + y*math.sin(a)) + p + z/900)
        t = time.perf_counter(); slope, light = maps(z, opt("cell", float) or 30., gpu, smooth); print(f"{n} x {n} cells: {(time.perf_counter() - t)*1e3:.0f} ms")
        for name, a in (("slope", np.clip(slope*2.55, 0, 255)), ("hillshade", light)):
            with open(name + ".pgm", "wb") as f: f.write(b"P5 %d %d 255\n" % (n, n) + a.astype("u1").tobytes())
            print("saved", name + ".pgm")
