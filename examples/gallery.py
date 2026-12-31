"""Pictures of Nova's results on real data, for examples/README.md and the website: python3 examples/gallery.py
Every picture is calculated here by Nova (CPU), from the data prepared by the benchmarks in .venv-compare/work:
  realdem/alps_utm30.npy   Copernicus GLO-30 around Mont Blanc (bench/geo.py, GEO_DEM)
  lidar_ign.npz            IGN LiDAR HD tile LHD_0940_6539 (python3 bench/lidar.py ign prepare)
  lidar_autzen.npz         PDAL's Autzen cloud (python3 bench/lidar.py autzen prepare)
  s2/alps8192.npz          Sentinel-2, Copernicus DEM and ESA WorldCover on one grid (bench/realraster.py)
Writes JPEG maps and PNG charts to website/images/. Colours: one hue from light to dark for amounts, blue to red through grey for signed values, grey for shading."""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/examples"]
import nova, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
W_ = ROOT + "/.venv-compare/work"; OUT = ROOT + "/website/images"; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": INK2, "axes.spines.top": False, "axes.spines.right": False})
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
GREENS = LinearSegmentedColormap.from_list("greens", ["#f1f8ee", "#c7e6bd", "#8fcc80", "#4fae4a", "#1f8a2f", "#0b6421", "#063f14"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fff1e8", "#fdd0b4", "#f9a676", "#f47230", "#d3561a", "#a33e0f", "#6e2806"])
SIGNED = LinearSegmentedColormap.from_list("signed", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6a8a8", "#ec4647", "#8e1b1c"])
GREY = plt.get_cmap("gray"); ND = -9999.0
SUN = (-0.5, 0.5, 0.7071068)          # light from the north-west, 45 degrees high (examples/terrain.py: sun())

def block(a, k, how=np.nanmean):
    """a smaller picture: the mean (or max) of each k x k block"""
    H, W = (a.shape[0]//k)*k, (a.shape[1]//k)*k
    return how(a[:H, :W].reshape(H//k, k, W//k, k), axis=(1, 3))
def save(fig, name, note, left=None):
    """left: where the credit line starts, as a share of the figure's width (default: under the first picture or chart)"""
    import textwrap
    x = fig.axes[0].get_position().x0 if left is None else left
    fig.text(x, -0.005, textwrap.fill(note, int(17 * fig.get_figwidth() * (1 - x))), fontsize=6.5, color=INK2, ha="left", va="top")
    kw = dict(pil_kwargs={"quality": 82, "optimize": True}) if name.endswith(".jpg") else {}
    fig.savefig(f"{OUT}/{name}", dpi=150, bbox_inches="tight", pad_inches=0.08, facecolor="white", **kw); plt.close(fig); print("wrote", name, os.path.getsize(f"{OUT}/{name}")//1024, "KB")
def picture(a, cmap, name, title, label, note, vmin=None, vmax=None, bar=True, missing=None, under=None):
    fig, ax = plt.subplots(figsize=(6.2, 6.2 * a.shape[0] / a.shape[1] + (0.35 if bar else 0.05)))
    m = np.ma.masked_invalid(a); c = cmap.copy() if hasattr(cmap, "copy") else cmap; c.set_bad(missing or "#d9d9d9")
    if under: c.set_under(under)
    im = ax.imshow(m, cmap=c, vmin=vmin, vmax=vmax, interpolation="nearest"); ax.set_axis_off(); ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=6)
    if bar:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.025, aspect=40); cb.set_label(label, color=INK2, fontsize=8.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=2)
    save(fig, name, note)
def shade(z, cell, nodata=None):
    """Nova's hillshade (examples/terrain.nova); returns slope (percent) and light (0 to 255)"""
    z = np.ascontiguousarray(z, "f4"); s, l = np.zeros_like(z), np.zeros_like(z); T = nova.load(ROOT + "/examples/terrain.nova")
    if nodata is None: T["relief"](z, float(cell), *SUN, s, l)
    else: T["relief_nodata"](z, float(cell), *SUN, float(nodata), s, l)
    return s, l

def plain(light, name, size=900):
    """a shaded picture without title or legend, for the website's slider (missing cells grey)"""
    from PIL import Image
    a = np.nan_to_num(light, nan=246.0).clip(0, 255).astype("u1"); Image.fromarray(a).resize((size, round(size * a.shape[0] / a.shape[1])), Image.LANCZOS).save(f"{OUT}/{name}", quality=82, optimize=True)
    print("wrote", name, os.path.getsize(f"{OUT}/{name}")//1024, "KB")

def terrain():
    z = np.ascontiguousarray(np.load(W_ + "/realdem/alps_utm30.npy").astype("f4")[300:1500, 700:1900])
    s, l = shade(z, 30.0)
    picture(l, GREY, "terrain-hillshade.jpg", "Hillshade, Mont Blanc massif (30 m cells)", "", "Nova examples/terrain.nova on Copernicus GLO-30. © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA", 0, 255, bar=False)
    picture(np.degrees(np.arctan(s/100)), BLUES, "terrain-slope.jpg", "Slope, Mont Blanc massif", "slope (degrees)", "Nova examples/terrain.nova on Copernicus GLO-30 (see the hillshade for the credit)", 0, 60)
    t = np.zeros_like(z), np.zeros_like(z), np.zeros_like(z); nova.load(ROOT + "/examples/analysis.nova")["curvatures"](z, 30.0, *t)
    # a 15 x 15 km part at full resolution, over the hillshade, so that valleys and ridges can be recognised
    k, sl = t[0][350:850, 450:950], l[350:850, 450:950]; v = float(np.percentile(np.abs(k), 98))
    fig, ax = plt.subplots(figsize=(6.2, 6.55)); ax.imshow(sl, cmap=GREY, vmin=0, vmax=255, interpolation="nearest")
    im = ax.imshow(k, cmap=SIGNED, vmin=-v, vmax=v, alpha=0.72, interpolation="nearest"); ax.set_axis_off()
    ax.set_title("Curvature over the hillshade, 15 x 15 km near Mont Blanc", loc="left", fontsize=10.5, pad=6)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.025, aspect=40); cb.set_label("total curvature, 1/100 m (negative: valleys, positive: ridges)", color=INK2, fontsize=8.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=2)
    save(fig, "terrain-curvature.jpg", f"Nova examples/analysis.nova on Copernicus GLO-30, 30 m cells (see the hillshade for the credit). The 2 % of cells beyond ±{v:.1f} have the end colours")

def lidar():
    f = np.load(W_ + "/lidar_ign.npz"); X0, Y0, cell, H, W = f["geo"][:5]; H, W = int(H), int(W)
    o = [np.zeros((H, W), "f4") for _ in range(4)]; nova.load(ROOT + "/examples/lidar.nova")["surfaces"](f["p"], f["cls"], 0.0, 0.0, float(cell), ND, *o); dsm, dtm, chm, dens = o
    note = "Nova examples/lidar.nova, 52.96 million points, cells of 0.5 m. LiDAR HD © IGN (Etalab Open Licence 2.0), tile LHD_0940_6539 near Annecy"
    _, l = shade(dsm, cell, ND); l = np.where(dsm == ND, np.nan, l); plain(l, "slider-dsm.jpg")
    picture(block(l, 2), GREY, "lidar-dsm.jpg", "Surface model (highest point per cell), shaded", "", note, 0, 255, bar=False)
    _, l = shade(dtm, cell, ND); l = np.where(dtm == ND, np.nan, l); plain(l, "slider-dtm.jpg")
    picture(block(l, 2), GREY, "lidar-dtm.jpg", "Ground model (lowest ground point per cell), shaded", "", note + ". Grey: no ground point", 0, 255, bar=False)
    picture(block(np.where(chm == ND, np.nan, chm), 2, np.nanmax), GREENS, "lidar-chm.jpg", "Canopy height (surface minus ground)", "height above ground (m); grey: no ground point in the cell (mostly roofs)", note, 0, 30)
    picture(block(dens, 2), BLUES, "lidar-density.jpg", "Point density", "points per m²", note, 0, float(np.percentile(dens, 99)))

def c2c():
    import nearest
    f = np.load(W_ + "/lidar_autzen.npz"); maxd = float(f["geo"][7]); pa, pb = f["pa"], f["pb"]; d = nearest.Nearest()(pa, pb, max_dist=maxd)
    cell = 6.0; x, y = pa[:, 0], pa[:, 1]; c = ((x - x.min())//cell).astype(int); r = ((y.max() - y)//cell).astype(int); H, W = r.max() + 1, c.max() + 1; k = r*W + c
    fin = np.isfinite(d); s = np.bincount(k[fin], d[fin], minlength=H*W); n = np.bincount(k[fin], minlength=H*W); allp = np.bincount(k, minlength=H*W)
    m = np.where(n > 0, s/np.maximum(n, 1), np.nan).reshape(H, W); m[(allp == 0).reshape(H, W)] = np.nan
    far = ((allp > 0) & (n == 0)).reshape(H, W); img = ORANGES(np.clip(np.nan_to_num(m)/2.0, 0, 1)); img[far] = matplotlib.colors.to_rgba("#9c9c9c"); img[(allp == 0).reshape(H, W)] = (1, 1, 1, 1)
    fig, ax = plt.subplots(figsize=(6.2, 6.2*H/W + 0.6)); ax.imshow(img, interpolation="nearest"); ax.set_axis_off()
    ax.set_title(f"Distance from flight line 7330 to the nearest point of line 7331", loc="left", fontsize=10.5, pad=6)
    sm = plt.cm.ScalarMappable(cmap=ORANGES, norm=plt.Normalize(0, 2)); cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.045, pad=0.025, aspect=40)
    cb.set_label(f"mean distance per 6 ft cell (ft); grey: no point of line 7331 within {maxd:g} ft", color=INK2, fontsize=8.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=2)
    save(fig, "c2c-autzen.jpg", f"Nova examples/nearest.py (exact, max_dist={maxd:g} ft), {len(pa):,} against {len(pb):,} points. PDAL's Autzen sample cloud")

NAMES = {10: "Trees", 20: "Shrubs", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare rock and soil", 70: "Snow and ice", 80: "Water", 90: "Wetland", 100: "Moss and lichen"}
S2NOTE = "Contains modified Copernicus Sentinel data 2024 (15 September). ESA WorldCover 2021 (CC BY 4.0). Copernicus GLO-30 elevation"
def zonal():
    f = np.load(W_ + "/s2/alps8192.npz"); z, zone, red, nir = f["z"], f["zone"], f["red"], f["nir"]; Z = nova.load(ROOT + "/examples/zonal.nova")
    n, tot, lo, hi = np.zeros(101, "i4"), np.zeros(101), np.zeros(101, "f4"), np.zeros(101, "f4"); Z["zonal_stats"](zone, z, ND, n, tot, lo, hi)
    vn, vt, vl, vh = np.zeros(101, "i4"), np.zeros(101), np.zeros(101, "f4"), np.zeros(101, "f4"); Z["ndvi_by_zone"](red, nir, zone, vn, vt, vl, vh)
    keep = [k for k in NAMES if n[k] >= 10000]; keep.sort(key=lambda k: tot[k]/n[k])
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    for ax, vals, title, unit in ((axs[0], [tot[k]/n[k] for k in keep], "Mean elevation", "m"), (axs[1], [vt[k]/vn[k] for k in keep], "Mean NDVI", "")):
        ax.barh(range(len(keep)), vals, color=BLUE, height=0.62); ax.set_title(title, loc="left", fontsize=10); ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        for i, v in enumerate(vals): ax.text(v + (max(vals)*0.015 if v >= 0 else -max(vals)*0.015), i, f"{v:,.0f} {unit}".strip() if unit else f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5, color=INK)
        ax.set_xlim(min(0, min(vals)*1.3), max(vals)*1.22); ax.axvline(0, color=INK2, linewidth=0.6)
    axs[0].set_yticks(range(len(keep))); axs[0].set_yticklabels([f"{NAMES[k]} ({n[k]/1e6:.1f} M cells)" for k in keep])
    fig.suptitle("By land-cover class, 8192 x 8192 cells of 10 m (67 million cells) in the Alps", x=0.01, ha="left", fontsize=10.5); fig.tight_layout()
    save(fig, "zonal-classes.png", left=0.01, note="Nova examples/zonal.nova: zonal_stats and ndvi_by_zone (NDVI from the 16-bit bands in the same pass). " + S2NOTE)
    v = np.zeros(z.shape, "f4"); nova.load(ROOT + "/examples/geo.nova")["ndvi_map"](red, nir, v); v = np.where(v == ND, np.nan, v)
    picture(block(v, 8), GREENS, "ndvi-alps.jpg", "Vegetation index (NDVI), Alps around Mont Blanc", "NDVI; grey: below 0 (water, snow and ice)", "Nova examples/geo.nova (ndvi_map) from the 16-bit bands. " + S2NOTE, 0, 0.9, missing="#9c9c9c", under="#9c9c9c")
    B = 500; c = np.zeros(B, "i4"); Z["histogram"](z, 0.0, 10.0, c); e = np.arange(B)*10.0; used = np.nonzero(c)[0]; a, b = used.min(), used.max() + 1
    fig, ax = plt.subplots(figsize=(8.6, 2.9)); ax.bar(e[a:b], c[a:b]/1e3, width=10.0, align="edge", color=BLUE, linewidth=0)
    ax.set_title("Elevation histogram, 67 million cells, bins of 10 m", loc="left", fontsize=10.5); ax.set_xlabel("elevation (m)"); ax.set_ylabel("thousand cells"); ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    save(fig, "histogram-alps.png", "Nova examples/zonal.nova (histogram). Copernicus GLO-30, bilinear to 10 m")

def speed():
    """the article's speed charts, as PNG"""
    import subprocess
    for f in ("realdata",):
        subprocess.run(["pdftoppm", "-png", "-r", "140", "-singlefile", f"{ROOT}/paper/figures/{f}.pdf", f"{OUT}/speed-{f}"], check=True); print("wrote", f"speed-{f}.png")

def colab():
    """the maps, charts and tables of bench/geospatial_benchmark.ipynb, as it was run on Google Colab: website/images/colab-*, paper/figures/colab-*.jpg and paper/results/colab-t4.txt"""
    import base64, io, json
    from PIL import Image
    cells = json.load(open(ROOT + "/bench/geospatial_benchmark.ipynb"))["cells"]; text, pics = [], []
    for c in cells:
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}): pics.append(Image.open(io.BytesIO(base64.b64decode(o["data"]["image/png"]))))
            elif (t := "".join(o.get("text", []))) and not t.startswith("Writing"): text.append(t.strip("\n"))
    names = ["colab-toubkal", "colab-rasters-cpu", "colab-rasters-gpu", "colab-autzen", "colab-points-cpu", "colab-points-gpu"]
    if len(pics) != len(names): sys.exit(f"expected {len(names)} pictures in the notebook, found {len(pics)}: run it again on a computer with a GPU")
    for n, p in zip(names, pics):
        im = Image.new("RGB", p.size, "white"); im.paste(p, mask=p.convert("RGBA").getchannel("A")); maps = n in ("colab-toubkal", "colab-autzen")
        im.save(f"{OUT}/{n}.jpg", quality=88, optimize=True) if maps else im.quantize(64).save(f"{OUT}/{n}.png", optimize=True)
        if maps: im.save(f"{ROOT}/paper/figures/{n}.jpg", quality=88, optimize=True)
        print("wrote", n, im.size)
    open(ROOT + "/paper/results/colab-t4.txt", "w").write("Output of bench/geospatial_benchmark.ipynb on Google Colab\n\n" + "\n\n".join(text) + "\n"); print("wrote colab-t4.txt")

def data():
    """website/data.js: every measured time of the main tasks, read from paper/results/ (as the article's tables), for the website's chart"""
    import json, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, ROOT + "/paper"); import figures as F
    li, la = F.parse("lidar-ign.txt"), F.parse("lidar-autzen.txt"); zo = F.add_terrio(F.parse("zonal-alps.txt"), "terrio-zonal-alps.txt")
    ge = F.add_terrio(F.parse("geo-terrain.txt"), "terrio-geo.txt"); ga = F.add_terrio(F.parse("geo-alps.txt"), "terrio-geo-alps.txt")
    an = F.add_terrio(F.parse("analysis-alps.txt"), "terrio-analysis-alps.txt"); S8, SA = "8192 x 8192 cells", "2492 x 2492 cells"
    co = F.parse("lidar-ign-copies.txt"); rd = {**F.parse("lidar-read-ign.txt"), **F.parse("lidar-read-autzen.txt")}
    tasks = [("LiDAR, IGN tile: 53 M points, from NumPy arrays to NumPy results (GPU copies included)",
              [("Points to raster, with copies", co[("grid", "ign")]), ("Surface, ground, canopy height, density, with copies", co[("surfaces", "ign")]),
               ("Height above ground, with copies", co[("hag", "ign")])]),
             ("Reading LAZ files", [("Read the IGN tile (53 M points)", rd[("read", "ign")]), ("Read Autzen (10.7 M points)", rd[("read", "autzen")])]),
             ("LiDAR, IGN tile: 53 M points, data already in place (GPU tools without their copies)", [("Points to raster (min, max, mean, count)", li[("grid", "ign")]), ("Surface, ground, canopy height, density", li[("surfaces", "ign")]),
                                              ("Height above ground", li[("hag", "ign")]), ("Distance between flight lines (5.8 M vs 8.3 M points)", li[("c2c", "ign")])]),
             ("LiDAR, Autzen: 10.7 M points", [("Points to raster (min, max, mean, count)", la[("grid", "autzen")]), ("Surface, ground, canopy height, density", la[("surfaces", "autzen")]),
                                               ("Height above ground", la[("hag", "autzen")]), ("Distance between flight lines (1.4 M vs 1.5 M points)", la[("c2c", "autzen")])]),
             ("Sentinel-2 and land cover, Alps: 8192 x 8192 cells", [("Statistics by land-cover class", zo[("zonal", S8)]), ("NDVI statistics by land-cover class", zo[("ndvi_zonal", S8)]),
                                                                    ("Elevation histogram", zo[("histogram", S8)])]),
             *[(f"Equal threads for every tool: {what}, CPU", [(f"{lab}, {n} thread{'s' if n > 1 else ''}", {("Nova, CPU" if t == "Nova" else t): v for t, v in c[(k, n)].items()}) for k, lab in rows for n in (1, 4, 8)])
               for what, c, rows in (("LiDAR, IGN tile, 53 M points", F.parse_cores("lidar-cores-ign.txt"), [(k, l.replace("C2C", "Distance")) for k, l in F.LCORES]),
                                     ("terrain, 8192 x 8192 cells, new output arrays in each call", {k: {t: v for t, v in d.items() if "reusing" not in t} for k, d in F.parse_cores("cores-8192-new-arrays.txt").items()}, [(F.CORES[0][0], "Slope and hillshade")]),
                                     ("terrain, 8192 x 8192 cells, Nova and Numba reuse their arrays", F.parse_cores(), [(F.CORES[0][0], "Slope and hillshade"), (F.CORES[1][0], "Slope and hillshade, 8.6 % missing"), (F.CORES[2][0], "Aspect, TRI, TPI, roughness")]))],
             ("Terrain like gdaldem: 8192 x 8192 cells", [(n, ge[(k, S8)]) for n, k in (("Aspect", "aspect"), ("TRI (Riley)", "tri"), ("TPI", "tpi"), ("Roughness", "roughness"),
                                                                                         ("Aspect, TRI, TPI and roughness together", "all four"), ("NDVI from 16-bit bands", "ndvi"))]),
             ("Real DEM, Alps: 2492 x 2492 cells of 30 m", [(n, ga[(k, SA)]) for n, k in (("Aspect", "aspect"), ("TRI (Riley)", "tri"), ("Aspect, TRI, TPI and roughness together", "all four"))]
                                                         + [(n, an[(k, SA)]) for n, k in (("Focal statistics 5 x 5 (mean, min, max)", "focal"), ("Downsampling 2 x 2", "downsample"),
                                                            ("Upsampling 2x (bilinear)", "upsample"), ("D8 flow direction", "d8"), ("Curvature (total, profile, plan)", "curvature"),
                                                            ("Weighted-overlay suitability", "suitability"))])]
    out = [{"group": g, "tasks": [{"name": n, "times": [{"tool": F.short(t), "ms": v, "gpu": F.is_gpu(t), "nova": t.startswith("Nova")} for t, v in sorted(d.items(), key=lambda q: q[1])]}
                                  for n, d in rows]} for g, rows in tasks]
    co = F.parse_colab()          # bench/geospatial_benchmark.ipynb: the CPU tools next to the GPU tools with their copies, then the GPU tools with the data in place
    for part, what in (("rasters", "rasters around Toubkal, Morocco"), ("points", "LiDAR, Autzen, 10.7 M points")):
        cpu, gpu = co[part, "cpu"], co[part, "gpu"]; row = lambda d, dev, end="": [{"tool": t + end if t != "Nova" else f"Nova, {dev}{end}", "ms": v, "gpu": dev == "GPU", "nova": t == "Nova"} for t, v in d.items()]
        by_time = lambda r: sorted(r, key=lambda x: x["ms"])
        out.append({"group": f"Google Colab (2 CPU threads, Tesla T4), {what}; GPU copies included", "tasks": [{"name": k, "times": by_time(row(d, "CPU") + row(gpu.get(k + " + copies", {}), "GPU", " (with copies)"))} for k, d in cpu.items()]})
        out.append({"group": f"Google Colab (Tesla T4), {what}; data already on the GPU", "tasks": [{"name": k + ", data in place", "times": by_time(row(d, "GPU"))} for k, d in gpu.items() if "copies" not in k]})
    # the same programs on several GPUs (bench/gpus.py): the median of the rounds. "machine" marks these groups for the table below the chart
    names = dict(prepare="Image preparation, 3840 x 2160", edges="Edge detection, 3840 x 2160", terrain="Smoothing, slope and hillshade, 8192 x 8192", maps="Aspect, TRI, TPI and roughness, 8192 x 8192", points="20 million points to 4 rasters", matmul="Matrix multiplication, 4096 x 4096")
    for f, gpu, where in (("quadro-rtx-3000", "Quadro RTX 3000", "laptop"), ("rtx-4090", "RTX 4090", "rented"), ("a100", "A100", "rented")):
        ms = json.load(open(f"{ROOT}/paper/results/gpus-{f}.json"))["ms"]
        out.append({"group": f"Same programs on three GPUs: {gpu} ({where}), data already on the GPU", "machine": gpu,
                    "tasks": [{"name": n, "times": sorted(({"tool": t, "ms": round(float(np.median(v)), 3), "gpu": True, "nova": t.startswith("Nova")} for t, v in ms[k].items()), key=lambda x: x["ms"])} for k, n in names.items()]})
    open(f"{ROOT}/website/data.js", "w").write("// made by examples/gallery.py data, from paper/results/: time per call in ms\nconst SPEED = " + json.dumps(out, indent=1) + ";\n")
    print("wrote data.js,", sum(len(g["tasks"]) for g in out), "tasks")

if __name__ == "__main__":
    todo = sys.argv[1:] or ["terrain", "lidar", "c2c", "zonal", "speed", "colab", "data"]
    for t in todo: globals()[t]()
