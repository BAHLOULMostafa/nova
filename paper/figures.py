"""Charts for the article, made only from the benchmark output files in paper/results/ (as printed by bench/*.py).
Run: .venv-compare/small/bin/python paper/figures.py   ->   paper/figures/*.pdf"""
import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES, OUT = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
NOVA, OTHER, INK, INK2, GRID = "#257de0", "#a3a3a3", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def parse(name):
    """{(task, size): {tool: ms}} from a results file. Blocks start with 'task, size' and list '  tool   12.3 ms ...'."""
    out, cur = {}, None
    for line in open(os.path.join(RES, name)):
        m = re.match(r"^(\S[^,]*), (.+?)\s*$", line)
        if m and not line.startswith(" ") and "plugged" not in line: cur = (m.group(1), m.group(2)); out[cur] = {}; continue
        m = re.match(r"^  (.+?)\s{2,}([\d.]+) ms", line)
        if m and cur: out[cur][m.group(1).strip()] = float(m.group(2))
    return out

def short(tool):
    """Shorter tool names for the charts; the full names are in the tables."""
    for a, b in [(" (grid, with copies to and from the GPU)", " (grid, with copies)"), (" (grid search, with copies)", " (with copies)"), (" (grid search, examples/nearest.py)", ""),
                 (", 8 threads with their own grids", ""), (", 8 threads with their own tables", ""), ("terrio grid, bin mode (as PDAL writers.gdal)", "terrio grid"),
                 ("terrio grid max, count, ground filter + grid min, NumPy for CHM", "terrio 2 grids, filter"), ("terrio zonal_stats (polygons of each class, made before)", "terrio zonal_stats"),
                 (" sum_labels, minimum, maximum", ""), ("GDAL GetHistogram (in-memory raster)", "GDAL GetHistogram"), ("compute_point_cloud_distance, KD-tree", "KD-tree"),
                 ("nearest-neighbour search, with building the index", "index included"), (", all cores (with building the tree)", " (all cores)"),
                 (" (transform, then crop: returns the points inside)", ""), (", array expressions", ""), ("SciPy ndimage (uniform, minimum and maximum filters)", "SciPy ndimage"),
                 ("OpenCV (blur, erode and dilate)", "OpenCV"), ("CuPy, cupyx.scipy.ndimage filters", "CuPy ndimage"), (" (total only)", ""),
                 ("gdaldem slope, then gdal_calc.py", "gdaldem + gdal_calc"), ("gdal_calc.py, 4 runs", "gdal_calc (4 runs)"), ("pysheds flowdir (64-bit)", "pysheds"),
                 ("gdal_calc.py (reads 2 GeoTIFF files)", "gdal_calc (from files)"), (" (points [N, 3] f32 + classes)", ""),
                 ("terrio read_points (a point cloud with every field, no f32 points)", "terrio read_points"), ("laspy.read + NumPy", "laspy + lazrs, NumPy"),
                 (" (with building its point cloud)", " + cloud"), ("terrio read_points + NumPy (points [N, 3] f32 + classes; one core)", "terrio read_points (one core)"),
                 ("terrio read_points in 8 threads, one strip each", "terrio, 8 threads over strips")]:
        tool = tool.replace(a, b)
    return tool

def panels(data, keys, titles, fname, cols=2, width=7.0, skip=(), bar=0.22):
    rows = (len(keys) + cols - 1)//cols; n = max(len([t for t in data[k] if not any(s in t for s in skip)]) for k in keys)
    fig, axs = plt.subplots(rows, cols, figsize=(width, rows*(bar*n + 0.6)), squeeze=False)
    for ax, k, title in zip(axs.flat, keys, titles):
        items = sorted(((t, v) for t, v in data[k].items() if not any(s in t for s in skip)), key=lambda q: q[1])
        names = [short(t) for t, _ in items][::-1]; vals = [v for _, v in items][::-1]; cols_ = [NOVA if t.startswith("Nova") else OTHER for t, _ in items][::-1]
        ax.barh(range(len(vals)), vals, color=cols_, height=0.62, edgecolor="white", linewidth=1)
        ax.set_xscale("log"); ax.set_yticks(range(len(vals))); ax.set_yticklabels(names)
        for i, v in enumerate(vals): ax.text(v*1.08, i, (f"{v:.2f}" if v < 10 else f"{v:.0f}") + " ms", va="center", fontsize=6.5, color=INK)
        ax.set_xlim(min(vals)/2, max(vals)*12); ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.tick_params(axis="y", length=0)
        for lab in ax.get_yticklabels():
            if lab.get_text().startswith("Nova"): lab.set_fontweight("bold")
    for ax in list(axs.flat)[len(keys):]: ax.axis("off")
    fig.supxlabel("time per call, ms (log scale, lower is better)", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname)); plt.close(fig); print("wrote", fname)

GPU_WORDS = ("GPU", "CuPy")
def is_gpu(tool): return any(w in tool for w in GPU_WORDS)
def tex(s): return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")
def fmt(v): return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"

def summary(data, rows, fname, gdal_words=("gdal", "GDAL")):
    """One line per task: Nova CPU, Nova GPU, the fastest other CPU tool, the fastest other GPU tool, GDAL; and Nova's speed-up over each."""
    L = [r"\begin{tabular}{l r r l r l r r}", r"\toprule",
         r"Task & \multicolumn{2}{c}{Nova (ms)} & \multicolumn{2}{c}{Fastest other, CPU (ms)} & \multicolumn{2}{c}{Fastest other, GPU (ms)} & GDAL (ms) \\",
         r" & CPU & GPU & & & & & \\", r"\midrule"]
    for label, key in rows:
        if key not in data: continue
        d = data[key]; nc = min((v for t, v in d.items() if t.startswith("Nova, CPU")), default=None); ng = min((v for t, v in d.items() if t.startswith("Nova, GPU")), default=None)
        oc = min(((v, t) for t, v in d.items() if not t.startswith("Nova") and not is_gpu(t)), default=None); og = min(((v, t) for t, v in d.items() if not t.startswith("Nova") and is_gpu(t)), default=None)
        gd = min((v for t, v in d.items() if any(w in t for w in gdal_words)), default=None)
        c = lambda x: fmt(x) if x is not None else "--"
        L.append(f"{tex(label)} & {c(nc)} & {c(ng)} & {tex(short(oc[1])) if oc else '--'} & {c(oc[0] if oc else None)} & {tex(short(og[1])) if og else '--'} & {c(og[0] if og else None)} & {c(gd)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "tables", fname), "w").write("\n".join(L) + "\n"); print("wrote", fname)

def full(data, keys, titles, fname, caption=""):
    """Every tool for each task, as measured: a whole longtable."""
    L = [r"{\footnotesize", r"\begin{longtable}{l r r}", r"\caption*{\textbf{" + caption + r"}}\\", r"\toprule Tool & ms & vs.\ fastest\\ \midrule\endhead"]
    for k, title in zip(keys, titles):
        if k not in data: continue
        items = sorted(data[k].items(), key=lambda q: q[1]); best = items[0][1]
        L += [r"\multicolumn{3}{l}{\textbf{" + tex(title) + r"}} \\", r"\midrule"]
        L += [f"{tex(t)} & {fmt(v)} & {v/best:.1f}$\\times$ \\\\" for t, v in items] + [r"\addlinespace"]
    L += [r"\bottomrule", r"\end{longtable}}"]
    open(os.path.join(HERE, "tables", fname), "w").write("\n".join(L) + "\n"); print("wrote", fname)

def add_terrio(data, name):
    """terrio was measured later, in its own runs, with Nova's CPU code timed again in the same runs as a check: add only its rows."""
    for k, v in parse(name).items():
        for tool, ms in v.items():
            if "terrio" in tool: data.setdefault(k, {})[tool] = ms
    return data

def terrio_table(rows, fname):
    """Nova on the CPU against terrio and GDAL, all on the CPU, from the terrio runs (Nova timed in the same runs)."""
    L = [r"\begin{tabular}{l r r r r r}", r"\toprule", r"Task & Nova, CPU & terrio & GDAL & terrio/Nova & GDAL/terrio \\", r"\midrule"]
    for label, k, d, gd in rows:
        nova = next(v for t, v in d[k].items() if t.startswith("Nova") and ("CPU" in t or t == "Nova")); te = next(v for t, v in d[k].items() if "terrio" in t)
        L.append(f"{label} & {fmt(nova)} & {fmt(te)} & {fmt(gd) if gd else '--'} & {te/nova:.1f}$\\times$ & {(f'{gd/te:.1f}$' + chr(92) + 'times$') if gd else '--'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", fname), "w").write("\n".join(L) + "\n"); print("wrote", fname)

def pick(d, words):
    """the time of the first tool whose name starts with the first word and contains the others (each a string, or a tuple of alternatives), or None"""
    alt = lambda w: w if isinstance(w, tuple) else (w,)
    for t, v in d.items():
        if any(t.startswith(x) for x in alt(words[0])) and all(any(x in t for x in alt(w)) for w in words[1:]): return v
def grid_table(rows, cols, fname):
    """rows: (label, {tool: ms}); cols: (heading, words); the fastest of each row in bold"""
    L = [r"\begin{tabular}{l " + "r " * len(cols) + "}", r"\toprule", "Task & " + " & ".join(h for h, _ in cols) + r" \\", r"\midrule"]
    for label, d in rows:
        if label is None: L.append(r"\midrule"); continue
        vals = [pick(d, w) for _, w in cols]; best = min(v for v in vals if v is not None)
        L.append(label + " & " + " & ".join("--" if v is None else (r"\textbf{" + fmt(v) + "}" if v == best else fmt(v)) for v in vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", fname), "w").write("\n".join(L) + "\n"); print("wrote", fname)
def real_data():
    """real LiDAR (bench/lidar.py) and real Sentinel-2 rasters (bench/zonal.py)"""
    if not os.path.exists(os.path.join(RES, "lidar-ign.txt")): return
    la, li = parse("lidar-autzen.txt"), parse("lidar-ign.txt"); zo = add_terrio(parse("zonal-alps.txt"), "terrio-zonal-alps.txt")
    gp, cp = ("Nova, GPU",), ("Nova, CPU",)
    rows = []
    for lab, t in (("Points to raster", "grid"), ("Surface, ground, CHM, density", "surfaces"), ("Height above ground", "hag"), ("C2C between flight lines", "c2c")):
        for cl, src in (("Autzen", la), ("IGN", li)): rows.append((f"{lab}, {cl}", src[(t, cl.lower())]))
    grid_table(rows, [("Nova GPU", gp), ("Nova CPU", cp), ("Numba", ("Numba",)), ("CuPy", ("CuPy",)), ("NumPy", ("NumPy",)), ("SciPy", ("SciPy",)), ("terrio", ("terrio",)), ("Open3D CPU", ("Open3D CPU",))], "lidar.tex")
    sz = "8192 x 8192 cells"; zr = [("Statistics by land cover", zo[("zonal", sz)]), ("NDVI statistics by land cover", zo[("ndvi_zonal", sz)]), ("Elevation histogram", zo[("histogram", sz)])]
    grid_table(zr, [("Nova GPU", gp), ("Nova CPU", cp), ("Numba", ("Numba",)), ("CuPy", ("CuPy",)), ("xr-spatial GPU", ("xarray-spatial", "CuPy)")), ("xr-spatial CPU", ("xarray-spatial", "NumPy)")),
                    ("NumPy", ("NumPy",)), ("SciPy", ("SciPy",)), ("terrio", (("terrio", "NumPy NDVI, then terrio"),)), ("GDAL", ("GDAL",))], "zonal.tex")
    co = parse("lidar-ign-copies.txt"); rd = parse("lidar-read-ign.txt")
    data = {("a", ""): rd[("read", "ign")], ("b", ""): co[("grid", "ign")], ("c", ""): zo[("zonal", sz)], ("d", ""): co[("surfaces", "ign")]}
    panels(data, list(data), ["Reading the LAZ file, IGN", "Raster, with copies", "Statistics by land cover, Alps", "Surfaces, with copies"], "realdata.pdf", bar=0.2)
    from_file()
CORES = [("slope and hillshade", "Slope and hillshade"), ("slope and hillshade, 8.6 % of the cells missing", r"The same, 8.6\,\% missing"), ("aspect, TRI, TPI and roughness", "Aspect, TRI, TPI, roughness")]
LCORES = [("points to raster (min, max, mean, count), ign", "Points to raster"), ("surface, ground, canopy height, density, ign", "Surface, ground, canopy, density"),
          ("height above ground, ign", "Height above ground"), ("distance between two flight lines, ign", "C2C between flight lines")]
def parse_cores(name="cores-8192.txt"):
    """{(task, threads): {tool: ms}} from the output of bench/cores.py or bench/lidar_cores.py"""
    out, task, cur = {}, None, None
    for line in open(os.path.join(RES, name)):
        m = re.match(r"^(\S.*?)(?:, \d+ x \d+ cells)?, calculation only", line)
        if m: task = m.group(1); continue
        m = re.match(r"^  (\d) threads? on", line)
        if m: cur = out.setdefault((task, int(m.group(1))), {}); continue
        m = re.match(r"^    (\S.*?)\s{2,}([\d.]+) ms", line)
        if m: cur[m.group(1)] = float(m.group(2))
    return out
def cores_table(name, rows, tools, out):
    c = parse_cores(name); L = [r"\begin{tabular}{l r" + " r"*len(tools) + "}", r"\toprule", "Task & Threads & " + " & ".join(tools) + r" \\", r"\midrule"]
    for t, lab in rows:
        for n in (1, 4, 8):
            v = [pick(c[(t, n)], (w,)) for w in tools]; best = min(x for x in v if x is not None)
            L.append((lab if n == 1 else "") + f" & {n} & " + " & ".join("--" if x is None else r"\textbf{%s}" % fmt(x) if x == best else fmt(x) for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", out), "w").write("\n".join(L) + "\n"); print("wrote", out)
def splits(name):
    """{(task, size): {tool: "copy in a + calculation b + copy out c"}} from the lines under GPU tools in a LIDAR_COPIES=1 run"""
    out, cur, tool = {}, None, None
    for line in open(os.path.join(RES, name)):
        m = re.match(r"^(\S[^,]*), (.+?)\s*$", line)
        if m and not line.startswith(" ") and "plugged" not in line and ":" not in line: cur = (m.group(1), m.group(2)); out[cur] = {}; continue
        m = re.match(r"^  (\S.+?)\s{2,}([\d.]+) ms", line)
        if m: tool = m.group(1).strip(); continue
        m = re.match(r"^    (copy in .*)$", line)
        if m and cur and tool: out[cur][tool] = [float(v) for v in re.findall(r"([\d.]+) ms", m.group(1))]
    return out
def from_file():
    """the IGN tile from NumPy arrays to NumPy results (GPU copies included), and reading the LAZ file (bench/lidar.py read)"""
    if not os.path.exists(os.path.join(RES, "lidar-ign-copies.txt")): return
    co, sp = parse("lidar-ign-copies.txt"), splits("lidar-ign-copies.txt")
    rows = [(lab, co[(t, "ign")]) for lab, t in (("Points to raster", "grid"), ("Surface, ground, CHM, density", "surfaces"), ("Height above ground", "hag"), ("C2C between flight lines", "c2c"))]
    grid_table(rows, [("Nova GPU", ("Nova, GPU",)), ("Nova CPU", ("Nova, CPU",)), ("Numba", ("Numba",)), ("CuPy", ("CuPy",)), ("NumPy", ("NumPy",)), ("SciPy", ("SciPy",)),
                      ("terrio", ("terrio",)), ("Open3D CPU", ("Open3D CPU",))], "lidar_copies.tex")
    L = [r"\begin{tabular}{l r r r r}", r"\toprule", r"GPU tool, task & Copy in & Calculation & Copy out & Total \\", r"\midrule"]
    for t, lab in (("grid", "points to raster"), ("surfaces", "surfaces"), ("hag", "height above ground")):
        for tool, v in sp[(t, "ign")].items():
            if is_gpu(tool): L.append(tex(("Nova" if tool.startswith("Nova") else "CuPy") + ", " + lab) + " & " + " & ".join(fmt(x) for x in v) + " & " + fmt(co[(t, "ign")][tool]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", "lidar_split.tex"), "w").write("\n".join(L) + "\n"); print("wrote lidar_split.tex")
    rd = {**parse("lidar-read-autzen.txt"), **parse("lidar-read-ign.txt")}
    L = [r"\begin{tabular}{l r r}", r"\toprule", r"Reader & Autzen, 10.65\,M points & IGN, 52.96\,M points \\", r"\midrule"]
    for lab, w in ((r"Nova \texttt{laz.read} (parallel, selective, Nova kernel)", ("Nova",)), (r"\texttt{laspy.read} with lazrs, then NumPy", ("laspy",)),
                   (r"terrio \texttt{read\_points} in 8 threads, one strip each (COPC only)", ("terrio", "8 threads")), (r"terrio \texttt{read\_points} (one core), then NumPy", ("terrio", "one core"))):
        a, b = pick(rd[("read", "autzen")], w), pick(rd[("read", "ign")], w)
        f = lambda v: "--" if v is None else (r"\textbf{%s}" % fmt(v) if w[0] == "Nova" else fmt(v))
        L.append(lab + " & " + f(a) + " & " + f(b) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", "read.tex"), "w").write("\n".join(L) + "\n"); print("wrote read.tex")
def gpus():
    """tables/gpus.tex: the same programs on three GPUs (bench/gpus.py), the median of the rounds"""
    import json, statistics
    G = [json.load(open(os.path.join(RES, f"gpus-{g}.json")))["ms"] for g in ("quadro-rtx-3000", "rtx-4090", "a100")]
    f = lambda v: f"{v:.3f}" if v < 1 else fmt(v)
    L = [r"\begin{tabular}{l l r r r r r}", r"\toprule", r" & & \multicolumn{3}{c}{Nova} & & \\", r"\cmidrule(lr){3-5}", r"Task & GPU & tuned & not tuned & RTX 3000's settings & CUDA by hand & Library \\", r"\midrule"]
    for k, lab in (("prepare", r"Image preparation, $3840\times2160$"), ("edges", r"Edge detection, $3840\times2160$"), ("terrain", r"Smoothing, slope, hillshade, $8192^2$"),
                   ("maps", r"Aspect, TRI, TPI, roughness, $8192^2$"), ("points", "20 million points to 4 rasters"), ("matmul", r"Matrix product, $4096^2$")):
        for g, name in zip(G, ("RTX 3000", "RTX 4090", "A100")):
            m = {t: statistics.median(v) for t, v in g[k].items()}; best = min(f(v) for v in m.values() if v == min(m.values()))
            cell = lambda t: "--" if t not in m else r"\textbf{%s}" % f(m[t]) if f(m[t]) == best else f(m[t])
            L.append(" & ".join([lab if name == "RTX 3000" else "", name, *map(cell, ("Nova, tuned", "Nova, not tuned", "Nova, tuned on Quadro RTX 3000", "CUDA by hand", "cuBLAS" if k == "matmul" else "CuPy"))]) + r" \\")
        if k != "matmul": L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", "gpus.tex"), "w").write("\n".join(L) + "\n"); print("wrote gpus.tex")
def parse_colab():
    """{(part, device): {task: {tool: ms}}} from the tables that bench/geospatial_benchmark.ipynb printed on Google Colab (results/colab-t4.txt)"""
    out, cur, tools = {}, None, []
    for line in open(os.path.join(RES, "colab-t4.txt")):
        m = re.match(r"^(.+), ms \(lower is better\)\s+(.+?)\s+Fastest$", line)
        if m: cur = out[("points" if any(k[0] == "rasters" and k[1] == "gpu" for k in out) else "rasters", "cpu" if m[1] == "CPU" else "gpu")] = {}; tools = m[2].split(); continue
        v = line[46:46 + 9*len(tools)].split() if cur is not None else []
        if not v or len(v) != len(tools) or not all(re.fullmatch(r"-|[\d.]+", x) for x in v): cur = None; continue
        cur[line[:46].strip()] = {t: float(x) for t, x in zip(tools, v) if x != "-"}
    return out
def colab():
    """tables/colab.tex: the notebook on Google Colab, CPU tools and GPU tools with and without the copies"""
    C = parse_colab(); f = lambda v: "--" if v is None else f"{v:.2f}" if v < 10 else f"{v:.0f}" if v >= 100 else f"{v:.1f}"
    L = [r"\begin{tabular}{l r r l r r r r}", r"\toprule", r" & \multicolumn{3}{c}{CPU, 2 threads} & \multicolumn{2}{c}{T4, data in place} & \multicolumn{2}{c}{T4, with copies} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}", r"Task & Nova & Numba & fastest other & Nova & CuPy & Nova & CuPy \\", r"\midrule"]
    def group(*v):          # the smallest one in bold
        b = min((x for x in v if x is not None), default=None); return [r"\textbf{%s}" % f(x) if x is not None and x == b else f(x) for x in v]
    for part in ("rasters", "points"):
        for k, d in C[part, "cpu"].items():
            g, c = C[part, "gpu"].get(k, {}), C[part, "gpu"].get(k + " + copies", {}); o = min(((v, t) for t, v in d.items() if t not in ("Nova", "Numba")), default=(None, "")); a = group(d.get("Nova"), d.get("Numba"), o[0])
            L.append(" & ".join([k.replace("7 x 7", r"$7\times7$"), a[0], a[1], a[2] + f" ({o[1]})", *group(g.get("Nova"), g.get("CuPy")), *group(c.get("Nova"), c.get("CuPy"))]) + r" \\")
        if part == "rasters": L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", "colab.tex"), "w").write("\n".join(L) + "\n"); print("wrote colab.tex")
def adding():
    """tables/adding.tex: adding steps on the CPU before and after the change (bench/scatter.py), the mean of the two runs' medians"""
    import json, statistics
    R = [json.load(open(os.path.join(RES, f"scatter-i9-10885h-run{i}.json")))["ms"] for i in (1, 2)]
    L = [r"\begin{tabular}{l r r r r r}", r"\toprule", r"Task & Threads & Nova 1.0.1 & Nova 1.0.0 & Numba & Numba, tables apart \\", r"\midrule"]
    for k in R[0]["1"]:
        for T in R[0]:
            m = [statistics.mean(statistics.median(r[T][k][t]) for r in R) if t in R[0][T][k] else None for t in ("Nova", "Nova, older", "Numba", "Numba, padded")]; best = min(v for v in m if v)
            L.append(" & ".join([k[0].upper() + k[1:] if T == "1" else "", T, *("--" if v is None else r"\textbf{%s}" % fmt(v) if v == best else fmt(v) for v in m)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(HERE, "tables", "adding.tex"), "w").write("\n".join(L) + "\n"); print("wrote adding.tex")
def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    cores_table("cores-8192.txt", CORES, ["Nova", "Numba", "terrio", "GDAL"], "cores.tex"); cores_table("lidar-cores-ign.txt", LCORES, ["Nova", "Numba", "NumPy", "SciPy", "terrio", "Open3D"], "lidar_cores.tex")
    geo = add_terrio(parse("geo-terrain.txt"), "terrio-geo.txt"); s = "8192 x 8192 cells"
    tt = [("Aspect", ("aspect", s)), ("TRI (Riley)", ("tri", s)), ("TPI", ("tpi", s)), ("Roughness", ("roughness", s)), ("All four together", ("all four", s)), ("NDVI (16-bit bands)", ("ndvi", s))]
    summary(geo, tt, "terrain.tex")
    panels(geo, [k for _, k in tt if k[0] in ("aspect", "tri", "all four", "ndvi")], ["Aspect (gdaldem order)", "Terrain Ruggedness Index", "Aspect, TRI, TPI and roughness together", "NDVI from 16-bit bands"], "terrain.pdf")
    full(geo, [k for _, k in tt], [l for l, _ in tt], "terrain_full.tex", r"Terrain products, $8192\times8192$ cells")
    short = {"spectral": "Spectral indices", "focal": "Focal statistics 5 x 5", "downsample": "Downsampling 2 x 2", "upsample": "Upsampling 2x (bilinear)",
             "d8": "D8 flow direction", "curvature": "Curvature", "suitability": "Suitability"}
    names = {"spectral": "Spectral indices (NDWI, SAVI, EVI, NBR)", "focal": "Focal statistics 5 x 5 (mean, min, max)", "downsample": "Downsampling 2 x 2 (average)",
             "upsample": "Upsampling 2x (bilinear)", "d8": "D8 flow direction", "curvature": "Curvature (total, profile, plan)", "suitability": "Weighted-overlay suitability"}
    for side, files in ((8192, ["analysis-8192.txt"]), (4096, ["analysis-4096.txt", "analysis-4096-spectral.txt"])):
        an = {}
        for f in files: an.update(parse(f))
        add_terrio(an, "terrio-analysis.txt")
        sz = f"{side} x {side} cells"; keys = [(t, sz) for t in names if (t, sz) in an]
        summary(an, [(names[k[0]], k) for k in keys], f"analysis{'' if side == 8192 else side}.tex")
        full(an, keys, [names[k[0]] for k in keys], f"analysis{side}_full.tex", f"Raster analyses, ${side}\\times{side}$ cells")
        if side == 8192: panels(an, keys, [short[k[0]] for k in keys], "analysis.pdf", bar=0.16)
    real = add_terrio(add_terrio({**parse("geo-alps.txt"), **parse("analysis-alps.txt")}, "terrio-geo-alps.txt"), "terrio-analysis-alps.txt"); s = "2492 x 2492 cells"
    T = {**parse("terrio-geo.txt"), **parse("terrio-analysis.txt"), **parse("terrio-slope.txt")}; R = {**parse("terrio-geo-alps.txt"), **parse("terrio-analysis-alps.txt")}
    gd = lambda k, src: min((v for t, v in src.get(k, {}).items() if "gdal" in t.lower()), default=None)
    big, rl = "8192 x 8192 cells", "2492 x 2492 cells"; rows = []
    for lab, t in (("Slope and hillshade", None), ("Aspect", "aspect"), ("TRI", "tri"), ("TPI", "tpi"), ("Roughness", "roughness"), ("All four together", "all four"), ("NDVI", "ndvi"),
                   ("Spectral indices", "spectral"), ("Downsampling 2 x 2", "downsample"), ("Upsampling 2x", "upsample"), ("Suitability", "suitability")):
        if t is None: k = ("gdal", "8192 x 8192 cells (no smoothing)"); rows.append((lab + ", $8192^2$", k, T, gd(k, T))); continue
        g = gd((t, big), T) or gd((t, big), geo) or gd((t, big), parse("analysis-8192.txt"))
        rows.append((lab + ", $8192^2$", (t, big), T, g if t != "ndvi" else None))
    for lab, t in (("All four together", "all four"), ("Suitability", "suitability")):
        g = gd((t, rl), real); rows.append((lab + ", Alps", (t, rl), R, g))
    terrio_table(rows, "terrio.tex")
    rows = [("Aspect", "aspect"), ("TRI", "tri"), ("TPI", "tpi"), ("Roughness", "roughness"), ("All four together", "all four"),
            ("Focal statistics 5 x 5", "focal"), ("Downsampling 2 x 2", "downsample"), ("Upsampling 2x", "upsample"), ("D8 flow direction", "d8"),
            ("Curvature", "curvature"), ("Suitability", "suitability")]
    summary(real, [(l, (t, s)) for l, t in rows], "real.tex")
    full(real, [(t, s) for _, t in rows], [l for l, _ in rows], "real_full.tex", "Real DEM (Copernicus GLO-30, Alps), $2492\\times2492$ cells of 30\\,m")
    if os.path.exists(os.path.join(RES, "geo-points.txt")):
        pts = parse("geo-points.txt")
        pk = [k for k in pts if k[0] == "cloud distance"]
        label = lambda k: "Cloud-to-cloud, " + k[1].replace(" points against ", " vs ").replace(",000,000", "M").replace(",000", "k").replace(",", "")
        panels(pts, pk, [label(k).replace("Cloud-to-cloud, ", "") for k in pk], "nearest.pdf", skip=("every pair",))
        pk2 = [k for k in pts if k[0] in ("move and crop", "height above ground")]
        panels(pts, pk2, ["Move and crop, 10 million points", "Height above ground, 10 million points"], "points.pdf")
        summary(pts, [(("Move and crop, 10M" if k[0] == "move and crop" else "Height above ground, 10M") if k in pk2 else label(k).replace("Cloud-to-cloud, ", "C2C "), k) for k in pk2 + pk], "points.tex", gdal_words=("no GDAL",))
        full(pts, pk2 + pk, [k[0].capitalize() + ", " + k[1] for k in pk2 + pk], "points_full.tex", "Point clouds")

if __name__ == "__main__": main(); real_data(); gpus(); adding(); colab()
