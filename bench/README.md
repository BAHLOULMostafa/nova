# Run the benchmarks yourself

Every speed in Nova's README, website and article comes from the scripts in this folder.
You can run them on your own computer and check the numbers. Your times will differ from ours: they depend on your CPU, GPU and driver.

The example below is the LiDAR benchmark: real point clouds, Nova against terrio, NumPy, SciPy, Numba, CuPy and Open3D.
The other benchmarks work the same way (see the end of this page).

## 1. What you need

- Linux, Python 3 with NumPy, and GCC (for Nova on the CPU).
- For the GPU: an NVIDIA GPU, its driver, and `clang` (we used clang 18). The CUDA toolkit is not needed.
- About 10 GB of free disk space for the other tools and the data, and 16 GB of memory for the 53-million-point tile.

## 2. Get Nova

```
git clone https://github.com/BAHLOULMostafa/nova.git
cd nova
pip install numpy
```

## 3. Install the other tools

The other tools live in their own Python environment, `.venv-compare/small`, inside the Nova folder, so they never mix with Nova.
The scripts look for them there. These are the versions we used (Python 3.12, NVIDIA driver with CUDA 12.4):

```
python3.12 -m venv .venv-compare/small
.venv-compare/small/bin/pip install "numpy<2.5" scipy==1.18.1 numba==0.68.1 terrio==0.16.1 open3d==0.19.0 rasterio==1.5.2 \
    cupy-cuda12x==14.3.0 "nvidia-cuda-runtime-cu12==12.4.*" "nvidia-cuda-nvrtc-cu12==12.4.*" laspy==2.7.0 lazrs
```

- Open3D must be 0.19: the GPU code of 0.20 needs a newer driver than CUDA 12.4.
- With a newer driver, you can use newer versions of CuPy's CUDA packages.
- terrio also reads the LAZ files when the data is prepared (step 4).

## 4. Get the data

```
python3 bench/lidar.py fetch autzen     # PDAL's Autzen cloud: 10.65 million points, 74 MB
python3 bench/lidar.py fetch ign        # one IGN LiDAR HD tile near Annecy, France: 52.96 million points, about 300 MB, and IGN's ground model
```

This downloads the public files into `.venv-compare/work/lidar/` and converts each LAZ file to NumPy arrays with terrio.
The data: PDAL's sample data (Autzen), and LiDAR HD © IGN, Etalab Open Licence 2.0.

## 5. Run the benchmark

Plug in your laptop (on battery the CPU and GPU are much slower) and close heavy programs such as browsers: they change CPU times a lot.

**Calculation only**, with the data already in memory (on the GPU for GPU tools), as in the README's tables:

```
python3 bench/lidar.py autzen rounds=2
```

**Everything included**: every tool starts from NumPy arrays in normal memory and ends with NumPy results in normal memory,
so the copies to and from the GPU are timed too. The task `read` also times reading the LAZ file, with each reader giving the same f32 points and classes:

```
LIDAR_COPIES=1 python3 bench/lidar.py autzen rounds=2 read grid surfaces hag c2c
```

For the big tile, replace `autzen` with `ign`. There, leave out Open3D's GPU search, which takes about 7 minutes per call:

```
LIDAR_COPIES=1 python3 bench/lidar.py ign rounds=2 read grid surfaces hag c2c engines=nova_gpu,nova_cpu,nova_read,laspy,cupy,numba,numpy,scipy,terrio,open3d_cpu
```

Options:

| Option | What it does |
|---|---|
| `autzen` or `ign` | The data set |
| `rounds=2` | How many times every tool is run; the tools take turns, and the mean is shown |
| `grid surfaces hag c2c read` | Only these tasks. Without any, the first four run; `read` only runs when asked |
| `engines=nova_gpu,cupy,...` | Only these tools: `nova_cpu`, `nova_gpu`, `nova_read`, `laspy`, `terrio`, `numpy`, `scipy`, `numba`, `cupy`, `open3d_cpu`, `open3d_gpu` |
| `LIDAR_COPIES=1` | Include the copies to and from the GPU (and building terrio's point cloud) |
| `LIDAR_QUICK=1` | Use every 20th point: a quick check that everything works, in about 2 minutes |
| `LIDAR_CAP=14G` | The memory limit of each tool (default 14G); `LIDAR_CAP=` turns it off, for example without systemd |

The tasks:

| Task | Work |
|---|---|
| `grid` | Smallest, largest and mean height and number of points in every cell (as PDAL's `writers.gdal`) |
| `surfaces` | Surface model, ground model, canopy height and point density, in one pass |
| `hag` | Height above ground of every point, from a ground model |
| `c2c` | Distance from every point of one flight line to the nearest point of another, exact, up to a maximum distance |
| `read` | Reading the LAZ file into f32 points and classes: Nova's `examples/laz.py`, `laspy.read` + NumPy, and terrio's `read_points` (one core, and for COPC files also in 8 threads, one strip of the tile each: terrio reads on one core whatever its thread settings) |

## 6. Read the output

While it runs, it prints one line per tool and task as soon as it is measured, with the time since the start:

```
[     1 s] round 1/1  nova_cpu    grid       41.0 ms
[    11 s] round 1/1  terrio      grid       88.4 ms
[    12 s] round 1/1  numpy       grid       50.1 ms
```

On the big IGN tile a full run takes a while (reading its LAZ file alone takes about 30 s per call), so let it work.
At the end it prints the full table. This is part of a real run (`LIDAR_QUICK=1 LIDAR_COPIES=1`, so with only every 20th point of Autzen):

```
surfaces, autzen
  Nova, GPU (with copies)                                    4.79 ms    1.00x the best   (rounds 4.79)
    copy in 0.70 ms + calculation 1.43 ms + copy out 2.64 ms
  Nova, CPU                                                  8.70 ms    1.82x the best   (rounds 8.70)
  CuPy (with copies)                                        16.17 ms    3.37x the best   (rounds 16.17)
    copy in 1.68 ms + calculation 11.54 ms + copy out 2.88 ms
  NumPy                                                     30.12 ms    6.28x the best   (rounds 30.12)
...
read, autzen
  Nova laz.read (points [N, 3] f32 + classes)                         662.99 ms   1.00x the best   (rounds 662.99)
  laspy.read + NumPy (points [N, 3] f32 + classes)                   1316.87 ms   1.99x the best   (rounds 1316.87)
  terrio read_points + NumPy (points [N, 3] f32 + classes; one core) 5278.93 ms   8.03x the best   (rounds 5278.93)

The whole benchmark took 99 s (with checking every result, tuning and starting one process per tool and task).
```

- Each line: the tool, its mean time per call, how many times slower than the best, and the time of each round.
- With `LIDAR_COPIES=1`, the line below a GPU tool splits its time into copy in + calculation + copy out.
- The last line is how long the whole run took.
- A tool whose result is wrong is not timed: it is listed as `not timed: wrong in ...`. The same happens when it fails or needs too much memory.

## 7. How the measurement is made

- **Every result is checked first**, against a 64-bit NumPy answer. Only correct tools are timed.
- **Each tool runs alone, in its own process**, so that tools never slow each other down. The tools take turns in each round.
- **Equal threads:** NumPy and terrio's `grid` use one core by themselves. `bench/lidar_cores.py` gives every CPU tool the same number of threads.
- **Each tool gets its best settings**: all CPU cores where it can (for example Numba's threads each fill their own grids, SciPy's `workers=-1`), and the GPU for the GPU tools.
- **A time** is one call from Python until the result is ready: the median of at least 3 calls, after a first call that is not timed.
- **Not included**: compiling and tuning, and (without `LIDAR_COPIES=1`) the copies to and from the GPU, and reading the files.

## Other benchmarks

| Command | Compares |
|---|---|
| `python3 bench/lidar.py autzen` | LiDAR points to rasters, height above ground, distance between flight lines (this page) |
| `.venv-compare/small/bin/python bench/lidar_job.py nova` (then `terrio8`, `terrio1`, `compare`) | A whole job on the IGN tile: from the LAZ file to four rasters, Nova against terrio |
| `ZONAL_QUICK=1 python3 bench/zonal.py` | Statistics by land-cover class and histograms on a Sentinel-2 grid (needs `bench/realraster.py` first) |
| `GEO_QUICK=1 python3 bench/geo.py` | `gdaldem` products (aspect, TRI, TPI, roughness) and NDVI against GDAL, terrio and others |
| `python3 bench/cores.py` | Terrain maps with **exactly the same number of threads** (1, 4 and 8) for Nova, Numba, terrio and GDAL; every tool makes new output arrays in each call, and extra rows show Nova and Numba reusing theirs (20 minutes; `CORES_QUICK=1` for a 1-minute check) |
| `python3 bench/lidar_cores.py ign` | The same for real point clouds: Nova, Numba, NumPy, SciPy, terrio and Open3D (50 minutes; `LIDAR_QUICK=1 ... rounds=1` for a 2-minute check) |
| `python3 bench/terrain.py` | Slope and hillshade against GDAL and others (GDAL from the system's Python 3.12) |
| `python3 bench/analysis.py` | Focal statistics, resampling, flow direction, curvature, suitability |
| `python3 bench/others.py` | Image processing and matrix multiplication against Numba, JAX, Taichi and Triton (see the top of the file for its environments) |
| `python3 bench/gpu.py` | Nova's GPU code against hand-written CUDA |
| [`geospatial_benchmark.ipynb`](geospatial_benchmark.ipynb) | A notebook for Google Colab or your own computer: rasters and point clouds, on the CPU and an NVIDIA GPU, against GDAL, PDAL, terrio, Numba, NumPy, SciPy, OpenCV, Open3D and CuPy. It downloads its own data, installs Nova 1.0.2 and contains the results of a run on Google Colab (Tesla T4). After a new run, `python3 examples/gallery.py colab data` and `paper/figures.py` take the pictures and tables from it |
| `python3 bench/scatter.py` | Adding steps (`+=`, `max=`, `min=`) on the CPU against Numba and an older `nova.py`, with 1, half and all threads. Synthetic data, about a minute |
| `python3 bench/gpus.py` | The same Nova programs on different GPUs, for example a laptop's and a rented one (below) |

## Several GPUs, also rented ones

`bench/gpus.py` needs only NumPy, clang and CuPy, so it is easy to run on another machine. It also answers a question the other benchmarks don't:
are the settings that `tune()` finds on one GPU also good on another one?

On your own computer:

```
python3 -m venv .venv-compare/gpus
.venv-compare/gpus/bin/pip install numpy "cupy-cuda13x[ctk]"          # cupy-cuda12x for a driver older than CUDA 13
.venv-compare/gpus/bin/python bench/gpus.py save=my-gpu               # GPUS_QUICK=1 for small sizes, or name the tasks you want
```

On a rented GPU (we used [vast.ai](https://vast.ai) with the plain `ubuntu:24.04` image, about 48 GB of memory and 40 GB of disk):

```
apt-get update && apt-get install -y clang g++ git python3-venv
git clone https://github.com/BAHLOULMostafa/nova.git && cd nova
python3 -m venv /root/v && /root/v/bin/pip install numpy ml_dtypes "cupy-cuda13x[ctk]"
/root/v/bin/python tests/test_gpu.py                                   # first check that Nova is right on this GPU
/root/v/bin/python bench/gpus.py save=rented other=paper/results/gpus-quadro-rtx-3000.json
```

`other=` adds a row for Nova with the settings that were tuned on that other GPU. Copy `paper/results/gpus-rented.json` back, and then **delete the rented machine**: it costs money until you do.

The top of each script says what it needs and what it measures. The results of our runs are in [`paper/results/`](../paper/results/).

If your numbers differ a lot from ours, or Nova loses somewhere we did not report, please open an issue with the output and your CPU and GPU: that is useful too.
