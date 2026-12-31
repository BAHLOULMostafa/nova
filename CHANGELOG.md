# Changes

## Not released yet
- `bench/geospatial_benchmark.ipynb` now contains the results of a run on Google Colab (Tesla T4, 2 CPU threads). Its maps, charts and tables are in the README, the docs, the website and the article.
- Website and citation: the Zenodo DOI for all versions.

## 1.0.2 (2026-12-31)
Larger data, saved tuning, faster copies to the GPU and faster CPU code. Programs written for 1.0.0 and 1.0.1 run unchanged.

- New: `by_tiles(...)` runs a pipeline part by part, for data larger than memory: memory-mapped arrays, GeoTIFF files (`nova_tiles.Raster`, with GDAL) or larger than the GPU's memory.
  Nova works out the overlap from the program, puts statistics by zone together from the parts, and refuses programs that can't be cut, with the reason.
  Example: a raster of 24000 x 24000 cells (2.3 GB) with at most 1.5 GB of memory for the whole process.
- New: `tune(..., save=True)` keeps the result for later runs of the same program, sizes and computer. For edge detection on a 3840 x 2160 image, 31 s of tuning became 0.01 s on the CPU, and 52 s became 1.4 s on the GPU.
- Saved tuning results are only used if the tuner itself could have chosen them. Before, a damaged file could crash or hang a matrix product.
- New: `gpu.array(shape, dtype)` makes NumPy arrays in pinned memory. With arrays that are used again, GPU calls with copies took 24 to 26 % less time on a Quadro T2000 (4096 x 4096 cells).
- Faster CPU code, with the same results bit for bit:
  - With several threads, large outputs are written past the caches, so the old values are no longer read first. Slope and hillshade, 8192 x 8192 cells, laptop with 4 cores: 11 % less time than a Numba loop with 4 threads and 22 % less with 8 (equal before);
    with output arrays that are used again, 40 to 44 % less.
  - Statistics by zone and histograms are added block by block. On real rasters with 8 threads, the histogram takes about half of Numba's time (1.3 times Numba's time in 1.0.0), and statistics by land cover the same time (1.5 times in 1.0.0).
    Numba is still 1.4 times faster for NDVI statistics by land cover. `tune()` also tries the old loop, which is better in some cases.
  - The slope formula in `examples/terrain.nova` multiplies instead of dividing twice.
- New: `bench/geospatial_benchmark.ipynb`, a notebook for Google Colab that compares Nova with other tools on rasters and point clouds.
- README, website and article: what Nova could do for AI models in the future, and what is missing.
- `examples/terrain.py` takes its overlap from the program too, instead of from a table.

## 1.0.1 (2026-12-31)
Corrections and faster CPU code. Programs written for 1.0.0 run unchanged. **Update if you use `+=`, `max=` or `min=` on the CPU, or a home folder shared by several computers.**

- Fixed: with newer clang versions (seen with 21) and no CUDA toolkit, GPU programs that use sums over rows, such as softmax, did not compile
  (`needs target feature ptx60`). Nova now asks for PTX 6.0 or newer. `tests/test_nova.py` checks this for five kinds of GPU, also without a GPU.
- Fixed: **wrong results** of `+=`, `max=` and `min=` on the CPU when OpenMP starts fewer threads than asked, for example with `OMP_THREAD_LIMIT` set.
  Nova then also added the copies of threads that never ran, which hold random memory. `tests/test_scatter.py` checks this now.
- Faster `+=`, `max=` and `min=` on the CPU: the threads' copies no longer share cache lines, and one thread alone uses no atomic operations.
  Statistics by zone: 4.7 to 4.9 times faster on one thread, 1.1 to 4.3 times on many (`bench/scatter.py`, new).
- Clear messages instead of Python tracebacks: an unknown pipeline (with the names that exist), no `gcc`, a file that cannot be read, a wrong size in `nova tune`. Printing a pipeline shows its arguments.
- Article: new sections on three GPUs and on the faster adding steps.
- `tests/test_gpu.py`: versions of `terrain_nodata` that need too many registers for their block are skipped, as `tune()` already did.
- `bench/gpus.py`: the same programs on several GPUs, against CuPy, hand-written CUDA and cuBLAS, with settings tuned on that GPU and on another one.
  The website shows the results in its speed chart and in a table; the chart now says "about the same" when two tools are within 5 %.
- Article: the related work now says how Halide, Futhark and Dex check programs. It wrongly said that none of the related tools does.
- Fixed: possible crashes when computers with different CPUs share one home folder. The name of each compiled library now includes the CPU's instruction sets and GCC's version, so they no longer load each other's code.
  `tests/test_nova.py` checks this and the safety rules of the cache folder.
- `bench/cores.py`: every tool now makes new output arrays in each call, as GDAL does. Measured this way, Nova is 4.6 to 14.5 times faster than GDAL for slope and hillshade with equal threads; Numba is 1 to 5 % faster than Nova.
- A short README; every benchmark table is now in `docs/6-speed.md`, and the background in `docs/7-background.md`.
- Contributors: Mostafa BAHLOUL and Abdelilah ADIBA (GPU fix, faster adding steps, clear messages, benchmarks on three GPUs, related work).

## 1.0.0 (2026-12-30)
The first complete version. Everything below is checked by the tests (`tests/`), on a CPU and on a real NVIDIA GPU.

**Language**
- Kernels (one formula per output element) and pipelines (steps, temporaries, `upload` and `download`).
- Types: `f32`, `f64`, `i32`, `u8`, and new: `i16`, `u16`, `f16`, `bf16`. 16-bit numbers are stored in 16 bits and calculated in 32 bits; conversions round like NumPy and PyTorch.
- Sums, maximums and minimums over a range, `.edge` for safe reads at the border, `if`/`else`, `let`.
- Functions: `min`, `max`, `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `floor`, `pow`, and new: `atan2`.
- Safety: out-of-range reads and data races are refused before the program runs; sizes are checked at every call.
- New: `out[r, c] += v`, `max= v` and `min= v` add to a place calculated from the data (scatter): rasters from point clouds, statistics by zone, histograms.
  Places outside the array are skipped; `max=`/`min=` never choose NaN, and -0 counts as smaller than +0.
  CPU: a copy of the outputs per thread, added in thread order (the same result every time), or atomic operations; chosen by size or by the tuner.
  GPU: atomic operations; each thread first combines neighbouring positions that go to the same place, and small outputs can be added in shared memory first. The tuner chooses.

**CPU**
- C code with OpenMP, steps merged into one loop, rows in bands that stay in the cache, a matrix engine, and a tuner that measures.

**GPU (NVIDIA)**
- CUDA code compiled with clang, without the CUDA toolkit. Tiles in shared memory, a matrix engine, optional cuBLAS, a tuner.
- Rows (softmax, layer normalization): rows kept in registers, wide reads and writes, several short rows per warp, and softmax's largest value and sum in one pass.
- Column sums in slices.
- Any number of rows: kernels loop when an array needs more than 65535 blocks along y or z.
- Pipelines work directly on PyTorch tensors, without copies; a repeated call costs about 7 µs.

**Examples** (`examples/`)
- Images, AI operations (softmax, layer normalization, linear layers, with backward passes), terrain maps with missing cells and tiles (`terrain.nova`, `terrain.py`).
- New: `geo.nova` (aspect, TRI, TPI, roughness like gdaldem; NDVI from 16-bit bands) and `points.nova` (point clouds: move and crop, height above ground, cloud-to-cloud distance).
- New: `lidar.nova` (min, max, mean and count per cell; surface, ground, canopy-height and density rasters in one pass over the points) and `zonal.nova` (statistics by zone, NDVI by zone from 16-bit bands, histograms).

**Benchmarks** (`bench/`): against NumPy, Numba, JAX, Taichi, Triton, CuPy, PyTorch, `torch.compile`, cuBLAS, OpenBLAS, GDAL, SciPy and Open3D. The results, including where Nova loses, are in the README.

**Added before the release (2026-12-30)**
- Exact nearest-point search with a grid (`examples/nearest.py`): 2.4 to 6.4 times faster than SciPy's and Open3D's k-d trees.
- Compiler: work that doesn't change inside a sum is done once before it; work that depends only on the row is done once per row; costly work that depends only on the column goes into small tables.
- A branch-free 32-bit `atan2`, which vectorises on the CPU: aspect became 8 times faster.
- `examples/analysis.nova` and `bench/analysis.py`: spectral indices, focal statistics, down- and upsampling, D8 flow direction, curvature, suitability, compared with GDAL, NumPy, SciPy, OpenCV, Numba, CuPy, xarray-spatial and pysheds.
- `GEO_DEM` and `ANALYSIS_DEM`: run the benchmarks on a real elevation map (a square .npy file).
- `paper/`: an article with all results (LaTeX, figures, tables).
- A normal package: `pip install` of the wheel or the source package works (the GPU headers moved from `tests/` to `nova_include/`, which is installed);
  `.github/workflows/release.yml` builds, checks and publishes a release when a version tag is pushed, and can publish it on PyPI.
- `examples/laz.py`: fast reading of LAS and LAZ files.
- terrio (terrio.dev, a Rust rewrite of GDAL) added to `bench/geo.py`, `bench/analysis.py` and `bench/terrain.py`; `engines=` option for `bench/geo.py`.
- `bench/files.py`: slope and hillshade from GeoTIFF files to GeoTIFF files, with and without missing cells: Nova, GDAL and terrio.
- `bench/cores.py` and `bench/lidar_cores.py`: every CPU tool with exactly 1, 4 and 8 threads, on terrain maps and real point clouds; Nova and CuPy on the GPU again with 5 rounds. The README, the article and the website now lead with the whole-job time and the equal-thread times, and show where Numba wins.
- Safer cache: compiled code is kept in `~/.cache/nova` instead of the shared `/tmp`, and Nova refuses a cache folder that belongs to, or can be changed by, another user. `NOVA_CACHE` still chooses another place.
- `.github/workflows/tests.yml` runs the CPU tests on every push. `LICENSE-THIRD-PARTY.md` lists third-party code, data and tools.
- License: Apache License 2.0. `CITATION.cff` and `.zenodo.json` for citing and for a Zenodo DOI.
- `examples/nearest.py`: `max_dist=` for clouds that overlap only in part (exact; points further away get infinity).
- Real data: `bench/lidar.py` (PDAL's Autzen cloud, 10.65 million points, and one IGN LiDAR HD tile, 52.96 million points; against terrio, NumPy, SciPy, Numba, CuPy and Open3D),
  `bench/realraster.py` and `bench/zonal.py` (Sentinel-2, Copernicus elevation and ESA WorldCover on one 8192 x 8192 grid in the Alps; against terrio, GDAL, NumPy, SciPy, Numba, CuPy and xarray-spatial).
  `ANALYSIS_REAL` and `GEO_DEM=*.npz` run the other raster benchmarks on that grid.
- Tests: `tests/test_scatter.py` (random programs against NumPy's `ufunc.at`: on the CPU in 12 versions each, in CUDA emulation, and on the GPU in every version the tuner may try).

**Not in this version**: AMD GPUs, arrays over 3 dimensions, tensor cores, arithmetic directly on 16-bit numbers, loops whose length depends on the data (for example flow accumulation), one point per voxel, several GPUs.
