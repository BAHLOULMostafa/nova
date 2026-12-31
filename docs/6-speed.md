# 6. Speed: all results

Every benchmark of Nova, with the tools it was compared with and where it loses. A short summary is in the main [README](../README.md).
Every number was measured on one laptop (unless a section names another computer) with the scripts in [`bench/`](../bench/); [`bench/README.md`](../bench/README.md) says how to repeat them.

## Result: terrain maps, Nova against GDAL, terrio and Numba
Slope and hillshade from an elevation map of 8192 x 8192 cells (30 m) in which 8.6 % of the cells have no data, on a laptop (Intel i5-10400H with 4 cores, NVIDIA Quadro T2000):

| | Whole job with GeoTIFF files | Calculation, 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|
| **Nova** (CPU) | **1.60 s** | 107 ms | **39.6 ms** | 41.7 ms |
| Numba 0.68.1 (one parallel loop, written by hand) | not measured | **82.1 ms** | 40.2 ms | **41.4 ms** |
| terrio 0.16.1 (Rust rewrite of GDAL) | 2.20 s | 2096 ms | 575 ms | 508 ms |
| GDAL 3.8.4 (`gdaldem`) | 5.63 s | 2894 ms | 748 ms, in strips | 625 ms, in strips |

- **For the whole job, as people run it, Nova is 3.5 times faster than GDAL** and 1.4 times faster than terrio. Reading and compressing the files takes most of the time.
- **For the calculation alone, every tool had exactly the same number of threads.** The fair comparison is the next table, where every tool also makes new output arrays: there Nova is **4.6 to 14.5 times faster than GDAL**. In the table above it is 15 to 27 times, but a part of that comes from the output arrays: Nova and Numba write into arrays that already exist, while GDAL and terrio make new ones in each call. When Nova also copies its input and makes new outputs in each call, it takes 151 ms with 8 threads, about 4 times less than GDAL's 625 ms (the copy of the input counts against Nova here). `gdaldem` has no threads of its own: we cut the map into strips for it, to be fair to it.
- **Nova and a Numba loop written by hand are equal** with 4 and 8 threads (within 2 %). With 1 thread Numba takes 23 % less time.
- For aspect, TRI, TPI and roughness together, Nova is the fastest: 3.8 to 5.0 times faster than Numba, 2.9 to 3.8 times faster than terrio and 10 to 13 times faster than GDAL.

**Every tool makes new output arrays in each call** (slope and hillshade, no missing cells, median ms of 5 rounds, 2026-12-31, `paper/results/cores-8192-new-arrays.txt`):

| Threads | Nova | Numba | terrio | GDAL | Nova, reusing its arrays | Numba, reusing its arrays |
|---|---|---|---|---|---|---|
| 1 | 95.3 | **90.3** | 517 | 1384 | 65.7 | 59.7 |
| 4 | 53.9 | **52.8** | 165 | 355 | 38.0 | 38.0 |
| 8 | 65.6 | **65.0** | 125 | 303 | 40.0 | 39.6 |

This table is version 1.0.1. The code is faster since then: see [Faster CPU code in version 1.0.2](#faster-cpu-code-in-version-102).
With 1, 4 and 8 threads Nova is 14.5, 6.6 and 4.6 times faster than GDAL and 5.4, 3.1 and 1.9 times faster than terrio. Numba takes 1 to 5 % less time than Nova. The other maps have not been measured this way yet.

The maps are the same inside the map: the same missing cells, slope within 0.0013 %, and hillshade equal to GDAL's except for 0.0011 % of cells that differ by 1 (rounding).
Calculation: `bench/cores.py`, 2026-12-30, median of 5 rounds. Nova and Numba write into arrays that already exist, GDAL and terrio make new ones.
Whole job: `bench/files.py`, 3 rounds. One made-up map on one computer: details and the other tools are under [Terrain maps](#terrain-maps-geospatial-slope-and-hillshade).

On real LiDAR (53 million points) and real Sentinel-2 rasters, Nova's GPU code is the fastest tool in every gridding and zonal task: see [Real data](#real-data-lidar-sentinel-2-and-land-cover). Seven more raster analyses and three point-cloud tasks, including a real map of the Alps, are compared with GDAL, OpenCV, Numba, CuPy, xarray-spatial, pysheds, SciPy and Open3D: see [More geospatial work and point clouds](#more-geospatial-work-and-point-clouds) and the article in [`paper/nova.pdf`](../paper/nova.pdf).

## Terrain maps (geospatial): slope and hillshade
`examples/terrain.nova` makes slope and hillshade maps from an elevation grid, with or without smoothing first. `examples/terrain.py` runs it on GeoTIFF files:

    python3 examples/terrain.py heights.tif out --no-smooth      # out_slope.tif and out_hillshade.tif, like gdaldem; add --gpu for the GPU

- **Cells without data** (the file's nodata value, or NaN) stay without data: slope gets -9999 and hillshade 0, like GDAL. A missing neighbour is replaced by the cell itself, as GDAL does with `-compute_edges`. Smoothing averages only the cells with data.
- **Large files** are done in tiles (`--tile=4096` by default) that overlap by up to 3 cells, so files larger than memory work. Tiles give the same maps as the whole file at once, up to the last digit of a 32-bit number.
- Checked against `gdaldem` on maps with 2% missing cells, stored as 32-bit numbers, with NaN, and as 16-bit whole numbers: the same cells are missing, slope differs by at most 0.0012 %, and 0.0011 % of hillshade cells differ by 1.
- On the outermost ring of cells, GDAL uses another rule for the neighbours outside the map, so results there differ (up to 7 % slope in the test).

Its results equal GDAL's: slope differs by at most 0.0013 %, and 0.0012 % of the hillshade cells differ by 1 (GDAL rounds to whole numbers). The GPU gives exactly the CPU's result.
Measured on the laptop (i5-10400H, Quadro T2000), 2026-12-29, with a made-up landscape. Each tool ran alone in its own process; every result was checked against NumPy in 64-bit.

**With files** (8192 x 8192 cells, 30 m, a 217 MB compressed GeoTIFF; median of 3 rounds; reading and writing included; all tools may use all CPU cores for reading and compressing):

| | Time |
|---|---|
| **Nova on the CPU** (`examples/terrain.py`) | **1.66 s** |
| Nova on the GPU | 1.82 s |
| `gdaldem slope -p` + `gdaldem hillshade` (GDAL 3.8.4) | 4.03 s |

The calculation itself takes about 50 ms of Nova's 1.66 s: reading and compressing the files take the rest. `gdaldem` reads the file once for each map, as people normally run it.

**With missing cells** (the same kind of file, but 8.6 % of the cells have no data: single cells and larger gaps; 3 rounds, same file settings for both):

| | Whole job with files | Calculation only, map in memory |
|---|---|---|
| **Nova on the CPU** | **1.64 s** | **160 ms** |
| Nova on the GPU | 1.82 s | |
| GDAL 3.8.4 (`gdaldem`, calculation on one core) | 5.69 s | 2925 ms |

Nova is about 3.4 times faster with files. The calculation alone is about 18 times faster, but that compares all cores with one core: for equal threads, see the next table.

Inside the map, both give exactly the same missing cells, slope differs by at most 0.0013 %, and 0.0011 % of hillshade cells differ by 1.

**The same number of threads for every tool** (`bench/cores.py`, 8192 x 8192 cells, calculation only, median ms of 5 rounds, 2026-12-30; raw output in `paper/results/cores-8192.txt`):

| Work | Threads | Nova | Numba, one loop by hand | terrio | GDAL |
|---|---|---|---|---|---|
| Slope and hillshade | 1 | 65.8 | **59.4** | 517 | 1391 |
|  | 4 | **38.0** | 38.5 | 166 | 360 |
|  | 8 | 40.0 | **39.8** | 130 | 301 |
| Slope and hillshade, 8.6 % missing | 1 | 107 | **82.1** | 2096 | 2894 |
|  | 4 | **39.6** | 40.2 | 575 | 748 |
|  | 8 | 41.7 | **41.4** | 508 | 625 |
| Aspect, TRI, TPI and roughness | 1 | **264** | 1308 | 766 | 3390 |
|  | 4 | **75.8** | 344 | 290 | 915 |
|  | 8 | **78.3** | 295 | 261 | 780 |

- 1 thread runs on 1 core, 4 threads on the 4 cores, and 8 threads on the same 4 cores. The number is fixed for every tool, and the process is pinned to those CPUs.
- `gdaldem` has no threads of its own. For 4 and 8 threads we cut the map into strips, ran `gdaldem` on them in threads and kept the fastest cutting; cutting and joining are not timed.
- Threads make GDAL 3.7 to 4.6 times faster, so **they explain only a part of the difference**. We did not measure what makes up the rest; one pass over the map for all products and loops that handle 8 cells at once are the likely reasons.
- Slope and hillshade: Nova and Numba are equal with 4 and 8 threads (within 2 %); with 1 thread Numba takes 10 to 23 % less time. For the four products Nova is 3.8 to 5.0 times faster than Numba, mostly because the C compiler can vectorise Nova's `atan2`.
  Numba's `fastmath` option did not help there: the same time within 2 %, and wrong aspects.
- In this table Nova and Numba write into existing arrays; GDAL and terrio make new ones in each call. `bench/cores.py` now makes new arrays for every tool: to repeat this table, compare with its rows "reusing arrays: Nova" and "reusing arrays: Numba". With new arrays for every tool, Nova's lead over GDAL for slope and hillshade is 4.6 to 14.5 times instead of 7.5 to 21 (first section).

**Only the calculation**, arrays already in memory (`bench/terrain.py`, median ms, lower is better):

| Slope and hillshade, no smoothing | 2048 x 2048 | 8192 x 8192 |
|---|---|---|
| **Nova, CPU** | **2.5** | **50** |
| GDAL 3.8.4 (one CPU core) | 90 | 1426 |

| Smoothing, slope and hillshade | 2048 x 2048 | 8192 x 8192 |
|---|---|---|
| **Nova, GPU** | **0.44** | **7.1** |
| Hand-written CUDA (2 merged steps, compiled by CuPy) | 0.62 | 9.8 |
| Taichi 1.7.4 | 0.98 | 23.4 |
| JAX 0.12.2 | 1.7 | 22.4 |
| CuPy 14.3.0 (`cupyx.scipy.ndimage`) | 2.6 | 39.5 |
| Nova, GPU, with copies to and from the GPU | 5.0 | 78.7 |
| **Numba 0.68.1, CPU (all steps merged by hand)** | **2.6** | **43** |
| Nova, CPU | 3.0 | 65 |
| OpenCV 5.1.0 + Numba for the last step | 10.6 | 183 |
| OpenCV 5.1.0 alone | 36 | 437 |
| NumPy + SciPy 1.18.1 (one core) | 239 | 4464 |

- **Nova wins on the GPU**: the next best, hand-written CUDA, takes 38 to 42% more time.
- **GDAL takes about 28 to 35 times as long for the calculation**, but it uses one core here. With equal threads and new output arrays for every tool it is 4.6 to 14.5 times (without smoothing, first section), and on whole files 2.4 to 3.8 times, because reading and writing files is slow for everyone.
- **Numba beats Nova on the CPU** (11 to 34% less time) when all steps are merged by hand into one loop that keeps only a few rows.
- **With copies, the GPU loses to the CPU** for one map: copying takes 10 times as long as the work. The GPU makes sense when the data stays on it for several steps.
- Not done yet: maps in degrees (use `--cell=`), and reading the next tile while the current one is calculated (`by_tiles` in `nova_tiles.py` does this for other programs).

## More geospatial work and point clouds
From `bench/geo.py` and `bench/analysis.py` on the laptop (i5-10400H with 4 cores and 8 threads, Quadro T2000 4 GB), 2026-12-30, plugged in. Median ms of 2 rounds, lower is better. Each tool ran alone in its own process, with the data already in memory (on the GPU for GPU tools), and every result was checked against NumPy in 64-bit first. Programs: `examples/geo.nova`, `examples/analysis.nova`, `examples/points.nova` and `examples/nearest.py`. The article in `paper/` has every number; raw outputs are in `paper/results/`.

**Terrain products like `gdaldem`, and NDVI like `gdal_calc.py`**, made-up elevation map of 8192 x 8192 cells:

| Work | Nova, GPU | Nova, CPU | Numba, CPU | CuPy, GPU | NumPy | GDAL 3.8.4 |
|---|---|---|---|---|---|---|
| Aspect | **3.7** | 35.8 | | 102 | 1906 | 1824 |
| Terrain Ruggedness Index (Riley) | **3.2** | 24.4 | | 106 | 1044 | 585 |
| Topographic Position Index | **3.1** | 23.6 | | 42.6 | 303 | 411 |
| Roughness | **3.1** | 24.2 | | 97.1 | 651 | 568 |
| All four from one map | **8.0** | 76.0 | 307 | 348 | 3905 | 3362 (4 runs) |
| NDVI from two 16-bit bands | **3.1** | 23.7 | 23.8 | 30.3 | 344 | 1203 (reads 2 GeoTIFF files) |

- **Nova gives the same results as GDAL** inside the map: TPI, roughness and NDVI exactly, aspect within 0.00003 degrees, TRI within 0.00006 m. GDAL leaves the outer ring empty; Nova repeats the nearest cell there.
- **On the CPU, Nova takes 17 to 51 times less time than `gdaldem`** per product, and 44 times less for all four. This GDAL version uses one core and Nova all four; with equal threads, Nova takes 10 to 13 times less for all four (`bench/cores.py`). Against Numba (all cores, one hand-written loop) Nova takes 4 times less for all four. Aspect became 8 times faster with Nova's own `atan2`, which the C compiler can vectorise.
- NDVI only moves memory: Nova and Numba are equal on the CPU.

**Everyday raster analyses** (`examples/analysis.nova`), 8192 x 8192 cells:

| Work | Nova, GPU | Nova, CPU | Fastest other, CPU | Fastest other, GPU |
|---|---|---|---|---|
| Spectral indices (NDWI, SAVI, EVI, NBR) | **10.7** | 87.9 | Numba 90.4 | CuPy, xarray-spatial: out of memory |
| Focal statistics 5 x 5 (mean, min, max) | **7.6** | 61.1 | OpenCV 182 | CuPy ndimage 73.7 |
| Downsampling 2 x 2 | **1.9** | 11.5 | Numba 11.6 | xarray-spatial 7.5 |
| Upsampling 2x (bilinear) | **9.7** | 94.1 | OpenCV 128 | CuPy, xarray-spatial: out of memory |
| D8 flow direction | **2.4** | 18.2 | Numba 72.1 (pysheds 740) | CuPy 153 |
| Curvature (total, profile, plan) | **7.0** | 58.3 | Numba 76.3 | xarray-spatial 33.3 (total only) |
| Weighted-overlay suitability | **6.0** | 49.3 | Numba 191 (GDAL 6810) | CuPy: out of memory |

- **Nova on the GPU is the fastest tool in all seven**, and the only GPU tool that ran all seven at this size on a 4 GB GPU: it computes each output in one pass, without large temporaries.
- **On the CPU, Nova is fastest or equal in all seven.** Where the work only moves memory (spectral indices, downsampling), Nova and Numba are equal.
- **The same on a real map**: Copernicus GLO-30 around Mont Blanc, 2492 x 2492 cells of 30 m. All four `gdaldem` products took Nova 6.8 ms on the CPU and 0.76 ms on the GPU, `gdaldem` 291 ms and Numba 27 ms. Here Numba was 10% faster than Nova for 2 x 2 averaging (0.91 against 1.01 ms).

**Against terrio** ([terrio.dev](https://terrio.dev), 0.16.1 from PyPI): a new rewrite of GDAL in Rust that uses all cores. Same laptop, CPU only (terrio has no GPU code), 8192 x 8192 cells, rasters made from arrays in memory, only the operation timed. Every terrio result passed the same checks as the other tools.

| Work | Nova, CPU | terrio | GDAL 3.8.4 (1 core) |
|---|---|---|---|
| Slope and hillshade | **40.6** | 133 | 1401 |
| Aspect | **36.8** | 113 | 1793 |
| TRI / TPI / roughness | **23.9 / 24.1 / 24.5** | 52.1 / 49.5 / 49.1 | 580 / 412 / 559 |
| All four | **75.8** | 264 | 3350 |
| NDVI | **23.9** | 39.4 | |
| Spectral indices | **87.2** | 171 | 6068 |
| Downsampling 2 x 2 | **11.4** | 89.6 | 51.2 |
| Upsampling 2x | **93.4** | 1104 | 2014 |
| Suitability | **48.9** | 343 | 6810 |

- terrio is 8 to 16 times faster than this GDAL for the terrain products, mostly because it uses all cores. For 2 x 2 averaging it was slower than GDAL.
- Nova's CPU code took 1.6 to 3.5 times less time than terrio for terrain products and band math, and 7 to 12 times less for resampling and suitability. On the real Alps map the gap was smaller for the 2 ms tasks (NDVI 1.3x, TPI 1.6x).
- terrio does much more than Nova: reading and writing many file formats, reprojection, vectors, point-cloud files. Nova only calculates.

**Point clouds**, made-up clouds:

| Work | Nova, GPU | Nova, CPU | Open3D 0.19, GPU | Open3D, CPU | SciPy `cKDTree` | Numba | CuPy |
|---|---|---|---|---|---|---|---|
| Move and crop, 10 million points | **5.05** | 15.2 | 10.9 | 369 | | 18.8 | 14.2 |
| Height above ground from a DEM, 10 million points | **18.1** | 77.0 | | | 993 (`map_coordinates`) | 126 | 88.4 |
| Nearest-point distance, 50,000 against 50,000 | **5.4** | 7.8 | 24.7 | 19.1 | 19.9 | | |
| Nearest-point distance, 200,000 against 200,000 | **21.3** | 35.8 | 343 | 101 | 93.4 | | |
| Nearest-point distance, 1 million against 1 million | **115** | 217 | 8622 | 930 | 740 | | |
| The same on a flat LiDAR-like surface | **108** | 173 | 8620 | 877 | 641 | | |

- **Nearest points now use a grid** (`examples/nearest.py`): reference points are sorted into cells, and each query looks at the 3 x 3 columns (or 3 x 3 x 3 cubes for thick clouds) around it. The answer is exact: points whose answer is not sure are searched again with wider cells, and finally against every point. Nova takes 2.4 to 3.7 times less time than SciPy and Open3D on the CPU, and 3.6 to 6.4 times less on the GPU (copies included).
- Open3D's crop returns the points inside the box, while Nova returns a mark per point. Open3D 0.20 couldn't run on this GPU's driver (550), so 0.19 was used.
- PDAL was not installed, so it is not compared; terrio runs PDAL-style point steps and is compared on real LiDAR below.

## Real data: LiDAR, Sentinel-2 and land cover
Nova adds to places chosen by the data (`out[i] += v`, `max=`, `min=`, see [docs](2-language.md)): rasters from points, statistics by zone, histograms.
From `bench/lidar.py` and `bench/zonal.py`, same laptop, 2026-12-30, plugged in. During the raster runs other programs were open, and Nova's two CPU rounds differed by up to 30 %. Median ms, mean of 2 rounds, lower is better.
Every result was checked against NumPy in 64-bit first; Nova gives the same minimum, maximum and count in every cell as terrio.

**Real LiDAR** (`examples/lidar.nova`, `examples/points.nova`, `examples/nearest.py`): PDAL's Autzen cloud (10.65 million points, cells of 3 ft) and one IGN LiDAR HD tile near Annecy, France (52.96 million points, 1 km², cells of 0.5 m). Points already in memory.

| Work | Cloud | Nova, GPU | Nova, CPU | Numba, CPU | CuPy, GPU | NumPy | terrio 0.16.1 | Other |
|---|---|---|---|---|---|---|---|---|
| Points to raster: min, max, mean, count | Autzen | **7.2** | 71.0 | 111 | 40.1 | 238 | 286 | |
| | IGN | **43.1** | 370 | 384 | 123 | 1217 | 1368 | |
| Surface, ground, canopy height, density | Autzen | **4.1** | 62.3 | 83.8 | 37.9 | 211 | 780 | |
| | IGN | **19.6** | 216 | 307 | 119 | 1303 | 3637 | |
| Height above ground from a DEM | Autzen | **1.3** | 22.7 | 22.8 | 57.1 | 645 | | SciPy 381 |
| | IGN | **7.2** | 113 | 121 | 286 | 3257 | | SciPy 1898 |
| Distance between two flight lines (up to 10 ft / 3 m) | Autzen, 1.36 M vs 1.49 M | **190** | 370 | | | | | SciPy cKDTree 506, Open3D 588 |
| | IGN, 5.8 M vs 8.3 M | 1021 | **1013** | | | | | SciPy cKDTree 2744, Open3D 5136 |

- **Nova on the GPU is the fastest in every gridding task**, 3 to 9 times faster than CuPy (40 times for height above ground). This table gives each tool its own best setting, and **NumPy, SciPy's height above ground and terrio's `grid` use one core**, so their times can't show how good their code is: the next table compares the CPU tools with equal threads.
- Distances: GPU times include copying the points both ways. On the IGN tile the GPU was no faster than the CPU; where its time goes is not measured yet.
- CuPy's height above ground ran out of the GPU's 4 GB on the IGN tile in one piece; it is timed in pieces of 8 million points. The terrio surfaces row uses two `grid` calls and a ground filter, plus NumPy for the canopy height.
- f32 coordinates: heights above ground differ from the 64-bit answer by up to 0.002 ft where the ground model jumps by tens of feet between cells, in every tool.

**The same number of threads for every CPU tool** (`bench/lidar_cores.py`, IGN tile, 53 million points in memory, median ms of 5 rounds, 2026-12-30; raw output in `paper/results/lidar-cores-ign.txt`):

| Work | Threads | Nova | Numba | NumPy | SciPy | terrio | Open3D |
|---|---|---|---|---|---|---|---|
| Points to raster | 1 | 721 | **645** | 1085 |  | 1224 |  |
|  | 4 | 323 | **318** |  |  | 416 |  |
|  | 8 | **278** | 327 |  |  | 436 |  |
| Surface, ground, canopy, density | 1 | 637 | **571** | 1082 |  | 3380 |  |
|  | 4 | **219** | 254 |  |  | 1058 |  |
|  | 8 | **179** | 249 |  |  | 949 |  |
| Height above ground | 1 | **402** | 430 | 2932 | 1802 |  |  |
|  | 4 | **113** | 121 |  |  |  |  |
|  | 8 | **99.8** | 103 |  |  |  |  |
| C2C between flight lines | 1 | **1148** |  |  | 3056 |  | 9567 |
|  | 4 | **928** |  |  | 2583 |  | 4606 |
|  | 8 | **934** |  |  | 2552 |  | 4576 |

- **With 1 thread, Numba makes rasters from points about 10 % faster than Nova.** With 4 threads they are equal for points to raster, and with 8 threads Nova is 1.2 to 1.4 times faster. For height above ground Nova is 3 to 7 % faster.
- terrio's `grid` has no threads of its own (checked: it used 1.0 cores). For 4 and 8 threads we cut the map into bands, one thread each; that made it about 3 times faster. Nova is then 1.3 to 1.7 times faster for points to raster and 4.8 to 5.3 times for the four surfaces.
- NumPy, and SciPy for height above ground, only work with 1 thread. There Nova is 1.5 to 7.3 times faster than NumPy.
- Distances: Nova is 2.7 times faster than SciPy and 4.9 to 8.3 times faster than Open3D. More than 4 threads don't help Nova: a part of its search is NumPy sorting, on one core.
- CPU only: on the GPU, Nova and CuPy both use the whole card.

**From the file, and with the copies** (IGN tile, `LIDAR_COPIES=1 python3 bench/lidar.py ign rounds=2 read grid surfaces hag c2c`, same laptop, ms).
Here every tool starts from NumPy arrays in normal memory and ends with NumPy results there, so the GPU tools pay for their copies. NumPy and terrio's `grid` use one core here, and terrio's time includes 1.7 s to build its point cloud:

| Work | Nova, GPU (copy in + calculation + copy out) | Nova, CPU | Numba | CuPy, GPU | NumPy | terrio |
|---|---|---|---|---|---|---|
| Points to raster | **104** (55 + 43 + 6) | 284 | 336 | 228 | 1176 | 2998 |
| Surface, ground, canopy height, density | **86** (60 + 20 + 6) | 183 | 259 | 223 | 1107 | 5156 |
| Height above ground | **82** (57 + 7 + 18) | 98 | 104 | 409 | 2970 | |
| Distance between flight lines | **893** | 935 | | | | |

The two GPU tools again with 5 rounds (`paper/results/lidar-gpu-ign.txt`), copies included: Nova 103, 84.4 and 80.7 ms, CuPy 227, 222 and 408 ms, so Nova is 2.2, 2.6 and 5.1 times faster.
Each has the whole card for itself. CuPy uses its array functions here; a GPU kernel written by hand could be faster, and we have not measured one for point clouds.

Reading the 53-million-point LAZ file costs far more than any of these, so Nova has its own reader, [`examples/laz.py`](../examples/laz.py)
(`python3 bench/lidar.py ign rounds=2 read`, ms; every reader gives the same f32 points and classes, checked value by value; raw output in `paper/results/lidar-read-*.txt`):

| Reader | IGN (COPC), 52.96 M points | Autzen (LAZ), 10.65 M points |
|---|---|---|
| **Nova `laz.read`**: all cores, only the fields needed, points made by a Nova kernel | **3358** | **657** |
| `laspy.read` (with lazrs, all cores, every field), then NumPy | 6010 | 1317 |
| terrio `read_points` in 8 threads, one strip of the tile each | 8510 | |
| terrio `read_points` (one core), then NumPy | 25742 | 5279 |

- terrio reads on one core: `set_max_threads(8)`, `RAYON_NUM_THREADS=8` or reading in chunks changed nothing. Its fastest way we found is 8 threads, each reading one strip of the COPC tile with `bounds=`
  (4 or 16 strips were slower). Against that, Nova's reader is 2.5 times faster; against terrio's normal `read_points`, 7.7 times. For a plain LAZ file like Autzen, strips are slower (7.7 s), because every thread decodes the whole file.
- Most of Nova's gain comes from the open-source Rust decoder lazrs, which `laz.read` uses through laspy: it decompresses the file's chunks in parallel and, for LAS 1.4 files, only the fields asked for.
  Nova's own part: turning the file's records into f32 points takes 0.08 s in one Nova kernel, against 1.1 s in NumPy.
- The rest (about 3.2 s) is the LAZ decompression itself. For a file used again and again, `laz.read(..., cache="folder")` keeps an uncompressed copy: later reads took 0.1 to 0.2 s (from the operating system's memory; from a disk it depends on the disk).

A whole job, from the IGN file to the four rasters of "points to raster" in NumPy ([`bench/lidar_job.py`](../bench/lidar_job.py), each tool in its own process, `paper/results/lidar-job-ign.txt`):
**3.40 s with Nova** (reading, then the GPU with its copies), 10.41 s with terrio read in strips by 8 threads, 23.99 s with terrio's `read_points`. terrio's `grid` step ran on one core in both; it takes about 1.2 s, or 0.4 s in bands.
The smallest and largest heights and the counts are identical in every cell; the means differ by up to 0.00006 m (Nova's heights are 32-bit).

**Real rasters** (`examples/zonal.nova`): 8192 x 8192 cells of 10 m in the Alps around Mont Blanc: Sentinel-2 L2A (15 September 2024), Copernicus GLO-30 elevation and ESA WorldCover 2021 land cover on one grid (`bench/realraster.py`).

| Work | Nova, GPU | Nova, CPU | Numba, CPU | CuPy, GPU | xarray-spatial | terrio | Other |
|---|---|---|---|---|---|---|---|
| Elevation statistics by land-cover class (count, sum, min, max) | **12.4** | 44.7 | 29.2 | 165 | 206 (GPU), 7704 (CPU) | 1822 | NumPy 1009, SciPy 11964 |
| NDVI statistics by class, from 16-bit bands | **12.9** | 60.9 | 36.2 | 189 | GPU out of memory, 7740 (CPU) | 2105 (NDVI by NumPy) | NumPy 1280, SciPy 35059 |
| Elevation histogram, 500 bins | **2.4** | 55.3 | 42.1 | 30.9 | | | GDAL 298, NumPy 376 |

- **Nova on the GPU is the fastest in all three**, 2.4 to 18 times faster than Numba on the CPU and 13 to 15 times faster than CuPy.
- **On the CPU, Numba is faster than Nova here**: 1.5 to 1.7 times for statistics by zone, 1.3 times for the histogram. Neighbouring cells add to the same few places; this was measured with version 1.0.0. The reasons are now found, and Nova is now equal or faster in two of the three: see [Faster CPU code in version 1.0.2](#faster-cpu-code-in-version-102).
- terrio needs polygons, made from the land-cover raster with its `polygonize` and `dissolve` before timing; it then took 41 times longer than Nova's CPU code (measured in a separate run with Nova and Numba, in which Nova took 44.4 ms and Numba 34.8 ms). xarray-spatial adds in 32 bits (sums off by about 3e-8); the others in 64 bits.

## Speed on a laptop CPU (4 cores, i5-10400H, AVX2, median ms, lower is better)

| Work | Nova, tuned | Nova, not tuned | C, merged by hand | C, step by step | NumPy |
|---|---|---|---|---|---|
| Image preparation, 1920x1080 | 1.60 | 1.67 | 1.63 | 10.33 | 19.24 |
| Image preparation, 3840x2160 | 6.60 | 6.68 | 6.63 | 41.66 | 110.62 |
| Edge detection, 1920x1080 | 1.52 | 2.28 | 1.75 | 4.86 | - |
| Edge detection, 3840x2160 | 6.83 | 13.86 | 7.76 | 20.50 | - |

From `bench/run.py`, one run, 25 rounds taking turns. NumPy used one core and the others used all of them. Rust was not installed, so it was not compared.
Nova equals the hand-merged C for image preparation and was about 13% quicker than it for edge detection, but only after tuning.
Times on this laptop vary between runs, so treat small differences as noise.

## Speed on the first workspace's CPU (2 cores, Xeon 2.6 GHz, median ms, lower is better)

| Work | Nova, tuned | C, merged by hand | C, step by step | Rust | NumPy |
|---|---|---|---|---|---|
| Image preparation, 1920x1080 | 3.19 | 2.67 | 14.66 | 3.84 | 45.22 |
| Image preparation, 3840x2160 | 11.85 | 11.69 | 67.47 | 12.52 | 279.86 |
| Edge detection, 1920x1080 | 4.51 | 4.38 | 9.08 | 6.14 | - |
| Edge detection, 3840x2160 | 13.71 | 12.35 | 24.68 | 14.72 | - |

NumPy used one core for this work, and the others used two. The workspace is a shared machine, so differences under about 20% are noise. The Rust edge detection is not as
heavily optimized as the expert C version. These numbers say nothing about GPU speed.

## Matrix multiplication against OpenBLAS

Nova recognizes `out[i, j] = sum(k in 0..K) a[i, k] * b[k, j]` and generates its own cache-blocked engine (`matmul_gen.py`).
f32, 2 cores with AVX-512, billion operations per second (higher is better), median of 5 rounds, each engine in its own process.
OpenBLAS 0.3.34 chose its own AVX-512 code, and the column shows its better result of 1 or 2 threads.

| Size | Best OpenBLAS | Nova | Nova / OpenBLAS |
|---|---|---|---|
| 16 | 101 | 105 | 1.04x |
| 64 | 195 | 189 | 0.97x |
| 100 | 182 | 168 | 0.92x |
| 128 | 149 | 314 | 2.11x |
| 200 | 204 | 350 | 1.72x |
| 256 | 274 | 378 | 1.38x |
| 384 | 300 | 374 | 1.25x |
| 512 | 296 | 344 | 1.16x |
| 768 | 344 | 333 | 0.97x |
| 1024 | 344 | 336 | 0.98x |
| 2048 | 349 | 326 | 0.93x |
| 3000 | 364 | 330 | 0.91x |

These are results without tuning; tuning did not reliably improve them. Run `python3 bench/blas.py` to repeat this (needs NumPy from pip).
Results in f64 have not been measured.

### The same test on the laptop (4 cores, i5-10400H, AVX2)
OpenBLAS 0.3.34 chose its Haswell (AVX2) code, with its better result of 1 or 8 threads.

| Size (rows x inner x columns) | Best OpenBLAS | Nova, not tuned | Nova, tuned | Tuned / OpenBLAS |
|---|---|---|---|---|
| 8 | 6 | 9 | 9 | 1.53x |
| 16 | 25 | 34 | 40 | 1.65x |
| 32 | 53 | 57 | 53 | 1.01x |
| 64 | 84 | 83 | 80 | 0.95x |
| 100 | 164 | 76 | 93 | 0.57x |
| 128 | 266 | 323 | 346 | 1.30x |
| 200 | 334 | 373 | 397 | 1.19x |
| 256 | 403 | 383 | 439 | 1.09x |
| 384 | 467 | 389 | 472 | 1.01x |
| 512 | 462 | 249 | 475 | 1.03x |
| 768 | 437 | 432 | 434 | 0.99x |
| 1024 | 400 | 402 | 410 | 1.02x |
| 2048 | 419 | 385 | 396 | 0.94x |
| 3000 | 404 | 399 | 396 | 0.98x |
| 1000 x 64 x 1000 | 419 | 414 | 424 | 1.01x |
| 64 x 1000 x 64 | 246 | 439 | 442 | 1.80x |
| 2000 x 200 x 100 | 427 | 430 | 435 | 1.02x |

Nova clearly loses at size 100 and is about equal from 384 up. Without tuning it is much slower at 512 (249 against 462).

## GPU speed
Quadro T2000 laptop GPU, driver 550.163.01, median ms, lower is better, from `bench/gpu.py`. The arrays are already on the GPU; copies are not included.
Every result was checked against the CPU before it was timed, all versions took turns, and all had their arguments prepared before the clock started.
Hand-written CUDA (`bench/hand.cu`) got its best block size and the better of clang and nvcc 12.0. "Nova, simple" is the plain code from `nova.py emit -t cuda`.

| Image work | Nova, tuned | Nova, not tuned | Nova, simple | CUDA by hand | Nova on the CPU | Nova, tuned, with copies |
|---|---|---|---|---|---|---|
| Image preparation, 1920x1080 | 0.206 | 0.206 | 0.321 | 0.272 | 1.60 | 3.00 |
| Image preparation, 3840x2160 | 0.806 | 0.806 | 1.254 | 1.075 | 6.60 | 11.81 |
| Edge detection, 1920x1080 | 0.251 | 0.253 | 0.423 | 0.365 | 1.52 | 3.23 |
| Edge detection, 3840x2160 | 1.018 | 0.998 | 1.661 | 1.438 | 6.83 | 12.46 |

In this table Nova uses only its own engine:

| Matrix size | Nova, tuned | Nova, not tuned | cuBLAS 12.0 | cuBLAS time / Nova, tuned | CUDA by hand, tiled | CUDA by hand, simple |
|---|---|---|---|---|---|---|
| 128 | 0.018 | 0.022 | 0.014 | 0.78x | 0.015 | 0.017 |
| 256 | 0.037 | 0.038 | 0.041 | 1.11x | 0.075 | 0.091 |
| 384 | 0.069 | 0.080 | 0.068 | 0.99x | 0.242 | 0.279 |
| 512 | 0.108 | 0.113 | 0.128 | 1.19x | 0.598 | 0.713 |
| 768 | 0.356 | 0.375 | 0.470 | 1.32x | 2.009 | 2.406 |
| 1000 | 0.745 | 0.749 | 0.964 | 1.29x | 4.696 | 5.423 |
| 1024 | 0.725 | 0.774 | 1.161 | 1.60x | 4.775 | 5.642 |
| 1500 | 2.537 | 2.607 | 2.100 | 0.83x | 15.420 | 18.549 |
| 2000 | 5.600 | 5.789 | 6.234 | 1.11x | 35.068 | 43.593 |
| 2048 | 5.688 | 6.111 | 4.791 | 0.84x | 36.695 | 46.045 |
| 3000 | 18.213 | 19.877 | 20.399 | 1.12x | 113.592 | 148.007 |

- **Images:** tuned Nova takes 24 to 31% less time than the hand-written CUDA. The hand-written code does not use shared-memory tiles or several pixels per thread. An expert who adds them by hand could match Nova.
- **Matrices:** Nova beats cuBLAS at 7 of these 11 sizes, taking about 10 to 38% less time. It ties at 384, and **loses at 128, 1500 and 2048**. At 128 it also loses to the hand-written CUDA.
- At 2048 cuBLAS already runs close to this GPU's limit of about 3.7 trillion operations per second, so there is almost nothing left to win.
- **Using cuBLAS from Nova:** if cuBLAS is already installed, `tune()` now tries it too and keeps it only where it is faster. The speed is then cuBLAS's, not Nova's. Nova works without it, and `Gpu(cublas=False)` turns it off.
  In a check on battery power the tuner chose cuBLAS at 1500 and 2048, and Nova's engine at 128, 384 and 1024. The full benchmark has not been repeated with this choice yet.
- **Matrix steps inside a longer pipeline** now keep the fast engine. Before, a step of the same size after the multiplication, such as `t[i, j] - 3.0`, turned it into a plain loop.
  One example of three steps at size 512 went from 52 to 2-3 ms on the CPU (not tuned), and from 0.82 to 0.15 ms on the GPU (tuned). This compares Nova only with its older version.
- Only cuBLAS 12.0 (2023), square f32 matrices and this one GPU were tested here. With cuBLAS 13.11 and size 4096, cuBLAS was faster on all three GPUs of [the next section](#three-gpus-a-laptops-an-rtx-4090-and-an-a100).
- When images are copied in and out of ordinary memory for each call, the CPU is faster than the GPU.

### How it gets fast
`gpu_kernels.py` and `gpu_matmul.py` generate many versions, and `GpuPipeline.tune()` picks the fastest:
- All steps for a small tile run in one kernel, with temporaries in the GPU's fast shared memory. Tiles far from the edges skip the edge checks.
- Each thread calculates several neighbouring results.
- Indexes use 32 bits when the compiler can prove that they fit, and 64 bits otherwise.
- `f32(u8) / 255.0` runs without a division, but only after checking that all 256 possible results are exactly the same.
- For softmax and similar steps, the threads of a block share one row: they add up its parts, combine them, and use the result, all in one kernel.
- `exp`, `log`, `sin`, `cos` and `pow` are Nova's own on the GPU, at most 3 units off in the last digit in the tests. The f32 versions of `exp` and `log` are also used on the CPU.
- For matrices, each thread keeps a tile of the result in registers and requests the next data early.

## Adding steps on the CPU, after version 1.0.0
From `bench/scatter.py`, 2026-12-31, on another laptop (Intel i9-10885H, 8 cores, 16 threads): `+=`, `max=` and `min=` now, in version 1.0.0, and in Numba.
Synthetic data, 8192 x 8192 cells. Median ms, the mean of two runs, lower is better. Every result was checked against NumPy first.
"Numba, tables apart" is the same Numba loop with the threads' tables 128 bytes apart, as Nova now does.

| Work | Threads | Nova 1.0.1 | Nova 1.0.0 | Numba | Numba, tables apart |
|---|---|---|---|---|---|
| 11 zones, numbered 0 to 10 | 1 | 146.0 | 716.7 | 142.9 | 141.0 |
| 11 zones, numbered 0 to 10 | 8 | 38.9 | 168.3 | 92.8 | 31.5 |
| 11 zones, numbered 0 to 10 | 16 | 24.9 | 79.7 | 60.6 | 32.1 |
| Land-cover codes, 10 to 100 | 1 | 152.6 | 724.6 | 141.5 | 140.9 |
| Land-cover codes, 10 to 100 | 8 | 38.4 | 43.2 | 34.9 | 35.3 |
| Land-cover codes, 10 to 100 | 16 | 32.7 | 52.4 | 37.7 | 32.2 |
| Histogram, 500 bins | 1 | 191.9 | 390.6 | 183.6 | - |
| Histogram, 500 bins | 8 | 45.9 | 53.0 | 47.3 | - |
| Histogram, 500 bins | 16 | 33.0 | 45.3 | 43.6 | - |
| 20 million points to 2 rasters | 1 | 187.9 | 322.2 | - | - |
| 20 million points to 2 rasters | 8 | 69.9 | 72.9 | - | - |
| 20 million points to 2 rasters | 16 | 50.7 | 57.1 | - | - |

Two things made version 1.0.0 slow:
- **False sharing.** Each thread adds to its own copy of the outputs, but the copies lay directly next to each other. With few zones, several threads wrote to the same 64 bytes (one cache line) and waited for each other. The copies are now 128 bytes apart. Numba's usual loop has the same problem.
- **Atomic operations on one thread.** With one thread, Nova used the slow operations that protect against other threads. It now uses plain ones.

What it means:
- **One thread:** 4.7 to 4.9 times faster than before for statistics by zone, 2 times for the histogram. Nova still takes 2 to 8% longer than Numba.
- **Many threads:** 3 to 4 times faster than before with 11 zones. With land-cover codes on 8 threads the gain is only 1.1 times, and Nova takes 10% longer than Numba.
- **Numba with its tables apart is a strong rival:** with 11 zones on 8 threads, Nova takes 23% longer than that loop.
- The Alps rasters were measured again on the first laptop with version 1.0.2: see the next section.

## Faster CPU code in version 1.0.2
Measured on the first laptop (i5-10400H, 4 cores, 8 threads), 2026-12-31, plugged in, with a browser open. Every result was checked against NumPy first.

**Slope and hillshade**, 8192 x 8192 cells, no missing cells, the same number of threads for every tool (`bench/cores.py`, median ms of 3 rounds, `paper/results/cores-8192-1.0.2.txt`):

| Threads | Nova | Numba | terrio | GDAL | Nova, reusing its arrays | Numba, reusing its arrays |
|---|---|---|---|---|---|---|
| 1 | **93.6** | 95.9 | 533 | 1424 | 63.0 | 63.7 |
| 4 | **56.6** | 63.8 | 171 | 368 | **26.1** | 43.2 |
| 8 | **58.8** | 75.6 | 152 | 315 | **25.7** | 45.9 |

The same with 8.6 % of the cells missing:

| Threads | Nova | Numba | terrio | GDAL | Nova, reusing its arrays | Numba, reusing its arrays |
|---|---|---|---|---|---|---|
| 1 | 173 | **138** | 2172 | 3016 | 135 | **95.0** |
| 4 | **75.7** | 80.3 | 640 | 767 | **43.2** | 57.2 |
| 8 | **80.7** | 96.3 | 704 | 680 | **41.5** | 59.3 |

Compare the tools inside one table, not with the older table: the computer was slower in this run (Numba's own code did not change, but took up to 21 % longer). With missing cells the rounds also differed a lot: by up to 38 % with new arrays, and up to 63 % with arrays that are used again.

**Real rasters**, 8 threads, 8192 x 8192 cells of the Alps (`bench/zonal.py`, median ms of 5 rounds, `paper/results/zonal-alps-cpu-1.0.2.txt`):

| Work | Nova 1.0.2 | Nova 1.0.0 | Numba, same run as Nova 1.0.2 |
|---|---|---|---|
| Elevation statistics by land-cover class | 30.0 | 44.7 | 30.1 |
| NDVI statistics by class, from 16-bit bands | 52.9 | 60.9 | **37.7** |
| Elevation histogram, 500 bins | **22.8** | 55.3 | 42.6 |

What changed:
- **Writing past the caches.** Before a normal write, the CPU reads the old values from memory, although they are about to be replaced. With 4 threads or more, memory is the limit, so this costs much time. Nova now computes 1024 values in the cache and writes them directly to memory ("streaming"). It does this only with several threads, and for outputs larger than twice the largest cache (at least 16 MB).
- **Adding block by block.** When neighbouring cells add to the same zone, each addition waits for the one before. Nova now adds 8 cells of one zone in registers, decimals still in their usual order. Counts take turns between 4 small tables. This is used for up to 4096 places.
- **One division less per value** in the slope formula: `1 / (8 cell)` is calculated once, as in the Numba loop.

Where Numba still wins: NDVI statistics by class (Nova takes 1.4 times as long), and maps with missing cells on one thread. We also tried to follow every change of zone inside a block; that was slower on the real map, so it is not used.

## Three GPUs: a laptop's, an RTX 4090 and an A100
From `bench/gpus.py`, 2026-12-31: the same Nova programs on a laptop's Quadro RTX 3000 (Turing, 6 GB) and on two rented GPUs, an RTX 4090 (Ada, 24 GB) and an A100 (Ampere, 40 GB).
Median ms of 3 rounds, lower is better, the fastest is bold. The arrays are already on the GPU; copies, compiling and tuning are not included.
Every result was checked against NumPy first. Before the benchmark, all of `tests/test_gpu.py` passed on each of the three GPUs.
Versions: CuPy 14.3.0, cuBLAS 13.11, clang 21 on the laptop and clang 18 on the rented machines. In this table Nova never uses cuBLAS.
"Nova, tuned on the RTX 3000" runs on the other GPUs with the settings that `tune()` found on the laptop.

| Work | GPU | Nova, tuned | Nova, not tuned | Nova, tuned on the RTX 3000 | CUDA by hand | CuPy | cuBLAS 13.11 |
|---|---|---|---|---|---|---|---|
| Image preparation, 3840 x 2160 | Quadro RTX 3000 (laptop) | 0.552 | **0.549** | same as tuned | 0.583 | 0.825 | - |
| Image preparation, 3840 x 2160 | RTX 4090 | 0.144 | 0.144 | 0.144 | **0.143** | 0.150 | - |
| Image preparation, 3840 x 2160 | A100 SXM4 40 GB | **0.121** | **0.121** | **0.121** | 0.127 | 0.179 | - |
| Edge detection, 3840 x 2160 | Quadro RTX 3000 (laptop) | **0.687** | 0.704 | same as tuned | 0.965 | 2.055 | - |
| Edge detection, 3840 x 2160 | RTX 4090 | **0.151** | 0.154 | 0.159 | 0.220 | 0.353 | - |
| Edge detection, 3840 x 2160 | A100 SXM4 40 GB | **0.144** | 0.152 | 0.177 | 0.225 | 0.504 | - |
| Smoothing, slope and hillshade, 8192 x 8192 | Quadro RTX 3000 (laptop) | **5.596** | 5.897 | same as tuned | 8.048 | 28.7 | - |
| Smoothing, slope and hillshade, 8192 x 8192 | RTX 4090 | **0.889** | 0.902 | 0.907 | 1.470 | 7.080 | - |
| Smoothing, slope and hillshade, 8192 x 8192 | A100 SXM4 40 GB | **0.863** | 0.935 | **0.863** | 1.460 | 5.283 | - |
| Aspect, TRI, TPI and roughness, 8192 x 8192 | Quadro RTX 3000 (laptop) | **6.325** | 6.984 | same as tuned | - | 240.4 | - |
| Aspect, TRI, TPI and roughness, 8192 x 8192 | RTX 4090 | **1.497** | 1.500 | 1.507 | - | 65.3 | - |
| Aspect, TRI, TPI and roughness, 8192 x 8192 | A100 SXM4 40 GB | 1.200 | 1.251 | **1.148** | - | 47.2 | - |
| 20 million points to 4 rasters | Quadro RTX 3000 (laptop) | **6.819** | 6.994 | same as tuned | - | 35.0 | - |
| 20 million points to 4 rasters | RTX 4090 | **1.120** | 1.435 | 1.176 | - | 8.319 | - |
| 20 million points to 4 rasters | A100 SXM4 40 GB | **1.409** | 1.420 | 1.652 | - | 9.002 | - |
| Matrices, 4096 x 4096 | Quadro RTX 3000 (laptop) | 37.0 | 40.8 | same as tuned | - | - | **33.1** |
| Matrices, 4096 x 4096 | RTX 4090 | 3.225 | 3.748 | 3.223 | - | - | **2.616** |
| Matrices, 4096 x 4096 | A100 SXM4 40 GB | 8.088 | 7.989 | 8.085 | - | - | **7.285** |

- **The same programs run correctly and fast on three generations of GPU**, without changes.
- **Against hand-written CUDA:** equal within 6% for image preparation. For edge detection and slope with hillshade, the hand-written code takes 1.4 to 1.7 times as long. As above, it does not use shared-memory tiles, so an expert could close this gap.
  Hand-written code was not tried for the four maps and the points.
- **Against CuPy:** 1.04 to 1.5 times for image preparation, which CuPy can merge into one kernel, and 2.3 to 8 times for edges, slope and points. The gap of 38 to 44 times for the four maps is not a fair picture of the GPU's limits:
  the CuPy version is written as plain array expressions, so each small operation reads and writes the whole map.
- **Nova loses to cuBLAS** at this matrix size on all three GPUs: it takes 11 to 23% longer.
- **How much tuning helps:** often little. Without it, 13 of the 18 cases are within 6% of the tuned version. The largest losses are on the RTX 4090: 28% for points and 16% for matrices.
- **Settings from another GPU are not always good:** on the RTX 4090 they cost at most 5%, but on the A100 23% for edges and 17% for points, more than not tuning at all. So tune on the GPU that will do the work, or don't tune.
- **The tuner is not perfect:** on the A100 the laptop's settings were 4% faster for the four maps than the ones tuned there, and for matrices no tuning was 1% faster.
- Tuning all six programs at these sizes took about 7 to 13 minutes on each GPU, because hundreds of versions are loaded and timed at full size.
- One machine of each kind was measured. The raw results are in `paper/results/gpus-*.json`.

## Google Colab: rasters and point clouds on a Tesla T4
From [`bench/geospatial_benchmark.ipynb`](../bench/geospatial_benchmark.ipynb), run on Google Colab on 2026-12-31 with Nova 1.0.2: 2 CPU threads and a Tesla T4. The notebook in the repository contains this run, and you can [run it yourself in Colab](https://colab.research.google.com/github/BAHLOULMostafa/nova/blob/main/bench/geospatial_benchmark.ipynb).
Median ms of 3 rounds, lower is better, the fastest is bold. Every tool ran in its own process with the same number of CPU threads and made new output arrays in each call. Every result was checked first. Nova was tuned; tuning is not in the times.

![Hillshade, slope, NDVI, spread of near infrared, roughness and NDVI by land cover around Toubkal, made by Nova](../website/images/colab-toubkal.jpg)

**Rasters around Toubkal, Morocco, CPU** (elevation 3500 x 2900 cells of 30 m, Sentinel-2 4096 x 4096 cells of 10 m):

| Work | Nova | Numba | GDAL | terrio | NumPy | OpenCV | SciPy |
|---|---|---|---|---|---|---|---|
| Slope and hillshade | **27.7** | 36.2 | 125.5 | 102.0 | 448.2 | - | - |
| TRI, TPI and roughness | 40.6 | **31.9** | 316.0 | 108.0 | 869.8 | - | - |
| NDVI | 16.2 | **15.7** | - | - | 188.7 | - | - |
| 7 x 7 average and spread | 71.2 | **45.7** | - | - | - | 225.6 | 1321 |
| Statistics by zone | 34.7 | **32.8** | - | - | 456.0 | - | - |
| Whole job, GeoTIFF to GeoTIFF | **1033** | 1067 | 1607 | 1325 | - | - | - |

![Raster jobs on the CPU: time of each tool compared with Nova](../website/images/colab-rasters-cpu.png)

**The same on the Tesla T4**, with the data already on the GPU, and with copying it in and the results out:

| Work | Nova | CuPy | Nova, with copies | CuPy, with copies |
|---|---|---|---|---|
| Slope and hillshade | **0.63** | 0.96 | **44.0** | 44.1 |
| TRI, TPI and roughness | **0.84** | 1.16 | 60.9 | **59.1** |
| NDVI | **0.56** | 0.58 | 43.5 | **41.4** |
| 7 x 7 average and spread | **1.20** | 6.07 | **69.8** | 79.3 |
| Statistics by zone | **2.76** | 77.0 | **22.3** | 99.3 |

![Raster jobs on the Tesla T4: CuPy's time compared with Nova](../website/images/colab-rasters-gpu.png)

![Surface, height of trees and buildings, point density and a slice through the Autzen point cloud, made by Nova](../website/images/colab-autzen.jpg)

**Autzen point cloud, 10.7 million points, CPU:**

| Work | Nova | Numba | PDAL | terrio | NumPy | SciPy | Open3D | laspy |
|---|---|---|---|---|---|---|---|---|
| Statistics per cell | 236.9 | **192.3** | 1606 | 426.5 | 478.4 | - | - | - |
| Surface, ground, canopy models | 182.5 | **153.5** | - | 1063 | 401.4 | - | - | - |
| Height above ground | **91.7** | 102.8 | - | - | 845.0 | 669.8 | - | - |
| Distance between flight lines | 2108 | - | - | - | - | **1377** | 1761 | - |
| Read a LAZ file | **2999** | - | 9882 | 8640 | - | - | - | 6219 |
| Whole job, LAZ to GeoTIFF | **4678** | 7133 | 9949 | 9733 | - | - | - | - |

![Point-cloud jobs on the CPU: time of each tool compared with Nova](../website/images/colab-points-cpu.png)

**The same on the Tesla T4:**

| Work | Nova | CuPy | Nova, with copies | CuPy, with copies |
|---|---|---|---|---|
| Statistics per cell | **3.10** | 43.6 | **48.8** | 93.0 |
| Surface, ground, canopy models | **2.02** | 38.8 | **50.4** | 88.1 |
| Height above ground | **0.93** | 22.3 | **48.5** | 73.9 |
| Distance between flight lines | - | - | 340.5 | - |

![Point-cloud jobs on the Tesla T4: CuPy's time compared with Nova](../website/images/colab-points-gpu.png)

- **On this CPU, a Numba loop written by hand often wins:** 1.6 times faster than Nova for the 7 x 7 average and spread, 1.3 times for TRI, TPI and roughness, and 1.2 times for two of the three point jobs. Nova is 1.3 times faster for slope and hillshade.
- **Against GDAL, PDAL and terrio,** Nova is 1.3 to 1.6 times faster for the whole raster job with files, and 2.1 times faster for the whole point job. For the calculations alone it is 1.8 to 7.8 times faster.
- **Distance between flight lines:** on the CPU, SciPy is 1.5 times faster than Nova and Open3D 1.2 times. On the GPU, Nova is 4 times faster than SciPy, copies included.
- **On the GPU with the data already there,** Nova is faster than CuPy in every job except NDVI, where they are equal: 1.4 to 5 times for the maps, and 14 to 28 times for the jobs that add to cells or zones or look up heights. CuPy was used as most people use it, not with kernels written by hand.
- **Copies change the picture.** For four of the five raster jobs, one single call with copies is slower on this GPU than on the CPU, and Nova and CuPy are equal in three of them. For the point clouds, Nova on the GPU is 1.9 to 4 times faster than the fastest CPU tool, copies included.
- One run on a shared computer: differences under about 10 % can change from run to run. Nova's full tests were not run on this GPU. The raw output is in `paper/results/colab-t4.txt`.

Data: Copernicus DEM GLO-30 (© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved); contains modified Copernicus Sentinel data 2024; © ESA WorldCover project 2021; Autzen point cloud from PDAL's sample data.

## Nova against Numba, JAX, Taichi and Triton
From `bench/others.py` on the same laptop (Quadro T2000, i5-10400H), 2026-12-29. Median ms of 3 rounds, lower is better, the fastest is bold.
Versions: Triton 3.8.0 with PyTorch 2.14.1, JAX 0.12.2, Taichi 1.7.4, Numba 0.68.1 with numba-cuda 0.30.4.
Each tool ran alone in its own process. It got several versions of the same work (simple steps, steps merged by hand, block sizes, thread counts), and only its fastest counts.
Every result was checked against NumPy first. A time is one call from Python until the result is ready. Compiling, tuning and GPU copies are not included.

**GPU**

| Work | Nova, tuned | Nova, not tuned | Triton | JAX | Taichi | Numba | cuBLAS 12.0 |
|---|---|---|---|---|---|---|---|
| Image preparation, 1920x1080 | 0.217 | 0.216 | **0.205** | 0.246 | 0.261 | 0.272 | - |
| Image preparation, 3840x2160 | 0.848 | 0.848 | **0.758** | 0.950 | 0.975 | 1.002 | - |
| Edge detection, 1920x1080 | **0.250** | 0.252 | 0.374 | 0.632 | 0.408 | 0.440 | - |
| Edge detection, 3840x2160 | 1.012 | **0.990** | 1.439 | 2.188 | 1.830 | 1.672 | - |
| Matrices, 512 | **0.110** | 0.115 | 0.120 | 0.150 | 1.184 | 1.314 | 0.130 |
| Matrices, 1024 | **0.801** | 0.844 | **0.801** | 0.851 | 16.0 | 10.5 | 1.190 |
| Matrices, 2048 | 6.161 | 6.597 | 6.347 | 6.009 | 174.2 | 81.3 | **5.661** |

**CPU** (Triton only runs on GPUs)

| Work | Nova, tuned | Nova, not tuned | Numba | JAX | Taichi |
|---|---|---|---|---|---|
| Image preparation, 1920x1080 | 1.421 | **1.420** | 1.441 | 1.638 | 2.608 |
| Image preparation, 3840x2160 | 6.683 | 6.573 | 6.536 | **6.393** | 9.442 |
| Edge detection, 1920x1080 | 1.785 | 2.279 | **1.685** | 5.606 | 7.990 |
| Edge detection, 3840x2160 | **6.864** | 13.9 | 7.790 | 29.7 | 17.2 |
| Matrices, 512 | 0.680 | 1.482 | **0.666** | 0.758 | 38.7 |
| Matrices, 1024 | 5.705 | 5.759 | **5.404** | 6.005 | 571.9 |
| Matrices, 2048 | 45.5 | 67.1 | **42.1** | 49.8 | - |

- **Edge detection on the GPU is Nova's clearest win.** The next best, Triton, takes 42 to 49% more time. Nova keeps small tiles of the steps in the GPU's shared memory; the versions written for the other tools do not.
- **Nova loses to Triton for image preparation on the GPU.** Triton takes 6 to 11% less time.
- **Matrices on the GPU:** Nova is first at 512, equal to Triton at 1024, and slower than cuBLAS and JAX at 2048.
- **On the CPU, Nova is not clearly faster than Numba.** Numba is slightly ahead for edge detection at 1920x1080 and for all three matrix sizes (where it calls OpenBLAS). Nova is ahead for edge detection at 3840x2160. Image preparation is about equal between Nova, Numba and JAX at 3840x2160.
- **Nova's tuning matters on the CPU:** without it, edge detection at 3840x2160 takes twice as long.
- Some of Nova's CPU times varied a lot between rounds: one round of edge detection at 1920x1080 took 6.0 ms instead of 1.8.
- Numba and Taichi have no fast matrix engine for the GPU, so they ran simple loops there. Their users would normally call a library.
- Merging: Nova and JAX merged the simple steps themselves. For Numba, Taichi and Triton the merged versions were written by hand.
- We wrote the code for all the tools, and we know Nova best. An expert in another tool may get better times from it. These are also all kinds of work that Nova was built for.
- Numba used the older NVVM compiler from CUDA 12.0. The times at size 2048 are slower than in the "GPU speed" table, for cuBLAS too. The GPU may have been warmer; we did not check why.

## Softmax and layer normalization, inside PyTorch
From `bench/ai.py` on the laptop (Quadro T2000), 2026-12-29. Median ms, lower is better, the fastest is bold. PyTorch 2.14.1, Triton 3.8.0.
All tools worked on the same GPU tensors in one process and took turns. Each result was checked first. Times include the call from Python, but not compiling or tuning.

| Work | Size | Nova, tuned | Nova, not tuned | PyTorch | `torch.compile` | Triton |
|---|---|---|---|---|---|---|
| Softmax | 8192 x 64 | 0.038 | 0.043 | **0.035** | 0.074 | 0.046 |
| Softmax | 4096 x 768 | 0.161 | 0.304 | **0.157** | 0.204 | 0.167 |
| Softmax | 256 x 50257 | **1.095** | 1.561 | 1.182 | 1.634 | 4.166 |
| Softmax, backward | 8192 x 64 | **0.051** | 0.053 | 0.087 | 0.083 | 0.058 |
| Softmax, backward | 4096 x 768 | **0.230** | 0.374 | 0.444 | 0.277 | 0.236 |
| Softmax, backward | 256 x 50257 | **1.517** | 1.518 | 2.077 | 1.967 | 5.038 |
| Layer normalization | 8192 x 64 | **0.041** | 0.043 | 0.152 | 0.070 | 0.047 |
| Layer normalization | 4096 x 768 | **0.164** | 0.303 | 0.184 | 0.203 | 0.170 |
| Layer normalization | 256 x 50257 | 1.259 | 1.267 | 1.103 | **1.045** | 7.753 |

- **Nova is fastest in 6 of 9 rows.** Before the changes below it was fastest in 4.
- **PyTorch's own softmax is still faster for rows of 64 and 768 values:** 8% and 3% less time. Most of that is the call from Python: about 7 µs for Nova, 4 µs for PyTorch. Measured on the GPU alone, Nova's kernels are as fast or faster (see below).
- **Nova loses at layer normalization of very long rows:** `torch.compile` takes 17% less time there.
- **Triton is close** for rows of 64 and 768 values. Our Triton code is poor for very long rows; an expert would split those rows.
- PyTorch's layer normalization also returns the averages and spreads that its backward pass needs, so it does slightly more work.
- These are single operations. A whole training step was measured separately (see the next section).

What made Nova faster (2026-12-29):
- Rows that fit are read once into registers, and a later pass reuses values such as `exp(x - top)` instead of calculating them again.
- Several values are read and written at once (up to 16 bytes), and short rows share a warp (4, 8 or 16 threads per row).
- Softmax's largest value and its sum can be found in one pass ("online softmax"), so long rows are read twice instead of three times.
- A repeated call with the same tensors skips the checks it already did: 7 µs instead of 9.5 µs per call.
- The tuner tries all of these and keeps the fastest; every version is checked against the simple CPU version in the tests.

**16-bit softmax** (f16 data, calculated in f32, like PyTorch). GPU time only, measured with CUDA events, in µs:

| Size | Nova | PyTorch | A plain copy of the data |
|---|---|---|---|
| 8192 x 64 | 14.6 | 14.7 | 14.1 |
| 4096 x 768 | **78.8** | 80.8 | 73.7 |
| 256 x 50257 | 756 | **568** | |

Nova loses for very long 16-bit rows. Nova's own `exp`, which gives the same result on the CPU and the GPU, costs more than PyTorch's, and with 16-bit data that calculation is the limit.

## What Nova could do for AI and LLM training
In the future, Nova could be useful for training AI models and for running them (prediction). Training steps are measured below; prediction has not been measured yet.

**Nova cannot train a model by itself, but it can be the layers inside a PyTorch model.** `bench/train.py` measures whole training steps of a small GPT-style model (attention, layer normalization, linear layers, 40 steps of the Adam optimizer, 32-bit numbers) on the laptop's Quadro T2000. The losses are the same in every version, so the models learn the same thing. Median time per step, lower is better (2026-12-29, measured before the faster softmax above):

| Model | PyTorch | PyTorch, best layouts | `torch.compile` | Nova linear layers | `torch.compile` + Nova linear layers |
|---|---|---|---|---|---|
| small: 6 layers, width 384, 10.9 million parameters | 167.8 ms | 157.8 ms | 165.0 ms | 140.9 ms | **140.0 ms** |
| wide: 4 layers, width 768, 28.9 million parameters | 190.0 ms | 165.7 ms | 207.5 ms | 152.4 ms | **151.5 ms** |

- With Nova's linear layers a training step takes **11% less time than PyTorch's best version** (140.9 against 157.8 ms, and 152.4 against 165.7 ms).
- It uses more GPU memory: 955 against 776 MB for the small model.
- Nova's softmax inside attention made the step slower (180 ms), because PyTorch's attention kernel does more in one step. Nova is not used there.
- 16-bit training with `torch.compile` was much slower on this GPU (707 ms): the T2000 has no fast 16-bit matrix units.
- One small model on one laptop GPU. Large models and other GPUs were not measured.

### Measured so far
All on one laptop (Quadro T2000, i5-10400H). Details are in the tables above.

| Part of AI work | Key number | Compared with |
|---|---|---|
| Preparing images for a model, CPU, 3840x2160 | 6.3x faster (6.6 against 41.7 ms) | The same steps as separate C loops |
| | 17x faster (6.6 against 110.6 ms) | NumPy, which used one core |
| | about equal | Merged C, Numba and JAX |
| Preparing images, GPU, 3840x2160 | 11% less time than JAX, 12% more than Triton | Data already on the GPU |
| Steps that read neighbouring pixels, GPU, 3840x2160 | 30% less time (1.01 against 1.44 ms) | Triton, the next best |
| f32 matrices of size 1024, GPU | 33% less time (0.80 against 1.19 ms) | cuBLAS 12.0 |
| | equal to Triton, 6% less time than JAX | Newer tools |
| f32 matrices of size 2048, GPU | **9% more time** (6.16 against 5.66 ms) | cuBLAS 12.0 |

Merging also saves memory: preparing one 3840x2160 image in separate steps needs four temporary arrays, about 400 MB together. The merged version needs none (calculated from the array sizes).

### What that could mean for a whole training run
Speeding up one part only helps as much as that part's share of the total time. This is a calculation, not a measurement. It assumes that the gains above would stay the same in real training:

| If Nova replaces | Time saved in that part | Part is 5% of training | 20% | 50% |
|---|---|---|---|---|
| Image preparation written as separate CPU loops | 84% | 4.2% | 16.8% | 42.1% |
| Neighbour steps written in Triton | 30% | 1.5% | 5.9% | 14.8% |
| f32 matrices of size 1024 from cuBLAS 12.0 | 33% | 1.6% | 6.5% | 16.3% |

- Image preparation often runs at the same time as training. It only saves time when the GPU has to wait for data.
- The matrix row should **not** be applied to large LLM training. That mostly uses 16-bit numbers and special matrix units (tensor cores), which Nova does not support and this GPU does not have.

### Where Nova could help
1. **Data preparation:** simple steps become one fast loop, on the CPU or the GPU. This is closest to being useful now, for images and similar arrays.
2. **Custom layers and research ideas:** a new operation is written in a few lines, checked for data races and out-of-range indexes, and tuned for the GPU at hand.
3. **Chains of small steps in an LLM**, such as activations, normalization and scaling: merging avoids writing temporary arrays to GPU memory. `torch.compile`, JAX and Triton already do this well, so Nova would have to beat them.
4. **Tuning for each GPU:** `tune()` measures instead of guessing. This might help on GPUs that the big libraries care less about, but only one GPU has been tested.

### What is missing before it can train an LLM
| Missing | Why it matters |
|---|---|
| Automatic gradients | The backward pass must be written by hand for now |
| Fast sums over whole arrays on the GPU | The loss. Column sums are fast now (0.056 ms for 4096 x 256) |
| Tensor cores (16-bit numbers are stored and converted, but not multiplied on tensor cores) | Most of the speed of modern training GPUs |
| Transposed matrices in the fast engine, arrays over 3 dimensions | Attention and the backward pass |
| Several GPUs | Large models do not fit on one |

**A realistic first goal** is not to replace PyTorch, but to write single operations that PyTorch can call. Softmax, layer normalization and linear layers now work that way, and the linear layers make a whole training step faster (above).
