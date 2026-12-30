# Examples

Each `.nova` file holds kernels (one formula per output cell or point) and pipelines (the steps you call from Python).
Load a file and call a pipeline with NumPy arrays; the outputs are filled in place:

```python
import numpy as np, nova
maps = nova.load("examples/geo.nova")              # compiled once, then cached
z = np.random.rand(1000, 1000).astype("f4") * 100   # an elevation grid
aspect = np.zeros_like(z)
maps["aspect_map"](z, aspect)                       # degrees from north, like gdaldem aspect
```

Check a file without running it: `python3 nova.py check examples/geo.nova`.
How the language works is in [`docs/`](../docs/1-getting-started.md); the speed of every example against other tools is in the main [README](../README.md).

## Results on real data
Every picture below was calculated by these examples from public data; `python3 examples/gallery.py` makes them again (it needs the data prepared by the benchmarks, see the top of that file).
The same pictures are on the [website](../website/index.html).

**LiDAR** (`lidar.nova`): 52.96 million points of an IGN LiDAR HD tile near Annecy, cells of 0.5 m. All four rasters in one pass over the points: 19.6 ms on the GPU (86 ms with the copies from and to NumPy), 216 ms on the CPU. Reading the LAZ file with `laz.py` takes 3.4 s.

| Surface model (highest point), shaded | Ground model (lowest ground point), shaded |
|---|---|
| ![Shaded surface model of a town: buildings, trees and roads](../website/images/lidar-dsm.jpg) | ![Shaded ground model without buildings and trees](../website/images/lidar-dtm.jpg) |
| **Canopy height** (surface minus ground) | **Point density** |
| ![Canopy height: trees in green, roofs in grey](../website/images/lidar-chm.jpg) | ![Point density, higher where flight lines overlap](../website/images/lidar-density.jpg) |

**Distance between two flight lines** (`nearest.py`, exact, up to 10 ft): PDAL's Autzen cloud, 1.36 million against 1.49 million points. Grey: no point of the other line within 10 ft.

![Distance from one flight line to the nearest point of another](../website/images/c2c-autzen.jpg)

**Terrain** (`terrain.nova`, `analysis.nova`): Copernicus GLO-30 elevation around Mont Blanc, 1200 x 1200 cells of 30 m.

| Hillshade | Slope | Curvature |
|---|---|---|
| ![Hillshade of the Mont Blanc massif](../website/images/terrain-hillshade.jpg) | ![Slope in degrees](../website/images/terrain-slope.jpg) | ![Curvature: valleys blue, ridges red](../website/images/terrain-curvature.jpg) |

**Sentinel-2 and land cover** (`geo.nova`, `zonal.nova`): 8192 x 8192 cells of 10 m in the Alps. Statistics by class took 12.4 ms on the GPU, the histogram 2.4 ms.

| NDVI from the 16-bit bands | Elevation histogram |
|---|---|
| ![NDVI map of the Alps](../website/images/ndvi-alps.jpg) | ![Elevation histogram](../website/images/histogram-alps.png) |

![Mean elevation and mean NDVI for each land-cover class](../website/images/zonal-classes.png)

**Speed** on the same real data, every tool (log scale, Nova in blue): reading the LAZ file, the LiDAR rasters with the GPU copies from and to NumPy included, and statistics by land cover with the data in place; numbers in the main [README](../README.md#real-data-lidar-sentinel-2-and-land-cover)):

![Times on real data for Nova, CuPy, Numba, NumPy, terrio and others](../website/images/speed-realdata.png)

Data: LiDAR HD © IGN (Etalab Open Licence 2.0). Contains modified Copernicus Sentinel data 2024. Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. ESA WorldCover 2021 (CC BY 4.0). Autzen: PDAL sample data.

## By topic

### Terrain (elevation grids)
| File | Pipelines | What it does |
|---|---|---|
| [`terrain.nova`](terrain.nova) | `terrain`, `relief`, `terrain_nodata`, `relief_nodata` | Smoothing, slope and hillshade, also with missing cells (like `gdaldem -compute_edges`) |
| [`terrain.py`](terrain.py) | | Runs `terrain.nova` on a GeoTIFF file, also in tiles for files larger than memory: `python3 examples/terrain.py heights.tif out` |
| [`geo.nova`](geo.nova) | `aspect_map`, `tri_map`, `tpi_map`, `roughness_map`, `all_maps`, `ndvi_map` | Aspect, TRI, TPI and roughness like `gdaldem`; NDVI from two 16-bit bands |

### Raster analysis
| File | Pipelines | What it does |
|---|---|---|
| [`analysis.nova`](analysis.nova) | `spectral`, `focal_stats`, `downsample`, `upsample`, `flow_direction`, `curvatures`, `suitability` | Spectral indices (NDWI, SAVI, EVI, NBR), 5 x 5 mean/min/max, 2 x 2 averaging, bilinear upsampling, D8 flow direction, curvature, weighted-overlay suitability |
| [`zonal.nova`](zonal.nova) | `zonal_stats`, `ndvi_by_zone`, `histogram` | Count, sum, min and max of a raster for each zone of another (for example land-cover classes); NDVI by zone straight from 16-bit bands; histograms |

### Point clouds and LiDAR
| File | Pipelines | What it does |
|---|---|---|
| [`lidar.nova`](lidar.nova) | `stats`, `surfaces` | Points to rasters in one pass: min, max, mean and count per cell; surface, ground, canopy-height and density rasters |
| [`points.nova`](points.nova) | `move_and_crop`, `height_above_ground`, `cloud_distance`, `grid_distance`, `grid_distance3` | Move, turn and crop points; height above a DEM; nearest-point distances |
| [`laz.py`](laz.py) | | Fast LAS/LAZ reader: all cores, only the fields needed, f32 points made by a Nova kernel (`lidar.nova`'s `to_local`); `cache=` for files read again and again. Needs `pip install laspy lazrs` |
| [`nearest.py`](nearest.py) | | Exact nearest-point distance between two clouds with a grid, on the CPU or GPU; `max_dist=` for flight lines that overlap only in part |
| [`gallery.py`](gallery.py) | | Makes the pictures above from real data, with the examples |

### AI and images
| File | Pipelines | What it does |
|---|---|---|
| [`ai.nova`](ai.nova) | `softmax`, `layer_norm`, `linear` and their backward passes, `softmax_f16`, `softmax_bf16` | Operations of language models |
| [`torch_softmax.py`](torch_softmax.py), [`torch_layer_norm.py`](torch_layer_norm.py), [`torch_linear.py`](torch_linear.py) | | The same as PyTorch functions with gradients, on PyTorch's GPU tensors without copies |
| [`image.nova`](image.nova) | `prepare`, `edges`, `matmul` | Image preparation for a model, edge detection, matrix multiplication |

### Safety
| File | What it shows |
|---|---|
| [`unsafe.nova`](unsafe.nova) | A program Nova refuses: it reads past the end of an array. `python3 nova.py check examples/unsafe.nova` explains why |

## Two short recipes

**Points to a surface model and canopy height** (`lidar.nova`). Use coordinates near 0, so that 32-bit numbers keep the centimetres:

```python
import numpy as np, nova
x, y, z = np.random.rand(3, 100000) * [[100], [100], [30]]          # your points, for example read with laspy
cls = np.where(np.random.rand(100000) < .5, 2, 5).astype("u1")      # ASPRS classes, 2 = ground
cell = 1.0; x0, y0 = x.min() - 0.005, y.max() + 0.005               # the grid's west and north edges
H, W = int((y0 - y.min()) // cell) + 1, int((x.max() - x0) // cell) + 1
p = np.c_[x - x0, y - y0, z].astype("f4")
dsm, dtm, chm, density = (np.zeros((H, W), "f4") for _ in range(4))
nova.load("examples/lidar.nova")["surfaces"](p, cls, 0.0, 0.0, cell, -9999.0, dsm, dtm, chm, density)
```

**Elevation statistics by land-cover class** (`zonal.nova`). Zones are whole numbers from 0 to Z - 1; cells equal to nodata and NaN are left out:

```python
import numpy as np, nova
zone = np.random.randint(0, 10, (2000, 2000)).astype("u1")
dem = (np.random.rand(2000, 2000) * 3000).astype("f4")
n, total, lo, hi = np.zeros(10, "i4"), np.zeros(10, "f8"), np.zeros(10, "f4"), np.zeros(10, "f4")
nova.load("examples/zonal.nova")["zonal_stats"](zone, dem, -9999.0, n, total, lo, hi)
mean = total / np.maximum(n, 1)
```

On an NVIDIA GPU, the same pipelines run with `nova_gpu` (see [`docs/3-python.md`](../docs/3-python.md)). `tune(...)` with your own arrays times the possible versions and keeps the fastest.
