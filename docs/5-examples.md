# 5. Examples

The `examples/` folder has complete programs. Each can be checked with `python3 nova.py check FILE`.

| File | Pipelines | Use |
|---|---|---|
| `image.nova` | `prepare`, `edges`, `matmul` | Prepare photos for an AI model, edge detection, matrix multiplication |
| `ai.nova` | `softmax`, `softmax_back`, `layer_norm`, `layer_norm_train`, `layer_norm_back`, `layer_norm_weights`, `linear`, `linear_back` | Operations from language models, forward and backward |
| `terrain.nova` | `terrain`, `relief`, `terrain_nodata`, `relief_nodata` | Slope and hillshade maps from elevation data, also with missing cells |
| `geo.nova` | `aspect_map`, `tri_map`, `tpi_map`, `roughness_map`, `all_maps`, `ndvi_map` | The other gdaldem products (aspect, TRI, TPI, roughness), all four in one pass, and NDVI from 16-bit satellite bands |
| `points.nova` | `move_and_crop`, `height_above_ground`, `cloud_distance` | Point clouds: move and crop, height above a terrain grid, distance to the nearest point of another cloud |
| `unsafe.nova` | | A program that Nova refuses, to show an error |
| `terrain.py` | | Runs `terrain.nova` on GeoTIFF files, tile by tile: `python3 examples/terrain.py heights.tif out` (options: `--gpu`, `--no-smooth`, `--cell=30`, `--tile=4096`) |
| `torch_*.py` | | Nova pipelines as PyTorch functions with gradients |

## Softmax: a chain with sums
Softmax turns each row of scores into probabilities. Each long sum is its own step:

```nova
kernel largest(x: Gpu[f32, N, K], top: mut Gpu[f32, N]) {
    top[i] = max(k in 0..K) x[i, k]
}
kernel total(x: Gpu[f32, N, K], top: Gpu[f32, N], s: mut Gpu[f32, N]) {
    s[i] = sum(k in 0..K) exp(x[i, k] - top[i])
}
kernel share(x: Gpu[f32, N, K], top: Gpu[f32, N], s: Gpu[f32, N], out: mut Gpu[f32, N, K]) {
    out[i, k] = exp(x[i, k] - top[i]) / s[i]
}
pipeline softmax(x: Gpu[f32, N, K], out: mut Gpu[f32, N, K]) {
    let top: Gpu[f32, N]
    let s: Gpu[f32, N]
    largest(x, top)
    total(x, top, s)
    share(x, top, s, out)
}
```

On the GPU, Nova runs this whole chain as one kernel per row.

## Matrix multiplication
Written as a sum, Nova recognizes it and uses its own matrix engine:

```nova
kernel mul(a: Gpu[f32, N, K], b: Gpu[f32, K, M], out: mut Gpu[f32, N, M]) {
    out[i, j] = sum(k in 0..K) a[i, k] * b[k, j]
}
pipeline matmul(a: Gpu[f32, N, K], b: Gpu[f32, K, M], out: mut Gpu[f32, N, M]) {
    mul(a, b, out)
}
```

## Slope from elevation data, with neighbours
Neighbours at the border use `.edge`:

```nova
kernel slope(z: Gpu[f32, H, W], cell: f32, out: mut Gpu[f32, H, W]) {
    let gx = (z.edge[y, x + 1] - z.edge[y, x - 1]) / (2.0 * cell)
    let gy = (z.edge[y + 1, x] - z.edge[y - 1, x]) / (2.0 * cell)
    out[y, x] = 100.0 * sqrt(gx * gx + gy * gy)
}
pipeline slope_map(z: Gpu[f32, H, W], cell: f32, out: mut Gpu[f32, H, W]) {
    slope(z, cell, out)
}
```

```python
import numpy as np, nova
z = np.load("heights.npy").astype(np.float32)        # heights in metres
out = np.zeros_like(z)
nova.load("slope.nova")["slope_map"](z, 30.0, out)   # 30 m cells; slope in percent
```

## Cells without data
Maps often have missing cells (sea, gaps, clouds), marked with a special value. Pass that value to the kernel and test it with `if`:

```nova
kernel slope_nd(z: Gpu[f32, H, W], nodata: f32, cell: f32, out: mut Gpu[f32, H, W]) {
    let c = z[y, x]
    let e = if z.edge[y, x + 1] == nodata { c } else { z.edge[y, x + 1] }
    let w = if z.edge[y, x - 1] == nodata { c } else { z.edge[y, x - 1] }
    out[y, x] = if c == nodata { -9999.0 } else { 100.0 * abs(e - w) / (2.0 * cell) }
}
pipeline east_west_slope(z: Gpu[f32, H, W], nodata: f32, cell: f32, out: mut Gpu[f32, H, W]) {
    slope_nd(z, nodata, cell, out)
}
```

`NaN` can't be compared with `==`, so replace it by another value in Python first, as `examples/terrain.py` does.

## Point clouds
A point cloud is an `[N, 3]` array (x, y, z of each point). A kernel can read a grid at a place calculated from the data, for example the ground under each point:

```nova
kernel above_ground(p: Gpu[f32, N, 3], dem: Gpu[f32, H, W], x0: f32, y0: f32, cell: f32, hag: mut Gpu[f32, N]) {
    let c = i32(floor((p[i, 0] - x0) / cell))
    let r = i32(floor((y0 - p[i, 1]) / cell))
    hag[i] = p[i, 2] - dem.edge[r, c]
}
```

`.edge` keeps every read inside the grid, so a point outside it can't read wrong memory. `examples/points.nova` interpolates between the 4 nearest cells.

## LiDAR points to rasters
With `+=`, `max=` and `min=` ([2. The language](2-language.md)), each point adds to the cell it falls in. `examples/lidar.nova` makes, in one pass over the points:

- `stats`: the smallest, largest and mean height and the number of points per cell (like PDAL's `writers.gdal` with binning, or `terrio grid --bin`);
- `surfaces`: the surface model (highest point), the ground model (lowest ground point, class 2), the canopy height (their difference) and the point density.

```python
import numpy as np, nova
f = np.load("points.npz")                          # x, y, z (64-bit) and classification, for example read with laspy or terrio
cell = 1.0; x0, y0 = f["x"].min() - 0.005, f["y"].max() + 0.005          # the grid's west and north edges
H = int((y0 - f["y"].min()) // cell) + 1; W = int((f["x"].max() - x0) // cell) + 1
p = np.c_[f["x"] - x0, f["y"] - y0, f["z"]].astype("f4")                 # near 0, so that f32 keeps the centimetres
dsm, dtm, chm, density = (np.zeros((H, W), "f4") for _ in range(4))
nova.load("examples/lidar.nova")["surfaces"](p, f["classification"], 0.0, 0.0, cell, -9999.0, dsm, dtm, chm, density)
```

Points outside the grid are skipped. Moving the grid by half a centimetre puts no point (stored to 0.01) exactly on a cell edge, so 32-bit and 64-bit tools put every point in the same cell.

## Statistics by zone and histograms
`examples/zonal.nova` counts, adds and finds the smallest and largest value of a raster for every zone of another raster (for example land-cover classes), and makes histograms.
`ndvi_by_zone` calculates the vegetation index from Sentinel-2 bands as they are stored (16-bit whole numbers) and adds it up by zone, without keeping an NDVI raster in memory.

## Nearest points between two flight lines
`examples/nearest.py` finds the exact nearest point. Between two flight lines that overlap only in part, give a largest distance (`max_dist=`, as CloudCompare's maximum distance or SciPy's `distance_upper_bound`): further points get infinity.
Without it, points far from the other cloud are slow on the CPU, because they end up being compared with every point.

What doesn't fit Nova yet: keeping one chosen point per voxel (a scatter of whole points, not of numbers), and loops whose length comes from the data.

The speed of these examples against other tools is in the main [README](../README.md).
