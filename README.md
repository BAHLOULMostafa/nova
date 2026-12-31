# Nova

**An experimental language for safe, fast array calculations, used from Python.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25811523.svg)](https://doi.org/10.5281/zenodo.25811523)

<p align="center">
  <img src="website/images/screenshot-home.jpg" alt="Nova's website: safe, fast array calculations for rasters and point clouds, with a LiDAR surface model next to the ground model" width="900">
</p>

<p align="center">
  <img src="website/images/lidar-chm.jpg" alt="Canopy height from 53 million LiDAR points" width="200">
  <img src="website/images/terrain-hillshade.jpg" alt="Hillshade of the Mont Blanc massif" width="200">
  <img src="website/images/ndvi-alps.jpg" alt="NDVI of the Alps from Sentinel-2" width="200">
  <img src="website/images/terrain-curvature.jpg" alt="Curvature over the hillshade: valleys blue, ridges red" width="200">
</p>
<p align="center"><sub>Made by Nova from real public data: canopy height from 53 million LiDAR points, hillshade, NDVI and curvature. <a href="examples/README.md">More examples</a></sub></p>

**You write simple, checked formulas. Nova gives you speed that is usually close to hand-written parallel code on the CPU, and a fast NVIDIA GPU version from the same program.**

- **Safe:** reads outside an array and two threads writing to the same place are refused before the program runs.
- **Simple:** you write separate steps; Nova merges them by itself.
- **Fast:** `tune()` times many versions and keeps the best one for your computer.

The name says its main rule: **NOVA = NO mutable VAriables**.

[Website](https://bahloulmostafa.github.io/nova/) · [Documentation](docs/README.md) · [Examples](examples/README.md) · [All speed results](docs/6-speed.md) · [Article (PDF)](paper/nova.pdf)

## Install
You need Linux, Python 3.10 or newer and GCC. For an NVIDIA GPU, also its driver and clang (no CUDA toolkit).

    pip install https://github.com/BAHLOULMostafa/nova/releases/download/v1.0.1/nova_arrays-1.0.1-py3-none-any.whl

For the examples and benchmarks too, clone the repository and run `pip install -e .` in it. More ways: [Getting started](docs/1-getting-started.md).

## Example
```python
import numpy as np, nova

program = nova.Program("""
kernel to_float(a: Gpu[u8, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = f32(a[y, x]) / 255.0
}
kernel blur_x(a: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = (sum(k in -2..3) a.edge[y, x + k]) * 0.2
}
pipeline soften(img: Gpu[u8, H, W], out: mut Gpu[f32, H, W]) {
    let t: Gpu[f32, H, W]
    to_float(img, t)
    blur_x(t, out)
}
""")
image = np.random.randint(0, 256, (1080, 1920), dtype=np.uint8)
out = np.empty((1080, 1920), np.float32)

soften = program["soften"]
soften.tune(image, out)      # optional: find the fastest version for this size
soften(image, out)           # runs on the CPU

import nova_gpu              # the same program on an NVIDIA GPU
nova_gpu.GpuPipeline(nova_gpu.Gpu(), soften.P)(image, out)
```

## Speed
Measured on a 4-core Intel i5-10400H and an NVIDIA Quadro T2000, against tools at their best settings. Every result was checked before it was timed.

| Work | Nova | Others |
|---|---|---|
| Slope and hillshade with missing cells, GeoTIFF files in and out, 8192 x 8192 cells, CPU | **1.60 s** | terrio 2.20 s, GDAL 5.63 s |
| Slope and hillshade, no missing cells, calculation only, 4 threads for every tool | 54 ms | **Numba 53 ms**, terrio 165 ms, GDAL 355 ms |
| 53 million LiDAR points to rasters, 8 threads for every tool | **278 ms** | Numba 327 ms, terrio 436 ms |
| The same on the GPU, copies included | **103 ms** | CuPy 227 ms |
| The same from the compressed LAZ file | **3.4 s** | terrio 10.4 s |

**Where Nova loses:** a Numba loop written by hand is about as fast for simple maps, a little faster with one thread, and was 1.5 to 1.7 times faster than version 1.0.0 for statistics by zone on the CPU (since then [mostly fixed](#statistics-by-zone-and-histograms-on-the-cpu)).
Triton is faster at preparing images on the GPU, and cuBLAS at some matrix sizes (at 4096 x 4096 on all three GPUs below).

### The same programs on three GPUs
Time per call in ms, **Nova after `tune()` / the fastest other tool**. Lower is better; the faster one is bold, unless they are within 5 %.

| Work | Fastest other tool | Quadro RTX 3000 (laptop) | RTX 4090 | A100 |
|---|---|---|---|---|
| Image preparation, 3840 x 2160 | CUDA by hand | **0.552** / 0.583 | 0.144 / 0.143 | 0.121 / 0.127 |
| Edge detection, 3840 x 2160 | CUDA by hand | **0.687** / 0.965 | **0.151** / 0.220 | **0.144** / 0.225 |
| Smoothing, slope and hillshade, 8192 x 8192 | CUDA by hand | **5.60** / 8.05 | **0.889** / 1.47 | **0.863** / 1.46 |
| Aspect, TRI, TPI and roughness, 8192 x 8192 | CuPy (*) | **6.33** / 240 | **1.50** / 65.3 | **1.20** / 47.2 |
| 20 million points to 4 rasters | CuPy | **6.82** / 35.0 | **1.12** / 8.32 | **1.41** / 9.00 |
| Matrix product, 4096 x 4096 | cuBLAS | 37.0 / **33.1** | 3.22 / **2.62** | 8.09 / **7.28** |

(*) CuPy runs these plain array expressions one operation at a time, which explains most of the gap.

The data is already on the GPU. The hand-written CUDA uses no shared-memory tiles, so an expert could make it faster; it was not tried for the four maps and the points. Without `tune()`, Nova was within 6 % of these times in 13 of 18 cases. [Details](docs/6-speed.md#three-gpus-a-laptops-an-rtx-4090-and-an-a100)

### Statistics by zone and histograms on the CPU
Time in ms on another laptop (8-core i9-10885H), 8192 x 8192 cells. Lower is better, the fastest is bold.

| Work | Threads | Nova 1.0.1 | Nova 1.0.0 | Numba, usual loop | Numba, tables apart |
|---|---|---|---|---|---|
| Statistics for 11 zones | 1 | 146 | 717 | 143 | **141** |
| Statistics for 11 zones | 8 | 38.9 | 168 | 92.8 | **31.5** |
| Statistics by land-cover code | 1 | 153 | 725 | **141** | **141** |
| Statistics by land-cover code | 8 | 38.4 | 43.2 | **34.9** | 35.3 |
| Histogram, 500 bins | 1 | 192 | 391 | **184** | - |
| Histogram, 500 bins | 8 | **45.9** | 53.0 | 47.3 | - |

"Tables apart" is the Numba loop with each thread's table kept 128 bytes apart, as Nova 1.0.1 does by itself. [Details](docs/6-speed.md#adding-steps-on-the-cpu-after-version-100)

All tables, methods and limits: [docs/6-speed.md](docs/6-speed.md). To repeat them: [bench/README.md](bench/README.md).

## Limits
Nova is **experimental**. It is tested on four NVIDIA GPUs (Quadro T2000, Quadro RTX 3000, RTX 4090 and A100) and has no AMD support. Arrays have at most 3 dimensions, and loops whose length depends on the data (flow accumulation, for example) are not possible.

Changes: [CHANGELOG.md](CHANGELOG.md).

## License and citation
Copyright (C) 2026 Mostafa BAHLOUL. Nova is under the [Apache License 2.0](LICENSE), the article in [`paper/`](paper/README.md) under CC BY 4.0. See also [NOTICE](NOTICE), [third-party licenses](LICENSE-THIRD-PARTY.md) and [how to contribute](CONTRIBUTING.md).

**No warranty, no liability:** Nova is provided "as is", and you use it at your own risk (sections 7 and 8 of the license).

The code and the article were written with Claude, an AI model by Anthropic, directed and checked by the author.

To cite Nova:

    Mostafa BAHLOUL (2026). Nova 1.0.1: a small language for safe, fast array calculations on CPUs and NVIDIA GPUs. Zenodo. https://doi.org/10.5281/zenodo.25811523
