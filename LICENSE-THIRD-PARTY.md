# Third-party licenses

Nova is licensed under the Apache License 2.0 (see `LICENSE`); the article in `paper/` is under CC BY 4.0 (see `paper/LICENSE`).
This file lists what comes from others: code inside Nova, data in its pictures and results, and the separate tools it works with.

## 1. Code inside Nova

### Cephes Math Library
https://netlib.org/cephes/

`atan2` in `nova.py` (`nv_atan2f`) and in `nova_include/math_stub.h` (`atan2f`, `atan2`) uses the argument reduction and the polynomial coefficients of
Cephes' `single/atanf.c` (Copyright 1984, 1987, 1989, 1992 by Stephen L. Moshier) and `cmath/atan.c` (Copyright 1984, 1995, 2000 by Stephen L. Moshier).
The code around them was written for Nova. The terms, from the library's `readme`:

```text
   Some software in this archive may be from the book _Methods and
Programs for Mathematical Functions_ (Prentice-Hall or Simon & Schuster
International, 1989) or from the Cephes Mathematical Library, a
commercial product. In either event, it is copyrighted by the author.
What you see here may be used freely but it comes with no support or
guarantee.

   The two known misprints in the book are repaired here in the
source listings for the gamma function and the incomplete beta
integral.


   Stephen L. Moshier
   moshier@na-net.ornl.gov
```

No other third-party source code is included. The website uses no outside fonts, scripts or styles.

## 2. Data in the pictures and results
The data files themselves are not in this repository; `bench/README.md` says how to download them.

| Data | Used for | Credit and terms |
|---|---|---|
| LiDAR HD, one tile near Annecy | Point-cloud pictures and benchmarks | © IGN, [Etalab Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) |
| Sentinel-2 L2A, 15 September 2024 and (notebook, from Element 84's Earth Search) 29 July 2024 | NDVI and land-cover statistics | Contains modified Copernicus Sentinel data 2024 |
| Copernicus DEM GLO-30 | Hillshade, curvature, real elevation map | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved |
| ESA WorldCover 2021 v200 | Statistics by land cover | © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Autzen point cloud | Point-cloud pictures and benchmarks | PDAL's sample data; provided by Aaron Reyna of Watershed Sciences, Inc., classified by Hobu, Inc. |

## 3. Software Nova uses
Not included in Nova: you install these yourself, under their own licenses.

| Software | Needed for | License |
|---|---|---|
| NumPy | Always | BSD-3-Clause (with parts under 0BSD, MIT, Zlib and CC0-1.0) |
| GCC and its OpenMP library | CPU code | GPL-3.0-or-later; the runtime libraries with the GCC Runtime Library Exception |
| Clang / LLVM | GPU code | Apache-2.0 WITH LLVM-exception |
| NVIDIA driver, cuBLAS (optional) | GPU code | NVIDIA's proprietary licenses |
| ml_dtypes (optional) | `bf16` arrays in NumPy | Apache-2.0 |
| PyTorch (optional) | Pipelines on PyTorch tensors | BSD-3-Clause (with parts under other permissive licenses) |
| laspy, lazrs (optional) | Reading LAZ files (`examples/laz.py`) | BSD-2-Clause, MIT |
| GDAL (optional) | Reading and writing GeoTIFF (`examples/terrain.py`) | MIT |
| SciPy, Matplotlib, Pillow (optional) | Pictures (`examples/gallery.py`) and the article's figures | BSD-3-Clause, Matplotlib license (PSF-based), MIT-CMU |

## 4. Software Nova is compared with
Only the scripts in `bench/` call these tools. None of their code is in Nova.

| Software | License |
|---|---|
| Numba | BSD-2-Clause |
| CuPy | MIT |
| JAX | Apache-2.0 |
| Taichi | Apache-2.0 |
| Triton | MIT |
| OpenCV | Apache-2.0 |
| Open3D | MIT |
| xarray-spatial | MIT |
| pysheds | GPL-3.0 |
| terrio | MIT, with parts under MPL-2.0 and Apache-2.0 |
| rasterio | BSD-3-Clause |
| OpenBLAS | BSD-3-Clause |
