"""Run: /usr/bin/python3.12 bench/realraster.py    Real rasters on one grid, for bench/analysis.py (ANALYSIS_REAL=...) and bench/zonal.py.
The grid: 8192 x 8192 cells (10 m) of Sentinel-2 tile 32TLR, from its west edge and 512 rows below its north edge (UTM zone 32N; further north is outside the elevation tiles), French and Italian Alps with the Mont Blanc massif.
  blue, green, red, nir: Sentinel-2 L2A bands B02, B03, B04, B08 of S2B_32TLR_20240915 (0.09 % clouds), as stored by Element 84's Earth Search: reflectance x 10000, offset already removed, 0 = no data
  swir: band B11 (20 m), each cell repeated 2 x 2
  z: Copernicus GLO-30 elevation (tiles N45 E006 and E007), bilinear to 10 m
  zone: ESA WorldCover 2021 land cover (10 = trees, 20 = shrubs, 30 = grass, 40 = crops, 50 = built-up, 60 = bare, 70 = snow and ice, 80 = water, 90 = wetland, 100 = moss), nearest
  scl: the Sentinel-2 scene classification (20 m, repeated 2 x 2)
Downloads (into .venv-compare/work/s2 and realdem): see docs/5-examples.md."""
import os, numpy as np
from osgeo import gdal
gdal.UseExceptions()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = ROOT + "/.venv-compare/work"; S2, DEM = W + "/s2", W + "/realdem"
N, R0 = 8192, 512; X0, Y0, CELL = 300000.0, 5100000.0 - 512*10.0, 10.0; BOUNDS = (X0, Y0 - N*CELL, X0 + N*CELL, Y0)
def warp(src, alg, dtype):
    d = gdal.Warp("", src, format="MEM", dstSRS="EPSG:32632", outputBounds=BOUNDS, xRes=CELL, yRes=CELL, resampleAlg=alg, outputType=dtype, multithread=True)
    return d.GetRasterBand(1).ReadAsArray()
out = {}
for k, b in (("blue", "B02"), ("green", "B03"), ("red", "B04"), ("nir", "B08")):
    out[k] = gdal.Open(f"{S2}/{b}.tif").ReadAsArray(0, R0, N, N).astype("u2")
out["swir"] = np.repeat(np.repeat(gdal.Open(f"{S2}/B11.tif").ReadAsArray(0, R0//2, N//2, N//2), 2, 0), 2, 1).astype("u2")
out["scl"] = np.repeat(np.repeat(gdal.Open(f"{S2}/SCL.tif").ReadAsArray(0, R0//2, N//2, N//2), 2, 0), 2, 1).astype("u1")
vrt = gdal.BuildVRT("", [f"{DEM}/Copernicus_DSM_COG_10_N45_00_E00{e}_00_DEM.tif" for e in (6, 7)])
out["z"] = warp(vrt, "bilinear", gdal.GDT_Float32).astype("f4")
out["zone"] = warp(f"{S2}/worldcover_N45E006.tif", "near", gdal.GDT_Byte).astype("u1")
np.savez(f"{S2}/alps{N}.npz", **out)
for k, v in out.items(): print(k, v.dtype, v.shape, v.min(), v.max())
print("land cover:", dict(zip(*np.unique(out["zone"], return_counts=True))))
