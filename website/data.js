// made by examples/gallery.py data, from paper/results/: time per call in ms
const SPEED = [
 {
  "group": "LiDAR, IGN tile: 53 M points, from NumPy arrays to NumPy results (GPU copies included)",
  "tasks": [
   {
    "name": "Points to raster, with copies",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 104.33,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 228.42,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 283.73,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 335.99,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1176.46,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio grid + cloud",
      "ms": 2997.84,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy height, density, with copies",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 85.57,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 183.33,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 222.59,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 258.94,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1106.59,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio 2 grids, filter + cloud",
      "ms": 5156.4,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground, with copies",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 82.18,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 97.85,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba, parallel",
      "ms": 103.54,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 409.3,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "SciPy map_coordinates",
      "ms": 1788.54,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 2970.25,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Reading LAZ files",
  "tasks": [
   {
    "name": "Read the IGN tile (53 M points)",
    "times": [
     {
      "tool": "Nova laz.read",
      "ms": 3358.26,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "laspy + lazrs, NumPy",
      "ms": 6010.24,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio, 8 threads over strips",
      "ms": 8510.33,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio read_points (one core)",
      "ms": 25742.43,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Read Autzen (10.7 M points)",
    "times": [
     {
      "tool": "Nova laz.read",
      "ms": 657.05,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "laspy + lazrs, NumPy",
      "ms": 1317.16,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio read_points (one core)",
      "ms": 5278.93,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "LiDAR, IGN tile: 53 M points, data already in place (GPU tools without their copies)",
  "tasks": [
   {
    "name": "Points to raster (min, max, mean, count)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 43.08,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 123.28,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 369.73,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 384.03,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1217.18,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio grid",
      "ms": 1368.26,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy height, density",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 19.56,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 118.84,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 216.25,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 307.48,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1303.27,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio 2 grids, filter",
      "ms": 3636.84,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 7.23,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 113.42,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba, parallel",
      "ms": 120.64,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 285.59,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "SciPy map_coordinates",
      "ms": 1897.75,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 3257.12,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines (5.8 M vs 8.3 M points)",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 1012.72,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 1021.16,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "SciPy cKDTree with distance_upper_bound (all cores)",
      "ms": 2743.86,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D CPU (KD-tree)",
      "ms": 5136.36,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D GPU (index included)",
      "ms": 416578.43,
      "gpu": true,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "LiDAR, Autzen: 10.7 M points",
  "tasks": [
   {
    "name": "Points to raster (min, max, mean, count)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 7.24,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 40.05,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 71.04,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 110.58,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 238.04,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio grid",
      "ms": 286.13,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy height, density",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 4.09,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 37.91,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 62.26,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 83.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 210.57,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio 2 grids, filter",
      "ms": 779.64,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 1.3,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 22.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba, parallel",
      "ms": 22.76,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 57.09,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "SciPy map_coordinates",
      "ms": 380.63,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 644.6,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines (1.4 M vs 1.5 M points)",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 189.83,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 369.66,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "SciPy cKDTree with distance_upper_bound (all cores)",
      "ms": 506.01,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D CPU (KD-tree)",
      "ms": 587.68,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D GPU (index included)",
      "ms": 17431.78,
      "gpu": true,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Sentinel-2 and land cover, Alps: 8192 x 8192 cells",
  "tasks": [
   {
    "name": "Statistics by land-cover class",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 12.41,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 29.24,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 44.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 165.12,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "xarray-spatial zonal.stats (CuPy)",
      "ms": 206.27,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1008.66,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio zonal_stats",
      "ms": 1822.48,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial zonal.stats (NumPy)",
      "ms": 7704.44,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy ndimage",
      "ms": 11964.43,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "NDVI statistics by land-cover class",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 12.9,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 36.18,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 60.85,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 189.13,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1279.89,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy NDVI, then terrio zonal_stats (polygons made before)",
      "ms": 2105.06,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial zonal.stats (NumPy)",
      "ms": 7740.35,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy ndimage",
      "ms": 35058.92,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Elevation histogram",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 2.36,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 30.9,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 42.09,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 55.26,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "GDAL GetHistogram",
      "ms": 298.24,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy ndimage.histogram",
      "ms": 354.51,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 375.73,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Equal threads for every tool: LiDAR, IGN tile, 53 M points, CPU",
  "tasks": [
   {
    "name": "Points to raster, 1 thread",
    "times": [
     {
      "tool": "Numba",
      "ms": 645.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 721.0,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "NumPy",
      "ms": 1084.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 1224.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Points to raster, 4 threads",
    "times": [
     {
      "tool": "Numba",
      "ms": 317.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 322.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio",
      "ms": 416.2,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Points to raster, 8 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 277.5,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 326.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 436.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy, density, 1 thread",
    "times": [
     {
      "tool": "Numba",
      "ms": 570.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 637.3,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "NumPy",
      "ms": 1081.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 3380.5,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy, density, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 218.9,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 253.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 1058.2,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy, density, 8 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 179.3,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 248.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 949.4,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground, 1 thread",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 402.4,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 430.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy",
      "ms": 1802.3,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 2931.5,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 113.2,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 121.1,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground, 8 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 99.8,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 103.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines, 1 thread",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 1148.4,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "SciPy",
      "ms": 3056.3,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D",
      "ms": 9567.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 928.5,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "SciPy",
      "ms": 2583.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D",
      "ms": 4605.6,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines, 8 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 934.1,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "SciPy",
      "ms": 2552.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D",
      "ms": 4576.2,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Equal threads for every tool: terrain, 8192 x 8192 cells, new output arrays in each call, CPU",
  "tasks": [
   {
    "name": "Slope and hillshade, 1 thread",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 90.3,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 95.3,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 517.1,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 1384.2,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 4 threads",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 52.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 53.9,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 165.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 355.1,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 8 threads",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 65.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 65.6,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 124.9,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 302.5,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Equal threads for every tool: terrain, 8192 x 8192 cells, Nova and Numba reuse their arrays, CPU",
  "tasks": [
   {
    "name": "Slope and hillshade, 1 thread",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 59.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 65.8,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 516.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 1390.8,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 38.0,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba, one loop written by hand",
      "ms": 38.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 165.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 360.5,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 8 threads",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 39.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 40.0,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 130.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 301.2,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 8.6 % missing, 1 thread",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 82.1,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 106.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 2096.1,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 2894.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 8.6 % missing, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 39.6,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba, one loop written by hand",
      "ms": 40.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 575.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 748.1,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Slope and hillshade, 8.6 % missing, 8 threads",
    "times": [
     {
      "tool": "Numba, one loop written by hand",
      "ms": 41.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 41.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 508.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 625.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI, roughness, 1 thread",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 263.9,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 766.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Numba, one loop written by hand",
      "ms": 1308.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 3390.5,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI, roughness, 4 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 75.8,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 289.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Numba, one loop written by hand",
      "ms": 343.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 915.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI, roughness, 8 threads",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 78.3,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio 0.16.1",
      "ms": 261.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Numba, one loop written by hand",
      "ms": 294.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL 3.8.4 (gdaldem)",
      "ms": 780.3,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Terrain like gdaldem: 8192 x 8192 cells",
  "tasks": [
   {
    "name": "Aspect",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.67,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 35.76,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 102.25,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio dem aspect",
      "ms": 112.67,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdaldem aspect",
      "ms": 1824.39,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1906.29,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "TRI (Riley)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.15,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 24.37,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio dem TRI",
      "ms": 52.13,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 106.44,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdaldem TRI",
      "ms": 584.9,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 1043.58,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "TPI",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.12,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 23.65,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 42.65,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio dem TPI",
      "ms": 49.48,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 302.59,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdaldem TPI",
      "ms": 410.94,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Roughness",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.12,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 24.16,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio dem roughness",
      "ms": 49.1,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 97.12,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdaldem roughness",
      "ms": 567.57,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 651.26,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI and roughness together",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 8.01,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 75.95,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio dem, 4 runs",
      "ms": 263.96,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Numba, all four in one loop",
      "ms": 307.02,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 348.15,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdaldem, 4 runs",
      "ms": 3362.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 3905.24,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "NDVI from 16-bit bands",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.12,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 23.74,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 23.78,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 30.28,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio calc (arrays in memory)",
      "ms": 39.36,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 343.94,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdal_calc (from files)",
      "ms": 1202.91,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Real DEM, Alps: 2492 x 2492 cells of 30 m",
  "tasks": [
   {
    "name": "Aspect",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.35,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 3.01,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 9.65,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio dem aspect",
      "ms": 9.65,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdaldem aspect",
      "ms": 165.16,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 178.79,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "TRI (Riley)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.31,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 2.07,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio dem TRI",
      "ms": 4.04,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 9.93,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdaldem TRI",
      "ms": 47.91,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 82.61,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI and roughness together",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.76,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 6.78,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio dem, 4 runs",
      "ms": 21.18,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Numba, all four in one loop",
      "ms": 27.39,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 32.45,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdaldem, 4 runs",
      "ms": 290.53,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 346.55,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Focal statistics 5 x 5 (mean, min, max)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.63,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 5.32,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy ndimage",
      "ms": 6.93,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "OpenCV",
      "ms": 23.07,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 32.98,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "xarray-spatial, GPU",
      "ms": 35.74,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 52.31,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy ndimage",
      "ms": 138.48,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 256.63,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, CPU",
      "ms": 1592.31,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Downsampling 2 x 2",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.18,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 0.91,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, GPU",
      "ms": 0.93,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 1.01,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "OpenCV resize (INTER_AREA)",
      "ms": 1.11,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 1.18,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "gdal.Translate (average)",
      "ms": 5.36,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 5.78,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio translate (average)",
      "ms": 8.1,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, CPU",
      "ms": 22.58,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Upsampling 2x (bilinear)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.82,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 8.15,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "OpenCV resize (INTER_LINEAR)",
      "ms": 13.36,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, GPU",
      "ms": 22.23,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 36.58,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 63.51,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio translate (bilinear)",
      "ms": 68.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdal.Translate (bilinear)",
      "ms": 93.42,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy ndimage.zoom (order 1)",
      "ms": 433.03,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 487.73,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, CPU",
      "ms": 803.71,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "D8 flow direction",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.24,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 1.58,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 6.99,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 13.93,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "xarray-spatial, GPU",
      "ms": 24.05,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "pysheds",
      "ms": 63.39,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, CPU",
      "ms": 140.72,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 155.23,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Curvature (total, profile, plan)",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.62,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "xarray-spatial, GPU",
      "ms": 4.38,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 5.27,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 6.85,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "xarray-spatial, CPU",
      "ms": 10.94,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 19.53,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 136.53,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Weighted-overlay suitability",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.54,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 4.23,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 19.37,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 21.55,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio dem slope, then calc",
      "ms": 30.95,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 224.03,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "gdaldem + gdal_calc",
      "ms": 1268.29,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Google Colab (2 CPU threads, Tesla T4), rasters around Toubkal, Morocco; GPU copies included",
  "tasks": [
   {
    "name": "Slope and hillshade",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 27.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 36.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 44.0,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 44.1,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 102.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL",
      "ms": 125.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 448.2,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "TRI, TPI and roughness",
    "times": [
     {
      "tool": "Numba",
      "ms": 31.9,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 40.6,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 59.1,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 60.9,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "terrio",
      "ms": 108.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL",
      "ms": 316.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 869.8,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "NDVI",
    "times": [
     {
      "tool": "Numba",
      "ms": 15.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 16.2,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 41.4,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 43.5,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "NumPy",
      "ms": 188.7,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "7 x 7 average and spread",
    "times": [
     {
      "tool": "Numba",
      "ms": 45.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 69.8,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, CPU",
      "ms": 71.2,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 79.3,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "OpenCV",
      "ms": 225.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy",
      "ms": 1320.9,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Statistics by zone",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 22.3,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 32.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 34.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 99.3,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 456.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Whole job, GeoTIFF to GeoTIFF",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 1032.8,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 1066.9,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 1324.6,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "GDAL",
      "ms": 1607.1,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Google Colab (Tesla T4), rasters around Toubkal, Morocco; data already on the GPU",
  "tasks": [
   {
    "name": "Slope and hillshade, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.63,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 0.96,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "TRI, TPI and roughness, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.84,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 1.16,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "NDVI, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.56,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 0.58,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "7 x 7 average and spread, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 1.2,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 6.07,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Statistics by zone, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 2.76,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 77.0,
      "gpu": true,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Google Colab (2 CPU threads, Tesla T4), LiDAR, Autzen, 10.7 M points; GPU copies included",
  "tasks": [
   {
    "name": "Statistics per cell",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 48.8,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 93.0,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 192.3,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 236.9,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "terrio",
      "ms": 426.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 478.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "PDAL",
      "ms": 1606.5,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy models",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 50.4,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 88.1,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Numba",
      "ms": 153.5,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 182.5,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "NumPy",
      "ms": 401.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 1063.4,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 48.5,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy (with copies)",
      "ms": 73.9,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 91.7,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 102.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "SciPy",
      "ms": 669.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "NumPy",
      "ms": 845.0,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Distance between flight lines",
    "times": [
     {
      "tool": "Nova, GPU (with copies)",
      "ms": 340.5,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "SciPy",
      "ms": 1377.4,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Open3D",
      "ms": 1760.7,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "Nova, CPU",
      "ms": 2108.4,
      "gpu": false,
      "nova": true
     }
    ]
   },
   {
    "name": "Read a LAZ file",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 2998.8,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "laspy",
      "ms": 6219.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 8640.2,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "PDAL",
      "ms": 9881.8,
      "gpu": false,
      "nova": false
     }
    ]
   },
   {
    "name": "Whole job, LAZ to GeoTIFF",
    "times": [
     {
      "tool": "Nova, CPU",
      "ms": 4678.1,
      "gpu": false,
      "nova": true
     },
     {
      "tool": "Numba",
      "ms": 7132.8,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "terrio",
      "ms": 9733.0,
      "gpu": false,
      "nova": false
     },
     {
      "tool": "PDAL",
      "ms": 9949.2,
      "gpu": false,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Google Colab (Tesla T4), LiDAR, Autzen, 10.7 M points; data already on the GPU",
  "tasks": [
   {
    "name": "Statistics per cell, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 3.1,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 43.6,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Surface, ground, canopy models, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 2.02,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 38.8,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Height above ground, data in place",
    "times": [
     {
      "tool": "Nova, GPU",
      "ms": 0.93,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 22.3,
      "gpu": true,
      "nova": false
     }
    ]
   }
  ]
 },
 {
  "group": "Same programs on three GPUs: Quadro RTX 3000 (laptop), data already on the GPU",
  "machine": "Quadro RTX 3000",
  "tasks": [
   {
    "name": "Image preparation, 3840 x 2160",
    "times": [
     {
      "tool": "Nova, not tuned",
      "ms": 0.549,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 0.552,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 0.583,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 0.825,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Edge detection, 3840 x 2160",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 0.687,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.704,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 0.965,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 2.055,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Smoothing, slope and hillshade, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 5.596,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 5.897,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 8.048,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 28.718,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI and roughness, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 6.325,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 6.984,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 240.396,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "20 million points to 4 rasters",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 6.819,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 6.994,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 35.048,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Matrix multiplication, 4096 x 4096",
    "times": [
     {
      "tool": "cuBLAS",
      "ms": 33.074,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, tuned",
      "ms": 36.988,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 40.835,
      "gpu": true,
      "nova": true
     }
    ]
   }
  ]
 },
 {
  "group": "Same programs on three GPUs: RTX 4090 (rented), data already on the GPU",
  "machine": "RTX 4090",
  "tasks": [
   {
    "name": "Image preparation, 3840 x 2160",
    "times": [
     {
      "tool": "CUDA by hand",
      "ms": 0.143,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.144,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 0.144,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.144,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 0.15,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Edge detection, 3840 x 2160",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 0.151,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.154,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.159,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 0.22,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 0.353,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Smoothing, slope and hillshade, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 0.889,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.902,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.907,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 1.47,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 7.08,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI and roughness, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 1.497,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 1.5,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 1.507,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 65.276,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "20 million points to 4 rasters",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 1.12,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 1.176,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 1.435,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 8.319,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Matrix multiplication, 4096 x 4096",
    "times": [
     {
      "tool": "cuBLAS",
      "ms": 2.616,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 3.223,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 3.225,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 3.748,
      "gpu": true,
      "nova": true
     }
    ]
   }
  ]
 },
 {
  "group": "Same programs on three GPUs: A100 (rented), data already on the GPU",
  "machine": "A100",
  "tasks": [
   {
    "name": "Image preparation, 3840 x 2160",
    "times": [
     {
      "tool": "Nova, not tuned",
      "ms": 0.121,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 0.121,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.121,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 0.127,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 0.179,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Edge detection, 3840 x 2160",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 0.144,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.152,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.177,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 0.225,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 0.504,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Smoothing, slope and hillshade, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 0.863,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 0.863,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 0.935,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CUDA by hand",
      "ms": 1.46,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "CuPy",
      "ms": 5.283,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Aspect, TRI, TPI and roughness, 8192 x 8192",
    "times": [
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 1.148,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 1.2,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 1.251,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 47.236,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "20 million points to 4 rasters",
    "times": [
     {
      "tool": "Nova, tuned",
      "ms": 1.409,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, not tuned",
      "ms": 1.42,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 1.652,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "CuPy",
      "ms": 9.002,
      "gpu": true,
      "nova": false
     }
    ]
   },
   {
    "name": "Matrix multiplication, 4096 x 4096",
    "times": [
     {
      "tool": "cuBLAS",
      "ms": 7.285,
      "gpu": true,
      "nova": false
     },
     {
      "tool": "Nova, not tuned",
      "ms": 7.989,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned on Quadro RTX 3000",
      "ms": 8.085,
      "gpu": true,
      "nova": true
     },
     {
      "tool": "Nova, tuned",
      "ms": 8.088,
      "gpu": true,
      "nova": true
     }
    ]
   }
  ]
 }
];
