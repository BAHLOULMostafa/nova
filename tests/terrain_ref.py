"""NumPy versions of examples/terrain.nova, for the tests. Cells equal to nodata are missing."""
import math
import numpy as np
CELL = 30.; A, Z = math.radians(315), math.radians(45); SUN = (math.sin(A)*math.cos(Z), math.cos(A)*math.cos(Z), math.sin(Z)); ND = -9999.

def reference(z, smooth, nodata=None):
    """Slope and light in 64-bit. Missing neighbours are replaced by the cell itself, outside cells by the nearest cell (like .edge)."""
    H, W = z.shape; z = z.astype("f8"); bad = z == nodata if nodata is not None else np.zeros(z.shape, bool); pad = lambda a, y, x: np.pad(a, ((y, y), (x, x)), mode="edge")
    if smooth:
        v, c = np.where(bad, 0, z), (~bad).astype("f8")
        sx, nx = (sum(pad(a, 0, 2)[:, k:k+W] for k in range(5)) for a in (v, c)); sy, ny = (sum(pad(a, 2, 0)[k:k+H] for k in range(5)) for a in (sx, nx))
        z = np.where(bad, z, sy/np.maximum(ny, 1))
    p = pad(z, 1, 1); g = {(i, j): p[1+i:1+i+H, 1+j:1+j+W] for i in (-1, 0, 1) for j in (-1, 0, 1)}
    if nodata is not None: g = {k: np.where(v == nodata, z, v) for k, v in g.items()}
    gx = ((g[-1, -1] - g[-1, 1]) + 2*(g[0, -1] - g[0, 1]) + (g[1, -1] - g[1, 1]))/(8*CELL); gy = ((g[1, -1] - g[-1, -1]) + 2*(g[1, 0] - g[-1, 0]) + (g[1, 1] - g[-1, 1]))/(8*CELL); s = gx*gx + gy*gy
    return np.where(bad, -9999, 100*np.sqrt(s)), np.where(bad, 0, 1 + 254*np.maximum((SUN[2] + gx*SUN[0] + gy*SUN[1])/np.sqrt(1 + s), 0))

def heights(shape, seed=0, holes=True):
    """Smooth hills, with single missing cells and larger gaps, some at the border."""
    r = np.random.default_rng(seed); H, W = shape; y, x = np.mgrid[:H, :W]
    z = (500*np.sin(x/17 + r.random()*6) * np.cos(y/23) + 300*np.sin((x + y)/7) + r.random(shape)*5 + 1000).astype("f4")
    if holes:
        z[r.random(shape) < .03] = ND
        for _ in range(3): a, b = r.integers(0, H), r.integers(0, W); z[max(0, a-4):a+4, max(0, b-6):b+6] = ND
    return z
