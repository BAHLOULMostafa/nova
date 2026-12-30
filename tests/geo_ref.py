"""64-bit references for examples/geo.nova and examples/points.nova, used by test_nova.py and test_gpu.py. The border repeats the nearest cell, like .edge in Nova."""
import numpy as np
def window(z):
    p = np.pad(z.astype("f8"), 1, mode="edge"); H, W = z.shape
    return [p[1 + j:1 + j + H, 1 + k:1 + k + W] for j in (-1, 0, 1) for k in (-1, 0, 1)]
def terrain(z):
    """aspect, TRI, TPI, roughness. Aspect's sums are 32-bit, in GDAL's order, so that flat cells agree."""
    p = np.pad(z, 1, mode="edge"); H, W = z.shape; w = lambda j, k: p[1 + j:1 + j + H, 1 + k:1 + k + W]
    dx = (w(-1, 1) + w(0, 1) + w(0, 1) + w(1, 1)) - (w(-1, -1) + w(0, -1) + w(0, -1) + w(1, -1)); dy = (w(1, -1) + w(1, 0) + w(1, 0) + w(1, 1)) - (w(-1, -1) + w(-1, 0) + w(-1, 0) + w(-1, 1))
    a = np.degrees(np.arctan2(dy.astype("f8"), -dx.astype("f8"))); a = np.where(a > 90, 450 - a, 90 - a); a = np.where((dx == 0) & (dy == 0), -9999, np.where(a == 360, 0, a))
    n = window(z); c = n[4]
    return a, np.sqrt(sum((v - c)**2 for v in n)), c - (sum(n) - c)/8, np.max(n, 0) - np.min(n, 0)
def aspect_close(got, want, tol=.01):
    flat = want == -9999; d = np.abs(got - want); d = np.minimum(d, 360 - d)
    return bool((flat == (got == -9999)).all() and (d[~flat].max(initial=0) <= tol))
def ndvi(red, nir):
    r, n = red.astype("f8"), nir.astype("f8")
    with np.errstate(all="ignore"): return np.where(r + n == 0, -9999, (n - r)/(r + n))
def points(p, m, t, lo, hi, dem, x0, y0, cell, ref):
    """moved points, inside the box, height above ground, nearest distance to ref."""
    q = p.astype("f8") @ m.T.astype("f8") + t; inside = ((q >= lo) & (q <= hi)).all(1); P = p.astype("f8"); D = dem.astype("f8"); H, W = D.shape
    fx, fy = (P[:, 0] - x0)/cell, (y0 - P[:, 1])/cell; c, r = np.floor(fx), np.floor(fy); tx, ty = fx - c, fy - r; ci, ri = c.astype(int), r.astype(int)
    g = lambda rr, cc: D[np.clip(rr, 0, H - 1), np.clip(cc, 0, W - 1)]
    top = g(ri, ci) + (g(ri, ci + 1) - g(ri, ci))*tx; low = g(ri + 1, ci) + (g(ri + 1, ci + 1) - g(ri + 1, ci))*tx
    dist = np.sqrt(((P[:, None, :] - ref.astype("f8")[None])**2).sum(2).min(1))
    return q, inside, P[:, 2] - (top + (low - top)*ty), dist

def nearest_cases(R):
    """Point clouds for examples/nearest.py: flat, deep, clustered, with empty areas, tiny, and queries outside the reference cloud."""
    out = []
    for n, m, scale in ((1, 1, (1, 1, 1)), (5, 1, (3, 3, 3)), (300, 2000, (100, 100, .5)), (2000, 1500, (50, 60, 40)), (1000, 3000, (100, 100, 10))):
        out.append(((R.random((n, 3))*scale).astype("f4"), (R.random((m, 3))*scale).astype("f4")))
    c = R.random((20, 3))*[200, 200, 5]; r = (c[R.integers(0, 20, 3000)] + R.normal(0, .5, (3000, 3))).astype("f4")       # clusters with empty space between them
    out.append(((R.random((800, 3))*[200, 200, 5]).astype("f4"), r))
    out.append(((R.random((500, 3))*[300, 300, 30] - 50).astype("f4"), (R.random((700, 3))*[100, 100, 10]).astype("f4")))     # many queries far outside
    import numpy as np
    def surface(n):          # a thin, hilly surface, like airborne LiDAR: flat columns are used
        q = R.random((n, 3))*[300, 300, 0]; q[:, 2] = 20*np.sin(q[:, 0]/30)*np.cos(q[:, 1]/25) + R.random(n)*1.5; return q.astype("f4")
    out.append((surface(3000), surface(4000)))
    off = np.array([500000.0, 4000000.0, 0.0])          # map coordinates (UTM): 32-bit numbers have steps of 0.03 to 0.5 m there
    out.append(((surface(2000) + off).astype("f4"), (surface(2500) + off).astype("f4")))
    return out
def nearest_ref(p, r):
    import numpy as np
    return np.sqrt(((p.astype("f8")[:, None] - r.astype("f8")[None])**2).sum(2).min(1))
