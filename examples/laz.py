"""Fast reading of LAS and LAZ files (including COPC) into the arrays Nova's LiDAR kernels use.

    import laz
    d = laz.read("tile.copc.laz", fields=["classification"])     # d["p"]: points [N, 3] in f32 near 0, d["x0"], d["y0"]: what was subtracted
    surfaces(d["p"], d["classification"], ...)

Why it is fast:
- the file's chunks (about 50,000 points each) are decompressed in parallel on every core (laspy with the lazrs decoder);
- only the fields asked for are decompressed (LAS 1.4 files, point formats 6 to 10, store each group of fields separately);
- the file's point records become local f32 coordinates in one pass of examples/lidar.nova's local_points, read straight from their bytes,
  instead of several NumPy passes.
Decompressing is the slow part. When the same file is read again and again, cache="folder" keeps an uncompressed copy of the result
(about 13 bytes per point for p and the classes), and later reads load that copy instead.
Needs: pip install laspy lazrs. Without lazrs, laspy reads LAZ files on one core (about 6 times slower here)."""
import os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_kernel = None

def read(path, fields=("classification",), x0=None, y0=None, parallel=True, cache=None):
    """Returns {"p": [N, 3] f32 (x - x0, y - y0, z), "x0", "y0", and each field asked for (as stored, for example classification as u8)}.
    x0, y0: the corner to subtract (default: the file's smallest x and largest y, the north-west corner), so that f32 keeps centimetres.
    cache: a folder for an uncompressed copy of the result; it is used again only if the file, x0, y0 and the fields are the same."""
    fields = list(fields)
    if cache:
        import hashlib, json
        st = os.stat(path); key = json.dumps([os.path.abspath(path), st.st_size, st.st_mtime_ns, x0, y0, fields])
        folder = os.path.join(cache, os.path.basename(path) + "-" + hashlib.sha1(key.encode()).hexdigest()[:16])
        if os.path.exists(os.path.join(folder, "done")):
            out = {k: np.load(os.path.join(folder, k + ".npy")) for k in ["p"] + fields}
            out.update(json.load(open(os.path.join(folder, "done")))); return out
        out = read(path, fields, x0, y0, parallel)
        os.makedirs(folder, exist_ok=True)
        for k in ["p"] + fields: np.save(os.path.join(folder, k + ".npy"), out[k])
        json.dump({"x0": out["x0"], "y0": out["y0"]}, open(os.path.join(folder, "done"), "w")); return out
    import laspy
    from laspy import DecompressionSelection as S
    global _kernel
    want = S.XY_RETURNS_CHANNEL | S.Z
    for f in fields:
        want |= {"classification": S.CLASSIFICATION, "intensity": S.INTENSITY, "gps_time": S.GPS_TIME, "point_source_id": S.POINT_SOURCE_ID,
                 "scan_angle": S.SCAN_ANGLE, "user_data": S.USER_DATA, "red": S.RGB, "green": S.RGB, "blue": S.RGB, "nir": S.NIR}.get(f, S.XY_RETURNS_CHANNEL)
    backends = laspy.LazBackend.detect_available()
    backend = laspy.LazBackend.LazrsParallel if parallel and laspy.LazBackend.LazrsParallel in backends else (backends[0] if backends else None)
    with laspy.open(path, laz_backend=backend, decompression_selection=want) as f:
        las = f.read()
    h = las.header; sx, sy, sz = map(float, h.scales); ox, oy, oz = map(float, h.offsets)
    arr = las.points.array; rec = arr.view(np.uint8).reshape(len(arr), arr.dtype.itemsize)     # the records as they are, no copy
    if x0 is None: x0 = float(h.mins[0])
    if y0 is None: y0 = float(h.maxs[1])
    if _kernel is None:
        import sys; sys.path.insert(0, os.path.dirname(HERE)); import nova
        _kernel = nova.load(os.path.join(HERE, "lidar.nova"))["to_local"]
    p = np.empty((len(rec), 3), np.float32)
    _kernel(rec, sx, sy, sz, ox, oy, oz, float(x0), float(y0), p)
    out = {"p": p, "x0": float(x0), "y0": float(y0)}
    for f in fields: out[f] = np.asarray(las[f])
    return out
