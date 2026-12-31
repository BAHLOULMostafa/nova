"""gpu.array: NumPy arrays in pinned memory. Run: python3 tests/test_pinned.py       (skipped without a GPU)"""
import gc, os, sys, threading
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
import nova, nova_gpu
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
try: gpu = nova_gpu.Gpu(cublas=False)
except nova_gpu.GpuError as e: print(f"no GPU ({e}): skipped"); sys.exit(0)
freed = []; real = nova_gpu.free_pinned
def count(lib, ctx, p): real(lib, ctx, p); freed.append(p)
nova_gpu.free_pinned = count

for dt in ("f4", "f8", "i4", "u1", "i2", "u2", "f2"):
    a = gpu.array((5, 7), dt); ok(a.shape == (5, 7) and a.dtype == dt and a.flags.c_contiguous and a.flags.aligned and a.flags.writeable and not a.any(), f"an array of {dt}")
ok(gpu.array(9).shape == (9,), "one size as a number")
for bad in ((0, 4), (-2, -3), (-2, 3), ()):
    try: gpu.array(bad)
    except ValueError: ok(True, "")
    else: ok(False, f"not refused: {bad}")
a = None; gc.collect(); n = len(freed); ok(n == 8, f"unused arrays are freed: {n}")

# ---- the same results as with ordinary arrays, also mixed and in parts
P = nova.load(ROOT + "/examples/terrain.nova").pipelines["relief"]; pipe = nova_gpu.GpuPipeline(gpu, P); z = np.random.default_rng(0).random((301, 407), "f4")*900; sun = (30.0, -0.5, 0.5, 0.7)
want = [np.zeros_like(z) for _ in range(2)]; pipe(z, *sun, *want); pz = gpu.array(z.shape); pz[:] = z
for name, i, make in (("all pinned", pz, gpu.array), ("only the input", pz, np.zeros), ("only the outputs", z, gpu.array)):
    got = [make(z.shape, "f4") for _ in range(2)]; pipe(i, *sun, *got); ok(all(np.array_equal(g, w) for g, w in zip(got, want)), name)
    for g in got: g[...] = 7
    pipe.by_tiles(i, *sun, *got, tile={"H": 100}); ok(all(np.allclose(g, w, rtol=2e-5, atol=2e-5) for g, w in zip(got, want)), name + ", in parts")
g = got = i = None

# ---- memory lives as long as its last view, and may be freed in another thread
gc.collect(); n = len(freed); a = gpu.array((1000, 1000)); a[:] = 3; part = a[10:20, 5:9]; a = None; gc.collect(); ok(len(freed) == n and (part == 3).all(), "a view keeps the memory")
box = [part]; part = None; t = threading.Thread(target=box.clear); t.start(); t.join(); gc.collect(); ok(len(freed) == n + 1, "freed with its last view, in another thread")
for _ in range(200): gpu.array((1000, 1000))
gc.collect(); ok(len(freed) == n + 201, "200 arrays one after another are all freed")
pipe(z, *sun, *want); pipe.close(); print(f"all {passed} pinned-memory checks passed")
