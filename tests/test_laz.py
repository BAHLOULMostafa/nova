"""Run: python3 tests/test_laz.py    examples/lidar.nova's to_local (LAS/LAZ point records to f32 points, used by examples/laz.py)
must give exactly NumPy's answer, in every CPU version and on the GPU in every version the tuner may try."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1

rng = np.random.default_rng(11)
f = nova.load(os.path.join(ROOT, "examples", "lidar.nova"))["to_local"]
cases = []
for R, N in ((20, 1), (30, 100_003), (34, 7), (36, 50_000)):         # record sizes of LAS point formats 0, 6, 3 and 7
    rec = rng.integers(0, 256, (N, R)).astype(np.uint8)
    special = np.array([0, 1, -1, 2**31 - 1, -2**31, 123456789, -987654321], "<i4")    # zero, signs and both ends of the 32-bit range
    m = min(N, len(special)); rec[:m, 0:4] = special[:m, None].view(np.uint8); rec[:m, 4:8] = special[::-1][:m, None].view(np.uint8)
    for args in ((0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0), (0.001, 0.002, 0.0001, 500000.0, 4e6, -10.0, 498765.25, 4001234.5), (1.0, 1.0, 1.0, -3.5, 7.25, 2.0, 1e6, -1e6)):
        v = rec[:, :12].copy().view("<i4").astype("f8")
        want = np.c_[(v[:, 0]*args[0] + args[3]) - args[6], (v[:, 1]*args[1] + args[4]) - args[7], v[:, 2]*args[2] + args[5]].astype("f4")
        cases.append((rec, args, want, f"{N} records of {R} bytes, scale/offset/corner {args}"))

for rec, args, want, name in cases:
    for plan in (None, "all"):
        for th in (1, 3, 8):
            f.set(f.P.temps if plan else None, th, (), None, ()); out = np.full((len(rec), 3), 7, "f4"); f(rec, *args, out)
            ok(np.array_equal(out, want), f"CPU, plan {plan}, {th} threads: {name}")
f.set(None, None, (), None, ())
print(f"{len(cases)} cases match NumPy exactly on the CPU, in 6 versions each")

import nova_gpu, gpu_kernels
try: gpu = nova_gpu.Gpu()
except nova_gpu.GpuError as e: print("no GPU test:", e)
else:
    cfgs = [dict(plan=f.P.temps, simple=True)] + gpu_kernels.configs(f.P); nova_gpu.precompile(gpu, [(f.P, c) for c in cfgs])
    for cfg in cfgs:
        g = nova_gpu.GpuPipeline(gpu, f.P, config=cfg)
        for rec, args, want, name in cases:
            out = np.full((len(rec), 3), 7, "f4"); g(rec, *args, out); ok(np.array_equal(out, want), f"GPU {cfg}: {name}")
        g.close()
    print(f"and on {gpu.name}, in {len(cfgs)} versions")
print(f"all {passed} laz checks passed")
