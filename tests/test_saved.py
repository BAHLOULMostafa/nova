"""tune(save=True): results kept for later runs. Run: python3 tests/test_saved.py       (the GPU part is skipped without a GPU)
The cache is a new folder here, so the results of other programs are neither used nor changed."""
import glob, json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
folder = tempfile.TemporaryDirectory(); os.environ["NOVA_CACHE"] = os.path.join(folder.name, "nova"); os.environ.setdefault("OMP_WAIT_POLICY", "passive")
import numpy as np
import nova
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
SRC = """kernel blur(a: Gpu[f32, H, W], t: mut Gpu[f32, H, W]) { t[y, x] = (a.edge[y, x-1] + a[y, x] + a.edge[y, x+1]) / 3.0 }
kernel down(t: Gpu[f32, H, W], o: mut Gpu[f32, H, W]) { o[y, x] = (t.edge[y-1, x] + t[y, x] + t.edge[y+1, x]) * 0.33 }
pipeline p(a: Gpu[f32, H, W], o: mut Gpu[f32, H, W]) { let t: Gpu[f32, H, W] blur(a, t) down(t, o) }"""
files = lambda: sorted(glob.glob(os.path.join(os.environ["NOVA_CACHE"], "*.tune.json")))
a = np.random.default_rng(0).random((64, 80), "f4"); o = np.zeros_like(a)
def fresh(): return nova.Program(SRC)["p"]
fresh()(a, o); want = o.copy()
def right(f): o[:] = 7; f(a, o); return np.allclose(o, want, rtol=1e-6)
def state(f): return f.plan, f.threads, f.flags, f.band, f.mm

fresh().tune(a, o, reps=1); ok(files() == [], "without save, nothing is kept")
f = fresh().tune(a, o, reps=1, save=True); ok(len(files()) == 1 and not f.from_file and f.tried, "the first time, it tunes and saves")
g = fresh().tune(a, o, save=True, log=lambda *_: ok(False, "nothing is timed again")); ok(g.from_file and state(g) == state(f) and g.time == f.time and right(g), "the second time, the saved result is used")
h = fresh().tune(a, o, reps=1, save="new"); ok(not h.from_file and h.tried and len(files()) == 1, 'save="new" tunes again and replaces the result')
b = np.zeros((65, 80), "f4"); ok(not fresh().tune(b, b.copy(), reps=1, save=True).from_file and len(files()) == 2, "other sizes have their own result")
ok(not nova.Program(SRC.replace("0.33", "0.34"))["p"].tune(a, o, reps=1, save=True).from_file and len(files()) == 3, "a changed program has its own result")
os.environ["OMP_NUM_THREADS"] = "3"; ok(not fresh().tune(a, o, reps=1, save=True).from_file, "another number of threads has its own result"); del os.environ["OMP_NUM_THREADS"]
r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {ROOT!r}); import nova, numpy as np; a = np.zeros((64, 80), 'f4'); print(nova.Program({SRC!r})['p'].tune(a, a.copy(), save=True).from_file)"], text=True, capture_output=True)
ok(r.stdout.strip() == "True", f"another process finds it: {r.stdout} {r.stderr[-300:]}")

# ---- damaged files, and settings that the tuner could not have chosen (compiler flags above all): tune again
path = fresh().saved_tuning((a, o)).path; good = open(path).read(); ok(path in files(), "the file's name"); d = json.loads(good); plan, th, fl, band, mm = d["settings"]
bad = ["", "{", "[]", "null", "[1, 2]", '{"settings": 3, "seconds": 1}', *(json.dumps({**d, "settings": s}) for s in ([], None, [plan, th, fl, band], [["nope"], th, fl, band, mm], [plan, -1, fl, band, mm], [plan, "4", fl, band, mm],
       [plan, th, ["-fplugin=/tmp/evil.so"], band, mm], [plan, th, [nova.WIDE, "-w"], band, mm], [plan, th, "x", band, mm], [plan, th, fl, 1.5, mm], [plan, th, fl, None, mm], [plan, th, fl, band, [["kc", "1); evil("]]], [plan, th, fl, band, [["other", 1]]], [plan, th, fl, band, 5],
       [[["t"]], th, fl, band, mm])), json.dumps({**d, "seconds": "x"})]
for text in bad:
    open(path, "w").write(text); f = fresh().tune(a, o, reps=1, save=True); ok(not f.from_file and right(f), f"not used: {text[-120:]}"); ok(json.load(open(path))["sizes"] == {"H": 64, "W": 80}, "and replaced")
ok(not [x for x in os.listdir(os.environ["NOVA_CACHE"]) if ".tune.json." in x], "no temporary files are left")
soft = nova.load(ROOT + "/examples/ai.nova")["softmax"]; x = np.random.default_rng(1).random((32, 16), "f4"); y = np.zeros_like(x); soft.tune(x, y, reps=1, save=True); p = soft.saved_tuning((x, y)).path; d = json.load(open(p)); d["settings"][0] = []
json.dump(d, open(p, "w")); ok(not nova.load(ROOT + "/examples/ai.nova")["softmax"].tune(x, y, reps=1, save=True).from_file, "a plan without the arrays that every version stores is not used")
# numbers that look right but that the tuner never tries: kc=0 never ended, and mc=0 crashed
im = nova.load(ROOT + "/examples/image.nova"); mul = lambda: im["matmul"]; D = dict(N=40, M=30, K=20)
ms = [np.ones([D[d] for d in t.dims], "f4") for t in mul().P.params.values()]; m = mul(); base = dict(nova.ENGINE[0])
for e in nova.ENGINE: m = mul(); ok(m.use_saved(json.loads(json.dumps([[sorted(m.plan), 0, [], 0, e], 1.0]))) and m.mm == e, f"a setting that the tuner tries: {e}")
for mm in ([*{**base, k: v}.items()] for k, v in (("kc", 0), ("mc", 0), ("kc", 1), ("mc", 33), ("kc", 384.0), ("pack", 3), ("wide", 2), ("scatter", 1), ("scatter", 0), ("block", 0), ("stream", 1))):
    ok(mul().use_saved(([sorted(m.plan), 0, [], 0, mm], 1.0)) is False, f"not used: {mm}")
ok(mul().use_saved(([sorted(m.plan), 0, [], 0, [("kc", 384)]], 1.0)) is False and mul().use_saved(([sorted(m.plan), 0, [], 0, [*base.items(), ("kc", 384)]], 1.0)) is False, "too few or repeated settings")
for bd in (1, 7, 4096, 32.0): ok(fresh().use_saved(([plan, 0, [], bd, []], 1.0)) is False, f"not used: {bd} rows at a time")
file = m.saved_tuning(ms); file.write([sorted(m.plan), 0, [], 0, [*{**base, "mc": 0}.items()]], 1.0); f = mul().tune(*ms, reps=1, save=True); ok(not f.from_file and mul().tune(*ms, save=True).from_file, "a matrix product tunes again and is saved")
# ---- the command line
r = subprocess.run([sys.executable, ROOT + "/nova.py", "tune", ROOT + "/examples/zonal.nova", "histogram", "H=50", "W=60", "B=9", "--save"], text=True, capture_output=True); ok(r.returncode == 0, r.stderr[-300:])
v, n = np.zeros((50, 60), "f4"), np.zeros(9, "i4"); ok(nova.load(ROOT + "/examples/zonal.nova")["histogram"].tune(v, 0.0, 1.0, n, save=True).from_file, "nova tune --save is found from Python")
print("CPU: saved tuning is used, kept apart by program, sizes and threads, and checked")

import nova_gpu
try: gpu = nova_gpu.Gpu()
except nova_gpu.GpuError as e: print(f"no GPU ({e}): its part is skipped")
else:
    new = lambda: nova_gpu.GpuPipeline(gpu, fresh().P); n = len(files()); f = new().tune(a, o, save=True); ok(not f.from_file and f.tried and len(files()) == n + 1, "GPU: tunes and saves")
    g = new().tune(a, o, save=True); ok(g.from_file and (g.config, g.block, g.time) == (f.config, f.block, f.time) and right(g), "GPU: the saved result is used")
    path = g.saved_tuning((a, o)).path; d = json.load(open(path)); (c, bl) = d["settings"]
    for s in ([{**c, "unroll": 99}, bl], [{"plan": ["nope"]}, bl], [c], [c, [7, 7, 7]], 3, [None, None]):
        json.dump({**d, "settings": s}, open(path, "w")); f = new(); ok(f.use_saved(f.saved_tuning((a, o)).read(), nova_gpu.gpu_kernels.configs(f.P)) is False, f"GPU: not used: {s}")
    try: new().tune(a, o, configs=[c], save=True); ok(False, "configs with save")
    except ValueError: ok(True, "configs with save")
    print(f"{gpu.name}: the same")
print(f"all {passed} saved-tuning checks passed")
