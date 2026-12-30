"""Run with a Python that has PyTorch: python tests/test_torch.py    (skipped without PyTorch or a GPU)
Checks that Nova works directly on PyTorch's GPU tensors: right results, right order, gradients, and refused mistakes."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/examples")
try: import torch
except ImportError: print("PyTorch is not installed, so this test is skipped"); sys.exit()
if not torch.cuda.is_available(): print("PyTorch found no GPU, so this test is skipped"); sys.exit()
import nova, nova_gpu, torch_layer_norm, torch_linear, torch_softmax
import torch.nn.functional as F
passed = 0
def ok(c, what):
    global passed
    if not c: print("FAILED:", what); sys.exit(1)
    passed += 1
torch.manual_seed(0); D = "cuda"
before = torch.randn(1000, 1000, device=D) @ torch.randn(1000, 1000, device=D)        # PyTorch is already working on the GPU when Nova starts
gpu = nova_gpu.Gpu(); prog = nova.load(ROOT + "/examples/ai.nova"); pipe = {n: nova_gpu.GpuPipeline(gpu, prog[n].P) for n in ("softmax", "softmax_back", "layer_norm")}
def near(a, b, tol=2e-6): return float((a - b).detach().abs().max()) <= tol

# ---- results, for many shapes, and tensors that start in the middle of a buffer
for n, k in [(1, 1), (3, 5), (64, 64), (1000, 17), (513, 300), (64, 5000), (3, 5)]:
    x = (torch.randn(n*k + 3, device=D)*5)[3:].view(n, k); buf = torch.full((n*k + 64,), 7., device=D); o = buf[32:32+n*k].view(n, k)
    pipe["softmax"](x, o); ok(near(o, F.softmax(x, 1)), f"softmax {n}x{k}"); ok(bool((buf[:32] == 7).all() and (buf[-32:] == 7).all()), "stray write")
    w, b = torch.randn(k, device=D), torch.randn(k, device=D); pipe["layer_norm"](x, w, b, 1e-5, o); ok(near(o, F.layer_norm(x, (k,), w, b, 1e-5), 2e-5), f"layer_norm {n}x{k}")
    ok(bool((buf[:32] == 7).all() and (buf[-32:] == 7).all()), "stray write")

# ---- order: Nova's steps between PyTorch's steps, without waiting
x = torch.randn(3000, 3000, device=D); o = torch.empty_like(x); want = x
for _ in range(5): want = F.softmax(want*3 + 1, 1)*100
y = x
for _ in range(5): z = y*3 + 1; o = torch.empty_like(x); pipe["softmax"](z, o); y = o*100
ok(near(y, want, 1e-4), "PyTorch and Nova take turns")
s = torch.cuda.Stream()
for _ in range(20):
    with torch.cuda.stream(s): a = torch.randn(1500, 1500, device=D) @ x[:1500, :1500].contiguous(); o = torch.empty_like(a); pipe["softmax"](a, o); r = o*2
    s.synchronize(); ok(near(r, F.softmax(a, 1)*2), "work in another stream")

# ---- gradients: Nova's softmax as a PyTorch function
soft = torch_softmax.Softmax(gpu)
for shape in ((7, 9), (2, 4, 33, 65)):
    x = torch.randn(shape, device=D); g = torch.randn(shape, device=D); a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    p, q = soft(a), F.softmax(b, -1); p.backward(g); q.backward(g); ok(near(p, q), "softmax in autograd"); ok(near(a.grad, b.grad), "softmax gradient")
norm = torch_layer_norm.LayerNorm(gpu)
def close(a, b, tol=1e-5): return float((a - b).detach().abs().max()) <= tol*max(1., float(b.abs().max()))
for shape in ((1, 1), (7, 9), (300, 40), (4, 65, 384), (2, 4, 33, 65)):
    x = torch.randn(shape, device=D)*2 + 1; g = torch.randn(shape, device=D); k = shape[-1]; w, b = torch.randn(k, device=D), torch.randn(k, device=D)
    if k == 1: x[:] = 3.          # a spread of exactly 0
    mine, want = [[t.clone().requires_grad_() for t in (x, w, b)] for _ in range(2)]; want = [t.detach().double().requires_grad_() for t in want]
    p, q = norm(*mine), F.layer_norm(want[0], (k,), want[1], want[2], 1e-5); p.backward(g); q.backward(g.double()); ok(close(p, q), f"layer_norm in autograd {shape}")
    for n, s1, s2 in zip("xwb", mine, want): ok(close(s1.grad, s2.grad), f"layer_norm gradient of {n} {shape}")
x = torch.randn(5, 8, device=D); w = torch.ones(8, device=D, requires_grad=True); b = torch.zeros(8, device=D); norm(x, w, b).sum().backward(); ok(w.grad is not None and b.grad is None and x.grad is None, "only the needed gradients")
# ---- 16-bit tensors: f16 and bf16 softmax, read and written in 16 bits, calculated in 32 bits
for T, dt in (("f16", torch.float16), ("bf16", torch.bfloat16)):
    p16 = nova_gpu.GpuPipeline(gpu, prog["softmax_" + T].P)
    for n, k in [(1, 1), (3, 5), (64, 64), (1000, 17), (64, 5000)]:
        x = (torch.randn(n, k, device=D)*5).to(dt); o = torch.empty_like(x); p16(x, o); want = F.softmax(x.float(), 1).to(dt)
        ok(o.dtype == dt and float((o.float() - want.float()).abs().max()) <= (2**-10 if T == "f16" else 2**-7), f"softmax {T} {n}x{k}")
    try: p16(x.float(), o.float()); ok(False, "f32 tensors accepted for f16")
    except TypeError: ok(True, "")
    p16.close()
line = torch_linear.Linear(gpu)
for shape, m in (((1, 1), 1), ((7, 9), 5), ((300, 40), 130), ((4, 65, 384), 100), ((3, 50, 33), 257)):
    x = torch.randn(shape, device=D); w, b, g = torch.randn(m, shape[-1], device=D), torch.randn(m, device=D), torch.randn(*shape[:-1], m, device=D)
    mine = [t.clone().requires_grad_() for t in (x, w, b)]; want = [t.double().requires_grad_() for t in (x, w, b)]
    p, q = line(*mine), F.linear(*want); p.backward(g); q.backward(g.double()); ok(close(p, q), f"linear in autograd {shape}")
    for n, s1, s2 in zip("xwb", mine, want): ok(close(s1.grad, s2.grad), f"linear gradient of {n} {shape}")
torch.manual_seed(1); lin = [torch.nn.Linear(32, 32).to(D) for _ in range(2)]; lin[1].load_state_dict(lin[0].state_dict()); x = torch.randn(200, 32, device=D); t = torch.randint(0, 32, (200,), device=D)
for f, l in zip((soft, lambda v: F.softmax(v, -1)), lin):
    opt = torch.optim.SGD(l.parameters(), lr=1.)
    for _ in range(50): opt.zero_grad(); loss = -(f(l(x))[range(200), t] + 1e-9).log().mean(); loss.backward(); opt.step()
ok(near(lin[0].weight, lin[1].weight, 1e-3) and loss.item() < 3.4, "50 training steps give the same model")

# ---- cuBLAS works on tensors too
P = nova.load(ROOT + "/examples/image.nova")["matmul"].P; a, b = torch.randn(300, 200, device=D), torch.randn(200, 100, device=D); o = torch.empty(300, 100, device=D)
for c in [None] + [dict(plan=(), mm="cublas")]*bool(gpu.cublas):
    m = nova_gpu.GpuPipeline(gpu, P, config=c); o.fill_(9); m(a, b, o); ok(near(o, a @ b, 1e-4), f"matmul {c}")
    with torch.cuda.stream(s): o2 = torch.empty_like(o); m(a, b, o2)
    s.synchronize(); ok(near(o2, a @ b, 1e-4), f"matmul in a stream {c}"); m.close()

# ---- mistakes are refused, and the tuner leaves tensors alone
x = torch.randn(64, 32, device=D); o = torch.empty_like(x); f = pipe["softmax"]
for bad, what in [((x, x), "overlap"), ((x, x.cpu()), "CPU output"), ((x.cpu(), o), "CPU input"), ((x.double(), o), "type"), ((x, o[:, :31].contiguous()), "shape"), ((x.t(), o.t()), "transposed"),
                  ((x[0], o[0]), "dimensions"), ((x,), "too few"), ((x, torch.empty_like(x).requires_grad_()), "output with gradients"), ((x[:32], x[16:48]), "partial overlap")]:
    try: f(*bad); ok(False, "accepted: " + what)
    except TypeError: ok(True, "")
v = torch.ones(8, 4, device=D, requires_grad=True); w = v*2; u = w*w; f(torch.randn(8, 4, device=D), w.detach())
try: u.sum().backward(); ok(False, "an overwritten value was not noticed")
except RuntimeError: ok(True, "")
o.fill_(3); f.tune(x, o); ok(bool((o == 3).all()), "tune leaves the output alone"); f(x, o); ok(near(o, F.softmax(x, 1)), "tuned softmax")
for n in range(1, 12): x = torch.randn(n, 9, device=D); o = torch.empty_like(x); f(x, o); ok(near(o, F.softmax(x, 1)), "many shapes")
ok(len(f.bound) <= 8, "old temporaries are freed"); [p.close() for p in pipe.values()]; del before
print(f"all {passed} PyTorch checks passed (PyTorch {torch.__version__}, {gpu.name})")
