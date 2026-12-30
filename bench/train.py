"""Run with a Python that has PyTorch: python bench/train.py [small] [wide] [rounds=2]    Whole training steps of a small GPT-style model.
Compares PyTorch, torch.compile, and both with Nova's linear layers, layer normalization and softmax. The model learns to predict the next byte of this project's own files.
Every version starts from the same weights, sees the same data, and runs in its own process, one after another. A step is: forward, loss, backward and AdamW.
Compiling, tuning and the first steps are not counted. The losses of all versions are compared, so a wrong result would be noticed."""
import glob, json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = {"small": dict(layers=6, dim=384, heads=6, context=256, batch=16), "wide": dict(layers=4, dim=768, heads=12, context=256, batch=8)}
# name: (attention, layer normalization, linear layers, compile mode)
VERSIONS = {
    "PyTorch": ("fused", "torch", "torch", None), "torch.compile": ("fused", "torch", "torch", "default"),
    "PyTorch, best layouts": ("fused", "torch", "best", None), "torch.compile, best layouts": ("fused", "torch", "best", "default"),
    "Nova linear": ("fused", "torch", "nova", None), "Nova linear + norm": ("fused", "nova", "nova", None), "torch.compile + Nova linear": ("fused", "torch", "nova", "default"),
    "PyTorch, plain attention": ("plain", "torch", "torch", None), "Nova softmax + norm": ("nova", "nova", "torch", None)}

def best_layouts():
    """PyTorch's linear layer, with the fastest way to store the matrices for every shape. nn.Linear always uses the first way."""
    import torch, torch.nn.functional as F
    T = lambda t: t.t().contiguous(); chosen = {}
    WAYS = {"out": [F.linear, lambda x, w, b: T(torch.mm(w, x.t())).add_(b), lambda x, w, b: torch.addmm(b, x, T(w)), lambda x, w, b: torch.addmm(b, T(x).t(), w.t()), lambda x, w, b: torch.addmm(b, T(x).t(), T(w)), lambda x, w, b: T(torch.mm(w, T(x))).add_(b)],
            "dx": [lambda g, w: g @ w, lambda g, w: T(torch.mm(w.t(), g.t())), lambda g, w: T(g).t() @ w, lambda g, w: g @ T(w).t(), lambda g, w: T(torch.mm(w.t(), T(g)))],
            "dw": [lambda g, x: g.t() @ x, lambda g, x: T(torch.mm(x.t(), g)), lambda g, x: T(g) @ x, lambda g, x: g.t() @ T(x).t(), lambda g, x: T(g) @ T(x).t()]}
    def go(what, *a):
        key = (what, *(t.shape for t in a))
        if key not in chosen:
            def clock(f): torch.cuda.synchronize(); t = time.perf_counter(); f(*a); torch.cuda.synchronize(); return time.perf_counter() - t
            chosen[key] = min(WAYS[what], key=lambda f: statistics.median([clock(f) for _ in range(12)][3:]))
        return chosen[key](*a)
    class Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b): ctx.save_for_backward(x, w); return go("out", x.reshape(-1, x.shape[-1]), w, b).view(*x.shape[:-1], -1)
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, g): x, w = ctx.saved_tensors; h = g.reshape(-1, g.shape[-1]); return go("dx", h, w).view(x.shape), go("dw", h, x.reshape(-1, x.shape[-1])), h.sum(0)
    return Fn.apply

def worker(size, version, seconds):
    import torch, torch.nn as nn, torch.nn.functional as F
    c = SIZES[size]; attention, norm, linear, mode = VERSIONS[version]; D = "cuda"; L, C, H, T, B = c["layers"], c["dim"], c["heads"], c["context"], c["batch"]
    softmax = lambda v: F.softmax(v, -1); layer_norm = lambda x, w, b: F.layer_norm(x, w.shape, w, b, 1e-5); layer = F.linear
    stop = torch.compiler.disable if mode else (lambda f: f)        # torch.compile can't look inside these functions
    if linear == "best": layer = stop(best_layouts())
    if "nova" in (attention, norm, linear):
        sys.path[:0] = [ROOT, ROOT + "/examples"]; import nova_gpu, torch_layer_norm, torch_linear, torch_softmax
        gpu = nova_gpu.Gpu(); S, N = torch_softmax.Softmax(gpu), torch_layer_norm.LayerNorm(gpu)
        def tune(p, *shapes): p.tune(*(torch.rand(s, device=D) if isinstance(s, tuple) else s for s in shapes))
        n, k = B*T, C
        if norm == "nova": tune(N.pipes[0], (n, k), (k,), (k,), 1e-5, (n,), (n,), (n, k)); tune(N.pipes[1], (n, k), (n,), (n,), (k,), (n, k), (n, k)); tune(N.pipes[2], (n, k), (n,), (n,), (n, k), (k,), (k,))
        if attention == "nova": tune(S.forward, (B*H*T, T), (B*H*T, T)); tune(S.back, *[(B*H*T, T)]*3); softmax = stop(S)
        if norm == "nova": layer_norm = stop(N)
        if linear == "nova":
            of = {}         # one tuned version for every shape
            for m, k in ((3*C, C), (C, C), (4*C, C), (C, 4*C)): l = of[m, k] = torch_linear.Linear(gpu); tune(l.pipes[0], (n, k), (m, k), (m,), (n, m)); tune(l.pipes[1], (n, m), (m, k), (n, k))
            layer = stop(lambda x, w, b: of[tuple(w.shape)](x, w, b))
        torch.cuda.empty_cache()

    class Norm(nn.Module):
        def __init__(self): super().__init__(); self.w, self.b = nn.Parameter(torch.ones(C)), nn.Parameter(torch.zeros(C))
        def forward(self, x): return layer_norm(x, self.w, self.b)
    class Linear(nn.Linear):
        def forward(self, x): return layer(x, self.weight, self.bias)
    class Block(nn.Module):
        def __init__(self):
            super().__init__(); self.n1, self.n2 = Norm(), Norm(); self.qkv, self.out, self.up, self.down = Linear(C, 3*C), Linear(C, C), Linear(C, 4*C), Linear(4*C, C)
        def forward(self, x, mask):
            q, k, v = (t.view(B, T, H, C//H).transpose(1, 2) for t in self.qkv(self.n1(x)).split(C, 2))
            if attention == "fused": y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else: y = softmax((q @ k.transpose(-2, -1) * (C//H)**-.5).masked_fill(mask, float("-inf"))) @ v
            x = x + self.out(y.transpose(1, 2).reshape(B, T, C)); return x + self.down(F.gelu(self.up(self.n2(x))))
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.words, self.places = nn.Embedding(256, C), nn.Embedding(T, C); self.blocks = nn.ModuleList(Block() for _ in range(L)); self.norm, self.head = Norm(), nn.Linear(C, 256, bias=False)
            self.register_buffer("mask", torch.ones(T, T, dtype=torch.bool).triu(1))
            for n, p in self.named_parameters():
                if p.dim() == 2: nn.init.normal_(p, std=.02)
        def forward(self, x, y):
            h = self.words(x) + self.places.weight
            for b in self.blocks: h = b(h, self.mask)
            return F.cross_entropy(self.head(self.norm(h)).view(-1, 256), y.reshape(-1))

    torch.manual_seed(0); model = Model().to(D); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True); run = torch.compile(model, mode=mode) if mode else model
    text = b"".join(open(f, "rb").read() for f in sorted(glob.glob(ROOT + "/*.py") + glob.glob(ROOT + "/examples/*"))  if os.path.isfile(f)); data = torch.frombuffer(bytearray(text), dtype=torch.uint8).long().to(D)
    pick = torch.Generator().manual_seed(1)
    def step():
        at = torch.randint(len(data) - T - 1, (B, 1), generator=pick).to(D) + torch.arange(T + 1, device=D); d = data[at]
        opt.zero_grad(set_to_none=True)
        loss = run(d[:, :-1], d[:, 1:]); loss.backward(); opt.step(); return loss.detach()
    losses = [step() for _ in range(10)]; torch.cuda.synchronize(); times = []; end = time.perf_counter() + seconds
    while time.perf_counter() < end or len(times) < 30: t = time.perf_counter(); losses.append(step()); torch.cuda.synchronize(); times.append((time.perf_counter() - t)*1e3)
    losses = torch.stack(losses).tolist()
    print(json.dumps(dict(ms=statistics.median(times), low=sorted(times)[len(times)//10], losses=[losses[i] for i in (0, 1, 9, 39)], memory=torch.cuda.max_memory_allocated()/2**20, params=sum(p.numel() for p in model.parameters()))))

if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]: worker(sys.argv[2], sys.argv[3], float(sys.argv[4])); sys.exit()
    rounds = next((int(a[7:]) for a in sys.argv if a.startswith("rounds=")), 2)
    try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
    except OSError: pass
    for size in [s for s in SIZES if s in sys.argv] or SIZES:
        got = {v: [] for v in VERSIONS}
        for r in range(rounds):
            for v in list(VERSIONS)[::-1 if r % 2 else 1]:
                p = subprocess.run([sys.executable, __file__, "worker", size, v, "5"], capture_output=True, text=True)
                if p.returncode: print(f"{v}: failed: {p.stderr.strip().splitlines()[-1][:300]}", flush=True); continue
                got[v].append(json.loads(p.stdout.splitlines()[-1]))
        done = {v: g for v, g in got.items() if g}; print(f"\n{size}: {SIZES[size]}, {next(iter(done.values()))[0]['params']/1e6:.1f} million parameters")
        for v, g in sorted(done.items(), key=lambda z: statistics.mean(x["ms"] for x in z[1])):
            print(f"  {v:37s}{statistics.mean(x['ms'] for x in g):7.2f} ms  (rounds {', '.join('%.2f' % x['ms'] for x in g)})  {g[0]['memory']:5.0f} MB  loss at step 1, 2, 10, 40: {' '.join('%.4f' % l for l in g[0]['losses'])}")
        sys.stdout.flush()
