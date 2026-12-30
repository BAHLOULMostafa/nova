"""Run with a Python that has PyTorch: python bench/ai.py [softmax] [softmax_back] [layer_norm]    Softmax and layer normalization: Nova against PyTorch, torch.compile and Triton.
All of them work on the same GPU tensors in one process and take turns. Every result is checked against PyTorch in f64 first.
A time is one call from Python until the GPU is done. Compiling and tuning are not included. Each tool's fastest version counts."""
import os, statistics, sys, time
import torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/bench"]
import ai_triton as T, gpu_kernels, nova, nova_gpu
try: print("plugged in:", {"1": "yes", "0": "NO, on battery, so the times are too slow"}[open("/sys/class/power_supply/AC/online").read().strip()])
except OSError: pass
gpu = nova_gpu.Gpu(); prog = nova.load(ROOT + "/examples/ai.nova"); print(f"{gpu.name}, PyTorch {torch.__version__}, Triton {__import__('triton').__version__}\n"); torch.manual_seed(0)
def clock(f): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); return (time.perf_counter() - t)*1e3
SIZES = [("attention rows", 8192, 64), ("hidden values, GPT-2 size", 4096, 768), ("word scores, GPT-2 size", 256, 50257)]
def back(g, y): return y*(g - (y*g).sum(-1, keepdim=True))
def norm(x, w, b): m = x.mean(-1, keepdim=True); return (x - m)*torch.rsqrt(((x - m)**2).mean(-1, keepdim=True) + 1e-5)*w + b
for name in sys.argv[1:] or ("softmax", "softmax_back", "layer_norm"):
    for what, n, k in SIZES:
        x = torch.randn(n, k, device="cuda")*3; y = F.softmax(x, -1); g = torch.randn(n, k, device="cuda"); w, b = torch.randn(k, device="cuda"), torch.randn(k, device="cuda"); o = torch.empty_like(x)
        if name == "softmax": args = (x,); want = F.softmax(x.double(), -1); eager = {"softmax": lambda: torch.softmax(x, -1, out=o), "softmax, new output": lambda: torch.softmax(x, -1)}; ways = [lambda x: torch.softmax(x, -1)]
        elif name == "softmax_back": args = (y, g); want = back(g.double(), y.double()); eager = {"own backward kernel": lambda: torch._softmax_backward_data(g, y, -1, torch.float32), "steps": lambda: back(g, y)}; ways = [lambda y, g: back(g, y), lambda y, g: torch._softmax_backward_data(g, y, -1, torch.float32)]
        else: args = (x, w, b); want = F.layer_norm(x.double(), (k,), w.double(), b.double(), 1e-5); eager = {"layer_norm": lambda: F.layer_norm(x, (k,), w, b, 1e-5)}; ways = [lambda x, w, b: F.layer_norm(x, (k,), w, b, 1e-5), norm]
        runs = {("PyTorch", h): f for h, f in eager.items()}
        for i, f in enumerate(ways): c = torch.compile(f); runs["torch.compile", f"way {i+1}"] = lambda c=c: c(*args)
        BK = 1 << (k-1).bit_length(); eps = (1e-5,)*(name == "layer_norm")
        for R in (1, 2, 4, 8, 16, 32):
            if R*BK > 65536 or R*BK < 32: continue          # larger blocks take minutes to compile
            for W in (1, 2, 4, 8, 16) if BK < 32768 else (4, 16):
                if R*BK >= 32*W: runs["Triton", f"{R} rows, {W} warps"] = lambda R=R, W=W: (getattr(T, name)[(-(-n//R),)](*args, *eps, o, n, k, R, BK, num_warps=W), o)[1]
        P = prog[name].P; first = nova_gpu.GpuPipeline(gpu, P); tuned = nova_gpu.GpuPipeline(gpu, P).tune(*args, *eps, o)
        for who, p in (("Nova, not tuned", first), ("Nova", tuned)): runs[who, str({a: c for a, c in p.config.items() if a != "plan"})] = lambda p=p: (p(*args, *eps, o), o)[1]
        quick = {}; failed = []
        for key, f in runs.items():
            o.fill_(9)
            try: r = f()
            except Exception as e: failed.append(f"{key}: {type(e).__name__}"); continue
            d = float((r - want).abs().max()/want.abs().max()); assert d < 1e-5, (key, d); [clock(f) for _ in range(4)]; quick[key] = min(clock(f) for _ in range(6))
        final = {}
        for who in dict.fromkeys(a for a, _ in quick): final.update({q: [] for q in sorted((q for q in quick if q[0] == who), key=quick.get)[:2]})
        end = time.perf_counter() + 1.5
        while time.perf_counter() < end or len(next(iter(final.values()))) < 15:
            for q in final: clock(runs[q]); final[q].append(clock(runs[q]))       # one untimed call first, so every version starts from its own cache
        best = {}
        for q, t in final.items(): m = statistics.median(t); best[q[0]] = min(best.get(q[0], (9e9,)), (m, q[1]))
        print(f"{name}, {what}, {n} x {k}" + (f"   (did not run: {len(failed)}, such as {failed[0]})" if failed else ""))
        for who, (m, h) in sorted(best.items(), key=lambda z: z[1][0]): print(f"  {who:18s}{m:8.3f} ms   {m/best['Nova'][0]:5.2f}x Nova's time   {h}")
        first.close(); tuned.close(); sys.stdout.flush()
