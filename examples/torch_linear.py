"""Nova's linear layer as a PyTorch function with gradients.

    linear = Linear(nova_gpu.Gpu())
    y = linear(x, w, b)         # like torch.nn.functional.linear(x, w, b), for float32 tensors on the GPU

Nova calculates the result and the gradient for x. The gradient of the weights uses PyTorch (cuBLAS), which is faster at that shape."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova, nova_gpu

class Linear:
    def __init__(self, gpu, configs=(None, None)):
        prog = nova.load(ROOT + "/examples/ai.nova"); forward, back = self.pipes = [nova_gpu.GpuPipeline(gpu, prog[n].P, config=c) for n, c in zip(("linear", "linear_back"), configs)]
        def rows(t): return t.contiguous().view(-1, t.shape[-1])       # Nova sees any shape as rows
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w, b): out = torch.empty(*x.shape[:-1], w.shape[0], device=x.device); forward(rows(x), w, b, out.view(-1, w.shape[0])); ctx.save_for_backward(x, w); return out
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, g):
                x, w = ctx.saved_tensors; h = rows(g); dx = dw = db = None
                if ctx.needs_input_grad[0]: dx = torch.empty(x.shape, device=x.device); back(h, w, dx.view(-1, w.shape[1]))
                if ctx.needs_input_grad[1]: dw = h.t() @ rows(x)
                if ctx.needs_input_grad[2]: db = h.sum(0)
                return dx, dw, db
        self.fn = Fn
    def __call__(self, x, w, b): return self.fn.apply(x, w, b)
