"""Nova's layer normalization as a PyTorch function with gradients, also for the learned scale w and shift b.

    norm = LayerNorm(nova_gpu.Gpu())
    y = norm(x, w, b)           # like torch.nn.functional.layer_norm(x, w.shape, w, b), for float32 tensors on the GPU

The backward pass is written by hand in ai.nova: layer_norm_back for x, layer_norm_weights for w and b."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova, nova_gpu

class LayerNorm:
    def __init__(self, gpu, eps=1e-5):
        prog = nova.load(ROOT + "/examples/ai.nova"); forward, back, weights = self.pipes = [nova_gpu.GpuPipeline(gpu, prog[n].P) for n in ("layer_norm_train", "layer_norm_back", "layer_norm_weights")]
        def rows(t): return t.contiguous().view(-1, t.shape[-1])       # Nova sees any shape as rows
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, w, b):
                v = rows(x); out = torch.empty(x.shape, device=x.device); m, r = torch.empty(2, v.shape[0], device=x.device)
                forward(v, w, b, eps, m, r, out.view(v.shape)); ctx.save_for_backward(x, w, m, r); return out
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, g):
                x, w, m, r = ctx.saved_tensors; v, h = rows(x), rows(g); dx = dw = db = None
                if ctx.needs_input_grad[0]: dx = torch.empty(x.shape, device=x.device); back(v, m, r, w, h, dx.view(v.shape))
                if any(ctx.needs_input_grad[1:]): dw, db = torch.empty_like(w), torch.empty_like(w); weights(v, m, r, h, dw, db)
                return dx, dw, db
        self.fn = Fn
    def __call__(self, x, w, b): return self.fn.apply(x, w, b)
