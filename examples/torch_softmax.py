"""Nova's softmax as a PyTorch function with gradients. It works directly on PyTorch's GPU tensors, without copies.

    soft = Softmax(nova_gpu.Gpu())
    y = soft(x)                 # like torch.softmax(x, -1), for float32 tensors on the GPU
    y.sum().backward()

PyTorch can't look inside Nova code, so the backward pass is a second Nova pipeline (softmax_back in ai.nova)."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nova, nova_gpu

class Softmax:
    def __init__(self, gpu):
        prog = nova.load(ROOT + "/examples/ai.nova"); forward, back = (nova_gpu.GpuPipeline(gpu, prog[n].P) for n in ("softmax", "softmax_back"))
        def rows(t): return t.contiguous().view(-1, t.shape[-1])       # Nova sees any shape as rows
        class Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x): y = torch.empty(x.shape, device=x.device); forward(rows(x), y.view(-1, x.shape[-1])); ctx.save_for_backward(y); return y
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, g): y, = ctx.saved_tensors; dx = torch.empty(g.shape, device=g.device); back(rows(y), rows(g), dx.view(-1, g.shape[-1])); return dx
        self.forward, self.back, self.fn = forward, back, Fn
    def __call__(self, x): return self.fn.apply(x)
