"""The Triton kernels for ai.py. One program does R rows; BK is the row length rounded up to a power of two."""
import triton, triton.language as tl

@triton.jit
def rows(N, K, R: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0)*R + tl.arange(0, R); k = tl.arange(0, BK); return i[:, None]*K + k[None, :], (i[:, None] < N) & (k[None, :] < K)
@triton.jit
def softmax(x, o, N, K, R: tl.constexpr, BK: tl.constexpr):
    at, m = rows(N, K, R, BK); v = tl.load(x + at, mask=m, other=-float("inf")); e = tl.exp(v - tl.max(v, axis=1)[:, None]); tl.store(o + at, e / tl.sum(e, axis=1)[:, None], mask=m)
@triton.jit
def softmax_back(y, g, o, N, K, R: tl.constexpr, BK: tl.constexpr):
    at, m = rows(N, K, R, BK); a = tl.load(y + at, mask=m, other=0.0); b = tl.load(g + at, mask=m, other=0.0); tl.store(o + at, a*(b - tl.sum(a*b, axis=1)[:, None]), mask=m)
@triton.jit
def layer_norm(x, w, b, eps, o, N, K, R: tl.constexpr, BK: tl.constexpr):
    at, m = rows(N, K, R, BK); k = tl.arange(0, BK); v = tl.load(x + at, mask=m, other=0.0); n = K.to(tl.float32); a = v - (tl.sum(v, axis=1)/n)[:, None]
    a = tl.where(m, a, 0.0); r = 1.0/tl.sqrt(tl.sum(a*a, axis=1)/n + eps); ww = tl.load(w + k, mask=k < K, other=0.0); bb = tl.load(b + k, mask=k < K, other=0.0)
    tl.store(o + at, a*r[:, None]*ww[None, :] + bb[None, :], mask=m)
