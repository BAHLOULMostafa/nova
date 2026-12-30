"""The Triton kernels for others.py. The blocks and tiles are chosen there."""
import triton, triton.language as tl

@triton.jit
def prep(a, o, k, mean, scale, n, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK); m = i < n
    v = (tl.load(a + i, mask=m, other=0).to(tl.float32)/255.0 - 0.5)*k + 0.5
    tl.store(o + i, (tl.sqrt(tl.minimum(tl.maximum(v, 0.0), 1.0)) - mean)*scale, mask=m)

@triton.jit
def at(p, y, x, H, W):      # the nearest pixel inside the image
    return tl.load(p + tl.minimum(tl.maximum(y, 0), H-1)*W + tl.minimum(tl.maximum(x, 0), W-1))
@triton.jit
def gray_at(p, y, x, H, W):
    i = tl.minimum(y, H-1)*W + tl.minimum(tl.maximum(x, 0), W-1)
    return 0.299*tl.load(p + i) + 0.587*tl.load(p + H*W + i) + 0.114*tl.load(p + 2*H*W + i)
@triton.jit
def gray(p, o, H, W, BH: tl.constexpr, BW: tl.constexpr):
    y = (tl.program_id(1)*BH + tl.arange(0, BH))[:, None]; x = (tl.program_id(0)*BW + tl.arange(0, BW))[None, :]
    tl.store(o + y*W + x, gray_at(p, y, x, H, W), mask=(y < H) & (x < W))
@triton.jit
def blur_x(g, o, H, W, BH: tl.constexpr, BW: tl.constexpr):
    y = (tl.program_id(1)*BH + tl.arange(0, BH))[:, None]; x = (tl.program_id(0)*BW + tl.arange(0, BW))[None, :]
    v = at(g, y, x-2, H, W) + at(g, y, x-1, H, W) + at(g, y, x, H, W) + at(g, y, x+1, H, W) + at(g, y, x+2, H, W)
    tl.store(o + y*W + x, v*0.2, mask=(y < H) & (x < W))
@triton.jit
def gray_x(p, o, H, W, BH: tl.constexpr, BW: tl.constexpr):
    y = (tl.program_id(1)*BH + tl.arange(0, BH))[:, None]; x = (tl.program_id(0)*BW + tl.arange(0, BW))[None, :]
    v = gray_at(p, y, x-2, H, W) + gray_at(p, y, x-1, H, W) + gray_at(p, y, x, H, W) + gray_at(p, y, x+1, H, W) + gray_at(p, y, x+2, H, W)
    tl.store(o + y*W + x, v*0.2, mask=(y < H) & (x < W))
@triton.jit
def by_at(b, y, x, H, W):
    y = tl.minimum(tl.maximum(y, 0), H-1)
    return (at(b, y-2, x, H, W) + at(b, y-1, x, H, W) + at(b, y, x, H, W) + at(b, y+1, x, H, W) + at(b, y+2, x, H, W))*0.2
@triton.jit
def y_grad(b, o, H, W, BH: tl.constexpr, BW: tl.constexpr):
    y = (tl.program_id(1)*BH + tl.arange(0, BH))[:, None]; x = (tl.program_id(0)*BW + tl.arange(0, BW))[None, :]
    u = by_at(b, y, x+1, H, W) - by_at(b, y, x-1, H, W); v = by_at(b, y+1, x, H, W) - by_at(b, y-1, x, H, W)
    tl.store(o + y*W + x, tl.sqrt(u*u + v*v), mask=(y < H) & (x < W))

@triton.jit
def mul(a, b, o, N, K, M, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0)*BM + tl.arange(0, BM); j = tl.program_id(1)*BN + tl.arange(0, BN); k = tl.arange(0, BK); c = tl.zeros((BM, BN), dtype=tl.float32)
    pa = a + i[:, None]*K + k[None, :]; pb = b + k[:, None]*M + j[None, :]
    for k0 in range(0, K, BK):
        x = tl.load(pa, mask=(i[:, None] < N) & (k0 + k[None, :] < K), other=0.0); y = tl.load(pb, mask=(k0 + k[:, None] < K) & (j[None, :] < M), other=0.0)
        c += tl.dot(x, y); pa += BK; pb += BK*M
    tl.store(o + i[:, None]*M + j[None, :], c, mask=(i[:, None] < N) & (j[None, :] < M))
