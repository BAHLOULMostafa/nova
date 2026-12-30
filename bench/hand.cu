// Hand-written CUDA kernels doing the same work as examples/image.nova, for bench/gpu.py.
// They use 32-bit indexes and one 1D or 2D block, as an experienced CUDA programmer would write them.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#define DEV static __device__ __forceinline__
DEV int cl(int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; }
DEV float gray(const float* p, int n, int i) { return 0.299f * p[i] + 0.587f * p[n + i] + 0.114f * p[2*n + i]; }
#define XY const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= W || y >= H) return;
extern "C" {
__global__ void h_prepare(int n, const uint8_t* __restrict__ a, float k, float mean, float scale, float* __restrict__ o) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float v = (a[i] * (1.0f/255.0f) - 0.5f) * k + 0.5f; v = v > 0.0f ? v : 0.0f; v = v < 1.0f ? v : 1.0f;
    o[i] = (sqrtf(v) - mean) * scale;
}
__global__ void h_gray(int H, int W, const float* __restrict__ a, float* __restrict__ o) { XY; o[y*W + x] = gray(a, H*W, y*W + x); }
__global__ void h_blur_x(int H, int W, const float* __restrict__ a, float* __restrict__ o) {
    XY; const float* r = a + y*W; float s = 0; for (int k = -2; k <= 2; k++) s += r[cl(x+k, W-1)]; o[y*W + x] = s * 0.2f;
}
// gray and the horizontal blur in one step
__global__ void h_gray_blur_x(int H, int W, const float* __restrict__ a, float* __restrict__ o) {
    XY; float s = 0; for (int k = -2; k <= 2; k++) s += gray(a, H*W, y*W + cl(x+k, W-1)); o[y*W + x] = s * 0.2f;
}
__global__ void h_blur_y(int H, int W, const float* __restrict__ a, float* __restrict__ o) {
    XY; float s = 0; for (int k = -2; k <= 2; k++) s += a[cl(y+k, H-1)*W + x]; o[y*W + x] = s * 0.2f;
}
__global__ void h_grad(int H, int W, const float* __restrict__ a, float* __restrict__ o) {
    XY; const float gx = a[y*W + cl(x+1, W-1)] - a[y*W + cl(x-1, W-1)], gy = a[cl(y+1, H-1)*W + x] - a[cl(y-1, H-1)*W + x]; o[y*W + x] = sqrtf(gx*gx + gy*gy);
}
// vertical blur, gradient and strength in one step
__global__ void h_blur_y_grad(int H, int W, const float* __restrict__ a, float* __restrict__ o) {
    XY; const int l = cl(x-1, W-1), r = cl(x+1, W-1); float gx = 0, up = 0, dn = 0; const int yu = cl(y-1, H-1), yd = cl(y+1, H-1);
    for (int k = -2; k <= 2; k++) {
        const int m = cl(y+k, H-1)*W; gx += a[m + r] - a[m + l];
        up += a[cl(yu+k, H-1)*W + x]; dn += a[cl(yd+k, H-1)*W + x];
    }
    gx *= 0.2f; const float gy = (dn - up) * 0.2f; o[y*W + x] = sqrtf(gx*gx + gy*gy);
}
// one thread per result, the same method as Nova
__global__ void h_mul(int N, int K, int M, const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y; if (i >= N || j >= M) return;
    float s = 0; for (int k = 0; k < K; k++) s += a[i*K + k] * b[k*M + j]; o[i*M + j] = s;
}
// 32x32 tiles in shared memory: the usual way to write it well without a library. Needs block 32x32.
__global__ void h_mul_tiled(int N, int K, int M, const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o) {
    __shared__ float A[32][32], B[32][32]; const int tx = threadIdx.x, ty = threadIdx.y;
    const int j = blockIdx.x * 32 + tx, i = blockIdx.y * 32 + ty; float s = 0;
    for (int t = 0; t < K; t += 32) {
        A[ty][tx] = i < N && t + tx < K ? a[i*K + t + tx] : 0.0f; B[ty][tx] = j < M && t + ty < K ? b[(t + ty)*M + j] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k++) s += A[ty][k] * B[k][tx];
        __syncthreads();
    }
    if (i < N && j < M) o[i*M + j] = s;
}
}
