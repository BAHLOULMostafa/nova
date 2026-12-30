// Runs Nova's generated CUDA code on a CPU, to test its logic without a GPU. It says nothing about GPU speed.
#pragma once
#include <stdlib.h>
#include <string.h>
#define __global__ static
#define __host__
#define __device__
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
static dim3 blockIdx, blockDim, threadIdx, gridDim;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static int cudaMalloc(void** p, size_t n) { *p = malloc(n); return *p ? 0 : 1; }
static int cudaFree(void* p) { free(p); return 0; }
static int cudaMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return 0; }
static int cudaGetLastError() { return 0; }
static int cudaDeviceSynchronize() { return 0; }
#define NV_EACH(v, d) for (v.z = 0; v.z < (d).z; v.z++) for (v.y = 0; v.y < (d).y; v.y++) for (v.x = 0; v.x < (d).x; v.x++)
#define NOVA_LAUNCH(fn, grid, block, ...) do { dim3 nv_g = grid; blockDim = block; gridDim = nv_g; \
    NV_EACH(blockIdx, nv_g) NV_EACH(threadIdx, blockDim) fn(__VA_ARGS__); } while (0)
