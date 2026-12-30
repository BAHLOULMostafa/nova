// The few CUDA declarations clang needs to compile the kernels to PTX when the CUDA toolkit is not installed.
#pragma once
#include <stddef.h>
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __syncthreads() __nvvm_bar_sync(0)
#define __forceinline__ __inline__ __attribute__((always_inline))
struct dim3 { unsigned x, y, z; __host__ __device__ constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#define NV_REG(T, call) struct T { __declspec(property(get = gx)) unsigned x; __declspec(property(get = gy)) unsigned y; __declspec(property(get = gz)) unsigned z; \
  __device__ static unsigned gx() { return __nvvm_read_ptx_sreg_##call##_x(); } __device__ static unsigned gy() { return __nvvm_read_ptx_sreg_##call##_y(); } __device__ static unsigned gz() { return __nvvm_read_ptx_sreg_##call##_z(); } };
NV_REG(nv_t, tid) NV_REG(nv_c, ctaid) NV_REG(nv_n, ntid) NV_REG(nv_g, nctaid)
extern __device__ nv_t threadIdx; extern __device__ nv_c blockIdx; extern __device__ nv_n blockDim; extern __device__ nv_g gridDim;
typedef int cudaError_t; enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
int cudaMalloc(void**, size_t); int cudaFree(void*); int cudaMemcpy(void*, const void*, size_t, int); int cudaGetLastError(); int cudaDeviceSynchronize();
extern "C" int cudaConfigureCall(dim3, dim3, size_t = 0, void* = 0); extern "C" unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void* = 0);
extern "C" int cudaSetupArgument(const void*, size_t, size_t); extern "C" int cudaLaunch(const char*);
static __device__ inline float __shfl_xor_sync(unsigned mask, float v, int lane) { return __nvvm_shfl_sync_bfly_f32(mask, v, lane, 31); }
static __device__ inline int __shfl_xor_sync(unsigned mask, int v, int lane) { return __nvvm_shfl_sync_bfly_i32(mask, v, lane, 31); }
static __device__ inline double __shfl_xor_sync(unsigned mask, double v, int lane) { long long b = __builtin_bit_cast(long long, v);
  return __builtin_bit_cast(double, (long long)((unsigned long long)(unsigned)__shfl_xor_sync(mask, (int)(b >> 32), lane) << 32 | (unsigned)__shfl_xor_sync(mask, (int)b, lane))); }
