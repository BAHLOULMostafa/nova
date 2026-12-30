// The same work in C. *_steps: one loop per step, buffers already allocated. *_hand: written by hand to be fast.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#define PF _Pragma("omp parallel for schedule(static)")
#define SIMD _Pragma("omp simd")
static inline long cl(long v, long n) { return v < 0 ? 0 : v >= n ? n - 1 : v; }
void prepare_steps(long H, long W, const uint8_t* restrict in, float k, float mean, float s, float* restrict a, float* restrict b, float* restrict c, float* restrict d, float* restrict out) {
  long n = 3 * H * W;
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) a[i] = in[i] / 255.0f;
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) b[i] = (a[i] - 0.5f) * k + 0.5f;
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) { float v = b[i] > 0 ? b[i] : 0; c[i] = v < 1 ? v : 1; }
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) d[i] = sqrtf(c[i]);
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) out[i] = (d[i] - mean) * s;
}
void prepare_hand(long H, long W, const uint8_t* restrict in, float k, float mean, float s, float* restrict out) {
  long n = 3 * H * W;
  _Pragma("omp parallel for simd schedule(static)") for (long i = 0; i < n; i++) {
    float v = (in[i] / 255.0f - 0.5f) * k + 0.5f; v = v > 0 ? v : 0; v = v < 1 ? v : 1; out[i] = (sqrtf(v) - mean) * s; }
}
static inline void row_gray(long H, long W, const float* restrict p, long y, float* restrict g) {
  const float *r = p + y*W, *q = p + (H+y)*W, *b = p + (2*H+y)*W;
  SIMD for (long x = 0; x < W; x++) g[x] = 0.299f*r[x] + 0.587f*q[x] + 0.114f*b[x]; }
static inline void row_bx(long W, const float* restrict g, float* restrict o) {
#define BX(x) o[x] = (g[cl(x-2,W)] + g[cl(x-1,W)] + g[x] + g[cl(x+1,W)] + g[cl(x+2,W)]) * 0.2f
  for (long x = 0; x < 2 && x < W; x++) BX(x);
  SIMD for (long x = 2; x < W-2; x++) o[x] = (g[x-2] + g[x-1] + g[x] + g[x+1] + g[x+2]) * 0.2f;
  for (long x = W-2 > 2 ? W-2 : 2; x < W; x++) BX(x); }
static inline void row_by(long H, long W, const float* restrict bx, long y, float* restrict o) {
  const float *a = bx+cl(y-2,H)*W, *b = bx+cl(y-1,H)*W, *c = bx+y*W, *d = bx+cl(y+1,H)*W, *e = bx+cl(y+2,H)*W;
  SIMD for (long x = 0; x < W; x++) o[x] = (a[x] + b[x] + c[x] + d[x] + e[x]) * 0.2f; }
static inline void row_grad(long W, const float* restrict u, const float* restrict m, const float* restrict d, float* restrict o) {
#define GR(x) { float gx = m[cl(x+1,W)] - m[cl(x-1,W)], gy = d[x] - u[x]; o[x] = sqrtf(gx*gx + gy*gy); }
  GR(0); SIMD for (long x = 1; x < W-1; x++) { float gx = m[x+1] - m[x-1], gy = d[x] - u[x]; o[x] = sqrtf(gx*gx + gy*gy); } if (W > 1) GR(W-1); }
void edges_steps(long H, long W, const float* restrict p, float* restrict g, float* restrict bx, float* restrict by, float* restrict gx, float* restrict gy, float* restrict out) {
  PF for (long y = 0; y < H; y++) row_gray(H, W, p, y, g + y*W);
  PF for (long y = 0; y < H; y++) row_bx(W, g + y*W, bx + y*W);
  PF for (long y = 0; y < H; y++) row_by(H, W, bx, y, by + y*W);
  PF for (long y = 0; y < H; y++) { const float* m = by + y*W; float* o = gx + y*W; o[0] = m[cl(1,W)] - m[0];
    SIMD for (long x = 1; x < W-1; x++) o[x] = m[x+1] - m[x-1]; o[W-1] = m[W-1] - m[cl(W-2,W)]; }
  PF for (long y = 0; y < H; y++) { const float *u = by + cl(y-1,H)*W, *d = by + cl(y+1,H)*W; float* o = gy + y*W; SIMD for (long x = 0; x < W; x++) o[x] = d[x] - u[x]; }
  PF for (long y = 0; y < H; y++) { const float *a = gx + y*W, *b = gy + y*W; float* o = out + y*W; SIMD for (long x = 0; x < W; x++) o[x] = sqrtf(a[x]*a[x] + b[x]*b[x]); }
}
// Expert version: keeps only a few rows of the last blur, so they stay in the CPU cache.
void edges_hand(long H, long W, const float* restrict p, float* restrict bx, float* restrict out) {
  #pragma omp parallel
  { float* t = malloc(4 * W * sizeof(float)); float* r = t + W; long have[3] = {-1, -1, -1};
    #pragma omp for schedule(static)
    for (long y = 0; y < H; y++) { row_gray(H, W, p, y, t); row_bx(W, t, bx + y*W); }
    #pragma omp for schedule(static)
    for (long y = 0; y < H; y++) { const float* q[3];
      for (int j = 0; j < 3; j++) { long yy = cl(y + j - 1, H); if (have[yy%3] != yy) { row_by(H, W, bx, yy, r + (yy%3)*W); have[yy%3] = yy; } q[j] = r + (yy%3)*W; }
      row_grad(W, q[0], q[1], q[2], out + y*W); }
    free(t); }
}
