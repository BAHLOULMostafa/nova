// Device math, used when the CUDA toolkit is not installed. The formulas were fitted for Nova, except atan2's (Cephes, see below); tests/test_gpu.py checks their accuracy.
#pragma once
#define INFINITY __builtin_inff()
static __attribute__((device)) inline float fabsf(float x) { return __builtin_fabsf(x); }
static __attribute__((device)) inline float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
static __attribute__((device)) inline float fmaf(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
static __attribute__((device)) inline float floorf(float x) { return __builtin_floorf(x); }
static __attribute__((device)) inline double fabs(double x) { return __builtin_fabs(x); }
static __attribute__((device)) inline double sqrt(double x) { return __nvvm_sqrt_rn_d(x); }
static __attribute__((device)) inline double floor(double x) { return __builtin_floor(x); }
static __attribute__((device)) inline float rintf(float x) { return __builtin_rintf(x); }
#define NV_D static __attribute__((device)) inline
#define NV_INF __builtin_inf()
NV_D double nv_two(int n) { return __builtin_bit_cast(double, (unsigned long long)(n + 1023) << 52); }
NV_D double nv_scale(double p, int n) { int a = n >> 1; return p * nv_two(a) * nv_two(n - a); }
NV_D double exp(double x) {
  double y = x < -746.0 ? -746.0 : x > 710.0 ? 710.0 : x, n = __builtin_rint(y * 1.4426950408889634), r = __builtin_fma(n, -6.93147180369123816490e-01, y), p = 1.0/6227020800.0;
  r = __builtin_fma(n, -1.90821492927058770002e-10, r);
  p = __builtin_fma(p, r, 1.0/479001600.0); p = __builtin_fma(p, r, 1.0/39916800.0); p = __builtin_fma(p, r, 1.0/3628800.0); p = __builtin_fma(p, r, 1.0/362880.0);
  p = __builtin_fma(p, r, 1.0/40320.0); p = __builtin_fma(p, r, 1.0/5040.0); p = __builtin_fma(p, r, 1.0/720.0); p = __builtin_fma(p, r, 1.0/120.0);
  p = __builtin_fma(p, r, 1.0/24.0); p = __builtin_fma(p, r, 1.0/6.0); p = __builtin_fma(p, r, 0.5); p = __builtin_fma(p, r * r, r) + 1.0;
  return x != x ? x : nv_scale(p, (int)n); }
// log(x) = hi + lo with extra digits, for x > 0 and finite
NV_D void nv_log_parts(double x, double* hi, double* lo) {
  int e = 0; if (x < 2.2250738585072014e-308) { x *= 18014398509481984.0; e = -54; }
  long long b = __builtin_bit_cast(long long, x), k = (b - 0x3fe6a09e667f3bcdll) & (long long)0xfff0000000000000ull; e += (int)(k >> 52);
  double f = __builtin_bit_cast(double, b - k) - 1.0, d = f + 2.0, r = 1.0 / d, q = 2.0 * f * r, ql = r * (__builtin_fma(-q, f, 2.0 * (f - q))), u = q * q * 0.25, p = 1.0/25.0;
  p = __builtin_fma(p, u, 1.0/23.0); p = __builtin_fma(p, u, 1.0/21.0); p = __builtin_fma(p, u, 1.0/19.0); p = __builtin_fma(p, u, 1.0/17.0); p = __builtin_fma(p, u, 1.0/15.0); p = __builtin_fma(p, u, 1.0/13.0);
  p = __builtin_fma(p, u, 1.0/11.0); p = __builtin_fma(p, u, 1.0/9.0); p = __builtin_fma(p, u, 1.0/7.0); p = __builtin_fma(p, u, 1.0/5.0); p = __builtin_fma(p, u, 1.0/3.0);
  double tail = __builtin_fma(q * u, p, ql), big = e * 6.93147180369123816490e-01, s = big + q, w = s - big, err = (big - (s - w)) + (q - w);
  tail += err + e * 1.90821492927058770002e-10; *hi = s + tail; *lo = tail - (*hi - s); }
NV_D double log(double x) { if (!(x > 0.0 && x < NV_INF)) return x == 0.0 ? -NV_INF : x < 0.0 ? __builtin_nan("") : x; double h, l; nv_log_parts(x, &h, &l); return h; }
// Special cases of pow, as in C. Returns true if `r` is the answer; otherwise |a| and the sign are ready.
NV_D bool nv_pow_special(double a, double b, double* r, double* sign) {
  double ab = __builtin_fabs(b), half = b * 0.5; bool whole = __builtin_floor(b) == b, odd = whole && ab < 9007199254740992.0 && __builtin_floor(half) != half; *sign = a < 0.0 && odd ? -1.0 : 1.0;
  if (b == 0.0 || a == 1.0) { *r = 1.0; return true; }
  if (a != a || b != b) { *r = a + b; return true; }
  double m = __builtin_fabs(a);
  if (ab == NV_INF) { *r = m == 1.0 ? 1.0 : (m > 1.0) == (b > 0.0) ? NV_INF : 0.0; return true; }
  if (m == 0.0 || m == NV_INF) { *r = (m == 0.0) == (b > 0.0) ? 0.0 : NV_INF; if (odd) *r = __builtin_copysign(*r, a); return true; }
  if (a < 0.0 && !whole) { *r = __builtin_nan(""); return true; }
  return false; }
NV_D double pow(double a, double b) {
  double r, s, h, l; if (nv_pow_special(a, b, &r, &s)) return r;
  nv_log_parts(__builtin_fabs(a), &h, &l); double p = h * b, q = __builtin_fma(h, b, -p) + l * b; if (p > 710.0) return s * NV_INF; if (p < -746.0) return s * 0.0;
  r = exp(p); return s * (r < NV_INF ? __builtin_fma(r, q, r) : r); }
NV_D float powf(float a, float b) {         // the same with float pairs, because double is slow on most GPUs
  double special, sg; float x = __builtin_fabsf(a), inf = __builtin_inff();
  if (!(a > 0.0f && x < inf && __builtin_fabsf(b) < inf) || a == 1.0f || b == 0.0f) { if (nv_pow_special(a, b, &special, &sg)) return (float)special; } else sg = 1.0;
  int e = 0; if (x < 1.17549435e-38f) { x *= 8388608.0f; e = -23; }
  int i = __builtin_bit_cast(int, x), k = (i - 0x3f2aaaab) & (int)0xff800000; e += k >> 23; float f = __builtin_bit_cast(float, i - k) - 1.0f, n = (float)e;
  float r = 1.0f / (f + 2.0f), q = 2.0f * f * r, ql = r * __builtin_fmaf(-q, f, 2.0f * (f - q)), u = q * q, p = 0.000473106309f;
  p = __builtin_fmaf(p, u, 0.00222644419f); p = __builtin_fmaf(p, u, 0.0125003243f); p = __builtin_fmaf(p, u, 0.0833333284f);
  float tail = __builtin_fmaf(q * u, p, ql), big = n * 0.693145752f, s = big + q, w = s - big, err = (big - (s - w)) + (q - w);      // n * 0.693145752f is exact enough: its rounding error is added below
  err += __builtin_fmaf(n, 0.693145752f, -big); tail += __builtin_fmaf(n, 1.42860677e-06f, err); float h = s + tail, l = tail - (h - s), y = h * b, z = __builtin_fmaf(h, b, -y) + l * b;
  if (y > 89.0f) return (float)sg * inf; if (y < -104.0f) return (float)sg * 0.0f;
  n = rintf(y * 1.44269504f); r = __builtin_fmaf(n, -0.693145752f, y); r = __builtin_fmaf(n, -1.42860677e-06f, r) + z; p = 0.00139506022f;
  p = __builtin_fmaf(p, r, 0.00836895313f); p = __builtin_fmaf(p, r, 0.041666206f); p = __builtin_fmaf(p, r, 0.166665182f); p = __builtin_fmaf(p, r, 0.5f); p = __builtin_fmaf(p, r * r, r) + 1.0f;
  i = (int)n; k = i >> 1; return (float)sg * p * __builtin_bit_cast(float, (k + 127) << 23) * __builtin_bit_cast(float, (i - k + 127) << 23); }
// The angle minus a multiple of pi/2, for sin and cos. Very large angles need many digits of 2/pi.
static __attribute__((device)) const unsigned long long nv_2_pi[20] = {0xa2f9836e4e441529ull, 0xfc2757d1f534ddc0ull, 0xdb6295993c439041ull, 0xfe5163abdebbc561ull, 0xb7246e3a424dd2e0ull, 0x06492eea09d1921cull, 0xfe1deb1cb129a73eull, 0xe88235f52ebb4484ull, 0xe99c7026b45f7e41ull, 0x3991d639835339f4ull, 0x9c845f8bbdf9283bull, 0x1ff897ffde05980full, 0xef2f118b5a0a6d1full, 0x6d367ecf27cb09b7ull, 0x4f463f669e5fea2dull, 0x7527bac7ebe5f17bull, 0x3d0739f78a5292eaull, 0x6bfb5fb11f8d5d08ull, 0x56033046fc7b6babull, 0xf0cfbc209af4361dull};
static __attribute__((device, noinline)) double nv_huge_angle(double x, int* quarter) {
  // x = m * 2^e. The digits of 2/pi above 2^(2-e) only add whole turns, so 192 digits from there on are enough.
  long long b = __builtin_bit_cast(long long, __builtin_fabs(x)); int at = (int)(b >> 52) - 1075 - 2, w = at >> 6, o = at & 63; unsigned long long m = (b & 0xfffffffffffffll) | 0x10000000000000ll, v[3];
  for (int j = 0; j < 3; j++) { unsigned long long c = w + j < 0 ? 0 : nv_2_pi[w+j]; v[j] = o ? c << o | nv_2_pi[w+j+1] >> (64 - o) : c; }
  unsigned __int128 p0 = (unsigned __int128)v[2] * m, p1 = (unsigned __int128)v[1] * m + (unsigned long long)(p0 >> 64); unsigned long long lo = (unsigned long long)p1, hi = v[0] * m + (unsigned long long)(p1 >> 64);
  int q = (int)(hi >> 62); /* hi:lo / 2^126 is the number of quarter turns, modulo 4 */ hi = hi << 2 | lo >> 62; lo <<= 2; bool neg = hi >> 63; if (neg) { q++; hi = ~hi; lo = ~lo; }
  double r = ((double)hi * 5.421010862427522e-20 + (double)lo * 2.938735877055719e-39) * 1.5707963267948966; if (neg) r = -r; if (x < 0.0) { r = -r; q = -q; } *quarter = q & 3; return r; }
NV_D float nv_anglef(float x, int* q) {
  if (__builtin_fabsf(x) > 71476.0f) return __builtin_fabsf(x) < __builtin_inff() ? (float)nv_huge_angle(x, q) : x - x;
  float n = rintf(x * 0.636619747f), r = __builtin_fmaf(n, -1.57079601f, x); *q = (int)n & 3; r = __builtin_fmaf(n, -3.13916473e-07f, r); return __builtin_fmaf(n, -5.39030253e-15f, r); }
NV_D float nv_sincosf(float r, int q) { float u = r * r, s = 2.71756448e-06f, c = -2.72033049e-07f;
  s = __builtin_fmaf(s, u, -0.000198392561f); s = __builtin_fmaf(s, u, 0.00833332911f); s = __builtin_fmaf(s, u, -0.166666672f); s = __builtin_fmaf(s * u, r, r);
  c = __builtin_fmaf(c, u, 2.47994358e-05f); c = __builtin_fmaf(c, u, -0.00138888834f); c = __builtin_fmaf(c, u, 0.0416666679f); c = __builtin_fmaf(c * u, u, __builtin_fmaf(u, -0.5f, 1.0f));
  s = q & 1 ? c : s; return q & 2 ? -s : s; }
NV_D float sinf(float x) { int q = 0; float r = nv_anglef(x, &q); return nv_sincosf(r, q); }
NV_D float cosf(float x) { int q = 0; float r = nv_anglef(x, &q); return nv_sincosf(r, q + 1); }
NV_D double nv_angle(double x, int* q) {
  if (__builtin_fabs(x) > 100000.0) return __builtin_fabs(x) < NV_INF ? nv_huge_angle(x, q) : x - x;
  double n = __builtin_rint(x * 0.63661977236758134), r = __builtin_fma(n, -1.5707963267948966, x); *q = (int)n & 3; return __builtin_fma(n, -6.123233995736766e-17, r); }
NV_D double nv_sincos(double r, int q) { double u = r * r, s, c;
  if (q & 1) { c = -1.0/6402373705728000.0; c = __builtin_fma(c, u, 1.0/20922789888000.0); c = __builtin_fma(c, u, -1.0/87178291200.0); c = __builtin_fma(c, u, 1.0/479001600.0); c = __builtin_fma(c, u, -1.0/3628800.0);
    c = __builtin_fma(c, u, 1.0/40320.0); c = __builtin_fma(c, u, -1.0/720.0); c = __builtin_fma(c, u, 1.0/24.0); s = __builtin_fma(c * u, u, __builtin_fma(u, -0.5, 1.0)); }
  else { s = 1.0/355687428096000.0; s = __builtin_fma(s, u, -1.0/1307674368000.0); s = __builtin_fma(s, u, 1.0/6227020800.0); s = __builtin_fma(s, u, -1.0/39916800.0); s = __builtin_fma(s, u, 1.0/362880.0);
    s = __builtin_fma(s, u, -1.0/5040.0); s = __builtin_fma(s, u, 1.0/120.0); s = __builtin_fma(s, u, -1.0/6.0); s = __builtin_fma(s * u, r, r); }
  return q & 2 ? -s : s; }
NV_D double sin(double x) { int q = 0; double r = nv_angle(x, &q); return nv_sincos(r, q); }
NV_D double cos(double x) { int q = 0; double r = nv_angle(x, &q); return nv_sincos(r, q + 1); }
// atan2: atan of t = smaller / larger in [0, 1], then the octant and the quadrant. The polynomials are from the Cephes Math Library (atanf.c and atan.c), Copyright 1984-2000 by Stephen L. Moshier: see LICENSE-THIRD-PARTY.md.
NV_D float nv_atan01f(float t) {
  float y = 0.0f, lo = 0.0f; if (t > 0.414213562f) { y = 0.785398185f; lo = -2.18556941e-08f; t = (t - 1.0f) / (t + 1.0f); }
  float z = t * t, p = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(0.0805374449538f, z, -0.138776856032f), z, 0.199777106478f), z, -0.333329491539f);
  return y + (__builtin_fmaf(p * z, t, t) + lo); }
NV_D float atan2f(float y, float x) {
  if (x != x || y != y) return x + y;
  float ax = __builtin_fabsf(x), ay = __builtin_fabsf(y), n = ax < ay ? ax : ay, d = ax < ay ? ay : ax, inf = __builtin_inff();
  float a = nv_atan01f(d == 0.0f ? 0.0f : n == inf ? 1.0f : n / d);
  if (ay > ax) a = (1.57079637f - a) + -4.37113883e-08f;
  if (x < 0.0f || (x == 0.0f && __builtin_signbit(x))) a = (3.14159274f - a) + -8.74227766e-08f;
  return __builtin_copysignf(a, y); }
NV_D double nv_atan01(double t) {
  double y = 0.0, lo = 0.0; if (t > 0.66) { y = 0.78539816339744830962; lo = 3.061616997868383e-17; t = (t - 1.0) / (t + 1.0); }
  double z = t * t, p = -8.750608600031904122785e-1, q = z + 2.485846490142306297962e1;
  p = __builtin_fma(p, z, -1.615753718733365076637e1); p = __builtin_fma(p, z, -7.500855792314704667340e1); p = __builtin_fma(p, z, -1.228866684490136173410e2); p = __builtin_fma(p, z, -6.485021904942025371773e1);
  q = __builtin_fma(q, z, 1.650270098316988542046e2); q = __builtin_fma(q, z, 4.328810604912902668951e2); q = __builtin_fma(q, z, 4.853903996359136964868e2); q = __builtin_fma(q, z, 1.945506571482613964425e2);
  return y + (__builtin_fma(z * p / q, t, t) + lo); }
NV_D double atan2(double y, double x) {
  if (x != x || y != y) return x + y;
  double ax = __builtin_fabs(x), ay = __builtin_fabs(y), n = ax < ay ? ax : ay, d = ax < ay ? ay : ax;
  double a = nv_atan01(d == 0.0 ? 0.0 : n == NV_INF ? 1.0 : n / d);
  if (ay > ax) a = (1.5707963267948966 - a) + 6.123233995736766e-17;
  if (x < 0.0 || (x == 0.0 && __builtin_signbit(x))) a = (3.141592653589793 - a) + 1.2246467991473532e-16;
  return __builtin_copysign(a, y); }
