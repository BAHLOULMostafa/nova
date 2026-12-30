// Times both engines from C, taking turns, so Python adds no overhead to either. Returns the median seconds for each.
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
typedef int (*nova_fn)(int64_t, int64_t, int64_t, const float*, const float*, float*);
typedef void (*blas_fn)(int, int, int, int64_t, int64_t, int64_t, float, const float*, int64_t, const float*, int64_t, float, float*, int64_t);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static double med(double* t, int n) { qsort(t, n, sizeof *t, cmp); return t[n / 2]; }
void one(int which, nova_fn f, blas_fn g, int64_t N, int64_t K, int64_t M, const float* a, const float* b, float* c, int in, int rounds, double* out) {
  double* t = malloc(rounds * sizeof *t);
  for (int r = -2; r < rounds; r++) { double s = now();
    for (int i = 0; i < in; i++) which ? (void)f(N, K, M, a, b, c) : g(101, 111, 111, N, M, K, 1, a, K, b, M, 0, c, M);
    if (r >= 0) t[r] = (now() - s) / in; }
  *out = med(t, rounds); free(t); }
