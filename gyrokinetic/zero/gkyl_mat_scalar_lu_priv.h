// Private header: not for direct use
#pragma once

// Single-thread, register-only replica of mat_warp_lu_solve<N, LD> (core/zero/gkyl_mat_warp_lu_priv.h)
// for the small systems of the fused 1x2v p1 kernels (1 <= N <= 4). It performs the same floating-
// point operations in the same order, so its solution is bit-identical to the warp solver's:
//   - step k checks column k (rows k..N-1) for a NaN or an infinity (solution: NaN, all rows),
//   - pivot: the row p >= k of largest |a(p, k)|, the smallest such p on exact ties; a zero pivot
//     leaves the system unsolved (solution: the input right side b, unpermuted),
//   - whole rows (all N columns) are exchanged, l = a(i, k) / a(k, k), a(i, j) = fma(-l, a(k, j),
//     a(i, j)),
//   - solve: y = P b, y(i) = fma(-l(i, k), y(k), y(i)), then y(k) = y(k) / u(k, k),
//     y(i) = fma(-u(i, k), y(k), y(i)) for i < k.
// All loops have compile-time bounds and the pivot exchange is a select over constant indices, so
// that nvcc keeps a, b and x in registers (STACK:0). a is column-major with leading dimension LD
// (the gkyl_mat layout of the generated set kernels with nr = LD).

#ifdef __CUDACC__

extern "C++" {

#include <math.h>

// Same test as mat_warp_lu_is_finite: exponent field not all ones.
__device__ __forceinline__ static bool
mat_scalar_lu_is_finite(double v)
{
  return (__double_as_longlong(v) & 0x7ff0000000000000LL) != 0x7ff0000000000000LL;
}

/**
 * Factor a in place and solve a x = b, as mat_warp_lu_solve<N, LD>.
 *
 * @param a N x N matrix (column-major, leading dimension LD), replaced by its factors
 * @param b Right-hand side (N values), not written
 * @param x On output: the solution when the return value is 0, NaN in every entry when it is -1 (a
 *   NaN or an infinity), else b (an exactly zero pivot: the system is left unsolved)
 * @return 0 on success, -1 for a non-finite system, k + 1 for a zero pivot at step k
 */
template <int N, int LD>
__device__ __forceinline__ static int
mat_scalar_lu_solve(double *a, const double *b, double *x)
{
  static_assert(N >= 1 && N <= 4, "mat_scalar_lu: 1 <= N <= 4");
  static_assert(LD >= N, "mat_scalar_lu: LD >= N");

  double y[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    y[i] = b[i];
  }

  int info = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    if (info == 0) {
      bool not_finite = false;
#pragma unroll
      for (int i = k; i < N; ++i) {
        not_finite = not_finite || !mat_scalar_lu_is_finite(a[k * LD + i]);
      }
      if (not_finite) {
        info = -1;
      } else {
        double mag = fabs(a[k * LD + k]);
        int p = k;
#pragma unroll
        for (int i = k + 1; i < N; ++i) {
          const double v = fabs(a[k * LD + i]);
          if (v > mag) {
            mag = v;
            p = i;
          }
        }
        if (mag == 0.0) {
          info = k + 1;
        } else {
          // Row exchange k <-> p (all columns), as a select over the constant rows i > k.
#pragma unroll
          for (int i = k + 1; i < N; ++i) {
            if (p == i) {
#pragma unroll
              for (int j = 0; j < N; ++j) {
                const double t = a[j * LD + k];
                a[j * LD + k] = a[j * LD + i];
                a[j * LD + i] = t;
              }
              const double t = y[k];
              y[k] = y[i];
              y[i] = t;
            }
          }
          // Elimination below the pivot.
#pragma unroll
          for (int i = k + 1; i < N; ++i) {
            const double l = a[k * LD + i] / a[k * LD + k];
            a[k * LD + i] = l;
#pragma unroll
            for (int j = k + 1; j < N; ++j) {
              a[j * LD + i] = fma(-l, a[j * LD + k], a[j * LD + i]);
            }
          }
        }
      }
    }
  }

  if (info == -1) {
    const double nan_v = __longlong_as_double(0x7ff8000000000000LL);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      x[i] = nan_v;
    }
    return info;
  }
  if (info != 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      x[i] = b[i];
    }
    return info;
  }

  // Forward substitution with the unit lower factor.
#pragma unroll
  for (int k = 0; k < N - 1; ++k) {
#pragma unroll
    for (int i = k + 1; i < N; ++i) {
      y[i] = fma(-a[k * LD + i], y[k], y[i]);
    }
  }
  // Backward substitution with the upper factor.
#pragma unroll
  for (int k = N - 1; k >= 0; --k) {
    y[k] = y[k] / a[k * LD + k];
#pragma unroll
    for (int i = 0; i < k; ++i) {
      y[i] = fma(-a[k * LD + i], y[k], y[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i) {
    x[i] = y[i];
  }
  return 0;
}

} // extern "C++"

#endif
