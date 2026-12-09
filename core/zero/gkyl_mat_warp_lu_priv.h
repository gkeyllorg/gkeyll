// Private header: not for direct use
#pragma once

// Single-warp dense LU solver for one N x N system per warp (1 <= N <= 32), device code only.
//
// The 32 lanes of a warp factor A = P L U in place with partial pivoting (on finite input the pivot
// rows of LAPACK dgetrf), then solve A x = b. A is column-major with leading dimension LD >= N
// (gkyl_mat_set layout with nr = LD), normally in the warp's shared-memory tile; lane i owns row i
// in the elimination and lane j owns column j in row exchanges. An odd LD (mat_warp_lu_ld) keeps
// both access patterns free of shared-memory bank conflicts. Every function must be called by all
// 32 lanes of the warp with the same arguments (convergent, full mask); per-lane state lives in
// registers only.

// Largest system size a warp solves.
#define MAT_WARP_LU_MAX_N 32

// Return value of mat_warp_lu_factor and mat_warp_lu_solve for a system that met a NaN or an
// infinity (of the input, or produced by its elimination). Not a failed solve: upstream's cuBLAS
// getrf, whose info this replaces, reports only exactly zero pivots. The solution of such a system
// is NaN, so that the blow-up propagates.
#define MAT_WARP_LU_NOT_FINITE (-1)

#ifdef __CUDACC__

// C++ linkage, so that the header can also be included from an extern "C" block.
extern "C++" {

#include <math.h>

// Leading dimension of a warp tile for N x N systems: N rounded up to an odd number.
__host__ __device__ constexpr int
mat_warp_lu_ld(int n)
{
  return n | 1;
}

// Doubles in a warp tile: A (mat_warp_lu_ld(n) x n) followed by b (n).
__host__ __device__ constexpr int
mat_warp_lu_tile_size(int n)
{
  return mat_warp_lu_ld(n) * n + n;
}

// True if v is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), whatever floating-point flags the file is compiled with.
__device__ __forceinline__ static bool
mat_warp_lu_is_finite(double v)
{
  return (__double_as_longlong(v) & 0x7ff0000000000000LL) != 0x7ff0000000000000LL;
}

// Lane of the calling thread within its warp, whatever the block shape.
__device__ __forceinline__ static int
mat_warp_lu_lane(void)
{
  int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

/**
 * Factor the N x N matrix a = P L U of the calling warp in place (column-major, leading dimension
 * LD). Step k takes as pivot the row p >= k of largest |a(p, k)|, the smallest such p on exact ties
 * (on finite input the pivot rows of LAPACK dgetrf). On return a holds L (unit diagonal, strictly
 * below the diagonal) and U (on and above), with whole rows exchanged as in dgetrf. Every
 * non-finite value of a reaches a pivot column (the elimination carries it into every later
 * column), so the check of rows k..N-1 of column k at each step finds it.
 *
 * @param a Matrix of the warp, read and written by all lanes
 * @param pivot On output, lane k < N holds the row (from 0) exchanged with row k at step k
 * @param row On output, lane i < N holds the row of the input a that ends in row i of P^T a
 * @return The same in all lanes: 0 on success; at the first step k whose column (rows k..N-1) holds
 *   a NaN or an infinity, MAT_WARP_LU_NOT_FINITE; else at the first step k whose pivot is exactly
 *   zero, k + 1 (dgetrf's info). The factorization stops there without dividing: a then holds k
 *   completed steps.
 */
template <int N, int LD>
__device__ __forceinline__ static int
mat_warp_lu_factor(double *a, int *pivot, int *row)
{
  static_assert(N >= 1 && N <= MAT_WARP_LU_MAX_N, "mat_warp_lu: 1 <= N <= 32");
  static_assert(LD >= N, "mat_warp_lu: LD >= N");
  const unsigned int full = 0xffffffffu;
  const int lane = mat_warp_lu_lane();

  int info = 0;
  int lane_pivot = lane;
  int lane_row = lane;
  for (int k = 0; k < N; ++k) {
    // Largest magnitude of column k on rows k..N-1, smallest row on ties; -1 marks the lanes out.
    double mag = -1.0;
    bool lane_not_finite = false;
    if (lane >= k && lane < N) {
      double v = a[k * LD + lane];
      lane_not_finite = !mat_warp_lu_is_finite(v);
      mag = fabs(v);
    }
    if (__any_sync(full, lane_not_finite)) {
      info = MAT_WARP_LU_NOT_FINITE;
      break;
    }
    int arg = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      double other_mag = __shfl_xor_sync(full, mag, offset);
      int other_arg = __shfl_xor_sync(full, arg, offset);
      if (other_mag > mag || (other_mag == mag && other_arg < arg)) {
        mag = other_mag;
        arg = other_arg;
      }
    }

    if (mag == 0.0) {
      info = k + 1;
      break;
    }

    const int p = arg;
    if (lane == k) {
      lane_pivot = p;
    }
    if (p != k) {
      if (lane < N) {
        double rk = a[lane * LD + k], rp = a[lane * LD + p];
        a[lane * LD + k] = rp;
        a[lane * LD + p] = rk;
      }
      lane_row = __shfl_sync(full, lane_row, lane == k ? p : (lane == p ? k : lane));
      __syncwarp();
    }

    if (lane > k && lane < N) {
      const double l = a[k * LD + lane] / a[k * LD + k];
      a[k * LD + lane] = l;
      for (int j = k + 1; j < N; ++j) {
        a[j * LD + lane] = fma(-l, a[j * LD + k], a[j * LD + lane]);
      }
    }
    __syncwarp();
  }

  *pivot = lane_pivot;
  *row = lane_row;
  return info;
}

/**
 * Solve a x = b with the factors of a successful mat_warp_lu_factor (dgetrs order: L then U, one
 * column at a time). b is read, not written.
 *
 * @param lu Factors from mat_warp_lu_factor
 * @param b Right-hand side (N values)
 * @param row The row output of mat_warp_lu_factor
 * @return x[i] in lane i < N, 0.0 in the other lanes
 */
template <int N, int LD>
__device__ __forceinline__ static double
mat_warp_lu_solve_factored(const double *lu, const double *b, int row)
{
  const unsigned int full = 0xffffffffu;
  const int lane = mat_warp_lu_lane();

  double y = lane < N ? b[row] : 0.0;
  for (int k = 0; k < N - 1; ++k) {
    const double yk = __shfl_sync(full, y, k);
    if (lane > k && lane < N) {
      y = fma(-lu[k * LD + lane], yk, y);
    }
  }
  for (int k = N - 1; k >= 0; --k) {
    if (lane == k) {
      y = y / lu[k * LD + k];
    }
    const double xk = __shfl_sync(full, y, k);
    if (lane < k) {
      y = fma(-lu[k * LD + lane], xk, y);
    }
  }
  return y;
}

// Quiet NaN, the solution of a system that met a NaN or an infinity (MAT_WARP_LU_NOT_FINITE).
__device__ __forceinline__ static double
mat_warp_lu_nan(void)
{
  return __longlong_as_double(0x7ff8000000000000LL);
}

/**
 * Factor a in place and solve a x = b (mat_warp_lu_factor, then mat_warp_lu_solve_factored).
 *
 * @param a Matrix of the warp (column-major, leading dimension LD), replaced by its factors
 * @param b Right-hand side (N values), not written
 * @param x On output, lane i < N holds x[i] when the return value is 0, NaN when it is
 *   MAT_WARP_LU_NOT_FINITE, else b[i] (a zero pivot: the system is left unsolved); other lanes hold
 *   0.0
 * @return The return value of mat_warp_lu_factor
 */
template <int N, int LD>
__device__ __forceinline__ static int
mat_warp_lu_solve(double *a, const double *b, double *x)
{
  const int lane = mat_warp_lu_lane();
  int pivot, row;
  const int info = mat_warp_lu_factor<N, LD>(a, &pivot, &row);
  if (info == 0) {
    *x = mat_warp_lu_solve_factored<N, LD>(a, b, row);
  } else if (info == MAT_WARP_LU_NOT_FINITE) {
    *x = lane < N ? mat_warp_lu_nan() : 0.0;
  } else {
    *x = lane < N ? b[lane] : 0.0;
  }
  return info;
}

} // extern "C++"

#endif
