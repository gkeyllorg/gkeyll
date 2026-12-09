#pragma once

// Private header, not for direct use in user code. Device helpers of GPU kernels that reduce over
// the cells of a range in an order fixed by the launch layout, without atomics: the cell index of
// a linear position decoded in 32-bit arithmetic, and warp and CTA sums. CUDA C++ only.

#include <gkyl_range.h>
#include <gkyl_util.h>

#include <stdint.h>

// The index idx[0, NDIM) of the cell at linear position loc (from 0) of range, as
// gkyl_sub_range_inv_idx computes it, in 32-bit arithmetic with the dimension loop unrolled, so idx
// stays in registers. Valid for range->volume < 2^32.
template <int NDIM>
__device__ __forceinline__ static void
warp_reduce_sub_range_inv_idx(const struct gkyl_range *range, uint32_t loc, int *idx)
{
  uint32_t n = loc;
#pragma unroll
  for (int i = 1; i <= NDIM; ++i) {
    uint32_t iac = (uint32_t)range->iac[i];
    uint32_t q = n / iac;
    n -= q * iac;
    idx[i - 1] = (int)q + range->lower[i - 1];
  }
}

// Sum of v over the lanes in mask (the lanes whose cells add to the same output cell), valid at
// the lowest lane of mask: a shuffle tree for a full warp, otherwise the members one by one.
__device__ __forceinline__ static double
warp_reduce_group_sum(double v, unsigned int mask)
{
  if (mask == 0xffffffffu) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
  }
  double sum = 0.0;
  for (unsigned int m = mask; m; m &= m - 1) {
    sum += __shfl_sync(mask, v, __ffs(m) - 1);
  }
  return sum;
}

// The indices idx[D0, NDIM) of the cell at position loc (from 0) among the cells of range that
// share the indices idx[0, D0), in the order of gkyl_sub_range_inv_idx; idx[0, D0) is not read.
// 32-bit arithmetic with the dimension loop unrolled, as in warp_reduce_sub_range_inv_idx.
// Valid for 1 <= D0 and range->volume < 2^32.
template <int D0, int NDIM>
__device__ __forceinline__ static void
warp_reduce_sub_range_inv_idx_trailing(const struct gkyl_range *range, uint32_t loc, int *idx)
{
  uint32_t n = loc;
#pragma unroll
  for (int i = D0 + 1; i <= NDIM; ++i) {
    uint32_t iac = (uint32_t)range->iac[i];
    uint32_t q = n / iac;
    n -= q * iac;
    idx[i - 1] = (int)q + range->lower[i - 1];
  }
}

// The sums of acc[0, NK) over the NTHREADS threads (a multiple of 32) of the CTA, added to out[0, NK)
// (ADD) or stored in it as 0.0 + sum (a -0.0 sum is stored as +0.0, as clearing out and adding
// would), in an order fixed by the thread layout alone: a shuffle tree within each warp, then warp 0
// adds the warp sums in the order w = 0, 1, ... and writes out[k] once. partial is __shared__
// buffer of NTHREADS / 32 * NK doubles. Called by all threads of the CTA; it ends with a barrier,
// so partial may be reused.
template <int NTHREADS, int NK, bool ADD>
__device__ __forceinline__ static void
warp_reduce_cta_sum(const double *acc, double *partial, double *GKYL_RESTRICT out)
{
  constexpr int NWARPS = NTHREADS / 32;
  static_assert(NWARPS * 32 == NTHREADS, "NTHREADS must be a multiple of the warp size");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    double sum = warp_reduce_group_sum(acc[k], 0xffffffffu);
    if (lane == 0) {
      partial[warp * NK + k] = sum;
    }
  }
  __syncthreads();
  if (warp == 0) {
    for (int k = lane; k < NK; k += 32) {
      double total = partial[k];
      for (int w = 1; w < NWARPS; ++w) {
        total += partial[w * NK + k];
      }
      if constexpr (ADD) {
        out[k] += total;
      } else {
        out[k] = 0.0 + total;
      }
    }
  }
  __syncthreads();
}
