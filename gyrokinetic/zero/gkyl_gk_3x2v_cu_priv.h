#pragma once

// Private header, not for direct use in user code. Device helpers of the GPU kernels specialized
// for 3x2v p1 gyrokinetics (gk_collisionless_flux_3x2v_cu.cu, dg_gyrokinetic_3x2v_cu.cu,
// dg_lbo_gyrokinetic_3x2v_cu.cu); CUDA C++ only.

#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#include <stdint.h>

// Configuration and phase-space dimensions of the specialized kernels.
enum { GK_3X2V_CDIM = 3, GK_3X2V_PDIM = 5 };

// Threads per block of the specialized kernels (their __launch_bounds__, unless stated otherwise).
enum { GK_3X2V_CU_NUM_THREADS = GKYL_DEFAULT_NUM_THREADS };

// Number of blocks of nthreads threads covering num_threads threads.
static inline int
gk_3x2v_cu_num_blocks(long num_threads, int nthreads)
{
  return (int)((num_threads + nthreads - 1) / nthreads);
}

// Linear index of the calling thread in a 1D launch, threadIdx.x + blockIdx.x*blockDim.x in 32-bit
// arithmetic, read from the special registers by volatile instructions. A kernel that calls it again
// after a compiler memory barrier recomputes the cell index and everything derived from it there,
// instead of keeping them live (in registers, or spilled) across the inlined kernels before it.
__device__ __forceinline__ static unsigned long
gk_3x2v_cu_linear_thread_idx(void)
{
  unsigned tid, ctaid, ntid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(ctaid));
  asm volatile("mov.u32 %0, %%ntid.x;" : "=r"(ntid));
  return tid + ctaid * ntid;
}

// Compiler memory barrier: memory values are committed before it and reloaded after it.
__device__ __forceinline__ static void
gk_3x2v_cu_memory_barrier(void)
{
  asm volatile("" ::: "memory");
}

// The index idx[0, NDIM) of the cell at linear position loc (from 0) of range, as
// gkyl_sub_range_inv_idx computes it, in 32-bit arithmetic with the dimension loop unrolled, so idx
// stays in registers. Valid for range->volume < 2^32.
template <int NDIM>
__device__ __forceinline__ static void
gk_3x2v_cu_sub_range_inv_idx(const struct gkyl_range *range, uint32_t loc, int *idx)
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

// The indices idx[D0, NDIM) of the cell at position loc (from 0) among the cells of range that
// share the indices idx[0, D0), in the order of gkyl_sub_range_inv_idx; idx[0, D0) is not read.
// 32-bit arithmetic with the dimension loop unrolled, as in gk_3x2v_cu_sub_range_inv_idx.
// Valid for 1 <= D0 and range->volume < 2^32.
template <int D0, int NDIM>
__device__ __forceinline__ static void
gk_3x2v_cu_sub_range_inv_idx_trailing(const struct gkyl_range *range, uint32_t loc, int *idx)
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

// Sum of v over the lanes in mask (the lanes whose cells add to the same output cell), valid at
// the lowest lane of mask: a shuffle tree for a full warp, otherwise the members one by one.
__device__ __forceinline__ static double
gk_3x2v_cu_warp_group_sum(double v, unsigned int mask)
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

// The sums of acc[0, NK) over the NTHREADS threads (a multiple of 32) of the CTA, added to out[0, NK)
// (ADD) or stored in it as 0.0 + sum (a -0.0 sum is stored as +0.0, as clearing out and adding
// would), in an order fixed by the thread layout alone: a shuffle tree within each warp, then warp 0
// adds the warp sums in the order w = 0, 1, ... and writes out[k] once. partial is a __shared__
// buffer of NTHREADS / 32 * NK doubles. Called by all threads of the CTA; it ends with a barrier,
// so partial may be reused.
template <int NTHREADS, int NK, bool ADD>
__device__ __forceinline__ static void
gk_3x2v_cu_cta_sum(const double *acc, double *partial, double *GKYL_RESTRICT out)
{
  constexpr int NWARPS = NTHREADS / 32;
  static_assert(NWARPS * 32 == NTHREADS, "NTHREADS must be a multiple of the warp size");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    double sum = gk_3x2v_cu_warp_group_sum(acc[k], 0xffffffffu);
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

// Cell center of idx, as gkyl_rect_grid_cell_center computes it, with the dimension loop unrolled.
__device__ __forceinline__ static void
gk_3x2v_cu_cell_center(const struct gkyl_rect_grid *grid, const int *idx, double *xc)
{
#pragma unroll
  for (int i = 0; i < GK_3X2V_PDIM; ++i) {
    xc[i] = grid->lower[i] + (idx[i] - 0.5) * grid->dx[i];
  }
}

// Linear indices of the phase-space cell idx in a 5D range, of its configuration-space cell in a 3D
// range and of its velocity-space cell in a 2D range, as gkyl_range_idx computes them.
__device__ __forceinline__ static long
gk_3x2v_cu_phase_idx(const struct gkyl_range *range, const int *idx)
{
  return gkyl_ridx5(*range, idx[0], idx[1], idx[2], idx[3], idx[4]);
}

__device__ __forceinline__ static long
gk_3x2v_cu_conf_idx(const struct gkyl_range *range, const int *idx)
{
  return gkyl_ridx3(*range, idx[0], idx[1], idx[2]);
}

__device__ __forceinline__ static long
gk_3x2v_cu_vel_idx(const struct gkyl_range *range, const int *idx)
{
  return gkyl_ridx2(*range, idx[3], idx[4]);
}

// Threads per block of a launch of the specialized kernel func on the current device: the largest block its
// compiled binary admits (cudaFuncAttributes::maxThreadsPerBlock), so that the launch follows the settings of the
// architecture the binary was compiled for. That is the __launch_bounds__ maximum of a kernel that has one, and
// the most threads whose registers fit an SM for a kernel with __maxnreg__ alone.
template <typename KERNEL>
static int
gk_3x2v_cu_block_threads(KERNEL *func)
{
  struct cudaFuncAttributes attr;
  gkyl_cu_check_capture(cudaFuncGetAttributes(&attr, func));
  return attr.maxThreadsPerBlock;
}
