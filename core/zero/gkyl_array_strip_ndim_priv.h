#pragma once

// Private header, not for direct use in user code: register-only decodes of range positions for
// CUDA range kernels with the range dimension a compile-time constant.

#ifdef __CUDACC__

extern "C" {
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#include <stdint.h>

// True when uint32_t holds every position and stride of a range over arr: a range of arr has at
// most arr->size cells, and a cell at most arr->ncomp doubles.
static inline bool
array_strip_ndim_index32(const struct gkyl_array *arr)
{
  return arr->size * arr->ncomp < ((size_t)1 << 32);
}

// Array index of the cell at position loc (< volume) of range in its row-major order: the value
// of gkyl_range_idx(range, idx) after gkyl_sub_range_inv_idx(range, loc, idx), decoded with NDIM
// unrolled in registers (no local memory, no stack). Index = uint32_t needs a range of fewer than
// 2^32 cells (array_strip_ndim_index32), uint64_t is the fallback.
template <int NDIM, typename Index>
__device__ static inline long
array_strip_ndim_start(const struct gkyl_range *range, Index loc)
{
  long start = range->ac[0];
#pragma unroll
  for (int dim = 0; dim < NDIM; ++dim) {
    const Index stride = (Index)range->iac[dim + 1];
    const Index quotient = loc / stride;
    loc -= quotient * stride;
    start += ((long)quotient + range->lower[dim]) * range->ac[dim + 1];
  }
  return start;
}

#endif
