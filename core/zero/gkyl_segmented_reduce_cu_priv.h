#pragma once

// Fixed-order segmented sums on the GPU. Include only from .cu files. See gkyl_segmented_reduce.h
// for what a segmented sum is.
//
// A caller describes its sum with an Op: a trivially copyable struct, passed to the kernels by
// value, with
//
//   struct seg_ctx { ... };  // Per-segment data (e.g. the conf-space index), computed once.
//   __device__ seg_ctx segment(long seg) const;
//   __device__ void accumulate(const seg_ctx &ctx, long elem, double *acc) const;
//   __device__ void write(const seg_ctx &ctx, int comp, double value) const;
//
// accumulate adds the contribution of element elem of the segment to acc[0, nacc), and write
// stores the sum of component comp. accumulate is called exactly once for each (segment,
// element) pair, so it may also update data owned by that element.
//
// A segment of at most SEG_REDUCE_WARP_MAX elements (e.g. the velocity cells on the edge of a
// 2v grid) gets one warp: each lane adds at most one element and cub::WarpReduce adds the lanes
// with a fixed tree. Longer segments are split into tiles of whole CUDA blocks
// (seg_reduce_plan). The threads of a tile visit its elements in a fixed stride, then
// cub::BlockReduce adds the thread sums with a fixed tree. With one tile per segment that is the
// result. Otherwise each tile writes a partial sum and a second kernel adds the partials of a
// segment in order with a fixed warp reduction. Nothing is atomic, so the result depends only on
// nseg and nelem.

#include <assert.h>
#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>

extern "C" {
#include <gkyl_range.h>
#include <gkyl_segmented_reduce_priv.h>
}

/**
 * Number of velocity-space cells in a phase-space range.
 *
 * @param phase_range Phase-space range.
 * @param cdim Number of configuration-space dimensions.
 * @return Product of the extents of dimensions cdim to ndim-1, or 0 if the range is empty.
 */
static inline long
seg_reduce_num_vel(const struct gkyl_range *phase_range, int cdim)
{
  if (phase_range->volume == 0) {
    return 0;
  }
  long num_vel = 1;
  for (int d = cdim; d < phase_range->ndim; ++d) {
    num_vel *= phase_range->upper[d] - phase_range->lower[d] + 1;
  }
  return num_vel;
}

/**
 * Phase-space index of a velocity cell of a configuration-space cell. The last
 * dimension varies fastest, as in memory, so consecutive threads of a tile read
 * consecutive cells.
 *
 * @param phase_range Phase-space range.
 * @param cdim Number of configuration-space dimensions.
 * @param cidx Configuration-space index (cdim entries).
 * @param vel Linear index of the velocity cell, in [0, seg_reduce_num_vel).
 * @param pidx On output, phase-space index.
 */
__device__ static inline void
seg_reduce_phase_idx(
  const struct gkyl_range *phase_range, int cdim, const int *cidx, long vel, int *pidx
)
{
  for (int d = 0; d < cdim; ++d) {
    pidx[d] = cidx[d];
  }
  for (int d = phase_range->ndim - 1; d >= cdim; --d) {
    int extent = phase_range->upper[d] - phase_range->lower[d] + 1;
    pidx[d] = phase_range->lower[d] + (int)(vel % extent);
    vel /= extent;
  }
}

// The kernels take the op as __grid_constant__ so its members (e.g. ranges, whose address the
// range functions take) are read in place; otherwise every thread copies the whole op to local
// memory (about 1 KB for a moment op), which made these kernels up to 40% slower.

// Sum each segment of at most 32 elements with one warp and write the sums. A block holds
// blockDim.x / 32 (at most SEG_REDUCE_BLOCK_SIZE / 32) segments; how warps are grouped into
// blocks does not change the summation order.
template <int NACC_MAX, typename Op>
__global__ static void
seg_reduce_warps_cu_ker(const __grid_constant__ Op op, long nseg, long nelem, int nacc)
{
  typedef cub::WarpReduce<double> WarpReduceT;
  __shared__ typename WarpReduceT::TempStorage temp[SEG_REDUCE_BLOCK_SIZE / 32];

  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  long seg = (long)blockIdx.x * (blockDim.x / 32) + warp;
  if (seg >= nseg) { // Uniform within a warp, and the kernel has no block-wide barrier.
    return;
  }
  typename Op::seg_ctx ctx = op.segment(seg);

  double acc[NACC_MAX];
  for (int k = 0; k < nacc; ++k) {
    acc[k] = 0.0;
  }
  if (lane < nelem) {
    op.accumulate(ctx, lane, acc);
  }

  for (int k = 0; k < nacc; ++k) {
    double sum = WarpReduceT(temp[warp]).Sum(acc[k]);
    if (lane == 0) {
      op.write(ctx, k, sum);
    }
    __syncwarp(); // temp is reused by the next component.
  }
}

// Sum the elements of one tile of one segment (block = segment * ntile + tile). With one tile
// per segment write the sums, else store the tile's partial sums in buffer_dev.
template <int NACC_MAX, typename Op>
__global__ static void
seg_reduce_tiles_cu_ker(
  const __grid_constant__ Op op, long nelem, int nacc, long ntile, long tile_size,
  double *buffer_dev
)
{
  typedef cub::BlockReduce<double, SEG_REDUCE_BLOCK_SIZE> BlockReduceT;
  __shared__ typename BlockReduceT::TempStorage temp;

  long seg = blockIdx.x / ntile, tile = blockIdx.x % ntile;
  typename Op::seg_ctx ctx = op.segment(seg);

  double acc[NACC_MAX];
  for (int k = 0; k < nacc; ++k) {
    acc[k] = 0.0;
  }
  long first = tile * tile_size;
  long last = first + tile_size < nelem ? first + tile_size : nelem;
  for (long elem = first + threadIdx.x; elem < last; elem += SEG_REDUCE_BLOCK_SIZE) {
    op.accumulate(ctx, elem, acc);
  }

  for (int k = 0; k < nacc; ++k) {
    double sum = BlockReduceT(temp).Sum(acc[k]);
    if (threadIdx.x == 0) {
      if (ntile == 1) {
        op.write(ctx, k, sum);
      } else {
        buffer_dev[(seg * nacc + k) * ntile + tile] = sum;
      }
    }
    __syncthreads(); // temp is reused by the next component.
  }
}

// Add the ntile partial sums of each (segment, component) in order, one warp per output.
template <typename Op>
__global__ static void
seg_reduce_finish_cu_ker(
  const __grid_constant__ Op op, long nout, int nacc, long ntile, const double *buffer_dev
)
{
  typedef cub::WarpReduce<double> WarpReduceT;
  __shared__ typename WarpReduceT::TempStorage temp[SEG_REDUCE_BLOCK_SIZE / 32];

  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  long out = (long)blockIdx.x * (SEG_REDUCE_BLOCK_SIZE / 32) + warp;
  if (out < nout) { // Uniform within a warp.
    const double *partial = buffer_dev + out * ntile;
    double sum = 0.0;
    for (long tile = lane; tile < ntile; tile += 32) {
      sum += partial[tile];
    }
    sum = WarpReduceT(temp[warp]).Sum(sum);
    if (lane == 0) {
      long seg = out / nacc;
      op.write(op.segment(seg), (int)(out % nacc), sum);
    }
  }
}

/**
 * Fixed-order segmented sum: for each segment s < nseg and component k < nacc,
 * write the sum over elements e < nelem of the contributions op.accumulate adds.
 * Asynchronous on the default stream, like other Gkeyll kernel launches.
 *
 * @tparam NACC_MAX Compile-time bound on nacc (size of each thread's accumulator).
 * @param red Segmented reduction object with max_nacc >= nacc.
 * @param op Accumulator and writer of the sum (see the top of this file).
 * @param nseg Number of segments.
 * @param nelem Number of elements in each segment. If 0, every sum is written as 0.
 * @param nacc Number of components summed per segment.
 */
template <int NACC_MAX, typename Op>
static void
seg_reduce_sum(
  const struct gkyl_segmented_reduce *red, const Op &op, long nseg, long nelem, int nacc
)
{
  static_assert(SEG_REDUCE_WARP_MAX <= 32, "seg_reduce_warps_cu_ker gives each lane one element");
  assert(nacc <= NACC_MAX && nacc <= red->max_nacc);
  if (nseg == 0 || nacc == 0) {
    return;
  }
  long warps_per_block = SEG_REDUCE_BLOCK_SIZE / 32;
  if (nelem <= SEG_REDUCE_WARP_MAX) {
    // With few segments give each its own block, so they spread over all multiprocessors.
    long warps = nseg <= SEG_REDUCE_TARGET_BLOCKS ? 1 : warps_per_block;
    seg_reduce_warps_cu_ker<NACC_MAX>
      <<<(nseg + warps - 1) / warps, 32 * warps>>>(op, nseg, nelem, nacc);
    return;
  }
  long ntile, tile_size;
  seg_reduce_plan(nseg, nelem, &ntile, &tile_size);
  if (ntile == 1) {
    seg_reduce_tiles_cu_ker<NACC_MAX>
      <<<nseg, SEG_REDUCE_BLOCK_SIZE>>>(op, nelem, nacc, 1, tile_size, NULL);
    return;
  }
  assert(nseg * ntile * nacc <= red->capacity);
  seg_reduce_tiles_cu_ker<NACC_MAX>
    <<<nseg * ntile, SEG_REDUCE_BLOCK_SIZE>>>(op, nelem, nacc, ntile, tile_size, red->buffer_dev);
  long nout = nseg * nacc;
  seg_reduce_finish_cu_ker<<<(nout + warps_per_block - 1) / warps_per_block, SEG_REDUCE_BLOCK_SIZE>>>(
    op, nout, nacc, ntile, red->buffer_dev
  );
}
