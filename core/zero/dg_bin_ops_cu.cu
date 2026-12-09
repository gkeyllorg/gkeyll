/* -*- c++ -*- */

#include <assert.h>
#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_basis_ser_3x_p1_inv_wht_priv.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_bin_ops_priv.h>
#include <gkyl_mat.h>
#include <gkyl_util.h>
}

// start ID for use in various loops
#define START_ID \
  ((unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x)

#include <gkyl_array_strip_ndim_priv.h>
#include <gkyl_mat_warp_lu_priv.h>

// Inlinable copies of the generated division set kernels that the fused division kernels below call
// directly. A call through the device function-pointer tables of gkyl_dg_bin_ops_priv.h
// (choose_*_div_set_kern) makes nvcc reserve a stack frame for every kernel in the table. The
// headers the generated files include (gkyl_mat.h, gkyl_binop_div_ser.h) must already be included
// at global scope (above, through gkyl_dg_bin_ops_priv.h), so that #pragma once keeps them out of
// the namespace.
namespace dg_bin_ops_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/bin_op/binop_div_set_1d_ser_p0.c"
#include "../ker/bin_op/binop_div_set_1d_ser_p1.c"
#include "../ker/bin_op/binop_div_set_1d_ser_p2.c"
#include "../ker/bin_op/binop_div_set_1d_ser_p3.c"
#include "../ker/bin_op/binop_div_set_2d_ser_p0.c"
#include "../ker/bin_op/binop_div_set_2d_ser_p1.c"
#include "../ker/bin_op/binop_div_set_2d_ser_p2.c"
#include "../ker/bin_op/binop_div_set_2d_ser_p3.c"
#include "../ker/bin_op/binop_div_set_2d_tensor_p2.c"
#include "../ker/bin_op/binop_div_set_3d_ser_p0.c"
#include "../ker/bin_op/binop_div_set_3d_ser_p1.c"
#include "../ker/bin_op/binop_div_set_3d_ser_p2.c"
#include "../ker/bin_op/binop_mul_1d_ser_p0.c"
#include "../ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../ker/bin_op/binop_mul_2d_ser_p0.c"
#include "../ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../ker/bin_op/binop_mul_3d_ser_p0.c"
#include "../ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__
} // namespace dg_bin_ops_inl

// Fused weak division: one warp per cell. Lane 0 runs the generated set kernel DIV_SET into the
// warp's shared-memory tile (the N x N system and its right side), the warp solves it with partial
// pivoting (gkyl_mat_warp_lu_priv.h) and lanes 0..N-1 write the solution. This replaces the set
// kernel, the batched LU and the copy kernel of the generic path, and uses no matrices or LU memory
// of gkyl_dg_bin_op_mem. A singular system (an exactly zero pivot) fails the device assertion: the
// run stops at its next checked CUDA call, as the generic path's assert(status) stops it on the
// host. Without assertions (NDEBUG) the cell's output is its unsolved right-hand side, as the
// generic path's copy leaves it (which there leaves every cell of the batch unsolved). A system
// with a NaN or an infinity is not singular (the generic path's status stays true): the cell's
// output is NaN.
// Warps per block of the fused division kernels on 4096 cells or more.
#define DG_BIN_OPS_DIV_WARPS 4

template <int N, div_set_op_t DIV_SET>
__device__ static inline void
dg_bin_ops_div_cell(
  double *tile, long loc, int c_oop, struct gkyl_array *out, int c_lop,
  const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop
)
{
  constexpr int ld = mat_warp_lu_ld(N), tile_size = mat_warp_lu_tile_size(N);
  const int lane = mat_warp_lu_lane();
  for (int t = lane; t < tile_size; t += 32) {
    tile[t] = 0.0;
  }
  __syncwarp();
  if (lane == 0) {
    struct gkyl_mat lhs = {ld, N, tile}, rhs = {N, 1, tile + ld * N};
    const double *lop_d = (const double *)gkyl_array_cfetch(lop, loc);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, loc);
    DIV_SET(&lhs, &rhs, lop_d + c_lop * N, rop_d + c_rop * N);
  }
  __syncwarp();
  double sol;
  const int info = mat_warp_lu_solve<N, ld>(tile, tile + ld * N, &sol);
  assert(info == 0 || info == MAT_WARP_LU_NOT_FINITE);
  if (lane < N) {
    double *out_d = (double *)gkyl_array_fetch(out, loc);
    out_d[c_oop * N + lane] = sol;
  }
  __syncwarp();
}

template <int N, div_set_op_t DIV_SET>
__global__ static void __launch_bounds__(32 * DG_BIN_OPS_DIV_WARPS) dg_bin_ops_div_cu_ker(
  int c_oop, struct gkyl_array *out, int c_lop, const struct gkyl_array *lop, int c_rop,
  const struct gkyl_array *rop
)
{
  extern __shared__ double dg_bin_ops_div_tiles[];
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  double *tile = dg_bin_ops_div_tiles + warp * mat_warp_lu_tile_size(N);
  for (unsigned long cell = (unsigned long)blockIdx.x * warps + warp; cell < NSIZE(out);
       cell += (unsigned long)gridDim.x * warps) {
    dg_bin_ops_div_cell<N, DIV_SET>(tile, cell, c_oop, out, c_lop, lop, c_rop, rop);
  }
}

// On a range: the warp of a cell decodes its array index with the register-only decode of
// gkyl_array_strip_ndim_priv.h (one decode per cell for the 32 lanes of its warp).
template <int NDIM, int N, div_set_op_t DIV_SET, typename Index>
__global__ static void __launch_bounds__(32 * DG_BIN_OPS_DIV_WARPS) dg_bin_ops_div_range_cu_ker(
  int c_oop, struct gkyl_array *out, int c_lop, const struct gkyl_array *lop, int c_rop,
  const struct gkyl_array *rop, struct gkyl_range range
)
{
  extern __shared__ double dg_bin_ops_div_tiles[];
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  double *tile = dg_bin_ops_div_tiles + warp * mat_warp_lu_tile_size(N);
  for (unsigned long cell = (unsigned long)blockIdx.x * warps + warp; cell < range.volume;
       cell += (unsigned long)gridDim.x * warps) {
    const long loc = array_strip_ndim_start<NDIM, Index>(&range, (Index)cell);
    dg_bin_ops_div_cell<N, DIV_SET>(tile, loc, c_oop, out, c_lop, lop, c_rop, rop);
  }
}

// The fused division kernels of a basis (ndim dimensions, num_basis functions); index [1] of the
// range kernel uses 32-bit decodes (array_strip_ndim_index32), index [0] 64-bit ones.
struct dg_bin_ops_div_kernels {
  int ndim, num_basis;
  void (*div)(int, struct gkyl_array *, int, const struct gkyl_array *, int, const struct gkyl_array *);
  void (*div_range[2])(
    int, struct gkyl_array *, int, const struct gkyl_array *, int, const struct gkyl_array *,
    struct gkyl_range
  );
};

template <int NDIM, int N, div_set_op_t DIV_SET>
static const struct dg_bin_ops_div_kernels *
dg_bin_ops_div_kernels_of(void)
{
  static const struct dg_bin_ops_div_kernels kernels = {
    NDIM,
    N,
    dg_bin_ops_div_cu_ker<N, DIV_SET>,
    {dg_bin_ops_div_range_cu_ker<NDIM, N, DIV_SET, uint64_t>,
     dg_bin_ops_div_range_cu_ker<NDIM, N, DIV_SET, uint32_t>}
  };
  return &kernels;
}

// Fused division kernels for 1x-3x p0-p3 serendipity and tensor bases with a generated set kernel,
// NULL otherwise. Left to the generic path: 3x p2 tensor and 3x p3 serendipity, whose generated set
// kernels, inlined, spill registers to local memory.
static const struct dg_bin_ops_div_kernels *
dg_bin_ops_div_kernels_choose(enum gkyl_basis_type b_type, int ndim, int poly_order)
{
  namespace inl = dg_bin_ops_inl;
  const bool tensor = b_type == GKYL_BASIS_MODAL_TENSOR;
  if (!tensor && b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return 0;
  }
  switch (10 * ndim + poly_order) {
    case 10:
      return dg_bin_ops_div_kernels_of<1, 1, inl::binop_div_set_1d_ser_p0>();
    case 11:
      return dg_bin_ops_div_kernels_of<1, 2, inl::binop_div_set_1d_ser_p1>();
    case 12:
      return dg_bin_ops_div_kernels_of<1, 3, inl::binop_div_set_1d_ser_p2>();
    case 13:
      return dg_bin_ops_div_kernels_of<1, 4, inl::binop_div_set_1d_ser_p3>();
    case 20:
      return dg_bin_ops_div_kernels_of<2, 1, inl::binop_div_set_2d_ser_p0>();
    case 21:
      return dg_bin_ops_div_kernels_of<2, 4, inl::binop_div_set_2d_ser_p1>();
    case 22:
      return tensor ? dg_bin_ops_div_kernels_of<2, 9, inl::binop_div_set_2d_tensor_p2>() :
                      dg_bin_ops_div_kernels_of<2, 8, inl::binop_div_set_2d_ser_p2>();
    case 23:
      return tensor ? 0 : dg_bin_ops_div_kernels_of<2, 12, inl::binop_div_set_2d_ser_p3>();
    case 30:
      return dg_bin_ops_div_kernels_of<3, 1, inl::binop_div_set_3d_ser_p0>();
    case 31:
      return dg_bin_ops_div_kernels_of<3, 8, inl::binop_div_set_3d_ser_p1>();
    case 32:
      return tensor ? 0 : dg_bin_ops_div_kernels_of<3, 20, inl::binop_div_set_3d_ser_p2>();
    default:
      return 0;
  }
}

// range as a range of ndim >= range->ndim dimensions, in the form array_strip_ndim_start<ndim>
// decodes: the ndim - range->ndim leading dimensions hold one cell (index 0, stride volume, so the
// quotient is 0, and coefficient 0), the others are range's. A flat range over the cells of a field
// (for example a 1D range over the cells of a 2D field) thus runs in the fused division kernels of
// the field's basis, which only decode array indices of range and never basis coordinates. With
// ndim == range->ndim the result is range.
static struct gkyl_range
dg_bin_ops_div_embed_range(const struct gkyl_range *range, int ndim)
{
  struct gkyl_range embedded = *range;
  const int pad = ndim - range->ndim;
  embedded.ndim = ndim;
  for (int d = 0; d < ndim; ++d) {
    const bool padded = d < pad;
    embedded.lower[d] = padded ? 0 : range->lower[d - pad];
    embedded.upper[d] = padded ? 0 : range->upper[d - pad];
    embedded.ilo[d] = padded ? 0 : range->ilo[d - pad];
    embedded.ac[d + 1] = padded ? 0 : range->ac[d - pad + 1];
    embedded.iac[d + 1] = padded ? range->volume : range->iac[d - pad + 1];
  }
  return embedded;
}

// Launch geometry of the fused division over ncells cells: one warp per cell, 1-warp blocks below
// 4096 cells (spread over the SMs), else DG_BIN_OPS_DIV_WARPS warps per block.
static size_t
dg_bin_ops_div_launch_dims(long ncells, int num_basis, dim3 *dimGrid, dim3 *dimBlock)
{
  const int warps = ncells < 4096 ? 1 : DG_BIN_OPS_DIV_WARPS;
  *dimBlock = dim3(32 * warps, 1, 1);
  *dimGrid = dim3((ncells + warps - 1) / warps, 1, 1);
  return warps * mat_warp_lu_tile_size(num_basis) * sizeof(double);
}

// Weak multiplication chosen from the device kernel tables (any basis).
struct dg_bin_ops_cu_mul_table {
  mul_op_t mul_op;

  __device__ dg_bin_ops_cu_mul_table(const struct gkyl_basis &basis)
  {
    switch (basis.b_type) {
      case GKYL_BASIS_MODAL_SERENDIPITY:
        mul_op = choose_ser_mul_kern(basis.ndim, basis.poly_order);
        break;
      case GKYL_BASIS_MODAL_TENSOR:
        mul_op = choose_ten_mul_kern(basis.ndim, basis.poly_order);
        break;
      default:
        assert(false);
        mul_op = 0;
        break;
    }
  }

  __device__ void operator()(const double *lop, const double *rop, double *out) const
  {
    mul_op(lop, rop, out);
  }
};

// Direct weak multiplication for p0/p1 serendipity and tensor bases (identical at p<=1).
// Eliminates indirect-call stack inflation from nvlink across address-taken 3-pointer kernels.
template <mul_op_t MUL_OP> struct dg_bin_ops_cu_mul_direct {
  __device__ dg_bin_ops_cu_mul_direct(const struct gkyl_basis &basis)
  {
  }

  __device__ void operator()(const double *lop, const double *rop, double *out) const
  {
    MUL_OP(lop, rop, out);
  }
};

template <class MUL>
__global__ static void
gkyl_dg_mul_op_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_lop,
  const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop
)
{
  int num_basis = basis.num_basis;
  const MUL mul_op(basis);

  for (unsigned long linc = START_ID; linc < NSIZE(out);
       linc += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    const double *lop_d = (const double *)gkyl_array_cfetch(lop, linc);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, linc);
    double *out_d = (double *)gkyl_array_fetch(out, linc);

    mul_op(lop_d + c_lop * num_basis, rop_d + c_rop * num_basis, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for dg multiplication operation
void
gkyl_dg_mul_op_cu(
  const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out, int c_lop,
  const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop
)
{
  if (!out || out->size == 0) {
    return;
  }
  if (gkyl_dg_bin_ops_mul_has_fast_cu(basis->b_type, basis->ndim, basis->poly_order)) {
    gkyl_dg_mul_op_fast_cu(basis, c_oop, out, c_lop, lop, c_rop, rop);
    return;
  }
  namespace inl = dg_bin_ops_inl;
  if (basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || basis->b_type == GKYL_BASIS_MODAL_TENSOR) {
    switch (10 * basis->ndim + basis->poly_order) {
      case 10:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p0>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      case 11:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      case 20:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p0>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      case 21:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      case 30:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p0>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      case 31:
        gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
          );
        return;
      default:
        break;
    }
  }
  gkyl_dg_mul_op_cu_kernel<dg_bin_ops_cu_mul_table>
    <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
    );
}

template <class MUL>
__global__ static void
gkyl_dg_mul_op_range_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_lop,
  const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop, struct gkyl_range range
)
{
  int num_basis = basis.num_basis;
  const MUL mul_op(basis);

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *lop_d = (const double *)gkyl_array_cfetch(lop, start);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);

    mul_op(lop_d + c_lop * num_basis, rop_d + c_rop * num_basis, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for range-based dg multiplication operation
void
gkyl_dg_mul_op_range_cu(
  const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out, int c_lop,
  const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop,
  const struct gkyl_range *range
)
{
  if (!range || range->volume <= 0) {
    return;
  }
  if (range->ndim == basis->ndim &&
      gkyl_dg_bin_ops_mul_has_fast_cu(basis->b_type, basis->ndim, basis->poly_order) &&
      gkyl_dg_mul_op_range_fast_cu(basis, c_oop, out, c_lop, lop, c_rop, rop, range)) {
    return;
  }
  namespace inl = dg_bin_ops_inl;
  int nblocks = range->nblocks;
  int nthreads = range->nthreads;
  if (basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || basis->b_type == GKYL_BASIS_MODAL_TENSOR) {
    switch (10 * basis->ndim + basis->poly_order) {
      case 10:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p0>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      case 11:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      case 20:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p0>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      case 21:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      case 30:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p0>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      case 31:
        gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
          );
        return;
      default:
        break;
    }
  }
  gkyl_dg_mul_op_range_cu_kernel<dg_bin_ops_cu_mul_table>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
    );
}

// Conf*phase weak multiplication chosen from the device kernel tables (any basis).
struct dg_bin_ops_cu_mul_conf_phase_table {
  mul_op_t mul_op;

  __device__ dg_bin_ops_cu_mul_conf_phase_table(
    const struct gkyl_basis &cbasis, const struct gkyl_basis &pbasis
  )
    : mul_op(choose_mul_conf_phase_kern(
        pbasis.b_type, cbasis.ndim, pbasis.ndim - cbasis.ndim, cbasis.poly_order
      ))
  {
  }

  __device__ void operator()(const double *cop, const double *pop, double *pout) const
  {
    mul_op(cop, pop, pout);
  }
};

// Direct conf*phase weak multiplication for GK-hybrid p1 bases to avoid indirect-call stack
// inflation across address-taken 3-pointer kernels.
template <mul_op_t MUL_OP> struct dg_bin_ops_cu_mul_conf_phase_direct {
  __device__ dg_bin_ops_cu_mul_conf_phase_direct(
    const struct gkyl_basis &cbasis, const struct gkyl_basis &pbasis
  )
  {
  }

  __device__ void operator()(const double *cop, const double *pop, double *pout) const
  {
    MUL_OP(cop, pop, pout);
  }
};

template <class MUL>
__global__ static void
gkyl_dg_mul_conf_phase_op_range_cu_kernel(
  struct gkyl_basis cbasis, struct gkyl_basis pbasis, struct gkyl_array *pout,
  const struct gkyl_array *cop, const struct gkyl_array *pop, struct gkyl_range crange,
  struct gkyl_range prange
)
{
  int cdim = cbasis.ndim;
  const MUL mul_op(cbasis, pbasis);

  int pidx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < prange.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&prange, linc1, pidx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&prange, pidx);

    const double *pop_d = (const double *)gkyl_array_cfetch(pop, start);
    double *pout_d = (double *)gkyl_array_fetch(pout, start);

    int cidx[3];
    for (int d = 0; d < cdim; d++) {
      cidx[d] = pidx[d];
    }
    long cstart = gkyl_range_idx(&crange, cidx);
    const double *cop_d = (const double *)gkyl_array_cfetch(cop, cstart);

    mul_op(cop_d, pop_d, pout_d);
  }
}

// Host-side wrapper for range-based dg conf*phase multiplication.
void
gkyl_dg_mul_conf_phase_op_range_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis, struct gkyl_array *pout,
  const struct gkyl_array *cop, const struct gkyl_array *pop, const struct gkyl_range *crange,
  const struct gkyl_range *prange
)
{
  if (!crange || !prange || crange->volume <= 0 || prange->volume <= 0) {
    return;
  }
  int nthreads = (prange->nthreads > 0 && prange->nthreads <= 1024) ? prange->nthreads :
                                                                      GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(prange->volume, nthreads, 65535);
  const int cdim = cbasis->ndim, vdim = pbasis->ndim - cdim;
  if (prange->ndim == pbasis->ndim && crange->ndim == cbasis->ndim &&
      gkyl_dg_bin_ops_mul_conf_phase_has_fast_cu(pbasis->b_type, cdim, vdim, cbasis->poly_order) &&
      gkyl_dg_mul_conf_phase_op_range_fast_cu(cbasis, pbasis, pout, cop, pop, crange, prange)) {
    return;
  }
  if (pbasis->b_type == GKYL_BASIS_MODAL_GKHYBRID && cbasis->poly_order == 1) {
    int cdim = cbasis->ndim, vdim = pbasis->ndim - cdim;
    if (cdim == 3 && vdim == 2) {
      gkyl_dg_mul_conf_phase_op_range_cu_kernel<
        dg_bin_ops_cu_mul_conf_phase_direct<binop_cross_mul_3x2v_gkhyb_p1>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *cbasis, *pbasis, pout->on_dev, cop->on_dev, pop->on_dev, *crange, *prange
        );
      return;
    } else if (cdim == 2 && vdim == 2) {
      gkyl_dg_mul_conf_phase_op_range_cu_kernel<
        dg_bin_ops_cu_mul_conf_phase_direct<binop_cross_mul_2x2v_gkhyb_p1>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *cbasis, *pbasis, pout->on_dev, cop->on_dev, pop->on_dev, *crange, *prange
        );
      return;
    } else if (cdim == 1 && vdim == 2) {
      gkyl_dg_mul_conf_phase_op_range_cu_kernel<
        dg_bin_ops_cu_mul_conf_phase_direct<binop_cross_mul_1x2v_gkhyb_p1>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *cbasis, *pbasis, pout->on_dev, cop->on_dev, pop->on_dev, *crange, *prange
        );
      return;
    } else if (cdim == 1 && vdim == 1) {
      gkyl_dg_mul_conf_phase_op_range_cu_kernel<
        dg_bin_ops_cu_mul_conf_phase_direct<binop_cross_mul_1x1v_gkhyb_p1>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *cbasis, *pbasis, pout->on_dev, cop->on_dev, pop->on_dev, *crange, *prange
        );
      return;
    }
  }
  gkyl_dg_mul_conf_phase_op_range_cu_kernel<dg_bin_ops_cu_mul_conf_phase_table>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *cbasis, *pbasis, pout->on_dev, cop->on_dev, pop->on_dev, *crange, *prange
    );
}

// Maximum number of components (rows of 32 cells) in a block of the comp_par launches.
// The comp_par kernels are register-capped (BINOP_MAX_REGS=64 in the top-level
// Makefile), so 512-thread blocks keep two blocks resident per SM.
#define DG_BIN_OPS_COMP_PAR_ROWS 16

static void
gkyl_parallelize_components_kernel_launch_dims(
  dim3 *dimGrid, dim3 *dimBlock, gkyl_range range, int ncomp, int max_threads
)
{
  // Create a 2D thread grid so we launch ncomp*range.volume number of threads
  // so we can parallelize over components too. Each warp covers 32 cells of a single
  // component, so the per-component branches of the comp_par kernels don't diverge, and a
  // block covers up to DG_BIN_OPS_COMP_PAR_ROWS consecutive components of the same cells,
  // so its warps share the cache lines of those cells' coefficients.
  // Component groups run along the grid x and cells along the grid y (grid-stride), so the
  // blocks covering all components of the same cells run together and share their data in cache.
  // max_threads is the largest block the compiled kernel can launch with; a larger block
  // (e.g. a build without the register cap) would fail to launch without an error.
  dimBlock->x = 32;
  dimBlock->y = GKYL_MIN2(GKYL_MIN2(ncomp, DG_BIN_OPS_COMP_PAR_ROWS), max_threads / 32);
  dimGrid->x = gkyl_cu_nblocks_capped((long)ncomp, (int)dimBlock->y, INT_MAX);
  dimGrid->y = gkyl_cu_nblocks_capped(range.volume, (int)dimBlock->x, 65535);
}

__global__ void
gkyl_dg_mul_conf_phase_op_accumulate_range_cu_kernel(
  struct gkyl_basis cbasis, struct gkyl_basis pbasis, struct gkyl_array *pout, double a,
  const struct gkyl_array *cop, const struct gkyl_array *pop, struct gkyl_range crange,
  struct gkyl_range prange
)
{
  int cdim = cbasis.ndim;
  int vdim = pbasis.ndim - cdim;
  int poly_order = cbasis.poly_order;
  // On GPU, choose kernels which parallelize over components
  mul_accumulate_comp_par_op_t mul_accumulate_op =
    choose_mul_conf_phase_accumulate_comp_par_kern(pbasis.b_type, cdim, vdim, poly_order);

  int pidx[GKYL_MAX_DIM];
  // Components along the grid x, cells along the grid y (see gkyl_parallelize_components_kernel_launch_dims).
  long linc2 = (long)threadIdx.y + (long)blockIdx.x * (long)blockDim.y;
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.y * (unsigned long)blockDim.x;
       linc1 < (unsigned long)prange.volume;
       linc1 += (unsigned long)gridDim.y * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&prange, linc1, pidx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&prange, pidx);

    const double *pop_d = (const double *)gkyl_array_cfetch(pop, start);
    double *pout_d = (double *)gkyl_array_fetch(pout, start);

    int cidx[3];
    for (int d = 0; d < cdim; d++) {
      cidx[d] = pidx[d];
    }
    long cstart = gkyl_range_idx(&crange, cidx);
    const double *cop_d = (const double *)gkyl_array_cfetch(cop, cstart);

    mul_accumulate_op(a, cop_d, pop_d, pout_d, linc2);
  }
}

// Host-side wrapper for range-based dg conf*phase multiplication with accumulation to output.
void
gkyl_dg_mul_conf_phase_op_accumulate_range_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis, struct gkyl_array *pout,
  double a, const struct gkyl_array *cop, const struct gkyl_array *pop,
  const struct gkyl_range *crange, const struct gkyl_range *prange
)
{
  if (!crange || !prange || crange->volume <= 0 || prange->volume <= 0) {
    return;
  }
  // Largest block the kernel can launch with its (link-time) register count.
  static int max_threads = 0;
  if (max_threads == 0) {
    struct cudaFuncAttributes attr;
    gkyl_cu_check_capture(
      cudaFuncGetAttributes(&attr, gkyl_dg_mul_conf_phase_op_accumulate_range_cu_kernel)
    );
    max_threads = attr.maxThreadsPerBlock;
  }
  dim3 dimGrid, dimBlock;
  int num_phase_basis = pbasis->num_basis;
  gkyl_parallelize_components_kernel_launch_dims(
    &dimGrid, &dimBlock, *prange, num_phase_basis, max_threads
  );
  gkyl_dg_mul_conf_phase_op_accumulate_range_cu_kernel<<<
    dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    *cbasis, *pbasis, pout->on_dev, a, cop->on_dev, pop->on_dev, *crange, *prange
  );
}

template <class MUL>
__global__ static void
gkyl_dg_dot_product_op_cu_kernel(
  struct gkyl_basis basis, struct gkyl_array *out, const struct gkyl_array *lop,
  const struct gkyl_array *rop
)
{
  const MUL mul_op(basis);

  int num_basis = basis.num_basis;
  int vcomp = lop->ncomp / out->ncomp;

  for (unsigned long linc = START_ID; linc < NSIZE(out);
       linc += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    const double *lop_d = (const double *)gkyl_array_cfetch(lop, linc);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, linc);
    double *out_d = (double *)gkyl_array_fetch(out, linc);
    for (int k = 0; k < num_basis; k++) {
      out_d[k] = 0.;
    }

    for (int d = 0; d < vcomp; d++) {
      double comp_out[20]; // MF 2022/09/08: Hardcoded to number of basis in 3x p=2.
      mul_op(lop_d + d * num_basis, rop_d + d * num_basis, comp_out);
      for (int k = 0; k < num_basis; k++) {
        out_d[k] += comp_out[k];
      }
    }
  }
}

// Host-side wrapper for dg dot product operation.
void
gkyl_dg_dot_product_op_cu(
  const struct gkyl_basis *basis, struct gkyl_array *out, const struct gkyl_array *lop,
  const struct gkyl_array *rop
)
{
  if (!out || out->size == 0) {
    return;
  }
  // The 3x p2 dot product needs more than 255 registers in a -rdc=false kernel (it would stack
  // spill), so it stays on the stock RDC path. The plain multiply 3x p2 fast path is unaffected.
  if (gkyl_dg_bin_ops_mul_has_fast_cu(basis->b_type, basis->ndim, basis->poly_order) &&
      !(basis->ndim == 3 && basis->poly_order == 2)) {
    gkyl_dg_dot_product_op_fast_cu(basis, out, lop, rop);
    return;
  }
  namespace inl = dg_bin_ops_inl;
  assert(basis->num_basis <= 20); // MF 2022/09/08: see hardcode in kernel above.
  if (basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || basis->b_type == GKYL_BASIS_MODAL_TENSOR) {
    switch (10 * basis->ndim + basis->poly_order) {
      case 11:
        gkyl_dg_dot_product_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev
          );
        return;
      case 21:
        gkyl_dg_dot_product_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev
          );
        return;
      case 31:
        gkyl_dg_dot_product_op_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p1>>
          <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev
          );
        return;
      default:
        break;
    }
  }
  gkyl_dg_dot_product_op_cu_kernel<dg_bin_ops_cu_mul_table>
    <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, out->on_dev, lop->on_dev, rop->on_dev
    );
}

template <class MUL>
__global__ static void
gkyl_dg_dot_product_op_range_cu_kernel(
  struct gkyl_basis basis, struct gkyl_array *out, const struct gkyl_array *lop,
  const struct gkyl_array *rop, struct gkyl_range range
)
{
  const MUL mul_op(basis);

  int num_basis = basis.num_basis;
  int vcomp = lop->ncomp / out->ncomp;

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *lop_d = (const double *)gkyl_array_cfetch(lop, start);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);
    for (int k = 0; k < num_basis; k++) {
      out_d[k] = 0.;
    }

    for (int d = 0; d < vcomp; d++) {
      double comp_out[20]; // MF 2022/09/08: Hardcoded to number of basis in 3x p=2.
      mul_op(lop_d + d * num_basis, rop_d + d * num_basis, comp_out);
      for (int k = 0; k < num_basis; k++) {
        out_d[k] += comp_out[k];
      }
    }
  }
}

// Host-side wrapper for range-based dg dot product operation.
void
gkyl_dg_dot_product_op_range_cu(
  const struct gkyl_basis *basis, struct gkyl_array *out, const struct gkyl_array *lop,
  const struct gkyl_array *rop, const struct gkyl_range *range
)
{
  if (!range || range->volume <= 0) {
    return;
  }
  if (range->ndim == basis->ndim &&
      gkyl_dg_bin_ops_mul_has_fast_cu(basis->b_type, basis->ndim, basis->poly_order) &&
      !(basis->ndim == 3 && basis->poly_order == 2) &&
      gkyl_dg_dot_product_op_range_fast_cu(basis, out, lop, rop, range)) {
    return;
  }
  namespace inl = dg_bin_ops_inl;
  int nblocks = range->nblocks;
  int nthreads = range->nthreads;
  assert(basis->num_basis <= 20); // MF 2022/09/08: see hardcode in kernel above.
  if (basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || basis->b_type == GKYL_BASIS_MODAL_TENSOR) {
    switch (10 * basis->ndim + basis->poly_order) {
      case 11:
        gkyl_dg_dot_product_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_1d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev, *range
          );
        return;
      case 21:
        gkyl_dg_dot_product_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_2d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev, *range
          );
        return;
      case 31:
        gkyl_dg_dot_product_op_range_cu_kernel<dg_bin_ops_cu_mul_direct<inl::binop_mul_3d_ser_p1>>
          <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
            *basis, out->on_dev, lop->on_dev, rop->on_dev, *range
          );
        return;
      default:
        break;
    }
  }
  gkyl_dg_dot_product_op_range_cu_kernel<dg_bin_ops_cu_mul_table>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, out->on_dev, lop->on_dev, rop->on_dev, *range
    );
}

__global__ void
gkyl_dg_div_set_op_cu_kernel(
  struct gkyl_nmat *As, struct gkyl_nmat *xs, struct gkyl_basis basis, struct gkyl_array *out,
  int c_lop, const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop
)
{
  int num_basis = basis.num_basis;
  int ndim = basis.ndim;
  int poly_order = basis.poly_order;
  div_set_op_t div_set_op;
  switch (basis.b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      div_set_op = choose_ser_div_set_kern(ndim, poly_order);

      break;

    case GKYL_BASIS_MODAL_TENSOR:
      div_set_op = choose_ten_div_set_kern(ndim, poly_order);

      break;

    default:
      assert(false);
      break;
  }

  for (unsigned long linc = START_ID; linc < NSIZE(out);
       linc += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    const double *lop_d = (const double *)gkyl_array_cfetch(lop, linc);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, linc);

    struct gkyl_mat A = gkyl_nmat_get(As, linc);
    struct gkyl_mat x = gkyl_nmat_get(xs, linc);
    gkyl_mat_clear(&A, 0.0);
    gkyl_mat_clear(&x, 0.0);
    div_set_op(&A, &x, lop_d + c_lop * num_basis, rop_d + c_rop * num_basis);
  }
}

__global__ void
gkyl_dg_div_copy_sol_op_cu_kernel(
  struct gkyl_nmat *xs, struct gkyl_basis basis, int c_oop, struct gkyl_array *out
)
{
  int num_basis = basis.num_basis;
  for (unsigned long linc = START_ID; linc < NSIZE(out);
       linc += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    double *out_d = (double *)gkyl_array_fetch(out, linc);
    struct gkyl_mat x = gkyl_nmat_get(xs, linc);
    binop_div_copy_sol(&x, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for dg division operation
void
gkyl_dg_div_op_cu(
  gkyl_dg_bin_op_mem *mem, const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out,
  int c_lop, const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop
)
{
  if (!out || out->size == 0) {
    return;
  }
  const struct dg_bin_ops_div_kernels *kernels =
    dg_bin_ops_div_kernels_choose(basis->b_type, basis->ndim, basis->poly_order);
  if (kernels) {
    dim3 dimGrid, dimBlock;
    const size_t shmem =
      dg_bin_ops_div_launch_dims(out->size, kernels->num_basis, &dimGrid, &dimBlock);
    if (out->size > 0) {
      kernels->div<<<dimGrid, dimBlock, shmem, gkyl_cu_active_stream()>>>(
        c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
      );
    }
    return;
  }
  // generic path: the memory holds the matrices and LU memory (gkyl_dg_bin_op_mem_cu_dev_new)
  struct gkyl_nmat *A_d = mem->As;
  struct gkyl_nmat *x_d = mem->xs;

  // construct matrices using CUDA kernel
  gkyl_dg_div_set_op_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    A_d->on_dev, x_d->on_dev, *basis, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev
  );
  // invert all matrices in batch mode
  bool status = gkyl_nmat_linsolve_lu_pa(mem->lu_mem, A_d, x_d);
  assert(status);
  // copy solution into array (also lives on the device)
  gkyl_dg_div_copy_sol_op_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    x_d->on_dev, *basis, c_oop, out->on_dev
  );
}

__global__ void
gkyl_dg_div_set_op_range_cu_kernel(
  struct gkyl_nmat *As, struct gkyl_nmat *xs, struct gkyl_basis basis, struct gkyl_array *out,
  int c_lop, const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop,
  struct gkyl_range range
)
{
  int num_basis = basis.num_basis;
  int ndim = basis.ndim;
  int poly_order = basis.poly_order;
  div_set_op_t div_set_op;
  switch (basis.b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      div_set_op = choose_ser_div_set_kern(ndim, poly_order);

      break;

    case GKYL_BASIS_MODAL_TENSOR:
      div_set_op = choose_ten_div_set_kern(ndim, poly_order);

      break;

    default:
      assert(false);
      break;
  }

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *lop_d = (const double *)gkyl_array_cfetch(lop, start);
    const double *rop_d = (const double *)gkyl_array_cfetch(rop, start);

    struct gkyl_mat A = gkyl_nmat_get(As, linc1);
    struct gkyl_mat x = gkyl_nmat_get(xs, linc1);
    gkyl_mat_clear(&A, 0.0);
    gkyl_mat_clear(&x, 0.0);

    div_set_op(&A, &x, lop_d + c_lop * num_basis, rop_d + c_rop * num_basis);
  }
}

__global__ void
gkyl_dg_div_copy_sol_op_range_cu_kernel(
  struct gkyl_nmat *xs, struct gkyl_basis basis, int c_oop, struct gkyl_array *out,
  struct gkyl_range range
)
{
  int num_basis = basis.num_basis;

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);

    struct gkyl_mat x = gkyl_nmat_get(xs, linc1);

    binop_div_copy_sol(&x, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for range-based dg division operation
void
gkyl_dg_div_op_range_cu(
  gkyl_dg_bin_op_mem *mem, const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out,
  int c_lop, const struct gkyl_array *lop, int c_rop, const struct gkyl_array *rop,
  const struct gkyl_range *range
)
{
  if (!range || range->volume <= 0) {
    return;
  }
  const struct dg_bin_ops_div_kernels *kernels =
    dg_bin_ops_div_kernels_choose(basis->b_type, basis->ndim, basis->poly_order);
  // A range of more dimensions than the basis (no fused kernel decodes it) takes the generic path.
  if (kernels && range->ndim <= kernels->ndim) {
    dim3 dimGrid, dimBlock;
    const size_t shmem =
      dg_bin_ops_div_launch_dims(range->volume, kernels->num_basis, &dimGrid, &dimBlock);
    if (range->volume > 0) {
      kernels->div_range[array_strip_ndim_index32(out
      )]<<<dimGrid, dimBlock, shmem, gkyl_cu_active_stream()>>>(
        c_oop, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev,
        dg_bin_ops_div_embed_range(range, kernels->ndim)
      );
    }
    return;
  }
  // generic path: the memory holds the matrices and LU memory (gkyl_dg_bin_op_mem_cu_dev_new)
  int nblocks = range->nblocks;
  int nthreads = range->nthreads;
  struct gkyl_nmat *A_d = mem->As;
  struct gkyl_nmat *x_d = mem->xs;

  // construct matrices using CUDA kernel
  gkyl_dg_div_set_op_range_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    A_d->on_dev, x_d->on_dev, *basis, out->on_dev, c_lop, lop->on_dev, c_rop, rop->on_dev, *range
  );
  // invert all matrices in batch mode
  bool status = gkyl_nmat_linsolve_lu_pa(mem->lu_mem, A_d, x_d);
  assert(status);
  // copy solution into array (also lives on the device)
  gkyl_dg_div_copy_sol_op_range_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    x_d->on_dev, *basis, c_oop, out->on_dev, *range
  );
}

// Weak inversion chosen from the device kernel table (fallback).
struct dg_bin_ops_cu_inv_table {
  inv_op_t inv_op;

  __device__ dg_bin_ops_cu_inv_table(const struct gkyl_basis &basis)
    : inv_op(choose_ser_inv_kern(basis.ndim, basis.poly_order))
  {
    assert(inv_op);
  }

  __device__ void operator()(const double *iop, double *out) const
  {
    inv_op(iop, out);
  }
};

// Direct weak inversion for serendipity p0/p1 bases (inline static functions in
// gkyl_basis_ser_*_inv.h). Eliminates indirect-call stack inflation from nvlink.
template <inv_op_t INV_OP> struct dg_bin_ops_cu_inv_direct {
  __device__ dg_bin_ops_cu_inv_direct(const struct gkyl_basis &basis)
  {
  }

  __device__ void operator()(const double *iop, double *out) const
  {
    INV_OP(iop, out);
  }
};

template <class INV>
__global__ static void
gkyl_dg_inv_op_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop
)
{
  int num_basis = basis.num_basis;
  const INV inv_op(basis);

  for (unsigned long linc = START_ID; linc < NSIZE(out);
       linc += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    const double *iop_d = (const double *)gkyl_array_cfetch(iop, linc);
    double *out_d = (double *)gkyl_array_fetch(out, linc);

    inv_op(iop_d + c_iop * num_basis, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for dg inversion operation.
void
gkyl_dg_inv_op_cu(
  const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop
)
{
  if (!out || out->size == 0) {
    return;
  }
  switch (10 * basis->ndim + basis->poly_order) {
    case 10:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<ser_1x_p0_inv>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    case 11:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<ser_1x_p1_inv>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    case 20:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<ser_2x_p0_inv>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    case 21:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<ser_2x_p1_inv>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    case 30:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<ser_3x_p0_inv>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    case 31:
      gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_direct<gkyl_ser_3x_p1_inv_wht>>
        <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev
        );
      return;
    default:
      break;
  }
  gkyl_dg_inv_op_cu_kernel<dg_bin_ops_cu_inv_table>
    <<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, c_oop, out->on_dev, c_iop, iop->on_dev
    );
}

template <class INV>
__global__ static void
gkyl_dg_inv_op_range_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop, struct gkyl_range range
)
{
  int num_basis = basis.num_basis;
  const INV inv_op(basis);

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *iop_d = (const double *)gkyl_array_cfetch(iop, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);

    inv_op(iop_d + c_iop * num_basis, out_d + c_oop * num_basis);
  }
}

// Host-side wrapper for range-based dg invtiplication operation
void
gkyl_dg_inv_op_range_cu(
  const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop, const struct gkyl_range *range
)
{
  if (!range || range->volume <= 0) {
    return;
  }
  int nblocks = range->nblocks;
  int nthreads = range->nthreads;
  switch (10 * basis->ndim + basis->poly_order) {
    case 10:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<ser_1x_p0_inv>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    case 11:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<ser_1x_p1_inv>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    case 20:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<ser_2x_p0_inv>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    case 21:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<ser_2x_p1_inv>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    case 30:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<ser_3x_p0_inv>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    case 31:
      gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_direct<gkyl_ser_3x_p1_inv_wht>>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
        );
      return;
    default:
      break;
  }
  gkyl_dg_inv_op_range_cu_kernel<dg_bin_ops_cu_inv_table>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *basis, c_oop, out->on_dev, c_iop, iop->on_dev, *range
    );
}

__global__ void
gkyl_dg_calc_op_range_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop, struct gkyl_range range, enum gkyl_dg_op op
)
{
  int num_basis = basis.num_basis;
  int ndim = basis.ndim;

  double fact = // factor for rescaling return value of op_func
    op == GKYL_DG_OP_MEAN ? sqrt(pow(2, ndim)) : pow(2, ndim);

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *iop_d = (const double *)gkyl_array_cfetch(iop, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);

    double val = op == GKYL_DG_OP_MEAN ? dg_cell_mean(num_basis, iop_d + c_iop * num_basis) :
                                         dg_cell_mean_l2(num_basis, iop_d + c_iop * num_basis);
    out_d[c_oop] = val / fact;
  }
}

void
gkyl_dg_calc_op_range_cu(
  const struct gkyl_basis *basis, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *iop, struct gkyl_range range, enum gkyl_dg_op op
)
{
  if (!out || range.volume <= 0) {
    return;
  }
  gkyl_dg_calc_op_range_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    *basis, c_oop, out->on_dev, c_iop, iop->on_dev, range, op
  );
}

__global__ void
gkyl_dg_calc_prod_op_range_cu_kernel(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_f, const struct gkyl_array *f,
  int c_g, const struct gkyl_array *g, struct gkyl_range range
)
{
  int num_basis = basis.num_basis;
  int ndim = basis.ndim;
  double fact = pow(2, ndim);

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < range.volume; linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *f_d = (const double *)gkyl_array_cfetch(f, start);
    const double *g_d = (const double *)gkyl_array_cfetch(g, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);

    out_d[c_oop] =
      dg_cell_mean_fg_prod(num_basis, f_d + c_f * num_basis, g_d + c_g * num_basis) / fact;
  }
}

void
gkyl_dg_calc_prod_op_range_cu(
  struct gkyl_basis basis, int c_oop, struct gkyl_array *out, int c_f, const struct gkyl_array *f,
  int c_g, const struct gkyl_array *g, struct gkyl_range range
)
{
  if (!out || range.volume <= 0) {
    return;
  }
  gkyl_dg_calc_prod_op_range_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    basis, c_oop, out->on_dev, c_f, f->on_dev, c_g, g->on_dev, range
  );
}