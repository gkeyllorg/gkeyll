/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast paths for gkyl_dg_calc_sr_vars: the rest-frame density linear
// system (matrix/right-hand-side set and solution copy), the bulk four-velocity Lorentz factor,
// and the rest-frame pressure moment.
//
// The generic implementation calls the generated kernels through device function pointers
// (up->sr_n_set, up->sr_n_copy, up->sr_GammaV, up->sr_pressure). nvcc reserves a stack frame for
// every kernel reachable through those pointers, which produced large per-thread local stack frames for
// gkyl_dg_calc_sr_vars_pressure_cu_kernel.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in vlasov/Makefile-vlasov).
// The canonical generated kernels (and the bin_op weak products the p=1 matrix kernels call) are
// embedded below inside private namespaces, so every call is a direct, inlinable __device__ call:
// no relocatable device code, no device function pointers, no local-memory index arrays.
//
// Supported configurations: serendipity p=1,2 for 1x1v, 1x2v, 1x3v, 2x1v, 2x2v, 2x3v, and
// 3x3v p=1 (the serendipity registry has no 3x3v p2 kernel). Everything else keeps the generic
// device path.
//
// The rest-frame density matrices are addressed with a 64-bit gkyl_nmat_view_at sub-view and the
// generated kernel's narrow `int count` argument is always 0, so cell counts above INT_MAX do not
// wrap the matrix offset.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
// Include the bin_op declarations at global scope first: the copies embedded inside the private
// namespace below are then distinct namespace-scope functions instead of duplicate definitions of
// the C-linkage symbols in the kernel objects.
#include <gkyl_binop_mul_ser.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// The registry's device kernel tables are initialized function-pointer arrays, which require
// relocatable device code and are unused here (every call below is direct).
#define GKYL_DG_CALC_SR_VARS_NO_KERN_TABLES
#include <gkyl_dg_calc_sr_vars_priv.h>
}

namespace sr_vars_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

// Weak products called by the serendipity p=1 matrix kernels.
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"

// One namespace per generated kernel: the basis helper headers have no include guard, so each
// kernel must own (and inline) its own copy.
namespace nset_1x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x1v_ser_p1.c"
}

namespace ncopy_1x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x1v_ser_p1.c"
}

namespace gammav_1x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x1v_ser_p1.c"
}

namespace pressure_1x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x1v_ser_p1.c"
}

namespace nset_1x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x1v_ser_p2.c"
}

namespace ncopy_1x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x1v_ser_p2.c"
}

namespace gammav_1x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x1v_ser_p2.c"
}

namespace pressure_1x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x1v_ser_p2.c"
}

namespace nset_1x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x2v_ser_p1.c"
}

namespace ncopy_1x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x2v_ser_p1.c"
}

namespace gammav_1x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x2v_ser_p1.c"
}

namespace pressure_1x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x2v_ser_p1.c"
}

namespace nset_1x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x2v_ser_p2.c"
}

namespace ncopy_1x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x2v_ser_p2.c"
}

namespace gammav_1x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x2v_ser_p2.c"
}

namespace pressure_1x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x2v_ser_p2.c"
}

namespace nset_1x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x3v_ser_p1.c"
}

namespace ncopy_1x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x3v_ser_p1.c"
}

namespace gammav_1x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x3v_ser_p1.c"
}

namespace pressure_1x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x3v_ser_p1.c"
}

namespace nset_1x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_1x3v_ser_p2.c"
}

namespace ncopy_1x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_1x3v_ser_p2.c"
}

namespace gammav_1x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_1x3v_ser_p2.c"
}

namespace pressure_1x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_1x3v_ser_p2.c"
}

namespace nset_2x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x1v_ser_p1.c"
}

namespace ncopy_2x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x1v_ser_p1.c"
}

namespace gammav_2x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x1v_ser_p1.c"
}

namespace pressure_2x1v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x1v_ser_p1.c"
}

namespace nset_2x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x1v_ser_p2.c"
}

namespace ncopy_2x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x1v_ser_p2.c"
}

namespace gammav_2x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x1v_ser_p2.c"
}

namespace pressure_2x1v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x1v_ser_p2.c"
}

namespace nset_2x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x2v_ser_p1.c"
}

namespace ncopy_2x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x2v_ser_p1.c"
}

namespace gammav_2x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x2v_ser_p1.c"
}

namespace pressure_2x2v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x2v_ser_p1.c"
}

namespace nset_2x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x2v_ser_p2.c"
}

namespace ncopy_2x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x2v_ser_p2.c"
}

namespace gammav_2x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x2v_ser_p2.c"
}

namespace pressure_2x2v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x2v_ser_p2.c"
}

namespace nset_2x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x3v_ser_p1.c"
}

namespace ncopy_2x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x3v_ser_p1.c"
}

namespace gammav_2x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x3v_ser_p1.c"
}

namespace pressure_2x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x3v_ser_p1.c"
}

namespace nset_2x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_set_2x3v_ser_p2.c"
}

namespace ncopy_2x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_n_copy_2x3v_ser_p2.c"
}

namespace gammav_2x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_GammaV_2x3v_ser_p2.c"
}

namespace pressure_2x3v_p2
{
#include "../ker/mom_vlasov/sr_vars_pressure_2x3v_ser_p2.c"
}

namespace nset_3x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_set_3x3v_ser_p1.c"
}

namespace ncopy_3x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_n_copy_3x3v_ser_p1.c"
}

namespace gammav_3x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_GammaV_3x3v_ser_p1.c"
}

namespace pressure_3x3v_p1
{
#include "../ker/mom_vlasov/sr_vars_pressure_3x3v_ser_p1.c"
}

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace sr_vars_fast

namespace
{

// Super-range cell offset of a configuration cell. NDIM is a compile-time constant so the loop
// unrolls into scalar arithmetic (no local-memory index array). This is exactly
// gkyl_range_idx(range, idx) with idx from gkyl_sub_range_inv_idx(range, linc).
template <int NDIM>
__device__ __forceinline__ long
sr_fast_cell_loc(const struct gkyl_range &range, unsigned long linc)
{
  long n = (long)linc;
  long loc = range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / range.iac[i + 1];
    n -= quot * range.iac[i + 1];
    loc += (quot + range.lower[i]) * range.ac[i + 1];
  }
  return loc;
}

// Decode the phase-space sub-range index into per-dimension indices and the phase cell offset.
template <int NDIM>
__device__ __forceinline__ long
sr_fast_decode(const struct gkyl_range &range, unsigned long linc, long *idxs)
{
  long n = (long)linc;
  long loc = range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / range.iac[i + 1];
    n -= quot * range.iac[i + 1];
    idxs[i] = quot + range.lower[i];
    loc += idxs[i] * range.ac[i + 1];
  }
  return loc;
}

// Super-range offset from the slice idxs[OFF .. OFF+NDIM-1] of the decoded index vector.
template <int NDIM, int OFF>
__device__ __forceinline__ long
sr_fast_slice_loc(const struct gkyl_range &range, const long *idxs)
{
  long loc = range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    loc += idxs[OFF + i] * range.ac[i + 1];
  }
  return loc;
}

// Phase-space cell center (`w` passed to the generated pressure kernels).
template <int NDIM>
__device__ __forceinline__ void
sr_fast_cell_center(const struct gkyl_rect_grid &grid, const long *idxs, double *xc)
{
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    xc[i] = grid.lower[i] + ((double)idxs[i] - 0.5) * grid.dx[i];
  }
}

int
sr_fast_nthreads(const struct gkyl_range *range)
{
  return (range->nthreads > 0 && range->nthreads <= 1024) ? range->nthreads :
                                                            GKYL_DEFAULT_NUM_THREADS;
}

// Fast-path configurations. SR_NONE means the generic device path is used.
enum sr_sel {
  SR_NONE = 0,
  SR_1X1V_P1,
  SR_1X1V_P2,
  SR_1X2V_P1,
  SR_1X2V_P2,
  SR_1X3V_P1,
  SR_1X3V_P2,
  SR_2X1V_P1,
  SR_2X1V_P2,
  SR_2X2V_P1,
  SR_2X2V_P2,
  SR_2X3V_P1,
  SR_2X3V_P2,
  SR_3X3V_P1
};

// The (cdim, vdim) pairs present in the serendipity registry at p=1,2 (3x3v has p=1 only).
bool
sr_shape_supported(int cdim, int vdim)
{
  if (cdim == 1) {
    return vdim >= 1 && vdim <= 3;
  }
  if (cdim == 2) {
    return vdim >= 1 && vdim <= 3;
  }
  if (cdim == 3) {
    return vdim == 3;
  }
  return false;
}

enum sr_sel
sr_select(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return SR_NONE;
  }
  if (!sr_shape_supported(cdim, vdim) || (poly_order != 1 && poly_order != 2)) {
    return SR_NONE;
  }
  if (cdim == 1 && vdim == 1 && poly_order == 1) {
    return SR_1X1V_P1;
  }
  if (cdim == 1 && vdim == 1 && poly_order == 2) {
    return SR_1X1V_P2;
  }
  if (cdim == 1 && vdim == 2 && poly_order == 1) {
    return SR_1X2V_P1;
  }
  if (cdim == 1 && vdim == 2 && poly_order == 2) {
    return SR_1X2V_P2;
  }
  if (cdim == 1 && vdim == 3 && poly_order == 1) {
    return SR_1X3V_P1;
  }
  if (cdim == 1 && vdim == 3 && poly_order == 2) {
    return SR_1X3V_P2;
  }
  if (cdim == 2 && vdim == 1 && poly_order == 1) {
    return SR_2X1V_P1;
  }
  if (cdim == 2 && vdim == 1 && poly_order == 2) {
    return SR_2X1V_P2;
  }
  if (cdim == 2 && vdim == 2 && poly_order == 1) {
    return SR_2X2V_P1;
  }
  if (cdim == 2 && vdim == 2 && poly_order == 2) {
    return SR_2X2V_P2;
  }
  if (cdim == 2 && vdim == 3 && poly_order == 1) {
    return SR_2X3V_P1;
  }
  if (cdim == 2 && vdim == 3 && poly_order == 2) {
    return SR_2X3V_P2;
  }
  if (cdim == 3 && vdim == 3 && poly_order == 1) {
    return SR_3X3V_P1;
  }
  return SR_NONE;
}

} // namespace

// Rest-frame density linear system: set the matrix and right-hand side.
#define SR_N_SET_KERNEL(TAG, CDIM, NCOMP, FN)                                                     \
  __global__ void sr_vars_fast_n_set_##TAG(                                                       \
    struct gkyl_dg_calc_sr_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,                  \
    const struct gkyl_range conf_range, const struct gkyl_array *M0, const struct gkyl_array *M1i \
  )                                                                                               \
  {                                                                                               \
    (void)up;                                                                                     \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      const long loc = sr_fast_cell_loc<CDIM>(conf_range, linc1);                                 \
      const long count = (long)linc1 * NCOMP;                                                     \
      struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)count);                            \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);                            \
      sr_vars_fast::nset_##TAG::FN(                                                               \
        0, &As_cell, &xs_cell, (const double *)gkyl_array_cfetch(M0, loc),                        \
        (const double *)gkyl_array_cfetch(M1i, loc)                                               \
      );                                                                                          \
    }                                                                                             \
  }

SR_N_SET_KERNEL(1x1v_p1, 1, 1, sr_vars_n_set_1x1v_ser_p1)
SR_N_SET_KERNEL(1x1v_p2, 1, 1, sr_vars_n_set_1x1v_ser_p2)
SR_N_SET_KERNEL(1x2v_p1, 1, 2, sr_vars_n_set_1x2v_ser_p1)
SR_N_SET_KERNEL(1x2v_p2, 1, 2, sr_vars_n_set_1x2v_ser_p2)
SR_N_SET_KERNEL(1x3v_p1, 1, 3, sr_vars_n_set_1x3v_ser_p1)
SR_N_SET_KERNEL(1x3v_p2, 1, 3, sr_vars_n_set_1x3v_ser_p2)
SR_N_SET_KERNEL(2x1v_p1, 2, 1, sr_vars_n_set_2x1v_ser_p1)
SR_N_SET_KERNEL(2x1v_p2, 2, 1, sr_vars_n_set_2x1v_ser_p2)
SR_N_SET_KERNEL(2x2v_p1, 2, 2, sr_vars_n_set_2x2v_ser_p1)
SR_N_SET_KERNEL(2x2v_p2, 2, 2, sr_vars_n_set_2x2v_ser_p2)
SR_N_SET_KERNEL(2x3v_p1, 2, 3, sr_vars_n_set_2x3v_ser_p1)
SR_N_SET_KERNEL(2x3v_p2, 2, 3, sr_vars_n_set_2x3v_ser_p2)
SR_N_SET_KERNEL(3x3v_p1, 3, 3, sr_vars_n_set_3x3v_ser_p1)

#undef SR_N_SET_KERNEL

// Rest-frame density linear system: copy the solution and form n = M0/Gamma.
#define SR_N_COPY_KERNEL(TAG, CDIM, NCOMP, FN)                                                 \
  __global__ void sr_vars_fast_n_copy_##TAG(                                                   \
    struct gkyl_dg_calc_sr_vars *up, struct gkyl_nmat *xs, const struct gkyl_range conf_range, \
    const struct gkyl_array *M0, struct gkyl_array *n                                          \
  )                                                                                            \
  {                                                                                            \
    (void)up;                                                                                  \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      const long loc = sr_fast_cell_loc<CDIM>(conf_range, linc1);                              \
      const long count = (long)linc1 * NCOMP;                                                  \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);                         \
      sr_vars_fast::ncopy_##TAG::FN(                                                           \
        0, &xs_cell, (const double *)gkyl_array_cfetch(M0, loc),                               \
        (double *)gkyl_array_fetch(n, loc)                                                     \
      );                                                                                       \
    }                                                                                          \
  }

SR_N_COPY_KERNEL(1x1v_p1, 1, 1, sr_vars_n_copy_1x1v_ser_p1)
SR_N_COPY_KERNEL(1x1v_p2, 1, 1, sr_vars_n_copy_1x1v_ser_p2)
SR_N_COPY_KERNEL(1x2v_p1, 1, 2, sr_vars_n_copy_1x2v_ser_p1)
SR_N_COPY_KERNEL(1x2v_p2, 1, 2, sr_vars_n_copy_1x2v_ser_p2)
SR_N_COPY_KERNEL(1x3v_p1, 1, 3, sr_vars_n_copy_1x3v_ser_p1)
SR_N_COPY_KERNEL(1x3v_p2, 1, 3, sr_vars_n_copy_1x3v_ser_p2)
SR_N_COPY_KERNEL(2x1v_p1, 2, 1, sr_vars_n_copy_2x1v_ser_p1)
SR_N_COPY_KERNEL(2x1v_p2, 2, 1, sr_vars_n_copy_2x1v_ser_p2)
SR_N_COPY_KERNEL(2x2v_p1, 2, 2, sr_vars_n_copy_2x2v_ser_p1)
SR_N_COPY_KERNEL(2x2v_p2, 2, 2, sr_vars_n_copy_2x2v_ser_p2)
SR_N_COPY_KERNEL(2x3v_p1, 2, 3, sr_vars_n_copy_2x3v_ser_p1)
SR_N_COPY_KERNEL(2x3v_p2, 2, 3, sr_vars_n_copy_2x3v_ser_p2)
SR_N_COPY_KERNEL(3x3v_p1, 3, 3, sr_vars_n_copy_3x3v_ser_p1)

#undef SR_N_COPY_KERNEL

// Bulk four-velocity Lorentz factor and its square.
#define SR_GAMMAV_KERNEL(TAG, CDIM, FN)                                                          \
  __global__ void sr_vars_fast_gammav_##TAG(                                                     \
    const struct gkyl_range conf_range, const struct gkyl_array *u_i, struct gkyl_array *u_i_sq, \
    struct gkyl_array *GammaV, struct gkyl_array *GammaV_sq                                      \
  )                                                                                              \
  {                                                                                              \
    for (unsigned long linc1 =                                                                   \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;   \
         linc1 < (unsigned long)conf_range.volume;                                               \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                        \
      const long loc = sr_fast_cell_loc<CDIM>(conf_range, linc1);                                \
      sr_vars_fast::gammav_##TAG::FN(                                                            \
        (const double *)gkyl_array_cfetch(u_i, loc), (double *)gkyl_array_fetch(u_i_sq, loc),    \
        (double *)gkyl_array_fetch(GammaV, loc), (double *)gkyl_array_fetch(GammaV_sq, loc)      \
      );                                                                                         \
    }                                                                                            \
  }

SR_GAMMAV_KERNEL(1x1v_p1, 1, sr_vars_GammaV_1x1v_ser_p1)
SR_GAMMAV_KERNEL(1x1v_p2, 1, sr_vars_GammaV_1x1v_ser_p2)
SR_GAMMAV_KERNEL(1x2v_p1, 1, sr_vars_GammaV_1x2v_ser_p1)
SR_GAMMAV_KERNEL(1x2v_p2, 1, sr_vars_GammaV_1x2v_ser_p2)
SR_GAMMAV_KERNEL(1x3v_p1, 1, sr_vars_GammaV_1x3v_ser_p1)
SR_GAMMAV_KERNEL(1x3v_p2, 1, sr_vars_GammaV_1x3v_ser_p2)
SR_GAMMAV_KERNEL(2x1v_p1, 2, sr_vars_GammaV_2x1v_ser_p1)
SR_GAMMAV_KERNEL(2x1v_p2, 2, sr_vars_GammaV_2x1v_ser_p2)
SR_GAMMAV_KERNEL(2x2v_p1, 2, sr_vars_GammaV_2x2v_ser_p1)
SR_GAMMAV_KERNEL(2x2v_p2, 2, sr_vars_GammaV_2x2v_ser_p2)
SR_GAMMAV_KERNEL(2x3v_p1, 2, sr_vars_GammaV_2x3v_ser_p1)
SR_GAMMAV_KERNEL(2x3v_p2, 2, sr_vars_GammaV_2x3v_ser_p2)
SR_GAMMAV_KERNEL(3x3v_p1, 3, sr_vars_GammaV_3x3v_ser_p1)

#undef SR_GAMMAV_KERNEL

// Rest-frame pressure: one thread per phase-space cell, accumulated per configuration cell.
#define SR_PRESSURE_KERNEL(TAG, CDIM, VDIM, NB, FN)                                            \
  __global__ void sr_vars_fast_pressure_##TAG(                                                 \
    struct gkyl_dg_calc_sr_vars *up, const struct gkyl_range conf_range,                       \
    const struct gkyl_range phase_range, const struct gkyl_array *vmap,                        \
    const struct gkyl_array *gamma, const struct gkyl_array *gamma_inv,                        \
    const struct gkyl_array *u_i, const struct gkyl_array *u_i_sq,                             \
    const struct gkyl_array *GammaV, const struct gkyl_array *GammaV_sq,                       \
    const struct gkyl_array *f, struct gkyl_array *sr_pressure                                 \
  )                                                                                            \
  {                                                                                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)phase_range.volume;                                            \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      long idxs[CDIM + VDIM];                                                                  \
      const long loc_phase = sr_fast_decode<CDIM + VDIM>(phase_range, linc1, idxs);            \
      const long loc_conf = sr_fast_slice_loc<CDIM, 0>(conf_range, idxs);                      \
      const long loc_vel = sr_fast_slice_loc<VDIM, CDIM>(up->vel_range, idxs);                 \
      double xc[CDIM + VDIM];                                                                  \
      sr_fast_cell_center<CDIM + VDIM>(up->phase_grid, idxs, xc);                              \
      const double *gamma_d = (const double *)gkyl_array_cfetch(gamma, loc_vel);               \
      const double *gamma_inv_d = (const double *)gkyl_array_cfetch(gamma_inv, loc_vel);       \
      const double *u_i_d = (const double *)gkyl_array_cfetch(u_i, loc_conf);                  \
      const double *u_i_sq_d = (const double *)gkyl_array_cfetch(u_i_sq, loc_conf);            \
      const double *GammaV_d = (const double *)gkyl_array_cfetch(GammaV, loc_conf);            \
      const double *GammaV_sq_d = (const double *)gkyl_array_cfetch(GammaV_sq, loc_conf);      \
      const double *f_d = (const double *)gkyl_array_cfetch(f, loc_phase);                     \
      double mom_local[NB] = {0.0};                                                            \
      sr_vars_fast::pressure_##TAG::FN(                                                        \
        xc, up->phase_grid.dx, vmap ? (const double *)gkyl_array_cfetch(vmap, loc_vel) : 0,    \
        gamma_d, gamma_inv_d, u_i_d, u_i_sq_d, GammaV_d, GammaV_sq_d, f_d, mom_local           \
      );                                                                                       \
      double *sr_pressure_d = (double *)gkyl_array_fetch(sr_pressure, loc_conf);               \
      _Pragma("unroll") for (int k = 0; k < NB; ++k)                                           \
      {                                                                                        \
        atomicAdd(&sr_pressure_d[k], mom_local[k]);                                            \
      }                                                                                        \
    }                                                                                          \
  }

SR_PRESSURE_KERNEL(1x1v_p1, 1, 1, 2, sr_vars_pressure_1x1v_ser_p1)
SR_PRESSURE_KERNEL(1x1v_p2, 1, 1, 3, sr_vars_pressure_1x1v_ser_p2)
SR_PRESSURE_KERNEL(1x2v_p1, 1, 2, 2, sr_vars_pressure_1x2v_ser_p1)
SR_PRESSURE_KERNEL(1x2v_p2, 1, 2, 3, sr_vars_pressure_1x2v_ser_p2)
SR_PRESSURE_KERNEL(1x3v_p1, 1, 3, 2, sr_vars_pressure_1x3v_ser_p1)
SR_PRESSURE_KERNEL(1x3v_p2, 1, 3, 3, sr_vars_pressure_1x3v_ser_p2)
SR_PRESSURE_KERNEL(2x1v_p1, 2, 1, 4, sr_vars_pressure_2x1v_ser_p1)
SR_PRESSURE_KERNEL(2x1v_p2, 2, 1, 8, sr_vars_pressure_2x1v_ser_p2)
SR_PRESSURE_KERNEL(2x2v_p1, 2, 2, 4, sr_vars_pressure_2x2v_ser_p1)
SR_PRESSURE_KERNEL(2x2v_p2, 2, 2, 8, sr_vars_pressure_2x2v_ser_p2)
SR_PRESSURE_KERNEL(2x3v_p1, 2, 3, 4, sr_vars_pressure_2x3v_ser_p1)
SR_PRESSURE_KERNEL(2x3v_p2, 2, 3, 8, sr_vars_pressure_2x3v_ser_p2)
SR_PRESSURE_KERNEL(3x3v_p1, 3, 3, 8, sr_vars_pressure_3x3v_ser_p1)

#undef SR_PRESSURE_KERNEL

extern "C" {

bool
gkyl_dg_calc_sr_vars_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  return sr_select(b_type, cdim, vdim, poly_order) != SR_NONE;
}

void
gkyl_dg_calc_sr_vars_n_set_fast_cu(
  struct gkyl_dg_calc_sr_vars *up, const struct gkyl_range *conf_range, const struct gkyl_array *M0,
  const struct gkyl_array *M1i
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum sr_sel sel = sr_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = sr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define SR_LAUNCH_NSET(TAG)                                                          \
  sr_vars_fast_n_set_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(       \
    up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, M0->on_dev, M1i->on_dev \
  )
  switch (sel) {
    case SR_1X1V_P1:
      SR_LAUNCH_NSET(1x1v_p1);
      break;
    case SR_1X1V_P2:
      SR_LAUNCH_NSET(1x1v_p2);
      break;
    case SR_1X2V_P1:
      SR_LAUNCH_NSET(1x2v_p1);
      break;
    case SR_1X2V_P2:
      SR_LAUNCH_NSET(1x2v_p2);
      break;
    case SR_1X3V_P1:
      SR_LAUNCH_NSET(1x3v_p1);
      break;
    case SR_1X3V_P2:
      SR_LAUNCH_NSET(1x3v_p2);
      break;
    case SR_2X1V_P1:
      SR_LAUNCH_NSET(2x1v_p1);
      break;
    case SR_2X1V_P2:
      SR_LAUNCH_NSET(2x1v_p2);
      break;
    case SR_2X2V_P1:
      SR_LAUNCH_NSET(2x2v_p1);
      break;
    case SR_2X2V_P2:
      SR_LAUNCH_NSET(2x2v_p2);
      break;
    case SR_2X3V_P1:
      SR_LAUNCH_NSET(2x3v_p1);
      break;
    case SR_2X3V_P2:
      SR_LAUNCH_NSET(2x3v_p2);
      break;
    case SR_3X3V_P1:
      SR_LAUNCH_NSET(3x3v_p1);
      break;
    case SR_NONE:
    default:
      break;
  }
#undef SR_LAUNCH_NSET
}

void
gkyl_dg_calc_sr_vars_n_copy_fast_cu(
  struct gkyl_dg_calc_sr_vars *up, const struct gkyl_range *conf_range, const struct gkyl_array *M0,
  struct gkyl_array *n
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum sr_sel sel = sr_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = sr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define SR_LAUNCH_NCOPY(TAG)                                                    \
  sr_vars_fast_n_copy_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    up->on_dev, up->xs->on_dev, *conf_range, M0->on_dev, n->on_dev              \
  )
  switch (sel) {
    case SR_1X1V_P1:
      SR_LAUNCH_NCOPY(1x1v_p1);
      break;
    case SR_1X1V_P2:
      SR_LAUNCH_NCOPY(1x1v_p2);
      break;
    case SR_1X2V_P1:
      SR_LAUNCH_NCOPY(1x2v_p1);
      break;
    case SR_1X2V_P2:
      SR_LAUNCH_NCOPY(1x2v_p2);
      break;
    case SR_1X3V_P1:
      SR_LAUNCH_NCOPY(1x3v_p1);
      break;
    case SR_1X3V_P2:
      SR_LAUNCH_NCOPY(1x3v_p2);
      break;
    case SR_2X1V_P1:
      SR_LAUNCH_NCOPY(2x1v_p1);
      break;
    case SR_2X1V_P2:
      SR_LAUNCH_NCOPY(2x1v_p2);
      break;
    case SR_2X2V_P1:
      SR_LAUNCH_NCOPY(2x2v_p1);
      break;
    case SR_2X2V_P2:
      SR_LAUNCH_NCOPY(2x2v_p2);
      break;
    case SR_2X3V_P1:
      SR_LAUNCH_NCOPY(2x3v_p1);
      break;
    case SR_2X3V_P2:
      SR_LAUNCH_NCOPY(2x3v_p2);
      break;
    case SR_3X3V_P1:
      SR_LAUNCH_NCOPY(3x3v_p1);
      break;
    case SR_NONE:
    default:
      break;
  }
#undef SR_LAUNCH_NCOPY
}

void
gkyl_dg_calc_sr_vars_GammaV_fast_cu(
  struct gkyl_dg_calc_sr_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *u_i, struct gkyl_array *u_i_sq, struct gkyl_array *GammaV,
  struct gkyl_array *GammaV_sq
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum sr_sel sel = sr_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = sr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define SR_LAUNCH_GAMMAV(TAG)                                                   \
  sr_vars_fast_gammav_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    *conf_range, u_i->on_dev, u_i_sq->on_dev, GammaV->on_dev, GammaV_sq->on_dev \
  )
  switch (sel) {
    case SR_1X1V_P1:
      SR_LAUNCH_GAMMAV(1x1v_p1);
      break;
    case SR_1X1V_P2:
      SR_LAUNCH_GAMMAV(1x1v_p2);
      break;
    case SR_1X2V_P1:
      SR_LAUNCH_GAMMAV(1x2v_p1);
      break;
    case SR_1X2V_P2:
      SR_LAUNCH_GAMMAV(1x2v_p2);
      break;
    case SR_1X3V_P1:
      SR_LAUNCH_GAMMAV(1x3v_p1);
      break;
    case SR_1X3V_P2:
      SR_LAUNCH_GAMMAV(1x3v_p2);
      break;
    case SR_2X1V_P1:
      SR_LAUNCH_GAMMAV(2x1v_p1);
      break;
    case SR_2X1V_P2:
      SR_LAUNCH_GAMMAV(2x1v_p2);
      break;
    case SR_2X2V_P1:
      SR_LAUNCH_GAMMAV(2x2v_p1);
      break;
    case SR_2X2V_P2:
      SR_LAUNCH_GAMMAV(2x2v_p2);
      break;
    case SR_2X3V_P1:
      SR_LAUNCH_GAMMAV(2x3v_p1);
      break;
    case SR_2X3V_P2:
      SR_LAUNCH_GAMMAV(2x3v_p2);
      break;
    case SR_3X3V_P1:
      SR_LAUNCH_GAMMAV(3x3v_p1);
      break;
    case SR_NONE:
    default:
      break;
  }
#undef SR_LAUNCH_GAMMAV
}

void
gkyl_dg_calc_sr_vars_pressure_fast_cu(
  struct gkyl_dg_calc_sr_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *gamma,
  const struct gkyl_array *gamma_inv, const struct gkyl_array *u_i, const struct gkyl_array *u_i_sq,
  const struct gkyl_array *GammaV, const struct gkyl_array *GammaV_sq, const struct gkyl_array *f,
  struct gkyl_array *sr_pressure
)
{
  if (!conf_range || conf_range->volume <= 0 || !phase_range || phase_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum sr_sel sel = sr_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = sr_fast_nthreads(phase_range);
  const int nblocks = gkyl_cu_nblocks_capped(phase_range->volume, nthreads, 65535);

#define SR_LAUNCH_PRESSURE(TAG)                                                                   \
  sr_vars_fast_pressure_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                 \
    up->on_dev, *conf_range, *phase_range, up->use_vmap ? up->vmap->on_dev : 0, gamma->on_dev,    \
    gamma_inv->on_dev, u_i->on_dev, u_i_sq->on_dev, GammaV->on_dev, GammaV_sq->on_dev, f->on_dev, \
    sr_pressure->on_dev                                                                           \
  )
  switch (sel) {
    case SR_1X1V_P1:
      SR_LAUNCH_PRESSURE(1x1v_p1);
      break;
    case SR_1X1V_P2:
      SR_LAUNCH_PRESSURE(1x1v_p2);
      break;
    case SR_1X2V_P1:
      SR_LAUNCH_PRESSURE(1x2v_p1);
      break;
    case SR_1X2V_P2:
      SR_LAUNCH_PRESSURE(1x2v_p2);
      break;
    case SR_1X3V_P1:
      SR_LAUNCH_PRESSURE(1x3v_p1);
      break;
    case SR_1X3V_P2:
      SR_LAUNCH_PRESSURE(1x3v_p2);
      break;
    case SR_2X1V_P1:
      SR_LAUNCH_PRESSURE(2x1v_p1);
      break;
    case SR_2X1V_P2:
      SR_LAUNCH_PRESSURE(2x1v_p2);
      break;
    case SR_2X2V_P1:
      SR_LAUNCH_PRESSURE(2x2v_p1);
      break;
    case SR_2X2V_P2:
      SR_LAUNCH_PRESSURE(2x2v_p2);
      break;
    case SR_2X3V_P1:
      SR_LAUNCH_PRESSURE(2x3v_p1);
      break;
    case SR_2X3V_P2:
      SR_LAUNCH_PRESSURE(2x3v_p2);
      break;
    case SR_3X3V_P1:
      SR_LAUNCH_PRESSURE(3x3v_p1);
      break;
    case SR_NONE:
    default:
      break;
  }
#undef SR_LAUNCH_PRESSURE
}

} // extern "C"
