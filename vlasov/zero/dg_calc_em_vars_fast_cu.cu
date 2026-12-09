/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast paths for gkyl_dg_calc_em_vars (the bvar advance and div(b)).
//
// The generic implementation called up->em_calc_temp/em_set/em_copy/em_div_b through device
// function pointers. nvcc reserves a stack frame for every kernel reachable through those
// pointers: gkyl_dg_calc_em_vars_div_b_cu_kernel used STACK=7,840 B and
// gkyl_dg_calc_em_vars_set_cu_kernel STACK=6,376 B per thread.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in vlasov/Makefile-vlasov).
// The generated em_vars kernels and the weak products they use are embedded below in an internal
// namespace, so every call is a direct, inlinable __device__ call: no relocatable device code, no
// device function pointers, no index arrays (STACK:0 LOCAL:0 on sm_80 and sm_120). The supported
// configurations are
//   advance (calc B_i B_j + set matrices + copy solution): 1x ser p1/p2, 2x ser p1,
//                                                          2x tensor p2, 3x ser p1
//   div(b) and max(|b_i|): the same five configurations
// Everything else (E x B advance, p=3, 3x tensor p2, ...) stays on the generic device path
// (dg_calc_em_vars_cu.cu), which is selected by up->use_fast_cu == false.
//
// The fast kernels compute the super-range cell offsets from the sub-range linear index with a
// compile-time-unrolled loop, exactly matching gkyl_sub_range_inv_idx + gkyl_range_idx of the
// generic kernels, so ghost-cell indexing and the matrix/rhs offsets (count = linc*Ncomp) agree
// cell by cell with the CPU path.

#include <assert.h>
#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_mat.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
}

#define GKYL_DG_CALC_EM_VARS_NO_KERN_TABLES
extern "C" {
#include <gkyl_dg_calc_em_vars_priv.h>
}

namespace em_vars_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

// Weak products used by the generated em_vars kernels, inlined directly from
// core/ker/bin_op/binop_mul_*.c inside this namespace so this -rdc=false TU has
// zero cross-TU device calls and zero duplicate-code drift.
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_tensor_p2.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"

// Generated em_vars kernels, inlined below. Their calls to the weak products above and to the
// basis helpers (gkyl_basis_*_inv/sqrt_with_sign/upwind_quad_to_modal.h) resolve inside this
// namespace, so no device symbol is emitted.
#include "../ker/maxwell/em_calc_BB_1x_ser_p1.c"
#include "../ker/maxwell/em_calc_BB_1x_ser_p2.c"
#include "../ker/maxwell/em_calc_BB_2x_ser_p1.c"
#include "../ker/maxwell/em_calc_BB_2x_tensor_p2.c"
#include "../ker/maxwell/em_calc_BB_3x_ser_p1.c"
#include "../ker/maxwell/em_set_bvar_1x_ser_p1.c"
#include "../ker/maxwell/em_set_bvar_1x_ser_p2.c"
#include "../ker/maxwell/em_set_bvar_2x_ser_p1.c"
#include "../ker/maxwell/em_set_bvar_2x_tensor_p2.c"
#include "../ker/maxwell/em_set_bvar_3x_ser_p1.c"
#include "../ker/maxwell/em_copy_bvar_1x_ser_p1.c"
#include "../ker/maxwell/em_copy_bvar_1x_ser_p2.c"
#include "../ker/maxwell/em_copy_bvar_2x_ser_p1.c"
#include "../ker/maxwell/em_copy_bvar_2x_tensor_p2.c"
#include "../ker/maxwell/em_copy_bvar_3x_ser_p1.c"
#include "../ker/maxwell/em_div_b_x_1x_ser_p1.c"
#include "../ker/maxwell/em_div_b_x_1x_ser_p2.c"
#include "../ker/maxwell/em_div_b_x_2x_ser_p1.c"
#include "../ker/maxwell/em_div_b_x_2x_tensor_p2.c"
#include "../ker/maxwell/em_div_b_x_3x_ser_p1.c"

// The gkyl_basis_*_upwind_quad_to_modal.h headers have no include guard, and the div(b) kernels of
// one configuration all include the same one. Rename the helper per direction so each inlined copy
// is a distinct function (in the real build every generated kernel is its own translation unit).
#define ser_2x_p1_upwind_quad_to_modal ser_2x_p1_upwind_quad_to_modal_y
#include "../ker/maxwell/em_div_b_y_2x_ser_p1.c"
#undef ser_2x_p1_upwind_quad_to_modal

#define tensor_2x_p2_upwind_quad_to_modal tensor_2x_p2_upwind_quad_to_modal_y
#include "../ker/maxwell/em_div_b_y_2x_tensor_p2.c"
#undef tensor_2x_p2_upwind_quad_to_modal

#define ser_3x_p1_upwind_quad_to_modal ser_3x_p1_upwind_quad_to_modal_y
#include "../ker/maxwell/em_div_b_y_3x_ser_p1.c"
#undef ser_3x_p1_upwind_quad_to_modal

#define ser_3x_p1_upwind_quad_to_modal ser_3x_p1_upwind_quad_to_modal_z
#include "../ker/maxwell/em_div_b_z_3x_ser_p1.c"
#undef ser_3x_p1_upwind_quad_to_modal

#undef GKYL_CU_DH

} // namespace em_vars_fast

namespace
{

// Decode the linear sub-range index of a configuration cell and return the matching super-range
// cell offset (with ghost cells). NDIM is a compile-time constant, so the loop unrolls into scalar
// arithmetic: no index array and no local memory. This is exactly
// gkyl_range_idx(conf_range, idx) with idx from gkyl_sub_range_inv_idx(conf_range, linc).
template <int NDIM>
__device__ __forceinline__ long
em_fast_loc(const struct gkyl_range &conf_range, unsigned long linc)
{
  long n = (long)linc;
  long loc = conf_range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / conf_range.iac[i + 1];
    n -= quot * conf_range.iac[i + 1];
    loc += (quot + conf_range.lower[i]) * conf_range.ac[i + 1];
  }
  return loc;
}

// Number of components of the em array: 6 fields (E_x,E_y,E_z,B_x,B_y,B_z) times the number of
// configuration basis functions. The bvar advance is only selected for the non-E x B updater, so
// its Ncomp (number of linear systems per cell) is 6.
constexpr long EM_FAST_NCOMP = 6;

} // namespace

// bvar advance step 1: B_i B_j tensor and the matrix/right-hand-side for b_i b_j = B_i B_j/|B|^2.
#define EM_SET_FAST_KERNEL(TAG, NDIM)                                                           \
  __global__ void em_fast_set_##TAG(                                                            \
    struct gkyl_nmat *As, struct gkyl_nmat *xs, struct gkyl_range conf_range,                   \
    const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2, struct gkyl_array *temp_var \
  )                                                                                             \
  {                                                                                             \
    for (unsigned long linc1 =                                                                  \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;  \
         linc1 < (unsigned long)conf_range.volume;                                              \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                      \
      const long loc = em_fast_loc<NDIM>(conf_range, linc1);                                    \
      const long count = (long)linc1 * EM_FAST_NCOMP;                                           \
      const double *em_d = (const double *)gkyl_array_cfetch(em, loc);                          \
      int *cell_avg_magB2_d = (int *)gkyl_array_fetch(cell_avg_magB2, loc);                     \
      double *temp_d = (double *)gkyl_array_fetch(temp_var, (long)linc1);                       \
      em_vars_fast::em_calc_BB_##TAG(em_d, temp_d);                                             \
      struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)count);                          \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);                          \
      cell_avg_magB2_d[0] = em_vars_fast::em_set_bvar_##TAG(0, &As_cell, &xs_cell, temp_d);     \
    }                                                                                           \
  }

// bvar advance step 3: copy the solved b_i b_j to b_i and the surface expansions.
#define EM_COPY_FAST_KERNEL(TAG, NDIM)                                                          \
  __global__ void em_fast_copy_##TAG(                                                           \
    struct gkyl_nmat *xs, struct gkyl_range conf_range, const struct gkyl_array *em,            \
    struct gkyl_array *cell_avg_magB2, struct gkyl_array *out, struct gkyl_array *out_surf      \
  )                                                                                             \
  {                                                                                             \
    for (unsigned long linc1 =                                                                  \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;  \
         linc1 < (unsigned long)conf_range.volume;                                              \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                      \
      const long loc = em_fast_loc<NDIM>(conf_range, linc1);                                    \
      const long count = (long)linc1 * EM_FAST_NCOMP;                                           \
      const double *em_d = (const double *)gkyl_array_cfetch(em, loc);                          \
      int *cell_avg_magB2_d = (int *)gkyl_array_fetch(cell_avg_magB2, loc);                     \
      double *out_d = (double *)gkyl_array_fetch(out, loc);                                     \
      double *out_surf_d = (double *)gkyl_array_fetch(out_surf, loc);                           \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);                          \
      em_vars_fast::em_copy_bvar_##TAG(0, &xs_cell, em_d, cell_avg_magB2_d, out_d, out_surf_d); \
    }                                                                                           \
  }

#define EM_DIV_B_FAST_KERNEL_1D(TAG, DIVX)                                                        \
  __global__ void em_fast_div_b_##TAG(                                                            \
    struct gkyl_rect_grid grid, struct gkyl_range conf_range, const struct gkyl_array *bvar_surf, \
    const struct gkyl_array *bvar, struct gkyl_array *max_b, struct gkyl_array *div_b             \
  )                                                                                               \
  {                                                                                               \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                        \
      const long loc = em_fast_loc<1>(conf_range, linc1);                                         \
      const long acx = conf_range.ac[1];                                                          \
      em_vars_fast::DIVX(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acx),                         \
        (const double *)gkyl_array_cfetch(bvar_surf, loc),                                        \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acx),                                  \
        (const double *)gkyl_array_cfetch(bvar, loc), (double *)gkyl_array_fetch(max_b, loc),     \
        (double *)gkyl_array_fetch(div_b, loc)                                                    \
      );                                                                                          \
    }                                                                                             \
  }

#define EM_DIV_B_FAST_KERNEL_2D(TAG, DIVX, DIVY)                                                  \
  __global__ void em_fast_div_b_##TAG(                                                            \
    struct gkyl_rect_grid grid, struct gkyl_range conf_range, const struct gkyl_array *bvar_surf, \
    const struct gkyl_array *bvar, struct gkyl_array *max_b, struct gkyl_array *div_b             \
  )                                                                                               \
  {                                                                                               \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                        \
      const long loc = em_fast_loc<2>(conf_range, linc1);                                         \
      const long acx = conf_range.ac[1], acy = conf_range.ac[2];                                  \
      const double *bvar_surf_c = (const double *)gkyl_array_cfetch(bvar_surf, loc);              \
      const double *bvar_c = (const double *)gkyl_array_cfetch(bvar, loc);                        \
      double *max_b_d = (double *)gkyl_array_fetch(max_b, loc);                                   \
      double *div_b_d = (double *)gkyl_array_fetch(div_b, loc);                                   \
      em_vars_fast::DIVX(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acx), bvar_surf_c,            \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acx), bvar_c, max_b_d, div_b_d         \
      );                                                                                          \
      em_vars_fast::DIVY(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acy), bvar_surf_c,            \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acy), bvar_c, max_b_d, div_b_d         \
      );                                                                                          \
    }                                                                                             \
  }

#define EM_DIV_B_FAST_KERNEL_3D(TAG, DIVX, DIVY, DIVZ)                                            \
  __global__ void em_fast_div_b_##TAG(                                                            \
    struct gkyl_rect_grid grid, struct gkyl_range conf_range, const struct gkyl_array *bvar_surf, \
    const struct gkyl_array *bvar, struct gkyl_array *max_b, struct gkyl_array *div_b             \
  )                                                                                               \
  {                                                                                               \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                        \
      const long loc = em_fast_loc<3>(conf_range, linc1);                                         \
      const long acx = conf_range.ac[1], acy = conf_range.ac[2], acz = conf_range.ac[3];          \
      const double *bvar_surf_c = (const double *)gkyl_array_cfetch(bvar_surf, loc);              \
      const double *bvar_c = (const double *)gkyl_array_cfetch(bvar, loc);                        \
      double *max_b_d = (double *)gkyl_array_fetch(max_b, loc);                                   \
      double *div_b_d = (double *)gkyl_array_fetch(div_b, loc);                                   \
      em_vars_fast::DIVX(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acx), bvar_surf_c,            \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acx), bvar_c, max_b_d, div_b_d         \
      );                                                                                          \
      em_vars_fast::DIVY(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acy), bvar_surf_c,            \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acy), bvar_c, max_b_d, div_b_d         \
      );                                                                                          \
      em_vars_fast::DIVZ(                                                                         \
        grid.dx, (const double *)gkyl_array_cfetch(bvar_surf, loc - acz), bvar_surf_c,            \
        (const double *)gkyl_array_cfetch(bvar_surf, loc + acz), bvar_c, max_b_d, div_b_d         \
      );                                                                                          \
    }                                                                                             \
  }

EM_SET_FAST_KERNEL(1x_ser_p1, 1)
EM_COPY_FAST_KERNEL(1x_ser_p1, 1)
EM_DIV_B_FAST_KERNEL_1D(1x_ser_p1, em_div_b_x_1x_ser_p1)

EM_SET_FAST_KERNEL(1x_ser_p2, 1)
EM_COPY_FAST_KERNEL(1x_ser_p2, 1)
EM_DIV_B_FAST_KERNEL_1D(1x_ser_p2, em_div_b_x_1x_ser_p2)

EM_SET_FAST_KERNEL(2x_ser_p1, 2)
EM_COPY_FAST_KERNEL(2x_ser_p1, 2)
EM_DIV_B_FAST_KERNEL_2D(2x_ser_p1, em_div_b_x_2x_ser_p1, em_div_b_y_2x_ser_p1)

EM_SET_FAST_KERNEL(2x_tensor_p2, 2)
EM_COPY_FAST_KERNEL(2x_tensor_p2, 2)
EM_DIV_B_FAST_KERNEL_2D(2x_tensor_p2, em_div_b_x_2x_tensor_p2, em_div_b_y_2x_tensor_p2)

EM_SET_FAST_KERNEL(3x_ser_p1, 3)
EM_COPY_FAST_KERNEL(3x_ser_p1, 3)
EM_DIV_B_FAST_KERNEL_3D(3x_ser_p1, em_div_b_x_3x_ser_p1, em_div_b_y_3x_ser_p1, em_div_b_z_3x_ser_p1)

#undef EM_SET_FAST_KERNEL
#undef EM_COPY_FAST_KERNEL
#undef EM_DIV_B_FAST_KERNEL_1D
#undef EM_DIV_B_FAST_KERNEL_2D
#undef EM_DIV_B_FAST_KERNEL_3D

namespace
{

// Fast-path configuration. EM_FAST_NONE means the generic device kernels are used.
enum em_fast_sel {
  EM_FAST_NONE = 0,
  EM_FAST_1X_SER_P1,
  EM_FAST_1X_SER_P2,
  EM_FAST_2X_SER_P1,
  EM_FAST_2X_TENSOR_P2,
  EM_FAST_3X_SER_P1
};

enum em_fast_sel
em_fast_select(enum gkyl_basis_type b_type, int cdim, int poly_order, bool is_ExB)
{
  if (is_ExB) {
    return EM_FAST_NONE; // the E x B advance is not covered by this TU
  }
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR) {
    // Matches gkyl_dg_calc_em_vars_priv.h: tensor 1x p1/p2, 2x p1, 3x p1 share the ser kernels.
    if (cdim == 1 && poly_order == 1) {
      return EM_FAST_1X_SER_P1;
    }
    if (cdim == 1 && poly_order == 2) {
      return EM_FAST_1X_SER_P2;
    }
    if (cdim == 2 && poly_order == 1) {
      return EM_FAST_2X_SER_P1;
    }
    if (cdim == 3 && poly_order == 1) {
      return EM_FAST_3X_SER_P1;
    }
  }
  if (b_type == GKYL_BASIS_MODAL_TENSOR && cdim == 2 && poly_order == 2) {
    return EM_FAST_2X_TENSOR_P2;
  }
  return EM_FAST_NONE;
}

void
em_fast_launch_set(
  enum em_fast_sel sel, int nblocks, int nthreads, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *temp_var
)
{
  switch (sel) {
#define EM_FAST_LAUNCH_SET(TAG)                                              \
  em_fast_set_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(      \
    As, xs, conf_range, em->on_dev, cell_avg_magB2->on_dev, temp_var->on_dev \
  );                                                                         \
  break
    case EM_FAST_1X_SER_P1:
      EM_FAST_LAUNCH_SET(1x_ser_p1);
    case EM_FAST_1X_SER_P2:
      EM_FAST_LAUNCH_SET(1x_ser_p2);
    case EM_FAST_2X_SER_P1:
      EM_FAST_LAUNCH_SET(2x_ser_p1);
    case EM_FAST_2X_TENSOR_P2:
      EM_FAST_LAUNCH_SET(2x_tensor_p2);
    case EM_FAST_3X_SER_P1:
      EM_FAST_LAUNCH_SET(3x_ser_p1);
#undef EM_FAST_LAUNCH_SET
    case EM_FAST_NONE:
    default:
      assert(false);
      break;
  }
}

void
em_fast_launch_copy(
  enum em_fast_sel sel, int nblocks, int nthreads, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *out, struct gkyl_array *out_surf
)
{
  switch (sel) {
#define EM_FAST_LAUNCH_COPY(TAG)                                                      \
  em_fast_copy_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(              \
    xs, conf_range, em->on_dev, cell_avg_magB2->on_dev, out->on_dev, out_surf->on_dev \
  );                                                                                  \
  break
    case EM_FAST_1X_SER_P1:
      EM_FAST_LAUNCH_COPY(1x_ser_p1);
    case EM_FAST_1X_SER_P2:
      EM_FAST_LAUNCH_COPY(1x_ser_p2);
    case EM_FAST_2X_SER_P1:
      EM_FAST_LAUNCH_COPY(2x_ser_p1);
    case EM_FAST_2X_TENSOR_P2:
      EM_FAST_LAUNCH_COPY(2x_tensor_p2);
    case EM_FAST_3X_SER_P1:
      EM_FAST_LAUNCH_COPY(3x_ser_p1);
#undef EM_FAST_LAUNCH_COPY
    case EM_FAST_NONE:
    default:
      assert(false);
      break;
  }
}

void
em_fast_launch_div_b(
  enum em_fast_sel sel, int nblocks, int nthreads, struct gkyl_rect_grid grid,
  struct gkyl_range conf_range, const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar,
  struct gkyl_array *max_b, struct gkyl_array *div_b
)
{
  switch (sel) {
#define EM_FAST_LAUNCH_DIV_B(TAG)                                                   \
  em_fast_div_b_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(           \
    grid, conf_range, bvar_surf->on_dev, bvar->on_dev, max_b->on_dev, div_b->on_dev \
  );                                                                                \
  break
    case EM_FAST_1X_SER_P1:
      EM_FAST_LAUNCH_DIV_B(1x_ser_p1);
    case EM_FAST_1X_SER_P2:
      EM_FAST_LAUNCH_DIV_B(1x_ser_p2);
    case EM_FAST_2X_SER_P1:
      EM_FAST_LAUNCH_DIV_B(2x_ser_p1);
    case EM_FAST_2X_TENSOR_P2:
      EM_FAST_LAUNCH_DIV_B(2x_tensor_p2);
    case EM_FAST_3X_SER_P1:
      EM_FAST_LAUNCH_DIV_B(3x_ser_p1);
#undef EM_FAST_LAUNCH_DIV_B
    case EM_FAST_NONE:
    default:
      assert(false);
      break;
  }
}

} // namespace

extern "C" {

bool
gkyl_dg_calc_em_vars_fast_supported(
  enum gkyl_basis_type b_type, int cdim, int poly_order, bool is_ExB
)
{
  return em_fast_select(b_type, cdim, poly_order, is_ExB) != EM_FAST_NONE;
}

void
gkyl_dg_calc_em_vars_advance_fast_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *out, struct gkyl_array *out_surf
)
{
  struct gkyl_range conf_range = up->mem_range;
  if (conf_range.volume <= 0 || conf_range.nblocks <= 0 || conf_range.nthreads <= 0) {
    return; // empty range: nothing to compute
  }

  const enum em_fast_sel sel = em_fast_select(up->b_type, up->cdim, up->poly_order, false);
  const int nblocks = conf_range.nblocks;
  const int nthreads = conf_range.nthreads;

  em_fast_launch_set(
    sel, nblocks, nthreads, up->As->on_dev, up->xs->on_dev, conf_range, em, cell_avg_magB2,
    up->temp_var
  );

  if (up->poly_order > 1) {
    bool status = gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    assert(status);
    (void)status;
  }

  em_fast_launch_copy(
    sel, nblocks, nthreads, up->xs->on_dev, conf_range, em, cell_avg_magB2, out, out_surf
  );
}

void
gkyl_dg_calc_em_vars_div_b_fast_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar, struct gkyl_array *max_b,
  struct gkyl_array *div_b
)
{
  if (conf_range->volume <= 0 || conf_range->nblocks <= 0 || conf_range->nthreads <= 0) {
    return; // empty range: nothing to compute
  }

  const enum em_fast_sel sel = em_fast_select(up->b_type, up->cdim, up->poly_order, false);
  em_fast_launch_div_b(
    sel, conf_range->nblocks, conf_range->nthreads, up->conf_grid, *conf_range, bvar_surf, bvar,
    max_b, div_b
  );
}

} // extern "C"
