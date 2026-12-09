/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast paths for gkyl_dg_calc_fluid_vars.
//
// The generic implementation reaches every generated kernel through device
// function pointers stored in up->fluid_set/fluid_copy/fluid_pressure/...;
// nvcc reserves a stack frame for each indirect call, which showed up as
// STACK=6376 B for the set kernel and STACK=5632 B for the limiter kernels.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in
// vlasov/Makefile-vlasov). The generated bodies for the supported bases are
// inlined whole inside an internal namespace, so every call is a direct,
// inlinable __device__ call: no relocatable device code and no device function
// pointers (STACK:0 LOCAL:0 on sm_80 and sm_120). The supported configurations
// are
//   set/copy (advance): 1x ser p1/p2, 2x ser p1, 3x ser p1
//   pressure, ke, source: the same four configurations
//   limiter: the same four configurations, directions x (1x/2x/3x),
//            y (2x/3x) and z (3x)
// Everything else (p=3, tensor bases, integrated vars) stays on the generic
// device path, selected when gkyl_dg_calc_fluid_vars_fast_cu() returns false.
//
// The fast kernels compute the super-range cell offsets from the sub-range
// linear index with a compile-time-unrolled loop, exactly matching
// gkyl_sub_range_inv_idx + gkyl_range_idx of the generic kernels, so ghost-cell
// indexing and the matrix/rhs offsets (count = linc1*Ncomp, compact buffer)
// agree cell by cell with the CPU path.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
}

#define GKYL_DG_CALC_FLUID_VARS_NO_KERN_TABLES
extern "C" {
#include <gkyl_dg_calc_fluid_vars_priv.h>
}

namespace fluid_vars_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

#define for(...) _Pragma("unroll") for (__VA_ARGS__)

// Weak products used by the generated fluid_vars kernels, inlined directly
// from core/ker/bin_op/binop_mul_*.c so this -rdc=false TU has zero cross-TU
// device calls.
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_u_set_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_u_set_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_u_set_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_u_set_3x_ser_p1.c"

#include "../../vlasov/ker/euler/fluid_vars_u_copy_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_u_copy_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_u_copy_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_u_copy_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_pressure_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_pressure_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_pressure_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_pressure_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_ke_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_ke_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_ke_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_ke_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_source_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_source_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_source_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_source_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limiterx_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limiterx_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_vars_limiterx_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limiterx_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limitery_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limitery_3x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_vars_limiterz_3x_ser_p1.c"
#undef for

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace fluid_vars_fast

namespace
{

template <int DIM>
__device__ __forceinline__ void
fluid_vars_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long n = loc;
#pragma unroll
  for (int i = 1; i <= DIM; ++i) {
    unsigned long stride = (unsigned long)range->iac[i];
    unsigned long quot = n / stride;
    unsigned long rem = n - quot * stride;
    idx[i - 1] = (int)quot + range->lower[i - 1];
    n = rem;
  }
}

template <int DIM>
__device__ __forceinline__ long
fluid_vars_range_idx(const struct gkyl_range *range, const int *idx)
{
  if (DIM == 1) {
    return gkyl_ridx1(*range, idx[0]);
  } else if (DIM == 2) {
    return gkyl_ridx2(*range, idx[0], idx[1]);
  } else {
    return gkyl_ridx3(*range, idx[0], idx[1], idx[2]);
  }
}

} // namespace

#define FLUID_VARS_FAST_SET_KERN(KERN, CDIM, FN)                                                   \
  __global__ static void KERN(                                                                     \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,                \
    struct gkyl_range conf_range, const struct gkyl_array *fluid, struct gkyl_array *cell_avg_prim \
  )                                                                                                \
  {                                                                                                \
    int idx[GKYL_MAX_DIM];                                                                         \
    for (unsigned long linc1 =                                                                     \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;     \
         linc1 < (unsigned long)conf_range.volume;                                                 \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                          \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idx);                                           \
      long loc = fluid_vars_range_idx<CDIM>(&conf_range, idx);                                     \
      size_t count = (size_t)linc1 * (size_t)up->Ncomp;                                            \
      struct gkyl_nmat As_cell = *As;                                                              \
      As_cell.data = As->data + count * (size_t)As->nr * (size_t)As->nc;                           \
      struct gkyl_nmat xs_cell = *xs;                                                              \
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;                           \
      const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);                       \
      int *cell_avg_prim_d = (int *)gkyl_array_fetch(cell_avg_prim, loc);                          \
      cell_avg_prim_d[0] = FN(0, &As_cell, &xs_cell, fluid_d);                                     \
    }                                                                                              \
  }

#define FLUID_VARS_FAST_COPY_KERN(KERN, CDIM, FN)                                              \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,    \
    struct gkyl_array *prim, struct gkyl_array *prim_surf                                      \
  )                                                                                            \
  {                                                                                            \
    int idx[GKYL_MAX_DIM];                                                                     \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idx);                                       \
      long loc = fluid_vars_range_idx<CDIM>(&conf_range, idx);                                 \
      size_t count = (size_t)linc1 * (size_t)up->Ncomp;                                        \
      struct gkyl_nmat xs_cell = *xs;                                                          \
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;                       \
      double *prim_d = (double *)gkyl_array_fetch(prim, loc);                                  \
      double *prim_surf_d = (double *)gkyl_array_fetch(prim_surf, loc);                        \
      FN(0, &xs_cell, prim_d, prim_surf_d);                                                    \
    }                                                                                          \
  }

#define FLUID_VARS_FAST_2ARR_KERN(KERN, CDIM, FN)                                              \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range,                          \
    const struct gkyl_array *fluid, const struct gkyl_array *u, struct gkyl_array *out         \
  )                                                                                            \
  {                                                                                            \
    int idx[GKYL_MAX_DIM];                                                                     \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idx);                                       \
      long loc = fluid_vars_range_idx<CDIM>(&conf_range, idx);                                 \
      const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);                   \
      const double *u_d = (const double *)gkyl_array_cfetch(u, loc);                           \
      double *out_d = (double *)gkyl_array_fetch(out, loc);                                    \
      FN(fluid_d, u_d, out_d);                                                                 \
    }                                                                                          \
  }

#define FLUID_VARS_FAST_SOURCE_KERN(KERN, CDIM, FN)                                            \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range,                          \
    const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs \
  )                                                                                            \
  {                                                                                            \
    int idx[GKYL_MAX_DIM];                                                                     \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idx);                                       \
      long loc = fluid_vars_range_idx<CDIM>(&conf_range, idx);                                 \
      const double *app_accel_d = (const double *)gkyl_array_cfetch(app_accel, loc);           \
      const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);                   \
      double *rhs_d = (double *)gkyl_array_fetch(rhs, loc);                                    \
      FN(app_accel_d, fluid_d, rhs_d);                                                         \
    }                                                                                          \
  }

#define FLUID_VARS_FAST_PRESSURE_KERN(KERN, CDIM, FN)                                          \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range,                          \
    const struct gkyl_array *fluid, const struct gkyl_array *u, struct gkyl_array *p,          \
    struct gkyl_array *p_surf                                                                  \
  )                                                                                            \
  {                                                                                            \
    int idx[GKYL_MAX_DIM];                                                                     \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idx);                                       \
      long loc = fluid_vars_range_idx<CDIM>(&conf_range, idx);                                 \
      const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);                   \
      const double *u_d = (const double *)gkyl_array_cfetch(u, loc);                           \
      double *p_d = (double *)gkyl_array_fetch(p, loc);                                        \
      double *p_surf_d = (double *)gkyl_array_fetch(p_surf, loc);                              \
      FN(up->param, fluid_d, u_d, p_d, p_surf_d);                                              \
    }                                                                                          \
  }

#define FLUID_VARS_FAST_LIMITER_KERN(KERN, CDIM, DIR, FN)                                      \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, struct gkyl_array *fluid \
  )                                                                                            \
  {                                                                                            \
    int idxc[GKYL_MAX_DIM], idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      fluid_vars_inv_idx<CDIM>(&conf_range, linc1, idxc);                                      \
      const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idxc);             \
      long linc = fluid_vars_range_idx<CDIM>(&conf_range, idxc);                               \
      double *fluid_c = (double *)gkyl_array_fetch(fluid, linc);                               \
      _Pragma("unroll") for (int dir = 0; dir < CDIM; ++dir)                                   \
      {                                                                                        \
        gkyl_copy_int_arr(CDIM, idxc, idxl);                                                   \
        gkyl_copy_int_arr(CDIM, idxc, idxr);                                                   \
        idxl[dir] = idxl[dir] - 1;                                                             \
        idxr[dir] = idxr[dir] + 1;                                                             \
        long linl = fluid_vars_range_idx<CDIM>(&conf_range, idxl);                             \
        long linr = fluid_vars_range_idx<CDIM>(&conf_range, idxr);                             \
        double *fluid_l = (double *)gkyl_array_fetch(fluid, linl);                             \
        double *fluid_r = (double *)gkyl_array_fetch(fluid, linr);                             \
        if (dir == DIR) {                                                                      \
          FN(up->limiter_fac, up->wv_eqn, geom, fluid_l, fluid_c, fluid_r);                    \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
  }

FLUID_VARS_FAST_SET_KERN(fluid_set_1x_p1_kernel, 1, fluid_vars_fast::fluid_vars_u_set_1x_ser_p1)
FLUID_VARS_FAST_SET_KERN(fluid_set_1x_p2_kernel, 1, fluid_vars_fast::fluid_vars_u_set_1x_ser_p2)
FLUID_VARS_FAST_SET_KERN(fluid_set_2x_p1_kernel, 2, fluid_vars_fast::fluid_vars_u_set_2x_ser_p1)
FLUID_VARS_FAST_SET_KERN(fluid_set_3x_p1_kernel, 3, fluid_vars_fast::fluid_vars_u_set_3x_ser_p1)

FLUID_VARS_FAST_COPY_KERN(fluid_copy_1x_p1_kernel, 1, fluid_vars_fast::fluid_vars_u_copy_1x_ser_p1)
FLUID_VARS_FAST_COPY_KERN(fluid_copy_1x_p2_kernel, 1, fluid_vars_fast::fluid_vars_u_copy_1x_ser_p2)
FLUID_VARS_FAST_COPY_KERN(fluid_copy_2x_p1_kernel, 2, fluid_vars_fast::fluid_vars_u_copy_2x_ser_p1)
FLUID_VARS_FAST_COPY_KERN(fluid_copy_3x_p1_kernel, 3, fluid_vars_fast::fluid_vars_u_copy_3x_ser_p1)

FLUID_VARS_FAST_PRESSURE_KERN(
  fluid_pressure_1x_p1_kernel, 1, fluid_vars_fast::fluid_vars_pressure_1x_ser_p1
)
FLUID_VARS_FAST_PRESSURE_KERN(
  fluid_pressure_1x_p2_kernel, 1, fluid_vars_fast::fluid_vars_pressure_1x_ser_p2
)
FLUID_VARS_FAST_PRESSURE_KERN(
  fluid_pressure_2x_p1_kernel, 2, fluid_vars_fast::fluid_vars_pressure_2x_ser_p1
)
FLUID_VARS_FAST_PRESSURE_KERN(
  fluid_pressure_3x_p1_kernel, 3, fluid_vars_fast::fluid_vars_pressure_3x_ser_p1
)

FLUID_VARS_FAST_2ARR_KERN(fluid_ke_1x_p1_kernel, 1, fluid_vars_fast::fluid_vars_ke_1x_ser_p1)
FLUID_VARS_FAST_2ARR_KERN(fluid_ke_1x_p2_kernel, 1, fluid_vars_fast::fluid_vars_ke_1x_ser_p2)
FLUID_VARS_FAST_2ARR_KERN(fluid_ke_2x_p1_kernel, 2, fluid_vars_fast::fluid_vars_ke_2x_ser_p1)
FLUID_VARS_FAST_2ARR_KERN(fluid_ke_3x_p1_kernel, 3, fluid_vars_fast::fluid_vars_ke_3x_ser_p1)

FLUID_VARS_FAST_SOURCE_KERN(
  fluid_source_1x_p1_kernel, 1, fluid_vars_fast::fluid_vars_source_1x_ser_p1
)
FLUID_VARS_FAST_SOURCE_KERN(
  fluid_source_1x_p2_kernel, 1, fluid_vars_fast::fluid_vars_source_1x_ser_p2
)
FLUID_VARS_FAST_SOURCE_KERN(
  fluid_source_2x_p1_kernel, 2, fluid_vars_fast::fluid_vars_source_2x_ser_p1
)
FLUID_VARS_FAST_SOURCE_KERN(
  fluid_source_3x_p1_kernel, 3, fluid_vars_fast::fluid_vars_source_3x_ser_p1
)

FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_1x_x_kernel, 1, 0, fluid_vars_fast::fluid_vars_limiterx_1x_ser_p1
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_1x_p2_x_kernel, 1, 0, fluid_vars_fast::fluid_vars_limiterx_1x_ser_p2
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_2x_x_kernel, 2, 0, fluid_vars_fast::fluid_vars_limiterx_2x_ser_p1
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_2x_y_kernel, 2, 1, fluid_vars_fast::fluid_vars_limitery_2x_ser_p1
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_3x_x_kernel, 3, 0, fluid_vars_fast::fluid_vars_limiterx_3x_ser_p1
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_3x_y_kernel, 3, 1, fluid_vars_fast::fluid_vars_limitery_3x_ser_p1
)
FLUID_VARS_FAST_LIMITER_KERN(
  fluid_limiter_3x_z_kernel, 3, 2, fluid_vars_fast::fluid_vars_limiterz_3x_ser_p1
)

extern "C" bool
gkyl_dg_calc_fluid_vars_has_fast_cu(int cdim, int poly_order)
{
  if (cdim == 1) {
    return poly_order == 1 || poly_order == 2;
  }
  if (cdim == 2 || cdim == 3) {
    return poly_order == 1;
  }
  return false;
}

// Returns true when the fast path handled the linear-system setup.
extern "C" bool
gkyl_dg_calc_fluid_vars_set_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_array *fluid,
  struct gkyl_array *cell_avg_prim, struct gkyl_array *prim, struct gkyl_array *prim_surf
)
{
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  if (up->mem_range.volume >= (1L << 31)) {
    return false;
  }
  if (up->mem_range.nthreads <= 0 || up->mem_range.nblocks <= 0) {
    return false;
  }
  (void)prim;
  (void)prim_surf;
  int nblocks = up->mem_range.nblocks;
  int nthreads = up->mem_range.nthreads;
  int cdim = up->cdim;
  int poly_order = up->poly_order;

  if (cdim == 1 && poly_order == 1) {
    fluid_set_1x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, fluid->on_dev,
      cell_avg_prim->on_dev
    );
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    fluid_set_1x_p2_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, fluid->on_dev,
      cell_avg_prim->on_dev
    );
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    fluid_set_2x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, fluid->on_dev,
      cell_avg_prim->on_dev
    );
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    fluid_set_3x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, fluid->on_dev,
      cell_avg_prim->on_dev
    );
    return true;
  }
  return false;
}

// Returns true when the fast path copied the solved primitive variables.
extern "C" bool
gkyl_dg_calc_fluid_vars_copy_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_array *prim, struct gkyl_array *prim_surf
)
{
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  if (up->mem_range.volume >= (1L << 31)) {
    return false;
  }
  if (up->mem_range.nthreads <= 0 || up->mem_range.nblocks <= 0) {
    return false;
  }
  int nblocks = up->mem_range.nblocks;
  int nthreads = up->mem_range.nthreads;
  int cdim = up->cdim;
  int poly_order = up->poly_order;

  if (cdim == 1 && poly_order == 1) {
    fluid_copy_1x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, up->mem_range, prim->on_dev, prim_surf->on_dev
    );
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    fluid_copy_1x_p2_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, up->mem_range, prim->on_dev, prim_surf->on_dev
    );
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    fluid_copy_2x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, up->mem_range, prim->on_dev, prim_surf->on_dev
    );
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    fluid_copy_3x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, up->mem_range, prim->on_dev, prim_surf->on_dev
    );
    return true;
  }
  return false;
}

// Returns true when the fast path handled the pressure calculation.
extern "C" bool
gkyl_dg_calc_fluid_vars_pressure_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u, struct gkyl_array *p,
  struct gkyl_array *p_surf
)
{
  if (conf_range->volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  // p_surf shares the output pointer layout with the volume pressure: the
  // generated body writes both from the same call.
  if (cdim == 1 && poly_order == 1) {
    fluid_pressure_1x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, p->on_dev, p_surf->on_dev
    );
  } else if (cdim == 1 && poly_order == 2) {
    fluid_pressure_1x_p2_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, p->on_dev, p_surf->on_dev
    );
  } else if (cdim == 2 && poly_order == 1) {
    fluid_pressure_2x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, p->on_dev, p_surf->on_dev
    );
  } else if (cdim == 3 && poly_order == 1) {
    fluid_pressure_3x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, p->on_dev, p_surf->on_dev
    );
  }
  return true;
}

// Returns true when the fast path handled the kinetic energy calculation.
extern "C" bool
gkyl_dg_calc_fluid_vars_ke_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u, struct gkyl_array *ke
)
{
  if (conf_range->volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  if (cdim == 1 && poly_order == 1) {
    fluid_ke_1x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, ke->on_dev
    );
  } else if (cdim == 1 && poly_order == 2) {
    fluid_ke_1x_p2_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, ke->on_dev
    );
  } else if (cdim == 2 && poly_order == 1) {
    fluid_ke_2x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, ke->on_dev
    );
  } else if (cdim == 3 && poly_order == 1) {
    fluid_ke_3x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev, u->on_dev, ke->on_dev
    );
  }
  return true;
}

// Returns true when the fast path handled the explicit source calculation.
extern "C" bool
gkyl_dg_calc_fluid_vars_source_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  if (conf_range->volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  if (cdim == 1 && poly_order == 1) {
    fluid_source_1x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, app_accel->on_dev, fluid->on_dev, rhs->on_dev
    );
  } else if (cdim == 1 && poly_order == 2) {
    fluid_source_1x_p2_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, app_accel->on_dev, fluid->on_dev, rhs->on_dev
    );
  } else if (cdim == 2 && poly_order == 1) {
    fluid_source_2x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, app_accel->on_dev, fluid->on_dev, rhs->on_dev
    );
  } else if (cdim == 3 && poly_order == 1) {
    fluid_source_3x_p1_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, app_accel->on_dev, fluid->on_dev, rhs->on_dev
    );
  }
  return true;
}

// Returns true when the fast path handled the slope limiter.
extern "C" bool
gkyl_dg_calc_fluid_vars_limiter_fast_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid
)
{
  if (conf_range->volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_vars_has_fast_cu(up->cdim, up->poly_order)) {
    return false;
  }
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  // Intentionally split 2x/3x limiting into deterministic x -> y (-> z) sweeps
  // (matching pkpm/zero/dg_calc_pkpm_vars_fast_cu.cu) rather than the pre-existing
  // stock single-pass GPU kernel, which updates cells in place while neighbors read
  // them. Each sweep is deterministic and matches serialized directional limiting.
  if (cdim == 1) {
    if (poly_order == 2) {
      fluid_limiter_1x_p2_x_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->on_dev, *conf_range, fluid->on_dev
      );
    } else {
      fluid_limiter_1x_x_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->on_dev, *conf_range, fluid->on_dev
      );
    }
    return true;
  } else if (cdim == 2) {
    fluid_limiter_2x_x_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev
    );
    fluid_limiter_2x_y_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev
    );
    return true;
  } else if (cdim == 3) {
    fluid_limiter_3x_x_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev
    );
    fluid_limiter_3x_y_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev
    );
    fluid_limiter_3x_z_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, fluid->on_dev
    );
    return true;
  }
  return false;
}
