/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for the PKPM characteristic slope
// limiter (gkyl_dg_calc_pkpm_vars_limiter).
//
// This translation unit is compiled with -rdc=false (PKPM_NORDC_OBJS in
// pkpm/Makefile-pkpm). The stock implementation reaches the generated limiter
// kernels through up->pkpm_limiter[dir](...), an indirect device call. ptxas
// has to give every possible callee an ABI frame and the caller cannot keep
// the callee temporaries in registers, which produced STACK=20608 B on sm_80.
//
// Here the seven generated kernel bodies used by the supported bases are
// inlined whole; each __global__ below calls exactly one of them directly and
// the (b_type, cdim, poly_order, dir) switch lives on the host. As a result no
// device function pointer is ever called and no __global__ sees the union of
// all kernel variants. Temporary buffers in the generated kernels are fixed size
// with constant (unrolled) indices, so ptxas keeps them in registers:
// STACK:0 LOCAL:0 on sm_80 and sm_120.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_euler_pkpm_kernels.h>
// The private header's kernel tables hold __device__ function pointers of
// kernels that live in other TUs; with -rdc=false those extern symbols cannot
// be resolved (and this TU never uses the tables: it dispatches on the host).
// Build the tables as ordinary host data, which the compiler drops as unused.
#undef GKYL_CU_D
#define GKYL_CU_D
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#undef GKYL_CU_D
#define GKYL_CU_D __device__
#include <gkyl_mat.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
}

// The generated kernels include <gkyl_euler_pkpm_kernels.h> (and through it
// the ten-moment wave helpers). Include those headers first with their normal
// __host__ __device__ qualifiers so the helper definitions are parsed once;
// the #pragma once guards then let us include only the kernel bodies below
// with GKYL_CU_DH redefined to a force-inlined device function. This keeps the
// helper *definitions* from acquiring a duplicate `inline` specifier (which
// nvcc rejects) while still force-inlining every kernel body.
// The p=1 PKPM vars kernels call the serendipity binop-mul helpers, whose
// definitions live in separate .c files (device symbols with -rdc=false must
// be self-contained). Rename and internalize them so they never collide with
// libg0core's binop_mul_*_ser_p1.c.o at link time while still inlining directly
// into every PKPM kernel below.
#include <gkyl_binop_mul_ser.h>
namespace
{
#define binop_mul_1d_ser_p1 pkpm_vars_fast_binop_mul_1d_ser_p1
#define op_count_binop_mul_1d_ser_p1 pkpm_vars_fast_op_count_binop_mul_1d_ser_p1
#define binop_mul_1d_ser_p2 pkpm_vars_fast_binop_mul_1d_ser_p2
#define op_count_binop_mul_1d_ser_p2 pkpm_vars_fast_op_count_binop_mul_1d_ser_p2
#define binop_mul_2d_ser_p1 pkpm_vars_fast_binop_mul_2d_ser_p1
#define op_count_binop_mul_2d_ser_p1 pkpm_vars_fast_op_count_binop_mul_2d_ser_p1
#define binop_mul_3d_ser_p1 pkpm_vars_fast_binop_mul_3d_ser_p1
#define op_count_binop_mul_3d_ser_p1 pkpm_vars_fast_op_count_binop_mul_3d_ser_p1
#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace

namespace pkpm_limiter_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_limiter_x_1x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_limiter_x_1x_ser_p2.c"
#include "../ker/pkpm/euler_pkpm_limiter_x_2x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_limiter_x_3x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_limiter_y_2x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_limiter_y_3x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_limiter_z_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_limiter_inl

constexpr int PKPM_VARS_FAST_THREADS = 128;

namespace
{

// Local compile-time-shape 64-bit index helpers.
template <int DIM>
__device__ __forceinline__ void
limiter_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  long n = (long)loc;
#pragma unroll
  for (int i = 1; i <= DIM; ++i) {
    long quot = n / range->iac[i];
    long rem = n % range->iac[i];
    idx[i - 1] = (int)(quot + range->lower[i - 1]);
    n = rem;
  }
}

template <int DIM>
__device__ __forceinline__ long
limiter_range_idx(const struct gkyl_range *range, const int *idx)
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

// One __global__ per (direction, basis): the cell loop is shared by every
// variant, but each instantiation inlines exactly one limiter kernel body.
#define GKYL_PKPM_LIMITER_KERN(KERN, CDIM, DIR, FN)                                            \
  __global__ static void KERN(                                                                 \
    struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range,                           \
    const struct gkyl_array *prim, const struct gkyl_array *vlasov_pkpm_moms,                  \
    const struct gkyl_array *p_ij, struct gkyl_array *fluid                                    \
  )                                                                                            \
  {                                                                                            \
    int idxc[GKYL_MAX_DIM], idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      /* linc1=0 maps to idx={1,1,...}: conf_range is a sub-range */                           \
      limiter_inv_idx<CDIM>(&conf_range, linc1, idxc);                                         \
      const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idxc);             \
      /* linc jumps over ghost cells and maps back to the super-range */                       \
      long linc = limiter_range_idx<CDIM>(&conf_range, idxc);                                  \
      for (int d = 0; d < CDIM; ++d) {                                                         \
        idxl[d] = idxc[d];                                                                     \
        idxr[d] = idxc[d];                                                                     \
      }                                                                                        \
      idxl[DIR] -= 1;                                                                          \
      idxr[DIR] += 1;                                                                          \
      long linl = limiter_range_idx<CDIM>(&conf_range, idxl);                                  \
      long linr = limiter_range_idx<CDIM>(&conf_range, idxr);                                  \
      const double *vlasov_pkpm_moms_l =                                                       \
        (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linl);                             \
      const double *vlasov_pkpm_moms_c =                                                       \
        (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linc);                             \
      const double *vlasov_pkpm_moms_r =                                                       \
        (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linr);                             \
      const double *p_ij_l = (const double *)gkyl_array_cfetch(p_ij, linl);                    \
      const double *p_ij_c = (const double *)gkyl_array_cfetch(p_ij, linc);                    \
      const double *p_ij_r = (const double *)gkyl_array_cfetch(p_ij, linr);                    \
      FN(                                                                                      \
        up->limiter_fac, up->wv_eqn, geom, (const double *)gkyl_array_cfetch(prim, linc),      \
        vlasov_pkpm_moms_l, vlasov_pkpm_moms_c, vlasov_pkpm_moms_r, p_ij_l, p_ij_c, p_ij_r,    \
        (double *)gkyl_array_fetch(fluid, linl), (double *)gkyl_array_fetch(fluid, linc),      \
        (double *)gkyl_array_fetch(fluid, linr)                                                \
      );                                                                                       \
    }                                                                                          \
  }

GKYL_PKPM_LIMITER_KERN(
  limiter_x_1x_ser_p1_kernel, 1, 0, pkpm_limiter_inl::euler_pkpm_limiter_x_1x_ser_p1
)
GKYL_PKPM_LIMITER_KERN(
  limiter_x_1x_ser_p2_kernel, 1, 0, pkpm_limiter_inl::euler_pkpm_limiter_x_1x_ser_p2
)
GKYL_PKPM_LIMITER_KERN(
  limiter_x_2x_ser_p1_kernel, 2, 0, pkpm_limiter_inl::euler_pkpm_limiter_x_2x_ser_p1
)
GKYL_PKPM_LIMITER_KERN(
  limiter_y_2x_ser_p1_kernel, 2, 1, pkpm_limiter_inl::euler_pkpm_limiter_y_2x_ser_p1
)
GKYL_PKPM_LIMITER_KERN(
  limiter_x_3x_ser_p1_kernel, 3, 0, pkpm_limiter_inl::euler_pkpm_limiter_x_3x_ser_p1
)
GKYL_PKPM_LIMITER_KERN(
  limiter_y_3x_ser_p1_kernel, 3, 1, pkpm_limiter_inl::euler_pkpm_limiter_y_3x_ser_p1
)
GKYL_PKPM_LIMITER_KERN(
  limiter_z_3x_ser_p1_kernel, 3, 2, pkpm_limiter_inl::euler_pkpm_limiter_z_3x_ser_p1
)

#define GKYL_PKPM_LIMITER_LAUNCH(KERN)                                                           \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                       \
    up->on_dev, *conf_range, prim->on_dev, vlasov_pkpm_moms->on_dev, p_ij->on_dev, fluid->on_dev \
  )

// Host-side fast dispatch. Returns false (having launched nothing) when the
// basis/order is not one of the specializations below, so the caller can use
// the generic RDC kernel (1x p3, 2x tensor p2, ...).
extern "C" bool
gkyl_dg_calc_pkpm_vars_limiter_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *prim, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *p_ij, struct gkyl_array *fluid
)
{
  // Empty (or not-yet-decomposed) ranges have no work: never launch.
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (!up || !up->use_fast_limiter_cu || conf_range->ndim != up->cdim || !prim ||
      !vlasov_pkpm_moms || !p_ij || !fluid) {
    return false;
  }
  const int nthreads = PKPM_VARS_FAST_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return true;
  }

  int cdim = up->cdim;
  int poly_order = up->poly_order;

  // Serendipity and tensor p=1 select the same generated limiter kernels, as
  // do tensor and serendipity p=2 in 1x (see the private kernel tables).
  if (cdim == 1) {
    if (poly_order == 1) {
      GKYL_PKPM_LIMITER_LAUNCH(limiter_x_1x_ser_p1_kernel);
      return true;
    } else if (poly_order == 2) {
      GKYL_PKPM_LIMITER_LAUNCH(limiter_x_1x_ser_p2_kernel);
      return true;
    }
  } else if (cdim == 2) {
    if (poly_order == 1) {
      GKYL_PKPM_LIMITER_LAUNCH(limiter_x_2x_ser_p1_kernel);
      GKYL_PKPM_LIMITER_LAUNCH(limiter_y_2x_ser_p1_kernel);
      return true;
    }
  } else if (cdim == 3) {
    if (poly_order == 1) {
      GKYL_PKPM_LIMITER_LAUNCH(limiter_x_3x_ser_p1_kernel);
      GKYL_PKPM_LIMITER_LAUNCH(limiter_y_3x_ser_p1_kernel);
      GKYL_PKPM_LIMITER_LAUNCH(limiter_z_3x_ser_p1_kernel);
      return true;
    }
  }
  return false;
}

// ===========================================================================
// Direct-dispatch fast paths for the remaining dg_calc_pkpm_vars kernels:
// pressure, p_force/accel, penalization, io, set/copy and u_set/u_copy for
// 1x/2x/3x serendipity p=1. Same construction as the limiter above.
// ===========================================================================

namespace k2_pkpm_vars_pressure_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_pressure_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_pressure_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_pressure_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_pressure_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_pressure_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_p_force_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_p_force_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_p_force_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_p_force_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_p_force_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_p_force_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_x_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_x_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_x_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_x_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_y_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_y_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_x_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_x_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_y_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_y_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_accel_z_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_accel_z_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_x_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_x_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_x_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_x_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_y_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_y_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_x_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_x_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_y_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_y_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_penalization_z_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_penalization_z_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_io_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_io_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_io_1x_ser_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_io_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_io_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_io_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_io_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_io_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_set_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_set_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_set_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_set_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_set_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_set_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_copy_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_copy_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_copy_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_copy_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_copy_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_copy_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_set_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_set_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_set_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_set_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_set_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_set_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_copy_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_copy_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_copy_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_copy_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_u_copy_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_u_copy_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_int_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_integrated_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_int_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_integrated_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_int_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/pkpm_vars_integrated_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_source_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_source_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_source_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_source_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k2_pkpm_vars_source_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_source_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}

#undef binop_mul_1d_ser_p1
#undef op_count_binop_mul_1d_ser_p1
#undef binop_mul_1d_ser_p2
#undef op_count_binop_mul_1d_ser_p2
#undef binop_mul_2d_ser_p1
#undef op_count_binop_mul_2d_ser_p1
#undef binop_mul_3d_ser_p1
#undef op_count_binop_mul_3d_ser_p1

namespace
{

template <int ND>
__device__ __forceinline__ void
pkv_decode(const struct gkyl_range *r, unsigned long loc, int *idx)
{
  long n = (long)loc;
#pragma unroll
  for (int i = 1; i <= ND; ++i) {
    long q = n / r->iac[i];
    n = n % r->iac[i];
    idx[i - 1] = (int)(q + r->lower[i - 1]);
  }
}

template <int ND>
__device__ __forceinline__ long
pkv_ridx(const struct gkyl_range *r, const int *idx)
{
  long lin = r->ac[0];
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    lin += r->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

template <int ND>
__device__ __forceinline__ void
pkv_pressure(const double *bvar, const double *moms, double *pij)
{
  if constexpr (ND == 1) {
    k2_pkpm_vars_pressure_1x_ser_p1::pkpm_vars_pressure_1x_ser_p1(bvar, moms, pij);
  } else if constexpr (ND == 2) {
    k2_pkpm_vars_pressure_2x_ser_p1::pkpm_vars_pressure_2x_ser_p1(bvar, moms, pij);
  } else {
    k2_pkpm_vars_pressure_3x_ser_p1::pkpm_vars_pressure_3x_ser_p1(bvar, moms, pij);
  }
}

template <int ND, int ORDER>
__device__ __forceinline__ void
pkv_io(
  const double *moms, const double *euler, const double *pij, const double *prim,
  const double *accel, double *fluid_io, double *vars_io
)
{
  if constexpr (ND == 1 && ORDER == 1) {
    k2_pkpm_vars_io_1x_ser_p1::pkpm_vars_io_1x_ser_p1(
      moms, euler, pij, prim, accel, fluid_io, vars_io
    );
  } else if constexpr (ND == 1 && ORDER == 2) {
    k2_pkpm_vars_io_1x_ser_p2::pkpm_vars_io_1x_ser_p2(
      moms, euler, pij, prim, accel, fluid_io, vars_io
    );
  } else if constexpr (ND == 2) {
    k2_pkpm_vars_io_2x_ser_p1::pkpm_vars_io_2x_ser_p1(
      moms, euler, pij, prim, accel, fluid_io, vars_io
    );
  } else {
    k2_pkpm_vars_io_3x_ser_p1::pkpm_vars_io_3x_ser_p1(
      moms, euler, pij, prim, accel, fluid_io, vars_io
    );
  }
}

template <int ND, int OP>
__global__ static void
pkv_vol_ker(
  struct gkyl_range cr, const struct gkyl_array *a, const struct gkyl_array *b,
  const struct gkyl_array *c, const struct gkyl_array *d, const struct gkyl_array *e,
  struct gkyl_array *o0, struct gkyl_array *o1
)
{
  int idx[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)cr.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    pkv_decode<ND>(&cr, linc1, idx);
    long loc = pkv_ridx<ND>(&cr, idx);
    if constexpr (OP == 0) {
      pkv_pressure<ND>(
        (const double *)gkyl_array_cfetch(a, loc), (const double *)gkyl_array_cfetch(b, loc),
        (double *)gkyl_array_fetch(o0, loc)
      );
    } else if constexpr (OP == 1) {
      pkv_io<ND, 1>(
        (const double *)gkyl_array_cfetch(a, loc), (const double *)gkyl_array_cfetch(b, loc),
        (const double *)gkyl_array_cfetch(c, loc), (const double *)gkyl_array_cfetch(d, loc),
        (const double *)gkyl_array_cfetch(e, loc), (double *)gkyl_array_fetch(o0, loc),
        (double *)gkyl_array_fetch(o1, loc)
      );
    } else if constexpr (OP == 4) {
      pkv_io<ND, 2>(
        (const double *)gkyl_array_cfetch(a, loc), (const double *)gkyl_array_cfetch(b, loc),
        (const double *)gkyl_array_cfetch(c, loc), (const double *)gkyl_array_cfetch(d, loc),
        (const double *)gkyl_array_cfetch(e, loc), (double *)gkyl_array_fetch(o0, loc),
        (double *)gkyl_array_fetch(o1, loc)
      );
    } else if constexpr (OP == 2) {
      const double *moms = (const double *)gkyl_array_cfetch(a, loc);
      const double *euler = (const double *)gkyl_array_cfetch(b, loc);
      const double *prim = (const double *)gkyl_array_cfetch(c, loc);
      double *iv = (double *)gkyl_array_fetch(o0, loc);
      if constexpr (ND == 1) {
        k2_pkpm_vars_int_1x_ser_p1::pkpm_vars_integrated_1x_ser_p1(moms, euler, prim, iv);
      } else if constexpr (ND == 2) {
        k2_pkpm_vars_int_2x_ser_p1::pkpm_vars_integrated_2x_ser_p1(moms, euler, prim, iv);
      } else {
        k2_pkpm_vars_int_3x_ser_p1::pkpm_vars_integrated_3x_ser_p1(moms, euler, prim, iv);
      }
    } else {
      const double *qmem = (const double *)gkyl_array_cfetch(a, loc);
      const double *moms = (const double *)gkyl_array_cfetch(b, loc);
      const double *euler = (const double *)gkyl_array_cfetch(c, loc);
      double *rhs = (double *)gkyl_array_fetch(o0, loc);
      if constexpr (ND == 1) {
        k2_pkpm_vars_source_1x_ser_p1::euler_pkpm_source_1x_ser_p1(qmem, moms, euler, rhs);
      } else if constexpr (ND == 2) {
        k2_pkpm_vars_source_2x_ser_p1::euler_pkpm_source_2x_ser_p1(qmem, moms, euler, rhs);
      } else {
        k2_pkpm_vars_source_3x_ser_p1::euler_pkpm_source_3x_ser_p1(qmem, moms, euler, rhs);
      }
    }
  }
}

template <int ND, int OP>
__global__ static void
pkv_nmat_ker(
  struct gkyl_dg_calc_pkpm_vars *upd, struct gkyl_range cr, struct gkyl_nmat *As,
  struct gkyl_nmat *xs, const struct gkyl_array *moms, const struct gkyl_array *euler,
  const struct gkyl_array *pij, const struct gkyl_array *divppar, struct gkyl_array *cell_avg,
  struct gkyl_array *prim, struct gkyl_array *prim_surf
)
{
  int idx[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)cr.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    pkv_decode<ND>(&cr, linc1, idx);
    long loc = pkv_ridx<ND>(&cr, idx);
    if constexpr (OP == 0) {
      size_t count = (size_t)linc1 * (size_t)upd->Ncomp;
      struct gkyl_nmat As_cell = *As;
      As_cell.data = As->data + count * (size_t)As->nr * (size_t)As->nc;
      struct gkyl_nmat xs_cell = *xs;
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;
      const double *m = (const double *)gkyl_array_cfetch(moms, loc);
      const double *u = (const double *)gkyl_array_cfetch(euler, loc);
      const double *p = (const double *)gkyl_array_cfetch(pij, loc);
      const double *dv = (const double *)gkyl_array_cfetch(divppar, loc);
      int *ca = (int *)gkyl_array_fetch(cell_avg, loc);
      if constexpr (ND == 1) {
        ca[0] =
          k2_pkpm_vars_set_1x_ser_p1::pkpm_vars_set_1x_ser_p1(0, &As_cell, &xs_cell, m, u, p, dv);
      } else if constexpr (ND == 2) {
        ca[0] =
          k2_pkpm_vars_set_2x_ser_p1::pkpm_vars_set_2x_ser_p1(0, &As_cell, &xs_cell, m, u, p, dv);
      } else {
        ca[0] =
          k2_pkpm_vars_set_3x_ser_p1::pkpm_vars_set_3x_ser_p1(0, &As_cell, &xs_cell, m, u, p, dv);
      }
    } else if constexpr (OP == 1) {
      size_t count = (size_t)linc1 * (size_t)upd->Ncomp;
      struct gkyl_nmat xs_cell = *xs;
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;
      if constexpr (ND == 1) {
        k2_pkpm_vars_copy_1x_ser_p1::pkpm_vars_copy_1x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc),
          (double *)gkyl_array_fetch(prim_surf, loc)
        );
      } else if constexpr (ND == 2) {
        k2_pkpm_vars_copy_2x_ser_p1::pkpm_vars_copy_2x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc),
          (double *)gkyl_array_fetch(prim_surf, loc)
        );
      } else {
        k2_pkpm_vars_copy_3x_ser_p1::pkpm_vars_copy_3x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc),
          (double *)gkyl_array_fetch(prim_surf, loc)
        );
      }
    } else if constexpr (OP == 2) {
      size_t count = (size_t)linc1 * 3u;
      struct gkyl_nmat As_cell = *As;
      As_cell.data = As->data + count * (size_t)As->nr * (size_t)As->nc;
      struct gkyl_nmat xs_cell = *xs;
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;
      const double *m = (const double *)gkyl_array_cfetch(moms, loc);
      const double *u = (const double *)gkyl_array_cfetch(euler, loc);
      int *ca = (int *)gkyl_array_fetch(cell_avg, loc);
      if constexpr (ND == 1) {
        ca[0] =
          k2_pkpm_vars_u_set_1x_ser_p1::pkpm_vars_u_set_1x_ser_p1(0, &As_cell, &xs_cell, m, u);
      } else if constexpr (ND == 2) {
        ca[0] =
          k2_pkpm_vars_u_set_2x_ser_p1::pkpm_vars_u_set_2x_ser_p1(0, &As_cell, &xs_cell, m, u);
      } else {
        ca[0] =
          k2_pkpm_vars_u_set_3x_ser_p1::pkpm_vars_u_set_3x_ser_p1(0, &As_cell, &xs_cell, m, u);
      }
    } else {
      size_t count = (size_t)linc1 * 3u;
      struct gkyl_nmat xs_cell = *xs;
      xs_cell.data = xs->data + count * (size_t)xs->nr * (size_t)xs->nc;
      if constexpr (ND == 1) {
        k2_pkpm_vars_u_copy_1x_ser_p1::pkpm_vars_u_copy_1x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc)
        );
      } else if constexpr (ND == 2) {
        k2_pkpm_vars_u_copy_2x_ser_p1::pkpm_vars_u_copy_2x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc)
        );
      } else {
        k2_pkpm_vars_u_copy_3x_ser_p1::pkpm_vars_u_copy_3x_ser_p1(
          0, &xs_cell, (double *)gkyl_array_fetch(prim, loc)
        );
      }
    }
  }
}

template <int ND>
__device__ __forceinline__ void
pkv_accel_dir(
  int dir, const double *dxv, const double *psl, const double *psc, const double *psr,
  const double *prim, const double *bvar, const double *nu, double *accel
)
{
  if constexpr (ND == 1) {
    k2_pkpm_vars_accel_x_1x_ser_p1::pkpm_vars_accel_x_1x_ser_p1(
      dxv, psl, psc, psr, prim, bvar, nu, accel
    );
  } else if constexpr (ND == 2) {
    if (dir == 0) {
      k2_pkpm_vars_accel_x_2x_ser_p1::pkpm_vars_accel_x_2x_ser_p1(
        dxv, psl, psc, psr, prim, bvar, nu, accel
      );
    } else {
      k2_pkpm_vars_accel_y_2x_ser_p1::pkpm_vars_accel_y_2x_ser_p1(
        dxv, psl, psc, psr, prim, bvar, nu, accel
      );
    }
  } else {
    if (dir == 0) {
      k2_pkpm_vars_accel_x_3x_ser_p1::pkpm_vars_accel_x_3x_ser_p1(
        dxv, psl, psc, psr, prim, bvar, nu, accel
      );
    } else if (dir == 1) {
      k2_pkpm_vars_accel_y_3x_ser_p1::pkpm_vars_accel_y_3x_ser_p1(
        dxv, psl, psc, psr, prim, bvar, nu, accel
      );
    } else {
      k2_pkpm_vars_accel_z_3x_ser_p1::pkpm_vars_accel_z_3x_ser_p1(
        dxv, psl, psc, psr, prim, bvar, nu, accel
      );
    }
  }
}

template <int ND>
__global__ static void
pkv_accel_ker(
  struct gkyl_dg_calc_pkpm_vars *upd, struct gkyl_range cr, const struct gkyl_array *prim_surf,
  const struct gkyl_array *prim, const struct gkyl_array *bvar, const struct gkyl_array *div_b,
  const struct gkyl_array *nu, struct gkyl_array *accel
)
{
  int idxc[ND], idxl[ND], idxr[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)cr.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    pkv_decode<ND>(&cr, linc1, idxc);
    long linc = pkv_ridx<ND>(&cr, idxc);
    const double *psc = (const double *)gkyl_array_cfetch(prim_surf, linc);
    const double *primc = (const double *)gkyl_array_cfetch(prim, linc);
    const double *bvarc = (const double *)gkyl_array_cfetch(bvar, linc);
    const double *divbc = (const double *)gkyl_array_cfetch(div_b, linc);
    const double *nuc = (const double *)gkyl_array_cfetch(nu, linc);
    double *out = (double *)gkyl_array_fetch(accel, linc);
    if constexpr (ND == 1) {
      k2_pkpm_vars_p_force_1x_ser_p1::pkpm_vars_p_force_1x_ser_p1(primc, divbc, out);
    } else if constexpr (ND == 2) {
      k2_pkpm_vars_p_force_2x_ser_p1::pkpm_vars_p_force_2x_ser_p1(primc, divbc, out);
    } else {
      k2_pkpm_vars_p_force_3x_ser_p1::pkpm_vars_p_force_3x_ser_p1(primc, divbc, out);
    }
    for (int d = 0; d < ND; ++d) {
      for (int e = 0; e < ND; ++e) {
        idxl[e] = idxc[e];
        idxr[e] = idxc[e];
      }
      idxl[d] -= 1;
      idxr[d] += 1;
      long linl = pkv_ridx<ND>(&cr, idxl);
      long linr = pkv_ridx<ND>(&cr, idxr);
      const double *psl = (const double *)gkyl_array_cfetch(prim_surf, linl);
      const double *psr = (const double *)gkyl_array_cfetch(prim_surf, linr);
      pkv_accel_dir<ND>(d, upd->conf_grid.dx, psl, psc, psr, primc, bvarc, nuc, out);
    }
  }
}

template <int ND>
__device__ __forceinline__ void
pkv_pen_dir(
  int dir, double tol, bool force_lax, const struct gkyl_wv_eqn *wv,
  const struct gkyl_wave_cell_geom *geom, const double *ml, const double *mc, const double *pl,
  const double *pc, const double *prl, const double *prc, const double *el, const double *ec,
  double *lax, double *pen
)
{
  if constexpr (ND == 1) {
    k2_pkpm_vars_penalization_x_1x_ser_p1::pkpm_vars_penalization_x_1x_ser_p1(
      tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
    );
  } else if constexpr (ND == 2) {
    if (dir == 0) {
      k2_pkpm_vars_penalization_x_2x_ser_p1::pkpm_vars_penalization_x_2x_ser_p1(
        tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
      );
    } else {
      k2_pkpm_vars_penalization_y_2x_ser_p1::pkpm_vars_penalization_y_2x_ser_p1(
        tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
      );
    }
  } else {
    if (dir == 0) {
      k2_pkpm_vars_penalization_x_3x_ser_p1::pkpm_vars_penalization_x_3x_ser_p1(
        tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
      );
    } else if (dir == 1) {
      k2_pkpm_vars_penalization_y_3x_ser_p1::pkpm_vars_penalization_y_3x_ser_p1(
        tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
      );
    } else {
      k2_pkpm_vars_penalization_z_3x_ser_p1::pkpm_vars_penalization_z_3x_ser_p1(
        tol, force_lax, wv, geom, ml, mc, pl, pc, prl, prc, el, ec, lax, pen
      );
    }
  }
}

template <int ND>
__global__ static void
pkv_pen_ker(
  struct gkyl_dg_calc_pkpm_vars *upd, struct gkyl_range cr, struct gkyl_range crext,
  const struct gkyl_array *moms, const struct gkyl_array *pij, const struct gkyl_array *prim,
  const struct gkyl_array *euler, struct gkyl_array *lax, struct gkyl_array *pen,
  const struct gkyl_wv_eqn *wv, const struct gkyl_wave_geom *geom, double tol, bool force_lax
)
{
  int idxc[ND], idxl[ND], idxr[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)cr.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    pkv_decode<ND>(&cr, linc1, idxc);
    const struct gkyl_wave_cell_geom *gc = gkyl_wave_geom_get(geom, idxc);
    long linc = pkv_ridx<ND>(&cr, idxc);
    const double *mc = (const double *)gkyl_array_cfetch(moms, linc);
    const double *pc = (const double *)gkyl_array_cfetch(pij, linc);
    const double *prc = (const double *)gkyl_array_cfetch(prim, linc);
    const double *ec = (const double *)gkyl_array_cfetch(euler, linc);
    double *laxc = (double *)gkyl_array_fetch(lax, linc);
    double *penc = (double *)gkyl_array_fetch(pen, linc);
    for (int d = 0; d < ND; ++d) {
      for (int e = 0; e < ND; ++e) {
        idxl[e] = idxc[e];
      }
      idxl[d] -= 1;
      long linl = pkv_ridx<ND>(&cr, idxl);
      const double *ml = (const double *)gkyl_array_cfetch(moms, linl);
      const double *pl = (const double *)gkyl_array_cfetch(pij, linl);
      const double *prl = (const double *)gkyl_array_cfetch(prim, linl);
      const double *el = (const double *)gkyl_array_cfetch(euler, linl);
      pkv_pen_dir<ND>(d, tol, force_lax, wv, gc, ml, mc, pl, pc, prl, prc, el, ec, laxc, penc);
      if (idxc[d] == cr.upper[d]) {
        for (int e = 0; e < ND; ++e) {
          idxr[e] = idxc[e];
        }
        idxr[d] += 1;
        long linr = pkv_ridx<ND>(&crext, idxr);
        const struct gkyl_wave_cell_geom *gr = gkyl_wave_geom_get(geom, idxr);
        const double *mr = (const double *)gkyl_array_cfetch(moms, linr);
        const double *pr = (const double *)gkyl_array_cfetch(pij, linr);
        const double *prr = (const double *)gkyl_array_cfetch(prim, linr);
        const double *er = (const double *)gkyl_array_cfetch(euler, linr);
        double *laxr = (double *)gkyl_array_fetch(lax, linr);
        double *penr = (double *)gkyl_array_fetch(pen, linr);
        pkv_pen_dir<ND>(d, tol, force_lax, wv, gr, mc, mr, pc, pr, prc, prr, ec, er, laxr, penr);
      }
    }
  }
}

template <int ND, int OP>
void
pkv_vol_launch(
  const struct gkyl_range *cr, const struct gkyl_array *a, const struct gkyl_array *b,
  const struct gkyl_array *c, const struct gkyl_array *d, const struct gkyl_array *e,
  struct gkyl_array *o0, struct gkyl_array *o1
)
{
  if (!cr || cr->volume <= 0) {
    return;
  }
  int nb = gkyl_cu_nblocks_capped(cr->volume, PKPM_VARS_FAST_THREADS, 65535);
  if (nb <= 0) {
    return;
  }
  pkv_vol_ker<ND, OP><<<nb, PKPM_VARS_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    *cr, a ? a->on_dev : nullptr, b ? b->on_dev : nullptr, c ? c->on_dev : nullptr,
    d ? d->on_dev : nullptr, e ? e->on_dev : nullptr, o0 ? o0->on_dev : nullptr,
    o1 ? o1->on_dev : nullptr
  );
}

template <int ND, int OP>
void
pkv_nmat_launch(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *cr, struct gkyl_nmat *As,
  struct gkyl_nmat *xs, const struct gkyl_array *moms, const struct gkyl_array *euler,
  const struct gkyl_array *pij, const struct gkyl_array *divppar, struct gkyl_array *cell_avg,
  struct gkyl_array *prim, struct gkyl_array *prim_surf
)
{
  if (!cr || cr->volume <= 0) {
    return;
  }
  int nb = gkyl_cu_nblocks_capped(cr->volume, PKPM_VARS_FAST_THREADS, 65535);
  if (nb <= 0) {
    return;
  }
  pkv_nmat_ker<ND, OP><<<nb, PKPM_VARS_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *cr, As, xs, moms ? moms->on_dev : nullptr, euler ? euler->on_dev : nullptr,
    pij ? pij->on_dev : nullptr, divppar ? divppar->on_dev : nullptr,
    cell_avg ? cell_avg->on_dev : nullptr, prim ? prim->on_dev : nullptr,
    prim_surf ? prim_surf->on_dev : nullptr
  );
}

bool
pkv_fast_ok(const struct gkyl_dg_calc_pkpm_vars *up)
{
  return up != nullptr && up->use_fast_vars_cu && up->b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
         up->poly_order == 1 && up->cdim >= 1 && up->cdim <= 3;
}

bool
pkpm_io_fast_ok(const struct gkyl_dg_calc_pkpm_vars *up)
{
  // The tensor io tables select the same generated serendipity kernels for
  // 1x p1/p2 and 2x/3x p1 (only 2x tensor p2 has its own kernel).
  return up != nullptr &&
         (up->b_type == GKYL_BASIS_MODAL_SERENDIPITY || up->b_type == GKYL_BASIS_MODAL_TENSOR) &&
         ((up->poly_order == 1 && up->cdim >= 1 && up->cdim <= 3) ||
          (up->poly_order == 2 && up->cdim == 1));
}

} // namespace

extern "C" bool
gkyl_dg_calc_pkpm_vars_pressure_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *vlasov_pkpm_moms, struct gkyl_array *p_ij
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !bvar || !vlasov_pkpm_moms || !p_ij) {
    return false;
  }
  if (up->cdim == 1) {
    pkv_vol_launch<1, 0>(
      conf_range, bvar, vlasov_pkpm_moms, nullptr, nullptr, nullptr, p_ij, nullptr
    );
  } else if (up->cdim == 2) {
    pkv_vol_launch<2, 0>(
      conf_range, bvar, vlasov_pkpm_moms, nullptr, nullptr, nullptr, p_ij, nullptr
    );
  } else {
    pkv_vol_launch<3, 0>(
      conf_range, bvar, vlasov_pkpm_moms, nullptr, nullptr, nullptr, p_ij, nullptr
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_io_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *p_ij, const struct gkyl_array *prim, const struct gkyl_array *pkpm_accel,
  struct gkyl_array *fluid_io, struct gkyl_array *pkpm_vars_io
)
{
  if (!pkpm_io_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !vlasov_pkpm_moms || !euler_pkpm || !p_ij || !prim ||
      !pkpm_accel || !fluid_io || !pkpm_vars_io) {
    return false;
  }
  if (up->poly_order == 2) {
    pkv_vol_launch<1, 4>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, prim, pkpm_accel, fluid_io, pkpm_vars_io
    );
  } else if (up->cdim == 1) {
    pkv_vol_launch<1, 1>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, prim, pkpm_accel, fluid_io, pkpm_vars_io
    );
  } else if (up->cdim == 2) {
    pkv_vol_launch<2, 1>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, prim, pkpm_accel, fluid_io, pkpm_vars_io
    );
  } else {
    pkv_vol_launch<3, 1>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, prim, pkpm_accel, fluid_io, pkpm_vars_io
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_set_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *p_ij, const struct gkyl_array *pkpm_div_ppar,
  struct gkyl_array *cell_avg_prim
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  // The 2x/3x set kernels spill at ptxas -O3; those configurations keep the
  // stock path (the production PKPM stack target is 1x, where the direct
  // kernels are flat).
  if (up->cdim != 1) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !up->As || !up->xs || !vlasov_pkpm_moms || !euler_pkpm ||
      !p_ij || !pkpm_div_ppar || !cell_avg_prim) {
    return false;
  }
  pkv_nmat_launch<1, 0>(
    up, conf_range, up->As->on_dev, up->xs->on_dev, vlasov_pkpm_moms, euler_pkpm, p_ij,
    pkpm_div_ppar, cell_avg_prim, nullptr, nullptr
  );
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_copy_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *prim,
  struct gkyl_array *prim_surf
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !up->xs || !prim || !prim_surf) {
    return false;
  }
  if (up->cdim == 1) {
    pkv_nmat_launch<1, 1>(
      up, conf_range, nullptr, up->xs->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr, prim,
      prim_surf
    );
  } else if (up->cdim == 2) {
    pkv_nmat_launch<2, 1>(
      up, conf_range, nullptr, up->xs->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr, prim,
      prim_surf
    );
  } else {
    pkv_nmat_launch<3, 1>(
      up, conf_range, nullptr, up->xs->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr, prim,
      prim_surf
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_u_set_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  struct gkyl_array *cell_avg_prim
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (up->cdim != 1) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !up->As_u || !up->xs_u || !vlasov_pkpm_moms || !euler_pkpm ||
      !cell_avg_prim) {
    return false;
  }
  pkv_nmat_launch<1, 2>(
    up, conf_range, up->As_u->on_dev, up->xs_u->on_dev, vlasov_pkpm_moms, euler_pkpm, nullptr,
    nullptr, cell_avg_prim, nullptr, nullptr
  );
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_u_copy_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *pkpm_u
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !up->xs_u || !pkpm_u) {
    return false;
  }
  if (up->cdim == 1) {
    pkv_nmat_launch<1, 3>(
      up, conf_range, nullptr, up->xs_u->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr,
      pkpm_u, nullptr
    );
  } else if (up->cdim == 2) {
    pkv_nmat_launch<2, 3>(
      up, conf_range, nullptr, up->xs_u->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr,
      pkpm_u, nullptr
    );
  } else {
    pkv_nmat_launch<3, 3>(
      up, conf_range, nullptr, up->xs_u->on_dev, nullptr, nullptr, nullptr, nullptr, nullptr,
      pkpm_u, nullptr
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_accel_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *prim_surf, const struct gkyl_array *prim, const struct gkyl_array *bvar,
  const struct gkyl_array *div_b, const struct gkyl_array *nu, struct gkyl_array *pkpm_accel
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (up->cdim != 1 || conf_range->ndim != up->cdim || !prim_surf || !prim || !bvar || !div_b ||
      !nu || !pkpm_accel) {
    return false;
  }
  int nb = gkyl_cu_nblocks_capped(conf_range->volume, PKPM_VARS_FAST_THREADS, 65535);
  if (nb <= 0) {
    return true;
  }
  pkv_accel_ker<1><<<nb, PKPM_VARS_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, prim_surf->on_dev, prim->on_dev, bvar->on_dev, div_b->on_dev,
    nu->on_dev, pkpm_accel->on_dev
  );
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_penalization_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *p_ij, const struct gkyl_array *prim, const struct gkyl_array *euler_pkpm,
  struct gkyl_array *pkpm_lax, struct gkyl_array *pkpm_penalization
)
{
  if (!conf_range || conf_range->volume <= 0 || !conf_range_ext || conf_range_ext->volume <= 0) {
    return true;
  }
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (up->cdim != 1 || conf_range->ndim != up->cdim || conf_range_ext->ndim != up->cdim ||
      !up->wv_eqn || !up->geom || !vlasov_pkpm_moms || !p_ij || !prim || !euler_pkpm || !pkpm_lax ||
      !pkpm_penalization) {
    return false;
  }
  int nb = gkyl_cu_nblocks_capped(conf_range->volume, PKPM_VARS_FAST_THREADS, 65535);
  if (nb <= 0) {
    return true;
  }
  pkv_pen_ker<1><<<nb, PKPM_VARS_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, *conf_range_ext, vlasov_pkpm_moms->on_dev, p_ij->on_dev, prim->on_dev,
    euler_pkpm->on_dev, pkpm_lax->on_dev, pkpm_penalization->on_dev, up->wv_eqn->on_dev,
    up->geom->on_dev, up->tol, up->force_lax
  );
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_integrated_vars_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *prim, struct gkyl_array *int_pkpm_vars
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !vlasov_pkpm_moms || !euler_pkpm || !prim || !int_pkpm_vars) {
    return false;
  }
  if (up->cdim == 1) {
    pkv_vol_launch<1, 2>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, prim, nullptr, nullptr, int_pkpm_vars, nullptr
    );
  } else if (up->cdim == 2) {
    pkv_vol_launch<2, 2>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, prim, nullptr, nullptr, int_pkpm_vars, nullptr
    );
  } else {
    pkv_vol_launch<3, 2>(
      conf_range, vlasov_pkpm_moms, euler_pkpm, prim, nullptr, nullptr, int_pkpm_vars, nullptr
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_source_fast_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, struct gkyl_array *rhs
)
{
  if (!pkv_fast_ok(up)) {
    return false;
  }
  if (!conf_range || conf_range->volume <= 0) {
    return true;
  }
  if (conf_range->ndim != up->cdim || !qmem || !vlasov_pkpm_moms || !euler_pkpm || !rhs) {
    return false;
  }
  if (up->cdim == 1) {
    pkv_vol_launch<1, 3>(
      conf_range, qmem, vlasov_pkpm_moms, euler_pkpm, nullptr, nullptr, rhs, nullptr
    );
  } else if (up->cdim == 2) {
    pkv_vol_launch<2, 3>(
      conf_range, qmem, vlasov_pkpm_moms, euler_pkpm, nullptr, nullptr, rhs, nullptr
    );
  } else {
    pkv_vol_launch<3, 3>(
      conf_range, qmem, vlasov_pkpm_moms, euler_pkpm, nullptr, nullptr, rhs, nullptr
    );
  }
  return true;
}

// Activation predicates for the limiter and io direct-dispatch fast paths.
extern "C" bool
gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  return (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR) &&
         ((cdim == 1 && (poly_order == 1 || poly_order == 2)) ||
          ((cdim == 2 || cdim == 3) && poly_order == 1));
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_io_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  return (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR) &&
         ((poly_order == 1 && cdim >= 1 && cdim <= 3) || (poly_order == 2 && cdim == 1));
}
