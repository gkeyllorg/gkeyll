/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for the fluid-EM coupling implicit
// source solve (gkyl_dg_calc_fluid_em_coupling).
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in
// vlasov/Makefile-vlasov). The stock implementation reaches the generated
// set/copy kernels through up->fluid_em_coupling_set(...) and
// up->fluid_em_coupling_copy(...), indirect device calls that reserve a stack
// frame per thread (STACK=11592 B on sm_80 for the set kernels).
//
// Here the generated bodies for the supported bases are inlined whole, one
// __global__ per (basis, operation, NUM_SPECIES), and the host wrapper picks
// the entry point. NUM_SPECIES is a literal in every inlined body, so the
// `for (int s = 0; s < num_species; ++s)` loops unroll and the small
// per-species arrays stay in registers (STACK:0 LOCAL:0 on sm_80 and sm_120).
//
// Everything else (p=3, tensor bases, num_fluids > 2) stays on the generic
// device path, selected when gkyl_dg_calc_fluid_em_coupling_fast_cu() returns
// false.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// The private header's kernel tables hold __device__ function pointers to
// kernels that live in other TUs; with -rdc=false those extern symbols cannot
// be resolved (and this TU dispatches on the host instead). Build the tables
// as ordinary host data, which the compiler drops as unused.
#define GKYL_DG_CALC_FLUID_EM_COUPLING_NO_KERN_TABLES
extern "C" {
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
}

namespace fluid_em_coupling_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

// The generated kernels size their per-species work arrays by
// GKYL_MAX_SPECIES; the specialized bodies only loop to NUM_SPECIES <= 2
// (and 3x p1 is specialized for single-species only; multi-species 3x p1
// stays on the stock path via gkyl_dg_calc_fluid_em_coupling_has_fast_cu).
#pragma push_macro("GKYL_MAX_SPECIES")
#undef GKYL_MAX_SPECIES
#define GKYL_MAX_SPECIES 2

// Small constant-trip loops in the generated bodies may be unrolled freely.
#define for(...) _Pragma("unroll") for (__VA_ARGS__)
#include "../../vlasov/ker/euler/fluid_em_coupling_set_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_set_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_set_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_copy_1x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_copy_1x_ser_p2.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_copy_2x_ser_p1.c"
#include "../../vlasov/ker/euler/fluid_em_coupling_copy_3x_ser_p1.c"
#undef for

namespace em_set3x_single
{
#include "../../vlasov/ker/euler/fluid_em_coupling_set_3x_ser_p1.c"
} // namespace em_set3x_single

#pragma pop_macro("GKYL_MAX_SPECIES")

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace fluid_em_coupling_fast

namespace
{

template <int DIM>
__device__ __forceinline__ void
fluid_em_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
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
fluid_em_range_idx(const struct gkyl_range *range, const int *idx)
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

// One __global__ per (basis, operation, NUM_FLUIDS).
#define FLUID_EM_FAST_SET_KERN(KERN, CDIM, NS, FN)                                                \
  __global__ static void KERN(                                                                    \
    struct gkyl_dg_calc_fluid_em_coupling *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,        \
    struct gkyl_range conf_range, double dt, const struct gkyl_array *app_accel_0,                \
    const struct gkyl_array *app_accel_1, const struct gkyl_array *ext_em,                        \
    const struct gkyl_array *app_current, struct gkyl_array *fluid_0, struct gkyl_array *fluid_1, \
    struct gkyl_array *em                                                                         \
  )                                                                                               \
  {                                                                                               \
    int idx[GKYL_MAX_DIM];                                                                        \
    const double *app_accels[GKYL_MAX_SPECIES] = {0};                                             \
    double *fluids[GKYL_MAX_SPECIES] = {0};                                                       \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      /* linc1=0 maps to idx={1,1,...}: conf_range is a sub-range */                              \
      fluid_em_inv_idx<CDIM>(&conf_range, linc1, idx);                                            \
      /* loc jumps over ghost cells and maps back to the super-range */                           \
      long loc = fluid_em_range_idx<CDIM>(&conf_range, idx);                                      \
      fluids[0] = (double *)gkyl_array_fetch(fluid_0, loc);                                       \
      app_accels[0] = (const double *)gkyl_array_cfetch(app_accel_0, loc);                        \
      if (NS > 1) {                                                                               \
        fluids[1] = (double *)gkyl_array_fetch(fluid_1, loc);                                     \
        app_accels[1] = (const double *)gkyl_array_cfetch(app_accel_1, loc);                      \
      }                                                                                           \
      const double *ext_em_d = (const double *)gkyl_array_cfetch(ext_em, loc);                    \
      const double *app_current_d = (const double *)gkyl_array_cfetch(app_current, loc);          \
      double *em_d = (double *)gkyl_array_fetch(em, loc);                                         \
      struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)linc1);                            \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)linc1);                            \
      FN(                                                                                         \
        0, NS, up->qbym, up->epsilon0, dt, &As_cell, &xs_cell, app_accels, ext_em_d,              \
        app_current_d, fluids, em_d                                                               \
      );                                                                                          \
    }                                                                                             \
  }

#define FLUID_EM_FAST_COPY_KERN(KERN, CDIM, NS, FN)                                                \
  __global__ static void KERN(                                                                     \
    struct gkyl_dg_calc_fluid_em_coupling *up, struct gkyl_nmat *xs, struct gkyl_range conf_range, \
    struct gkyl_array *fluid_0, struct gkyl_array *fluid_1, struct gkyl_array *em                  \
  )                                                                                                \
  {                                                                                                \
    int idx[GKYL_MAX_DIM];                                                                         \
    double *fluids[GKYL_MAX_SPECIES] = {0};                                                        \
    for (unsigned long linc1 =                                                                     \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;     \
         linc1 < (unsigned long)conf_range.volume;                                                 \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                          \
      fluid_em_inv_idx<CDIM>(&conf_range, linc1, idx);                                             \
      long loc = fluid_em_range_idx<CDIM>(&conf_range, idx);                                       \
      fluids[0] = (double *)gkyl_array_fetch(fluid_0, loc);                                        \
      if (NS > 1) {                                                                                \
        fluids[1] = (double *)gkyl_array_fetch(fluid_1, loc);                                      \
      }                                                                                            \
      double *em_d = (double *)gkyl_array_fetch(em, loc);                                          \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)linc1);                             \
      FN(0, NS, up->qbym, up->epsilon0, &xs_cell, fluids, em_d);                                   \
    }                                                                                              \
  }

#define FLUID_EM_FAST_SET_1X_P1(KERN, NS) \
  FLUID_EM_FAST_SET_KERN(KERN, 1, NS, fluid_em_coupling_fast::fluid_em_coupling_set_1x_ser_p1)
#define FLUID_EM_FAST_SET_1X_P2(KERN, NS) \
  FLUID_EM_FAST_SET_KERN(KERN, 1, NS, fluid_em_coupling_fast::fluid_em_coupling_set_1x_ser_p2)
#define FLUID_EM_FAST_SET_2X_P1(KERN, NS) \
  FLUID_EM_FAST_SET_KERN(KERN, 2, NS, fluid_em_coupling_fast::fluid_em_coupling_set_2x_ser_p1)
#define FLUID_EM_FAST_SET_3X_P1(KERN, NS)                                                 \
  FLUID_EM_FAST_SET_KERN(                                                                 \
    KERN, 3, NS, fluid_em_coupling_fast::em_set3x_single::fluid_em_coupling_set_3x_ser_p1 \
  )
#define FLUID_EM_FAST_COPY_1X_P1(KERN, NS) \
  FLUID_EM_FAST_COPY_KERN(KERN, 1, NS, fluid_em_coupling_fast::fluid_em_coupling_copy_1x_ser_p1)
#define FLUID_EM_FAST_COPY_1X_P2(KERN, NS) \
  FLUID_EM_FAST_COPY_KERN(KERN, 1, NS, fluid_em_coupling_fast::fluid_em_coupling_copy_1x_ser_p2)
#define FLUID_EM_FAST_COPY_2X_P1(KERN, NS) \
  FLUID_EM_FAST_COPY_KERN(KERN, 2, NS, fluid_em_coupling_fast::fluid_em_coupling_copy_2x_ser_p1)
#define FLUID_EM_FAST_COPY_3X_P1(KERN, NS) \
  FLUID_EM_FAST_COPY_KERN(KERN, 3, NS, fluid_em_coupling_fast::fluid_em_coupling_copy_3x_ser_p1)

FLUID_EM_FAST_SET_1X_P1(em_set_1x_p1_nf1_kernel, 1)
FLUID_EM_FAST_SET_1X_P1(em_set_1x_p1_nf2_kernel, 2)
FLUID_EM_FAST_SET_1X_P2(em_set_1x_p2_nf1_kernel, 1)
FLUID_EM_FAST_SET_1X_P2(em_set_1x_p2_nf2_kernel, 2)
FLUID_EM_FAST_SET_2X_P1(em_set_2x_p1_nf1_kernel, 1)
FLUID_EM_FAST_SET_2X_P1(em_set_2x_p1_nf2_kernel, 2)
FLUID_EM_FAST_SET_3X_P1(em_set_3x_p1_nf1_kernel, 1)

FLUID_EM_FAST_COPY_1X_P1(em_copy_1x_p1_nf1_kernel, 1)
FLUID_EM_FAST_COPY_1X_P1(em_copy_1x_p1_nf2_kernel, 2)
FLUID_EM_FAST_COPY_1X_P2(em_copy_1x_p2_nf1_kernel, 1)
FLUID_EM_FAST_COPY_1X_P2(em_copy_1x_p2_nf2_kernel, 2)
FLUID_EM_FAST_COPY_2X_P1(em_copy_2x_p1_nf1_kernel, 1)
FLUID_EM_FAST_COPY_2X_P1(em_copy_2x_p1_nf2_kernel, 2)
FLUID_EM_FAST_COPY_3X_P1(em_copy_3x_p1_nf1_kernel, 1)
FLUID_EM_FAST_COPY_3X_P1(em_copy_3x_p1_nf2_kernel, 2)

#define FLUID_EM_FAST_SET_LAUNCH_NF1(KERN)                                                        \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                        \
    up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, dt, app_accel[0]->on_dev, nullptr, \
    ext_em->on_dev, app_current->on_dev, fluid[0]->on_dev, nullptr, em->on_dev                    \
  )
#define FLUID_EM_FAST_SET_LAUNCH_NF2(KERN)                                                         \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                         \
    up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, dt, app_accel[0]->on_dev,           \
    app_accel[1]->on_dev, ext_em->on_dev, app_current->on_dev, fluid[0]->on_dev, fluid[1]->on_dev, \
    em->on_dev                                                                                     \
  )
#define FLUID_EM_FAST_COPY_LAUNCH_NF1(KERN)                                          \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                           \
    up->on_dev, up->xs->on_dev, up->mem_range, fluid[0]->on_dev, nullptr, em->on_dev \
  )
#define FLUID_EM_FAST_COPY_LAUNCH_NF2(KERN)                                                   \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                    \
    up->on_dev, up->xs->on_dev, up->mem_range, fluid[0]->on_dev, fluid[1]->on_dev, em->on_dev \
  )

extern "C" bool
gkyl_dg_calc_fluid_em_coupling_has_fast_cu(int cdim, int poly_order, int num_fluids)
{
  if (num_fluids != 1 && num_fluids != 2) {
    return false;
  }
  if (cdim == 1) {
    return poly_order == 1 || poly_order == 2;
  }
  if (cdim == 2) {
    return poly_order == 1;
  }
  if (cdim == 3) {
    // The 3x p1 two-fluid set body spills; only the one-fluid one is fast.
    return poly_order == 1 && num_fluids == 1;
  }
  return false;
}

// Returns true when the fast path handled the set half of the solve.
extern "C" bool
gkyl_dg_calc_fluid_em_coupling_set_fast_cu(
  struct gkyl_dg_calc_fluid_em_coupling *up, double dt,
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES], const struct gkyl_array *ext_em,
  const struct gkyl_array *app_current, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  struct gkyl_array *em
)
{
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(up->cdim, up->poly_order, up->num_fluids)) {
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
  int nf = up->num_fluids;

  if (cdim == 1 && poly_order == 1) {
    if (nf == 1) {
      FLUID_EM_FAST_SET_LAUNCH_NF1(em_set_1x_p1_nf1_kernel);
    } else {
      FLUID_EM_FAST_SET_LAUNCH_NF2(em_set_1x_p1_nf2_kernel);
    }
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    if (nf == 1) {
      FLUID_EM_FAST_SET_LAUNCH_NF1(em_set_1x_p2_nf1_kernel);
    } else {
      FLUID_EM_FAST_SET_LAUNCH_NF2(em_set_1x_p2_nf2_kernel);
    }
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    if (nf == 1) {
      FLUID_EM_FAST_SET_LAUNCH_NF1(em_set_2x_p1_nf1_kernel);
    } else {
      FLUID_EM_FAST_SET_LAUNCH_NF2(em_set_2x_p1_nf2_kernel);
    }
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    // Only the one-fluid 3x p1 body fits in registers (STACK:0); the 72x72
    // two-fluid body falls back to the generic path.
    if (nf == 1) {
      FLUID_EM_FAST_SET_LAUNCH_NF1(em_set_3x_p1_nf1_kernel);
      return true;
    }
    return false;
  }
  return false;
}

// Returns true when the fast path handled the copy half of the solve.
extern "C" bool
gkyl_dg_calc_fluid_em_coupling_copy_fast_cu(
  struct gkyl_dg_calc_fluid_em_coupling *up, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  struct gkyl_array *em
)
{
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->b_type != GKYL_BASIS_MODAL_SERENDIPITY && up->b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(up->cdim, up->poly_order, up->num_fluids)) {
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
  int nf = up->num_fluids;

  if (cdim == 1 && poly_order == 1) {
    if (nf == 1) {
      FLUID_EM_FAST_COPY_LAUNCH_NF1(em_copy_1x_p1_nf1_kernel);
    } else {
      FLUID_EM_FAST_COPY_LAUNCH_NF2(em_copy_1x_p1_nf2_kernel);
    }
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    if (nf == 1) {
      FLUID_EM_FAST_COPY_LAUNCH_NF1(em_copy_1x_p2_nf1_kernel);
    } else {
      FLUID_EM_FAST_COPY_LAUNCH_NF2(em_copy_1x_p2_nf2_kernel);
    }
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    if (nf == 1) {
      FLUID_EM_FAST_COPY_LAUNCH_NF1(em_copy_2x_p1_nf1_kernel);
    } else {
      FLUID_EM_FAST_COPY_LAUNCH_NF2(em_copy_2x_p1_nf2_kernel);
    }
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    if (nf == 1) {
      FLUID_EM_FAST_COPY_LAUNCH_NF1(em_copy_3x_p1_nf1_kernel);
    } else {
      FLUID_EM_FAST_COPY_LAUNCH_NF2(em_copy_3x_p1_nf2_kernel);
    }
    return true;
  }
  return false;
}
