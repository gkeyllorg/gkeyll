/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast paths for the canonical-Poisson-bracket fluid variable updater
// (2x): the configuration-space surface alpha and its upper-edge complement, the zonal-component
// subtraction, and the Hasegawa-Mima / Hasegawa-Wakatani / default source terms.
//
// The generic implementation calls the generated kernels through device function pointers
// (up->alpha_surf[], up->alpha_edge_surf[], up->subtract_zonal, up->canonical_pb_fluid_source).
// nvcc reserves a stack frame for every kernel reachable through those pointers, which produced
// large per-thread local stack frames for gkyl_canonical_pb_fluid_vars_source_cu_kernel.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in vlasov/Makefile-vlasov).
// The canonical generated kernels are embedded below inside private namespaces, so every call is
// a direct, inlinable __device__ call: no relocatable device code, no device function pointers,
// no local-memory index arrays. ptxas measures 0 B stack for every fast kernel on sm_80 and
// sm_120.
//
// Supported configuration: 2x serendipity p=1,2 (tensor p=1 shares the serendipity p1 kernels).
// Everything else keeps the generic device path.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_canonical_pb_fluid_vars.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// Keep the host-side kernel-selection tables (initialized device function-pointer arrays) out of
// this -rdc=false TU; every call below goes straight to the canonical kernel.
#define GKYL_DG_CALC_CANONICAL_PB_FLUID_VARS_NO_KERN_TABLES
#include <gkyl_dg_calc_canonical_pb_fluid_vars_priv.h>
}

namespace canpb_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__

namespace asx_p1
{
#include "../ker/canonical_fluid/canonical_pb_alpha_surfx_2x_ser_p1.c"
}

namespace aex_p1
{
#include "../ker/canonical_fluid/canonical_pb_alpha_edge_surfx_2x_ser_p1.c"
}

namespace asy_p1
{
#include "../ker/canonical_fluid/canonical_pb_alpha_surfy_2x_ser_p1.c"
}

namespace aey_p1
{
#include "../ker/canonical_fluid/canonical_pb_alpha_edge_surfy_2x_ser_p1.c"
}

#pragma nv_diag_suppress 20037
namespace sz_p1
{
__device__ void canonical_pb_fluid_subtract_zonal_2x_ser_p1(
  const double *phi_zonal, const double *n_zonal, double *adiabatic_coupling_phi_n
);
#include "../ker/canonical_fluid/canonical_pb_fluid_subtract_zonal_2x_ser_p1.c"
}

namespace hm_p1
{
__device__ void canonical_pb_fluid_hasegawa_mima_source_2x_ser_p1(
  const double *dxv, double alpha, const double *phi, const double *n0,
  const double *adiabatic_coupling_phi_n, double *out
);
#include "../ker/canonical_fluid/canonical_pb_fluid_hasegawa_mima_source_2x_ser_p1.c"
}

namespace hw_p1
{
__device__ void canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p1(
  const double *dxv, double alpha, const double *phi, const double *n0,
  const double *adiabatic_coupling_phi_n, double *out
);
#include "../ker/canonical_fluid/canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p1.c"
}

namespace asx_p2
{
#include "../ker/canonical_fluid/canonical_pb_alpha_surfx_2x_ser_p2.c"
}

namespace aex_p2
{
#include "../ker/canonical_fluid/canonical_pb_alpha_edge_surfx_2x_ser_p2.c"
}

namespace asy_p2
{
#include "../ker/canonical_fluid/canonical_pb_alpha_surfy_2x_ser_p2.c"
}

namespace aey_p2
{
#include "../ker/canonical_fluid/canonical_pb_alpha_edge_surfy_2x_ser_p2.c"
}

namespace sz_p2
{
__device__ void canonical_pb_fluid_subtract_zonal_2x_ser_p2(
  const double *phi_zonal, const double *n_zonal, double *adiabatic_coupling_phi_n
);
#include "../ker/canonical_fluid/canonical_pb_fluid_subtract_zonal_2x_ser_p2.c"
}

namespace hm_p2
{
__device__ void canonical_pb_fluid_hasegawa_mima_source_2x_ser_p2(
  const double *dxv, double alpha, const double *phi, const double *n0,
  const double *adiabatic_coupling_phi_n, double *out
);
#include "../ker/canonical_fluid/canonical_pb_fluid_hasegawa_mima_source_2x_ser_p2.c"
}

namespace hw_p2
{
__device__ void canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p2(
  const double *dxv, double alpha, const double *phi, const double *n0,
  const double *adiabatic_coupling_phi_n, double *out
);
#include "../ker/canonical_fluid/canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p2.c"
}
#pragma nv_diag_default 20037

namespace default_src
{
#include "../ker/canonical_fluid/canonical_pb_fluid_default_source.c"
}

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace canpb_fast

namespace
{

// Super-range cell offset and per-dimension indices. NDIM is a compile-time constant, so the
// loop unrolls into scalar arithmetic with no local-memory index array. This matches
// gkyl_sub_range_inv_idx + gkyl_range_idx exactly.
template <int NDIM>
__device__ __forceinline__ long
pb_fast_decode(const struct gkyl_range &range, unsigned long linc, long *idxs)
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

// Super-range cell offset when the per-dimension indices are not needed.
template <int NDIM>
__device__ __forceinline__ long
pb_fast_cell_loc(const struct gkyl_range &range, unsigned long linc)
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

// Value of idxs[dir] without a dynamic index into the register-resident index vector.
template <int NDIM>
__device__ __forceinline__ long
pb_fast_idx_at(const long *idxs, int dir)
{
  long val = 0;
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    if (i == dir) {
      val = idxs[i];
    }
  }
  return val;
}

// Linear index of the cell idxs + e_dir in RNG.
template <int NDIM>
__device__ __forceinline__ long
pb_fast_shifted_loc(const struct gkyl_range &rng, const long *idxs, int dir)
{
  long loc = rng.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    loc += (idxs[i] + (i == dir ? 1L : 0L)) * rng.ac[i + 1];
  }
  return loc;
}

// Cell-center coordinate (`w` passed to the generated kernels).
template <int NDIM>
__device__ __forceinline__ void
pb_fast_cell_center(const struct gkyl_rect_grid &grid, const long *idxs, double *xc)
{
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    xc[i] = grid.lower[i] + ((double)idxs[i] - 0.5) * grid.dx[i];
  }
}

int
pb_fast_nthreads(const struct gkyl_range *range)
{
  return (range->nthreads > 0 && range->nthreads <= 1024) ? range->nthreads :
                                                            GKYL_DEFAULT_NUM_THREADS;
}

// Fast-path configurations. PB_NONE means the generic device path is used.
enum pb_sel { PB_NONE = 0, PB_P1, PB_P2 };

enum pb_sel
pb_select(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY && b_type != GKYL_BASIS_MODAL_TENSOR) {
    return PB_NONE;
  }
  if (cdim != 2) {
    return PB_NONE;
  }
  if (cdim == 2 && poly_order == 1) {
    return PB_P1;
  }
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY && cdim == 2 && poly_order == 2) {
    return PB_P2;
  }
  return PB_NONE;
}

} // namespace

// Surface expansion of alpha and its sign, including the configuration-space upper edge.
#define PB_ALPHA_SURF_KERNEL(TAG, ASX, ASY, AEX, AEY)                                          \
  __global__ void canpb_fast_alpha_surf_##TAG(                                                 \
    struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range conf_range,       \
    const struct gkyl_range conf_ext_range, const struct gkyl_array *phi,                      \
    struct gkyl_array *alpha_surf, struct gkyl_array *sgn_alpha_surf,                          \
    struct gkyl_array *const_sgn_alpha                                                         \
  )                                                                                            \
  {                                                                                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      long idxs[2];                                                                            \
      double xc[2];                                                                            \
      const long loc = pb_fast_decode<2>(conf_range, linc1, idxs);                             \
      pb_fast_cell_center<2>(up->conf_grid, idxs, xc);                                         \
      const double *phi_d = (const double *)gkyl_array_cfetch(phi, loc);                       \
      double *alpha_surf_d = (double *)gkyl_array_fetch(alpha_surf, loc);                      \
      double *sgn_alpha_surf_d = (double *)gkyl_array_fetch(sgn_alpha_surf, loc);              \
      int *const_sgn_alpha_d = (int *)gkyl_array_fetch(const_sgn_alpha, loc);                  \
      for (int dir = 0; dir < 2; ++dir) {                                                      \
        if (dir == 0) {                                                                        \
          const_sgn_alpha_d[0] = canpb_fast::asx_##TAG::ASX(                                   \
            xc, up->conf_grid.dx, phi_d, alpha_surf_d, sgn_alpha_surf_d                        \
          );                                                                                   \
        } else {                                                                               \
          const_sgn_alpha_d[1] = canpb_fast::asy_##TAG::ASY(                                   \
            xc, up->conf_grid.dx, phi_d, alpha_surf_d, sgn_alpha_surf_d                        \
          );                                                                                   \
        }                                                                                      \
        if (pb_fast_idx_at<2>(idxs, dir) == conf_range.upper[dir]) {                           \
          const long loc_ext = pb_fast_shifted_loc<2>(conf_ext_range, idxs, dir);              \
          double *alpha_surf_ext_d = (double *)gkyl_array_fetch(alpha_surf, loc_ext);          \
          double *sgn_alpha_surf_ext_d = (double *)gkyl_array_fetch(sgn_alpha_surf, loc_ext);  \
          int *const_sgn_alpha_ext_d = (int *)gkyl_array_fetch(const_sgn_alpha, loc_ext);      \
          if (dir == 0) {                                                                      \
            const_sgn_alpha_ext_d[0] = canpb_fast::aex_##TAG::AEX(                             \
              xc, up->conf_grid.dx, phi_d, alpha_surf_ext_d, sgn_alpha_surf_ext_d              \
            );                                                                                 \
          } else {                                                                             \
            const_sgn_alpha_ext_d[1] = canpb_fast::aey_##TAG::AEY(                             \
              xc, up->conf_grid.dx, phi_d, alpha_surf_ext_d, sgn_alpha_surf_ext_d              \
            );                                                                                 \
          }                                                                                    \
        }                                                                                      \
      }                                                                                        \
    }                                                                                          \
  }

PB_ALPHA_SURF_KERNEL(
  p1, canonical_pb_alpha_surfx_2x_ser_p1, canonical_pb_alpha_surfy_2x_ser_p1,
  canonical_pb_alpha_edge_surfx_2x_ser_p1, canonical_pb_alpha_edge_surfy_2x_ser_p1
)
PB_ALPHA_SURF_KERNEL(
  p2, canonical_pb_alpha_surfx_2x_ser_p2, canonical_pb_alpha_surfy_2x_ser_p2,
  canonical_pb_alpha_edge_surfx_2x_ser_p2, canonical_pb_alpha_edge_surfy_2x_ser_p2
)

#undef PB_ALPHA_SURF_KERNEL

// Subtract the zonal components of phi and n from the adiabatic coupling array.
#define PB_SUBTRACT_ZONAL_KERNEL(TAG, FN)                                                      \
  __global__ void canpb_fast_subtract_zonal_##TAG(                                             \
    const struct gkyl_range conf_range, const struct gkyl_range x_range,                       \
    const struct gkyl_array *phi_zonal, const struct gkyl_array *n_zonal,                      \
    struct gkyl_array *adiabatic_coupling_phi_n                                                \
  )                                                                                            \
  {                                                                                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      long idxs[2];                                                                            \
      const long loc = pb_fast_decode<2>(conf_range, linc1, idxs);                             \
      const long loc_1d = pb_fast_shifted_loc<1>(x_range, idxs, -1);                           \
      canpb_fast::sz_##TAG::FN(                                                                \
        (const double *)gkyl_array_cfetch(phi_zonal, loc_1d),                                  \
        (const double *)gkyl_array_cfetch(n_zonal, loc_1d),                                    \
        (double *)gkyl_array_fetch(adiabatic_coupling_phi_n, loc)                              \
      );                                                                                       \
    }                                                                                          \
  }

PB_SUBTRACT_ZONAL_KERNEL(p1, canonical_pb_fluid_subtract_zonal_2x_ser_p1)
PB_SUBTRACT_ZONAL_KERNEL(p2, canonical_pb_fluid_subtract_zonal_2x_ser_p2)

#undef PB_SUBTRACT_ZONAL_KERNEL

// Source term (Hasegawa-Mima, Hasegawa-Wakatani, or the default no-op source).
#define PB_SOURCE_KERNEL(TAG, FN)                                                              \
  __global__ void canpb_fast_source_##TAG(                                                     \
    struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range conf_range,       \
    const struct gkyl_array *phi, const struct gkyl_array *n0,                                 \
    const struct gkyl_array *adiabatic_coupling_phi_n, struct gkyl_array *rhs                  \
  )                                                                                            \
  {                                                                                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      const long loc = pb_fast_cell_loc<2>(conf_range, linc1);                                 \
      canpb_fast::TAG::FN(                                                                     \
        up->conf_grid.dx, up->alpha, (const double *)gkyl_array_cfetch(phi, loc),              \
        (const double *)gkyl_array_cfetch(n0, loc),                                            \
        adiabatic_coupling_phi_n ?                                                             \
          (const double *)gkyl_array_cfetch(adiabatic_coupling_phi_n, loc) :                   \
          0,                                                                                   \
        (double *)gkyl_array_fetch(rhs, loc)                                                   \
      );                                                                                       \
    }                                                                                          \
  }

PB_SOURCE_KERNEL(hm_p1, canonical_pb_fluid_hasegawa_mima_source_2x_ser_p1)
PB_SOURCE_KERNEL(hm_p2, canonical_pb_fluid_hasegawa_mima_source_2x_ser_p2)
PB_SOURCE_KERNEL(hw_p1, canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p1)
PB_SOURCE_KERNEL(hw_p2, canonical_pb_fluid_hasegawa_wakatani_source_2x_ser_p2)
PB_SOURCE_KERNEL(default_src, canonical_pb_fluid_default_source)

#undef PB_SOURCE_KERNEL

extern "C" {

bool
gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  return pb_select(b_type, cdim, poly_order) != PB_NONE;
}

void
gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_fast_cu(
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_ext_range, const struct gkyl_array *phi,
  struct gkyl_array *alpha_surf, struct gkyl_array *sgn_alpha_surf,
  struct gkyl_array *const_sgn_alpha
)
{
  if (!up || !conf_range || conf_range->volume <= 0 || !conf_ext_range ||
      conf_ext_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum pb_sel sel = pb_select(up->b_type, up->cdim, up->poly_order);
  const int nthreads = pb_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define PB_LAUNCH_ALPHA(TAG)                                                      \
  canpb_fast_alpha_surf_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    up->on_dev, *conf_range, *conf_ext_range, phi->on_dev, alpha_surf->on_dev,    \
    sgn_alpha_surf->on_dev, const_sgn_alpha->on_dev                               \
  )
  switch (sel) {
    case PB_P1:
      PB_LAUNCH_ALPHA(p1);
      break;
    case PB_P2:
      PB_LAUNCH_ALPHA(p2);
      break;
    case PB_NONE:
    default:
      break;
  }
#undef PB_LAUNCH_ALPHA
}

void
gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *x_range, const struct gkyl_array *phi_zonal,
  const struct gkyl_array *n_zonal, struct gkyl_array *adiabatic_coupling_phi_n
)
{
  if (!up || !conf_range || conf_range->volume <= 0 || !x_range || x_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum pb_sel sel = pb_select(up->b_type, up->cdim, up->poly_order);
  const int nthreads = pb_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define PB_LAUNCH_SZ(TAG)                                                                       \
  canpb_fast_subtract_zonal_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(           \
    *conf_range, *x_range, phi_zonal->on_dev, n_zonal->on_dev, adiabatic_coupling_phi_n->on_dev \
  )
  switch (sel) {
    case PB_P1:
      PB_LAUNCH_SZ(p1);
      break;
    case PB_P2:
      PB_LAUNCH_SZ(p2);
      break;
    case PB_NONE:
    default:
      break;
  }
#undef PB_LAUNCH_SZ
}

void
gkyl_dg_calc_canonical_pb_fluid_vars_source_fast_cu(
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *phi, const struct gkyl_array *n0,
  const struct gkyl_array *adiabatic_coupling_phi_n, struct gkyl_array *rhs
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum pb_sel sel = pb_select(up->b_type, up->cdim, up->poly_order);
  const int nthreads = pb_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

  // The source kind was fixed at construction from the equation type.
  enum pb_src_kind { PB_SRC_HM, PB_SRC_HW, PB_SRC_DEFAULT };
  enum pb_src_kind kind = PB_SRC_DEFAULT;
  if (up->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_MIMA) {
    kind = PB_SRC_HM;
  } else if (up->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_WAKATANI) {
    kind = PB_SRC_HW;
  }

#define PB_LAUNCH_SRC(TAG)                                                       \
  canpb_fast_source_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(    \
    up->on_dev, *conf_range, phi->on_dev, n0->on_dev,                            \
    adiabatic_coupling_phi_n ? adiabatic_coupling_phi_n->on_dev : 0, rhs->on_dev \
  )
  switch (sel) {
    case PB_P1:
      if (kind == PB_SRC_HM) {
        PB_LAUNCH_SRC(hm_p1);
      } else if (kind == PB_SRC_HW) {
        PB_LAUNCH_SRC(hw_p1);
      } else {
        PB_LAUNCH_SRC(default_src);
      }
      break;
    case PB_P2:
      if (kind == PB_SRC_HM) {
        PB_LAUNCH_SRC(hm_p2);
      } else if (kind == PB_SRC_HW) {
        PB_LAUNCH_SRC(hw_p2);
      } else {
        PB_LAUNCH_SRC(default_src);
      }
      break;
    case PB_NONE:
    default:
      break;
  }
#undef PB_LAUNCH_SRC
}

} // extern "C"
