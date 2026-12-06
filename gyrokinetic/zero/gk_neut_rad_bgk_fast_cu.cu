/* -*- c++ -*- */

#pragma nv_diag_suppress 177

// Self-contained non-RDC (-rdc=false) fast paths for the gyrokinetic neutral,
// radiation, atomic (ionization/recombination) and cross-BGK modules.
//
// The stock kernels reach their per-cell physics through device function
// pointers (cross-BGK/neutral-fluid/rad-vars callback tables, or the ADAS
// basis eval_expand for ionization/recombination). nvlink bounds the stack of
// each such indirect call by every address-taken function of the library with
// a compatible signature, which is what inflates the launched stack of these
// modules. Here the canonical generated kernels are embedded in private
// namespaces with GKYL_CU_DH forced to device inline attributes and called
// directly, so each launched kernel's stack is bounded only by the arithmetic
// it actually executes. Generated files that pull an unguarded ser_*_inv header
// get one namespace per file and GKYL_CU_DH=__device__ (a forceinline qualifier
// would duplicate that header's own `static inline`).
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS). Every
// exit predicate returns false for unsupported bases/orders/dimensions so the
// caller falls back to the stock indirect path, and every launcher returns true
// after an empty-range no-op.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_basis.h>
#include <gkyl_basis_ser_1x_p1_inv.h>
#include <gkyl_basis_ser_1x_p2_inv.h>
#include <gkyl_basis_ser_2x_p1_inv.h>
#include <gkyl_basis_ser_3x_p1_inv.h>
#include <gkyl_basis_ser_kernels.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
}

// Generated kernel declarations. Pre-including them here (in extern "C") makes
// the canonical .c files' own guarded includes no-ops inside the namespaces
// below, so their definitions stay namespace-local.
extern "C" {
#include <gkyl_dg_calc_gk_rad_vars.h>
#include <gkyl_dg_iz.h>
#include <gkyl_dg_rad_gyrokinetic_drag.h>
#include <gkyl_dg_recomb.h>
#include <gkyl_gk_neut_fluid_prim_vars.h>
#include <gkyl_gk_neut_fluid_prim_vars_kernels.h>
#include <gkyl_gyrokinetic_cross_prim_moms_bgk_kernels.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_rad_gyrokinetic_kernels.h>
}

// The private headers carry GKYL_CU_D device lookup tables and inline
// selectors. This TU only needs their struct definitions and declarations, so
// compile those host-side to keep the -rdc=false object free of device tables
// that would otherwise reference kernels from the RDC library.
#undef GKYL_CU_D
#define GKYL_CU_D

extern "C" {

#define cv_index gkyl_gknr_cross_cv_index
#include <gkyl_gyrokinetic_cross_prim_moms_bgk_priv.h>
#undef cv_index

#define cv_index gkyl_gknr_rad_vars_cv_index
#include <gkyl_dg_calc_gk_rad_vars_priv.h>
#undef cv_index

#include <gkyl_gk_neut_fluid_prim_vars_priv.h>

#define cv_index gkyl_gknr_rad_drag_cv_index
#define GKYL_DG_RAD_GYROKINETIC_DRAG_NO_KERN_TABLES
#include <gkyl_dg_rad_gyrokinetic_drag_priv.h>
#undef cv_index
#undef CK

#include <gkyl_dg_recomb_priv.h>
// read_adas.h has no include guard; gkyl_dg_iz_priv.h includes it a second time.
// Rename the second copy's declarations so the private struct stays unique.
#define adas_field gknr_iz_adas_field
#define array_from_numpy gknr_iz_array_from_numpy
#define minmax_from_numpy gknr_iz_minmax_from_numpy
#define read_adas_field_iz gknr_iz_read_adas_field_iz
#define read_adas_field_recomb gknr_iz_read_adas_field_recomb
#include <gkyl_dg_iz_priv.h>
#undef adas_field
#undef array_from_numpy
#undef minmax_from_numpy
#undef read_adas_field_iz
#undef read_adas_field_recomb

} // extern "C"

#undef GKYL_CU_D
#define GKYL_CU_D __device__

// Each generated kernel pulls an unguarded ser_*_inv header and needs a
// same-namespace weak-multiplication kernel so unqualified lookup resolves to
// the inlined definition (not the library declaration). The unguarded basis
// inverse headers also force one namespace per generated file; ptxas still
// inlines these plain __device__ kernels (cross-BGK is STACK:0).
namespace gknr_bgk_1x1v
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/bgk_gyrokinetic/gyrokinetic_cross_prim_moms_bgk_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_bgk_1x2v
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/bgk_gyrokinetic/gyrokinetic_cross_prim_moms_bgk_1x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_bgk_2x2v
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/bgk_gyrokinetic/gyrokinetic_cross_prim_moms_bgk_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_bgk_3x2v
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/bgk_gyrokinetic/gyrokinetic_cross_prim_moms_bgk_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_1x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_1x_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_2x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_3x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_pressure_1x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_pressure_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_pressure_1x_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_pressure_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_pressure_2x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_pressure_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_pressure_3x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_pressure_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_temp_1x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_temp_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_temp_1x_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_temp_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_temp_2x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_temp_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_temp_3x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_temp_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_temp_1x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_temp_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_temp_1x_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_temp_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_temp_2x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_temp_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_udrift_temp_3x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_udrift_temp_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_flowE_1x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_flowE_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_flowE_1x_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_flowE_1x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_flowE_2x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_flowE_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace gknr_nf_flowE_3x_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/gk_neut_fluid_prim_vars/gk_neut_fluid_prim_vars_flowE_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}

namespace gknr_rad_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/rad/rad_gyrokinetic_drag_nuvpar_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_nuvpar_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_nuvpar_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_numu_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_numu_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_numu_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_nI_nu_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_nI_nu_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_drag_nI_nu_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gknr_rad_inl

namespace gknr_basis_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/basis/basis_eval_ser.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gknr_basis_inl

namespace gknr_rad_drag_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/rad/rad_gyrokinetic_vol_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_vol_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_vol_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfvpar_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfvpar_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfvpar_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfmu_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfmu_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_surfmu_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfvpar_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfvpar_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfvpar_3x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfmu_1x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfmu_2x2v_ser_p1.c"
#include "../ker/rad/rad_gyrokinetic_boundary_surfmu_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gknr_rad_drag_inl

namespace
{

constexpr int GKNR_THREADS = 128;
constexpr int GKNR_MAX_BLOCKS = 65535;

inline int
gknr_nblocks(long volume)
{
  return gkyl_cu_nblocks_capped(volume, GKNR_THREADS, GKNR_MAX_BLOCKS);
}

// Device copy of gkyl_dg_rad_gyrokinetic_find_nearest_idx (that header helper is
// emitted GKYL_CU_D and this TU compiles the private headers host-side).
__device__ __forceinline__ int
gknr_rad_find_nearest_idx(const struct gkyl_array *arr, double target)
{
  int left = 0;
  int right = (int)arr->size - 1;
  const double *data = (const double *)arr->data;
  while (left < right) {
    if (fabs(data[left] - target) <= fabs(data[right] - target)) {
      right--;
    } else {
      left++;
    }
  }
  return left;
}

// ---------------------------------------------------------------------------
// Cross-BGK primitive moments.
// ---------------------------------------------------------------------------

template <int CDIM, int VDIM>
__global__ static void
gknr_cross_bgk_ker(
  struct gkyl_range conf_range, double delta_sr, double betap1, double m_self,
  const struct gkyl_array *prim_moms_self, double m_other, const struct gkyl_array *prim_moms_other,
  struct gkyl_array *prim_moms_cross
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);

    const double *self_d = (const double *)gkyl_array_cfetch(prim_moms_self, loc);
    const double *other_d = (const double *)gkyl_array_cfetch(prim_moms_other, loc);
    double *out_d = (double *)gkyl_array_fetch(prim_moms_cross, loc);

    if constexpr (CDIM == 1 && VDIM == 1) {
      gknr_bgk_1x1v::gyrokinetic_cross_prim_moms_bgk_1x1v_ser_p1(
        delta_sr, betap1, m_self, self_d, m_other, other_d, out_d
      );
    } else if constexpr (CDIM == 1 && VDIM == 2) {
      gknr_bgk_1x2v::gyrokinetic_cross_prim_moms_bgk_1x2v_ser_p1(
        delta_sr, betap1, m_self, self_d, m_other, other_d, out_d
      );
    } else if constexpr (CDIM == 2 && VDIM == 2) {
      gknr_bgk_2x2v::gyrokinetic_cross_prim_moms_bgk_2x2v_ser_p1(
        delta_sr, betap1, m_self, self_d, m_other, other_d, out_d
      );
    } else {
      gknr_bgk_3x2v::gyrokinetic_cross_prim_moms_bgk_3x2v_ser_p1(
        delta_sr, betap1, m_self, self_d, m_other, other_d, out_d
      );
    }
  }
}

// ---------------------------------------------------------------------------
// GK neutral-fluid primitive variables.
// ---------------------------------------------------------------------------

template <int CDIM, int P> struct NfTraits {
  static constexpr int NB = (P == 1) ? (1 << CDIM) : (CDIM == 1 ? 3 : 0);
};

template <int CDIM, int P>
__device__ __forceinline__ void
nf_udrift_set(int count, struct gkyl_nmat *A, struct gkyl_nmat *rhs, const double *moms)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_udrift_1x_p1::gk_neut_fluid_prim_vars_udrift_set_prob_1x_ser_p1(count, A, rhs, moms);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_udrift_1x_p2::gk_neut_fluid_prim_vars_udrift_set_prob_1x_ser_p2(count, A, rhs, moms);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_udrift_2x_p1::gk_neut_fluid_prim_vars_udrift_set_prob_2x_ser_p1(count, A, rhs, moms);
  } else {
    gknr_nf_udrift_3x_p1::gk_neut_fluid_prim_vars_udrift_set_prob_3x_ser_p1(count, A, rhs, moms);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_udrift_get(int count, struct gkyl_nmat *xs, double *GKYL_RESTRICT out)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_udrift_1x_p1::gk_neut_fluid_prim_vars_udrift_get_sol_1x_ser_p1(count, xs, out);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_udrift_1x_p2::gk_neut_fluid_prim_vars_udrift_get_sol_1x_ser_p2(count, xs, out);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_udrift_2x_p1::gk_neut_fluid_prim_vars_udrift_get_sol_2x_ser_p1(count, xs, out);
  } else {
    gknr_nf_udrift_3x_p1::gk_neut_fluid_prim_vars_udrift_get_sol_3x_ser_p1(count, xs, out);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_pressure(double gas_gamma, const double *moms, const double *u, double *GKYL_RESTRICT out)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_pressure_1x_p1::gk_neut_fluid_prim_vars_pressure_1x_ser_p1(gas_gamma, moms, u, out);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_pressure_1x_p2::gk_neut_fluid_prim_vars_pressure_1x_ser_p2(gas_gamma, moms, u, out);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_pressure_2x_p1::gk_neut_fluid_prim_vars_pressure_2x_ser_p1(gas_gamma, moms, u, out);
  } else {
    gknr_nf_pressure_3x_p1::gk_neut_fluid_prim_vars_pressure_3x_ser_p1(gas_gamma, moms, u, out);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_temp_set(
  int count, struct gkyl_nmat *A, struct gkyl_nmat *rhs, const double *moms, double gas_gamma,
  double mass
)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_temp_1x_p1::gk_neut_fluid_prim_vars_temp_set_prob_1x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_temp_1x_p2::gk_neut_fluid_prim_vars_temp_set_prob_1x_ser_p2(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_temp_2x_p1::gk_neut_fluid_prim_vars_temp_set_prob_2x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else {
    gknr_nf_temp_3x_p1::gk_neut_fluid_prim_vars_temp_set_prob_3x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_temp_get(int count, struct gkyl_nmat *xs, double *GKYL_RESTRICT out)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_temp_1x_p1::gk_neut_fluid_prim_vars_temp_get_sol_1x_ser_p1(count, xs, out);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_temp_1x_p2::gk_neut_fluid_prim_vars_temp_get_sol_1x_ser_p2(count, xs, out);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_temp_2x_p1::gk_neut_fluid_prim_vars_temp_get_sol_2x_ser_p1(count, xs, out);
  } else {
    gknr_nf_temp_3x_p1::gk_neut_fluid_prim_vars_temp_get_sol_3x_ser_p1(count, xs, out);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_udrift_temp_set(
  int count, struct gkyl_nmat *A, struct gkyl_nmat *rhs, const double *moms, double gas_gamma,
  double mass
)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_udrift_temp_1x_p1::gk_neut_fluid_prim_vars_udrift_temp_set_prob_1x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_udrift_temp_1x_p2::gk_neut_fluid_prim_vars_udrift_temp_set_prob_1x_ser_p2(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_udrift_temp_2x_p1::gk_neut_fluid_prim_vars_udrift_temp_set_prob_2x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  } else {
    gknr_nf_udrift_temp_3x_p1::gk_neut_fluid_prim_vars_udrift_temp_set_prob_3x_ser_p1(
      count, A, rhs, moms, gas_gamma, mass
    );
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_udrift_temp_get(int count, struct gkyl_nmat *xs, double *GKYL_RESTRICT out)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_udrift_temp_1x_p1::gk_neut_fluid_prim_vars_udrift_temp_get_sol_1x_ser_p1(count, xs, out);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_udrift_temp_1x_p2::gk_neut_fluid_prim_vars_udrift_temp_get_sol_1x_ser_p2(count, xs, out);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_udrift_temp_2x_p1::gk_neut_fluid_prim_vars_udrift_temp_get_sol_2x_ser_p1(count, xs, out);
  } else {
    gknr_nf_udrift_temp_3x_p1::gk_neut_fluid_prim_vars_udrift_temp_get_sol_3x_ser_p1(count, xs, out);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_flowE_set(int count, struct gkyl_nmat *A, struct gkyl_nmat *rhs, const double *moms)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_flowE_1x_p1::gk_neut_fluid_prim_vars_flowE_set_prob_1x_ser_p1(count, A, rhs, moms);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_flowE_1x_p2::gk_neut_fluid_prim_vars_flowE_set_prob_1x_ser_p2(count, A, rhs, moms);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_flowE_2x_p1::gk_neut_fluid_prim_vars_flowE_set_prob_2x_ser_p1(count, A, rhs, moms);
  } else {
    gknr_nf_flowE_3x_p1::gk_neut_fluid_prim_vars_flowE_set_prob_3x_ser_p1(count, A, rhs, moms);
  }
}

template <int CDIM, int P>
__device__ __forceinline__ void
nf_flowE_get(int count, struct gkyl_nmat *xs, double *GKYL_RESTRICT out)
{
  if constexpr (CDIM == 1 && P == 1) {
    gknr_nf_flowE_1x_p1::gk_neut_fluid_prim_vars_flowE_get_sol_1x_ser_p1(count, xs, out);
  } else if constexpr (CDIM == 1 && P == 2) {
    gknr_nf_flowE_1x_p2::gk_neut_fluid_prim_vars_flowE_get_sol_1x_ser_p2(count, xs, out);
  } else if constexpr (CDIM == 2 && P == 1) {
    gknr_nf_flowE_2x_p1::gk_neut_fluid_prim_vars_flowE_get_sol_2x_ser_p1(count, xs, out);
  } else {
    gknr_nf_flowE_3x_p1::gk_neut_fluid_prim_vars_flowE_get_sol_3x_ser_p1(count, xs, out);
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_udrift_set_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * up->udrift_ncomp;
    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    struct gkyl_nmat sub_A = gkyl_nmat_view_at(As, (size_t)count);
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_set<CDIM, P>(0, &sub_A, &sub_x, moms_d);
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_udrift_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[3 * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * up->udrift_ncomp;

    double *out_d = (double *)gkyl_array_fetch(out, loc);

    // Solve into a private buffer and store explicitly (see gknr_nf_temp_copy_ker).
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_get<CDIM, P>(0, &sub_x, prim_vars_buff);

    if (up->is_integrated) {
      for (int i = 0; i < 3; ++i) {
        out_d[out_coff + i] = up->integrated_fac * prim_vars_buff[i * NfTraits<CDIM, P>::NB];
      }
    } else {
      for (int k = 0; k < 3 * NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_pressure_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[NfTraits<CDIM, P>::NB];
  double udrift_d[3 * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * up->udrift_ncomp;

    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    double *out_d = (double *)gkyl_array_fetch(out, loc);

    // The CPU updater solves udrift into its own buffer and forms pressure from
    // it; mirror that here and store explicitly from the private buffer.
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_get<CDIM, P>(0, &sub_x, udrift_d);
    nf_pressure<CDIM, P>(up->gas_gamma, moms_d, udrift_d, prim_vars_buff);

    for (int k = 0; k < NfTraits<CDIM, P>::NB; ++k) {
      prim_vars_buff[k] *= up->thermalE_fac;
    }

    if (up->is_integrated) {
      out_d[out_coff] = up->integrated_fac * prim_vars_buff[0];
    } else {
      for (int k = 0; k < NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_temp_set_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    struct gkyl_nmat sub_A = gkyl_nmat_view_at(As, (size_t)linc1);
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)linc1);
    nf_temp_set<CDIM, P>(0, &sub_A, &sub_x, moms_d, up->gas_gamma, up->mass);
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_temp_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, loc);

    // Solve into a private buffer and store explicitly. With the destination pointer selected
    // between this register-resident buffer and global memory, the sm_80 build (nvcc 13.0,
    // --use_fast_math) left the output untouched although the solution buffer xs held the correct
    // values on sm_80 with --use_fast_math.
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)linc1);
    nf_temp_get<CDIM, P>(0, &sub_x, prim_vars_buff);

    if (up->is_integrated) {
      out_d[out_coff] = up->integrated_fac * prim_vars_buff[0];
    } else {
      for (int k = 0; k < NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_udrift_pressure_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[(3 + 1) * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * up->udrift_ncomp;

    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    double *out_d = (double *)gkyl_array_fetch(out, loc);

    double *udrift_d = prim_vars_buff;
    double *pressure_d = &prim_vars_buff[3 * NfTraits<CDIM, P>::NB];

    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_get<CDIM, P>(0, &sub_x, udrift_d);
    nf_pressure<CDIM, P>(up->gas_gamma, moms_d, udrift_d, pressure_d);

    if (up->is_integrated) {
      for (int i = 0; i < 4; ++i) {
        out_d[out_coff + i] = up->integrated_fac * prim_vars_buff[i * NfTraits<CDIM, P>::NB];
      }
    } else {
      for (int k = 0; k < 4 * NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_udrift_temp_set_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * (up->udrift_ncomp + 1);
    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    struct gkyl_nmat sub_A = gkyl_nmat_view_at(As, (size_t)count);
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_temp_set<CDIM, P>(0, &sub_A, &sub_x, moms_d, up->gas_gamma, up->mass);
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_udrift_temp_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[(3 + 1) * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * (up->udrift_ncomp + 1);

    double *out_d = (double *)gkyl_array_fetch(out, loc);

    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_temp_get<CDIM, P>(0, &sub_x, prim_vars_buff);

    if (up->is_integrated) {
      for (int i = 0; i < 4; ++i) {
        out_d[out_coff + i] = up->integrated_fac * prim_vars_buff[i * NfTraits<CDIM, P>::NB];
      }
    } else {
      for (int k = 0; k < 4 * NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_lte_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[(3 + 2) * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const long count = (long)linc1 * (up->udrift_ncomp + 1);

    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    double *out_d = (double *)gkyl_array_fetch(out, loc);

    constexpr int nb = NfTraits<CDIM, P>::NB;
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)count);
    nf_udrift_temp_get<CDIM, P>(0, &sub_x, &prim_vars_buff[nb]);

    for (int i = 0; i < nb; ++i) {
      prim_vars_buff[i] = moms_d[i] / up->mass;
      prim_vars_buff[4 * nb + i] *= 1.0 / up->mass;
    }

    if (up->is_integrated) {
      for (int i = 0; i < 5; ++i) {
        out_d[out_coff + i] = up->integrated_fac * prim_vars_buff[i * nb];
      }
    } else {
      for (int k = 0; k < 5 * nb; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_flow_energy_set_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);
    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    struct gkyl_nmat sub_A = gkyl_nmat_view_at(As, (size_t)linc1);
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)linc1);
    nf_flowE_set<CDIM, P>(0, &sub_A, &sub_x, moms_d);
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_flow_energy_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, loc);

    // Same explicit-store form as gknr_nf_temp_copy_ker (single-component buffer).
    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)linc1);
    nf_flowE_get<CDIM, P>(0, &sub_x, prim_vars_buff);

    if (up->is_integrated) {
      out_d[out_coff] = up->integrated_fac * prim_vars_buff[0];
    } else {
      for (int k = 0; k < NfTraits<CDIM, P>::NB; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

template <int CDIM, int P>
__global__ static void
gknr_nf_mass_momentum_flow_thermal_energy_copy_ker(
  struct gkyl_gk_neut_fluid_prim_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff
)
{
  int idx[GKYL_MAX_DIM];
  double prim_vars_buff[(3 + 3) * NfTraits<CDIM, P>::NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)linc1, idx);
    const long loc = gkyl_range_idx(&conf_range, idx);

    const double *moms_d = (const double *)gkyl_array_cfetch(moms, loc);
    double *out_d = (double *)gkyl_array_fetch(out, loc);

    constexpr int nb = NfTraits<CDIM, P>::NB;
    constexpr int fourth_comp_off = 4 * nb;
    for (int i = 0; i < fourth_comp_off; ++i) {
      prim_vars_buff[i] = moms_d[i];
    }

    struct gkyl_nmat sub_x = gkyl_nmat_view_at(xs, (size_t)linc1);
    nf_flowE_get<CDIM, P>(0, &sub_x, &prim_vars_buff[fourth_comp_off]);

    for (int i = 0; i < nb; ++i) {
      prim_vars_buff[5 * nb + i] =
        moms_d[fourth_comp_off + i] - prim_vars_buff[fourth_comp_off + i];
    }

    if (up->is_integrated) {
      for (int i = 0; i < 6; ++i) {
        out_d[out_coff + i] = up->integrated_fac * prim_vars_buff[i * nb];
      }
    } else {
      for (int k = 0; k < 6 * nb; ++k) {
        out_d[out_coff + k] = prim_vars_buff[k];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Radiation drag coefficient variables.
// ---------------------------------------------------------------------------

template <int CDIM>
__global__ static void
gknr_rad_vars_nu_ker(
  const struct gkyl_dg_calc_gk_rad_vars *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, double a, double alpha, double beta, double gamma, double v0,
  struct gkyl_array *vnu_surf, struct gkyl_array *vnu, struct gkyl_array *vsqnu_surf,
  struct gkyl_array *vsqnu
)
{
  namespace inl = gknr_rad_inl;
  int idx[GKYL_MAX_DIM], idx_vel[2];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)phase_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, (long)linc1, idx);
    for (int d = CDIM; d < CDIM + 2; d++) {
      idx_vel[d - CDIM] = idx[d];
    }

    const long loc_conf = gkyl_range_idx(&conf_range, idx);
    const long loc_vel = gkyl_range_idx(&up->vel_map->local_vel, idx_vel);
    const long loc_phase = gkyl_range_idx(&phase_range, idx);

    const double *bmag_d = (const double *)gkyl_array_cfetch(up->gk_geom->geo_int.bmag, loc_conf);
    double *vnu_surf_d = (double *)gkyl_array_fetch(vnu_surf, loc_phase);
    double *vnu_d = (double *)gkyl_array_fetch(vnu, loc_phase);
    double *vsqnu_surf_d = (double *)gkyl_array_fetch(vsqnu_surf, loc_phase);
    double *vsqnu_d = (double *)gkyl_array_fetch(vsqnu, loc_phase);
    const double *vmap_d = (const double *)gkyl_array_cfetch(up->vel_map->vmap, loc_vel);
    const double *vmapSq_d = (const double *)gkyl_array_cfetch(up->vel_map->vmap_sq, loc_vel);

    if constexpr (CDIM == 1) {
      inl::rad_gyrokinetic_drag_nuvpar_1x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vnu_surf_d, vnu_d
      );
      inl::rad_gyrokinetic_drag_numu_1x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vsqnu_surf_d,
        vsqnu_d
      );
    } else if constexpr (CDIM == 2) {
      inl::rad_gyrokinetic_drag_nuvpar_2x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vnu_surf_d, vnu_d
      );
      inl::rad_gyrokinetic_drag_numu_2x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vsqnu_surf_d,
        vsqnu_d
      );
    } else {
      inl::rad_gyrokinetic_drag_nuvpar_3x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vnu_surf_d, vnu_d
      );
      inl::rad_gyrokinetic_drag_numu_3x2v_ser_p1(
        vmap_d, vmapSq_d, up->charge, up->mass, a, alpha, beta, gamma, v0, bmag_d, vsqnu_surf_d,
        vsqnu_d
      );
    }
  }
}

template <int CDIM>
__global__ static void
gknr_rad_vars_nI_nu_ker(
  const struct gkyl_dg_calc_gk_rad_vars *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_gk_rad_drag *vnu_surf,
  const struct gkyl_gk_rad_drag *vnu, const struct gkyl_gk_rad_drag *vsqnu_surf,
  const struct gkyl_gk_rad_drag *vsqnu, const struct gkyl_array *n_elc_rad,
  const struct gkyl_array *n_elc, const struct gkyl_array *nI, struct gkyl_array *nvnu_surf,
  struct gkyl_array *nvnu, struct gkyl_array *nvsqnu_surf, struct gkyl_array *nvsqnu,
  struct gkyl_array *vtsq_min_normalized, struct gkyl_array *vtsq
)
{
  namespace inl = gknr_rad_inl;
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)phase_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, (long)linc1, idx);

    const long loc_conf = gkyl_range_idx(&conf_range, idx);
    const long loc_phase = gkyl_range_idx(&phase_range, idx);
    const double *vtsq_d = (const double *)gkyl_array_cfetch(vtsq, loc_conf);
    const double *ne = (const double *)gkyl_array_cfetch(n_elc, loc_conf);
    const double ne_cell_avg = ne[0] / pow(2.0, CDIM / 2.0);

    const int ne_idx = gknr_rad_find_nearest_idx(n_elc_rad, ne_cell_avg);
    const double *vtsq_min_d = (const double *)gkyl_array_cfetch(vtsq_min_normalized, ne_idx);
    if (vtsq_d[0] > vtsq_min_d[0]) {
      const double *vnu_surf_d = (const double *)gkyl_array_cfetch(vnu_surf[ne_idx].arr, loc_phase);
      const double *vnu_d = (const double *)gkyl_array_cfetch(vnu[ne_idx].arr, loc_phase);
      const double *vsqnu_surf_d =
        (const double *)gkyl_array_cfetch(vsqnu_surf[ne_idx].arr, loc_phase);
      const double *vsqnu_d = (const double *)gkyl_array_cfetch(vsqnu[ne_idx].arr, loc_phase);
      const double *nI_d = (const double *)gkyl_array_cfetch(nI, loc_conf);

      double *nvnu_surf_d = (double *)gkyl_array_fetch(nvnu_surf, loc_phase);
      double *nvnu_d = (double *)gkyl_array_fetch(nvnu, loc_phase);
      double *nvsqnu_surf_d = (double *)gkyl_array_fetch(nvsqnu_surf, loc_phase);
      double *nvsqnu_d = (double *)gkyl_array_fetch(nvsqnu, loc_phase);

      if constexpr (CDIM == 1) {
        inl::rad_gyrokinetic_drag_nI_nu_1x2v_ser_p1(
          vnu_surf_d, vnu_d, vsqnu_surf_d, vsqnu_d, nI_d, nvnu_surf_d, nvnu_d, nvsqnu_surf_d,
          nvsqnu_d
        );
      } else if constexpr (CDIM == 2) {
        inl::rad_gyrokinetic_drag_nI_nu_2x2v_ser_p1(
          vnu_surf_d, vnu_d, vsqnu_surf_d, vsqnu_d, nI_d, nvnu_surf_d, nvnu_d, nvsqnu_surf_d,
          nvsqnu_d
        );
      } else {
        inl::rad_gyrokinetic_drag_nI_nu_3x2v_ser_p1(
          vnu_surf_d, vnu_d, vsqnu_surf_d, vsqnu_d, nI_d, nvnu_surf_d, nvnu_d, nvsqnu_surf_d,
          nvsqnu_d
        );
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Ionization / recombination reaction-rate coefficients (ADAS eval_expand).
// ---------------------------------------------------------------------------

template <int CDIM>
__global__ static void
gknr_iz_ker(
  struct gkyl_range conf_range, struct gkyl_range adas_rng,
  const struct gkyl_array *maxwellian_moms_elc, struct gkyl_array *vtSq_iz1,
  struct gkyl_array *vtSq_iz2, struct gkyl_array *coef_iz, struct gkyl_array *ioniz_data,
  enum gkyl_react_self_type type_self, double mass_elc, double elem_charge, double E,
  double maxLogTe, double minLogTe, double dlogTe, int resTe, double maxLogM0, double minLogM0,
  double dlogM0, int resM0
)
{
  namespace inl = gknr_basis_inl;
  int cidx[GKYL_MAX_CDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)conf_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)tid, cidx);
    const long loc = gkyl_range_idx(&conf_range, cidx);
    const long nc = (long)coef_iz->ncomp;

    const double *maxwellian_moms_elc_d =
      (const double *)gkyl_array_cfetch(maxwellian_moms_elc, loc);
    double *vtSq_iz1_d = (double *)gkyl_array_fetch(vtSq_iz1, loc);
    double *vtSq_iz2_d = (double *)gkyl_array_fetch(vtSq_iz2, loc);
    double *coef_iz_d = (double *)gkyl_array_fetch(coef_iz, loc);

    const double cell_av_fac = pow(1.0 / sqrt(2.0), CDIM);
    const double m0_elc_av = maxwellian_moms_elc_d[0] * cell_av_fac;
    const double temp_elc_av = maxwellian_moms_elc_d[2 * nc] * cell_av_fac * mass_elc / elem_charge;
    double log_Te_av = log10(temp_elc_av);
    double log_m0_av = log10(m0_elc_av);
    int m0_idx, t_idx;
    double cell_vals_2d[2];
    double cell_center;
    double temp_elc_2;
    const double temp_flr = 3.0;

    if (log_Te_av < minLogTe) {
      t_idx = 1;
      log_Te_av = minLogTe;
    } else if (log_Te_av > maxLogTe) {
      t_idx = resTe;
      log_Te_av = maxLogTe;
    } else {
      t_idx = (log_Te_av - minLogTe) / (dlogTe) + 1;
    }
    cell_center = (t_idx - 0.5) * dlogTe + minLogTe;
    cell_vals_2d[0] = 2.0 * (log_Te_av - cell_center) / dlogTe;

    if (log_m0_av < minLogM0) {
      m0_idx = 1;
      log_m0_av = minLogM0;
    } else if (log_m0_av > maxLogM0) {
      m0_idx = resM0;
      log_m0_av = maxLogM0;
    } else {
      m0_idx = (log_m0_av - minLogM0) / (dlogM0) + 1;
    }
    cell_center = (m0_idx - 0.5) * dlogM0 + minLogM0;
    cell_vals_2d[1] = 2.0 * (log_m0_av - cell_center) / dlogM0;

    if ((temp_elc_av <= 0.) || (m0_elc_av <= 0.)) {
      coef_iz_d[0] = 0.0;
    } else {
      int ad_idx[2] = {t_idx, m0_idx};
      double *iz_dat_d = (double *)gkyl_array_fetch(ioniz_data, gkyl_range_idx(&adas_rng, ad_idx));
      const double adas_eval = inl::eval_expand_2d_ser_p1(cell_vals_2d, iz_dat_d);
      coef_iz_d[0] = pow(10.0, adas_eval) / cell_av_fac;

      if (type_self == GKYL_SELF_ELC) {
        if (3. / 2. * temp_elc_av >= 2. * E) {
          temp_elc_2 = 1.0 / 3.0 * pow(E * (3. / 2. * temp_elc_av - E), 0.5);
          vtSq_iz2_d[0] = temp_elc_2 * elem_charge / (mass_elc * cell_av_fac);
          array_set2(nc, 2 * nc, vtSq_iz1_d, 1.0, maxwellian_moms_elc_d);
          vtSq_iz1_d[0] =
            vtSq_iz1_d[0] - elem_charge * (2. / 3. * E + temp_elc_2) / (mass_elc * cell_av_fac);
        } else if (3. / 2. * temp_elc_av >= E) {
          temp_elc_2 = temp_elc_av / 2.0 - E / 3.0;
          vtSq_iz2_d[0] = temp_elc_2 * elem_charge / (mass_elc * cell_av_fac);
          array_set2(nc, 2 * nc, vtSq_iz1_d, 1.0, maxwellian_moms_elc_d);
          vtSq_iz1_d[0] =
            vtSq_iz1_d[0] - elem_charge * (2. / 3. * E + temp_elc_2) / (mass_elc * cell_av_fac);
        } else {
          vtSq_iz2_d[0] = temp_flr * elem_charge / (mass_elc * cell_av_fac);
          vtSq_iz1_d[0] = temp_flr * elem_charge / (mass_elc * cell_av_fac);
        }
      }
    }
  }
}

template <int CDIM>
__global__ static void
gknr_recomb_ker(
  struct gkyl_range conf_range, struct gkyl_range adas_rng, const struct gkyl_array *prim_vars_elc,
  struct gkyl_array *coef_recomb, struct gkyl_array *recomb_data, double mass_elc,
  double elem_charge, double maxLogTe, double minLogTe, double dlogTe, int resTe, double maxLogM0,
  double minLogM0, double dlogM0, int resM0
)
{
  namespace inl = gknr_basis_inl;
  int cidx[GKYL_MAX_CDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)conf_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)tid, cidx);
    const long loc = gkyl_range_idx(&conf_range, cidx);
    const long nc = (long)coef_recomb->ncomp;

    const double *prim_vars_elc_d = (const double *)gkyl_array_cfetch(prim_vars_elc, loc);
    double *coef_recomb_d = (double *)gkyl_array_fetch(coef_recomb, loc);

    const double cell_av_fac = pow(1.0 / sqrt(2.0), CDIM);
    const double m0_elc_av = prim_vars_elc_d[0] * cell_av_fac;
    const double temp_elc_av = prim_vars_elc_d[2 * nc] * cell_av_fac * mass_elc / elem_charge;
    double log_Te_av = log10(temp_elc_av);
    double log_m0_av = log10(m0_elc_av);
    int m0_idx, t_idx;
    double cell_vals_2d[2];
    double cell_center;

    if (log_Te_av < minLogTe) {
      t_idx = 1;
      log_Te_av = minLogTe;
    } else if (log_Te_av > maxLogTe) {
      t_idx = resTe;
      log_Te_av = maxLogTe;
    } else {
      t_idx = (log_Te_av - minLogTe) / (dlogTe) + 1;
    }
    cell_center = (t_idx - 0.5) * dlogTe + minLogTe;
    cell_vals_2d[0] = 2.0 * (log_Te_av - cell_center) / dlogTe;

    if (log_m0_av < minLogM0) {
      m0_idx = 1;
      log_m0_av = minLogM0;
    } else if (log_m0_av > maxLogM0) {
      m0_idx = resM0;
      log_m0_av = maxLogM0;
    } else {
      m0_idx = (log_m0_av - minLogM0) / (dlogM0) + 1;
    }
    cell_center = (m0_idx - 0.5) * dlogM0 + minLogM0;
    cell_vals_2d[1] = 2.0 * (log_m0_av - cell_center) / dlogM0;

    int ad_idx[2] = {t_idx, m0_idx};

    if ((m0_elc_av <= 0.) || (temp_elc_av <= 0.)) {
      coef_recomb_d[0] = 0.0;
    } else {
      double *recomb_dat_d =
        (double *)gkyl_array_fetch(recomb_data, gkyl_range_idx(&adas_rng, ad_idx));
      const double adas_eval = inl::eval_expand_2d_ser_p1(cell_vals_2d, recomb_dat_d);
      coef_recomb_d[0] = pow(10.0, adas_eval) / cell_av_fac;
    }
  }
}

// ---------------------------------------------------------------------------
// Radiation drag equation (hyper_dg update).
// ---------------------------------------------------------------------------

template <int CDIM>
__device__ __forceinline__ void
gknr_rad_drag_vol(
  const double *xc, const double *dx, const double *vmap_prime, const double *nvnu,
  const double *nvsqnu, const double *f, double *out, double *cflrate
)
{
  namespace inl = gknr_rad_drag_inl;
  if constexpr (CDIM == 1) {
    *cflrate += inl::rad_gyrokinetic_vol_1x2v_ser_p1(xc, dx, vmap_prime, nvnu, nvsqnu, f, out);
  } else if constexpr (CDIM == 2) {
    *cflrate += inl::rad_gyrokinetic_vol_2x2v_ser_p1(xc, dx, vmap_prime, nvnu, nvsqnu, f, out);
  } else {
    *cflrate += inl::rad_gyrokinetic_vol_3x2v_ser_p1(xc, dx, vmap_prime, nvnu, nvsqnu, f, out);
  }
}

template <int CDIM, int VD>
__device__ __forceinline__ void
gknr_rad_drag_surf(
  const double *xc, const double *dx, const double *vmap_c, const double *vmap_prime_l,
  const double *vmap_prime_c, const double *vmap_prime_r, const double *nvnu_c,
  const double *nvnu_r, const double *nvsqnu_c, const double *nvsqnu_r, const double *f_l,
  const double *f_c, const double *f_r, double *out, double *cflrate
)
{
  namespace inl = gknr_rad_drag_inl;
  if constexpr (CDIM == 1) {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_surfvpar_1x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_surfmu_1x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    }
  } else if constexpr (CDIM == 2) {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_surfvpar_2x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_surfmu_2x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    }
  } else {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_surfvpar_3x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_surfmu_3x2v_ser_p1(
        xc, dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, f_l, f_c, f_r, out
      );
    }
  }
}

template <int CDIM, int VD>
__device__ __forceinline__ void
gknr_rad_drag_boundary_surf(
  const double *xc, const double *dx, const double *vmap_skin, const double *vmap_prime_edge,
  const double *vmap_prime_skin, const double *nvnu_edge, const double *nvnu_skin,
  const double *nvsqnu_edge, const double *nvsqnu_skin, int edge, const double *f_edge,
  const double *f_skin, double *out, double *cflrate
)
{
  namespace inl = gknr_rad_drag_inl;
  if constexpr (CDIM == 1) {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_boundary_surfvpar_1x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_boundary_surfmu_1x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    }
  } else if constexpr (CDIM == 2) {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_boundary_surfvpar_2x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_boundary_surfmu_2x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    }
  } else {
    if constexpr (VD == 0) {
      *cflrate += inl::rad_gyrokinetic_boundary_surfvpar_3x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    } else {
      *cflrate += inl::rad_gyrokinetic_boundary_surfmu_3x2v_ser_p1(
        xc, dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin, nvsqnu_edge,
        nvsqnu_skin, edge, f_edge, f_skin, out
      );
    }
  }
}

template <int CDIM>
__device__ __forceinline__ void
gknr_rad_idx(const int *idx, int *vidx)
{
  for (int d = 0; d < 2; d++) {
    vidx[d] = idx[CDIM + d];
  }
}

template <int CDIM>
__global__ static void
gknr_rad_drag_vol_ker(
  const struct dg_rad_gyrokinetic_drag *grad, const struct gkyl_rect_grid grid,
  const struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  constexpr int PDIM = CDIM + 2;
  int idxc[GKYL_MAX_DIM];
  double xcc[PDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)update_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&update_range, (long)tid, idxc);
    for (int d = 0; d < PDIM; d++) {
      xcc[d] = grid.lower[d] + ((double)idxc[d] - 0.5) * grid.dx[d];
    }
    const long linc = gkyl_range_idx(&update_range, idxc);

    int vidx[2];
    gknr_rad_idx<CDIM>(idxc, vidx);
    const long vlin = gkyl_range_idx(&grad->vel_map->local_vel, vidx);
    const long pidx = gkyl_range_idx(&grad->phase_range, idxc);
    const double *vmap_prime = (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, vlin);
    const double *nvnu = (const double *)gkyl_array_cfetch(grad->auxfields.nvnu, pidx);
    const double *nvsqnu = (const double *)gkyl_array_cfetch(grad->auxfields.nvsqnu, pidx);
    double cflr = 0.0;
    gknr_rad_drag_vol<CDIM>(
      xcc, grid.dx, vmap_prime, nvnu, nvsqnu, (const double *)gkyl_array_cfetch(fIn, linc),
      (double *)gkyl_array_fetch(rhs, linc), &cflr
    );
    double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
    cflrate_d[0] += cflr;
  }
}

template <int CDIM, int VD>
__global__ static void
gknr_rad_drag_surf_ker(
  const struct dg_rad_gyrokinetic_drag *grad, const struct gkyl_rect_grid grid,
  const struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  constexpr int PDIM = CDIM + 2;
  constexpr int DIR = CDIM + VD;
  int idxc[GKYL_MAX_DIM], idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  double xcc[PDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)update_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&update_range, (long)tid, idxc);
    for (int d = 0; d < PDIM; d++) {
      xcc[d] = grid.lower[d] + ((double)idxc[d] - 0.5) * grid.dx[d];
    }
    const long linc = gkyl_range_idx(&update_range, idxc);

    for (int d = 0; d < PDIM; d++) {
      idxl[d] = idxc[d];
      idxr[d] = idxc[d];
    }
    idxl[DIR] -= 1;
    idxr[DIR] += 1;

    const bool lower_edge = idxc[DIR] == update_range.lower[DIR];
    const bool upper_edge = idxc[DIR] == update_range.upper[DIR];
    double cfls = 0.0;

    if (lower_edge && upper_edge) {
      // Singleton velocity cell with zero-flux on both faces: net surface flux is 0.
      continue;
    } else if (lower_edge || upper_edge) {
      const int edge = lower_edge ? -1 : 1;
      idxl[DIR] = idxc[DIR] - edge;
      const long linl = gkyl_range_idx(&update_range, idxl);

      int vidx_edge[2], vidx_skin[2];
      gknr_rad_idx<CDIM>(idxl, vidx_edge);
      gknr_rad_idx<CDIM>(idxc, vidx_skin);
      const long v_edge = gkyl_range_idx(&grad->vel_map->local_vel, vidx_edge);
      const long v_skin = gkyl_range_idx(&grad->vel_map->local_vel, vidx_skin);
      const long p_edge = gkyl_range_idx(&grad->phase_range, idxl);
      const long p_skin = gkyl_range_idx(&grad->phase_range, idxc);

      const double *vmap_skin = (const double *)gkyl_array_cfetch(grad->vel_map->vmap, v_skin);
      const double *vmap_prime_edge =
        (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, v_edge);
      const double *vmap_prime_skin =
        (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, v_skin);
      const double *nvnu_edge =
        (const double *)gkyl_array_cfetch(grad->auxfields.nvnu_surf, p_edge);
      const double *nvnu_skin =
        (const double *)gkyl_array_cfetch(grad->auxfields.nvnu_surf, p_skin);
      const double *nvsqnu_edge =
        (const double *)gkyl_array_cfetch(grad->auxfields.nvsqnu_surf, p_edge);
      const double *nvsqnu_skin =
        (const double *)gkyl_array_cfetch(grad->auxfields.nvsqnu_surf, p_skin);

      gknr_rad_drag_boundary_surf<CDIM, VD>(
        xcc, grid.dx, vmap_skin, vmap_prime_edge, vmap_prime_skin, nvnu_edge, nvnu_skin,
        nvsqnu_edge, nvsqnu_skin, edge, (const double *)gkyl_array_cfetch(fIn, linl),
        (const double *)gkyl_array_cfetch(fIn, linc), (double *)gkyl_array_fetch(rhs, linc), &cfls
      );
    } else {
      const long linl = gkyl_range_idx(&update_range, idxl);
      const long linr = gkyl_range_idx(&update_range, idxr);

      int vidxl[2], vidxc[2], vidxr[2];
      gknr_rad_idx<CDIM>(idxl, vidxl);
      gknr_rad_idx<CDIM>(idxc, vidxc);
      gknr_rad_idx<CDIM>(idxr, vidxr);
      const long v_l = gkyl_range_idx(&grad->vel_map->local_vel, vidxl);
      const long v_c = gkyl_range_idx(&grad->vel_map->local_vel, vidxc);
      const long v_r = gkyl_range_idx(&grad->vel_map->local_vel, vidxr);
      const long p_c = gkyl_range_idx(&grad->phase_range, idxc);
      const long p_r = gkyl_range_idx(&grad->phase_range, idxr);

      const double *vmap_c = (const double *)gkyl_array_cfetch(grad->vel_map->vmap, v_c);
      const double *vmap_prime_l =
        (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, v_l);
      const double *vmap_prime_c =
        (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, v_c);
      const double *vmap_prime_r =
        (const double *)gkyl_array_cfetch(grad->vel_map->vmap_prime, v_r);
      const double *nvnu_c = (const double *)gkyl_array_cfetch(grad->auxfields.nvnu_surf, p_c);
      const double *nvnu_r = (const double *)gkyl_array_cfetch(grad->auxfields.nvnu_surf, p_r);
      const double *nvsqnu_c = (const double *)gkyl_array_cfetch(grad->auxfields.nvsqnu_surf, p_c);
      const double *nvsqnu_r = (const double *)gkyl_array_cfetch(grad->auxfields.nvsqnu_surf, p_r);

      gknr_rad_drag_surf<CDIM, VD>(
        xcc, grid.dx, vmap_c, vmap_prime_l, vmap_prime_c, vmap_prime_r, nvnu_c, nvnu_r, nvsqnu_c,
        nvsqnu_r, (const double *)gkyl_array_cfetch(fIn, linl),
        (const double *)gkyl_array_cfetch(fIn, linc), (const double *)gkyl_array_cfetch(fIn, linr),
        (double *)gkyl_array_fetch(rhs, linc), &cfls
      );
    }

    double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
    cflrate_d[0] += cfls;
  }
}

// ---------------------------------------------------------------------------
// Host dispatch helpers.
// ---------------------------------------------------------------------------

template <int CDIM, int P>
void
nf_launch(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff, int op
)
{
  const long volume = conf_range->volume;
  const int nblocks = gknr_nblocks(volume);
  if (nblocks <= 0) {
    return;
  }

  if (op == 0) { // udrift
    gknr_nf_udrift_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_udrift_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, out->on_dev, out_coff
    );
  } else if (op == 1) { // pressure
    gknr_nf_udrift_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_pressure_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, moms->on_dev, out->on_dev, out_coff
    );
  } else if (op == 2) { // temp
    gknr_nf_temp_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_temp_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, out->on_dev, out_coff
    );
  } else if (op == 3) { // udrift + pressure
    gknr_nf_udrift_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_udrift_pressure_copy_ker<CDIM, P>
      <<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
        up->on_dev, up->xs->on_dev, *conf_range, moms->on_dev, out->on_dev, out_coff
      );
  } else if (op == 4) { // udrift + temp
    gknr_nf_udrift_temp_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_udrift_temp_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, out->on_dev, out_coff
    );
  } else if (op == 5) { // LTE
    gknr_nf_udrift_temp_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_lte_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, moms->on_dev, out->on_dev, out_coff
    );
  } else if (op == 6) { // flow energy
    gknr_nf_flow_energy_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_flow_energy_copy_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->xs->on_dev, *conf_range, out->on_dev, out_coff
    );
  } else { // mass, momentum, flow and thermal energy
    gknr_nf_flow_energy_set_ker<CDIM, P><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, up->As->on_dev, up->xs->on_dev, *conf_range, moms->on_dev
    );
    if (up->poly_order > 1) {
      gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    }
    gknr_nf_mass_momentum_flow_thermal_energy_copy_ker<CDIM, P>
      <<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
        up->on_dev, up->xs->on_dev, *conf_range, moms->on_dev, out->on_dev, out_coff
      );
  }
}

bool
nf_dispatch(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *moms, struct gkyl_array *out, int out_coff, int op
)
{
  if (up == nullptr || conf_range == nullptr || moms == nullptr || out == nullptr) {
    return false;
  }
  if (!gkyl_gk_neut_fluid_prim_vars_has_fast_cu(up->b_type, up->cdim, up->poly_order)) {
    return false;
  }
  if (op == 5 && out_coff != 0) {
    return false;
  }
  if (conf_range->volume <= 0) {
    return true;
  }

  if (up->cdim == 1 && up->poly_order == 1) {
    nf_launch<1, 1>(up, conf_range, moms, out, out_coff, op);
  } else if (up->cdim == 1 && up->poly_order == 2) {
    nf_launch<1, 2>(up, conf_range, moms, out, out_coff, op);
  } else if (up->cdim == 2) {
    nf_launch<2, 1>(up, conf_range, moms, out, out_coff, op);
  } else {
    nf_launch<3, 1>(up, conf_range, moms, out, out_coff, op);
  }
  return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Cross-BGK primitive moments.
// ---------------------------------------------------------------------------

extern "C" bool
gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY || poly_order != 1) {
    return false;
  }
  if (cdim == 1) {
    return vdim == 1 || vdim == 2;
  }
  return (cdim == 2 || cdim == 3) && vdim == 2;
}

extern "C" bool
gkyl_gyrokinetic_cross_prim_moms_bgk_advance_fast_cu(
  gkyl_gyrokinetic_cross_prim_moms_bgk *up, const struct gkyl_range *conf_range, double delta_sr,
  double betap1, double m_self, const struct gkyl_array *prim_moms_self, double m_other,
  const struct gkyl_array *prim_moms_other, struct gkyl_array *prim_moms_cross
)
{
  if (conf_range == nullptr || conf_range->volume <= 0) {
    return true;
  }
  if (up == nullptr || prim_moms_self == nullptr || prim_moms_other == nullptr ||
      prim_moms_cross == nullptr) {
    return false;
  }
  if (!gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
        up->b_type, up->cdim, up->vdim, up->poly_order
      ) ||
      conf_range->ndim != up->cdim) {
    return false;
  }
  const int nblocks = gknr_nblocks(conf_range->volume);
  if (nblocks <= 0) {
    return true;
  }

  if (up->cdim == 1 && up->vdim == 1) {
    gknr_cross_bgk_ker<1, 1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_range, delta_sr, betap1, m_self, prim_moms_self->on_dev, m_other,
      prim_moms_other->on_dev, prim_moms_cross->on_dev
    );
  } else if (up->cdim == 1) {
    gknr_cross_bgk_ker<1, 2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_range, delta_sr, betap1, m_self, prim_moms_self->on_dev, m_other,
      prim_moms_other->on_dev, prim_moms_cross->on_dev
    );
  } else if (up->cdim == 2) {
    gknr_cross_bgk_ker<2, 2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_range, delta_sr, betap1, m_self, prim_moms_self->on_dev, m_other,
      prim_moms_other->on_dev, prim_moms_cross->on_dev
    );
  } else {
    gknr_cross_bgk_ker<3, 2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_range, delta_sr, betap1, m_self, prim_moms_self->on_dev, m_other,
      prim_moms_other->on_dev, prim_moms_cross->on_dev
    );
  }
  return true;
}

// ---------------------------------------------------------------------------
// GK neutral-fluid primitive variables.
// ---------------------------------------------------------------------------

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return false;
  }
  if (cdim < 1 || cdim > 3) {
    return false;
  }
  return poly_order == 1 || (poly_order == 2 && cdim == 1);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_udrift_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 0);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_pressure_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 1);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_temp_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 2);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_udrift_pressure_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 3);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_udrift_temp_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 4);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_lte_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 5);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_flow_energy_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 6);
}

extern "C" bool
gkyl_gk_neut_fluid_prim_vars_mass_momentum_flow_thermal_energy_advance_fast_cu(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
)
{
  return nf_dispatch(up, up ? &up->mem_range : nullptr, moms, out, out_coff, 7);
}

// ---------------------------------------------------------------------------
// Radiation drag coefficient variables.
// ---------------------------------------------------------------------------

extern "C" bool
gkyl_dg_calc_gk_rad_vars_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int pdim, int poly_order)
{
  // The phase basis of a GK radiation run is gkhyb, but the generated rad
  // kernels are the serendipity-prefixed set selected by the configuration
  // basis; accept both so the fast path activates for real GK inputs.
  if (b_type != GKYL_BASIS_MODAL_GKHYBRID && b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return false;
  }
  if (poly_order != 1) {
    return false;
  }
  return cdim >= 1 && cdim <= 3 && pdim == cdim + 2;
}

extern "C" bool
gkyl_dg_calc_gk_rad_vars_nu_advance_fast_cu(
  const struct gkyl_dg_calc_gk_rad_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, double a, double alpha, double beta, double gamma,
  double v0, struct gkyl_array *vnu_surf, struct gkyl_array *vnu, struct gkyl_array *vsqnu_surf,
  struct gkyl_array *vsqnu
)
{
  if (conf_range == nullptr || phase_range == nullptr || conf_range->volume <= 0 ||
      phase_range->volume <= 0) {
    return true;
  }
  if (up == nullptr || vnu_surf == nullptr || vnu == nullptr || vsqnu_surf == nullptr ||
      vsqnu == nullptr) {
    return false;
  }
  if (!gkyl_dg_calc_gk_rad_vars_has_fast_cu(up->b_type, up->cdim, up->pdim, up->poly_order) ||
      conf_range->ndim != up->cdim || phase_range->ndim != up->pdim) {
    return false;
  }
  const int nblocks = gknr_nblocks(phase_range->volume);
  if (nblocks <= 0) {
    return true;
  }

  if (up->cdim == 1) {
    gknr_rad_vars_nu_ker<1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, a, alpha, beta, gamma, v0, vnu_surf->on_dev,
      vnu->on_dev, vsqnu_surf->on_dev, vsqnu->on_dev
    );
  } else if (up->cdim == 2) {
    gknr_rad_vars_nu_ker<2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, a, alpha, beta, gamma, v0, vnu_surf->on_dev,
      vnu->on_dev, vsqnu_surf->on_dev, vsqnu->on_dev
    );
  } else {
    gknr_rad_vars_nu_ker<3><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, a, alpha, beta, gamma, v0, vnu_surf->on_dev,
      vnu->on_dev, vsqnu_surf->on_dev, vsqnu->on_dev
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_calc_gk_rad_vars_nI_nu_advance_fast_cu(
  const struct gkyl_dg_calc_gk_rad_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_gk_rad_drag *vnu_surf,
  const struct gkyl_gk_rad_drag *vnu, const struct gkyl_gk_rad_drag *vsqnu_surf,
  const struct gkyl_gk_rad_drag *vsqnu, const struct gkyl_array *n_elc_rad,
  const struct gkyl_array *n_elc, const struct gkyl_array *nI, struct gkyl_array *nvnu_surf,
  struct gkyl_array *nvnu, struct gkyl_array *nvsqnu_surf, struct gkyl_array *nvsqnu,
  struct gkyl_array *vtsq_min_normalized, struct gkyl_array *vtsq
)
{
  if (conf_range == nullptr || phase_range == nullptr || conf_range->volume <= 0 ||
      phase_range->volume <= 0) {
    return true;
  }
  if (up == nullptr || vnu_surf == nullptr || vnu == nullptr || vsqnu_surf == nullptr ||
      vsqnu == nullptr || n_elc_rad == nullptr || n_elc == nullptr || nI == nullptr ||
      nvnu_surf == nullptr || nvnu == nullptr || nvsqnu_surf == nullptr || nvsqnu == nullptr ||
      vtsq_min_normalized == nullptr || vtsq == nullptr) {
    return false;
  }
  if (!gkyl_dg_calc_gk_rad_vars_has_fast_cu(up->b_type, up->cdim, up->pdim, up->poly_order) ||
      conf_range->ndim != up->cdim || phase_range->ndim != up->pdim) {
    return false;
  }
  const int nblocks = gknr_nblocks(phase_range->volume);
  if (nblocks <= 0) {
    return true;
  }

  if (up->cdim == 1) {
    gknr_rad_vars_nI_nu_ker<1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, vnu_surf->on_dev, vnu->on_dev, vsqnu_surf->on_dev,
      vsqnu->on_dev, n_elc_rad->on_dev, n_elc->on_dev, nI->on_dev, nvnu_surf->on_dev, nvnu->on_dev,
      nvsqnu_surf->on_dev, nvsqnu->on_dev, vtsq_min_normalized->on_dev, vtsq->on_dev
    );
  } else if (up->cdim == 2) {
    gknr_rad_vars_nI_nu_ker<2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, vnu_surf->on_dev, vnu->on_dev, vsqnu_surf->on_dev,
      vsqnu->on_dev, n_elc_rad->on_dev, n_elc->on_dev, nI->on_dev, nvnu_surf->on_dev, nvnu->on_dev,
      nvsqnu_surf->on_dev, nvsqnu->on_dev, vtsq_min_normalized->on_dev, vtsq->on_dev
    );
  } else {
    gknr_rad_vars_nI_nu_ker<3><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *conf_range, *phase_range, vnu_surf->on_dev, vnu->on_dev, vsqnu_surf->on_dev,
      vsqnu->on_dev, n_elc_rad->on_dev, n_elc->on_dev, nI->on_dev, nvnu_surf->on_dev, nvnu->on_dev,
      nvsqnu_surf->on_dev, nvsqnu->on_dev, vtsq_min_normalized->on_dev, vtsq->on_dev
    );
  }
  return true;
}

// ---------------------------------------------------------------------------
// Radiation drag equation (hyper_dg update).
// ---------------------------------------------------------------------------

namespace
{

template <int CDIM>
void
rad_drag_launch(
  const struct dg_rad_gyrokinetic_drag *grad, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *update_range, const struct gkyl_array *fIn, struct gkyl_array *cflrate,
  struct gkyl_array *rhs, bool update_vol, int nblocks
)
{
  if (update_vol) {
    gknr_rad_drag_vol_ker<CDIM><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      grad, *grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
    );
  }
  gknr_rad_drag_surf_ker<CDIM, 0><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
    grad, *grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
  );
  gknr_rad_drag_surf_ker<CDIM, 1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
    grad, *grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
  );
}

} // namespace

extern "C" bool
gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(const struct gkyl_dg_eqn *eqn)
{
  if (eqn == nullptr || eqn->ref_count.free != gkyl_rad_gyrokinetic_free ||
      !gkyl_dg_eqn_is_cu_dev(eqn)) {
    return false;
  }
  const struct dg_rad_gyrokinetic_drag *grad =
    container_of(eqn, struct dg_rad_gyrokinetic_drag, eqn);
  // Auxiliary fields live on the device object (set by the updater before the
  // advance); the host mirror here only carries the basis/range identity.
  if (grad->b_type != GKYL_BASIS_MODAL_SERENDIPITY || grad->poly_order != 1 || grad->cdim < 1 ||
      grad->cdim > 3 || grad->pdim != grad->cdim + 2 || grad->vel_map == nullptr) {
    return false;
  }
  return true;
}

extern "C" bool
gkyl_dg_rad_gyrokinetic_drag_try_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (update_range == nullptr || update_range->volume <= 0) {
    return true;
  }
  if (up == nullptr || fIn == nullptr || cflrate == nullptr || rhs == nullptr ||
      !gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(up->equation)) {
    return false;
  }
  const struct dg_rad_gyrokinetic_drag *grad =
    container_of(up->equation, struct dg_rad_gyrokinetic_drag, eqn);
  const int cdim = grad->cdim;
  if (up->num_up_dirs != 2 || up->update_dirs[0] != cdim || up->update_dirs[1] != cdim + 1 ||
      update_range->ndim != grad->pdim) {
    return false;
  }
  // The fast kernel mirrors the stock zero-flux velocity boundary treatment; the
  // rad-drag updater sets all four velocity flags. Anything else stays stock.
  if (!up->zero_flux_flags[cdim] || !up->zero_flux_flags[cdim + 1] ||
      !up->zero_flux_flags[cdim + grad->pdim] || !up->zero_flux_flags[cdim + 1 + grad->pdim]) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  if (update_range->lower[cdim] == update_range->upper[cdim]) {
    return false;
  }
  const int nblocks = gknr_nblocks(update_range->volume);
  if (nblocks <= 0) {
    return true;
  }

  const struct dg_rad_gyrokinetic_drag *grad_dev =
    container_of(up->equation->on_dev, struct dg_rad_gyrokinetic_drag, eqn);
  const bool update_vol = up->update_vol_term != 0;
  if (cdim == 1) {
    rad_drag_launch<1>(grad_dev, &up->grid, update_range, fIn, cflrate, rhs, update_vol, nblocks);
  } else if (cdim == 2) {
    rad_drag_launch<2>(grad_dev, &up->grid, update_range, fIn, cflrate, rhs, update_vol, nblocks);
  } else {
    rad_drag_launch<3>(grad_dev, &up->grid, update_range, fIn, cflrate, rhs, update_vol, nblocks);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Ionization / recombination.
// ---------------------------------------------------------------------------

extern "C" bool
gkyl_dg_iz_has_fast_cu(int cdim, int poly_order)
{
  return cdim >= 1 && cdim <= 3 && (poly_order == 1 || poly_order == 2);
}

extern "C" bool
gkyl_dg_iz_coll_fast_cu(
  const struct gkyl_dg_iz *up, const struct gkyl_array *maxwellian_moms_elc,
  struct gkyl_array *vtSq_iz1, struct gkyl_array *vtSq_iz2, struct gkyl_array *coef_iz,
  struct gkyl_array *cflrate
)
{
  if (up == nullptr || up->conf_rng == nullptr || up->conf_rng->volume <= 0 ||
      up->adas_rng.volume <= 0) {
    return true;
  }
  if (maxwellian_moms_elc == nullptr || vtSq_iz1 == nullptr || vtSq_iz2 == nullptr ||
      coef_iz == nullptr || up->ioniz_data == nullptr) {
    return false;
  }
  // The stock gkyl_dg_iz object does not retain its DG order; the reaction-rate
  // kernel only reads the order through the array component count. cdim is
  // stored, so gate on the domain the direct ADAS basis supports.
  if (up->cdim < 1 || up->cdim > 3 || up->conf_rng->ndim != up->cdim) {
    return false;
  }
  const int nblocks = gknr_nblocks(up->conf_rng->volume);
  if (nblocks <= 0) {
    return true;
  }

  if (up->cdim == 1) {
    gknr_iz_ker<1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, maxwellian_moms_elc->on_dev, vtSq_iz1->on_dev, vtSq_iz2->on_dev,
      coef_iz->on_dev, up->ioniz_data->on_dev, up->type_self, up->mass_elc, up->elem_charge, up->E,
      up->maxLogTe, up->minLogTe, up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0,
      up->resM0
    );
  } else if (up->cdim == 2) {
    gknr_iz_ker<2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, maxwellian_moms_elc->on_dev, vtSq_iz1->on_dev, vtSq_iz2->on_dev,
      coef_iz->on_dev, up->ioniz_data->on_dev, up->type_self, up->mass_elc, up->elem_charge, up->E,
      up->maxLogTe, up->minLogTe, up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0,
      up->resM0
    );
  } else {
    gknr_iz_ker<3><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, maxwellian_moms_elc->on_dev, vtSq_iz1->on_dev, vtSq_iz2->on_dev,
      coef_iz->on_dev, up->ioniz_data->on_dev, up->type_self, up->mass_elc, up->elem_charge, up->E,
      up->maxLogTe, up->minLogTe, up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0,
      up->resM0
    );
  }
  return true;
}

extern "C" bool
gkyl_dg_recomb_has_fast_cu(int cdim, int poly_order)
{
  return cdim >= 1 && cdim <= 3 && (poly_order == 1 || poly_order == 2);
}

extern "C" bool
gkyl_dg_recomb_coll_fast_cu(
  const struct gkyl_dg_recomb *up, const struct gkyl_array *prim_vars_elc,
  struct gkyl_array *coef_recomb, struct gkyl_array *cflrate
)
{
  if (up == nullptr || up->conf_rng == nullptr || up->conf_rng->volume <= 0 ||
      up->adas_rng.volume <= 0) {
    return true;
  }
  if (prim_vars_elc == nullptr || coef_recomb == nullptr || up->recomb_data == nullptr) {
    return false;
  }
  if (up->cdim < 1 || up->cdim > 3 || up->conf_rng->ndim != up->cdim) {
    return false;
  }
  const int nblocks = gknr_nblocks(up->conf_rng->volume);
  if (nblocks <= 0) {
    return true;
  }

  if (up->cdim == 1) {
    gknr_recomb_ker<1><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, prim_vars_elc->on_dev, coef_recomb->on_dev,
      up->recomb_data->on_dev, up->mass_elc, up->elem_charge, up->maxLogTe, up->minLogTe,
      up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0, up->resM0
    );
  } else if (up->cdim == 2) {
    gknr_recomb_ker<2><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, prim_vars_elc->on_dev, coef_recomb->on_dev,
      up->recomb_data->on_dev, up->mass_elc, up->elem_charge, up->maxLogTe, up->minLogTe,
      up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0, up->resM0
    );
  } else {
    gknr_recomb_ker<3><<<nblocks, GKNR_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up->conf_rng, up->adas_rng, prim_vars_elc->on_dev, coef_recomb->on_dev,
      up->recomb_data->on_dev, up->mass_elc, up->elem_charge, up->maxLogTe, up->minLogTe,
      up->dlogTe, up->resTe, up->maxLogM0, up->minLogM0, up->dlogM0, up->resM0
    );
  }
  return true;
}
