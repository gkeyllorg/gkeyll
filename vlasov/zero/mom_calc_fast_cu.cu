/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) GPU fast path for Vlasov moment
// calculators (gkyl_mom_calc). Eliminates the RDC indirect call through
// vlasov/zero/mom_calc_cu.cu (35,520 B stack floor on vl_3x3v_app and
// 16,672 B on gk_sheath_cx_2x2v neutral species).

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_mom_vlasov_kernels.h>
#include <gkyl_mom_vlasov_struct_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

extern "C" void gkyl_mom_vlasov_free(const struct gkyl_ref_count *ref);

// Private renamed copies of canonical serendipity p=1 Vlasov moment kernels.
#define mom_vlasov_M0_1x3v_ser_p1 mc_fast_M0_1x3v_ser_p1
#define mom_vlasov_M2ij_1x3v_ser_p1 mc_fast_M2ij_1x3v_ser_p1
#define mom_vlasov_M3ijk_1x3v_ser_p1 mc_fast_M3ijk_1x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M1i_1x3v_ser_p1 mc_fast_hvd_M1i_1x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M2_1x3v_ser_p1 mc_fast_hvd_M2_1x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M3i_1x3v_ser_p1 mc_fast_hvd_M3i_1x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_five_moments_1x3v_ser_p1 mc_fast_hvd_5m_1x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_1x3v_ser_p1 mc_fast_hvd_i5m_1x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M1i_1x3v_ser_p1 mc_fast_hvs_M1i_1x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M2_1x3v_ser_p1 mc_fast_hvs_M2_1x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M3i_1x3v_ser_p1 mc_fast_hvs_M3i_1x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_1x3v_ser_p1 mc_fast_hvs_5m_1x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_ser_p1 mc_fast_hvs_i5m_1x3v_ser_p1
#define mom_vlasov_hamil_phase_M1i_1x3v_ser_p1 mc_fast_hp_M1i_1x3v_ser_p1
#define mom_vlasov_hamil_phase_M2_1x3v_ser_p1 mc_fast_hp_M2_1x3v_ser_p1
#define mom_vlasov_hamil_phase_five_moments_1x3v_ser_p1 mc_fast_hp_5m_1x3v_ser_p1
#define mom_vlasov_hamil_phase_int_five_moments_1x3v_ser_p1 mc_fast_hp_i5m_1x3v_ser_p1

#define mom_vlasov_M0_2x3v_ser_p1 mc_fast_M0_2x3v_ser_p1
#define mom_vlasov_M2ij_2x3v_ser_p1 mc_fast_M2ij_2x3v_ser_p1
#define mom_vlasov_M3ijk_2x3v_ser_p1 mc_fast_M3ijk_2x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M1i_2x3v_ser_p1 mc_fast_hvd_M1i_2x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M2_2x3v_ser_p1 mc_fast_hvd_M2_2x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M3i_2x3v_ser_p1 mc_fast_hvd_M3i_2x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_five_moments_2x3v_ser_p1 mc_fast_hvd_5m_2x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_2x3v_ser_p1 mc_fast_hvd_i5m_2x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M1i_2x3v_ser_p1 mc_fast_hvs_M1i_2x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M2_2x3v_ser_p1 mc_fast_hvs_M2_2x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M3i_2x3v_ser_p1 mc_fast_hvs_M3i_2x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_2x3v_ser_p1 mc_fast_hvs_5m_2x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_ser_p1 mc_fast_hvs_i5m_2x3v_ser_p1
#define mom_vlasov_hamil_phase_M1i_2x3v_ser_p1 mc_fast_hp_M1i_2x3v_ser_p1
#define mom_vlasov_hamil_phase_M2_2x3v_ser_p1 mc_fast_hp_M2_2x3v_ser_p1
#define mom_vlasov_hamil_phase_five_moments_2x3v_ser_p1 mc_fast_hp_5m_2x3v_ser_p1
#define mom_vlasov_hamil_phase_int_five_moments_2x3v_ser_p1 mc_fast_hp_i5m_2x3v_ser_p1

#define mom_vlasov_M0_3x3v_ser_p1 mc_fast_M0_3x3v_ser_p1
#define mom_vlasov_M2ij_3x3v_ser_p1 mc_fast_M2ij_3x3v_ser_p1
#define mom_vlasov_M3ijk_3x3v_ser_p1 mc_fast_M3ijk_3x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M1i_3x3v_ser_p1 mc_fast_hvd_M1i_3x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M2_3x3v_ser_p1 mc_fast_hvd_M2_3x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_M3i_3x3v_ser_p1 mc_fast_hvd_M3i_3x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_five_moments_3x3v_ser_p1 mc_fast_hvd_5m_3x3v_ser_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_3x3v_ser_p1 mc_fast_hvd_i5m_3x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M1i_3x3v_ser_p1 mc_fast_hvs_M1i_3x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M2_3x3v_ser_p1 mc_fast_hvs_M2_3x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_M3i_3x3v_ser_p1 mc_fast_hvs_M3i_3x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_3x3v_ser_p1 mc_fast_hvs_5m_3x3v_ser_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_ser_p1 mc_fast_hvs_i5m_3x3v_ser_p1
#define mom_vlasov_hamil_phase_M1i_3x3v_ser_p1 mc_fast_hp_M1i_3x3v_ser_p1
#define mom_vlasov_hamil_phase_M2_3x3v_ser_p1 mc_fast_hp_M2_3x3v_ser_p1
#define mom_vlasov_hamil_phase_five_moments_3x3v_ser_p1 mc_fast_hp_5m_3x3v_ser_p1
#define mom_vlasov_hamil_phase_int_five_moments_3x3v_ser_p1 mc_fast_hp_i5m_3x3v_ser_p1

#include "mom_vlasov/mom_vlasov_1x3v_ser_p1.c"
#include "mom_vlasov/mom_vlasov_2x3v_ser_p1.c"
#include "mom_vlasov/mom_vlasov_3x3v_ser_p1.c"

// Tensor p=1 hybrid (p=1 configuration x p=2 velocity) neutral Vlasov moments.
#define mom_vlasov_M0_1x3v_tensor_p1 mc_fast_mom_vlasov_M0_1x3v_tensor_p1
#define mom_vlasov_M2ij_1x3v_tensor_p1 mc_fast_mom_vlasov_M2ij_1x3v_tensor_p1
#define mom_vlasov_M3ijk_1x3v_tensor_p1 mc_fast_mom_vlasov_M3ijk_1x3v_tensor_p1
#define mom_vlasov_hamil_phase_M1i_1x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M1i_1x3v_tensor_p1
#define mom_vlasov_hamil_phase_M2_1x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M2_1x3v_tensor_p1
#define mom_vlasov_hamil_phase_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_five_moments_1x3v_tensor_p1
#define mom_vlasov_hamil_phase_int_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_int_five_moments_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M1i_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M1i_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M2_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M2_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M3i_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M3i_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_five_moments_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_int_five_moments_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M1i_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M1i_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M2_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M2_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M3i_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M3i_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_1x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_tensor_p1
#define mom_vlasov_M0_2x3v_tensor_p1 mc_fast_mom_vlasov_M0_2x3v_tensor_p1
#define mom_vlasov_M2ij_2x3v_tensor_p1 mc_fast_mom_vlasov_M2ij_2x3v_tensor_p1
#define mom_vlasov_M3ijk_2x3v_tensor_p1 mc_fast_mom_vlasov_M3ijk_2x3v_tensor_p1
#define mom_vlasov_hamil_phase_M1i_2x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M1i_2x3v_tensor_p1
#define mom_vlasov_hamil_phase_M2_2x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M2_2x3v_tensor_p1
#define mom_vlasov_hamil_phase_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_five_moments_2x3v_tensor_p1
#define mom_vlasov_hamil_phase_int_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_int_five_moments_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M1i_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M1i_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M2_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M2_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M3i_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M3i_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_five_moments_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_int_five_moments_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M1i_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M1i_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M2_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M2_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M3i_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M3i_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_2x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_tensor_p1
#define mom_vlasov_M0_3x3v_tensor_p1 mc_fast_mom_vlasov_M0_3x3v_tensor_p1
#define mom_vlasov_M2ij_3x3v_tensor_p1 mc_fast_mom_vlasov_M2ij_3x3v_tensor_p1
#define mom_vlasov_M3ijk_3x3v_tensor_p1 mc_fast_mom_vlasov_M3ijk_3x3v_tensor_p1
#define mom_vlasov_hamil_phase_M1i_3x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M1i_3x3v_tensor_p1
#define mom_vlasov_hamil_phase_M2_3x3v_tensor_p1 mc_fast_mom_vlasov_hamil_phase_M2_3x3v_tensor_p1
#define mom_vlasov_hamil_phase_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_five_moments_3x3v_tensor_p1
#define mom_vlasov_hamil_phase_int_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_phase_int_five_moments_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M1i_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M1i_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M2_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M2_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_M3i_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_M3i_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_five_moments_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_dense_int_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_dense_int_five_moments_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M1i_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M1i_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M2_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M2_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_M3i_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_M3i_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_3x3v_tensor_p1
#define mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_tensor_p1

#include "mom_vlasov/mom_vlasov_1x3v_tensor_p1.c"
#include "mom_vlasov/mom_vlasov_2x3v_tensor_p1.c"
#include "mom_vlasov/mom_vlasov_3x3v_tensor_p1.c"

// Short aliases for the tensor/hybrid moment entry points used below.
#define mc_fast_hvs_i5m_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_tensor_p1
#define mc_fast_M0_1x3v_tensor_p1 mc_fast_mom_vlasov_M0_1x3v_tensor_p1
#define mc_fast_hvs_M2_1x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M2_1x3v_tensor_p1
#define mc_fast_hvs_M1i_1x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M1i_1x3v_tensor_p1
#define mc_fast_hvs_5m_1x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_1x3v_tensor_p1
#define mc_fast_hvs_i5m_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_tensor_p1
#define mc_fast_M0_2x3v_tensor_p1 mc_fast_mom_vlasov_M0_2x3v_tensor_p1
#define mc_fast_hvs_M2_2x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M2_2x3v_tensor_p1
#define mc_fast_hvs_M1i_2x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M1i_2x3v_tensor_p1
#define mc_fast_hvs_5m_2x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_2x3v_tensor_p1
#define mc_fast_hvs_i5m_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_tensor_p1
#define mc_fast_M0_3x3v_tensor_p1 mc_fast_mom_vlasov_M0_3x3v_tensor_p1
#define mc_fast_hvs_M2_3x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M2_3x3v_tensor_p1
#define mc_fast_hvs_M1i_3x3v_tensor_p1 mc_fast_mom_vlasov_hamil_vel_sparse_M1i_3x3v_tensor_p1
#define mc_fast_hvs_5m_3x3v_tensor_p1 \
  mc_fast_mom_vlasov_hamil_vel_sparse_five_moments_3x3v_tensor_p1

#undef mom_vlasov_M0_1x3v_tensor_p1
#undef mom_vlasov_M2ij_1x3v_tensor_p1
#undef mom_vlasov_M3ijk_1x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M1i_1x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M2_1x3v_tensor_p1
#undef mom_vlasov_hamil_phase_five_moments_1x3v_tensor_p1
#undef mom_vlasov_hamil_phase_int_five_moments_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M1i_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M2_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M3i_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M2_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_1x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_tensor_p1
#undef mom_vlasov_M0_2x3v_tensor_p1
#undef mom_vlasov_M2ij_2x3v_tensor_p1
#undef mom_vlasov_M3ijk_2x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M1i_2x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M2_2x3v_tensor_p1
#undef mom_vlasov_hamil_phase_five_moments_2x3v_tensor_p1
#undef mom_vlasov_hamil_phase_int_five_moments_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M1i_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M2_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M3i_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M2_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_2x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_tensor_p1
#undef mom_vlasov_M0_3x3v_tensor_p1
#undef mom_vlasov_M2ij_3x3v_tensor_p1
#undef mom_vlasov_M3ijk_3x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M1i_3x3v_tensor_p1
#undef mom_vlasov_hamil_phase_M2_3x3v_tensor_p1
#undef mom_vlasov_hamil_phase_five_moments_3x3v_tensor_p1
#undef mom_vlasov_hamil_phase_int_five_moments_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M1i_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M2_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_M3i_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M2_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_3x3v_tensor_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_tensor_p1

#undef mom_vlasov_M0_1x3v_ser_p1
#undef mom_vlasov_M2ij_1x3v_ser_p1
#undef mom_vlasov_M3ijk_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M1i_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M2_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M3i_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M2_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_1x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_1x3v_ser_p1
#undef mom_vlasov_hamil_phase_M1i_1x3v_ser_p1
#undef mom_vlasov_hamil_phase_M2_1x3v_ser_p1
#undef mom_vlasov_hamil_phase_five_moments_1x3v_ser_p1
#undef mom_vlasov_hamil_phase_int_five_moments_1x3v_ser_p1

#undef mom_vlasov_M0_2x3v_ser_p1
#undef mom_vlasov_M2ij_2x3v_ser_p1
#undef mom_vlasov_M3ijk_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M1i_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M2_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M3i_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M2_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_2x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_2x3v_ser_p1
#undef mom_vlasov_hamil_phase_M1i_2x3v_ser_p1
#undef mom_vlasov_hamil_phase_M2_2x3v_ser_p1
#undef mom_vlasov_hamil_phase_five_moments_2x3v_ser_p1
#undef mom_vlasov_hamil_phase_int_five_moments_2x3v_ser_p1

#undef mom_vlasov_M0_3x3v_ser_p1
#undef mom_vlasov_M2ij_3x3v_ser_p1
#undef mom_vlasov_M3ijk_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M1i_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M2_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_M3i_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_five_moments_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_dense_int_five_moments_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M1i_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M2_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_M3i_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_five_moments_3x3v_ser_p1
#undef mom_vlasov_hamil_vel_sparse_int_five_moments_3x3v_ser_p1
#undef mom_vlasov_hamil_phase_M1i_3x3v_ser_p1
#undef mom_vlasov_hamil_phase_M2_3x3v_ser_p1
#undef mom_vlasov_hamil_phase_five_moments_3x3v_ser_p1
#undef mom_vlasov_hamil_phase_int_five_moments_3x3v_ser_p1

namespace
{

constexpr int MC_FAST_THREADS = 64;

using m0_fn_t = void (*)(const double *, const double *, const int *, const double *, double *);
using m2_fn_t =
  void (*)(const double *, const double *, const int *, const double *, const double *, double *);
using hvel_fn_t =
  void (*)(const double *, const double *, const int *, const double *, const double *, const double *, double *);

template <int CDIM, int VDIM>
__device__ __forceinline__ void
mc_decode_indices(
  const struct gkyl_range &phase_range, const struct gkyl_range &conf_range,
  const struct gkyl_range &vel_range, const struct gkyl_range &hamil_range, unsigned long tid,
  long &lincP, long &lincC, long &vidx, long &hidx
)
{
  constexpr int PDIM = CDIM + VDIM;
  long n = (long)tid;
  int pidx[PDIM];
#pragma unroll
  for (int i = 1; i <= PDIM; ++i) {
    long q = n / phase_range.iac[i];
    n = n % phase_range.iac[i];
    pidx[i - 1] = (int)(q + phase_range.lower[i - 1]);
  }
  lincP = phase_range.ac[0];
#pragma unroll
  for (int i = 0; i < PDIM; ++i) {
    lincP += phase_range.ac[i + 1] * (long)pidx[i];
  }
  lincC = conf_range.ac[0];
#pragma unroll
  for (int i = 0; i < CDIM; ++i) {
    lincC += conf_range.ac[i + 1] * (long)pidx[i];
  }
  vidx = vel_range.ac[0];
  hidx = hamil_range.ac[0];
#pragma unroll
  for (int i = 0; i < VDIM; ++i) {
    vidx += vel_range.ac[i + 1] * (long)pidx[CDIM + i];
    hidx += hamil_range.ac[i + 1] * (long)pidx[CDIM + i];
  }
}

template <int CDIM, int VDIM, int NC_OUT, m0_fn_t KERN>
__global__ static void
mc_m0_cu_ker(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  __shared__ double s_mom[MC_FAST_THREADS * NC_OUT];
  double *momLocal = &s_mom[threadIdx.x * NC_OUT];
  const struct mom_type_vlasov *mv = container_of(mcalc->momt, struct mom_type_vlasov, momt);

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < phase_range.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    long lincP, lincC, vidx, hidx;
    mc_decode_indices<CDIM, VDIM>(
      phase_range, conf_range, mv->vel_range, mv->hamil_range, tid, lincP, lincC, vidx, hidx
    );
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      momLocal[k] = 0.0;
    }
    KERN(nullptr, mcalc->grid.dx, nullptr, fptr, momLocal);
    double *mptr = (double *)gkyl_array_fetch(mout, lincC);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}

template <int CDIM, int VDIM, int NC_OUT, m2_fn_t KERN>
__global__ static void
mc_m2_cu_ker(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  __shared__ double s_mom[MC_FAST_THREADS * NC_OUT];
  double *momLocal = &s_mom[threadIdx.x * NC_OUT];
  const struct mom_type_vlasov *mv = container_of(mcalc->momt, struct mom_type_vlasov, momt);

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < phase_range.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    long lincP, lincC, vidx, hidx;
    mc_decode_indices<CDIM, VDIM>(
      phase_range, conf_range, mv->vel_range, mv->hamil_range, tid, lincP, lincC, vidx, hidx
    );
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    const double *hptr = (const double *)gkyl_array_cfetch(mv->hamil, hidx);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      momLocal[k] = 0.0;
    }
    KERN(nullptr, mcalc->grid.dx, nullptr, hptr, fptr, momLocal);
    double *mptr = (double *)gkyl_array_fetch(mout, lincC);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}

template <int CDIM, int VDIM, int NC_OUT, hvel_fn_t KERN>
__global__ static void
mc_hvel_cu_ker(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  __shared__ double s_mom[MC_FAST_THREADS * NC_OUT];
  double *momLocal = &s_mom[threadIdx.x * NC_OUT];
  const struct mom_type_vlasov *mv = container_of(mcalc->momt, struct mom_type_vlasov, momt);

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < phase_range.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    long lincP, lincC, vidx, hidx;
    mc_decode_indices<CDIM, VDIM>(
      phase_range, conf_range, mv->vel_range, mv->hamil_range, tid, lincP, lincC, vidx, hidx
    );
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    const double *jptr = mv->jacob_vel ? (const double *)gkyl_array_cfetch(mv->jacob_vel, vidx) :
                                         nullptr;
    const double *hptr = (const double *)gkyl_array_cfetch(mv->hamil, hidx);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      momLocal[k] = 0.0;
    }
    KERN(nullptr, mcalc->grid.dx, nullptr, jptr, hptr, fptr, momLocal);
    double *mptr = (double *)gkyl_array_fetch(mout, lincC);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}

template <int CDIM, int VDIM, int NC_OUT, m0_fn_t KERN>
static void
mc_advance_m0(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (phase_range->volume == 0) {
    return;
  }
  long nblk = (phase_range->volume + MC_FAST_THREADS - 1) / MC_FAST_THREADS;
  int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  mc_m0_cu_ker<CDIM, VDIM, NC_OUT, KERN><<<nblocks, MC_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev
  );
}

template <int CDIM, int VDIM, int NC_OUT, m2_fn_t KERN>
static void
mc_advance_m2(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (phase_range->volume == 0) {
    return;
  }
  long nblk = (phase_range->volume + MC_FAST_THREADS - 1) / MC_FAST_THREADS;
  int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  mc_m2_cu_ker<CDIM, VDIM, NC_OUT, KERN><<<nblocks, MC_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev
  );
}

template <int CDIM, int VDIM, int NC_OUT, hvel_fn_t KERN>
static void
mc_advance_hvel(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (phase_range->volume == 0) {
    return;
  }
  long nblk = (phase_range->volume + MC_FAST_THREADS - 1) / MC_FAST_THREADS;
  int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  mc_hvel_cu_ker<CDIM, VDIM, NC_OUT, KERN>
    <<<nblocks, MC_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
      mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev
    );
}

} // namespace

extern "C" mom_calc_advance_cu_t
gkyl_mom_calc_select_fast_cu(const struct gkyl_mom_type *momt)
{
  if (momt == nullptr || momt->ref_count.free != gkyl_mom_vlasov_free) {
    return nullptr;
  }
  const struct mom_type_vlasov *mv = container_of(momt, struct mom_type_vlasov, momt);
  if ((mv->phase_ktype != GKYL_BASIS_MODAL_SERENDIPITY && mv->phase_ktype != GKYL_BASIS_MODAL_TENSOR
      ) ||
      mv->momt.poly_order != 1) {
    return nullptr;
  }
  const bool tensor = (mv->phase_ktype == GKYL_BASIS_MODAL_TENSOR);
  if (mv->model_id == GKYL_MODEL_TRIAD_GR || mv->jacob_pos != nullptr) {
    return nullptr;
  }
  const int cdim = mv->momt.cdim;
  const int vdim = mv->momt.pdim - cdim;
  if (vdim != 3 || cdim < 1 || cdim > 3) {
    return nullptr;
  }

  if (mv->is_integrated) {
    if (mv->mom_id != GKYL_F_MOMENT_M0M1M2 || mv->hamil_id == GKYL_HAMIL_PHASE ||
        mv->jacob_vel == nullptr) {
      return nullptr;
    }
    const bool sparse = (mv->hamil_id == GKYL_HAMIL_VEL_SPARSE);
    if (tensor) {
      if (!sparse) {
        return nullptr;
      }
      if (cdim == 1) {
        return mc_advance_hvel<1, 3, 5, mc_fast_hvs_i5m_1x3v_tensor_p1>;
      }
      if (cdim == 2) {
        return mc_advance_hvel<2, 3, 5, mc_fast_hvs_i5m_2x3v_tensor_p1>;
      }
      return mc_advance_hvel<3, 3, 5, mc_fast_hvs_i5m_3x3v_tensor_p1>;
    }
    if (cdim == 1) {
      return sparse ? mc_advance_hvel<1, 3, 5, mc_fast_hvs_i5m_1x3v_ser_p1> :
                      mc_advance_hvel<1, 3, 5, mc_fast_hvd_i5m_1x3v_ser_p1>;
    }
    if (cdim == 2) {
      return sparse ? mc_advance_hvel<2, 3, 5, mc_fast_hvs_i5m_2x3v_ser_p1> :
                      mc_advance_hvel<2, 3, 5, mc_fast_hvd_i5m_2x3v_ser_p1>;
    }
    return sparse ? mc_advance_hvel<3, 3, 5, mc_fast_hvs_i5m_3x3v_ser_p1> :
                    mc_advance_hvel<3, 3, 5, mc_fast_hvd_i5m_3x3v_ser_p1>;
  }

  if (mv->mom_id == GKYL_F_MOMENT_M0) {
    if (tensor) {
      if (cdim == 1) {
        return mc_advance_m0<1, 3, 2, mc_fast_M0_1x3v_tensor_p1>;
      }
      if (cdim == 2) {
        return mc_advance_m0<2, 3, 4, mc_fast_M0_2x3v_tensor_p1>;
      }
      return mc_advance_m0<3, 3, 8, mc_fast_M0_3x3v_tensor_p1>;
    }
    if (cdim == 1) {
      return mc_advance_m0<1, 3, 2, mc_fast_M0_1x3v_ser_p1>;
    }
    if (cdim == 2) {
      return mc_advance_m0<2, 3, 4, mc_fast_M0_2x3v_ser_p1>;
    }
    return mc_advance_m0<3, 3, 8, mc_fast_M0_3x3v_ser_p1>;
  }

  if (mv->hamil_id == GKYL_HAMIL_PHASE) {
    return nullptr;
  }
  const bool sparse = (mv->hamil_id == GKYL_HAMIL_VEL_SPARSE);

  if (mv->mom_id == GKYL_F_MOMENT_M2 || mv->mom_id == GKYL_F_MOMENT_ENERGY) {
    if (tensor) {
      if (!sparse) {
        return nullptr;
      }
      if (cdim == 1) {
        return mc_advance_m2<1, 3, 2, mc_fast_hvs_M2_1x3v_tensor_p1>;
      }
      if (cdim == 2) {
        return mc_advance_m2<2, 3, 4, mc_fast_hvs_M2_2x3v_tensor_p1>;
      }
      return mc_advance_m2<3, 3, 8, mc_fast_hvs_M2_3x3v_tensor_p1>;
    }
    if (cdim == 1) {
      return sparse ? mc_advance_m2<1, 3, 2, mc_fast_hvs_M2_1x3v_ser_p1> :
                      mc_advance_m2<1, 3, 2, mc_fast_hvd_M2_1x3v_ser_p1>;
    }
    if (cdim == 2) {
      return sparse ? mc_advance_m2<2, 3, 4, mc_fast_hvs_M2_2x3v_ser_p1> :
                      mc_advance_m2<2, 3, 4, mc_fast_hvd_M2_2x3v_ser_p1>;
    }
    return sparse ? mc_advance_m2<3, 3, 8, mc_fast_hvs_M2_3x3v_ser_p1> :
                    mc_advance_m2<3, 3, 8, mc_fast_hvd_M2_3x3v_ser_p1>;
  }

  if (mv->jacob_vel == nullptr) {
    return nullptr;
  }

  if (mv->mom_id == GKYL_F_MOMENT_M1 || mv->mom_id == GKYL_F_MOMENT_M1_FROM_H) {
    if (tensor) {
      if (!sparse) {
        return nullptr;
      }
      if (cdim == 1) {
        return mc_advance_hvel<1, 3, 6, mc_fast_hvs_M1i_1x3v_tensor_p1>;
      }
      if (cdim == 2) {
        return mc_advance_hvel<2, 3, 12, mc_fast_hvs_M1i_2x3v_tensor_p1>;
      }
      return mc_advance_hvel<3, 3, 24, mc_fast_hvs_M1i_3x3v_tensor_p1>;
    }
    if (cdim == 1) {
      return sparse ? mc_advance_hvel<1, 3, 6, mc_fast_hvs_M1i_1x3v_ser_p1> :
                      mc_advance_hvel<1, 3, 6, mc_fast_hvd_M1i_1x3v_ser_p1>;
    }
    if (cdim == 2) {
      return sparse ? mc_advance_hvel<2, 3, 12, mc_fast_hvs_M1i_2x3v_ser_p1> :
                      mc_advance_hvel<2, 3, 12, mc_fast_hvd_M1i_2x3v_ser_p1>;
    }
    return sparse ? mc_advance_hvel<3, 3, 24, mc_fast_hvs_M1i_3x3v_ser_p1> :
                    mc_advance_hvel<3, 3, 24, mc_fast_hvd_M1i_3x3v_ser_p1>;
  }

  if (mv->mom_id == GKYL_F_MOMENT_M0M1M2) {
    if (tensor) {
      if (!sparse) {
        return nullptr;
      }
      if (cdim == 1) {
        return mc_advance_hvel<1, 3, 10, mc_fast_hvs_5m_1x3v_tensor_p1>;
      }
      if (cdim == 2) {
        return mc_advance_hvel<2, 3, 20, mc_fast_hvs_5m_2x3v_tensor_p1>;
      }
      return mc_advance_hvel<3, 3, 40, mc_fast_hvs_5m_3x3v_tensor_p1>;
    }
    if (cdim == 1) {
      return sparse ? mc_advance_hvel<1, 3, 10, mc_fast_hvs_5m_1x3v_ser_p1> :
                      mc_advance_hvel<1, 3, 10, mc_fast_hvd_5m_1x3v_ser_p1>;
    }
    if (cdim == 2) {
      return sparse ? mc_advance_hvel<2, 3, 20, mc_fast_hvs_5m_2x3v_ser_p1> :
                      mc_advance_hvel<2, 3, 20, mc_fast_hvd_5m_2x3v_ser_p1>;
    }
    return sparse ? mc_advance_hvel<3, 3, 40, mc_fast_hvs_5m_3x3v_ser_p1> :
                    mc_advance_hvel<3, 3, 40, mc_fast_hvd_5m_3x3v_ser_p1>;
  }

  return nullptr;
}
