// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_canonical_pb_vars.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_eqn_type.h>
#include <gkyl_mom_type.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov_hyb_p1_priv.h>
#include <gkyl_mom_vlasov_lowd_ser_p2_priv.h>
#include <gkyl_mom_vlasov_ser_p2_priv.h>
#include <gkyl_range.h>

struct gkyl_vlasov_lte_moments {
  struct gkyl_basis conf_basis; // Configuration-space basis
  struct gkyl_basis phase_basis; // Phase-space basis
  int num_conf_basis; // Number of configuration-space basis functions
  int vdim; // Number of velocity dimensions
  enum gkyl_model_id model_id; // Enum identifier for model type (e.g., SR, see gkyl_eqn_type.h)
  bool
    use_extended_hamil_def; // can-pb quantity: Determines if we are using an extended can-pb hamiltonian

  struct gkyl_array *M0;
  struct gkyl_array *M1i;
  struct gkyl_array *V_drift;
  struct gkyl_array *V_drift_dot_M1i;
  struct gkyl_array *pressure;
  struct gkyl_array *temperature;
  struct gkyl_dg_bin_op_mem *mem;

  struct gkyl_mom_calc *M0_calc;
  struct gkyl_mom_calc *M1i_calc;
  struct gkyl_mom_calc *Pcalc;

  bool use_ser_p2_fast; // Direct non-RDC CUDA 1x3v/2x3v ser p=2 moment fast path.
  bool use_lowd_ser_p2_fast; // Direct non-RDC CUDA 1x2v/2x2v ser p=2 moment fast path.
  struct gkyl_mom_vlasov_ser_p2_cfg ser_p2_m0;
  struct gkyl_mom_vlasov_ser_p2_cfg ser_p2_m1;
  struct gkyl_mom_vlasov_ser_p2_cfg ser_p2_m2;
  struct gkyl_mom_vlasov_lowd_ser_p2_cfg lowd_ser_p2_m0;
  struct gkyl_mom_vlasov_lowd_ser_p2_cfg lowd_ser_p2_m1;
  struct gkyl_mom_vlasov_lowd_ser_p2_cfg lowd_ser_p2_m2;
  const struct gkyl_vlasov_velocity_map *ser_p2_vel_map;
  struct gkyl_array *ser_p2_hamil;

  // Direct non-RDC CUDA hybrid p=1 (conf p=1, vel p=2) M0 moment fast path.
  bool use_hyb_p1; // True when the hybrid p=1 M0 fast path is active.
  struct gkyl_mom_vlasov_hyb_p1_cfg hyb_p1_m0;

  union {
    // special relativistic Vlasov-Maxwell model
    struct {
      struct gkyl_array *V_drift_sq;
      struct gkyl_array *GammaV;
      struct gkyl_array *GammaV_sq;
      struct gkyl_array *hamil;
      struct gkyl_array *gamma_inv;
      struct gkyl_dg_calc_sr_vars *sr_vars;
    };
    // canonical-pb model
    struct {
      struct gkyl_array *energy_moment;
      struct gkyl_array *h_ij;
      struct gkyl_array *h_ij_inv;
      struct gkyl_array *det_h;
      struct gkyl_dg_calc_canonical_pb_vars *can_pb_vars;
      struct gkyl_array *M1i_cov;
      struct gkyl_array *V_drift_cov;
      struct gkyl_array *M0_V;
      struct gkyl_array *effective_potential;
    };
  };
};
