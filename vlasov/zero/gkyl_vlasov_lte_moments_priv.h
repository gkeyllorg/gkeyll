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
#include <gkyl_range.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of configuration-space Gauss-Legendre nodes of a cell (3x, polynomial order 2).
#define VLASOV_LTE_MOMENTS_MAX_CONF_QUAD 27

struct gkyl_vlasov_lte_moments;

// Rest-frame LTE moments (n, u_i, T/m) of the relativistic distribution from its moments.
typedef void (*vlasov_lte_moments_sr_t)(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *moms_out
);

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

  union {
    // special relativistic Vlasov-Maxwell model
    struct {
      struct gkyl_array *V_drift_sq;
      struct gkyl_array *GammaV;
      struct gkyl_array *GammaV_sq;
      struct gkyl_array *hamil;
      struct gkyl_array *gamma_inv;
      struct gkyl_dg_calc_sr_vars *sr_vars;
      // The SR LTE moments: from the lab-frame conserved moments (Landau matching) or from the
      // number four-current and the rest-frame pressure (Eckart; the triad GR model and the GPU).
      vlasov_lte_moments_sr_t sr_moms;
      // Landau matching: the conserved densities (N^0, int p f, int gamma f) and their inversion
      // at the configuration-space Gauss-Legendre nodes with the exact Maxwell-Juttner (Synge)
      // gas of the velocity dimension.
      struct gkyl_mom_calc *five_moms_calc; // Updater of the conserved densities.
      struct gkyl_array *five_moms; // N^0, int p f (vdim components), int gamma f.
      struct gkyl_array *moms_landau; // LTE moments, for the density moment alone.
      struct sr_euler_eos eos; // Equation of state of the Maxwell-Juttner gas.
      int num_conf_quad; // Configuration-space Gauss-Legendre nodes of a cell.
      double conf_quad_w[VLASOV_LTE_MOMENTS_MAX_CONF_QUAD]; // Weights of the nodes.
      double *conf_basis_at_ords; // Basis functions at the nodes (num_conf_quad x num_conf_basis).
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

/**
 * Rest-frame LTE moments of one cell by Landau matching: the Maxwell-Juttner distribution with the
 * lab-frame density N^0, momentum density int p f and energy int gamma f of the cell, at each
 * configuration-space Gauss-Legendre node, projected on the basis. At a node the conserved state
 * [D, S, tau] = [N^0, int p f, int (gamma - 1) f] is inverted with the equation of state of the gas
 * (gkyl_wv_sr_euler_priv.h): n is the rest-frame density, u_i the spatial four-velocity and T/m
 * = Theta. A node with N^0 <= 0 gives n = N^0, u = 0 and T/m = 0 (dropped by the correction).
 *
 * @param up LTE moments updater.
 * @param five_moms Expansions of N^0, int p f (vdim blocks) and int gamma f.
 * @param moms Output expansions (n, u_i, T/m).
 */
GKYL_CU_DH static inline void
vlasov_lte_moments_sr_landau_cell(
  const struct gkyl_vlasov_lte_moments *up, const double *five_moms, double *moms
)
{
  int nc = up->num_conf_basis, vdim = up->vdim, nq = up->num_conf_quad;
  const double *m0 = &five_moms[0], *pmom = &five_moms[nc], *energy = &five_moms[(vdim + 1) * nc];
  for (int k = 0; k < (vdim + 2) * nc; ++k) {
    moms[k] = 0.0;
  }
  for (int n = 0; n < nq; ++n) {
    const double *b = &up->conf_basis_at_ords[n * nc];
    double q[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, e = 0.0;
    for (int k = 0; k < nc; ++k) {
      q[0] += m0[k] * b[k];
      for (int d = 0; d < vdim; ++d) {
        q[1 + d] += pmom[d * nc + k] * b[k];
      }
      e += energy[k] * b[k];
    }
    q[4] = e - q[0];
    double vals[GKYL_MAX_VDIM + 2] = {q[0], 0.0, 0.0, 0.0, 0.0};
    if (q[0] > 0.0) {
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&up->eos, q, &prim);
      vals[0] = prim.rho;
      for (int d = 0; d < vdim; ++d) {
        vals[1 + d] = prim.u[d];
      }
      vals[vdim + 1] = prim.theta;
    }
    double w = up->conf_quad_w[n];
    for (int c = 0; c < vdim + 2; ++c) {
      for (int k = 0; k < nc; ++k) {
        moms[c * nc + k] += w * vals[c] * b[k];
      }
    }
  }
}
