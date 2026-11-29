// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_canonical_pb_vars.h>
#include <gkyl_eqn_type.h>
#include <gkyl_mom_type.h>
#include <gkyl_mom_calc.h>
#include <gkyl_range.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of configuration-space Gauss-Legendre nodes of a cell (3x, polynomial order 2).
#define VLASOV_LTE_MOMENTS_MAX_CONF_QUAD 27

// LTE moments of a node: non-relativistic, canonical-PB or relativistic (Landau matching).
enum vlasov_lte_node_kind { VLASOV_LTE_NODE_NR, VLASOV_LTE_NODE_CANONICAL_PB, VLASOV_LTE_NODE_SR };

struct gkyl_vlasov_lte_moments;

// LTE moments (n, V_drift, T/m) from the five moments {int f, int p f, int H f} of the updater.
typedef void (*vlasov_lte_moments_from_five_t)(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
);

// LTE density of a distribution function.
typedef void (*vlasov_lte_density_t)(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *density
);

// Ratio of the target density to a density, in place.
typedef void (*vlasov_lte_density_ratio_t)(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
);

struct gkyl_vlasov_lte_moments {
  struct gkyl_basis conf_basis; // Configuration-space basis
  struct gkyl_basis phase_basis; // Phase-space basis
  int num_conf_basis; // Number of configuration-space basis functions
  int vdim; // Number of velocity dimensions
  enum gkyl_model_id model_id; // Enum identifier for model type (e.g., SR, see gkyl_eqn_type.h)
  bool use_extended_hamil_def; // Canonical-PB: extended Hamiltonian with an effective potential
  bool use_gpu; // Whether the arrays are on the device

  // The five moments {int f, int p f, int H f} (p the velocity coordinate, H the Hamiltonian of
  // the moments), and the density moment int f alone.
  struct gkyl_mom_calc *five_moms_calc;
  struct gkyl_array *five_moms;
  struct gkyl_mom_calc *M0_calc;

  // Configuration-space Gauss-Legendre nodes (poly_order + 1 per direction): the weights and the
  // basis functions there (num_conf_basis components per node), on the device when use_gpu.
  int num_conf_quad;
  struct gkyl_array *conf_quad_w;
  struct gkyl_array *conf_basis_at_ords;

  // Weak reduction of the five moments (polynomial order > 1, non-relativistic and canonical-PB).
  struct gkyl_array *M0;
  struct gkyl_array *M1i;
  struct gkyl_array *energy;
  struct gkyl_array *V_drift;
  struct gkyl_array *V_drift_dot_M1i;
  struct gkyl_array *pressure;
  struct gkyl_array *temperature;
  struct gkyl_array *M0_V; // Canonical-PB extended Hamiltonian: n Phi.
  struct gkyl_array *M0_A; // Canonical-PB extended Hamiltonian: n A_i.
  struct gkyl_dg_bin_op_mem *mem;

  // Density correction: the density of f, then the ratio of the target density to it, and the LTE
  // moments of f for the relativistic density.
  struct gkyl_array *density_ratio;
  struct gkyl_array *moms_lte;

  vlasov_lte_moments_from_five_t moms_from_five; // Model and polynomial-order dependent.
  vlasov_lte_density_t density; // Model dependent.
  vlasov_lte_density_ratio_t density_ratio_func; // Polynomial-order dependent.
  enum vlasov_lte_node_kind node_kind; // LTE moments at the nodes.

  // Relativistic: the equation of state of the Maxwell-Juttner (Synge) gas of the velocity
  // dimension; with use_gpu its table pointers are to the copies in eos_tables_dev.
  struct sr_euler_eos eos;
  double *eos_tables_dev[5];

  // Canonical-PB: inverse metric (upper triangle), and the background flows A_i (covariant) and the
  // effective potential Phi of an extended Hamiltonian.
  struct gkyl_array *h_ij_inv;
  struct gkyl_array *background_flows;
  struct gkyl_array *effective_potential;
  struct gkyl_dg_calc_canonical_pb_vars *can_pb_vars;
};

/**
 * LTE moments (n, u_i, T/m) of one cell from its five moments {int f, int p f, int H f} at each
 * configuration-space Gauss-Legendre node, projected on the basis by the same quadrature. At a
 * node with density N > 0:
 * - non-relativistic: n = N, u_i = P_i/n and T/m = (2 E/n - |u|^2)/vdim;
 * - canonical-PB: P_i is the canonical (covariant) momentum, u_i = P_i/n - A_i (the drift relative
 *   to the background flow A_i of an extended Hamiltonian, H = h^{ij} (p_i - A_i)(p_j - A_j)/2 +
 *   Phi) and T/m = (2 E/n - h^{ij} u_i u_j - 2 Phi)/vdim, with the inverse metric h^{ij}, A_i and
 *   the effective potential Phi at the node (A_i = Phi = 0 without an extended Hamiltonian);
 * - relativistic: the Maxwell-Juttner distribution with the lab-frame density, momentum and energy
 *   (Landau matching): [D, S, tau] = [N, P, E - N] is inverted with the equation of state
 *   (gkyl_wv_sr_euler_priv.h), n is the rest-frame density, u_i the spatial four-velocity and
 *   T/m = Theta.
 * A node with N <= 0 gives n = N, u = 0 and T/m = 0 (dropped by the correction).
 *
 * @param kind Kind of LTE moments.
 * @param nc Number of configuration-space basis functions.
 * @param vdim Number of velocity dimensions.
 * @param nq Number of nodes.
 * @param w Weights of the nodes.
 * @param b Basis functions at the nodes (nq x nc).
 * @param eos Equation of state (relativistic).
 * @param five Expansions of int f, int p f (vdim blocks) and int H f.
 * @param h_inv Expansions of the inverse metric, upper triangle (canonical-PB; NULL otherwise).
 * @param flows Expansions of the background flows A_i (canonical-PB extended Hamiltonian; NULL
 *   otherwise).
 * @param phi Expansion of the effective potential (canonical-PB extended Hamiltonian; NULL
 *   otherwise).
 * @param moms Output expansions (n, u_i, T/m).
 */
GKYL_CU_DH static inline void
vlasov_lte_moments_node_cell(
  enum vlasov_lte_node_kind kind, int nc, int vdim, int nq, const double *w, const double *b,
  const struct sr_euler_eos *eos, const double *five, const double *h_inv, const double *flows,
  const double *phi, double *moms
)
{
  for (int k = 0; k < (vdim + 2) * nc; ++k) {
    moms[k] = 0.0;
  }
  for (int n = 0; n < nq; ++n) {
    const double *bq = &b[n * nc];
    double q[GKYL_MAX_VDIM + 2] = {0.0};
    for (int c = 0; c < vdim + 2; ++c) {
      for (int k = 0; k < nc; ++k) {
        q[c] += five[c * nc + k] * bq[k];
      }
    }
    double vals[GKYL_MAX_VDIM + 2] = {q[0], 0.0, 0.0, 0.0, 0.0};
    if (q[0] > 0.0) {
      double e = q[vdim + 1];
      switch (kind) {
        case VLASOV_LTE_NODE_NR: {
          double u2 = 0.0;
          for (int d = 0; d < vdim; ++d) {
            vals[1 + d] = q[1 + d] / q[0];
            u2 += vals[1 + d] * vals[1 + d];
          }
          vals[vdim + 1] = (2.0 * e / q[0] - u2) / vdim;
        } break;
        case VLASOV_LTE_NODE_CANONICAL_PB: {
          for (int d = 0; d < vdim; ++d) {
            double aq = 0.0;
            if (flows) {
              for (int k = 0; k < nc; ++k) {
                aq += flows[d * nc + k] * bq[k];
              }
            }
            vals[1 + d] = q[1 + d] / q[0] - aq;
          }
          // h^{ij} u_i u_j from the upper triangle (xx, xy, xz, yy, yz, zz).
          double huu = 0.0;
          for (int i = 0; i < vdim; ++i) {
            for (int j = i; j < vdim; ++j) {
              double hq = 0.0;
              for (int k = 0; k < nc; ++k) {
                hq += h_inv[(i * vdim - i * (i - 1) / 2 + j - i) * nc + k] * bq[k];
              }
              huu += (i == j ? 1.0 : 2.0) * hq * vals[1 + i] * vals[1 + j];
            }
          }
          double phiq = 0.0;
          if (phi) {
            for (int k = 0; k < nc; ++k) {
              phiq += phi[k] * bq[k];
            }
          }
          vals[vdim + 1] = (2.0 * e / q[0] - huu - 2.0 * phiq) / vdim;
        } break;
        case VLASOV_LTE_NODE_SR: {
          double qs[5] = {q[0], 0.0, 0.0, 0.0, e - q[0]};
          for (int d = 0; d < vdim; ++d) {
            qs[1 + d] = q[1 + d];
          }
          struct sr_euler_prim prim;
          sr_euler_prim_vars(eos, qs, &prim);
          vals[0] = prim.rho;
          for (int d = 0; d < vdim; ++d) {
            vals[1 + d] = prim.u[d];
          }
          vals[vdim + 1] = prim.theta;
        } break;
      }
    }
    for (int c = 0; c < vdim + 2; ++c) {
      for (int k = 0; k < nc; ++k) {
        moms[c * nc + k] += w[n] * vals[c] * bq[k];
      }
    }
  }
}

/**
 * Ratio of a target density to a density at each configuration-space Gauss-Legendre node of one
 * cell, projected on the basis by the same quadrature.
 *
 * @param nc Number of configuration-space basis functions.
 * @param nq Number of nodes.
 * @param w Weights of the nodes.
 * @param b Basis functions at the nodes (nq x nc).
 * @param n_target Expansion of the target density.
 * @param ratio On input the expansion of the density, on output that of the ratio.
 */
GKYL_CU_DH static inline void
vlasov_lte_density_ratio_node_cell(
  int nc, int nq, const double *w, const double *b, const double *n_target, double *ratio
)
{
  double r[VLASOV_LTE_MOMENTS_MAX_CONF_QUAD];
  for (int n = 0; n < nq; ++n) {
    double nt = 0.0, nf = 0.0;
    for (int k = 0; k < nc; ++k) {
      nt += n_target[k] * b[n * nc + k];
      nf += ratio[k] * b[n * nc + k];
    }
    r[n] = nt / nf;
  }
  for (int k = 0; k < nc; ++k) {
    ratio[k] = 0.0;
    for (int n = 0; n < nq; ++n) {
      ratio[k] += w[n] * r[n] * b[n * nc + k];
    }
  }
}

/**
 * LTE moments at the nodes of every cell of the range (device).
 *
 * @param up LTE moments updater.
 * @param conf_local Configuration-space range.
 * @param moms_out Output LTE moments (n, V_drift, T/m).
 */
void vlasov_lte_moments_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
);

/**
 * Density ratio at the nodes of every cell of the range (device).
 *
 * @param up LTE moments updater.
 * @param conf_local Configuration-space range.
 * @param moms_target Target LTE moments; the density is the first component.
 * @param ratio On input the density, on output the ratio.
 */
void vlasov_lte_density_ratio_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
);
