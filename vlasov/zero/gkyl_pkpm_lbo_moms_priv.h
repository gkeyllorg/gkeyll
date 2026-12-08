// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>

struct gkyl_pkpm_lbo_moms {
  int cdim; // configuration-space dimension
  int num_nodes; // number of nodes (and of p=1 basis functions) per cell
  double vel_bounds[2]; // lower and upper bound of the (physical) velocity grid
  double edge_jacob_inv[2]; // one over the velocity Jacobian of the lowest and highest cell
  double edge_modes[2][PKPM_NUM_VEL_MODES]; // velocity modes at the lower and upper edge of a cell
  int vdim; // velocity-space dimension
  dg_conf_nodal_kern_t conf_to_nodal; // expansion to node values
  dg_conf_nodal_kern_t phase_to_nodal; // phase-space expansion (one block) to its nodal form

  uint32_t flags;
  struct gkyl_pkpm_lbo_moms *on_dev; // pointer to itself or device data
};

// F at a velocity edge of a cell at each node, from the nodal form of its leading block,
// fnodal[q*3 + j]: the three velocity modes times their values edge_modes at that edge, over
// the velocity Jacobian of the cell.
GKYL_CU_DH static inline void
pkpm_lbo_moms_edge_values(
  int num_nodes, const double *edge_modes, double jacob_inv, const double *fnodal, double *edge
)
{
  for (int q = 0; q < num_nodes; ++q) {
    const double *mode = &fnodal[q * PKPM_NUM_VEL_MODES];
    edge[q] =
      jacob_inv * (edge_modes[0] * mode[0] + edge_modes[1] * mode[1] + edge_modes[2] * mode[2]);
  }
}

// The primitive moments [u, vtsq] at the nodes of one configuration cell, from its moments
// [M0, M2, M0_G, M1, ...] and the distributions (expansions) in the lowest and in the highest
// velocity cell of its column, of which the leading block F is converted to the nodal form here.
GKYL_CU_DH static inline void
pkpm_lbo_moms_cell(
  const struct gkyl_pkpm_lbo_moms *up, const double *moms, const double *fin_lower,
  const double *fin_upper, double *GKYL_RESTRICT prim_moms
)
{
  int num_nodes = up->num_nodes;
  double w_lower = up->vel_bounds[0], w_upper = up->vel_bounds[1];

  // [M0, M2, M0_G, M1] at the nodes
  double m0[PKPM_MAX_CONF_BASIS], m2[PKPM_MAX_CONF_BASIS];
  double m0_g[PKPM_MAX_CONF_BASIS], m1[PKPM_MAX_CONF_BASIS];
  up->conf_to_nodal(&moms[0], m0);
  up->conf_to_nodal(&moms[num_nodes], m2);
  up->conf_to_nodal(&moms[2 * num_nodes], m0_g);
  up->conf_to_nodal(&moms[3 * num_nodes], m1);

  // the nodal form of the leading block, F, in the two cells
  double fnodal_lower[PKPM_MAX_PHASE_BASIS], fnodal_upper[PKPM_MAX_PHASE_BASIS];
  up->phase_to_nodal(fin_lower, fnodal_lower);
  up->phase_to_nodal(fin_upper, fnodal_upper);

  // F at the two edges of the velocity grid at the nodes
  double f_lower[PKPM_MAX_CONF_BASIS], f_upper[PKPM_MAX_CONF_BASIS];
  pkpm_lbo_moms_edge_values(
    num_nodes, up->edge_modes[0], up->edge_jacob_inv[0], fnodal_lower, f_lower
  );
  pkpm_lbo_moms_edge_values(
    num_nodes, up->edge_modes[1], up->edge_jacob_inv[1], fnodal_upper, f_upper
  );

  for (int q = 0; q < num_nodes; ++q) {
    double corr_m = f_upper[q] - f_lower[q];
    double corr_e = w_upper * f_upper[q] - w_lower * f_lower[q];
    double energy = m2[q] + 2.0 * m0_g[q];
    double diag = 3.0 * m0[q] - corr_e;
    double det = m0[q] * diag + corr_m * m1[q];
    prim_moms[q] = (m1[q] * diag + corr_m * energy) / det;
    prim_moms[num_nodes + q] = (m0[q] * energy - m1[q] * m1[q]) / det;
  }
}

// Set the kernels of the updater (the device copy sets its own in a device kernel).
GKYL_CU_D static void
pkpm_lbo_moms_choose_kernels(struct gkyl_pkpm_lbo_moms *up)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->phase_to_nodal = dg_conf_nodal_phase_to_nodal_kernels[up->cdim - 1].kernels[up->vdim - 1];
}

/**
 * Sizes and constants of the updater (shared by the host and device constructors); the kernels
 * are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_lbo_moms_setup(struct gkyl_pkpm_lbo_moms *up, const struct gkyl_pkpm_lbo_moms_inp *inp);
