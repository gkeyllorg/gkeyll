// Private header: not for direct use
#pragma once

#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define DG_CALC_SR_FLUID_VARS_MAX_NODES 8

typedef void (*sr_fluid_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
typedef int (*sr_fluid_vars_positivity_t)(double eps, double *GKYL_RESTRICT fluid);

// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const sr_fluid_vars_nodal_t sr_fluid_vars_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const sr_fluid_vars_nodal_t sr_fluid_vars_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};
GKYL_CU_D static const sr_fluid_vars_positivity_t sr_fluid_vars_positivity_kernels[3] = {
  fluid_vars_sr_positivity_1x_ser_p1, fluid_vars_sr_positivity_2x_ser_p1,
  fluid_vars_sr_positivity_3x_ser_p1
};

struct gkyl_dg_calc_sr_fluid_vars {
  const struct gkyl_wv_eqn *wv_eqn; // SR Euler wave equation object (acquired).
  struct sr_euler_eos eos; // Its equation of state.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  sr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  sr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  sr_fluid_vars_positivity_t positivity; // Vertex positivity limiter.
};

/**
 * Recovered primitive variables of the state of a cell at its interior Gauss-Legendre nodes.
 *
 * @param up Updater.
 * @param fluid State of the cell [D, S_x, S_y, S_z, tau] (5 expansions).
 * @param qnodal On output, the node values of the state (5 blocks of num_nodes).
 * @param prim On output, the primitive variables of each node.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_cell_prim(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *fluid, double *qnodal,
  struct sr_euler_prim *prim
)
{
  int nn = up->num_nodes;
  for (int m = 0; m < 5; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[5] = {
      qnodal[n], qnodal[nn + n], qnodal[2 * nn + n], qnodal[3 * nn + n], qnodal[4 * nn + n]
    };
    sr_euler_prim_vars(&up->eos, q, &prim[n]);
  }
}
