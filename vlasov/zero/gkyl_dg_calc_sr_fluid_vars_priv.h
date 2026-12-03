// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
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

  uint32_t flags;
  struct gkyl_dg_calc_sr_fluid_vars *on_dev; // pointer to itself or device data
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

// Primitive variables [v_x, v_y, v_z, p, cs^2] at the interior nodes of a cell from its state.
GKYL_CU_DH static inline void
sr_fluid_vars_advance_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *fluid, double *GKYL_RESTRICT prim
)
{
  int nn = up->num_nodes;
  double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim pn[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  sr_fluid_vars_cell_prim(up, fluid, qnodal, pn);
  for (int n = 0; n < nn; ++n) {
    double winv = 1.0 / pn[n].w;
    prim[n] = pn[n].u[0] * winv;
    prim[nn + n] = pn[n].u[1] * winv;
    prim[2 * nn + n] = pn[n].u[2] * winv;
    prim[3 * nn + n] = pn[n].rho * pn[n].theta;
    prim[4 * nn + n] = pn[n].cs2;
  }
}

// Expansions of [rho, v_x, v_y, v_z, p] of a cell from its state.
GKYL_CU_DH static inline void
sr_fluid_vars_prim_out_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *fluid, double *GKYL_RESTRICT prim_out
)
{
  int nn = up->num_nodes;
  double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim pn[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  sr_fluid_vars_cell_prim(up, fluid, qnodal, pn);

  // Node values of [rho, v_x, v_y, v_z, p], then their expansions.
  double vnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    double winv = 1.0 / pn[n].w;
    vnodal[n] = pn[n].rho;
    vnodal[nn + n] = pn[n].u[0] * winv;
    vnodal[2 * nn + n] = pn[n].u[1] * winv;
    vnodal[3 * nn + n] = pn[n].u[2] * winv;
    vnodal[4 * nn + n] = pn[n].rho * pn[n].theta;
  }
  for (int m = 0; m < 5; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_sr_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_sr_fluid_vars *gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_sr_fluid_vars_inp *inp
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim Output node values [v_x, v_y, v_z, p, cs^2].
 */
void gkyl_dg_calc_sr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_prim_out: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim_out Output expansions of [rho, v_x, v_y, v_z, p].
 */
void gkyl_dg_calc_sr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_positivity: the array is on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param eps Tolerance of the limiter.
 * @param fluid State [D, S_x, S_y, S_z, tau], limited in place.
 */
void gkyl_dg_calc_sr_fluid_vars_positivity_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);
