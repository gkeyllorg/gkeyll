// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <assert.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x p = 1).
#define DG_CALC_FLUID_VARS_MAX_NODES 8

// Expansion to node values at the interior Gauss-Legendre nodes, or back.
typedef void (*fluid_nodal_t)(const double *fin, double *GKYL_RESTRICT fout);

// Pressure at the nn interior Gauss-Legendre nodes of a cell from the node values qn of the state
// and un of the flow velocity (component by component).
typedef void (*fluid_pressure_t)(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
);

typedef void (*fluid_int_t)(
  const double *fluid, const double *u_i, const double *p_ij, double *GKYL_RESTRICT int_fluid_vars
);

typedef void (*fluid_source_t)(
  const double *app_accel, const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*fluid_em_source_t)(
  const double *qmem, const double *omega_p_sq, const double *fluid, double *GKYL_RESTRICT out
);

struct gkyl_dg_calc_fluid_vars {
  enum gkyl_eqn_type eqn_type; // Equation type
  double
    param; // parameter for computing primitive moments/limiting solution (vt for isothermal Euler, gas_gammas for Euler)

  int cdim; // Configuration space dimensionality
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_equations; // Equations of the system (Euler: 5, isothermal Euler: 4).

  fluid_nodal_t to_nodal; // Expansion to node values.
  fluid_nodal_t to_modal; // Node values to expansion.
  fluid_pressure_t pressure; // Pressure at the nodes.
  fluid_int_t fluid_int; // kernel for computing integrated fluid variables
  fluid_source_t fluid_source; // kernel for computing fluid source update
  fluid_em_source_t fluid_em_source; // kernel for the source update with the Lorentz force

  // Grid mapped by mapc2p: the node geometry (acquired; host pointer, 0 on the device
  // copy and on a grid without the map) and the terms of the map at the volume nodes (borrowed from
  // the node geometry; a device pointer on the device copy).
  const struct gkyl_dg_node_geom *node_geom;
  const struct gkyl_array *vol_map;
  // The metric at the volume nodes (borrowed from the node geometry; a device pointer on the device
  // copy), for the primitive variables in a chart.
  const struct gkyl_array *metric_vol;

  uint32_t flags;
  struct gkyl_dg_calc_fluid_vars *on_dev; // pointer to itself or device data
};

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide), by cdim. The node transforms and integrated-variable
// kernels do not read the energy and serve both Euler and isothermal Euler.
GKYL_CU_D static const fluid_nodal_t fluid_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const fluid_nodal_t fluid_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};
GKYL_CU_D static const fluid_int_t fluid_int_kernels[3] = {
  fluid_vars_integrated_1x_ser_p1, fluid_vars_integrated_2x_ser_p1, fluid_vars_integrated_3x_ser_p1
};

// Euler, [rho, rho ux, rho uy, rho uz, E]: source kernels.
GKYL_CU_D static const fluid_source_t fluid_source_kernels[3] = {
  fluid_vars_source_1x_ser_p1, fluid_vars_source_2x_ser_p1, fluid_vars_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_em_source_kernels[3] = {
  fluid_vars_em_source_1x_ser_p1, fluid_vars_em_source_2x_ser_p1, fluid_vars_em_source_3x_ser_p1
};

// Isothermal Euler, [rho, rho ux, rho uy, rho uz] with p = vt^2 rho: source kernels.
GKYL_CU_D static const fluid_source_t fluid_iso_source_kernels[3] = {
  fluid_vars_iso_source_1x_ser_p1, fluid_vars_iso_source_2x_ser_p1, fluid_vars_iso_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_iso_em_source_kernels[3] = {
  fluid_vars_iso_em_source_1x_ser_p1, fluid_vars_iso_em_source_2x_ser_p1,
  fluid_vars_iso_em_source_3x_ser_p1
};

// Euler: p = (gas_gamma - 1) (E - (rho u) . u/2), with param = gas_gamma.
GKYL_CU_DH static void
fluid_vars_pressure_euler(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
)
{
  for (int n = 0; n < nn; ++n) {
    double rhou_u =
      qn[nn + n] * un[n] + qn[2 * nn + n] * un[nn + n] + qn[3 * nn + n] * un[2 * nn + n];
    pn[n] = (param - 1.0) * (qn[4 * nn + n] - 0.5 * rhou_u);
  }
}

// Isothermal Euler: p = vt^2 rho, with param = vt.
GKYL_CU_DH static void
fluid_vars_pressure_iso(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
)
{
  for (int n = 0; n < nn; ++n) {
    pn[n] = param * param * qn[n];
  }
}

// Set the kernels of the updater for its equation type in cdim configuration-space dimensions.
GKYL_CU_D static void
fluid_vars_set_kernels(struct gkyl_dg_calc_fluid_vars *up, int cdim)
{
  bool is_iso = up->eqn_type == GKYL_EQN_ISO_EULER;
  up->to_nodal = fluid_to_nodal_kernels[cdim - 1];
  up->to_modal = fluid_to_modal_kernels[cdim - 1];
  up->pressure = is_iso ? fluid_vars_pressure_iso : fluid_vars_pressure_euler;
  up->fluid_int = fluid_int_kernels[cdim - 1];
  up->fluid_source = is_iso ? fluid_iso_source_kernels[cdim - 1] : fluid_source_kernels[cdim - 1];
  up->fluid_em_source = is_iso ? fluid_iso_em_source_kernels[cdim - 1] :
                                 fluid_em_source_kernels[cdim - 1];
}

/**
 * Isothermal energy of one cell: component 6 of integ, whose component 4 holds the weak product
 * rho u.u of gkyl_dg_calc_fluid_integrated_vars, becomes the cell average of
 * J ((1/2) rho u.u + v_t^2 rho ln rho), the free energy by the quadrature of the interior
 * Gauss-Legendre nodes (weights 1 at p = 1), with J rho the density of the state and rho that of
 * the physical state.
 *
 * @param up Updater (isothermal Euler).
 * @param fluid State of the cell.
 * @param phys Physical state of the cell.
 * @param integ In/out integrated variables of the cell (7 components).
 */
GKYL_CU_DH static inline void
fluid_vars_iso_energy_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const double *fluid, const double *phys,
  double *GKYL_RESTRICT integ
)
{
  int nn = up->num_nodes;
  double weight[DG_CALC_FLUID_VARS_MAX_NODES], rho[DG_CALC_FLUID_VARS_MAX_NODES];
  up->to_nodal(fluid, weight);
  up->to_nodal(phys, rho);
  double free_energy = 0.0;
  for (int n = 0; n < nn; ++n) {
    free_energy += weight[n] * log(rho[n]);
  }
  integ[6] = 0.5 * integ[4] + up->param * up->param * free_energy / nn;
}

/**
 * Physical state of one cell of a grid mapped by mapc2p: the expansion that takes the node values
 * of the state times the reciprocal of the projection of the Jacobian of the map at the nodes.
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the node geometry.
 * @param fluid State of the cell.
 * @param phys On output, the physical state of the cell.
 */
GKYL_CU_DH static inline void
fluid_vars_physical_cell(
  const struct gkyl_dg_calc_fluid_vars *up, long loc, const double *fluid,
  double *GKYL_RESTRICT phys
)
{
  int nn = up->num_nodes;
  const struct gkyl_dg_map_vol *vmap =
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc);
  double nodal[DG_CALC_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], nodal);
    for (int n = 0; n < nn; ++n) {
      nodal[n] = vmap[n].rjac * nodal[n];
    }
    up->to_modal(nodal, &phys[m * nn]);
  }
}

/**
 * Flow velocity and pressure of one cell: at each interior Gauss-Legendre node u = (rho u)/rho
 * and p (Euler: (gas_gamma - 1) (E - (rho u) . u/2); isothermal Euler: vt^2 rho) from the node
 * values of the state, then the expansions that take those node values (at p = 1 the
 * Gauss-Legendre quadrature projection).
 *
 * @param up Updater.
 * @param fluid State of the cell [rho, rho ux, rho uy, rho uz(, E)].
 * @param u On output, the expansions [ux, uy, uz].
 * @param p On output, the expansion of the pressure.
 */
GKYL_CU_DH static inline void
fluid_vars_prim_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const double *fluid, double *GKYL_RESTRICT u,
  double *GKYL_RESTRICT p
)
{
  int nn = up->num_nodes;
  double qn[5 * DG_CALC_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], &qn[m * nn]);
  }
  double un[3 * DG_CALC_FLUID_VARS_MAX_NODES], pn[DG_CALC_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    double rho_inv = 1.0 / qn[n];
    for (int d = 0; d < 3; ++d) {
      un[d * nn + n] = qn[(d + 1) * nn + n] * rho_inv;
    }
  }
  up->pressure(nn, up->param, qn, un, pn);
  for (int d = 0; d < 3; ++d) {
    up->to_modal(&un[d * nn], &u[d * nn]);
  }
  up->to_modal(pn, p);
}

/**
 * Flow velocity and pressure of one cell in a chart, where the momentum S_i of the state is
 * covariant in the basis of the chart: at each interior Gauss-Legendre node u^i = gamma^ij S_j /
 * rho with the inverse metric of the node and p (Euler: (gas_gamma - 1) (E - S_i u^i / 2);
 * isothermal Euler: vt^2 rho) from the node values of the state, then the expansions that take
 * those node values.
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the node geometry.
 * @param fluid State of the cell [rho, S_1, S_2, S_3(, E)].
 * @param u On output, the expansions [u^1, u^2, u^3].
 * @param p On output, the expansion of the pressure.
 */
GKYL_CU_DH static inline void
fluid_vars_prim_chart_cell(
  const struct gkyl_dg_calc_fluid_vars *up, long loc, const double *fluid, double *GKYL_RESTRICT u,
  double *GKYL_RESTRICT p
)
{
  int nn = up->num_nodes;
  const struct gkyl_gr_node_metric *metric =
    (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(up->metric_vol, loc);
  double qn[5 * DG_CALC_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], &qn[m * nn]);
  }
  double un[3 * DG_CALC_FLUID_VARS_MAX_NODES], pn[DG_CALC_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    const double *gi = metric[n].metric_inv;
    double rho_inv = 1.0 / qn[n];
    double s[3] = {qn[nn + n], qn[2 * nn + n], qn[3 * nn + n]};
    un[n] = (gi[0] * s[0] + gi[1] * s[1] + gi[2] * s[2]) * rho_inv;
    un[nn + n] = (gi[1] * s[0] + gi[3] * s[1] + gi[4] * s[2]) * rho_inv;
    un[2 * nn + n] = (gi[2] * s[0] + gi[4] * s[1] + gi[5] * s[2]) * rho_inv;
  }
  up->pressure(nn, up->param, qn, un, pn);
  for (int d = 0; d < 3; ++d) {
    up->to_modal(&un[d * nn], &u[d * nn]);
  }
  up->to_modal(pn, p);
}
