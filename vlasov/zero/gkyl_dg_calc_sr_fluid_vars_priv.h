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
typedef void (*sr_fluid_vars_limiter_t)(
  double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom,
  double *fluid_l, double *fluid_c, double *fluid_r
);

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
// Characteristic limiter by cdim and direction.
GKYL_CU_D static const sr_fluid_vars_limiter_t sr_fluid_vars_limiter_kernels[3][3] = {
  {fluid_vars_sr_limiterx_1x_ser_p1, NULL, NULL},
  {fluid_vars_sr_limiterx_2x_ser_p1, fluid_vars_sr_limitery_2x_ser_p1, NULL},
  {fluid_vars_sr_limiterx_3x_ser_p1, fluid_vars_sr_limitery_3x_ser_p1,
   fluid_vars_sr_limiterz_3x_ser_p1}
};

struct gkyl_dg_calc_sr_fluid_vars {
  const struct gkyl_wv_eqn *wv_eqn; // SR Euler wave equation object (acquired).
  struct sr_euler_eos eos; // Its equation of state.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  sr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  sr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  sr_fluid_vars_positivity_t positivity; // Vertex positivity limiter.
  int cdim; // Configuration-space dimension.
  const struct gkyl_wave_geom *geom; // Geometry of the cells (acquired; NULL without a limiter).
  double limiter_fac; // Factor of the neighbor differences in the characteristic limiter.
  sr_fluid_vars_limiter_t limiter[3]; // Characteristic limiter by direction.

  uint32_t flags;
  struct gkyl_dg_calc_sr_fluid_vars *on_dev; // pointer to itself or device data
};

/**
 * Characteristic limiter of one cell. The first direction limits the cell in place; every other
 * direction limits a copy of the unlimited cell and adds its change, so each direction sees the
 * same cell and the result does not depend on the order of the directions. The kernels read only
 * the cell averages of the neighbors, which the limiter does not change.
 *
 * @param up Updater.
 * @param range Range of the state array.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_limiter_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int ncomp = 5 * up->num_nodes, idx_nb[GKYL_MAX_DIM];
  double fluid_unlim[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  double fluid_dir[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idx);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx));
  for (int k = 0; k < ncomp; ++k) {
    fluid_unlim[k] = fluid_c[k];
  }
  for (int dir = 0; dir < up->cdim; ++dir) {
    gkyl_copy_int_arr(up->cdim, idx, idx_nb);
    idx_nb[dir] = idx[dir] - 1;
    double *fluid_l = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx_nb));
    idx_nb[dir] = idx[dir] + 1;
    double *fluid_r = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx_nb));
    if (dir == 0) {
      up->limiter[dir](up->limiter_fac, up->wv_eqn, geom, fluid_l, fluid_c, fluid_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        fluid_dir[k] = fluid_unlim[k];
      }
      up->limiter[dir](up->limiter_fac, up->wv_eqn, geom, fluid_l, fluid_dir, fluid_r);
      for (int k = 0; k < ncomp; ++k) {
        fluid_c[k] += fluid_dir[k] - fluid_unlim[k];
      }
    }
  }
}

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
 * Ghost cell of an inflow boundary (see gkyl_dg_calc_sr_fluid_vars_bc_inflow).
 *
 * @param up Updater.
 * @param fixed_d Held state of the ghost cell.
 * @param skin_d State of the adjacent boundary cell.
 * @param ghost_d On output, the state of the ghost cell.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_bc_inflow_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *fixed_d, const double *skin_d,
  double *ghost_d
)
{
  int nn = up->num_nodes;
  double qn_fixed[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES],
    qn_skin[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  double qn_ghost[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim prim_fixed[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim prim_skin[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  sr_fluid_vars_cell_prim(up, fixed_d, qn_fixed, prim_fixed);
  sr_fluid_vars_cell_prim(up, skin_d, qn_skin, prim_skin);
  for (int n = 0; n < nn; ++n) {
    double q[5];
    sr_euler_cons_vars(&up->eos, prim_fixed[n].rho, prim_fixed[n].theta, prim_skin[n].u, q);
    for (int m = 0; m < 5; ++m) {
      qn_ghost[m * nn + n] = q[m];
    }
  }
  for (int m = 0; m < 5; ++m) {
    up->to_modal(&qn_ghost[m * nn], &ghost_d[m * nn]);
  }
}

/**
 * Ghost cell of an open boundary (see gkyl_dg_calc_sr_fluid_vars_bc_open).
 *
 * @param up Updater.
 * @param dir Direction of the boundary.
 * @param sign +1 at the upper edge, -1 at the lower edge (the outward normal).
 * @param held_d Held state of the ghost cell.
 * @param skin_d State of the adjacent boundary cell.
 * @param ghost_d On output, the state of the ghost cell.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_bc_open_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, int sign, const double *held_d,
  const double *skin_d, double *ghost_d
)
{
  int nn = up->num_nodes;
  // The boundary cell flows in if its mean momentum along the normal points into the domain.
  bool is_inflow = sign * skin_d[(1 + dir) * nn] < 0.0;
  if (is_inflow) {
    double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
    struct sr_euler_prim prim[DG_CALC_SR_FLUID_VARS_MAX_NODES];
    sr_fluid_vars_cell_prim(up, skin_d, qnodal, prim);
    for (int n = 0; n < nn; ++n) {
      // without an admissible state at every node the cell is copied
      is_inflow = is_inflow && prim[n].rho > 0.0 && prim[n].theta > 0.0;
    }
  }
  if (is_inflow) {
    sr_fluid_vars_bc_inflow_cell(up, held_d, skin_d, ghost_d);
  } else {
    for (int k = 0; k < 5 * nn; ++k) {
      ghost_d[k] = skin_d[k];
    }
  }
}

/**
 * Lorentz force and its work on the fluid of a cell, added to the right-hand side, and the rate
 * of the source in the CFL rate of the cell (see gkyl_dg_calc_sr_fluid_vars_em_source).
 *
 * @param up Updater.
 * @param qmem_d [q/m E, q/m B] of the cell (6 expansions).
 * @param omega_p_sq_d Plasma frequency squared of the cell.
 * @param fluid_d State of the cell [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param cflrate_d CFL rate of the cell, raised to the rate of the source.
 * @param rhs_d Right-hand side of the cell, incremented.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_em_source_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *qmem_d, const double *omega_p_sq_d,
  const double *fluid_d, const double *prim_d, double *cflrate_d, double *rhs_d
)
{
  int nn = up->num_nodes;
  double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], force[6][DG_CALC_SR_FLUID_VARS_MAX_NODES];
  double src[4][DG_CALC_SR_FLUID_VARS_MAX_NODES], modal[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  up->to_nodal(fluid_d, dens);
  for (int c = 0; c < 6; ++c) {
    up->to_nodal(&qmem_d[c * nn], force[c]);
  }
  double rate = 0.0;
  for (int n = 0; n < nn; ++n) {
    double v[3] = {prim_d[n], prim_d[nn + n], prim_d[2 * nn + n]};
    double acc[3] = {force[0][n], force[1][n], force[2][n]};
    double qB[3] = {force[3][n], force[4][n], force[5][n]};
    // force and work per unit D
    double g[3] = {
      acc[0] + v[1] * qB[2] - v[2] * qB[1], acc[1] + v[2] * qB[0] - v[0] * qB[2],
      acc[2] + v[0] * qB[1] - v[1] * qB[0]
    };
    for (int c = 0; c < 3; ++c) {
      src[c][n] = dens[n] * g[c];
    }
    src[3][n] = dens[n] * (v[0] * acc[0] + v[1] * acc[1] + v[2] * acc[2]);
    // the inertia h W of the node, from its pressure and rest-frame density D/W
    double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    double hm1, dh;
    sr_euler_eos_hm1_dh(&up->eos, prim_d[3 * nn + n] * w / dens[n], &hm1, &dh);
    double inertia = (1.0 + hm1) * w;
    double rate_freq =
      sqrt(omega_p_sq_d[0]) + sqrt(qB[0] * qB[0] + qB[1] * qB[1] + qB[2] * qB[2]) / inertia;
    double rate_accel =
      sqrt((g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) / prim_d[4 * nn + n]) / inertia;
    rate = fmax(rate, fmax(rate_freq, rate_accel));
  }
  for (int c = 0; c < 4; ++c) {
    up->to_modal(src[c], modal);
    for (int k = 0; k < nn; ++k) {
      rhs_d[(1 + c) * nn + k] += modal[k];
    }
  }
  // The step resolves the faster of the hyperbolic terms and the source.
  cflrate_d[0] = fmax(cflrate_d[0], rate);
}

/**
 * Mass flux D v of the fluid of a cell (see gkyl_dg_calc_sr_fluid_vars_mass_flux).
 *
 * @param up Updater.
 * @param fluid_d State of the cell [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param flux_d On output, the expansions of D v (3 components).
 */
GKYL_CU_DH static inline void
sr_fluid_vars_mass_flux_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *fluid_d, const double *prim_d,
  double *flux_d
)
{
  int nn = up->num_nodes;
  double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], flux[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  up->to_nodal(fluid_d, dens);
  for (int c = 0; c < 3; ++c) {
    for (int n = 0; n < nn; ++n) {
      flux[n] = dens[n] * prim_d[c * nn + n];
    }
    up->to_modal(flux, &flux_d[c * nn]);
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

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_limiter: the state is on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [D, S_x, S_y, S_z, tau], limited in place.
 */
void gkyl_dg_calc_sr_fluid_vars_limiter_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_em_source: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param qmem [q/m E, q/m B].
 * @param omega_p_sq Plasma frequency squared (one value per cell).
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim Node values [v_x, v_y, v_z, p, cs^2].
 * @param cflrate CFL rate, raised to the rate of the source.
 * @param rhs Right-hand side, incremented.
 */
void gkyl_dg_calc_sr_fluid_vars_em_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_mass_flux: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim Node values [v_x, v_y, v_z, p, cs^2].
 * @param mass_flux Output expansions of D v (3 components).
 */
void gkyl_dg_calc_sr_fluid_vars_mass_flux_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_bc_inflow: the arrays are on the device.
 *
 * @param up Updater.
 * @param dir Direction of the boundary.
 * @param edge Lower or upper edge.
 * @param ghost_range Ghost cells of the boundary (one layer).
 * @param fixed Held state, read in the ghost cells.
 * @param fluid State: read in the boundary cells, written in the ghost cells.
 */
void gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *fixed, struct gkyl_array *fluid
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_bc_open: the arrays are on the device.
 *
 * @param up Updater.
 * @param dir Direction of the boundary.
 * @param edge Lower or upper edge.
 * @param ghost_range Ghost cells of the boundary (one layer).
 * @param held Held state, read in the ghost cells.
 * @param fluid State: read in the boundary cells, written in the ghost cells.
 */
void gkyl_dg_calc_sr_fluid_vars_bc_open_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *held, struct gkyl_array *fluid
);
