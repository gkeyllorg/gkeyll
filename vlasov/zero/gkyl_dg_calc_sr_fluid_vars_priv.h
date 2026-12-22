// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_map.h>
#include <gkyl_range.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define DG_CALC_SR_FLUID_VARS_MAX_NODES 8

typedef void (*sr_fluid_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const sr_fluid_vars_nodal_t sr_fluid_vars_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const sr_fluid_vars_nodal_t sr_fluid_vars_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};
struct gkyl_dg_calc_sr_fluid_vars {
  const struct gkyl_wv_eqn *wv_eqn; // SR Euler wave equation object (acquired).
  struct sr_euler_eos eos; // Its equation of state.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  sr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  sr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  // Terms of the map at the interior nodes of each cell (vol_map of the records; acquired on the
  // host struct, the device pointer on the device copy), with their cell stride.
  const struct gkyl_array *vol_map;
  int map_stride;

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

// Primitive variables [v_x, v_y, v_z, p, cs^2] at the interior nodes of a cell from its state, J
// times the physical state: the physical state of a node is its node value times the rjac of the
// node.
GKYL_CU_DH static inline void
sr_fluid_vars_advance_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_dg_map_vol *map,
  const double *fluid, double *GKYL_RESTRICT prim
)
{
  int nn = up->num_nodes;
  double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim pn[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < 5; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[5] = {
      map[n].rjac * qnodal[n], map[n].rjac * qnodal[nn + n], map[n].rjac * qnodal[2 * nn + n],
      map[n].rjac * qnodal[3 * nn + n], map[n].rjac * qnodal[4 * nn + n]
    };
    sr_euler_prim_vars(&up->eos, q, &pn[n]);
  }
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
 * @param map Terms of the map at the interior nodes of the cell.
 * @param qmem_d [q/m E, q/m B] of the cell (6 expansions).
 * @param omega_p_sq_d Plasma frequency squared of the cell.
 * @param fluid_d State of the cell J [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param cflrate_d CFL rate of the cell, raised to the rate of the source.
 * @param rhs_d Right-hand side of the cell, incremented.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_em_source_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_dg_map_vol *map,
  const double *qmem_d, const double *omega_p_sq_d, const double *fluid_d, const double *prim_d,
  double *cflrate_d, double *rhs_d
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
    // the inertia h W of the node, from its pressure and the rest-frame density D/W of the
    // physical state (the node value of D times the rjac of the node)
    double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    double hm1, dh;
    sr_euler_eos_hm1_dh(&up->eos, prim_d[3 * nn + n] * w / (map[n].rjac * dens[n]), &hm1, &dh);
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
 * Applied acceleration a (a force per unit rest mass) and its work on the fluid of a cell, added to
 * the right-hand side, and the rate of the source in the CFL rate of the cell (see
 * gkyl_dg_calc_sr_fluid_vars_accel_source).
 *
 * @param up Updater.
 * @param map Terms of the map at the interior nodes of the cell.
 * @param accel_d [a_x, a_y, a_z] of the cell (3 expansions).
 * @param fluid_d State of the cell J [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param cflrate_d CFL rate of the cell, raised to the rate of the source.
 * @param rhs_d Right-hand side of the cell, incremented.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_accel_source_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_dg_map_vol *map,
  const double *accel_d, const double *fluid_d, const double *prim_d, double *cflrate_d,
  double *rhs_d
)
{
  int nn = up->num_nodes;
  double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], acc[3][DG_CALC_SR_FLUID_VARS_MAX_NODES];
  double src[4][DG_CALC_SR_FLUID_VARS_MAX_NODES], modal[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  up->to_nodal(fluid_d, dens);
  for (int c = 0; c < 3; ++c) {
    up->to_nodal(&accel_d[c * nn], acc[c]);
  }
  double rate = 0.0;
  for (int n = 0; n < nn; ++n) {
    double v[3] = {prim_d[n], prim_d[nn + n], prim_d[2 * nn + n]};
    double a[3] = {acc[0][n], acc[1][n], acc[2][n]};
    for (int c = 0; c < 3; ++c) {
      src[c][n] = dens[n] * a[c];
    }
    src[3][n] = dens[n] * (v[0] * a[0] + v[1] * a[1] + v[2] * a[2]);
    // the inertia h W of the node, from its pressure and the rest-frame density D/W of the
    // physical state (the node value of D times the rjac of the node)
    double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    double hm1, dh;
    sr_euler_eos_hm1_dh(&up->eos, prim_d[3 * nn + n] * w / (map[n].rjac * dens[n]), &hm1, &dh);
    double inertia = (1.0 + hm1) * w;
    rate =
      fmax(rate, sqrt((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) / prim_d[4 * nn + n]) / inertia);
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
 * Explicit temperature source of a cell (gkyl_dg_calc_sr_fluid_vars_temp_source): at each interior
 * Gauss-Legendre node nu_Q (q_Q - q) added to the right-hand side of S and tau, with q_Q the state
 * of the rest-frame density D/W and the four-velocity of the node at Theta_Q (D has no source), and
 * the largest node rate added to the CFL rate of the cell.
 *
 * @param up Updater.
 * @param rate_d nu_Q at the nodes of the cell.
 * @param theta_q_d Theta_Q at the nodes of the cell.
 * @param fluid_d State of the cell J [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param cflrate_d CFL rate of the cell, incremented by the largest node rate.
 * @param rhs_d Right-hand side of the cell, incremented.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_temp_source_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const double *rate_d, const double *theta_q_d,
  const double *fluid_d, const double *prim_d, double *cflrate_d, double *rhs_d
)
{
  int nn = up->num_nodes;
  double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES], src[4 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  double modal[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < 5; ++m) {
    up->to_nodal(&fluid_d[m * nn], &qnodal[m * nn]);
  }
  double rate = 0.0;
  for (int n = 0; n < nn; ++n) {
    double v[3] = {prim_d[n], prim_d[nn + n], prim_d[2 * nn + n]};
    double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    double u[3] = {w * v[0], w * v[1], w * v[2]};
    double q_q[5];
    sr_euler_cons_vars(&up->eos, qnodal[n] / w, theta_q_d[n], u, q_q);
    for (int m = 1; m < 5; ++m) {
      src[(m - 1) * nn + n] = rate_d[n] * (q_q[m] - qnodal[m * nn + n]);
    }
    rate = fmax(rate, rate_d[n]);
  }
  for (int m = 0; m < 4; ++m) {
    up->to_modal(&src[m * nn], modal);
    for (int k = 0; k < nn; ++k) {
      rhs_d[(1 + m) * nn + k] += modal[k];
    }
  }
  cflrate_d[0] += rate;
}

/**
 * Theta' of the backward-Euler step of the temperature source at a node (see
 * gkyl_dg_calc_sr_fluid_vars_temp_source_implicit): the root of the master function of the
 * recovery, f = e_e W + Theta_e u^2/W + u^2/(1 + W) - tau/D, with the inertia
 * H = (1 + a) h(Theta') - a h(Theta_Q), Theta_e = (1 + a) Theta' - a Theta_Q, e_e = H - 1 - Theta_e,
 * u = |S|/(D H) and W = sqrt(1 + u^2), by safeguarded Newton. The root lies between Theta and
 * Theta_Q, above a Theta_Q/(1 + a) where Theta_e >= 0, and f increases there (sampled for the ideal,
 * RC and Synge gases); the start (Theta + a Theta_Q)/(1 + a) is the root of the ideal gas. Every
 * iterate stays in the bracket, which shrinks with the sign of f at each iterate.
 *
 * @param eos Equation of state.
 * @param a nu_Q dt.
 * @param theta_q Theta_Q.
 * @param theta Theta of the state before the step.
 * @param s |S|/D.
 * @param t tau/D.
 * @param inertia On output, H at the root.
 * @return Theta'.
 */
GKYL_CU_DH static inline double
sr_fluid_vars_temp_relax_theta(
  const struct sr_euler_eos *eos, double a, double theta_q, double theta, double s, double t,
  double *inertia
)
{
  double hm1_q, dh_q;
  sr_euler_eos_hm1_dh(eos, theta_q, &hm1_q, &dh_q);
  double lo = fmax(fmin(theta, theta_q), a * theta_q / (1.0 + a)), hi = fmax(theta, theta_q);
  double th = fmin(fmax((theta + a * theta_q) / (1.0 + a), lo), hi);
  for (int it = 1; it <= SR_EULER_PRIM_MAX_ITER; ++it) {
    double hm1, dh;
    sr_euler_eos_hm1_dh(eos, th, &hm1, &dh);
    double hh = 1.0 + (1.0 + a) * hm1 - a * hm1_q, the = (1.0 + a) * th - a * theta_q;
    double uh = s / hh, u2 = uh * uh, w = sqrt(1.0 + u2);
    double t0 = (hh - 1.0 - the) * w, t1 = the * u2 / w, t2 = u2 / (1.0 + w);
    double f = t0 + t1 + t2 - t;
    lo = f < 0.0 ? th : lo;
    hi = f > 0.0 ? th : hi;
    double fp = (1.0 + a) * (dh * (1.0 - u2 / (w * w) * the / hh) - 1.0) / w;
    double thn = th - f / fp;
    int out = !(thn > lo && thn < hi);
    thn = out ? (lo > 0.0 ? sqrt(lo * hi) : 0.5 * (lo + hi)) : thn;
    int conv = fabs(f) <= 4.0 * DBL_EPSILON * (fabs(t0) + t1 + t2 + t) ||
               fabs(thn - th) <= 2.0 * DBL_EPSILON * th || (hi - lo) <= 2.0 * DBL_EPSILON * hi;
    th = (conv && out) ? th : thn;
    if (conv) {
      break;
    }
  }
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, th, &hm1, &dh);
  *inertia = 1.0 + (1.0 + a) * hm1 - a * hm1_q;
  return th;
}

/**
 * One backward-Euler step of the temperature source of a cell in place
 * (gkyl_dg_calc_sr_fluid_vars_temp_source_implicit): at each interior Gauss-Legendre node the
 * four-velocity is S/(D H) and Theta the root of sr_fluid_vars_temp_relax_theta; the expansion of D
 * is kept.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param rate_d nu_Q at the nodes of the cell.
 * @param theta_q_d Theta_Q at the nodes of the cell.
 * @param fluid_d State of the cell J [D, S_x, S_y, S_z, tau], overwritten.
 */
GKYL_CU_DH static inline void
sr_fluid_vars_temp_source_implicit_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, double dt, const double *rate_d,
  const double *theta_q_d, double *fluid_d
)
{
  int nn = up->num_nodes;
  double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
  struct sr_euler_prim prim[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  sr_fluid_vars_cell_prim(up, fluid_d, qnodal, prim);
  for (int n = 0; n < nn; ++n) {
    double dens = qnodal[n];
    double mom[3] = {qnodal[nn + n], qnodal[2 * nn + n], qnodal[3 * nn + n]};
    double s = sqrt(mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]) / dens;
    double inertia;
    double th = sr_fluid_vars_temp_relax_theta(
      &up->eos, dt * rate_d[n], theta_q_d[n], prim[n].theta, s, qnodal[4 * nn + n] / dens, &inertia
    );
    double dh_inv = 1.0 / (dens * inertia);
    double u[3] = {mom[0] * dh_inv, mom[1] * dh_inv, mom[2] * dh_inv};
    double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    double q[5];
    sr_euler_cons_vars(&up->eos, dens / w, th, u, q);
    for (int m = 1; m < 5; ++m) {
      qnodal[m * nn + n] = q[m];
    }
  }
  for (int m = 1; m < 5; ++m) {
    up->to_modal(&qnodal[m * nn], &fluid_d[m * nn]);
  }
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
 * Mass flux D v of the physical state of a cell (gkyl_dg_calc_sr_fluid_vars_mass_flux_physical).
 *
 * @param up Updater.
 * @param map Terms of the map at the interior nodes of the cell.
 * @param fluid_d State of the cell J [D, S_x, S_y, S_z, tau].
 * @param prim_d Node values [v_x, v_y, v_z, p, cs^2] of the cell.
 * @param flux_d On output, the expansions of D v of the physical state (3 components).
 */
GKYL_CU_DH static inline void
sr_fluid_vars_mass_flux_physical_cell(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_dg_map_vol *map,
  const double *fluid_d, const double *prim_d, double *flux_d
)
{
  int nn = up->num_nodes;
  double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], flux[DG_CALC_SR_FLUID_VARS_MAX_NODES];
  up->to_nodal(fluid_d, dens);
  for (int n = 0; n < nn; ++n) {
    dens[n] *= map[n].rjac;
  }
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
 * Device version of gkyl_dg_calc_sr_fluid_vars_accel_source: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param accel Acceleration [a_x, a_y, a_z].
 * @param fluid State J [D, S_x, S_y, S_z, tau].
 * @param prim Node values [v_x, v_y, v_z, p, cs^2].
 * @param cflrate CFL rate, raised to the rate of the source.
 * @param rhs Right-hand side, incremented.
 */
void gkyl_dg_calc_sr_fluid_vars_accel_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *accel, const struct gkyl_array *fluid, const struct gkyl_array *prim,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_temp_source: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param rate nu_Q at the nodes.
 * @param theta_q Theta_Q at the nodes.
 * @param fluid State J [D, S_x, S_y, S_z, tau].
 * @param prim Node values [v_x, v_y, v_z, p, cs^2].
 * @param cflrate CFL rate, incremented.
 * @param rhs Right-hand side, incremented.
 */
void gkyl_dg_calc_sr_fluid_vars_temp_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, const struct gkyl_array *fluid,
  const struct gkyl_array *prim, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * Device version of gkyl_dg_calc_sr_fluid_vars_temp_source_implicit: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param rate nu_Q at the nodes.
 * @param theta_q Theta_Q at the nodes.
 * @param fluid In/out state J [D, S_x, S_y, S_z, tau].
 */
void gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, struct gkyl_array *fluid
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
 * Device version of gkyl_dg_calc_sr_fluid_vars_mass_flux_physical: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State J [D, S_x, S_y, S_z, tau].
 * @param prim Node values [v_x, v_y, v_z, p, cs^2].
 * @param mass_flux Output expansions of D v of the physical state (3 components).
 */
void gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu(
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
