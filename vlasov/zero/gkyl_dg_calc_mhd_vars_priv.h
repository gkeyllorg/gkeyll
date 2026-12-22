// Private header: not for direct use
#pragma once

#include <assert.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_map.h>
#include <gkyl_mhd_frame.h>
#include <gkyl_range.h>
#include <gkyl_sr_mhd_frame.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define DG_CALC_MHD_VARS_MAX_NODES 8

typedef void (*mhd_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const mhd_vars_nodal_t mhd_vars_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const mhd_vars_nodal_t mhd_vars_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

// Functions of the system of equations (Newtonian or SR MHD) at a node: a bound of the largest
// speed in any direction of a state, and its primitive variables [rho, u_x, u_y, u_z, p].
typedef double (*mhd_vars_speed_t)(const struct gkyl_dg_calc_mhd_vars *up, const double *q);
typedef void (*mhd_vars_prim_t)(const struct gkyl_dg_calc_mhd_vars *up, const double *q, double *v);

struct gkyl_dg_calc_mhd_vars {
  // MHD equation object, where this object lives (host or device): its source is that of
  // gkyl_dg_calc_mhd_vars_eqn_source.
  const struct gkyl_wv_eqn *wv_eqn;
  bool is_sr; // Special relativistic MHD (otherwise Newtonian).
  double gas_gamma; // Adiabatic index (Newtonian).
  // Square root of the permeability of free space and its reciprocal (Newtonian; 1 in SR).
  double sqrt_mu0, rsqrt_mu0;
  struct sr_euler_eos eos; // Equation of state (SR), with its tables where the object lives.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  mhd_vars_nodal_t to_nodal; // Expansion to node values.
  mhd_vars_nodal_t to_modal; // Node values to expansion.
  mhd_vars_speed_t speed_func; // Bound of the largest speed of a state.
  mhd_vars_prim_t prim_func; // Primitive variables of a state.
  // Terms of the map at the interior nodes of each cell (vol_map of the records; acquired on the
  // host struct, the device pointer on the device copy), with their cell stride.
  const struct gkyl_array *vol_map;
  int map_stride;

  uint32_t flags;
  struct gkyl_dg_calc_mhd_vars *on_dev; // pointer to itself or device data
};

// State of a cell at its node n from the node values of its 9 components (blocks of num_nodes),
// times rjac (the rjac of the node for the evolved state, 1 for the physical state).
GKYL_CU_DH static inline void
mhd_vars_node_state(int num_nodes, double rjac, const double *qnodal, int n, double *q)
{
  for (int m = 0; m < 9; ++m) {
    q[m] = rjac * qnodal[m * num_nodes + n];
  }
}

// Newtonian MHD: the state in the units of gkyl_mhd_frame.h, |u| + sqrt(a^2 + |B|^2/rho).
GKYL_CU_DH static double
mhd_vars_speed_newtonian(const struct gkyl_dg_calc_mhd_vars *up, const double *q_si)
{
  double q[9];
  gkyl_mhd_frame_scale_field(up->rsqrt_mu0, q_si, q);
  double rho = q[0];
  double u2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (rho * rho);
  double b2 = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / rho;
  double a2 = up->gas_gamma * gkyl_mhd_frame_pressure(up->gas_gamma, q) / rho;
  return sqrt(u2) + sqrt(fmax(a2, 0.0) + b2);
}

GKYL_CU_DH static double
mhd_vars_speed_sr(const struct gkyl_dg_calc_mhd_vars *up, const double *q)
{
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&up->eos, q, &p);
  return gkyl_sr_mhd_frame_speed_bound(&p);
}

GKYL_CU_DH static void
mhd_vars_prim_newtonian(const struct gkyl_dg_calc_mhd_vars *up, const double *q_si, double *v)
{
  double q[9];
  gkyl_mhd_frame_scale_field(up->rsqrt_mu0, q_si, q);
  v[0] = q[0];
  for (int i = 0; i < 3; ++i) {
    v[1 + i] = q[1 + i] / q[0];
  }
  v[4] = gkyl_mhd_frame_pressure(up->gas_gamma, q);
}

GKYL_CU_DH static void
mhd_vars_prim_sr(const struct gkyl_dg_calc_mhd_vars *up, const double *q, double *v)
{
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&up->eos, q, &p);
  v[0] = p.rho;
  for (int i = 0; i < 3; ++i) {
    v[1 + i] = p.v[i];
  }
  v[4] = p.rho * p.theta;
}

// SR MHD: the primitive variables [v_x, v_y, v_z, p, 1/W^2] at the nodes of a cell (blocks of
// num_nodes) from its evolved state and the terms of the map at its nodes.
GKYL_CU_DH static inline void
mhd_vars_advance_cell(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_dg_map_vol *map, const double *fluid,
  double *GKYL_RESTRICT prim
)
{
  int nn = up->num_nodes;
  double qnodal[9 * DG_CALC_MHD_VARS_MAX_NODES];
  for (int m = 0; m < 9; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[9], pn[5];
    mhd_vars_node_state(nn, map[n].rjac, qnodal, n, q);
    gkyl_sr_mhd_frame_node_prim(&up->eos, q, pn);
    for (int m = 0; m < 5; ++m) {
      prim[m * nn + n] = pn[m];
    }
  }
}

// Bound of the largest MHD speed in any direction of a cell, over its nodes, from its evolved state
// and the terms of the map at its nodes.
GKYL_CU_DH static inline double
mhd_vars_max_speed_cell(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_dg_map_vol *map, const double *fluid
)
{
  int nn = up->num_nodes;
  double qnodal[9 * DG_CALC_MHD_VARS_MAX_NODES];
  for (int m = 0; m < 9; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  double smax = 0.0;
  for (int n = 0; n < nn; ++n) {
    double q[9];
    mhd_vars_node_state(nn, map[n].rjac, qnodal, n, q);
    smax = fmax(smax, up->speed_func(up, q));
  }
  return smax;
}

// Source of the equation object of a cell (see gkyl_dg_calc_mhd_vars_eqn_source): at each node the
// source of the physical state, times J = 1/rjac.
GKYL_CU_DH static inline void
mhd_vars_eqn_source_cell(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_dg_map_vol *map, const double *fluid,
  double *GKYL_RESTRICT rhs
)
{
  int nn = up->num_nodes;
  double qnodal[9 * DG_CALC_MHD_VARS_MAX_NODES], snodal[9 * DG_CALC_MHD_VARS_MAX_NODES];
  for (int m = 0; m < 9; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[9], sn[9];
    mhd_vars_node_state(nn, map[n].rjac, qnodal, n, q);
    gkyl_wv_eqn_source(up->wv_eqn, q, sn);
    for (int m = 0; m < 9; ++m) {
      snodal[m * nn + n] = sn[m] / map[n].rjac;
    }
  }
  for (int m = 0; m < 9; ++m) {
    double sm[DG_CALC_MHD_VARS_MAX_NODES];
    up->to_modal(&snodal[m * nn], sm);
    for (int k = 0; k < nn; ++k) {
      rhs[m * nn + k] += sm[k];
    }
  }
}

// Primitive variables [rho, u_x, u_y, u_z, p] of a cell for output, from its physical state.
GKYL_CU_DH static inline void
mhd_vars_prim_out_cell(
  const struct gkyl_dg_calc_mhd_vars *up, const double *fluid, double *GKYL_RESTRICT prim_out
)
{
  int nn = up->num_nodes;
  double qnodal[9 * DG_CALC_MHD_VARS_MAX_NODES], vnodal[5 * DG_CALC_MHD_VARS_MAX_NODES];
  for (int m = 0; m < 9; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[9], v[5];
    mhd_vars_node_state(nn, 1.0, qnodal, n, q);
    up->prim_func(up, q, v);
    for (int m = 0; m < 5; ++m) {
      vnodal[m * nn + n] = v[m];
    }
  }
  for (int m = 0; m < 5; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

// Set the functions of the system of equations of the updater (on the host, or on the device
// from a kernel).
GKYL_CU_DH static inline void
dg_calc_mhd_vars_set_funcs(struct gkyl_dg_calc_mhd_vars *up)
{
  if (up->is_sr) {
    up->speed_func = mhd_vars_speed_sr;
    up->prim_func = mhd_vars_prim_sr;
  } else {
    up->speed_func = mhd_vars_speed_newtonian;
    up->prim_func = mhd_vars_prim_newtonian;
  }
}

// Fill the updater (host object, without the kernels) from the input.
static inline void
dg_calc_mhd_vars_set(struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_dg_calc_mhd_vars_inp *inp)
{
  const struct gkyl_wv_eqn *wv = inp->wv_eqn;
  assert(wv->type == GKYL_EQN_MHD || wv->type == GKYL_EQN_SR_MHD);
  assert(inp->cbasis->poly_order == 1);
  up->is_sr = wv->type == GKYL_EQN_SR_MHD;
  up->gas_gamma = up->is_sr ? 0.0 : gkyl_wv_mhd_gas_gamma(wv);
  up->sqrt_mu0 = up->is_sr ? 1.0 : sqrt(gkyl_wv_mhd_mu0(wv));
  up->rsqrt_mu0 = 1.0 / up->sqrt_mu0;
  memset(&up->eos, 0, sizeof(up->eos));
  if (up->is_sr) {
    up->eos = container_of(wv, struct wv_sr_mhd, eqn)->eos;
  }
  up->num_nodes = 1;
  for (int d = 0; d < inp->cbasis->ndim; ++d) {
    up->num_nodes *= 2;
  }
}

/**
 * Create the updater on the device.
 *
 * @param inp Input parameters.
 * @return New updater pointer (host object with its device copy).
 */
struct gkyl_dg_calc_mhd_vars *gkyl_dg_calc_mhd_vars_cu_dev_inew(
  const struct gkyl_dg_calc_mhd_vars_inp *inp
);

// Device versions of the methods.
void gkyl_dg_calc_mhd_vars_advance_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);
void gkyl_dg_calc_mhd_vars_max_speed_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);
void gkyl_dg_calc_mhd_vars_eqn_source_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);
void gkyl_dg_calc_mhd_vars_prim_out_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);
