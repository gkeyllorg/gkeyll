// Private header: not for direct use
#pragma once

#include <assert.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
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

struct gkyl_dg_calc_mhd_vars {
  bool is_sr; // Special relativistic MHD (otherwise Newtonian).
  double gas_gamma; // Adiabatic index (Newtonian).
  // Reciprocals of the permeability of free space and of its square root (Newtonian; 1 in SR).
  double rmu0, rsqrt_mu0;
  struct sr_euler_eos eos; // Equation of state (SR), with its tables where the object lives.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  mhd_vars_nodal_t to_nodal; // Expansion to node values.
  mhd_vars_nodal_t to_modal; // Node values to expansion.

  uint32_t flags;
  struct gkyl_dg_calc_mhd_vars *on_dev; // pointer to itself or device data
};

// State of a cell at its node n from the node values of its 9 components (blocks of num_nodes).
GKYL_CU_DH static inline void
mhd_vars_node_state(int num_nodes, const double *qnodal, int n, double *q)
{
  for (int m = 0; m < 9; ++m) {
    q[m] = qnodal[m * num_nodes + n];
  }
}

// Bound of the largest MHD speed in any direction of a cell, over its nodes.
GKYL_CU_DH static inline double
mhd_vars_max_speed_cell(const struct gkyl_dg_calc_mhd_vars *up, const double *fluid)
{
  int nn = up->num_nodes;
  double qnodal[9 * DG_CALC_MHD_VARS_MAX_NODES];
  for (int m = 0; m < 9; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  double smax = 0.0;
  for (int n = 0; n < nn; ++n) {
    double q[9];
    mhd_vars_node_state(nn, qnodal, n, q);
    if (up->is_sr) {
      struct gkyl_sr_mhd_prim p;
      gkyl_sr_mhd_frame_prim(&up->eos, q, &p);
      smax = fmax(smax, gkyl_sr_mhd_frame_speed_bound(&p));
    } else {
      gkyl_mhd_frame_scale_field(up->rsqrt_mu0, q, q);
      double rho = q[0];
      double u2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (rho * rho);
      double b2 = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / rho;
      double a2 = up->gas_gamma * gkyl_mhd_frame_pressure(up->gas_gamma, q) / rho;
      smax = fmax(smax, sqrt(u2) + sqrt(fmax(a2, 0.0) + b2));
    }
  }
  return smax;
}

// Damping of psi of a cell (see gkyl_dg_calc_mhd_vars_glm_source).
GKYL_CU_DH static inline void
mhd_vars_glm_source_cell(
  const struct gkyl_dg_calc_mhd_vars *up, double rate, const double *fluid,
  double *GKYL_RESTRICT rhs
)
{
  int nn = up->num_nodes;
  const double *psi = &fluid[8 * nn];
  for (int k = 0; k < nn; ++k) {
    rhs[8 * nn + k] -= rate * psi[k];
  }
  if (!up->is_sr) {
    double psi_n[DG_CALC_MHD_VARS_MAX_NODES], src_n[DG_CALC_MHD_VARS_MAX_NODES];
    double src[DG_CALC_MHD_VARS_MAX_NODES];
    up->to_nodal(psi, psi_n);
    // The energy holds psi^2/(2 mu_0).
    for (int n = 0; n < nn; ++n) {
      src_n[n] = rate * psi_n[n] * psi_n[n] * up->rmu0;
    }
    up->to_modal(src_n, src);
    for (int k = 0; k < nn; ++k) {
      rhs[4 * nn + k] -= src[k];
    }
  }
}

// Primitive variables [rho, u_x, u_y, u_z, p] of a cell for output.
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
    double q[9];
    mhd_vars_node_state(nn, qnodal, n, q);
    if (up->is_sr) {
      struct gkyl_sr_mhd_prim p;
      gkyl_sr_mhd_frame_prim(&up->eos, q, &p);
      vnodal[n] = p.rho;
      for (int i = 0; i < 3; ++i) {
        vnodal[(1 + i) * nn + n] = p.v[i];
      }
      vnodal[4 * nn + n] = p.rho * p.theta;
    } else {
      gkyl_mhd_frame_scale_field(up->rsqrt_mu0, q, q);
      vnodal[n] = q[0];
      for (int i = 0; i < 3; ++i) {
        vnodal[(1 + i) * nn + n] = q[1 + i] / q[0];
      }
      vnodal[4 * nn + n] = gkyl_mhd_frame_pressure(up->gas_gamma, q);
    }
  }
  for (int m = 0; m < 5; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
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
  up->rmu0 = up->is_sr ? 1.0 : 1.0 / gkyl_wv_mhd_mu0(wv);
  up->rsqrt_mu0 = sqrt(up->rmu0);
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
void gkyl_dg_calc_mhd_vars_max_speed_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);
void gkyl_dg_calc_mhd_vars_glm_source_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range, double rate,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);
void gkyl_dg_calc_mhd_vars_prim_out_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);
