// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_calc_ten_moment_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ten_moment_frame.h>
#include <gkyl_util.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define DG_CALC_TEN_MOMENT_VARS_MAX_NODES 8

typedef void (*ten_moment_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const ten_moment_vars_nodal_t ten_moment_vars_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const ten_moment_vars_nodal_t ten_moment_vars_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

struct gkyl_dg_calc_ten_moment_vars {
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  ten_moment_vars_nodal_t to_nodal; // Expansion to node values.
  ten_moment_vars_nodal_t to_modal; // Node values to expansion.

  uint32_t flags;
  struct gkyl_dg_calc_ten_moment_vars *on_dev; // pointer to itself or device data
};

// Node values of the first num_comp components of the state of a cell (blocks of num_nodes).
GKYL_CU_DH static inline void
ten_moment_vars_nodal(
  const struct gkyl_dg_calc_ten_moment_vars *up, int num_comp, const double *fluid, double *qnodal
)
{
  int nn = up->num_nodes;
  for (int m = 0; m < num_comp; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
}

// Sources of the pressure tensor of a cell (see gkyl_dg_calc_ten_moment_vars_pressure_source), or
// with is_start their start (gkyl_dg_calc_ten_moment_vars_pressure_start).
GKYL_CU_DH static inline void
ten_moment_vars_pressure_source_cell(
  const struct gkyl_dg_calc_ten_moment_vars *up, bool is_start, double qbym, double k0, double dt,
  const double *em, const double *jacob_em, const double *ext_em, const double *fluid_old,
  double *GKYL_RESTRICT fluid
)
{
  int nn = up->num_nodes;
  double qold[10 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES], mnew[3 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  double bn[3 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES] = {0.0};
  double pnew[6 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  ten_moment_vars_nodal(up, 10, fluid_old, qold);
  for (int c = 0; c < 3; ++c) {
    up->to_nodal(&fluid[(1 + c) * nn], &mnew[c * nn]);
    if (em) {
      up->to_nodal(&em[(3 + c) * nn], &bn[c * nn]);
    }
  }
  for (int n = 0; n < nn; ++n) {
    double rjac_em = jacob_em ? 1.0 / jacob_em[n] : 1.0;
    double B[3], m_old[3], m_new[3], P[6];
    for (int c = 0; c < 3; ++c) {
      B[c] = rjac_em * bn[c * nn + n] + (ext_em ? ext_em[6 * n + 3 + c] : 0.0);
      m_old[c] = qold[(1 + c) * nn + n];
      m_new[c] = mnew[c * nn + n];
    }
    for (int k = 0; k < 6; ++k) {
      P[k] = qold[(4 + k) * nn + n];
    }
    if (is_start) {
      gkyl_ten_moment_frame_pressure_start(qbym, B, k0, dt, qold[n], m_old, m_new, P);
    } else {
      gkyl_ten_moment_frame_pressure_source(qbym, B, k0, dt, qold[n], m_old, m_new, P);
    }
    for (int k = 0; k < 6; ++k) {
      pnew[k * nn + n] = P[k];
    }
  }
  for (int k = 0; k < 6; ++k) {
    up->to_modal(&pnew[k * nn], &fluid[(4 + k) * nn]);
  }
}

// Relaxation of the blend of a cell (see gkyl_dg_calc_ten_moment_vars_pressure_blend).
GKYL_CU_DH static inline void
ten_moment_vars_pressure_blend_cell(
  const struct gkyl_dg_calc_ten_moment_vars *up, double k0, double dt, double w,
  const double *fluid_old, double *GKYL_RESTRICT fluid
)
{
  int nn = up->num_nodes;
  double qold[10 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES], qnew[10 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  double pnew[6 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  ten_moment_vars_nodal(up, 10, fluid_old, qold);
  ten_moment_vars_nodal(up, 10, fluid, qnew);
  for (int n = 0; n < nn; ++n) {
    double m_old[3], m_new[3], P_old[6], P[6];
    for (int c = 0; c < 3; ++c) {
      m_old[c] = qold[(1 + c) * nn + n];
      m_new[c] = qnew[(1 + c) * nn + n];
    }
    for (int k = 0; k < 6; ++k) {
      P_old[k] = qold[(4 + k) * nn + n];
      P[k] = qnew[(4 + k) * nn + n];
    }
    gkyl_ten_moment_frame_pressure_blend(k0, dt, w, qold[n], m_old, P_old, m_new, P);
    for (int k = 0; k < 6; ++k) {
      pnew[k * nn + n] = P[k];
    }
  }
  for (int k = 0; k < 6; ++k) {
    up->to_modal(&pnew[k * nn], &fluid[(4 + k) * nn]);
  }
}

// Primitive variables of a cell for output.
GKYL_CU_DH static inline void
ten_moment_vars_prim_out_cell(
  const struct gkyl_dg_calc_ten_moment_vars *up, const double *fluid, double *GKYL_RESTRICT prim_out
)
{
  int nn = up->num_nodes;
  double qnodal[10 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  double vnodal[10 * DG_CALC_TEN_MOMENT_VARS_MAX_NODES];
  ten_moment_vars_nodal(up, 10, fluid, qnodal);
  for (int n = 0; n < nn; ++n) {
    double q[10], v[10];
    for (int m = 0; m < 10; ++m) {
      q[m] = qnodal[m * nn + n];
    }
    gkyl_ten_moment_frame_prim(q, v);
    for (int m = 0; m < 10; ++m) {
      vnodal[m * nn + n] = v[m];
    }
  }
  for (int m = 0; m < 10; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

// Fill the updater (host object, without the kernels) from the input.
static inline void
dg_calc_ten_moment_vars_set(
  struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_dg_calc_ten_moment_vars_inp *inp
)
{
  assert(inp->wv_eqn->type == GKYL_EQN_TEN_MOMENT);
  assert(inp->cbasis->poly_order == 1);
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
struct gkyl_dg_calc_ten_moment_vars *gkyl_dg_calc_ten_moment_vars_cu_dev_inew(
  const struct gkyl_dg_calc_ten_moment_vars_inp *inp
);

// Device versions of the methods.
void gkyl_dg_calc_ten_moment_vars_pressure_source_cu(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
);
void gkyl_dg_calc_ten_moment_vars_prim_out_cu(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);
