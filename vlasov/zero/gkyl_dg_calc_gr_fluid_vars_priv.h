// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_gr_euler_kernels.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_ultra_rel_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1) and of equations.
#define DG_CALC_GR_FLUID_VARS_MAX_NODES 8
#define DG_CALC_GR_FLUID_VARS_MAX_EQNS 5
// Node primitive variables [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
#define DG_CALC_GR_FLUID_VARS_NUM_PRIM 6

typedef void (*gr_fluid_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
// Characteristic slope limiter of the gas with a rest-mass density and of the ultra-relativistic
// gas.
typedef void (*gr_fluid_vars_limiter_euler_t)(
  double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_gr_face_frame *frame,
  double *fluid_l, double *fluid_c, double *fluid_r
);
typedef void (*gr_fluid_vars_limiter_ultra_rel_t)(
  double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l,
  double *fluid_c, double *fluid_r
);
typedef int (*gr_fluid_vars_positivity_t)(
  double eps, const struct gkyl_gr_node_geom *geom,
  const struct gkyl_gr_face_frame *const *frame_lo,
  const struct gkyl_gr_face_frame *const *frame_up, double *GKYL_RESTRICT fluid
);
// Functions of the system: the primitive variables of a node, for the update and for output, and
// the slope limiter of a direction.
typedef void (*gr_fluid_vars_node_prim_t)(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame,
  const double *q, double *prim
);
typedef void (*gr_fluid_vars_node_prim_out_t)(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *node,
  const double *q, double *v
);
typedef void (*gr_fluid_vars_limit_t)(
  const struct gkyl_dg_calc_gr_fluid_vars *up, int dir, const struct gkyl_gr_face_frame *frame,
  double *fluid_l, double *fluid_c, double *fluid_r
);

// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const gr_fluid_vars_nodal_t gr_fluid_vars_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const gr_fluid_vars_nodal_t gr_fluid_vars_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};
// Positivity limiter by system ([0] the gas with a rest-mass density, [1] the ultra-relativistic
// gas) and cdim.
GKYL_CU_D static const gr_fluid_vars_positivity_t gr_fluid_vars_positivity_kernels[2][3] = {
  {fluid_vars_gr_positivity_1x_ser_p1, fluid_vars_gr_positivity_2x_ser_p1,
   fluid_vars_gr_positivity_3x_ser_p1},
  {fluid_vars_gr_ultra_rel_positivity_1x_ser_p1, fluid_vars_gr_ultra_rel_positivity_2x_ser_p1,
   fluid_vars_gr_ultra_rel_positivity_3x_ser_p1}
};

// Characteristic slope limiter by cdim and direction: the gas with a rest-mass density and the
// ultra-relativistic gas.
GKYL_CU_D static const gr_fluid_vars_limiter_euler_t gr_fluid_vars_limiter_euler_kernels[3][3] = {
  {fluid_vars_gr_limiterx_1x_ser_p1, NULL, NULL},
  {fluid_vars_gr_limiterx_2x_ser_p1, fluid_vars_gr_limitery_2x_ser_p1, NULL},
  {fluid_vars_gr_limiterx_3x_ser_p1, fluid_vars_gr_limitery_3x_ser_p1,
   fluid_vars_gr_limiterz_3x_ser_p1}
};
GKYL_CU_D static const gr_fluid_vars_limiter_ultra_rel_t
  gr_fluid_vars_limiter_ultra_rel_kernels[3][3] = {
    {fluid_vars_gr_ultra_rel_limiterx_1x_ser_p1, NULL, NULL},
    {fluid_vars_gr_ultra_rel_limiterx_2x_ser_p1, fluid_vars_gr_ultra_rel_limitery_2x_ser_p1, NULL},
    {fluid_vars_gr_ultra_rel_limiterx_3x_ser_p1, fluid_vars_gr_ultra_rel_limitery_3x_ser_p1,
     fluid_vars_gr_ultra_rel_limiterz_3x_ser_p1}
};

struct gkyl_dg_calc_gr_fluid_vars {
  struct sr_euler_eos eos; // Equation of state (gas with a rest-mass density).
  double gas_gamma; // Adiabatic index (ultra-relativistic gas).
  int cdim; // Configuration-space dimensions.
  int num_equations; // Equations of the system.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_face_nodes; // Surface Gauss-Legendre nodes of a face (2^(cdim-1)).
  // The energy seen by the Eulerian observer is the component energy_comp of the state plus
  // rest_fac times its component 0 (tau + D, or E).
  int energy_comp;
  double rest_fac;
  // Geometry of the records, a record per node of every cell (acquired): the geometry of the
  // interior nodes, their metric, the frames of the nodes of the lower faces, and the frames of
  // the cell centers (or NULL).
  const struct gkyl_array *node_geom;
  const struct gkyl_array *vol;
  const struct gkyl_array *face_frame;
  const struct gkyl_array *center_frame;
  struct gkyl_array *q; // State divided by sqrt(gamma) at the interior nodes (with center_frame).
  double limiter_fac; // Factor of the neighbor differences in the characteristic limiter.
  gr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  gr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  gr_fluid_vars_node_prim_t node_prim; // Primitive variables of a node.
  gr_fluid_vars_node_prim_out_t node_prim_out; // Primitive variables of a node for output.
  gr_fluid_vars_positivity_t positivity; // Positivity limiter.
  gr_fluid_vars_limit_t limit; // Characteristic slope limiter of a direction.
  gr_fluid_vars_limiter_euler_t limiter_euler[3]; // Its kernels (gas with a rest-mass density).
  gr_fluid_vars_limiter_ultra_rel_t limiter_ultra_rel[3]; // Its kernels (ultra-relativistic gas).

  uint32_t flags;
  struct gkyl_dg_calc_gr_fluid_vars *on_dev; // pointer to itself or device data
};

// Primitive variables of a node (gas with a rest-mass density).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_euler(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame,
  const double *q, double *prim
)
{
  gr_euler_node_prim(&up->eos, frame->norm, frame->tau1, frame->tau2, q, prim);
}

// Primitive variables of a node (ultra-relativistic gas).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_ultra_rel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame,
  const double *q, double *prim
)
{
  gr_ultra_rel_euler_node_prim(up->gas_gamma, frame->norm, frame->tau1, frame->tau2, q, prim);
}

// Primitive variables of a node for output (gas with a rest-mass density).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_out_euler(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *node,
  const double *q, double *v
)
{
  gr_euler_node_prim_out(&up->eos, node, q, v);
}

// Primitive variables of a node for output (ultra-relativistic gas).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_out_ultra_rel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *node,
  const double *q, double *v
)
{
  gr_ultra_rel_euler_node_prim_out(up->gas_gamma, node, q, v);
}

// Characteristic slope limiter of direction dir (gas with a rest-mass density).
GKYL_CU_DH static inline void
gr_fluid_vars_limit_euler(
  const struct gkyl_dg_calc_gr_fluid_vars *up, int dir, const struct gkyl_gr_face_frame *frame,
  double *fluid_l, double *fluid_c, double *fluid_r
)
{
  up->limiter_euler[dir](up->limiter_fac, &up->eos, frame, fluid_l, fluid_c, fluid_r);
}

// Characteristic slope limiter of direction dir (ultra-relativistic gas).
GKYL_CU_DH static inline void
gr_fluid_vars_limit_ultra_rel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, int dir, const struct gkyl_gr_face_frame *frame,
  double *fluid_l, double *fluid_c, double *fluid_r
)
{
  up->limiter_ultra_rel[dir](up->limiter_fac, up->gas_gamma, frame, fluid_l, fluid_c, fluid_r);
}

/**
 * Characteristic limiter of one cell, in the orthonormal frame of the cell center. The first
 * direction limits the cell in place; every other direction limits a copy of the unlimited cell
 * and adds its change, so each direction sees the same cell and the result does not depend on the
 * order of the directions. The kernels read only the cell averages of the neighbors, which the
 * limiter does not change.
 *
 * @param up Updater.
 * @param range Range of the state array.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
gr_fluid_vars_limiter_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int ncomp = up->num_equations * up->num_nodes, idx_nb[GKYL_MAX_DIM];
  double fluid_unlim[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double fluid_dir[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->center_frame, loc);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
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
      up->limit(up, dir, frame, fluid_l, fluid_c, fluid_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        fluid_dir[k] = fluid_unlim[k];
      }
      up->limit(up, dir, frame, fluid_l, fluid_dir, fluid_r);
      for (int k = 0; k < ncomp; ++k) {
        fluid_c[k] += fluid_dir[k] - fluid_unlim[k];
      }
    }
  }
}

// Node values of the state of a cell: num_equations blocks of num_nodes.
GKYL_CU_DH static inline void
gr_fluid_vars_cell_nodal(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const double *fluid, double *qnodal
)
{
  int nn = up->num_nodes;
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
}

// Primitive variables [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2] at the interior nodes of a cell
// from its state and the geometry of its nodes.
GKYL_CU_DH static inline void
gr_fluid_vars_advance_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *geom,
  const double *fluid, double *GKYL_RESTRICT prim
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  for (int n = 0; n < nn; ++n) {
    double q[DG_CALC_GR_FLUID_VARS_MAX_EQNS], pn[DG_CALC_GR_FLUID_VARS_NUM_PRIM];
    for (int m = 0; m < ne; ++m) {
      q[m] = qnodal[m * nn + n];
    }
    up->node_prim(up, &geom[n].frame, q, pn);
    for (int m = 0; m < DG_CALC_GR_FLUID_VARS_NUM_PRIM; ++m) {
      prim[m * nn + n] = pn[m];
    }
  }
}

// Expansions of the primitive variables for output of a cell from its state.
GKYL_CU_DH static inline void
gr_fluid_vars_prim_out_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *geom,
  const double *fluid, double *GKYL_RESTRICT prim_out
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double vnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  for (int n = 0; n < nn; ++n) {
    double q[DG_CALC_GR_FLUID_VARS_MAX_EQNS], v[DG_CALC_GR_FLUID_VARS_MAX_EQNS];
    for (int m = 0; m < ne; ++m) {
      q[m] = qnodal[m * nn + n];
    }
    up->node_prim_out(up, &geom[n], q, v);
    for (int m = 0; m < ne; ++m) {
      vnodal[m * nn + n] = v[m];
    }
  }
  for (int m = 0; m < ne; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

// Cell averages of the components of the state of a cell and of its energy at infinity,
// sqrt(gamma) (alpha E - beta^i S_i), the mean of its values at the interior nodes.
GKYL_CU_DH static inline void
gr_fluid_vars_integrated_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *geom,
  const double *fluid, double *GKYL_RESTRICT integ
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  double winv = 1.0 / nn;
  for (int m = 0; m < ne; ++m) {
    integ[m] = 0.0;
    for (int n = 0; n < nn; ++n) {
      integ[m] += winv * qnodal[m * nn + n];
    }
  }
  double energy_inf = 0.0;
  for (int n = 0; n < nn; ++n) {
    const struct gkyl_gr_metric_point *mp = &geom[n].metric;
    double energy = qnodal[up->energy_comp * nn + n] + up->rest_fac * qnodal[n];
    energy_inf += winv * (mp->lapse * energy - mp->shift[0] * qnodal[nn + n] -
                          mp->shift[1] * qnodal[2 * nn + n] - mp->shift[2] * qnodal[3 * nn + n]);
  }
  integ[ne] = energy_inf;
}

/**
 * Characteristic limiter of one cell of the state divided by sqrt(gamma) at the nodes (q): limits q
 * in place (gr_fluid_vars_limiter_cell) and adds to the state the change sqrt(gamma) (q_lim - q -
 * beta) at the nodes, where the constant beta of each component keeps its cell average. Only the
 * coefficients above the cell average of the state change.
 *
 * @param up Updater.
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
gr_fluid_vars_limiter_q_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double q_unlim[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double dq[DG_CALC_GR_FLUID_VARS_MAX_NODES], dq_nodal[DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double dfluid[DG_CALC_GR_FLUID_VARS_MAX_NODES], sqrt_det_modal[DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double sqrt_det[DG_CALC_GR_FLUID_VARS_MAX_NODES];
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_gr_node_metric *metric =
    (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(up->vol, loc);
  for (int n = 0; n < nn; ++n) {
    sqrt_det[n] = metric[n].sqrt_det;
  }
  const double *q_c = (const double *)gkyl_array_cfetch(up->q, loc);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  for (int k = 0; k < ne * nn; ++k) {
    q_unlim[k] = q_c[k];
  }
  gr_fluid_vars_limiter_cell(up, range, idx, up->q);
  up->to_modal(sqrt_det, sqrt_det_modal);
  for (int m = 0; m < ne; ++m) {
    for (int k = 0; k < nn; ++k) {
      dq[k] = q_c[m * nn + k] - q_unlim[m * nn + k];
    }
    up->to_nodal(dq, dq_nodal);
    for (int n = 0; n < nn; ++n) {
      dq_nodal[n] = sqrt_det[n] * dq_nodal[n];
    }
    up->to_modal(dq_nodal, dfluid);
    double beta = dfluid[0] / sqrt_det_modal[0];
    for (int k = 1; k < nn; ++k) {
      fluid_c[m * nn + k] += dfluid[k] - beta * sqrt_det_modal[k];
    }
  }
}
