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
typedef void (*gr_fluid_vars_node_prim_t)(
  const struct gkyl_wv_eqn *eqn, const double *norm, const double *tau1, const double *tau2,
  const double *q, double *prim
);
typedef void (*gr_fluid_vars_node_prim_out_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_node_geom *node, const double *q, double *v
);
typedef int (*gr_fluid_vars_positivity_t)(
  double eps, const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_gr_node_geom *geom,
  const struct gkyl_gr_face_frame *const *frame_lo,
  const struct gkyl_gr_face_frame *const *frame_up, double *GKYL_RESTRICT fluid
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

struct gkyl_dg_calc_gr_fluid_vars {
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object (acquired).
  int cdim; // Configuration-space dimensions.
  int num_equations; // Equations of the system.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_face_nodes; // Surface Gauss-Legendre nodes of a face (2^(cdim-1)).
  // The energy seen by the Eulerian observer is the component energy_comp of the state plus
  // rest_fac times its component 0 (tau + D, or E).
  int energy_comp;
  double rest_fac;
  const struct gkyl_array *node_geom; // Geometry of the interior nodes (acquired).
  const struct gkyl_array *face_frame; // Frames of the nodes of the lower faces (acquired).
  gr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  gr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  gr_fluid_vars_node_prim_t node_prim; // Primitive variables of a node.
  gr_fluid_vars_node_prim_out_t node_prim_out; // Primitive variables of a node for output.
  gr_fluid_vars_positivity_t positivity; // Positivity limiter.

  uint32_t flags;
  struct gkyl_dg_calc_gr_fluid_vars *on_dev; // pointer to itself or device data
};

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
    const struct gkyl_gr_face_frame *frame = &geom[n].frame;
    up->node_prim(up->wv_eqn, frame->norm, frame->tau1, frame->tau2, q, pn);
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
    up->node_prim_out(up->wv_eqn, &geom[n], q, v);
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
