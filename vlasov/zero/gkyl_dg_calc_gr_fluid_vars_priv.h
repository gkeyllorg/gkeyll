// Private header: not for direct use
#pragma once

#include <gkyl_dg_array_mask_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_gr_euler_kernels.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_mhd_kernels.h>
#include <gkyl_gr_ultra_rel_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1) and of equations.
#define DG_CALC_GR_FLUID_VARS_MAX_NODES 8
#define DG_CALC_GR_FLUID_VARS_MAX_EQNS 9
// Node primitive variables [v^x, v^y, v^z, J p, cs^2, 1/W^2].
#define DG_CALC_GR_FLUID_VARS_NUM_PRIM 6

typedef void (*gr_fluid_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
// Functions of the system: the primitive variables of a node, for the update (rjac is the
// reciprocal of the density factor of the state) and for output.
typedef void (*gr_fluid_vars_node_prim_t)(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame, double rjac,
  const double *q, double *prim
);
typedef void (*gr_fluid_vars_node_prim_out_t)(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *node,
  const double *q, double *v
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

// Systems of the updater.
enum dg_calc_gr_fluid_vars_sys {
  DG_CALC_GR_FLUID_VARS_EULER = 0, // Gas with a rest-mass density.
  DG_CALC_GR_FLUID_VARS_ULTRA_REL = 1, // Ultra-relativistic gas.
  DG_CALC_GR_FLUID_VARS_MHD = 2 // Ideal MHD.
};

struct gkyl_dg_calc_gr_fluid_vars {
  // Equation object, where this object lives (host or device): its source is that of
  // gkyl_dg_calc_gr_fluid_vars_eqn_source.
  const struct gkyl_wv_eqn *wv_eqn;
  enum dg_calc_gr_fluid_vars_sys sys; // System.
  struct sr_euler_eos eos; // Equation of state (gas with a rest-mass density, MHD).
  double gas_gamma; // Adiabatic index (ultra-relativistic gas).
  int cdim; // Configuration-space dimensions.
  int num_equations; // Equations of the system.
  int num_prim_out; // Primitive variables for output.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  // The energy seen by the Eulerian observer is the component energy_comp of the state plus
  // rest_fac times its component 0 (tau + D, or E).
  int energy_comp;
  double rest_fac;
  // Geometry of the interior nodes in the node geometry and the terms of the map there, an element per
  // cell (acquired).
  const struct gkyl_array *vol_gr_geom;
  const struct gkyl_array *vol_map;
  // Mask of the live cells (host pointer on the host struct, device pointer on the device copy);
  // a mask of no type, true everywhere, without excised cells.
  struct gkyl_dg_array_mask *mask;
  gr_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  gr_fluid_vars_nodal_t to_modal; // Node values to expansion.
  gr_fluid_vars_node_prim_t node_prim; // Primitive variables of a node.
  gr_fluid_vars_node_prim_out_t node_prim_out; // Primitive variables of a node for output.

  uint32_t flags;
  struct gkyl_dg_calc_gr_fluid_vars *on_dev; // pointer to itself or device data
};

// The values of an excised cell: zero.
GKYL_CU_DH static inline void
gr_fluid_vars_zero_cell(int num_comp, double *GKYL_RESTRICT out)
{
  for (int c = 0; c < num_comp; ++c) {
    out[c] = 0.0;
  }
}

// Primitive variables of a node (gas with a rest-mass density).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_euler(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame, double rjac,
  const double *q, double *prim
)
{
  gr_euler_node_prim(&up->eos, frame->norm, frame->tau1, frame->tau2, q, prim);
}

// Primitive variables of a node (ultra-relativistic gas).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_ultra_rel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame, double rjac,
  const double *q, double *prim
)
{
  gr_ultra_rel_euler_node_prim(up->gas_gamma, frame->norm, frame->tau1, frame->tau2, q, prim);
}

// Primitive variables of a node (MHD).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_mhd(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_face_frame *frame, double rjac,
  const double *q, double *prim
)
{
  gr_mhd_node_prim(&up->eos, frame->norm, frame->tau1, frame->tau2, rjac, q, prim);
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

// Primitive variables of a node for output (MHD).
GKYL_CU_DH static inline void
gr_fluid_vars_node_prim_out_mhd(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *node,
  const double *q, double *v
)
{
  gr_mhd_node_prim_out(&up->eos, node, q, v);
}

// Set the kernels and the functions of the system of the updater.
GKYL_CU_D static void
gr_fluid_vars_set_kernels(struct gkyl_dg_calc_gr_fluid_vars *up)
{
  int cdim = up->cdim;
  up->to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  switch (up->sys) {
    case DG_CALC_GR_FLUID_VARS_ULTRA_REL:
      up->node_prim = gr_fluid_vars_node_prim_ultra_rel;
      up->node_prim_out = gr_fluid_vars_node_prim_out_ultra_rel;
      break;
    case DG_CALC_GR_FLUID_VARS_MHD:
      up->node_prim = gr_fluid_vars_node_prim_mhd;
      up->node_prim_out = gr_fluid_vars_node_prim_out_mhd;
      break;
    default:
      up->node_prim = gr_fluid_vars_node_prim_euler;
      up->node_prim_out = gr_fluid_vars_node_prim_out_euler;
      break;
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

// Primitive variables [v^x, v^y, v^z, J p, cs^2, 1/W^2] at the interior nodes of a cell from its
// state, the geometry of its nodes and the terms of the map there.
GKYL_CU_DH static inline void
gr_fluid_vars_advance_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *geom,
  const struct gkyl_dg_map_vol *map, const double *fluid, double *GKYL_RESTRICT prim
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
    up->node_prim(up, &geom[n].frame, map[n].rjac, q, pn);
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
  int nn = up->num_nodes, ne = up->num_equations, np = up->num_prim_out;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double vnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  for (int n = 0; n < nn; ++n) {
    double q[DG_CALC_GR_FLUID_VARS_MAX_EQNS], v[DG_CALC_GR_FLUID_VARS_MAX_EQNS];
    for (int m = 0; m < ne; ++m) {
      q[m] = qnodal[m * nn + n];
    }
    up->node_prim_out(up, &geom[n], q, v);
    for (int m = 0; m < np; ++m) {
      vnodal[m * nn + n] = v[m];
    }
  }
  for (int m = 0; m < np; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

// Cell averages of the components of the state of a cell and of its energy at infinity,
// J (alpha E - beta^i S_i), the mean of its values at the interior nodes.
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

// Bound of the largest characteristic speed of the state of a cell at its interior nodes, in the
// frame of the Eulerian observer (MHD; gr_mhd_node_speed_bound).
GKYL_CU_DH static inline double
gr_fluid_vars_max_speed_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_gr_node_geom *geom,
  const struct gkyl_dg_map_vol *map, const double *fluid
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  double smax = 0.0;
  for (int n = 0; n < nn; ++n) {
    double q[DG_CALC_GR_FLUID_VARS_MAX_EQNS];
    for (int m = 0; m < ne; ++m) {
      q[m] = map[n].rjac * qnodal[m * nn + n];
    }
    smax = fmax(smax, gr_mhd_node_speed_bound(&up->eos, &geom[n].frame, q));
  }
  return smax;
}

// Source of the equation object of a cell (see gkyl_dg_calc_gr_fluid_vars_eqn_source): the source
// of the evolved state at each node.
GKYL_CU_DH static inline void
gr_fluid_vars_eqn_source_cell(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const double *fluid, double *GKYL_RESTRICT rhs
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double qnodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  double snodal[DG_CALC_GR_FLUID_VARS_MAX_EQNS * DG_CALC_GR_FLUID_VARS_MAX_NODES];
  gr_fluid_vars_cell_nodal(up, fluid, qnodal);
  for (int n = 0; n < nn; ++n) {
    double q[DG_CALC_GR_FLUID_VARS_MAX_EQNS], sn[DG_CALC_GR_FLUID_VARS_MAX_EQNS];
    for (int m = 0; m < ne; ++m) {
      q[m] = qnodal[m * nn + n];
    }
    gkyl_wv_eqn_source(up->wv_eqn, q, sn);
    for (int m = 0; m < ne; ++m) {
      snodal[m * nn + n] = sn[m];
    }
  }
  for (int m = 0; m < ne; ++m) {
    double sm[DG_CALC_GR_FLUID_VARS_MAX_NODES];
    up->to_modal(&snodal[m * nn], sm);
    for (int k = 0; k < nn; ++k) {
      rhs[m * nn + k] += sm[k];
    }
  }
}

/**
 * Fill the updater (host object, with the host handles of the arrays of the node geometry, acquired)
 * from the input; the kernels are set by gr_fluid_vars_set_kernels where the object lives.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void gr_fluid_vars_set(
  struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_dg_calc_gr_fluid_vars_inp *inp
);
