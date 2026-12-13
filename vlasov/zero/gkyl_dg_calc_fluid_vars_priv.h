// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <assert.h>

// Largest number of coefficients of a limited cell (5 equations, 8 basis functions in 3x p = 1).
#define DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP 40
// Largest number of interior Gauss-Legendre nodes of a cell (3x p = 1).
#define DG_CALC_FLUID_VARS_MAX_NODES 8

// Expansion to node values at the interior Gauss-Legendre nodes, or back.
typedef void (*fluid_nodal_t)(const double *fin, double *GKYL_RESTRICT fout);

// Pressure at the nn interior Gauss-Legendre nodes of a cell from the node values qn of the state
// and un of the flow velocity (component by component).
typedef void (*fluid_pressure_t)(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
);

// Characteristic limiter of a cell in one direction (param: the adiabatic index of Euler or the
// thermal speed of isothermal Euler).
typedef void (*fluid_limiter_t)(
  double limiter_fac, double param, const struct gkyl_wave_cell_geom *geom, double *fluid_l,
  double *fluid_c, double *fluid_r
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

typedef int (*fluid_positivity_t)(double eps, double *GKYL_RESTRICT fluid);
// Positivity limiter in a chart whose metric varies, at the volume and surface nodes.
typedef int (*fluid_chart_positivity_t)(
  double eps, const struct gkyl_gr_node_metric *metric,
  const struct gkyl_gr_face_frame *const *frame_lo,
  const struct gkyl_gr_face_frame *const *frame_up, double *GKYL_RESTRICT fluid
);

struct gkyl_dg_calc_fluid_vars {
  enum gkyl_eqn_type eqn_type; // Equation type
  const struct gkyl_wave_geom *geom; // Wave geometry for rotating solution
  double
    param; // parameter for computing primitive moments/limiting solution (vt for isothermal Euler, gas_gammas for Euler)

  int cdim; // Configuration space dimensionality
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_equations; // Equations of the system (Euler: 5, isothermal Euler: 4).

  double
    limiter_fac; // Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3))

  fluid_nodal_t to_nodal; // Expansion to node values.
  fluid_nodal_t to_modal; // Node values to expansion.
  fluid_pressure_t pressure; // Pressure at the nodes.
  fluid_limiter_t fluid_limiter[3]; // kernel for limiting slopes of fluid variables
  fluid_int_t fluid_int; // kernel for computing integrated fluid variables
  fluid_source_t fluid_source; // kernel for computing fluid source update
  fluid_em_source_t fluid_em_source; // kernel for the source update with the Lorentz force
  fluid_positivity_t fluid_positivity; // kernel for the vertex positivity limiter
  fluid_chart_positivity_t fluid_chart_positivity; // kernel for the positivity limiter of a chart

  // Grid mapped by mapc2p: the records of the geometry (acquired; host pointer, 0 on the device
  // copy and on a grid without the map), the terms of the map at the volume nodes (borrowed from
  // the records; a device pointer on the device copy) and the physical state of the slope limiter
  // (the state times the reciprocal of the projection of the Jacobian at the nodes; on the range
  // of the records).
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *vol_map;
  struct gkyl_array *phys;
  // The frames of the faces and the metric at the volume nodes (borrowed from the records;
  // device pointers on the device copy), and the frames per direction in an element of the
  // frames, for the positivity limiter of a chart.
  const struct gkyl_array *face_frame;
  const struct gkyl_array *metric_vol;
  int num_face_rec;
  // Edges of the range that lie on an axis of the chart ([dir] lower, [dir + cdim] upper).
  bool axis[2 * GKYL_MAX_CDIM];
  // Direction whose dual vector gives the first tangent of the frame of the center of a cell of
  // the mapped grid, by direction of the normal (the next direction, as the faces of the map).
  int tan_dir[3];

  uint32_t flags;
  struct gkyl_dg_calc_fluid_vars *on_dev; // pointer to itself or device data
};

// Positivity limiter of a chart in the cell idx of conf_range: the frames of the lower faces of
// the cell, those of its upper faces (the lower faces of its upper neighbours) and the metric of
// its volume nodes. A face on an edge of conf_range that is an axis of the chart takes frames
// with lenr = 0, which the kernel leaves out.
GKYL_CU_DH static inline void
fluid_vars_chart_positivity_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, const int *idx,
  double eps, struct gkyl_array *fluid
)
{
  int cdim = conf_range->ndim, num_face_rec = up->num_face_rec;
  long loc = gkyl_range_idx(conf_range, idx);
  const struct gkyl_gr_face_frame *frame_lo[GKYL_MAX_CDIM], *frame_up[GKYL_MAX_CDIM];
  const struct gkyl_gr_face_frame *frame_c =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->face_frame, loc);
  // At most 4 surface nodes per face (p = 1 in 3x).
  const struct gkyl_gr_face_frame no_face[4] = {
    {.lenr = 0.0},
    {.lenr = 0.0},
    {.lenr = 0.0},
    {.lenr = 0.0},
  };
  int idx_up[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    for (int k = 0; k < cdim; ++k) {
      idx_up[k] = idx[k];
    }
    idx_up[d] = idx_up[d] + 1;
    const struct gkyl_gr_face_frame *frame_n = (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(
      up->face_frame, gkyl_range_idx(conf_range, idx_up)
    );
    bool is_axis_lo = up->axis[d] && idx[d] == conf_range->lower[d];
    bool is_axis_up = up->axis[d + cdim] && idx[d] == conf_range->upper[d];
    frame_lo[d] = is_axis_lo ? no_face : &frame_c[d * num_face_rec];
    frame_up[d] = is_axis_up ? no_face : &frame_n[d * num_face_rec];
  }
  up->fluid_chart_positivity(
    eps, (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(up->metric_vol, loc), frame_lo,
    frame_up, (double *)gkyl_array_fetch(fluid, loc)
  );
}

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide), by cdim;
// the slope limiter kernels by direction, then by cdim. The node transforms and integrated-variable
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

// Euler, [rho, rho ux, rho uy, rho uz, E]: source, slope limiter and vertex positivity limiter
// kernels.
GKYL_CU_D static const fluid_source_t fluid_source_kernels[3] = {
  fluid_vars_source_1x_ser_p1, fluid_vars_source_2x_ser_p1, fluid_vars_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_em_source_kernels[3] = {
  fluid_vars_em_source_1x_ser_p1, fluid_vars_em_source_2x_ser_p1, fluid_vars_em_source_3x_ser_p1
};
GKYL_CU_D static const fluid_limiter_t fluid_limiter_kernels[3][3] = {
  {fluid_vars_limiterx_1x_ser_p1, fluid_vars_limiterx_2x_ser_p1, fluid_vars_limiterx_3x_ser_p1},
  {NULL, fluid_vars_limitery_2x_ser_p1, fluid_vars_limitery_3x_ser_p1},
  {NULL, NULL, fluid_vars_limiterz_3x_ser_p1}
};
GKYL_CU_D static const fluid_positivity_t fluid_positivity_kernels[3] = {
  fluid_vars_positivity_1x_ser_p1, fluid_vars_positivity_2x_ser_p1, fluid_vars_positivity_3x_ser_p1
};

GKYL_CU_D static const fluid_chart_positivity_t fluid_chart_positivity_kernels[3] = {
  fluid_vars_chart_positivity_1x_ser_p1, fluid_vars_chart_positivity_2x_ser_p1,
  fluid_vars_chart_positivity_3x_ser_p1
};

// Isothermal Euler, [rho, rho ux, rho uy, rho uz] with p = vt^2 rho: source, slope limiter and
// vertex positivity limiter kernels.
GKYL_CU_D static const fluid_source_t fluid_iso_source_kernels[3] = {
  fluid_vars_iso_source_1x_ser_p1, fluid_vars_iso_source_2x_ser_p1, fluid_vars_iso_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_iso_em_source_kernels[3] = {
  fluid_vars_iso_em_source_1x_ser_p1, fluid_vars_iso_em_source_2x_ser_p1,
  fluid_vars_iso_em_source_3x_ser_p1
};
GKYL_CU_D static const fluid_limiter_t fluid_iso_limiter_kernels[3][3] = {
  {fluid_vars_iso_limiterx_1x_ser_p1, fluid_vars_iso_limiterx_2x_ser_p1,
   fluid_vars_iso_limiterx_3x_ser_p1},
  {NULL, fluid_vars_iso_limitery_2x_ser_p1, fluid_vars_iso_limitery_3x_ser_p1},
  {NULL, NULL, fluid_vars_iso_limiterz_3x_ser_p1}
};
GKYL_CU_D static const fluid_positivity_t fluid_iso_positivity_kernels[3] = {
  fluid_vars_iso_positivity_1x_ser_p1, fluid_vars_iso_positivity_2x_ser_p1,
  fluid_vars_iso_positivity_3x_ser_p1
};

GKYL_CU_D static const fluid_chart_positivity_t fluid_iso_chart_positivity_kernels[3] = {
  fluid_vars_iso_chart_positivity_1x_ser_p1, fluid_vars_iso_chart_positivity_2x_ser_p1,
  fluid_vars_iso_chart_positivity_3x_ser_p1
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
  int tan_dir_1x[3] = {1, 2, 0}, tan_dir_2x[3] = {1, 0, 0}, tan_dir_3x[3] = {1, 2, 0};
  for (int d = 0; d < 3; ++d) {
    up->tan_dir[d] = cdim == 1 ? tan_dir_1x[d] : (cdim == 2 ? tan_dir_2x[d] : tan_dir_3x[d]);
  }
  up->to_nodal = fluid_to_nodal_kernels[cdim - 1];
  up->to_modal = fluid_to_modal_kernels[cdim - 1];
  up->pressure = is_iso ? fluid_vars_pressure_iso : fluid_vars_pressure_euler;
  up->fluid_int = fluid_int_kernels[cdim - 1];
  up->fluid_source = is_iso ? fluid_iso_source_kernels[cdim - 1] : fluid_source_kernels[cdim - 1];
  up->fluid_em_source = is_iso ? fluid_iso_em_source_kernels[cdim - 1] :
                                 fluid_em_source_kernels[cdim - 1];
  up->fluid_positivity = is_iso ? fluid_iso_positivity_kernels[cdim - 1] :
                                  fluid_positivity_kernels[cdim - 1];
  up->fluid_chart_positivity = is_iso ? fluid_iso_chart_positivity_kernels[cdim - 1] :
                                        fluid_chart_positivity_kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    up->fluid_limiter[d] = is_iso ? fluid_iso_limiter_kernels[d][cdim - 1] :
                                    fluid_limiter_kernels[d][cdim - 1];
  }
}

/**
 * Characteristic limiter of one cell with the frames geom of its directions. The first direction
 * limits the cell in place; every other direction limits a copy of the unlimited cell and adds
 * its change, so each direction sees the same cell and the result does not depend on the order of
 * the directions. The kernels read only the cell averages of the neighbors, which the limiter
 * does not change.
 *
 * @param up Updater.
 * @param geom Frames of the directions of the cell (norm, tau1, tau2).
 * @param range Range of the state array.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
fluid_vars_limiter_cell_frames(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_wave_cell_geom *geom,
  const struct gkyl_range *range, const int *idx, struct gkyl_array *fluid
)
{
  int ncomp = fluid->ncomp, idx_nb[GKYL_MAX_DIM];
  double fluid_unlim[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
  double fluid_dir[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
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
      up->fluid_limiter[dir](up->limiter_fac, up->param, geom, fluid_l, fluid_c, fluid_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        fluid_dir[k] = fluid_unlim[k];
      }
      up->fluid_limiter[dir](up->limiter_fac, up->param, geom, fluid_l, fluid_dir, fluid_r);
      for (int k = 0; k < ncomp; ++k) {
        fluid_c[k] += fluid_dir[k] - fluid_unlim[k];
      }
    }
  }
}

/**
 * Characteristic limiter of one cell of a grid without the map mapc2p, with the frames of the wave
 * geometry of the updater (those of the lower faces of the cell).
 *
 * @param up Updater.
 * @param range Range of the state array.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
fluid_vars_limiter_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  fluid_vars_limiter_cell_frames(up, gkyl_wave_geom_get(up->geom, idx), range, idx, fluid);
}

/**
 * Frames of the center of a cell of a grid mapped by mapc2p, one per direction: the normal is
 * along the sum over the volume nodes of J e^d, the first tangent along the sum of J e^t for the
 * direction t that follows d, without its part along the normal, and the second their cross
 * product, as the frames of the faces of the map. The frame of a cell that a reflection or a
 * rotation takes to another cell is taken to the frame of that cell (up to the signs of the
 * tangents).
 *
 * @param up Updater.
 * @param dual Sum over the volume nodes of J e^a, by direction a, in orthonormal components.
 * @param geom On output, norm, tau1 and tau2 of each direction.
 */
GKYL_CU_DH static inline void
fluid_vars_frames_from_dual(
  const struct gkyl_dg_calc_fluid_vars *up, const double dual[3][3],
  struct gkyl_wave_cell_geom *geom
)
{
  for (int d = 0; d < up->cdim; ++d) {
    double *norm = geom->norm[d], *tau1 = geom->tau1[d], *tau2 = geom->tau2[d];
    const double *nd = dual[d], *td = dual[up->tan_dir[d]];
    double rnorm = 1.0 / sqrt(nd[0] * nd[0] + nd[1] * nd[1] + nd[2] * nd[2]);
    for (int i = 0; i < 3; ++i) {
      norm[i] = rnorm * nd[i];
    }
    double dot = td[0] * norm[0] + td[1] * norm[1] + td[2] * norm[2];
    for (int i = 0; i < 3; ++i) {
      tau1[i] = td[i] - dot * norm[i];
    }
    double rtau = 1.0 / sqrt(tau1[0] * tau1[0] + tau1[1] * tau1[1] + tau1[2] * tau1[2]);
    for (int i = 0; i < 3; ++i) {
      tau1[i] *= rtau;
    }
    tau2[0] = norm[1] * tau1[2] - norm[2] * tau1[1];
    tau2[1] = norm[2] * tau1[0] - norm[0] * tau1[2];
    tau2[2] = norm[0] * tau1[1] - norm[1] * tau1[0];
  }
}

/**
 * Frames of the center of a cell of a grid mapped by mapc2p (fluid_vars_frames_from_dual), from
 * the sum over the volume nodes of J e^d.
 *
 * @param up Updater.
 * @param vmap Terms of the map at the volume nodes of the cell.
 * @param geom On output, norm, tau1 and tau2 of each direction.
 */
GKYL_CU_DH static inline void
fluid_vars_center_frames(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_dg_map_vol *vmap,
  struct gkyl_wave_cell_geom *geom
)
{
  double dual[3][3] = {{0.0}};
  for (int n = 0; n < up->num_nodes; ++n) {
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        dual[a][i] += vmap[n].jac_dual[a][i];
      }
    }
  }
  fluid_vars_frames_from_dual(up, dual, geom);
}

/**
 * Physical state of one cell of a grid mapped by mapc2p: the expansion that takes the node values
 * of the state times the reciprocal of the projection of the Jacobian of the map at the nodes.
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the records.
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
 * Characteristic limiter of one cell of a grid mapped by mapc2p: limits the physical state of the
 * cell in place (the physical states of the updater, with the frames of the center of the cell,
 * fluid_vars_center_frames) and adds to the
 * state the change J (Q_lim - Q - beta) at the nodes, with J the Jacobian of the map at the nodes
 * and the constant beta of each component keeping its cell average. Only the coefficients above
 * the cell average of the state change.
 *
 * @param up Updater.
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
fluid_vars_limiter_mapped_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double phys_unlim[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
  double dphys[DG_CALC_FLUID_VARS_MAX_NODES], dphys_nodal[DG_CALC_FLUID_VARS_MAX_NODES];
  double dfluid[DG_CALC_FLUID_VARS_MAX_NODES], jac[DG_CALC_FLUID_VARS_MAX_NODES];
  double jac_modal[DG_CALC_FLUID_VARS_MAX_NODES];
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_dg_map_vol *vmap =
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc);
  for (int n = 0; n < nn; ++n) {
    jac[n] = 1.0 / vmap[n].rjac;
  }
  const double *phys_c = (const double *)gkyl_array_cfetch(up->phys, loc);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  for (int k = 0; k < ne * nn; ++k) {
    phys_unlim[k] = phys_c[k];
  }
  struct gkyl_wave_cell_geom geom;
  fluid_vars_center_frames(up, vmap, &geom);
  fluid_vars_limiter_cell_frames(up, &geom, range, idx, up->phys);
  up->to_modal(jac, jac_modal);
  for (int m = 0; m < ne; ++m) {
    for (int k = 0; k < nn; ++k) {
      dphys[k] = phys_c[m * nn + k] - phys_unlim[m * nn + k];
    }
    up->to_nodal(dphys, dphys_nodal);
    for (int n = 0; n < nn; ++n) {
      dphys_nodal[n] = jac[n] * dphys_nodal[n];
    }
    up->to_modal(dphys_nodal, dfluid);
    double beta = dfluid[0] / jac_modal[0];
    for (int k = 1; k < nn; ++k) {
      fluid_c[m * nn + k] += dfluid[k] - beta * jac_modal[k];
    }
  }
}

/**
 * Scale factors of an orthogonal chart at the volume nodes of a cell: h_i = sqrt(gamma_ii), so
 * that the orthonormal components of a covector S_i are S_i / h_i.
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the records.
 * @param scale On output, the scale factors of each node, scale[n][i].
 */
GKYL_CU_DH static inline void
fluid_vars_chart_scale(
  const struct gkyl_dg_calc_fluid_vars *up, long loc, double scale[DG_CALC_FLUID_VARS_MAX_NODES][3]
)
{
  const struct gkyl_gr_node_metric *metric =
    (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(up->metric_vol, loc);
  for (int n = 0; n < up->num_nodes; ++n) {
    scale[n][0] = sqrt(metric[n].metric[0]);
    scale[n][1] = sqrt(metric[n].metric[3]);
    scale[n][2] = sqrt(metric[n].metric[5]);
  }
}

/**
 * Physical state of one cell in an orthogonal chart, for the slope limiter. Its slopes are those
 * of the expansion that takes the node values of the state times the reciprocal of the projection
 * of J sqrt(gamma) at the nodes, with the momentum in its orthonormal components S_i / h_i there
 * (the covariant components of a smooth vector field vanish with h_i at an axis of the chart; the
 * orthonormal ones do not). Its cell average is the average of the state over that of the weight
 * J sqrt(gamma) (times h_i for a momentum component): the physical state the conserved average
 * gives, admissible when that average is, which the mean of the node values is not where the
 * weight varies strongly across a cell (next to an axis).
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the records.
 * @param fluid State of the cell.
 * @param phys On output, the physical state of the cell.
 */
GKYL_CU_DH static inline void
fluid_vars_physical_chart_cell(
  const struct gkyl_dg_calc_fluid_vars *up, long loc, const double *fluid,
  double *GKYL_RESTRICT phys
)
{
  int nn = up->num_nodes;
  const struct gkyl_dg_map_vol *vmap =
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc);
  double scale[DG_CALC_FLUID_VARS_MAX_NODES][3];
  fluid_vars_chart_scale(up, loc, scale);
  double nodal[DG_CALC_FLUID_VARS_MAX_NODES], weight[DG_CALC_FLUID_VARS_MAX_NODES];
  double weight_modal[DG_CALC_FLUID_VARS_MAX_NODES], one[DG_CALC_FLUID_VARS_MAX_NODES];
  double one_modal[DG_CALC_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    one[n] = 1.0;
  }
  up->to_modal(one, one_modal);
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], nodal);
    for (int n = 0; n < nn; ++n) {
      weight[n] = (m >= 1 && m <= 3 ? scale[n][m - 1] : 1.0) / vmap[n].rjac;
      nodal[n] = nodal[n] / weight[n];
    }
    up->to_modal(nodal, &phys[m * nn]);
    up->to_modal(weight, weight_modal);
    phys[m * nn] = one_modal[0] * fluid[m * nn] / weight_modal[0];
  }
}

/**
 * Characteristic limiter of one cell in an orthogonal chart, where the momentum of the state is
 * covariant in the basis of the chart: as fluid_vars_limiter_mapped_cell, on the physical states
 * of fluid_vars_physical_chart_cell (momentum in its orthonormal components), with the frames of
 * the center of the cell in those components. The state takes the change J h (P_lim - P - beta)
 * at the nodes, with J the Jacobian of the map times sqrt(gamma) at the nodes, h the scale factor
 * of a momentum component (1 for the other components) and the constant beta of each component
 * keeping its cell average.
 *
 * @param up Updater.
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
fluid_vars_limiter_chart_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int nn = up->num_nodes, ne = up->num_equations;
  double phys_unlim[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
  double dphys[DG_CALC_FLUID_VARS_MAX_NODES], dphys_nodal[DG_CALC_FLUID_VARS_MAX_NODES];
  double dfluid[DG_CALC_FLUID_VARS_MAX_NODES], jac[DG_CALC_FLUID_VARS_MAX_NODES];
  double jac_modal[DG_CALC_FLUID_VARS_MAX_NODES];
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_dg_map_vol *vmap =
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc);
  double scale[DG_CALC_FLUID_VARS_MAX_NODES][3];
  fluid_vars_chart_scale(up, loc, scale);

  // Dual vectors of the center of the cell, in the orthonormal components.
  double dual[3][3] = {{0.0}};
  for (int n = 0; n < nn; ++n) {
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        dual[a][i] += vmap[n].jac_dual[a][i] / scale[n][i];
      }
    }
  }
  struct gkyl_wave_cell_geom geom;
  fluid_vars_frames_from_dual(up, dual, &geom);

  const double *phys_c = (const double *)gkyl_array_cfetch(up->phys, loc);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  for (int k = 0; k < ne * nn; ++k) {
    phys_unlim[k] = phys_c[k];
  }
  fluid_vars_limiter_cell_frames(up, &geom, range, idx, up->phys);
  for (int m = 0; m < ne; ++m) {
    for (int n = 0; n < nn; ++n) {
      jac[n] = (m >= 1 && m <= 3 ? scale[n][m - 1] : 1.0) / vmap[n].rjac;
    }
    up->to_modal(jac, jac_modal);
    for (int k = 0; k < nn; ++k) {
      dphys[k] = phys_c[m * nn + k] - phys_unlim[m * nn + k];
    }
    up->to_nodal(dphys, dphys_nodal);
    for (int n = 0; n < nn; ++n) {
      dphys_nodal[n] = jac[n] * dphys_nodal[n];
    }
    up->to_modal(dphys_nodal, dfluid);
    double beta = dfluid[0] / jac_modal[0];
    for (int k = 1; k < nn; ++k) {
      fluid_c[m * nn + k] += dfluid[k] - beta * jac_modal[k];
    }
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
 * @param loc Linear index of the cell in the range of the records.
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
