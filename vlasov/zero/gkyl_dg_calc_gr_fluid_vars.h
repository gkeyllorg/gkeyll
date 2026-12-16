#pragma once

#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_gr_fluid_vars gkyl_dg_calc_gr_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_gr_fluid_vars_inp {
  // Wave equation object: gkyl_wv_gr_euler or gkyl_wv_gr_ultra_rel_euler, which selects the
  // system.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Records of the geometry of the grid in the spacetime (gkyl_dg_metric_records with metric_func
  // and with_fluid_terms): the metric, its gradient and an orthonormal frame at the 2^cdim interior
  // Gauss-Legendre nodes of each cell (node_geom) and the terms of the map there (vol_map), the
  // frames of the 2^(cdim-1) surface Gauss-Legendre nodes of the lower faces of each cell (face),
  // and with gkyl_dg_calc_gr_fluid_vars_limiter the orthonormal frames of the center of each cell
  // to which the characteristic limiter rotates (center, with with_center).
  const struct gkyl_dg_metric_records *records;
  // Factor of the differences of the neighboring cell averages in the characteristic limiter
  // (0: the default, 1/sqrt(3)).
  double limiter_fac;
  // Edges of the range that lie on an axis of the chart ([dir] lower, [dir + cdim] upper): the
  // positivity limiter leaves the nodes of their faces out.
  bool axis[2 * GKYL_MAX_CDIM];
  bool use_gpu; // Must be false: the updater is host only.
};

/**
 * Create an updater for the variables of the general relativistic Euler equations at polynomial
 * order 1, in the state J [D, S_x, S_y, S_z, tau] (gkyl_wv_gr_euler.h) or J [E, S_x, S_y, S_z]
 * (gkyl_wv_gr_ultra_rel_euler.h), J the Jacobian of the map of the grid times sqrt(gamma): the
 * primitive variables at the 2^cdim interior Gauss-Legendre nodes of each cell (the node order of
 * gkyl_dg_conf_nodal), their expansions for output, the characteristic slope limiter, the
 * positivity limiter and the integrated quantities. Every node takes one primitive recovery, that
 * of the special relativistic system from the components of its own node value of the state in the
 * orthonormal frame of the node.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_gr_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_gr_fluid_vars *gkyl_dg_calc_gr_fluid_vars_inew(
  const struct gkyl_dg_calc_gr_fluid_vars_inp *inp
);

/**
 * Number of components of the output of gkyl_dg_calc_gr_fluid_vars_integrated: the equations of
 * the system and the energy at infinity.
 *
 * @param up Updater.
 * @return Number of integrated quantities.
 */
int gkyl_dg_calc_gr_fluid_vars_num_integrated(const struct gkyl_dg_calc_gr_fluid_vars *up);

/**
 * Primitive variables at the interior Gauss-Legendre nodes, as the volume term of the equation
 * object takes them: six blocks of 2^cdim node values, [v^x, v^y, v^z, J p, cs^2, 1/W^2], with v^i
 * the velocity seen by the Eulerian observer (index up, coordinate basis), p the pressure, cs the
 * sound speed and W the Lorentz factor.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state (admissible at the nodes).
 * @param prim Output node primitive variables (6*2^cdim components).
 */
void gkyl_dg_calc_gr_fluid_vars_advance(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Primitive variables for output from the state without the Jacobian of the map,
 * sqrt(gamma) [D, S_i, tau] or sqrt(gamma) [E, S_i], without its factor sqrt(gamma): the expansions
 * that take the recovered values at the interior Gauss-Legendre nodes, [rho, v^x, v^y, v^z, p]
 * for the gas with a rest-mass density (rho) and [e, v^x, v^y, v^z] for the ultra-relativistic
 * gas (e the rest-frame energy density).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state without the Jacobian of the map (admissible at the nodes).
 * @param prim_out Output expansions (one block per equation of the system).
 */
void gkyl_dg_calc_gr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Positivity limiter of the state (Zhang & Shu 2010) at the points where the scheme reads it:
 * in every cell the slopes are scaled so that, at each interior and each surface Gauss-Legendre
 * node, the components of the state in the orthonormal frame of the node stay in the admissible
 * set of the special relativistic system, D (where the system has it) and the concave function q
 * above eps times their values at the cell average. The nodes of a face on an axis of the chart
 * (the axis of the input) are left out: no state is formed there. The cell averages are untouched;
 * a cell whose average is inadmissible in the metric of one of its points is left as is.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range: a sub-range of the range the arrays are defined
 *   on, with one layer of cells beyond it in every direction (the frames of the upper faces of a
 *   cell are those of the lower faces of its upper neighbours).
 * @param eps Relative floor.
 * @param fluid In/out state.
 */
void gkyl_dg_calc_gr_fluid_vars_positivity(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);

/**
 * Characteristic slope limiter (Cockburn & Shu 1998), direction by direction: in the orthonormal
 * frame of the center of a cell for the direction of the grid, the slope of the cell and
 * limiter_fac times the differences of its cell average with those of its two neighbors are
 * decomposed on the eigenvectors of the flux Jacobian of the special relativistic system at the
 * primitive variables of the cell average, for any equation of state: the two acoustic waves by
 * their amplitudes and the middle wave by the changes of the rest-frame density (with a rest-mass
 * density only) and of the two tangential velocities at fixed pressure and normal velocity. The
 * limiter acts on q, the state times rjac of the terms of the map (over J) at the interior nodes
 * with the momentum by its components along the legs of the orthonormal frame of each node, so that
 * the differences of the cell averages of q are those of the states the observers of the frames
 * measure and carry no difference of the metric or of the map. Each amplitude is limited by
 * minmod, and the cell loses the eigenvectors times the removed amplitudes; the mixed
 * coefficients lose the same fraction of their amplitudes. The state gains
 * the change of J (q_lim - beta) at the nodes, its momentum with the index down in the
 * coordinate basis (the reciprocal triple of the frame of each node), where the constant beta of
 * each component of q keeps the cell averages of the state: the cell averages of the state are
 * untouched, and a cell in which no amplitude is limited keeps its coefficients exactly. The ghost
 * rules set the cell averages of q (not of the state) in the ghost cells of their edges, from q of
 * the boundary cells.
 *
 * @param up Updater (created with records that hold the frames of the cell centers).
 * @param conf_range Configuration-space range: every cell of it holds a cell average of q
 *   admissible in the frame of the cell; the limiter reads its neighbors only through differences
 *   of cell averages.
 * @param num_ghost Number of ghost rules.
 * @param ghost Ghost rules of the edges of conf_range whose ghost cells do not hold neighbors.
 * @param fluid In/out state.
 */
void gkyl_dg_calc_gr_fluid_vars_limiter(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);

/**
 * Cell averages of the conserved densities: the components of the state, then the energy at
 * infinity J (alpha E - beta^i S_i) by quadrature at the interior Gauss-Legendre nodes, with
 * E = tau + D for the gas with a rest-mass density.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state.
 * @param integ Output cell averages (gkyl_dg_calc_gr_fluid_vars_num_integrated components).
 */
void gkyl_dg_calc_gr_fluid_vars_integrated(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_gr_fluid_vars_release(struct gkyl_dg_calc_gr_fluid_vars *up);
