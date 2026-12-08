#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_sr_fluid_vars gkyl_dg_calc_sr_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_sr_fluid_vars_inp {
  const struct gkyl_wv_eqn *wv_eqn; // SR Euler wave equation object (its equation of state).
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Geometry of the cells, whose face frames the characteristic limiter rotates to (NULL without
  // gkyl_dg_calc_sr_fluid_vars_limiter).
  const struct gkyl_wave_geom *geom;
  // Factor of the differences of the neighboring cell averages in the characteristic limiter
  // (0: 1/sqrt(3)).
  double limiter_fac;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables of the special relativistic Euler equations at polynomial
 * order 1, in the state [D, S_x, S_y, S_z, tau] (gkyl_wv_sr_euler.h): the primitive variables at
 * the 2^cdim interior Gauss-Legendre nodes of each cell (the node order of gkyl_dg_conf_nodal),
 * their expansions for output, the characteristic slope limiter and the vertex positivity
 * limiter. Every node takes one primitive recovery from its own node value of the state.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_sr_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_sr_fluid_vars *gkyl_dg_calc_sr_fluid_vars_inew(
  const struct gkyl_dg_calc_sr_fluid_vars_inp *inp
);

/**
 * Primitive variables at the interior Gauss-Legendre nodes, as the volume term of the SR Euler
 * equation object takes them: five blocks of 2^cdim node values, [v_x, v_y, v_z, p, cs^2], with v
 * the velocity, p the pressure and cs^2 the sound speed squared.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state [D, S_x, S_y, S_z, tau] (admissible at the nodes).
 * @param prim Output node primitive variables (5*2^cdim components).
 */
void gkyl_dg_calc_sr_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Lorentz force of the explicit coupling to the Maxwell field, node by node at the interior
 * Gauss-Legendre nodes: with a the acceleration q/m E and qB = q/m B at a node and v its velocity,
 * the momentum S gains D (a + v x qB) and tau gains D v . a. The rate of the source of a cell for
 * the time-step is the larger of omega_p + |qB|/(h W) and |a + v x qB|/(h W c_s) over its nodes,
 * with h W the inertia of the node, c_s its sound speed and omega_p from the cell value of
 * omega_p_sq (the sum over the coupled species with the rest-mass inertia, an upper bound).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param qmem Expansions of [a_x, a_y, a_z, qB_x, qB_y, qB_z].
 * @param omega_p_sq Plasma frequency squared of each cell (one value; all the coupled species).
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim Node primitive variables of the state (gkyl_dg_calc_sr_fluid_vars_advance).
 * @param cflrate In/out CFL rate of each cell (takes the larger of its value and the rate).
 * @param rhs In/out right-hand side of the state.
 */
void gkyl_dg_calc_sr_fluid_vars_em_source(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
);

/**
 * Mass flux D v of the state, from its node values: q/m times it is the current density.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [D, S_x, S_y, S_z, tau].
 * @param prim Node primitive variables of the state (gkyl_dg_calc_sr_fluid_vars_advance).
 * @param mass_flux Output expansions of D v (3 blocks).
 */
void gkyl_dg_calc_sr_fluid_vars_mass_flux(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
);

/**
 * Primitive variables for output: the expansions [rho, v_x, v_y, v_z, p] that take the recovered
 * values at the interior Gauss-Legendre nodes, with rho the rest-frame mass density.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state [D, S_x, S_y, S_z, tau] (admissible at the nodes).
 * @param prim_out Output expansions (5 blocks).
 */
void gkyl_dg_calc_sr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Fill the ghost cells of an inflow boundary: at every interior node of a ghost cell, the state
 * with the rest-frame density and the temperature of the held state (fixed) at that node and the
 * four-velocity of the same node of the adjacent boundary cell, so that the interior sets the speed
 * of the flow through the boundary.
 *
 * @param up Updater.
 * @param dir Direction of the boundary.
 * @param edge Lower or upper edge.
 * @param ghost_range Ghost cells of the boundary (one layer).
 * @param fixed Held state [D, S_x, S_y, S_z, tau], read in the ghost cells.
 * @param fluid State [D, S_x, S_y, S_z, tau]: read in the boundary cells, written in the ghost
 *   cells.
 */
void gkyl_dg_calc_sr_fluid_vars_bc_inflow(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *fixed, struct gkyl_array *fluid
);

/**
 * Fill the ghost cells of an open boundary. A boundary cell whose mean momentum along the normal
 * points into the domain gets the ghost cell of the inflow boundary
 * (gkyl_dg_calc_sr_fluid_vars_bc_inflow): the held density and temperature with the four-velocity
 * of the boundary cell. Any other boundary cell, and one without an admissible state at every
 * node, is copied (zero gradient). The velocity is always that of the boundary cell, which the
 * fields set in a magnetized plasma.
 *
 * @param up Updater.
 * @param dir Direction of the boundary.
 * @param edge Lower or upper edge.
 * @param ghost_range Ghost cells of the boundary (one layer).
 * @param held Held state [D, S_x, S_y, S_z, tau], read in the ghost cells.
 * @param fluid State [D, S_x, S_y, S_z, tau]: read in the boundary cells, written in the ghost
 *   cells.
 */
void gkyl_dg_calc_sr_fluid_vars_bc_open(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *held, struct gkyl_array *fluid
);

/**
 * Vertex positivity limiter of the state (Zhang & Shu 2010 with the admissible set of Wu & Tang
 * 2015): in every cell the D slopes are scaled so that the vertex values of D stay above eps times
 * the cell average, then all slopes are scaled so that
 * q = tau - |S|^2/(D + sqrt(D^2 + |S|^2)) stays above eps times its value at the cell average at
 * every vertex. q is concave and the p = 1 expansion multilinear, so the minimum of D and of q over
 * the cell are at its vertices, and the state is admissible at every point of the cell, the
 * Gauss-Legendre nodes included. The cell averages are untouched; a cell whose average is itself
 * inadmissible is left as is.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param eps Relative floor of the vertex D and q.
 * @param fluid In/out state [D, S_x, S_y, S_z, tau].
 */
void gkyl_dg_calc_sr_fluid_vars_positivity(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);

/**
 * Characteristic slope limiter (Cockburn & Shu 1998), direction by direction: the slope of a cell
 * and limiter_fac times the differences of its cell average with those of its two neighbors are
 * decomposed, in the frame of the face normal, on the eigenvectors of the flux Jacobian at the
 * primitive variables of the cell average, for any equation of state: the two acoustic waves by
 * their amplitudes and the middle wave by the changes of the rest-frame density and of the two
 * tangential velocities at fixed pressure and normal velocity. Each amplitude is limited by
 * minmod, and the cell loses the eigenvectors times the removed amplitudes; the mixed coefficient
 * loses the same fraction of its amplitudes. The cell averages are untouched, and a cell in which
 * no amplitude is limited keeps its coefficients exactly.
 *
 * @param up Updater (created with a geometry).
 * @param conf_range Configuration-space range: every cell of it and its neighbors hold
 *   admissible cell averages.
 * @param fluid In/out state [D, S_x, S_y, S_z, tau].
 */
void gkyl_dg_calc_sr_fluid_vars_limiter(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_sr_fluid_vars_release(struct gkyl_dg_calc_sr_fluid_vars *up);
