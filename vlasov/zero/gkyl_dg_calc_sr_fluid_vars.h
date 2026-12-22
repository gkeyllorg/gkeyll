#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_sr_fluid_vars gkyl_dg_calc_sr_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_sr_fluid_vars_inp {
  const struct gkyl_wv_eqn *wv_eqn; // SR Euler wave equation object (its equation of state).
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Records of the geometry of the grid (those of the equation object): the terms of the map at
  // the 2^cdim interior Gauss-Legendre nodes of each cell (vol_map).
  const struct gkyl_dg_metric_records *records;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables of the special relativistic Euler equations at polynomial
 * order 1, in the state [D, S_x, S_y, S_z, tau] (gkyl_wv_sr_euler.h): the primitive variables at
 * the 2^cdim interior Gauss-Legendre nodes of each cell (the node order of gkyl_dg_conf_nodal) and
 * their expansions for output. Every node takes one primitive recovery from its own node value of
 * the state.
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
 * @param fluid Input state J [D, S_x, S_y, S_z, tau], J the Jacobian of the map of the grid
 *   (admissible at the nodes): the physical state of a node is its node value times the rjac of
 *   the records there.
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
 * Mass flux D v of the physical state, from its node values: the node value of D of the state
 * times the rjac of the node (the records of the updater), times v. On a grid mapped by mapc2p the
 * state is J times the physical state.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State J [D, S_x, S_y, S_z, tau].
 * @param prim Node primitive variables of the state (gkyl_dg_calc_sr_fluid_vars_advance).
 * @param mass_flux Output expansions of D v of the physical state (3 blocks).
 */
void gkyl_dg_calc_sr_fluid_vars_mass_flux_physical(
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
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_sr_fluid_vars_release(struct gkyl_dg_calc_sr_fluid_vars *up);
