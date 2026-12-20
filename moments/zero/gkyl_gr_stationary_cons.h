#pragma once

#include <gkyl_gr_stationary.h>
#include <gkyl_wv_eqn.h>

// Conserved state of a general relativistic equation in a stationary state (gkyl_gr_stationary),
// for the initial conditions of the solvers of:
// - the GR Euler equations (gkyl_wv_gr_euler: ideal gas, or the Juttner gas with three velocity
//   dimensions) and the GR Euler equations of an ultra-relativistic gas
//   (gkyl_wv_gr_ultra_rel_euler). The equation of state and the adiabatic index of the state are
//   those of the equation object;
// - GR ideal MHD (gkyl_wv_gr_mhd: ideal gas, or the Juttner gas with three velocity dimensions),
//   for the fluid of the state with the field along its flow of flow_field in the input;
// - the GR Maxwell equations (gkyl_wv_gr_maxwell), for a state with an electromagnetic field.

// Object type.
typedef struct gkyl_gr_stationary_cons gkyl_gr_stationary_cons;

/**
 * Create a new conserved stationary state.
 *
 * @param inp Stationary state; for a fluid its equation of state and adiabatic index are not
 *   read.
 * @param eqn GR Euler, ultra-relativistic GR Euler, GR MHD or GR Maxwell equation object.
 * @return New conserved stationary state. Delete it with gkyl_gr_stationary_cons_release.
 */
struct gkyl_gr_stationary_cons *gkyl_gr_stationary_cons_new(
  const struct gkyl_gr_stationary_inp *inp, const struct gkyl_wv_eqn *eqn
);

/**
 * Conserved state at a point, for updaters that take an evalf_t, with gamma the determinant of
 * the spatial metric in the chart of the state and vector components along the directions of the
 * caller: sqrt(gamma) [D, S_i, tau] for the GR Euler equations (momentum index down),
 * sqrt(gamma) [E, S_i] for those of the ultra-relativistic gas,
 * sqrt(gamma) [D, S_i, tau, B^i, 0] for GR MHD (field index up, zero GLM potential) and
 * sqrt(gamma) [D^i, B^i, 0, 0] for the GR Maxwell equations (zero correction potentials).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of the chart context of the state of them).
 * @param fout On output, the conserved state.
 * @param ctx Pointer to the struct gkyl_gr_stationary_cons.
 */
void gkyl_gr_stationary_cons_eval(double t, const double *xn, double *fout, void *ctx);

/**
 * Conserved state at a point of a Cartesian chart whose spacetime is excised: the state of
 * gkyl_gr_stationary_cons_eval, except at the points of the excision region where the lapse of
 * the spacetime is not positive (at and inside the horizon of coordinates that end on it), which
 * get an empty state (zeros) without an evaluation.
 *
 * @param t Time.
 * @param xn Cartesian coordinates of the point (ndim of the chart context of the state of them;
 *   the others are zero).
 * @param fout On output, the conserved state.
 * @param ctx Pointer to the struct gkyl_gr_stationary_cons.
 */
void gkyl_gr_stationary_cons_eval_excised(double t, const double *xn, double *fout, void *ctx);

/**
 * Delete a conserved stationary state.
 *
 * @param cons Conserved stationary state to delete.
 */
void gkyl_gr_stationary_cons_release(struct gkyl_gr_stationary_cons *cons);
