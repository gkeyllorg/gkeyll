#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Source of an equation object applied by operator splitting: each cell takes the step of the
// source of the equation (source_step_func of gkyl_wv_eqn.h) over the time step, with the
// parameters of the equation object at the time of the update. For the MHD equations
// (gkyl_wv_mhd.h, gkyl_wv_sr_mhd.h, gkyl_wv_gr_mhd.h) that source is the damping of the correction
// potential of GLM.

// Input of the source updater.
struct gkyl_wv_eqn_src_inp {
  const struct gkyl_wv_eqn *equation; // Equation object with a source step (host copy).
};

// Object type
typedef struct gkyl_wv_eqn_src gkyl_wv_eqn_src;

/**
 * Create a new source updater.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_wv_eqn_src *gkyl_wv_eqn_src_inew(const struct gkyl_wv_eqn_src_inp *inp);

/**
 * Apply the source over a time step to the cells of a range.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param update_rng Range of cells to update.
 * @param q State (num_equations components); updated in place.
 */
void gkyl_wv_eqn_src_advance(
  const gkyl_wv_eqn_src *up, double dt, const struct gkyl_range *update_rng, struct gkyl_array *q
);

/**
 * Release the updater.
 *
 * @param up Updater.
 */
void gkyl_wv_eqn_src_release(gkyl_wv_eqn_src *up);
