#pragma once

#include <gkyl_array.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

// Updater for the geometric source of general relativistic ideal MHD (gkyl_wv_gr_mhd) on a
// stationary spacetime: that of the momentum and of the energy, from the stress of the gas and of
// the field, and the terms of the GLM equations that their flux form leaves out (see
// gkyl_gr_mhd_source_priv.h). The damping of psi is the source of the equation object
// (gkyl_wv_eqn_src).

// Object type.
typedef struct gkyl_gr_mhd_source gkyl_gr_mhd_source;

// Input of the updater.
struct gkyl_gr_mhd_source_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  const struct gkyl_range *range; // Range of the cells to update.
  const struct gkyl_range *range_ext; // Range the arrays are indexed with.
  // GR MHD equation object (host copy), from which the speed of the GLM correction is read at
  // each step.
  const struct gkyl_wv_eqn *equation;
  const struct gkyl_gr_spacetime *spacetime; // Spacetime, with a metric that does not depend on time.
  const struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

/**
 * Create a new updater. The metric and its gradient are evaluated at the cell centres; the
 * gradient is that of the slab metric with the coordinates of the grid
 * (gkyl_gr_metric_point_slab).
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_gr_mhd_source *gkyl_gr_mhd_source_inew(const struct gkyl_gr_mhd_source_inp *inp);

/**
 * Advance the fluid by the source over a time-step (three-stage Runge-Kutta, each stage scaled to
 * stay in the invariant domain).
 *
 * @param up Updater.
 * @param dt Time-step.
 * @param fluid State sqrt(gamma) [D, S_i, tau, B^i, psi]; updated in place.
 */
void gkyl_gr_mhd_source_advance(const gkyl_gr_mhd_source *up, double dt, struct gkyl_array *fluid);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_gr_mhd_source_release(gkyl_gr_mhd_source *up);
