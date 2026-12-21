#pragma once

#include <gkyl_array.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

// Updater for the geometric source of the general relativistic Euler equations (gkyl_wv_gr_euler
// and gkyl_wv_gr_ultra_rel_euler) on a stationary spacetime.

// Object type.
typedef struct gkyl_gr_euler_source gkyl_gr_euler_source;

// Input of the updater.
struct gkyl_gr_euler_source_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  const struct gkyl_range *range; // Range of the cells to update.
  const struct gkyl_range *range_ext; // Range the arrays are indexed with.
  const struct gkyl_wv_eqn *equation; // GR Euler or ultra-relativistic GR Euler equation object.
  const struct gkyl_gr_spacetime *spacetime; // Spacetime, with a metric that does not depend on time.
  // Mapping from the computational to the physical coordinates, which are those of the spacetime
  // (NULL for none).
  evalf_t mapc2p;
  void *c2p_ctx; // Context of the mapping.
  const struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

/**
 * Create a new updater. The metric and its gradient are evaluated at the physical positions of
 * the cell centres; the gradient is that of the slab metric with the physical coordinates of the
 * dimensions of the grid (gkyl_gr_metric_point_slab).
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_gr_euler_source *gkyl_gr_euler_source_inew(const struct gkyl_gr_euler_source_inp *inp);

/**
 * Advance the fluid by the source over a time-step (three-stage Runge-Kutta, each stage scaled
 * to stay in the invariant domain).
 *
 * @param up Updater.
 * @param dt Time-step.
 * @param fluid Fluid state of the equation, sqrt(gamma) [D, S_i, tau] or sqrt(gamma) [E, S_i];
 *   updated in place.
 */
void gkyl_gr_euler_source_advance(
  const gkyl_gr_euler_source *up, double dt, struct gkyl_array *fluid
);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_gr_euler_source_release(gkyl_gr_euler_source *up);
