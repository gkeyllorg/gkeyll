#pragma once

#include <gkyl_array.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Updater that carries an electric field E along a flow of velocity w,
//
//   dE/dt + w div(E) = 0.
//
// By Gauss's law, div(E) = rho_q / epsilon_0, this is the part of Ampere's law with the current
// rho_q w of a charge density that moves with the flow. (If epsilon_0 div(E) is not the charge
// density of the fluids alone, the rest is a background charge, which has no current: see below.) Charged fluids that are split from their
// field take it here, next to their own transport, which moves rho_q with the same flow, and only
// the current relative to the flow, J - rho_q w, in the solve of the forces: with the whole current
// in that solve, the oscillations of a plasma that streams faster than its sound speed grow without
// bound for time steps that do not resolve the plasma frequency, at a rate of the order of w/c per
// step. A background charge at rest, epsilon_0 div(E) - rho_q of the initial state, is in div(E) but
// carries no current, so the solve takes J - (rho_q + background) w.
//
// The velocity is that of the coordinates, and E may carry the factor sqrt(gamma) of a curved
// space (d/dt (sqrt(gamma) D^i) + w^i d_j (sqrt(gamma) D^j) = 0). The scheme is the
// wave-propagation scheme of second order with the monotonized-centered limiter, one direction at a
// time.

// Object type.
typedef struct gkyl_bulk_convect_field gkyl_bulk_convect_field;

// Input of the updater.
struct gkyl_bulk_convect_field_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  const struct gkyl_range *range; // Range of the cells to update.
  // Range the arrays are indexed with, with at least two ghost cells in each direction.
  const struct gkyl_range *range_ext;
  // Mapping from the computational to the physical coordinates, in which the components of the
  // velocity and of the field are given (NULL for none).
  evalf_t mapc2p;
  void *c2p_ctx; // Context of the mapping.
  // Cells with a negative value are left as they are, and take no part in the update of the others
  // (may be 0).
  const struct gkyl_array *mask;
};

/**
 * Create a new updater.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_bulk_convect_field *gkyl_bulk_convect_field_inew(const struct gkyl_bulk_convect_field_inp *inp
);

/**
 * Add the derivative in one direction of the divergence of the field, centred in space. The sum
 * over the directions is div(E).
 *
 * @param up Updater.
 * @param dir Direction.
 * @param em Field, with E in the first three components. A layer of ghost cells is read.
 * @param div Divergence, to which the derivative is added in the update range (nothing in the cells
 *   that are left as they are).
 */
void gkyl_bulk_convect_field_add_divergence(
  const gkyl_bulk_convect_field *up, int dir, const struct gkyl_array *em, struct gkyl_array *div
);

/**
 * Carry the field along the flow over a time step, by the derivative in one direction. The largest
 * |w| dt / dx has to stay below one.
 *
 * @param up Updater.
 * @param dir Direction.
 * @param dt Time step.
 * @param vel Velocity (three components), set in the cells next to the update range too.
 * @param em Field, of which the first three components, E, are updated in place. Its two layers of
 *   ghost cells in the direction are read.
 */
void gkyl_bulk_convect_field_advance(
  gkyl_bulk_convect_field *up, int dir, double dt, const struct gkyl_array *vel,
  struct gkyl_array *em
);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_bulk_convect_field_release(gkyl_bulk_convect_field *up);
