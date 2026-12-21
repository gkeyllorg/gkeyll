#pragma once

#include <gkyl_array.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

// Updater for the coupling of charged general relativistic Euler fluids (gkyl_wv_gr_euler) with
// the electromagnetic field of gkyl_wv_gr_maxwell on a stationary spacetime.
//
// In the orthonormal frame of the Eulerian observer of a cell the forces and the currents are those
// of flat space over the proper time alpha dt of that observer, so the coupling is the implicit
// solve of special relativistic fluids and their electric field (gkyl_fluid_em_coupling_sr_node.h),
// centred in time. The current of the field equation in the coordinates of the spacetime is
// alpha j^i - beta^i rho_q, with j and rho_q the current and the charge density the observer sees.
// The part of it that is the convection of the charge density with the bulk flow, rho_q w with the
// coordinate velocity w^i = alpha v^i - beta^i, is not in the solve, which is left with the current
// of the fluids relative to that flow, alpha (j - rho_q v): the caller takes it as the convection of
// the field, with gkyl_bulk_convect_field and the velocity of
// gkyl_gr_fluid_em_source_bulk_velocity. A background charge at rest in the coordinates is in the
// divergence of the field, so in that convection, but has no current: the solve takes it back. The units are those of the equations: c = epsilon_0 = 1.

// Object type.
typedef struct gkyl_gr_fluid_em_source gkyl_gr_fluid_em_source;

// Input of the updater.
struct gkyl_gr_fluid_em_source_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  const struct gkyl_range *range; // Range of the cells to update.
  const struct gkyl_range *range_ext; // Range the arrays are indexed with.
  int num_species; // Number of fluids.
  const struct gkyl_wv_eqn *equation[GKYL_MAX_SPECIES]; // GR Euler equation object of each fluid.
  double qbym[GKYL_MAX_SPECIES]; // Charge to mass ratio of each fluid.
  const struct gkyl_gr_spacetime *spacetime; // Spacetime, with a metric that does not depend on time.
  // Mapping from the computational to the physical coordinates, which are those of the spacetime
  // (NULL for none).
  evalf_t mapc2p;
  void *c2p_ctx; // Context of the mapping.
  const struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

/**
 * Create a new updater. The frame of a cell is that of the metric at its centre.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_gr_fluid_em_source *gkyl_gr_fluid_em_source_inew(const struct gkyl_gr_fluid_em_source_inp *inp
);

/**
 * Coordinate velocity w^i = alpha v^i - beta^i of the bulk flow of the fluids, with v their momentum
 * over their energy. The advance takes the same one from the fluids it is given.
 *
 * @param up Updater.
 * @param fluid State sqrt(gamma) [D, S_i, tau] of each fluid.
 * @param vel On output, the velocity (three components) in the update range.
 */
void gkyl_gr_fluid_em_source_bulk_velocity(
  const gkyl_gr_fluid_em_source *up, struct gkyl_array *const fluid[], struct gkyl_array *vel
);

/**
 * Advance the fluids and the electric field by the coupling over a time step, without the
 * convection of the field with the bulk flow. The density and the entropy of each fluid do not
 * change; the energy of a fluid changes by the work of the field.
 *
 * @param up Updater.
 * @param dt Time step (of the coordinate time).
 * @param fluid State sqrt(gamma) [D, S_i, tau] of each fluid, updated in place.
 * @param em State sqrt(gamma) [D^i, B^i, phi, psi] of the field; D^i is updated in place.
 * @param background Charge density of a background at rest, times sqrt(gamma): the difference of
 *   d_i (sqrt(gamma) D^i) and that of the fluids (0 for none).
 */
void gkyl_gr_fluid_em_source_advance(
  const gkyl_gr_fluid_em_source *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em, const struct gkyl_array *background
);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_gr_fluid_em_source_release(gkyl_gr_fluid_em_source *up);
