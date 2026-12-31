#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>

// Updater for the damping of the constraint C_kij = D_kij - d_k gamma_ij / 2 of the first-order
// vacuum Einstein equations (the state of gkyl_wv_vacuum_einstein, 64 or 65 components), whose
// derivatives D_kij of the spatial metric are variables of their own.

// Object type.
typedef struct gkyl_vacuum_einstein_der_damp gkyl_vacuum_einstein_der_damp;

// Input of the updater.
struct gkyl_vacuum_einstein_der_damp_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  const struct gkyl_range *range; // Range of the cells to update.
  const struct gkyl_range *range_ext; // Range the arrays are indexed with.
  const struct gkyl_wave_geom *geom; // Geometry of the grid.
  // Edges of the grid that are physical boundaries, lower and upper: the derivative across them is
  // one-sided and takes three cells of the grid. The derivative across the other edges takes the
  // ghost cells.
  bool is_physical_edge[GKYL_MAX_CDIM][2];
  double excision_threshold; // Excision threshold (lapse) of the equation object.
  double kappa; // Damping rate, in units of the lapse.
};

/**
 * Create a new updater.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_vacuum_einstein_der_damp *gkyl_vacuum_einstein_der_damp_inew(
  const struct gkyl_vacuum_einstein_der_damp_inp *inp
);

/**
 * Damp the constraint over a time-step: C_kij takes the factor exp(-kappa alpha dt), with d_k
 * gamma_ij the second-order difference of the cell averages at the cell, gamma_ij, K_ij and D_kij
 * become symmetric in ij, and V_i takes the change of D_ir^r - D^r_ri (under the Z4 evolution, Z_i
 * = D_ir^r - D^r_ri - V_i does not change). An excised cell is left as it is, and C_kij is not
 * damped in a cell whose difference takes an excised cell.
 *
 * @param up Updater.
 * @param dt Time-step.
 * @param q State, updated in place on the range of the updater. Its ghost cells are input, and do
 *   not hold those of the new state on return.
 */
void gkyl_vacuum_einstein_der_damp_advance(
  const gkyl_vacuum_einstein_der_damp *up, double dt, struct gkyl_array *q
);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_vacuum_einstein_der_damp_release(gkyl_vacuum_einstein_der_damp *up);
