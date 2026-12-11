#pragma once

#include <gkyl_gk_geometry.h>
/**
 * Create a new geometry object using tokamak input (efit)
 *
 * @param geometry_inp geometry input struct containing grid, range, and other geo info
 */
struct gk_geometry *gkyl_gk_geometry_tok_new(struct gkyl_gk_geometry_inp *geometry_inp);

/**
 * Compute a tokamak block's poloidal bounds and the normalized separatrix interval they assign.
 *
 * @param efit_info Equilibrium input used to locate the block.
 * @param grid_info Block configuration. Receives the arc fractions, their validity and the complete block theta bounds.
 * @param theta_lo Output lower computational poloidal bound [rad].
 * @param theta_up Output upper computational poloidal bound [rad].
 */
void gkyl_gk_geometry_tok_set_grid_extents(
  struct gkyl_efit_inp efit_info, struct gkyl_tok_geo_grid_inp *grid_info, double *theta_lo,
  double *theta_up
);

/**
 * Load an equilibrium and measure the complete block's separatrix arc for sizing theta cells.
 * See gkyl_tok_geo_separatrix_arc for the supported block types and ray options.
 *
 * @param efit_info Equilibrium input for this measurement.
 * @param grid_info Block topology, search bounds and plates.
 * @return Length [m], or -1 for an unsupported block, disabled option, missing required X-points
 *   or untraceable separatrix.
 */
double gkyl_gk_geometry_tok_separatrix_arc(
  struct gkyl_efit_inp efit_info, const struct gkyl_tok_geo_grid_inp *grid_info
);
