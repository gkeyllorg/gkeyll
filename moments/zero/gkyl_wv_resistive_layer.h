#pragma once

#include <gkyl_array.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_wv_resistive_layer gkyl_wv_resistive_layer;

struct gkyl_wv_resistive_layer {
  void *ctx;
  void *conductivity_func;
};

/**
 * Create a new resistive layer object. The object stores the function that evaluates the
 * conductivity sigma of the layer. The source update damps the electric field at the rate
 * sigma/epsilon0.
 *
 * @param conductivity_func Function of type evalf_t that sets the conductivity sigma at a point.
 * @param ctx Context to pass to conductivity_func.
 * @return New resistive layer object.
 */
gkyl_wv_resistive_layer *gkyl_wv_resistive_layer_new(void *conductivity_func, void *ctx);

/**
 * Compute the conductivity profile of the layer on a grid. The profile is the cell average of
 * the conductivity function at time 0, computed with one quadrature node in each direction.
 *
 * @param res Resistive layer object.
 * @param grid Grid on which to compute the profile.
 * @param rng Range of cells to fill.
 * @param sigma Output array with the conductivity in each cell (one component).
 */
void gkyl_wv_resistive_layer_new_profile(
  struct gkyl_wv_resistive_layer *res, struct gkyl_rect_grid *grid, struct gkyl_range *rng,
  struct gkyl_array *sigma
);

/**
 * Delete resistive layer object.
 *
 * @param res Object to delete.
 */
void gkyl_wv_resistive_layer_release(gkyl_wv_resistive_layer *res);
