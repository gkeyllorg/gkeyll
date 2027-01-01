#pragma once

// Private header for the boundary-condition updater. Do not include in user-facing header files.

#include <stdbool.h>

#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_apply_bc.h>
#include <gkyl_wv_eqn.h>

// Largest number of equations of a device updater. It sets the size of its work arrays.
#define GKYL_WV_APPLY_BC_MAX_EQN 10

struct gkyl_wv_apply_bc {
  struct gkyl_rect_grid grid;
  int dir; // direction to apply BC
  enum gkyl_edge_loc edge; // edge to apply BC
  int nghost[GKYL_MAX_DIM]; // number of ghost cells

  const struct gkyl_wv_eqn *eqn; // equation
  const struct gkyl_wave_geom *geom; // geometry needed for BCs

  wv_bc_func_t bcfunc; // function pointer
  void *ctx; // context to pass to function

  bool use_gpu; // true if the updater runs on the device
  enum gkyl_wv_apply_bc_type bc_type; // boundary condition of a device updater

  struct gkyl_range ext_range, range; // ranges on grid
  struct gkyl_range skin, ghost; // skin and ghost ranges
};

/**
 * Apply the boundary condition of a device updater. If update_rng does not touch the edge of the
 * updater, the function does nothing.
 *
 * @param bc Updater created with gkyl_wv_apply_bc_cu_dev_new.
 * @param tm Time at which the boundary condition is applied.
 * @param update_rng Range on which the boundary condition is applied.
 * @param out Array on the device to update.
 */
void gkyl_wv_apply_bc_advance_cu(
  const gkyl_wv_apply_bc *bc, double tm, const struct gkyl_range *update_rng, struct gkyl_array *out
);
