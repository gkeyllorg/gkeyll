#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

struct gkyl_ghost_surf_calc {
  struct gkyl_rect_grid grid; // grid object
  const struct gkyl_dg_eqn *equation; // equation object
  int cdim; // number of configuration space dimensions

  uint32_t flags;
  struct gkyl_ghost_surf_calc *on_dev; // pointer to itself or device data
};

#ifdef GKYL_HAVE_CUDA
/**
 * True iff gcalc's equation has a non-RDC fast path (see ghost_surf_calc_fast_cu.cu).
 * Positive activation probe.
 */
bool gkyl_ghost_surf_calc_is_fast_cu(const struct gkyl_ghost_surf_calc *gcalc);

/**
 * Run the ghost-surface update through the non-RDC fast path.
 *
 * @return true if the fast path ran; false if the equation is unsupported.
 */
bool gkyl_ghost_surf_calc_try_fast_cu(
  const struct gkyl_ghost_surf_calc *gcalc, const struct gkyl_range *phase_rng,
  const struct gkyl_array *fIn, struct gkyl_array *rhs
);
#endif
