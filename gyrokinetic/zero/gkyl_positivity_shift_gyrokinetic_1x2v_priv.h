#pragma once

#include <stdbool.h>
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

#ifdef GKYL_HAVE_CUDA

// Single-launch 1-CTA-per-z 1x2v p1 GK hybrid positivity shift / MRS limiter
// (replaces 6 launches + global atomics on m0/delta_m0/shiftedf; STACK:0, LOCAL:0).
void gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_cu(
  bool is_mrs, struct gkyl_rect_grid grid, const struct gkyl_range *conf_rng,
  const struct gkyl_range *vel_rng, const struct gkyl_range *phase_rng, double *ffloor,
  double ffloor_fac, double cellav_fac, double mass, const struct gkyl_array *bmag_dev,
  const struct gkyl_array *jacobtot_dev, const struct gkyl_array *jacobtot_inv_dev,
  const struct gkyl_array *vmap_dev, const struct gkyl_array *jacobvel_dev,
  struct gkyl_array *shiftedf_dev, struct gkyl_array *GKYL_RESTRICT distf_dev,
  struct gkyl_array *GKYL_RESTRICT m0_dev, struct gkyl_array *GKYL_RESTRICT delta_m0_dev
);

#endif
