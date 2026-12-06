#pragma once

// Private header for the 2x2v p1 gyrokinetic LBO GPU kernel.

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef GKYL_HAVE_CUDA
// Select the device LBO RHS specialized for 2x2v p1 (serendipity configuration
// basis, gkhybrid phase basis): one kernel that adds, cell by cell, the drag and
// diffusion volume, vpar-surface and mu-surface terms (zero-flux velocity
// faces) by calling the generated 2x2v Maxima kernels directly and inlined, so
// no array lives in local memory. Returns NULL (use the hyper-DG passes) for
// any other dimensionality or basis.
dg_updater_lbo_gyrokinetic_advance_t gkyl_dg_updater_lbo_gyrokinetic_2x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range,
  const struct gkyl_dg_lbo_gyrokinetic_drag_auxfields *drag_inp,
  const struct gkyl_dg_lbo_gyrokinetic_diff_auxfields *diff_inp, double mass,
  const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map,
  struct dg_updater_lbo_gyrokinetic_3x2v_inp *inp
);
#endif

#ifdef __cplusplus
}
#endif
