#pragma once

// Private header for the fused 1x2v p1 gyrokinetic LBO GPU kernel and the
// mega-fused 1x2v p1 (collisionless + LBO + block-max omega_cfl) GPU kernel.

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_collisionless_fused_1x2v_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Input parameters for the mega-fused 1x2v p1 collisionless + LBO (+ optional block-max omega_cfl)
// single-launch GPU RHS kernel.
struct gkyl_gk_cless_lbo_fused_1x2v_inp {
  struct gkyl_gk_collisionless_fused_1x2v_inp cless;
  const struct gkyl_array *nu_sum;
  const struct gkyl_array *nu_prim_moms_sum;
  const struct gkyl_array *m2self;
  double vpar_max;
  double vpar_max_sq;
  bool is_vel_mapped;
  bool write_cflrate; // When true, also writes cflrate (phase_range and the adjacent ghost cells,
    // which get 0) in addition to omega_cfl.
};

#ifdef GKYL_HAVE_CUDA
dg_updater_lbo_gyrokinetic_advance_t gkyl_dg_updater_lbo_gyrokinetic_1x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range,
  const struct gkyl_dg_lbo_gyrokinetic_drag_auxfields *drag_inp,
  const struct gkyl_dg_lbo_gyrokinetic_diff_auxfields *diff_inp, double mass,
  const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map,
  struct dg_updater_lbo_gyrokinetic_3x2v_inp *inp
);

// Single-launch 1x2v p1 collisionless + LBO RHS kernel with fused block-max omega_cfl reduction.
// Overwrites rhs on phase_range and zeroes every ghost cell of rhs (the whole extended range is
// written, so no gkyl_array_clear(rhs) is needed), resets omega_cfl_dev to 0.0 and stores the
// global max CFL rate into *omega_cfl_dev, and writes cflrate the same way when
// inp->write_cflrate is true.
void gkyl_gk_cless_lbo_fused_1x2v_advance_cu(
  const struct gkyl_gk_cless_lbo_fused_1x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs,
  double *omega_cfl_dev
);
#endif

#ifdef __cplusplus
}
#endif
