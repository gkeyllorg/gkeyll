#pragma once

// Private header for the fused 3x2v p1 (serendipity conf, gkhybrid phase) electrostatic
// gyrokinetic collisionless RHS + CFL + on-the-fly boundary-flux GPU kernels.
// Eliminates the full-5D flux_surf intermediate array while preserving exact discrete DG math.

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Input parameters for the fused 3x2v p1 gyrokinetic collisionless RHS + CFL advance on GPU.
struct gkyl_gk_collisionless_fused_3x2v_inp {
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range conf_range;
  struct gkyl_range phase_range;
  struct gkyl_range conf_ext_range;
  struct gkyl_range phase_ext_range;

  double charge;
  double mass;
  double scale_fac;
  enum gkyl_gk_collisionless_type collless_type;

  // Conf-space zero-flux flags (lower/upper in x, y, z). Velocity directions are always zero-flux.
  bool zero_flux_lo[3];
  bool zero_flux_up[3];

  // When true, overwrite rhs / cflrate on phase_range instead of accumulating (+=).
  bool overwrite_rhs;
  bool overwrite_cflrate;

  const struct gk_geometry *gk_geom;
  const struct gkyl_dg_geom *dg_geom;
  const struct gkyl_gk_dg_geom *gk_dg_geom;
  const struct gkyl_velocity_map *vel_map;
};

// Input parameters for the on-the-fly 3x2v p1 gyrokinetic collisionless boundary-flux kernel on GPU.
struct gkyl_gk_collisionless_fused_3x2v_bflux_inp {
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range conf_range;
  struct gkyl_range conf_ext_range;
  struct gkyl_range phase_ext_range;
  struct gkyl_range skin_r;
  struct gkyl_range ghost_r;
  // Non-sub range corresponding to ghost_r (used for flux_copy_out, and for fin_ghost when
  // fin_ghost_uses_nosub is true).
  struct gkyl_range ghost_nosub_r;

  int dir;
  enum gkyl_edge_loc edge;
  double charge;
  double mass;
  enum gkyl_gk_collisionless_type collless_type;

  // When true, overwrite rhs_out on ghost_r instead of accumulating (+=).
  bool overwrite_rhs;
  // When true, fin_ghost is indexed with ghost_nosub_r instead of phase_ext_range.
  bool fin_ghost_uses_nosub;

  const struct gk_geometry *gk_geom;
  const struct gkyl_dg_geom *dg_geom;
  const struct gkyl_gk_dg_geom *gk_dg_geom;
  const struct gkyl_velocity_map *vel_map;
};

// Returns true when the fused 3x2v p1 GPU collisionless fast path supports the given configuration.
static inline bool
gkyl_gk_collisionless_fused_3x2v_supported(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *phase_range, enum gkyl_gk_collisionless_type collless_type,
  const enum gkyl_gyrokinetic_bc_type *bctype_conf, const bool *is_zero_flux,
  bool write_diagnostics, bool use_gpu
)
{
#ifndef GKYL_HAVE_CUDA
  (void)cbasis;
  (void)pbasis;
  (void)phase_range;
  (void)collless_type;
  (void)bctype_conf;
  (void)is_zero_flux;
  (void)write_diagnostics;
  (void)use_gpu;
  return false;
#else
  if (!use_gpu || write_diagnostics) {
    return false;
  }
  if (cbasis->ndim != 3 || pbasis->ndim != 5 || cbasis->poly_order != 1 ||
      pbasis->poly_order != 1) {
    return false;
  }
  if (cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY ||
      pbasis->b_type != GKYL_BASIS_MODAL_GKHYBRID) {
    return false;
  }
  if (cbasis->num_basis != 8 || pbasis->num_basis != 48) {
    return false;
  }
  if (collless_type != GKYL_GK_COLLISIONLESS_ES &&
      collless_type != GKYL_GK_COLLISIONLESS_ES_NO_BY) {
    return false;
  }
  for (int d = 0; d < 3; ++d) {
    if (bctype_conf[d] == GKYL_BC_GK_SKIP || bctype_conf[GKYL_MAX_CDIM + d] == GKYL_BC_GK_SKIP) {
      return false;
    }
  }
  if (phase_range->volume > 0) {
    // Require at least 2 vpar cells (matching stock hyper_dg zero-flux vpar boundary handling).
    if (phase_range->upper[3] - phase_range->lower[3] + 1 < 2) {
      return false;
    }
    // Reject 1-cell-thick conf directions that are zero-flux on BOTH ends so stock hyper_dg
    // handles canonical singleton inclusion-exclusion (matching 1x2v/2x2v fused guards).
    for (int d = 0; d < 3; ++d) {
      if (is_zero_flux[d] && is_zero_flux[d + 5] &&
          phase_range->upper[d] == phase_range->lower[d]) {
        return false;
      }
    }
  }
  return true;
#endif
}

#ifdef GKYL_HAVE_CUDA
void gkyl_gk_collisionless_fused_3x2v_advance_cu(
  const struct gkyl_gk_collisionless_fused_3x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

void gkyl_gk_collisionless_fused_3x2v_bflux_cu(
  const struct gkyl_gk_collisionless_fused_3x2v_bflux_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin_skin, const struct gkyl_array *fin_ghost, struct gkyl_array *rhs_out,
  struct gkyl_array *flux_copy_out
);
#endif

#ifdef __cplusplus
}
#endif
