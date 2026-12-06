#pragma once

// Private header for the 1x3v serendipity p=2 collisionless Vlasov-Maxwell GPU
// fast path. Not for direct use in user code.

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Capability flags consumed by vm_species_collisionless.c to select allocation
// and dispatch paths.
#define GKYL_DG_VLASOV_COLLESS_1X3V_P2_HAS_FUSED 1
#define GKYL_DG_VLASOV_COLLESS_1X3V_P2_VEL_FLUX_LOCAL 1
#define GKYL_DG_VLASOV_COLLESS_1X3V_P2_SUPPORTS_LOCAL_RHS 1

struct gkyl_dg_vlasov_colless_1x3v_p2_inp {
  const struct gkyl_rect_grid *phase_grid;
  const struct gkyl_range *conf_range;
  const struct gkyl_range *vel_range;
  const struct gkyl_range *hamil_range;
  const struct gkyl_range *phase_range;
  // Output RHS indexing range; NULL defaults to phase_range (local_ext strides).
  // Pass a packed local range (volume == phase_range->volume) for local-only fnew.
  const struct gkyl_range *rhs_range;
  // Velocity surface flux indexing range; NULL defaults to phase_range.
  // Pass a packed local range when VEL_FLUX_LOCAL == 1.
  const struct gkyl_range *vel_flux_range;
  const struct gkyl_array *hamil;
  const struct gkyl_array *qmem;
  const struct gkyl_array *jacob_pos;
  const struct gkyl_array *jacob_vel;
  const struct gkyl_array *jacob_vel_surf;
  // Raw unscaled phase-space density skip threshold (vms->info.skip_cell_thresh).
  double skip_cell_thresh;
  int zero_flux_flags[2 * GKYL_MAX_DIM];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

#ifdef GKYL_HAVE_CUDA

/**
 * Check eligibility for the 1x3v serendipity p=2 collisionless GPU fast path.
 * Gates explicitly on input properties (never derived consequences).
 */
bool gkyl_dg_vlasov_colless_1x3v_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
);

/**
 * Direct non-RDC 1x3v serendipity p=2 velocity-space surface flux kernel on GPU.
 * Writes modal Lax surface fluxes to vel_flux_surf on interior velocity faces
 * (leaving lower velocity-edge cells untouched) and writes or accumulates the
 * velocity-space CFL frequency into cflrate according to inp->overwrite_cflrate.
 */
void gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *vel_flux_surf
);

/**
 * Direct non-RDC warp-cooperative 1x3v serendipity p=2 hyper_dg kernel on GPU.
 * Computes volume (streaming + E + B), x-streaming surface, and 3x velocity
 * surface updates from vel_flux_surf. Writes or accumulates rhs according to
 * inp->overwrite_rhs and always accumulates the x-streaming CFL frequency into
 * cflrate (so passing the same inp with overwrite_cflrate=true to both
 * vel_flux_surf_cu and hyper_dg_cu produces cfl_v + cfl_x).
 */
void gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
  const struct gkyl_array *vel_flux_surf, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * Fused 1x3v serendipity p=2 collisionless Vlasov-Maxwell GPU kernel.
 * Uses a double-buffered 4x4 (ivx, ivy) slab streaming along ivz (4 warps/CTA,
 * B0 + 3 per-slice barriers B1, B2, B4) with conf-nodal factorized E_vol+B_vol,
 * hoisted separable velocity Jacobians, and orthonormal HO velocity surface fluxes.
 * Requires zero vel_flux_surf array and zero prior clear(rhs)/clear(cflrate) when
 * inp->overwrite_rhs / inp->overwrite_cflrate are true. If m1i_out != NULL, clears
 * m1i_out on inp->conf_range and accumulates the exact 9-component M1i (dH/dv)
 * moment in the same pass over fin via one CTA-level atomicAdd per slab column.
 */
void gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
);

#else

static inline bool
gkyl_dg_vlasov_colless_1x3v_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
)
{
  (void)conf_basis;
  (void)phase_basis;
  (void)model_id;
  (void)hamil_id;
  (void)field_id;
  (void)pos_map;
  (void)vel_map;
  (void)has_E;
  (void)has_B;
  (void)has_phi;
  (void)has_rad;
  (void)use_lo;
  (void)zero_flux_flags;
  (void)use_gpu;
  return false;
}

#endif

#ifdef __cplusplus
}
#endif
