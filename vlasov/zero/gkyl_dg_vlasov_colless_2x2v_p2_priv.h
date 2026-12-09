#pragma once

// Private header for the 2x2v serendipity p=2 collisionless Vlasov-Maxwell GPU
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

// Capability flags consumed by vm_species_collisionless.c.
#define GKYL_DG_VLASOV_COLLESS_2X2V_P2_HAS_FUSED 1
#define GKYL_DG_VLASOV_COLLESS_2X2V_P2_SUPPORTS_LOCAL_RHS 1

struct gkyl_dg_vlasov_colless_2x2v_p2_inp {
  const struct gkyl_rect_grid *phase_grid;
  const struct gkyl_range *conf_range;
  const struct gkyl_range *vel_range;
  const struct gkyl_range *hamil_range;
  const struct gkyl_range *phase_range;
  // Output RHS indexing range; NULL defaults to phase_range (local_ext strides).
  // Pass a packed local range (same shape as phase_range) for local-only fnew.
  const struct gkyl_range *rhs_range;
  const struct gkyl_array *hamil;
  const struct gkyl_array *qmem;
  const struct gkyl_array *jacob_pos;
  const struct gkyl_array *jacob_vel;
  const struct gkyl_array *jacob_vel_surf;
  // Raw unscaled phase-space density skip threshold (vms->info.skip_cell_thresh).
  double skip_cell_thresh;
  // [0..3]: lower boundary zero-flux flags; [4..7]: upper boundary zero-flux flags.
  int zero_flux_flags[2 * GKYL_MAX_DIM];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

#ifdef GKYL_HAVE_CUDA

/**
 * Check eligibility for the 2x2v serendipity p=2 collisionless GPU fast path.
 * Gates explicitly on input properties (never derived consequences).
 */
bool gkyl_dg_vlasov_colless_2x2v_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
);

/**
 * Fused non-RDC 2x2v serendipity p=2 collisionless Vlasov-Maxwell GPU advance.
 * Uses a 2D (ivx, ivy) 4x4 CTA tile (128 threads = 4 warps/CTA, 2 unconditional CTA
 * barriers B0/B1 + optional CTA-uniform B2 when m1i_out != NULL), eliminating the
 * global vel_flux_surf allocation and prior clear(rhs)/clear(cflrate) when overwrite
 * flags are set. If m1i_out != NULL, clears m1i_out on inp->conf_range and
 * unconditionally accumulates the exact 16-component M1i (dH/dv) moment in the same
 * pass over fin via one CTA-level atomicAdd per component.
 */
void gkyl_dg_vlasov_colless_2x2v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_2x2v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
);

#else

static inline bool
gkyl_dg_vlasov_colless_2x2v_p2_supported(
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

static inline void
gkyl_dg_vlasov_colless_2x2v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_2x2v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
)
{
  (void)inp;
  (void)fin;
  (void)cflrate;
  (void)rhs;
  (void)m1i_out;
}

#endif

#ifdef __cplusplus
}
#endif
