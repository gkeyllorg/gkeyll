#pragma once

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

// Feature flags for automatic wiring in vm_species_collisionless.c.
#define GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED 1
#define GKYL_DG_VLASOV_COLLESS_2X3V_P2_VEL_FLUX_LOCAL 1
#define GKYL_DG_VLASOV_COLLESS_2X3V_P2_SUPPORTS_LOCAL_RHS 1

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Input bundle for the direct / fused 2x3v serendipity p2 collisionless Vlasov-Maxwell
 * CUDA fast path (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, identity
 * position and velocity maps, HO velocity surface flux, velocity zero-flux boundaries).
 */
struct gkyl_dg_vlasov_colless_2x3v_p2_inp {
  const struct gkyl_rect_grid *phase_grid;
  const struct gkyl_range *conf_range;
  const struct gkyl_range *vel_range;
  const struct gkyl_range *hamil_range;
  const struct gkyl_range *phase_range;
  // Optional output range for rhs. NULL defaults to phase_range (local_ext strides);
  // pass a packed local range (same shape as phase_range) for local-only fnew.
  const struct gkyl_range *rhs_range;
  // Optional range for vel_flux_surf (used by split launchers).
  // NULL defaults to phase_range (local_ext strides); pass a packed local range
  // when GKYL_DG_VLASOV_COLLESS_2X3V_P2_VEL_FLUX_LOCAL == 1.
  const struct gkyl_range *vel_flux_range;
  const struct gkyl_array *hamil;
  const struct gkyl_array *qmem;
  const struct gkyl_array *jacob_pos;
  const struct gkyl_array *jacob_vel;
  const struct gkyl_array *jacob_vel_surf;
  // Raw unscaled skip_cell_thresh (vms->info.skip_cell_thresh). Values <= 0 disable skipping.
  double skip_cell_thresh;
  // [0..4]: lower boundary zero-flux flags; [5..9]: upper boundary zero-flux flags.
  int zero_flux_flags[2 * GKYL_MAX_DIM];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

#ifdef GKYL_HAVE_CUDA

/**
 * Return true iff the 2x3v serendipity p2 collisionless Vlasov-Maxwell GPU fast path
 * applies to the given configuration.
 */
bool gkyl_dg_vlasov_colless_2x3v_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
);

/**
 * Direct non-RDC CUDA velocity surface flux pass for 2x3v serendipity p2.
 * Writes modal velocity surface fluxes to vel_flux_surf and writes (if inp->overwrite_cflrate)
 * or accumulates velocity-space CFL frequencies into cflrate.
 */
void gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *vel_flux_surf
);

/**
 * Direct non-RDC CUDA hyper-DG pass (volume + conf surf + vel surf from
 * vel_flux_surf) for 2x3v serendipity p2. Writes (if inp->overwrite_rhs) or accumulates
 * into rhs and accumulates configuration-space streaming CFL frequencies into cflrate.
 */
void gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  const struct gkyl_array *vel_flux_surf, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

#if GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED
/**
 * Fused collisionless Vlasov-Maxwell advance for 2x3v serendipity p2.
 * Eliminates the global vel_flux_surf array completely; optionally accumulates M1i if
 * m1i_out != NULL.
 */
void gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
);
#endif

#else

static inline bool
gkyl_dg_vlasov_colless_2x3v_p2_supported(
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
