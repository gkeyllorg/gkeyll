#pragma once

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

// Self-contained non-RDC (`-rdc=false`) fast path for the 6D collisionless
// Vlasov update at 3x3v serendipity p=1.
//
// The velocity-surface pass is fused: the 6D `vel_flux_surf` array (3 * 32 *
// local_ext.volume doubles = 768 B per 6D cell) is not allocated, written, or
// read. The exact 32-node upwind surface flux of every velocity face is
// evaluated on the fly from fin, qmem, and hamil and lifted straight into
// rhs/cflrate, so gkyl_dg_vlasov_vel_flux_surf_advance is not called.
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_NMODES 64
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_NFACE 32
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_NDIM 6
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_HAS_FUSED 1
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_SUPPORTS_LOCAL_RHS 1
// The volume pass overwrites rhs when overwrite_rhs is true and cflrate when
// overwrite_cflrate is true (the latter requires the fused velocity-surface
// pass, which supplies the velocity CFL that used to come from
// gkyl_dg_vlasov_vel_flux_surf_advance).
#define GKYL_DG_VLASOV_COLLESS_3X3V_P1_OVERWRITES_RHS 1

#ifdef __cplusplus
extern "C" {
#endif

struct gkyl_dg_vlasov_colless_3x3v_p1_inp {
  const struct gkyl_rect_grid *phase_grid;
  const struct gkyl_range *conf_range;
  const struct gkyl_range *hamil_range;
  const struct gkyl_range *phase_range;
  // Range used for indexing rhs (NULL -> phase_range, extended strides).
  const struct gkyl_range *rhs_range;
  // Retained for launcher ABI compatibility; the fused pass never reads an
  // external velocity-surface flux array.
  const struct gkyl_range *vel_flux_range;
  const struct gkyl_array *hamil;
  const struct gkyl_array *qmem;
  // Raw (unscaled) skip threshold; <= 0 disables skipping.
  double skip_cell_thresh;
  // [0..5]: lower zero-flux flags, [6..11]: upper zero-flux flags.
  int zero_flux_flags[2 * GKYL_MAX_DIM];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  // True -> the volume pass zeroes cflrate before the surface passes add their
  // conf-space and (fused) velocity-space CFL frequencies.
  bool overwrite_cflrate;
};

#ifdef GKYL_HAVE_CUDA

bool gkyl_dg_vlasov_colless_3x3v_p1_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
);

// Multi-pass non-RDC advance: volume (hamil+E), B volume, conf surfaces and
// the fused velocity-surface pass (all 32 face nodes evaluated on the fly from
// fin/qmem/hamil and lifted directly into rhs/cflrate).  The `vel_flux_surf`
// argument is unused and may be NULL; no velocity-surface flux array is
// allocated, written or read.  All passes accumulate directly into rhs; no
// device function pointers and no local-memory staging arrays.
void gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(
  const struct gkyl_dg_vlasov_colless_3x3v_p1_inp *inp, const struct gkyl_array *fin,
  const struct gkyl_array *vel_flux_surf, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

#else

static inline bool
gkyl_dg_vlasov_colless_3x3v_p1_supported(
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
