#pragma once

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Input bundle for the direct non-RDC CUDA Maxwell DG advance for
 * 1x/2x/3x serendipity p=2 with standard E/B fields (GKYL_FIELD_E_B).
 */
struct gkyl_dg_maxwell_ser_p2_inp {
  const struct gkyl_rect_grid *grid;
  const struct gkyl_range *conf_range;
  const struct gkyl_array *jacob_pos;
  double light_speed;
  double elc_error_speed_factor;
  double mgn_error_speed_factor;
  // Set true iff pos_map->is_identity (jacob_pos == 1 everywhere) to skip
  // per-cell Jacobian loads and divisions; false is always safe.
  bool is_identity_jacob;
};

#ifdef GKYL_HAVE_CUDA

/**
 * Return true iff the direct non-RDC CUDA Maxwell DG kernel supports the
 * given configuration-space basis, field type, and execution target.
 */
bool gkyl_dg_maxwell_ser_p2_supported(
  const struct gkyl_basis *cbasis, enum gkyl_field_id field_id, bool use_gpu
);

/**
 * Direct non-RDC CUDA Maxwell DG advance for 1x/2x/3x serendipity p=2.
 * Accumulates volume and surface contributions into rhs and CFL frequencies
 * into cflrate over inp->conf_range, matching gkyl_hyper_dg_advance with
 * gkyl_dg_maxwell (GKYL_FIELD_E_B, zero_flux_flags all false).
 */
void gkyl_dg_maxwell_ser_p2_advance_cu(
  const struct gkyl_dg_maxwell_ser_p2_inp *inp, const struct gkyl_array *em,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
);

#else

static inline bool
gkyl_dg_maxwell_ser_p2_supported(
  const struct gkyl_basis *cbasis, enum gkyl_field_id field_id, bool use_gpu
)
{
  (void)cbasis;
  (void)field_id;
  (void)use_gpu;
  return false;
}

#endif

#ifdef __cplusplus
}
#endif
