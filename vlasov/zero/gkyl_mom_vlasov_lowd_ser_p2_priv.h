#pragma once

// Private header: not for direct use in user code.

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_velocity_map.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Configuration bundle for the direct non-RDC CUDA low-D Vlasov moment fast path
 * (1x2v and 2x2v serendipity p=2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE,
 * identity C^0 linear velocity map).
 */
struct gkyl_mom_vlasov_lowd_ser_p2_cfg {
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range vel_range;
  struct gkyl_range hamil_range;
  const struct gkyl_vlasov_velocity_map *vel_map; // acquired by owner
  const struct gkyl_array *hamil; // acquired by owner
  int cdim; // 1 or 2
  enum gkyl_distribution_moments mom_type;
  bool is_integrated;
};

/**
 * Return the number of moment components (before multiplying by conf_basis.num_basis
 * for non-integrated moments) for a 2v moment type supported by the direct non-RDC
 * serendipity p=2 fast path, or 0 if unsupported.
 */
static inline int
gkyl_mom_vlasov_lowd_ser_p2_num_mom(enum gkyl_distribution_moments mom_type, bool is_integrated)
{
  if (is_integrated) {
    return mom_type == GKYL_F_MOMENT_M0M1M2 ? 4 : 0;
  }
  switch (mom_type) {
    case GKYL_F_MOMENT_M0:
    case GKYL_F_MOMENT_M2:
    case GKYL_F_MOMENT_ENERGY:
      return 1;
    case GKYL_F_MOMENT_M1:
    case GKYL_F_MOMENT_M1_FROM_H:
      return 2;
    case GKYL_F_MOMENT_M0M1M2:
      return 4;
    case GKYL_F_MOMENT_M2IJ:
      return 3;
    default:
      return 0;
  }
}

#ifdef GKYL_HAVE_CUDA

/**
 * Return true iff the direct non-RDC CUDA 1x2v/2x2v serendipity p=2 moment
 * fast path supports the given configuration.
 */
bool gkyl_mom_vlasov_lowd_ser_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id,
  const struct gkyl_vlasov_velocity_map *vel_map, enum gkyl_distribution_moments mom_type,
  bool is_integrated, double v_thresh, double f_thresh, bool use_gpu
);

/**
 * Compute 1x2v/2x2v Vlasov moments on GPU via direct non-RDC zero-stack warp/block-reduced
 * kernels, matching gkyl_mom_calc_advance (never divides by J_x; clears mout on
 * conf_range even when phase_range->volume == 0; preserves ghost cells).
 */
void gkyl_mom_vlasov_lowd_ser_p2_advance_cu(
  const struct gkyl_mom_vlasov_lowd_ser_p2_cfg *cfg, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *fin, struct gkyl_array *mout
);

#else

static inline bool
gkyl_mom_vlasov_lowd_ser_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id,
  const struct gkyl_vlasov_velocity_map *vel_map, enum gkyl_distribution_moments mom_type,
  bool is_integrated, double v_thresh, double f_thresh, bool use_gpu
)
{
  (void)conf_basis;
  (void)phase_basis;
  (void)model_id;
  (void)hamil_id;
  (void)vel_map;
  (void)mom_type;
  (void)is_integrated;
  (void)v_thresh;
  (void)f_thresh;
  (void)use_gpu;
  return false;
}

#endif

#ifdef __cplusplus
}
#endif
