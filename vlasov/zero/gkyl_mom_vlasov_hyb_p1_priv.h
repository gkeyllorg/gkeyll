#pragma once

// Private header: not for direct use in user code.

// Direct non-RDC CUDA moment fast path for the Vlasov hybrid p=1 phase basis
// (GKYL_BASIS_MODAL_HYBRID: p=1 tensor in configuration space, p=2 tensor in
// velocity space), GKYL_MODEL_DEFAULT with an identity (uniform) velocity map.
//
// Supported scope:
//   (cdim, vdim) in {(1,1), (1,2), (1,3), (2,2), (2,3)}
//   moment types GKYL_F_MOMENT_M0 (modal) and integrated GKYL_F_MOMENT_M0.
//
// The modal M0, and the integrated M0 component of the five-moment set, are
// linear functionals of f whose velocity weights are pure constants
// (only the zero velocity mode survives the velocity integral), so they can be
// evaluated with straight-line arithmetic and no local-memory arrays:
//
//   modal M0:       out[i] = 2^(vdim/2) * f[idx_c0(i)] * vol_fact
//   integrated M0:  out[0] = 2^((cdim+vdim)/2) * f[0] * vol_fact
//
// with vol_fact = prod_d dv_d / 2^vdim (the convention of the generated
// mom_vlasov_* kernels). The remaining hybrid-p1 moment types (M1, M2, M2IJ
// and the full integrated five-moment vector) are deliberately NOT claimed by
// this fast path: Momenta's hybrid-p1 Maxima headers
// (vlasov/ker/mom_vlasov/*_hyb_p1*.h) are not present in this tree, so those
// types keep falling through to gkyl_mom_calc_advance and its stock kernel.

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
 * Configuration bundle for the direct non-RDC CUDA hybrid p=1 Vlasov moment
 * fast path. The index table idx_c0[i] is the phase-basis coefficient index of
 * (configuration mode i, zero velocity mode), resolved once on the host from
 * the phase basis evaluation functions.
 */
struct gkyl_mom_vlasov_hyb_p1_cfg {
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range vel_range;
  int cdim;
  int vdim;
  int num_conf_basis;
  enum gkyl_distribution_moments mom_type;
  bool is_integrated;
  double vol_fact; // prod_d dv_d / 2^vdim
  int idx_c0[4]; // phase index of (conf mode i, zero vel mode), i < 2^cdim
};

/**
 * Return the number of moment components (before multiplying by
 * conf_basis.num_basis for non-integrated moments) supported by the hybrid p=1
 * fast path, or 0 if unsupported.
 */
static inline int
gkyl_mom_vlasov_hyb_p1_num_mom(enum gkyl_distribution_moments mom_type, bool is_integrated)
{
  if (is_integrated || mom_type != GKYL_F_MOMENT_M0) {
    return 0;
  }
  return 1;
}

#ifdef GKYL_HAVE_CUDA

/**
 * Return true iff the direct non-RDC CUDA hybrid p=1 moment fast path supports
 * the given configuration.
 */
bool gkyl_mom_vlasov_hyb_p1_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id,
  const struct gkyl_vlasov_velocity_map *vel_map, enum gkyl_distribution_moments mom_type,
  bool is_integrated, double v_thresh, double f_thresh, bool use_gpu
);

/**
 * Resolve the (conf mode, zero velocity mode) index table for a supported
 * hybrid p=1 basis. Returns false if the table cannot be resolved cleanly.
 */
bool gkyl_mom_vlasov_hyb_p1_idx_table(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis, int idx_c0[4]
);

/**
 * Compute M0 on GPU via a direct non-RDC zero-stack warp/block-reduced kernel,
 * matching gkyl_mom_calc_advance (clears mout on conf_range even when
 * phase_range->volume == 0; preserves ghost cells).
 */
void gkyl_mom_vlasov_hyb_p1_advance_cu(
  const struct gkyl_mom_vlasov_hyb_p1_cfg *cfg, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *fin, struct gkyl_array *mout
);

#else

static inline bool
gkyl_mom_vlasov_hyb_p1_supported(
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

static inline bool
gkyl_mom_vlasov_hyb_p1_idx_table(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis, int idx_c0[4]
)
{
  (void)conf_basis;
  (void)phase_basis;
  (void)idx_c0;
  return false;
}

#endif

#ifdef __cplusplus
}
#endif
