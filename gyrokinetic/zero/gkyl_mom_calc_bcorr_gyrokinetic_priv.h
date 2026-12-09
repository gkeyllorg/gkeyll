#pragma once

// Private header, not for direct use in user code.

#include <gkyl_basis.h>
#include <gkyl_mom_calc_bcorr.h>

#ifdef GKYL_HAVE_CUDA

/**
 * Select the GPU boundary-correction launch specialized for 3x2v p1
 * gyrokinetics (serendipity configuration basis, hybrid phase basis) on a GPU
 * LBO gyrokinetic boundary-correction updater, if the bases are those;
 * otherwise leave the updater's launch as it is. The specialized launch sums
 * each configuration cell's face cells within one warp in a fixed order and
 * adds the sum once (no atomics), so its result is bitwise reproducible.
 *
 * @param calc GPU updater made by gkyl_mom_calc_bcorr_lbo_gyrokinetic_new
 * @param cbasis Configuration-space basis
 * @param pbasis Phase-space basis
 */
void mom_calc_bcorr_gk_select_cu(
  struct gkyl_mom_calc_bcorr *calc, const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
);

#endif
