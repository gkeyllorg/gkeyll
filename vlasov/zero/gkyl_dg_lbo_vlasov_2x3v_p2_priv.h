#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_vlasov_diff.h>
#include <gkyl_dg_lbo_vlasov_drag.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

#ifdef GKYL_HAVE_CUDA

/**
 * Whether gkyl_dg_lbo_vlasov_2x3v_p2_advance_cu applies to an LBO operator on these bases: 2x3v
 * with the p2 serendipity configuration basis (8 modes) and the p2 serendipity phase basis (112
 * modes), the bases of the generated lbo_vlasov_{drag,diff}_*_2x3v_ser_p2 kernels.
 *
 * @param cbasis Configuration-space basis
 * @param pbasis Phase-space basis
 * @return True when the fused device advance applies
 */
bool gkyl_dg_lbo_vlasov_2x3v_p2_supported(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
);

/**
 * On the device and in one 1-warp-per-cell cooperative launch, add to rhs and cflrate what the
 * drag and diffusion hyper-DG passes of gkyl_dg_updater_lbo_vlasov_advance add for 2x3v_ser_p2:
 * volume terms, and surface terms in the three velocity directions with zero flux at the velocity
 * boundaries of update_rng, in each cell whose inputs pass that operator's admission check
 * (checked for drag and diffusion separately). Drag faces take the generated kernels' node-0
 * upwind choices in their source arithmetic (non-contracted IEEE binary64).
 *
 * @param phase_grid Phase-space grid
 * @param conf_range Configuration-space range of the collision inputs
 * @param drag_inp Drag inputs: nu and nu*(u, vt^2), on the device
 * @param diff_inp Diffusion inputs: nu and nu*(u, vt^2), on the device
 * @param update_rng Range to update, a sub-range of the arrays' range
 * @param fIn Distribution function
 * @param cflrate CFL frequency, incremented
 * @param rhs RHS, incremented
 */
void gkyl_dg_lbo_vlasov_2x3v_p2_advance_cu(
  const struct gkyl_rect_grid *phase_grid, const struct gkyl_range *conf_range,
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp,
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp, const struct gkyl_range *update_rng,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

#endif
