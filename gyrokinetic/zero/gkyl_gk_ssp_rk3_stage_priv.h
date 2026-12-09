#pragma once

// Private header, not for direct use in user code.

#include <gkyl_array.h>

#ifdef GKYL_HAVE_CUDA
/**
 * Device versions of gkyl_gk_ssp_rk3_stage_forward_euler and gkyl_gk_ssp_rk3_stage_combine (same
 * arguments; all arrays on the device).
 */
void gkyl_gk_ssp_rk3_stage_forward_euler_cu(
  struct gkyl_array *fout, double dt, const struct gkyl_array *fin
);

void gkyl_gk_ssp_rk3_stage_combine_cu(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
);
#endif
