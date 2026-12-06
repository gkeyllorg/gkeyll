#pragma once

#include <gkyl_array.h>

/**
 * Forward-Euler step fout = fin + dt*fout of whole arrays in one pass, rounded as
 * gkyl_array_scale(fout, dt) followed by gkyl_array_accumulate(fout, 1.0, fin) round it: the
 * product first, then the sum.
 *
 * @param fout RHS on input, forward-Euler state on output
 * @param dt Time step
 * @param fin State the RHS was computed from
 * @return fout
 */
struct gkyl_array *gkyl_gk_ssp_rk3_stage_forward_euler(
  struct gkyl_array *fout, double dt, const struct gkyl_array *fin
);

/**
 * Later SSP-RK3 stage out = c_prev*f_prev + c_fe*(fin + dt*rhs) of whole arrays in one pass,
 * without storing the forward-Euler state fin + dt*rhs: rounded as
 * gkyl_gk_ssp_rk3_stage_forward_euler followed by gkyl_array_set(out, c_prev, f_prev) and
 * gkyl_array_accumulate(out, c_fe, state) round it (c_prev*f_prev first, then c_fe times the state
 * fused into the sum). out may be any of the inputs.
 *
 * @param out Output state
 * @param c_prev Coefficient of the previous state
 * @param f_prev Previous state
 * @param c_fe Coefficient of the forward-Euler state
 * @param dt Time step
 * @param rhs RHS computed from fin
 * @param fin State the RHS was computed from
 * @return out
 */
struct gkyl_array *gkyl_gk_ssp_rk3_stage_combine(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
);
