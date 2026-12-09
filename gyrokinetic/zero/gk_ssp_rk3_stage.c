#include <gkyl_alloc.h>
#include <gkyl_gk_ssp_rk3_stage.h>
#include <gkyl_gk_ssp_rk3_stage_priv.h>

#include <assert.h>
#include <math.h>

// The passes these loops replace form the forward-Euler state with the product dt*rhs rounded, and
// the stage with c_prev*f_prev rounded and c_fe times the state added to it. The accumulate loops
// (out += a*inp) are contracted into fma(a, inp, out) exactly when the target has a fast fma
// (__FP_FAST_FMA) and the build allows contraction (no GKYL_FP_CONTRACT_OFF, which the strict
// build defines), so the stage fuses that product only then. The loops write those roundings out,
// so the compiler must not contract anything else: contraction is off in this file and the one
// fused product is an explicit fma.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

struct gkyl_array *
gkyl_gk_ssp_rk3_stage_forward_euler(struct gkyl_array *fout, double dt, const struct gkyl_array *fin)
{
  assert(fout->type == GKYL_DOUBLE && fin->type == GKYL_DOUBLE);
  assert(fout->size == fin->size && fout->ncomp == fin->ncomp);

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(fout) == gkyl_array_is_cu_dev(fin));
  if (gkyl_array_is_cu_dev(fout)) {
    gkyl_gk_ssp_rk3_stage_forward_euler_cu(fout, dt, fin);
    return fout;
  }
#endif

  double *fout_d = fout->data;
  const double *fin_d = fin->data;
  const long nelm = fout->size * fout->ncomp;
  for (long i = 0; i < nelm; ++i) {
    fout_d[i] = fin_d[i] + dt * fout_d[i];
  }
  return fout;
}

struct gkyl_array *
gkyl_gk_ssp_rk3_stage_combine(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
)
{
  assert(out->type == GKYL_DOUBLE && f_prev->type == GKYL_DOUBLE);
  assert(rhs->type == GKYL_DOUBLE && fin->type == GKYL_DOUBLE);
  assert(out->size == f_prev->size && out->ncomp == f_prev->ncomp);
  assert(out->size == rhs->size && out->ncomp == rhs->ncomp);
  assert(out->size == fin->size && out->ncomp == fin->ncomp);

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(f_prev));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(rhs));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(fin));
  if (gkyl_array_is_cu_dev(out)) {
    gkyl_gk_ssp_rk3_stage_combine_cu(out, c_prev, f_prev, c_fe, dt, rhs, fin);
    return out;
  }
#endif

  double *out_d = out->data;
  const double *f_prev_d = f_prev->data, *rhs_d = rhs->data, *fin_d = fin->data;
  const long nelm = out->size * out->ncomp;
  for (long i = 0; i < nelm; ++i) {
    double fe = fin_d[i] + dt * rhs_d[i];
    // Fuse only where the build contracts gkyl_array_accumulate, so the stage stays bit for bit
    // with the set and accumulate passes it replaces.
#if defined(__FP_FAST_FMA) && !defined(GKYL_FP_CONTRACT_OFF)
    out_d[i] = fma(c_fe, fe, c_prev * f_prev_d[i]);
#else
    out_d[i] = c_prev * f_prev_d[i] + c_fe * fe;
#endif
  }
  return out;
}
