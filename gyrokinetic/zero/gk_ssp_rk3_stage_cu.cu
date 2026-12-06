/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_gk_ssp_rk3_stage.h>
#include <gkyl_gk_ssp_rk3_stage_priv.h>
}

// The roundings of the host loops (gk_ssp_rk3_stage.c), as nvcc compiles the accumulate kernels'
// out += a*inp: contracted into fma(a, inp, out) by default, product and sum rounded apart with
// --fmad=false (the strict build, which defines GKYL_FP_CONTRACT_OFF). Intrinsics, so the
// compiler contracts nothing else.

__global__ static void
gk_ssp_rk3_stage_forward_euler_cu_ker(
  struct gkyl_array *fout, double dt, const struct gkyl_array *fin
)
{
  double *fout_d = (double *)fout->data;
  const double *fin_d = (const double *)fin->data;
  const unsigned long nelm = fout->size * fout->ncomp;
  for (unsigned long i = threadIdx.x + blockIdx.x * blockDim.x; i < nelm;
       i += blockDim.x * gridDim.x) {
    fout_d[i] = __dadd_rn(fin_d[i], __dmul_rn(dt, fout_d[i]));
  }
}

__global__ static void
gk_ssp_rk3_stage_combine_cu_ker(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
)
{
  double *out_d = (double *)out->data;
  const double *f_prev_d = (const double *)f_prev->data;
  const double *rhs_d = (const double *)rhs->data;
  const double *fin_d = (const double *)fin->data;
  const unsigned long nelm = out->size * out->ncomp;
  for (unsigned long i = threadIdx.x + blockIdx.x * blockDim.x; i < nelm;
       i += blockDim.x * gridDim.x) {
    double fe = __dadd_rn(fin_d[i], __dmul_rn(dt, rhs_d[i]));
    // Fuse only where the build contracts gkyl_array_accumulate_range, so the stage stays bit for
    // bit with the set and accumulate passes it replaces.
#ifndef GKYL_FP_CONTRACT_OFF
    out_d[i] = __fma_rn(c_fe, fe, __dmul_rn(c_prev, f_prev_d[i]));
#else
    out_d[i] = __dadd_rn(__dmul_rn(c_prev, f_prev_d[i]), __dmul_rn(c_fe, fe));
#endif
  }
}

void
gkyl_gk_ssp_rk3_stage_forward_euler_cu(
  struct gkyl_array *fout, double dt, const struct gkyl_array *fin
)
{
  if (fout->size == 0 || fout->ncomp == 0) {
    return;
  }
  gk_ssp_rk3_stage_forward_euler_cu_ker<<<fout->nblocks, fout->nthreads, 0, gkyl_cu_active_stream()>>>(
    fout->on_dev, dt, fin->on_dev
  );
}

void
gkyl_gk_ssp_rk3_stage_combine_cu(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
)
{
  if (out->size == 0 || out->ncomp == 0) {
    return;
  }
  gk_ssp_rk3_stage_combine_cu_ker<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, c_prev, f_prev->on_dev, c_fe, dt, rhs->on_dev, fin->on_dev
  );
}
