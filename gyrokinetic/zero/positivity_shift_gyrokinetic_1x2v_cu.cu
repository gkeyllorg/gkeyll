/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 1-CTA-per-z 1x2v p1 GK hybrid positivity
// shift and MRS limiter kernel (replaces 6 kernel launches + global atomics on
// m0/delta_m0/shiftedf with 1 launch, STACK:0, LOCAL:0).
// Compiled with -rdc=false in Makefile-gyrokinetic.

#include <float.h>
#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis_ser_1x_p1_inv.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_positivity_shift_gyrokinetic_1x2v_priv.h>
#include <gkyl_positivity_shift_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#pragma nv_diag_suppress 177
namespace pos_shift_gk_1x2v_inl
{
__device__ __forceinline__ static void
binop_mul_1d_ser_p1(const double *f, const double *g, double *fg)
{
  double tmp0 = 7.0710678118654757e-01 * f[1] * g[1] + 7.0710678118654757e-01 * f[0] * g[0];
  double tmp1 = 7.0710678118654757e-01 * f[1] * g[0] + 7.0710678118654757e-01 * f[0] * g[1];
  fg[0] = tmp0;
  fg[1] = tmp1;
}
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_cross_mul_1x2v_gkhyb_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_1x2v_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_1x_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_1x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pos_shift_gk_1x2v_inl

static constexpr int POS_1X2V_THREADS = 256;

__device__ static __forceinline__ double
pos_1x2v_atomicMax_double(double *address, double val)
{
  unsigned long long int ret = __double_as_longlong(*address);
  while (val > __longlong_as_double(ret)) {
    unsigned long long int old = ret;
    if ((ret = atomicCAS((unsigned long long int *)address, old, __double_as_longlong(val))) ==
        old) {
      break;
    }
  }
  return __longlong_as_double(ret);
}

template <bool IsMrs>
__global__ static void
__launch_bounds__(POS_1X2V_THREADS) gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_ker(
  const struct gkyl_rect_grid grid, const struct gkyl_range conf_range,
  const struct gkyl_range vel_range, const struct gkyl_range phase_range, double *ffloor,
  double ffloor_fac, double cellav_fac, double mass, const struct gkyl_array *GKYL_RESTRICT bmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv, const struct gkyl_array *GKYL_RESTRICT vmap,
  const struct gkyl_array *GKYL_RESTRICT jacobvel, struct gkyl_array *GKYL_RESTRICT shiftedf,
  struct gkyl_array *GKYL_RESTRICT distf, struct gkyl_array *GKYL_RESTRICT m0,
  struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  namespace inl = pos_shift_gk_1x2v_inl;
  int iz_rel = (int)blockIdx.x;
  int nz = conf_range.upper[0] - conf_range.lower[0] + 1;
  if (iz_rel >= nz) {
    return;
  }

  int iz = conf_range.lower[0] + iz_rel;
  int cidx[1] = {iz};
  long clinidx = gkyl_range_idx(&conf_range, cidx);

  const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, clinidx);
  const double *jacobtot_c = (const double *)gkyl_array_cfetch(jacobtot, clinidx);
  const double *jacobtot_inv_c = (const double *)gkyl_array_cfetch(jacobtot_inv, clinidx);

  double ffloor_val = ffloor[0];

  // The velocity cells of the requested phase range (which may be a sub-range of the
  // velocity map), as the host updater deflates phase_range at each conf cell; only the
  // velocity map is indexed with vel_range. Cells outside phase_range are never read or
  // written.
  int vpar_lo = phase_range.lower[1];
  int mu_lo = phase_range.lower[2];
  int nvpar = phase_range.upper[1] - vpar_lo + 1;
  int nmu = phase_range.upper[2] - mu_lo + 1;
  int nvel = nvpar * nmu;

  double dm0_acc[2] = {0.0, 0.0};
  double m0_acc[2] = {0.0, 0.0};
  int shifted_local = 0;
  double distf_max = -DBL_MAX;

  for (int iv = threadIdx.x; iv < nvel; iv += POS_1X2V_THREADS) {
    int ivp = iv / nmu;
    int imu = iv - ivp * nmu;
    int vidx[2] = {vpar_lo + ivp, mu_lo + imu};
    int pidx[3] = {iz, vidx[0], vidx[1]};

    long vlinidx = gkyl_range_idx(&vel_range, vidx);
    long plinidx = gkyl_range_idx(&phase_range, pidx);

    const double *vmap_c = (const double *)gkyl_array_cfetch(vmap, vlinidx);
    const double *jacobvel_c = (const double *)gkyl_array_cfetch(jacobvel, plinidx);
    double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);
    double jv = jacobvel_c[0];

    double m0phase_in[2] = {0.0, 0.0};
    inl::mom_gyrokinetic_M0_1x2v_ser_p1(
      grid.dx, vmap_c, mass, 0.0, bmag_c, NULL, distf_c, m0phase_in
    );
    dm0_acc[0] += m0phase_in[0];
    dm0_acc[1] += m0phase_in[1];

    double fshift[12];
    inl::binop_cross_mul_1x2v_gkhyb_p1(jacobtot_inv_c, distf_c, fshift);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      fshift[k] /= jv;
    }

    bool shifted_node =
      IsMrs ? inl::positivity_shift_gyrokinetic_MRS_limiter_1x2v_ser_p1(ffloor_val, fshift) :
              inl::positivity_shift_gyrokinetic_shift_only_1x2v_ser_p1(ffloor_val, fshift);

    if (shifted_node) {
      inl::binop_cross_mul_1x2v_gkhyb_p1(jacobtot_c, fshift, distf_c);
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        distf_c[k] *= jv;
      }

      double m0phase_out[2] = {0.0, 0.0};
      inl::mom_gyrokinetic_M0_1x2v_ser_p1(
        grid.dx, vmap_c, mass, 0.0, bmag_c, NULL, distf_c, m0phase_out
      );

      if (m0phase_in[0] > 0.0 && m0phase_out[0] > 0.0) {
        double m0ratio = m0phase_in[0] / m0phase_out[0];
#pragma unroll
        for (int k = 0; k < 12; ++k) {
          distf_c[k] *= m0ratio;
        }
        m0_acc[0] += m0ratio * m0phase_out[0];
        m0_acc[1] += m0ratio * m0phase_out[1];
      } else {
        m0_acc[0] += m0phase_out[0];
        m0_acc[1] += m0phase_out[1];
        shifted_local = 1;
      }
    } else {
      m0_acc[0] += m0phase_in[0];
      m0_acc[1] += m0phase_in[1];
    }

    distf_max = fmax(distf_max, distf_c[0]);
  }

  // Warp reduction for dm0_acc[2], m0_acc[2], shifted_local, distf_max.
  unsigned mask = 0xffffffffu;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    dm0_acc[0] += __shfl_down_sync(mask, dm0_acc[0], offset);
    dm0_acc[1] += __shfl_down_sync(mask, dm0_acc[1], offset);
    m0_acc[0] += __shfl_down_sync(mask, m0_acc[0], offset);
    m0_acc[1] += __shfl_down_sync(mask, m0_acc[1], offset);
    shifted_local |= __shfl_down_sync(mask, shifted_local, offset);
    distf_max = fmax(distf_max, __shfl_down_sync(mask, distf_max, offset));
  }

  __shared__ double s_dm0[POS_1X2V_THREADS / 32][2];
  __shared__ double s_m0[POS_1X2V_THREADS / 32][2];
  __shared__ double s_fmax[POS_1X2V_THREADS / 32];
  __shared__ int s_shifted[POS_1X2V_THREADS / 32];
  __shared__ double s_m0ratio[2];
  __shared__ int s_need_scale;

  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_dm0[warp][0] = dm0_acc[0];
    s_dm0[warp][1] = dm0_acc[1];
    s_m0[warp][0] = m0_acc[0];
    s_m0[warp][1] = m0_acc[1];
    s_fmax[warp] = distf_max;
    s_shifted[warp] = shifted_local;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double dm0_tot[2] = {0.0, 0.0};
    double m0_tot[2] = {0.0, 0.0};
    double fmax_tot = -DBL_MAX;
    int sh_tot = 0;
    for (int w = 0; w < POS_1X2V_THREADS / 32; ++w) {
      dm0_tot[0] += s_dm0[w][0];
      dm0_tot[1] += s_dm0[w][1];
      m0_tot[0] += s_m0[w][0];
      m0_tot[1] += s_m0[w][1];
      fmax_tot = fmax(fmax_tot, s_fmax[w]);
      sh_tot |= s_shifted[w];
    }

    pos_1x2v_atomicMax_double(ffloor, ffloor_fac * fmax_tot * cellav_fac);

    int *shiftedf_c = (int *)gkyl_array_fetch(shiftedf, clinidx);
    double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
    double *dm0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);
    shiftedf_c[0] = sh_tot;

    s_need_scale = 0;
    if (sh_tot) {
      if (inl::positivity_shift_gyrokinetic_conf_pos_check_1x_ser_p1(dm0_tot)) {
        double m0_inv[2], ratio[2];
        ser_1x_p1_inv(m0_tot, m0_inv);
        inl::binop_mul_1d_ser_p1(dm0_tot, m0_inv, ratio);
        s_m0ratio[0] = ratio[0];
        s_m0ratio[1] = ratio[1];
        s_need_scale = 1;

        m0_c[0] = dm0_tot[0];
        m0_c[1] = dm0_tot[1];
        dm0_c[0] = 0.0;
        dm0_c[1] = 0.0;
      } else {
        m0_c[0] = m0_tot[0];
        m0_c[1] = m0_tot[1];
        dm0_c[0] = m0_tot[0] - dm0_tot[0];
        dm0_c[1] = m0_tot[1] - dm0_tot[1];
      }
    } else {
      m0_c[0] = m0_tot[0];
      m0_c[1] = m0_tot[1];
      dm0_c[0] = 0.0;
      dm0_c[1] = 0.0;
    }
  }
  __syncthreads();

  if (s_need_scale) {
    double ratio[2] = {s_m0ratio[0], s_m0ratio[1]};
    for (int iv = threadIdx.x; iv < nvel; iv += POS_1X2V_THREADS) {
      int ivp = iv / nmu;
      int imu = iv - ivp * nmu;
      int pidx[3] = {iz, vpar_lo + ivp, mu_lo + imu};
      long plinidx = gkyl_range_idx(&phase_range, pidx);
      double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);
      inl::binop_cross_mul_1x2v_gkhyb_p1(ratio, distf_c, distf_c);
    }
  }
}

extern "C" void
gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_cu(
  bool is_mrs, struct gkyl_rect_grid grid, const struct gkyl_range *conf_rng,
  const struct gkyl_range *vel_rng, const struct gkyl_range *phase_rng, double *ffloor,
  double ffloor_fac, double cellav_fac, double mass, const struct gkyl_array *bmag_dev,
  const struct gkyl_array *jacobtot_dev, const struct gkyl_array *jacobtot_inv_dev,
  const struct gkyl_array *vmap_dev, const struct gkyl_array *jacobvel_dev,
  struct gkyl_array *shiftedf_dev, struct gkyl_array *GKYL_RESTRICT distf_dev,
  struct gkyl_array *GKYL_RESTRICT m0_dev, struct gkyl_array *GKYL_RESTRICT delta_m0_dev
)
{
  int nz = conf_rng->upper[0] - conf_rng->lower[0] + 1;
  if (nz <= 0) {
    return;
  }
  if (is_mrs) {
    gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_ker<true>
      <<<nz, POS_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(
        grid, *conf_rng, *vel_rng, *phase_rng, ffloor, ffloor_fac, cellav_fac, mass, bmag_dev,
        jacobtot_dev, jacobtot_inv_dev, vmap_dev, jacobvel_dev, shiftedf_dev, distf_dev, m0_dev,
        delta_m0_dev
      );
  } else {
    gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_ker<false>
      <<<nz, POS_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(
        grid, *conf_rng, *vel_rng, *phase_rng, ffloor, ffloor_fac, cellav_fac, mass, bmag_dev,
        jacobtot_dev, jacobtot_inv_dev, vmap_dev, jacobvel_dev, shiftedf_dev, distf_dev, m0_dev,
        delta_m0_dev
      );
  }
}
