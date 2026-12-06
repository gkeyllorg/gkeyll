/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 1x2v ser_p1 LBO moment preparation
// kernels (fused self-moms + bcorr + normNu/constNu + 4x4 LU prim_moms,
// fused cross_moms).
// Compiled with -rdc=false in Makefile-gyrokinetic for STACK:0, LOCAL:0.
//
// Every arithmetic step reproduces the GPU path it replaces bit for bit (same
// operations in the same order, same explicit fma calls):
//   J*M0M1M2, J*M2      gkyl_mom_calc_gyrokinetic_1x2v (per-thread sums of the generated
//                       mom_gyrokinetic_M0M1M2 / M2 kernels, warp_reduce_cta_sum; the lte
//                       temperature uses the separate M2 kernel, as gk_maxwellian_moments),
//   boundary corr.      mom_calc_bcorr_gk_1x2v_cu_ker (one warp per edge, edges added in the
//                       order of gkyl_mom_calc_bcorr_advance_cu: VX_UPPER, VX_LOWER, VY_UPPER,
//                       VY_LOWER, into a cleared array),
//   dg_div / dg_mul     binop_div_set_1d_ser_p1 + mat_warp_lu_solve<2, 3> / binop_mul_1d_ser_p1,
//   Spitzer normNu      calc_nu_cu (vlasov/zero/spitzer_coll_freq_cu.cu) with the 2-point
//                       Gauss-Legendre data built as its init_quad_values builds it,
//   prim moments        the generated self/cross set kernels + mat_warp_lu_solve<4, 5>.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_binop_div_ser.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gk_lbo_prep_1x2v_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic_kernels.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_prim_lbo_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#include <gkyl_mat_scalar_lu_priv.h>
#include <gkyl_warp_reduce_priv.h>

#pragma nv_diag_suppress 177
namespace gk_lbo_prep_1x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_1x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/mom_bcorr_lbo_gyrokinetic_1x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_1x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_1x2v_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_div_set_1d_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_prep_1x2v_inl

// Same thread count as gkyl_mom_calc_gyrokinetic_1x2v (identical per-thread sums and CTA tree).
static constexpr int LBO_PREP_THREADS = 256;
// Leading dimension of the 4x4 prim-moment tiles (mat_warp_lu_ld(4)).
static constexpr int LBO_PREP_LD4 = 5;

// 2-point Gauss-Legendre data (weights, basis at ordinates) of the 1x ser p1 basis.
struct lbo_prep_quad {
  double weights[2];
  double basis_at_ords[2][2];
};

// Quadrature data exactly as init_quad_values (spitzer_coll_freq.c) builds it for
// gkyl_spitzer_coll_freq_new(&conf_basis, poly_order + 1 = 2, ...).
static struct lbo_prep_quad
lbo_prep_quad_new(void)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  struct lbo_prep_quad pq;
  for (int n = 0; n < 2; ++n) {
    double ord[1] = {gkyl_gauss_ordinates[2][n]};
    pq.weights[n] = 1.0;
    pq.weights[n] *= gkyl_gauss_weights[2][n];
    cbasis.eval(ord, pq.basis_at_ords[n]);
  }
  return pq;
}

// Weak division out = f/g on 1d_ser_p1, as dg_bin_ops_div_cell.
__device__ __forceinline__ static void
lbo_prep_div_1d_ser_p1(const double *f, const double *g, double *out)
{
  double tile[3 * 2 + 2] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  struct gkyl_mat lhs = {3, 2, tile}, rhs = {2, 1, tile + 3 * 2};
  gk_lbo_prep_1x2v_inl::binop_div_set_1d_ser_p1(&lhs, &rhs, f, g);
  mat_scalar_lu_solve<2, 3>(tile, tile + 3 * 2, out);
}

// calc_nu_cu of vlasov/zero/spitzer_coll_freq_cu.cu (normNu*n_r/(v_ts^2+v_tr^2)^(3/2) by
// quadrature in one cell), into nuOut_d.
__device__ __forceinline__ static void
lbo_prep_calc_nu(
  const struct lbo_prep_quad &pq, const double *vtSqSelf_d, double vtSqMinSelf,
  const double *m0Other_d, const double *vtSqOther_d, double vtSqMinOther, double normNu,
  double *nuOut_d
)
{
  const int num_basis = 2, tot_quad = 2;
#pragma unroll
  for (int k = 0; k < num_basis; ++k) {
    nuOut_d[k] = 0.0;
  }
#pragma unroll
  for (int n = 0; n < tot_quad; ++n) {
    const double *b_ord = pq.basis_at_ords[n];

    double vtSqSelf_q = 0., m0Other_q = 0., vtSqOther_q = 0.;
#pragma unroll
    for (int k = 0; k < num_basis; ++k) {
      vtSqSelf_q += vtSqSelf_d[k] * b_ord[k];
      m0Other_q += m0Other_d[k] * b_ord[k];
      vtSqOther_q += vtSqOther_d[k] * b_ord[k];
    }

    double nu_o;
    if (m0Other_q < 0.) {
      nu_o = 0.;
    } else if ((vtSqSelf_q < vtSqMinSelf) && (vtSqOther_q < vtSqMinOther)) {
      nu_o = normNu * m0Other_q / pow(sqrt(vtSqMinSelf + vtSqMinOther), 3);
    } else if (vtSqSelf_q < vtSqMinSelf) {
      nu_o = normNu * m0Other_q / pow(sqrt(vtSqMinSelf + vtSqOther_q), 3);
    } else if (vtSqOther_q < vtSqMinOther) {
      nu_o = normNu * m0Other_q / pow(sqrt(vtSqSelf_q + vtSqMinOther), 3);
    } else {
      nu_o = normNu * m0Other_q / pow(sqrt(vtSqSelf_q + vtSqOther_q), 3);
    }

    double tmp = pq.weights[n] * nu_o;
#pragma unroll
    for (int k = 0; k < num_basis; ++k) {
      nuOut_d[k] += tmp * b_ord[k];
    }
  }
}

struct gk_lbo_self_moms_1x2v_inp {
  double dx[3];
  double vbounds[4];
  double mass;
  double vtsq_min;
  double norm_nu_fac_self;
  struct lbo_prep_quad pq;
};

// Boundary-correction sum of one velocity edge for one configuration cell, by one
// warp, as mom_calc_bcorr_gk_1x2v_cu_ker<EDGE> (lane partial sums, shuffle tree).
// Returns the sums in all lanes' sum[K0..3] (valid in lane 0).
template <enum gkyl_vel_edge EDGE>
__device__ __forceinline__ static void
lbo_prep_bcorr_edge(
  const struct gk_lbo_self_moms_1x2v_inp &inp, const struct gkyl_range &phase_r,
  const struct gkyl_range &vel_r, int iz, const struct gkyl_array *GKYL_RESTRICT vmap_prime,
  const struct gkyl_array *GKYL_RESTRICT fin, double *sum
)
{
  constexpr bool IS_VX = (EDGE == GKYL_VX_LOWER || EDGE == GKYL_VX_UPPER);
  constexpr bool IS_UPPER = (EDGE == GKYL_VX_UPPER || EDGE == GKYL_VY_UPPER);
  constexpr int K0 = IS_VX ? 0 : 2;
  const int lane = threadIdx.x & 31;
  const int vdir = IS_VX ? 1 : 2, odir = IS_VX ? 2 : 1;
  const int vfix = IS_UPPER ? phase_r.upper[vdir] : phase_r.lower[vdir];
  const int olo = phase_r.lower[odir];
  const int face_volume = phase_r.upper[odir] - olo + 1;

  double dxv[3] = {inp.dx[0], inp.dx[1], inp.dx[2]};
  double vbounds[4] = {inp.vbounds[0], inp.vbounds[1], inp.vbounds[2], inp.vbounds[3]};
  double corr[4] = {0.0, 0.0, 0.0, 0.0};
  for (int vlin = lane; vlin < face_volume; vlin += 32) {
    int pidx[3];
    pidx[0] = iz;
    pidx[vdir] = vfix;
    pidx[odir] = olo + vlin;
    const double *vmp =
      (const double *)gkyl_array_cfetch(vmap_prime, gkyl_ridx2(vel_r, pidx[1], pidx[2]));
    const double *f =
      (const double *)gkyl_array_cfetch(fin, gkyl_ridx3(phase_r, pidx[0], pidx[1], pidx[2]));
    gk_lbo_prep_1x2v_inl::mom_bcorr_lbo_gyrokinetic_1x2v_ser_p1(
      pidx, EDGE, vbounds, dxv, vmp, inp.mass, f, corr
    );
  }
#pragma unroll
  for (int k = K0; k < 4; ++k) {
    sum[k] = warp_reduce_group_sum(corr[k], 0xffffffffu);
  }
}

template <bool NormNuSelf, bool ComputeNuPrim>
__global__ static void
__launch_bounds__(LBO_PREP_THREADS, 2) gk_lbo_self_moms_1x2v_p1_ker(
  const struct gk_lbo_self_moms_1x2v_inp inp, struct gkyl_range conf_r, struct gkyl_range phase_r,
  struct gkyl_range vel_r, const struct gkyl_array *GKYL_RESTRICT vmap,
  const struct gkyl_array *GKYL_RESTRICT vmap_prime,
  const struct gkyl_array *GKYL_RESTRICT bmag_corn, const struct gkyl_array *GKYL_RESTRICT jacobgeo,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT moms_out,
  struct gkyl_array *GKYL_RESTRICT m2self_out, struct gkyl_array *GKYL_RESTRICT bcorr_out,
  struct gkyl_array *GKYL_RESTRICT lte_moms_out, struct gkyl_array *GKYL_RESTRICT self_nu,
  struct gkyl_array *GKYL_RESTRICT nu_sum, struct gkyl_array *GKYL_RESTRICT nu_moms_out,
  struct gkyl_array *GKYL_RESTRICT nu_bcorr_out, struct gkyl_array *GKYL_RESTRICT prim_moms_out,
  struct gkyl_array *GKYL_RESTRICT nu_prim_moms_out
)
{
  namespace inl = gk_lbo_prep_1x2v_inl;
  constexpr int CDIM = 1, PDIM = 3;
  constexpr int NACC = NormNuSelf ? 8 : 6; // M0M1M2 (6) [+ separate M2 (2)]
  __shared__ double s_partial[(LBO_PREP_THREADS / 32) * NACC];
  __shared__ double s_total[NACC];
  __shared__ double s_bc[4][4];

  int pidx[PDIM];
  const uint32_t vel_volume = (uint32_t)phase_r.iac[CDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&phase_r, blockIdx.x * vel_volume, pidx);
  if (pidx[0] < conf_r.lower[0] || pidx[0] > conf_r.upper[0]) {
    return;
  }
  const int iz = pidx[0];
  const long cloc = gkyl_ridx1(conf_r, iz);
  const double *bmag_p = (const double *)gkyl_array_cfetch(bmag_corn, cloc);

  // Moments: the M0M1M2 kernel (lbo->moms) and, for normNu, the M2 kernel (lte moms).
  {
    const double dxv[3] = {inp.dx[0], inp.dx[1], inp.dx[2]};
    double acc[NACC];
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
      acc[k] = 0.0;
    }
    for (uint32_t vlin = threadIdx.x; vlin < vel_volume; vlin += LBO_PREP_THREADS) {
      warp_reduce_sub_range_inv_idx_trailing<CDIM, PDIM>(&phase_r, vlin, pidx);
      const double *vm =
        (const double *)gkyl_array_cfetch(vmap, gkyl_ridx2(vel_r, pidx[1], pidx[2]));
      const double *f =
        (const double *)gkyl_array_cfetch(fin, gkyl_ridx3(phase_r, pidx[0], pidx[1], pidx[2]));
      inl::mom_gyrokinetic_M0M1M2_1x2v_ser_p1(dxv, vm, inp.mass, 0.0, bmag_p, 0, f, &acc[0]);
      if (NormNuSelf) {
        inl::mom_gyrokinetic_M2_1x2v_ser_p1(dxv, vm, inp.mass, 0.0, bmag_p, 0, f, &acc[6]);
      }
    }
    warp_reduce_cta_sum<LBO_PREP_THREADS, NACC, false>(acc, s_partial, s_total);
  }

  // Boundary corrections: warp w sums edge w of {VX_UPPER, VX_LOWER, VY_UPPER, VY_LOWER}.
  {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    double sum[4] = {0.0, 0.0, 0.0, 0.0};
    if (warp == 0) {
      lbo_prep_bcorr_edge<GKYL_VX_UPPER>(inp, phase_r, vel_r, iz, vmap_prime, fin, sum);
    } else if (warp == 1) {
      lbo_prep_bcorr_edge<GKYL_VX_LOWER>(inp, phase_r, vel_r, iz, vmap_prime, fin, sum);
    } else if (warp == 2) {
      lbo_prep_bcorr_edge<GKYL_VY_UPPER>(inp, phase_r, vel_r, iz, vmap_prime, fin, sum);
    } else if (warp == 3) {
      lbo_prep_bcorr_edge<GKYL_VY_LOWER>(inp, phase_r, vel_r, iz, vmap_prime, fin, sum);
    }
    if (warp < 4 && lane == 0) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s_bc[warp][k] = sum[k];
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    double m[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      m[k] = s_total[k];
    }
    // gkyl_mom_calc_bcorr_advance_cu: out cleared, then += each edge's sum.
    double bc[4];
    bc[0] = 0.0 + s_bc[0][0];
    bc[1] = 0.0 + s_bc[0][1];
    bc[0] += s_bc[1][0];
    bc[1] += s_bc[1][1];
    bc[2] = 0.0 + s_bc[0][2];
    bc[3] = 0.0 + s_bc[0][3];
    bc[2] += s_bc[1][2];
    bc[3] += s_bc[1][3];
    bc[2] += s_bc[2][2];
    bc[3] += s_bc[2][3];
    bc[2] += s_bc[3][2];
    bc[3] += s_bc[3][3];

    double *moms_p = (double *)gkyl_array_fetch(moms_out, cloc);
    double *m2_p = (double *)gkyl_array_fetch(m2self_out, cloc);
    double *bc_p = (double *)gkyl_array_fetch(bcorr_out, cloc);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      moms_p[k] = m[k];
    }
    m2_p[0] = 1.0 * m[4];
    m2_p[1] = 1.0 * m[5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      bc_p[k] = bc[k];
    }

    double snu[2];
    if (NormNuSelf) {
      // gkyl_gk_maxwellian_moments_advance_with_jm0m1 (gk_max_moms_from_m0_m1).
      const double jm0[2] = {1.0 * m[0], 1.0 * m[1]};
      const double jm1[2] = {1.0 * m[2], 1.0 * m[3]};
      double press[2] = {s_total[6], s_total[7]};
      double upar[2], upar_m1[2], t_over_m[2], n_curr[2];
      lbo_prep_div_1d_ser_p1(jm1, jm0, upar);
      inl::binop_mul_1d_ser_p1(upar, jm1, upar_m1);
      press[0] = press[0] + (-1.0) * upar_m1[0];
      press[1] = press[1] + (-1.0) * upar_m1[1];
      press[0] = (1.0 / 3.0) * press[0];
      press[1] = (1.0 / 3.0) * press[1];
      lbo_prep_div_1d_ser_p1(press, jm0, t_over_m);

      // gklbo_self_nu_from_lte_moms: n = (J*M0)/jacobgeo, then Spitzer normNu.
      const double *jgeo = (const double *)gkyl_array_cfetch(jacobgeo, cloc);
      const double lte0[2] = {1.0 * jm0[0], 1.0 * jm0[1]};
      lbo_prep_div_1d_ser_p1(lte0, jgeo, n_curr);

      double *lte_p = (double *)gkyl_array_fetch(lte_moms_out, cloc);
      lte_p[0] = n_curr[0];
      lte_p[1] = n_curr[1];
      lte_p[2] = 1.0 * upar[0];
      lte_p[3] = 1.0 * upar[1];
      lte_p[4] = 1.0 * t_over_m[0];
      lte_p[5] = 1.0 * t_over_m[1];

      lbo_prep_calc_nu(
        inp.pq, t_over_m, inp.vtsq_min, n_curr, t_over_m, inp.vtsq_min, inp.norm_nu_fac_self, snu
      );

      double *snu_p = (double *)gkyl_array_fetch(self_nu, cloc);
      double *nsum_p = (double *)gkyl_array_fetch(nu_sum, cloc);
      snu_p[0] = snu[0];
      snu_p[1] = snu[1];
      nsum_p[0] = 1.0 * snu[0];
      nsum_p[1] = 1.0 * snu[1];
    } else {
      const double *snu_p = (const double *)gkyl_array_cfetch(self_nu, cloc);
      snu[0] = snu_p[0];
      snu[1] = snu_p[1];
    }

    double nm[6], nbc[4];
    inl::binop_mul_1d_ser_p1(m + 0, snu, nm + 0);
    inl::binop_mul_1d_ser_p1(m + 2, snu, nm + 2);
    inl::binop_mul_1d_ser_p1(m + 4, snu, nm + 4);
    inl::binop_mul_1d_ser_p1(bc + 0, snu, nbc + 0);
    inl::binop_mul_1d_ser_p1(bc + 2, snu, nbc + 2);

    double *nm_p = (double *)gkyl_array_fetch(nu_moms_out, cloc);
    double *nbc_p = (double *)gkyl_array_fetch(nu_bcorr_out, cloc);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      nm_p[k] = nm[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      nbc_p[k] = nbc[k];
    }

    // gkyl_prim_lbo_calc_advance: generated set kernel into a zeroed tile + warp LU.
    double tile[LBO_PREP_LD4 * 4 + 4];
#pragma unroll
    for (int t = 0; t < LBO_PREP_LD4 * 4 + 4; ++t) {
      tile[t] = 0.0;
    }
    struct gkyl_mat A = {LBO_PREP_LD4, 4, tile}, rhs = {4, 1, tile + LBO_PREP_LD4 * 4};
    inl::gyrokinetic_self_prim_moments_1x2v_ser_p1(&A, &rhs, nm, nbc, snu);
    double prim[4];
    mat_scalar_lu_solve<4, LBO_PREP_LD4>(tile, tile + LBO_PREP_LD4 * 4, prim);

    double *pm_p = (double *)gkyl_array_fetch(prim_moms_out, cloc);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pm_p[k] = prim[k];
    }

    if (ComputeNuPrim) {
      double nprim[4];
      inl::binop_mul_1d_ser_p1(prim + 0, snu, nprim + 0);
      inl::binop_mul_1d_ser_p1(prim + 2, snu, nprim + 2);
      double *npm_p = (double *)gkyl_array_fetch(nu_prim_moms_out, cloc);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        npm_p[k] = nprim[k];
      }
    }
  }
}

extern "C" void
gkyl_gk_lbo_self_moms_1x2v_p1_cu(
  double mass, double dvpar, double dmu, const double vbounds[4], bool norm_nu_self,
  double vtsq_min, double norm_nu_fac_self, bool compute_nu_prim, const struct gkyl_range *conf_r,
  const struct gkyl_range *phase_r, const struct gkyl_range *vel_r, const struct gkyl_array *vmap,
  const struct gkyl_array *vmap_prime, const struct gkyl_array *bmag_corn,
  const struct gkyl_array *jacobgeo, const struct gkyl_array *fin, struct gkyl_array *moms_out,
  struct gkyl_array *m2self_out, struct gkyl_array *bcorr_out, struct gkyl_array *lte_moms_out,
  struct gkyl_array *self_nu, struct gkyl_array *nu_sum, struct gkyl_array *nu_moms_out,
  struct gkyl_array *nu_bcorr_out, struct gkyl_array *prim_moms_out,
  struct gkyl_array *nu_prim_moms_out
)
{
  if (phase_r->volume == 0) {
    return;
  }
  struct gk_lbo_self_moms_1x2v_inp inp;
  inp.dx[0] = 0.0; // Unused by the moment and boundary-correction kernels.
  inp.dx[1] = dvpar;
  inp.dx[2] = dmu;
  for (int i = 0; i < 4; ++i) {
    inp.vbounds[i] = vbounds[i];
  }
  inp.mass = mass;
  inp.vtsq_min = vtsq_min;
  inp.norm_nu_fac_self = norm_nu_fac_self;
  inp.pq = lbo_prep_quad_new();

  const long nconf = phase_r->volume / phase_r->iac[1];
  struct gkyl_array *lte_cu = lte_moms_out ? lte_moms_out->on_dev : NULL;
  struct gkyl_array *nsum_cu = nu_sum ? nu_sum->on_dev : NULL;
  struct gkyl_array *nprim_cu = nu_prim_moms_out ? nu_prim_moms_out->on_dev : NULL;
  const struct gkyl_array *jgeo_cu = jacobgeo ? jacobgeo->on_dev : NULL;

#define GK_LBO_SELF_LAUNCH(NN, NP)                                                                 \
  gk_lbo_self_moms_1x2v_p1_ker<NN, NP><<<nconf, LBO_PREP_THREADS, 0, gkyl_cu_active_stream()>>>(   \
    inp, *conf_r, *phase_r, *vel_r, vmap->on_dev, vmap_prime->on_dev, bmag_corn->on_dev, jgeo_cu,  \
    fin->on_dev, moms_out->on_dev, m2self_out->on_dev, bcorr_out->on_dev, lte_cu, self_nu->on_dev, \
    nsum_cu, nu_moms_out->on_dev, nu_bcorr_out->on_dev, prim_moms_out->on_dev, nprim_cu            \
  )
  if (norm_nu_self) {
    if (compute_nu_prim) {
      GK_LBO_SELF_LAUNCH(true, true);
    } else {
      GK_LBO_SELF_LAUNCH(true, false);
    }
  } else {
    if (compute_nu_prim) {
      GK_LBO_SELF_LAUNCH(false, true);
    } else {
      GK_LBO_SELF_LAUNCH(false, false);
    }
  }
#undef GK_LBO_SELF_LAUNCH
}

template <bool NormNuCross>
__global__ static void
gk_lbo_cross_moms_1x2v_p1_ker(
  struct lbo_prep_quad pq, double vtsq_min_self, double vtsq_min_other, double norm_nu_fac_cross,
  double alpha_E_fac, double mass_self, double mass_other, struct gkyl_range conf_r,
  const struct gkyl_array *GKYL_RESTRICT jacobgeo,
  const struct gkyl_array *GKYL_RESTRICT lte_moms_self,
  const struct gkyl_array *GKYL_RESTRICT lte_moms_other,
  const struct gkyl_array *GKYL_RESTRICT lbo_moms_self,
  const struct gkyl_array *GKYL_RESTRICT prim_moms_self,
  const struct gkyl_array *GKYL_RESTRICT other_moms,
  const struct gkyl_array *GKYL_RESTRICT other_prim_moms,
  const struct gkyl_array *GKYL_RESTRICT bcorr_self, struct gkyl_array *GKYL_RESTRICT cross_nu,
  struct gkyl_array *GKYL_RESTRICT nu_sum, struct gkyl_array *GKYL_RESTRICT nu_moms_out,
  struct gkyl_array *GKYL_RESTRICT alpha_E_out, struct gkyl_array *GKYL_RESTRICT nu_bcorr_out,
  struct gkyl_array *GKYL_RESTRICT nu_prim_moms_io
)
{
  namespace inl = gk_lbo_prep_1x2v_inl;
  int lo = conf_r.lower[0];
  int nz = conf_r.upper[0] - lo + 1;

  for (int c = threadIdx.x + blockIdx.x * blockDim.x; c < nz; c += blockDim.x * gridDim.x) {
    long cloc = gkyl_ridx1(conf_r, lo + c);

    double cnu[2];
    if (NormNuCross) {
      // gkyl_spitzer_coll_freq_advance_normnu: vtSq offset from the self moments' ncomp (for both).
      const double *ms = (const double *)gkyl_array_cfetch(lte_moms_self, cloc);
      const double *mo = (const double *)gkyl_array_cfetch(lte_moms_other, cloc);
      int vtsq_idx = (int)lte_moms_self->ncomp - 2;
      lbo_prep_calc_nu(
        pq, ms + vtsq_idx, vtsq_min_self, mo, mo + vtsq_idx, vtsq_min_other, norm_nu_fac_cross, cnu
      );
      double *cnu_p = (double *)gkyl_array_fetch(cross_nu, cloc);
      double *ns_p = (double *)gkyl_array_fetch(nu_sum, cloc);
      cnu_p[0] = cnu[0];
      cnu_p[1] = cnu[1];
      // gkyl_array_accumulate(nu_sum, 1.0, cross_nu).
      ns_p[0] += 1.0 * cnu[0];
      ns_p[1] += 1.0 * cnu[1];
    } else {
      const double *cnu_p = (const double *)gkyl_array_cfetch(cross_nu, cloc);
      cnu[0] = cnu_p[0];
      cnu[1] = cnu_p[1];
    }

    const double *m_self = (const double *)gkyl_array_cfetch(lbo_moms_self, cloc);

    // gklbo_alpha_E_normNu / gklbo_alpha_E_constNu.
    double aE[2];
    if (NormNuCross) {
      inl::binop_mul_1d_ser_p1(cnu, m_self, aE);
      aE[0] = alpha_E_fac * aE[0];
      aE[1] = alpha_E_fac * aE[1];
    } else {
      const double *jgeo = (const double *)gkyl_array_cfetch(jacobgeo, cloc);
      aE[0] = alpha_E_fac * jgeo[0];
      aE[1] = alpha_E_fac * jgeo[1];
    }
    double *aE_p = (double *)gkyl_array_fetch(alpha_E_out, cloc);
    aE_p[0] = aE[0];
    aE_p[1] = aE[1];

    double cnm_s[6];
    inl::binop_mul_1d_ser_p1(m_self + 0, cnu, cnm_s + 0);
    inl::binop_mul_1d_ser_p1(m_self + 2, cnu, cnm_s + 2);
    inl::binop_mul_1d_ser_p1(m_self + 4, cnu, cnm_s + 4);
    double *nm_p = (double *)gkyl_array_fetch(nu_moms_out, cloc);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      nm_p[k] = cnm_s[k];
    }

    const double *bc_p = (const double *)gkyl_array_cfetch(bcorr_self, cloc);
    double nbc[4];
    inl::binop_mul_1d_ser_p1(bc_p + 0, cnu, nbc + 0);
    inl::binop_mul_1d_ser_p1(bc_p + 2, cnu, nbc + 2);

    const double *pm_s = (const double *)gkyl_array_cfetch(prim_moms_self, cloc);
    const double *m_o = (const double *)gkyl_array_cfetch(other_moms, cloc);
    const double *pm_o = (const double *)gkyl_array_cfetch(other_prim_moms, cloc);

    // gkyl_prim_lbo_cross_calc_advance: generated set kernel into a zeroed tile + warp LU.
    double tile[LBO_PREP_LD4 * 4 + 4];
#pragma unroll
    for (int t = 0; t < LBO_PREP_LD4 * 4 + 4; ++t) {
      tile[t] = 0.0;
    }
    struct gkyl_mat A = {LBO_PREP_LD4, 4, tile}, rhs = {4, 1, tile + LBO_PREP_LD4 * 4};
    inl::gyrokinetic_cross_prim_moments_1x2v_ser_p1(
      &A, &rhs, aE, mass_self, cnm_s, pm_s, mass_other, m_o, pm_o, nbc, cnu
    );
    double cprim[4];
    mat_scalar_lu_solve<4, LBO_PREP_LD4>(tile, tile + LBO_PREP_LD4 * 4, cprim);

    // Scale by cross nu (in place, as in gklbo_cross_moms_enabled) and accumulate.
    double ncprim[4];
    inl::binop_mul_1d_ser_p1(cprim + 0, cnu, ncprim + 0);
    inl::binop_mul_1d_ser_p1(cprim + 2, cnu, ncprim + 2);

    double *nbc_out_p = (double *)gkyl_array_fetch(nu_bcorr_out, cloc);
    double *npm_p = (double *)gkyl_array_fetch(nu_prim_moms_io, cloc);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      nbc_out_p[k] = ncprim[k];
      npm_p[k] += 1.0 * ncprim[k];
    }
  }
}

extern "C" void
gkyl_gk_lbo_cross_moms_1x2v_p1_cu(
  bool norm_nu_cross, double vtsq_min_self, double vtsq_min_other, double norm_nu_fac_cross,
  double alpha_E_fac, double mass_self, double mass_other, const struct gkyl_range *conf_r,
  const struct gkyl_array *jacobgeo, const struct gkyl_array *lte_moms_self,
  const struct gkyl_array *lte_moms_other, const struct gkyl_array *lbo_moms_self,
  const struct gkyl_array *prim_moms_self, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *bcorr_self,
  struct gkyl_array *cross_nu, struct gkyl_array *nu_sum, struct gkyl_array *nu_moms_out,
  struct gkyl_array *alpha_E_out, struct gkyl_array *nu_bcorr_out,
  struct gkyl_array *nu_prim_moms_io
)
{
  int nz = conf_r->upper[0] - conf_r->lower[0] + 1;
  if (nz <= 0) {
    return;
  }
  int nthreads = 128;
  int nblocks = (nz + nthreads - 1) / nthreads;
  const struct gkyl_array *jgeo_cu = jacobgeo ? jacobgeo->on_dev : NULL;
  const struct gkyl_array *ls_cu = lte_moms_self ? lte_moms_self->on_dev : NULL;
  const struct gkyl_array *lo_cu = lte_moms_other ? lte_moms_other->on_dev : NULL;
  struct gkyl_array *ns_cu = nu_sum ? nu_sum->on_dev : NULL;
  struct lbo_prep_quad pq = lbo_prep_quad_new();

  if (norm_nu_cross) {
    gk_lbo_cross_moms_1x2v_p1_ker<true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      pq, vtsq_min_self, vtsq_min_other, norm_nu_fac_cross, alpha_E_fac, mass_self, mass_other,
      *conf_r, jgeo_cu, ls_cu, lo_cu, lbo_moms_self->on_dev, prim_moms_self->on_dev,
      other_moms->on_dev, other_prim_moms->on_dev, bcorr_self->on_dev, cross_nu->on_dev, ns_cu,
      nu_moms_out->on_dev, alpha_E_out->on_dev, nu_bcorr_out->on_dev, nu_prim_moms_io->on_dev
    );
  } else {
    gk_lbo_cross_moms_1x2v_p1_ker<false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      pq, vtsq_min_self, vtsq_min_other, norm_nu_fac_cross, alpha_E_fac, mass_self, mass_other,
      *conf_r, jgeo_cu, ls_cu, lo_cu, lbo_moms_self->on_dev, prim_moms_self->on_dev,
      other_moms->on_dev, other_prim_moms->on_dev, bcorr_self->on_dev, cross_nu->on_dev, ns_cu,
      nu_moms_out->on_dev, alpha_E_out->on_dev, nu_bcorr_out->on_dev, nu_prim_moms_io->on_dev
    );
  }
}
