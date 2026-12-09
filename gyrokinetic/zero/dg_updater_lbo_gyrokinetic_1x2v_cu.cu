/* -*- c++ -*- */

// Device kernels for 1x2v p1 (serendipity conf, gkhybrid phase) gyrokinetic Lenard-Bernstein
// collisions (both identity and non-uniform velocity maps) AND mega-fused 1x2v p1
// (collisionless + LBO + block-max omega_cfl), compiled with -rdc=false for
// STACK:0, LOCAL:0, zero indirect device calls, and minimal hoisted FP64 reciprocals.
//
// Mathematical & performance architecture:
//   - The 12-mode 1x2v p1 gkhybrid basis is the exact tensor product
//       P_1(z) [2 conf modes] (x) (P_2(vpar) (x) P_1(mu)) [6 velocity modes].
//   - At the 2 Gauss-Legendre-2 conf nodes (+/-1/sqrt(3)), every P_1 basis function evaluates to
//     +/-1/sqrt(2), so forward modal -> conf-nodal is a multiply-free 1-stage Walsh-Hadamard
//     butterfly (__shfl_xor_sync, 2 lanes per phase cell, 16 cells per warp) and inverse
//     conf-nodal -> modal is its transpose scaled by 1/2.
//   - Every conf-space product in all 1x2v LBO Maxima kernels (drag + diff, vol + surf + boundary,
//     mapped + notmapped) is P_1 * P_1 -> P_1 (integrand deg <= 3), so 2-node conf GL2 is
//     algebraically exact. Both modes [0, 1] of bmag_inv are included.
//   - Every diffusion recovery surface term (both mapped and notmapped, vpar and mu) factors to
//     exact rank-2 per face (eliminating the ~250 degree-6 polynomial divisions in stock mapped
//     1x2v LBO kernels).
//   - Each CTA owns 1 configuration cell iz x a single (Tvpar=8, Tmu=8) = 64-cell velocity tile
//     using 128 threads (4 warps = 64 cells x 2 conf lanes/cell), staging the (10 x 10) velocity
//     tile + halo into ~10 KiB SMEM in one shot (no ring buffer, single __syncthreads()).
//   - Mega-fused kernel runs LBO across all 128 threads (4 warps), parks LBO RHS/CFL in SMEM,
//     then runs exact 1x2v collisionless across threads 0..63 (2 full warps, 100% warp efficiency),
//     writes combined rhs once, optionally writes cflrate, and performs block-max reduction into
//     omega_cfl_dev via atomicMax.

#include <assert.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_1x2v_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
}

#include <gkyl_gk_collisionless_1x2v_dev_priv.h>

namespace
{

enum {
  LBO_1X2V_DRAG = 0,
  LBO_1X2V_DIFF = 1,
  LBO_1X2V_VPAR = 1,
  LBO_1X2V_MU = 2,
  LBO_1X2V_TV = 8,
  LBO_1X2V_TMU = 8,
  LBO_1X2V_CELLS = LBO_1X2V_TV * LBO_1X2V_TMU, // 64 cells/CTA
  LBO_1X2V_THREADS = LBO_1X2V_CELLS * 2 // 128 threads = 4 warps = 64 cells x 2 conf lanes
};

// Exact binary64 constants matching the generated Maxima 1x2v_ser_p1 LBO kernels.
static constexpr double LBO_SQRT2 = 1.414213562373095048801688724209698079;
static constexpr double LBO_INV_SQRT2 = 0.707106781186547524400844362104849039;
static constexpr double LBO_SQRT3 = 1.732050807568877293527446341505872367;
static constexpr double LBO_HALF_SQRT3 = 0.866025403784438646763723170752936184;
static constexpr double LBO_SQRT3_2 = 1.224744871391589049098642037352945696;
static constexpr double LBO_SQRT5 = 2.236067977499789696409173668731276235;
static constexpr double LBO_INV_SQRT5 = 0.447213595499957939281834733746255247;
static constexpr double LBO_SQRT6 = 2.449489742783178098197284074705891392;
static constexpr double LBO_SQRT15 = 3.872983346207416885179265399782399611;
static constexpr double LBO_HALF_SQRT15 = 1.936491673103708442589632699891199806;
static constexpr double LBO_TENTH_SQRT15 = 0.387298334620741688517926539978239961;
static constexpr double LBO_THREE_SQRT5 = 6.708203932499369089227521006193828706;
static constexpr double LBO_THREE_HALF_SQRT2 = 2.121320343559642573202533086314547118;

// Uniform-grid (<MAP=0>) rank-2 recovery constants (p = q = 1/2).
static constexpr double LBO_VP_WD0 = 0.9375;
static constexpr double LBO_VP_WD1 = 1.190784930203603139299119359785287253; // 11*sqrt(3)/16
static constexpr double LBO_VP_WD2 = 0.670820393249936908922752100619382871; // 3*sqrt(5)/10
static constexpr double LBO_VP_WF0 = 0.433012701892219323381861585376468092; // sqrt(3)/4
static constexpr double LBO_VP_WF1 = 0.609375; // 39/64
static constexpr double LBO_VP_WF2 = 0.423607553491436221816482153107449958; // 7*sqrt(15)/64

static constexpr double LBO_MU_WD0 = 0.5625;
static constexpr double LBO_MU_WD1 = 0.541265877365274154227326981720585115; // 5*sqrt(3)/16
static constexpr double LBO_MU_WF0 = 0.433012701892219323381861585376468092; // sqrt(3)/4
static constexpr double LBO_MU_WF1 = 0.5;

// Gkeyll 12-mode 1x2v gkhybrid basis offsets for conf mode b in {0, 1} across
// the 6 velocity modes {1, vpar, mu, vpar*mu, P_2(vpar), P_2(vpar)*mu}.
__constant__ static const uint64_t LBO_1X2V_PHASE_PACKED[2] = {
  0ULL | (2ULL << 8) | (3ULL << 16) | (6ULL << 24) | (8ULL << 32) | (10ULL << 40),
  1ULL | (4ULL << 8) | (5ULL << 16) | (7ULL << 24) | (9ULL << 32) | (11ULL << 40)
};

__device__ __forceinline__ static int
lbo_phase_idx(uint64_t pmap, int v)
{
  return (int)((pmap >> (8 * v)) & 0xffULL);
}

__device__ __forceinline__ static double
lbo_shfl_xor_f64_sign(double v, int mask, uint32_t flip_sign_mask)
{
  int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), mask);
  int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), mask);
  hi = (int)((uint32_t)hi ^ flip_sign_mask);
  return __hiloint2double(hi, lo);
}

// Forward 1-stage Walsh-Hadamard transform (H_1 * c) across 2 consecutive lanes.
// lane_q == 0: c0 - c1 (xi = -1/sqrt(3)); lane_q == 1: c0 + c1 (xi = +1/sqrt(3)).
__device__ __forceinline__ static double
lbo_wht_fwd2(double v, int lane_q)
{
  return v + lbo_shfl_xor_f64_sign(v, 1, lane_q ? 0u : 0x80000000u);
}

// Inverse 1-stage Walsh-Hadamard transform ((1/2) * H_1^T * f) across 2 consecutive lanes.
// lane_q == 0: 0.5 * (f0 + f1); lane_q == 1: 0.5 * (f1 - f0).
__device__ __forceinline__ static double
lbo_wht_inv2(double v, int lane_q)
{
  return 0.5 * (v + lbo_shfl_xor_f64_sign(v, 1, lane_q ? 0x80000000u : 0u));
}

// Exact 1x2v admission predicate matching dg_lbo_gyrokinetic_drag_cu.cu / diff_cu.cu literally
// (nu_vtsq0 is at nu_prim[2] for 1x serendipity p1).
__device__ __forceinline__ static bool
lbo_1x2v_admits(
  const double *nu_sum, const double *nu_prim, const double *m2self, double vpar_max,
  double vpar_max_sq
)
{
  const double nu0 = nu_sum[0];
  const double nu_u0 = nu_prim[0];
  const double nu_vtsq0 = nu_prim[2];
  return (fabs(nu_u0 / nu0) < vpar_max) && (nu_vtsq0 > 0.0) && (nu_vtsq0 / nu0 < vpar_max_sq) &&
         (m2self[0] > 0.0);
}

// Accumulate one mapped vpar diffusion face into rh[0..5].
__device__ __forceinline__ static void
lbo_1x2v_diff_vpar_mapped_face(
  int sign_face, double a, double b, double inv_s, double inv_a, double inv_b, double inv_ja,
  double inv_jb, double c_df, double c_ff, int row_a, int row_b, int mc, int lane_q,
  const double s_f[LBO_1X2V_TV + 2][6][LBO_1X2V_TMU + 2][2], double rh[6]
)
{
  const double p = a * inv_s;
  const double q = b * inv_s;
  const double p2 = p * p;
  const double q2 = q * q;
  const double p3 = p2 * p;
  const double q3 = q2 * q;

  double df0, df1;
  {
    const double wd0 = 60.0 * p2 * q2 * inv_s;
    const double s_a = q2 * inv_a;
    const double s_b = p2 * inv_b;
    const double wa0 = -wd0 * inv_ja;
    const double wa1 = (-LBO_SQRT3 * s_a * (42.0 * p3 + 8.0 * p2 * q - 5.0 * p * q2 - q3)) * inv_ja;
    const double wa2 =
      (-LBO_INV_SQRT5 * s_a * (84.0 * p3 + 48.0 * p2 * q - 21.0 * p * q2 - 15.0 * q3)) * inv_ja;
    const double wb0 = wd0 * inv_jb;
    const double wb1 = (-LBO_SQRT3 * s_b * (42.0 * q3 + 8.0 * q2 * p - 5.0 * q * p2 - p3)) * inv_jb;
    const double wb2 =
      (LBO_INV_SQRT5 * s_b * (84.0 * q3 + 48.0 * q2 * p - 21.0 * q * p2 - 15.0 * p3)) * inv_jb;

    df0 = c_df * (wa0 * s_f[row_a][0][mc][lane_q] + wa1 * s_f[row_a][1][mc][lane_q] +
                  wa2 * s_f[row_a][4][mc][lane_q] + wb0 * s_f[row_b][0][mc][lane_q] +
                  wb1 * s_f[row_b][1][mc][lane_q] + wb2 * s_f[row_b][4][mc][lane_q]);
    df1 = c_df * (wa0 * s_f[row_a][2][mc][lane_q] + wa1 * s_f[row_a][3][mc][lane_q] +
                  wa2 * s_f[row_a][5][mc][lane_q] + wb0 * s_f[row_b][2][mc][lane_q] +
                  wb1 * s_f[row_b][3][mc][lane_q] + wb2 * s_f[row_b][5][mc][lane_q]);
  }

  double ff0, ff1;
  {
    const double wa0 = (-LBO_HALF_SQRT3 * q3 * (10.0 * p2 + 5.0 * p * q + q2)) * inv_ja;
    const double wa1 = (-1.5 * q3 * (7.0 * p2 + 5.0 * p * q + q2)) * inv_ja;
    const double wa2 = (-LBO_TENTH_SQRT15 * q3 * (14.0 * p2 + 16.0 * p * q + 5.0 * q2)) * inv_ja;
    const double wb0 = (-LBO_HALF_SQRT3 * p3 * (10.0 * q2 + 5.0 * q * p + p2)) * inv_jb;
    const double wb1 = (1.5 * p3 * (7.0 * q2 + 5.0 * q * p + p2)) * inv_jb;
    const double wb2 = (-LBO_TENTH_SQRT15 * p3 * (14.0 * q2 + 16.0 * q * p + 5.0 * p2)) * inv_jb;

    ff0 = c_ff * (wa0 * s_f[row_a][0][mc][lane_q] + wa1 * s_f[row_a][1][mc][lane_q] +
                  wa2 * s_f[row_a][4][mc][lane_q] + wb0 * s_f[row_b][0][mc][lane_q] +
                  wb1 * s_f[row_b][1][mc][lane_q] + wb2 * s_f[row_b][4][mc][lane_q]);
    ff1 = c_ff * (wa0 * s_f[row_a][2][mc][lane_q] + wa1 * s_f[row_a][3][mc][lane_q] +
                  wa2 * s_f[row_a][5][mc][lane_q] + wb0 * s_f[row_b][2][mc][lane_q] +
                  wb1 * s_f[row_b][3][mc][lane_q] + wb2 * s_f[row_b][5][mc][lane_q]);
  }

  if (sign_face < 0) {
    rh[0] -= df0;
    rh[1] -= -LBO_SQRT3 * df0 + ff0;
    rh[4] -= LBO_SQRT5 * df0 - LBO_SQRT15 * ff0;
    rh[2] -= df1;
    rh[3] -= -LBO_SQRT3 * df1 + ff1;
    rh[5] -= LBO_SQRT5 * df1 - LBO_SQRT15 * ff1;
  } else {
    rh[0] += df0;
    rh[1] += LBO_SQRT3 * df0 + ff0;
    rh[4] += LBO_SQRT5 * df0 + LBO_SQRT15 * ff0;
    rh[2] += df1;
    rh[3] += LBO_SQRT3 * df1 + ff1;
    rh[5] += LBO_SQRT5 * df1 + LBO_SQRT15 * ff1;
  }
}

// Accumulate one mapped mu diffusion face into rh[0..5].
__device__ __forceinline__ static void
lbo_1x2v_diff_mu_mapped_face(
  int sign_face, double a, double b, double inv_s, double inv_a, double inv_b, double inv_ja,
  double inv_jb, double c_df, double c_ff, int row_c, int mc_a, int mc_b, int lane_q,
  const double s_f[LBO_1X2V_TV + 2][6][LBO_1X2V_TMU + 2][2], double rh[6]
)
{
  const double p = a * inv_s;
  const double q = b * inv_s;
  const double p2 = p * p;
  const double q2 = q * q;

  const double wd0 = 9.0 * p * q * inv_s;
  const double wda0 = -wd0 * inv_ja;
  const double wda1 = (-LBO_SQRT3 * (q * inv_a) * (3.0 * p2 + 3.0 * p - 1.0)) * inv_ja;
  const double wdb0 = wd0 * inv_jb;
  const double wdb1 = (-LBO_SQRT3 * (p * inv_b) * (3.0 * q2 + 3.0 * q - 1.0)) * inv_jb;

  const double wfa0 = (-LBO_HALF_SQRT3 * q2 * (1.0 + 2.0 * p)) * inv_ja;
  const double wfa1 = (-0.5 * q2 * (3.0 + 2.0 * p)) * inv_ja;
  const double wfb0 = (-LBO_HALF_SQRT3 * p2 * (1.0 + 2.0 * q)) * inv_jb;
  const double wfb1 = (0.5 * p2 * (3.0 + 2.0 * q)) * inv_jb;

#pragma unroll
  for (int v_mode = 0; v_mode < 3; ++v_mode) {
    const int i0 = v_mode == 0 ? 0 : (v_mode == 1 ? 1 : 4);
    const int i1 = v_mode == 0 ? 2 : (v_mode == 1 ? 3 : 5);
    const double fa0 = s_f[row_c][i0][mc_a][lane_q];
    const double fa1 = s_f[row_c][i1][mc_a][lane_q];
    const double fb0 = s_f[row_c][i0][mc_b][lane_q];
    const double fb1 = s_f[row_c][i1][mc_b][lane_q];
    const double df = c_df * (wda0 * fa0 + wda1 * fa1 + wdb0 * fb0 + wdb1 * fb1);
    const double ff = c_ff * (wfa0 * fa0 + wfa1 * fa1 + wfb0 * fb0 + wfb1 * fb1);
    if (sign_face < 0) {
      rh[i0] -= df;
      rh[i1] -= -LBO_SQRT3 * df + ff;
    } else {
      rh[i0] += df;
      rh[i1] += LBO_SQRT3 * df + ff;
    }
  }
}

struct lbo_1x2v_params {
  const double *fin_d;
  double *cfl_d;
  double *rhs_d;
  const double *vmap_d;
  const double *vp_d;
  const double *jacobvel_d;
  const double *bmag_inv_d;
  const double *nu_sum_d[2];
  const double *nu_prim_d[2];
  const double *m2self_d[2];
  double dx1;
  double dx2;
  double rdv2_0;
  double rdv2_1;
  double rdv2_0_sq;
  double rdv2_1_sq;
  double mass;
  double vpar_max;
  double vpar_max_sq;
  long pa[4];
  long ja[4];
  long ca[2];
  long va[3];
  int lo[3];
  int up[3];
};

// Shared device helper: loads (10 x 10) velocity tile + halo into SMEM and evaluates
// 1x2v LBO RHS (in inverse-WHT modal form per lane_q in {0, 1}) and exact LBO CFL (on lane_q == 0).
template <bool MAPPED>
__device__ __forceinline__ static void
lbo_1x2v_tile_compute(
  const lbo_1x2v_params &prm, int iz, int r_begin, int m_begin, int tid, int lane_q, uint64_t pmap,
  double s_f[LBO_1X2V_TV + 2][6][LBO_1X2V_TMU + 2][2],
  double s_inv_jacv[LBO_1X2V_TV + 2][LBO_1X2V_TMU + 2], double s_conf[4][2],
  double s_cfl_scalars[4], int s_admits[2], bool &active_out, double rh_modal[6],
  double &cfl_lbo_out
)
{
  const int v_lo = prm.lo[LBO_1X2V_VPAR];
  const int v_hi = prm.up[LBO_1X2V_VPAR];
  const int m_lo = prm.lo[LBO_1X2V_MU];
  const int m_hi = prm.up[LBO_1X2V_MU];

  const long phase_base_conf = prm.pa[0] + (long)iz * prm.pa[1];
  const long jacv_base_conf = prm.ja[0] + (long)iz * prm.ja[1];

  // Thread 0 computes conf-space scalars + admission predicates once per CTA.
  if (tid == 0) {
    const long clinc = prm.ca[0] + (long)iz * prm.ca[1];
    const double *nu_drag = prm.nu_sum_d[LBO_1X2V_DRAG] + clinc * 2L;
    const double *nup_drag = prm.nu_prim_d[LBO_1X2V_DRAG] + clinc * 4L;
    const double *m2_drag = prm.m2self_d[LBO_1X2V_DRAG] + clinc * 2L;
    const double *nu_diff = prm.nu_sum_d[LBO_1X2V_DIFF] + clinc * 2L;
    const double *nup_diff = prm.nu_prim_d[LBO_1X2V_DIFF] + clinc * 4L;
    const double *m2_diff = prm.m2self_d[LBO_1X2V_DIFF] + clinc * 2L;
    const double *bi = prm.bmag_inv_d + clinc * 2L;

    s_admits[0] = lbo_1x2v_admits(nu_drag, nup_drag, m2_drag, prm.vpar_max, prm.vpar_max_sq) ? 1 :
                                                                                               0;
    s_admits[1] = lbo_1x2v_admits(nu_diff, nup_diff, m2_diff, prm.vpar_max, prm.vpar_max_sq) ? 1 :
                                                                                               0;

    // 2-node conf GL2 values (q=0: -1/sqrt(3), q=1: +1/sqrt(3)).
    const double nu0 = nu_drag[0], nu1 = nu_drag[1];
    const double nuu0 = nup_drag[0], nuu1 = nup_drag[1];
    const double nuvt0 = nup_diff[2], nuvt1 = nup_diff[3];
    const double bi0 = bi[0], bi1 = bi[1];

    const double nu_q0 = LBO_INV_SQRT2 * (nu0 - nu1);
    const double nu_q1 = LBO_INV_SQRT2 * (nu0 + nu1);
    const double nuu_q0 = LBO_INV_SQRT2 * (nuu0 - nuu1);
    const double nuu_q1 = LBO_INV_SQRT2 * (nuu0 + nuu1);
    const double nuvt_q0 = LBO_INV_SQRT2 * (nuvt0 - nuvt1);
    const double nuvt_q1 = LBO_INV_SQRT2 * (nuvt0 + nuvt1);
    const double bi_q0 = LBO_INV_SQRT2 * (bi0 - bi1);
    const double bi_q1 = LBO_INV_SQRT2 * (bi0 + bi1);

    s_conf[0][0] = nu_q0;
    s_conf[0][1] = nu_q1;
    s_conf[1][0] = nuu_q0;
    s_conf[1][1] = nuu_q1;
    s_conf[2][0] = nuvt_q0;
    s_conf[2][1] = nuvt_q1;
    s_conf[3][0] = 2.0 * prm.mass * bi_q0 * nuvt_q0;
    s_conf[3][1] = 2.0 * prm.mass * bi_q1 * nuvt_q1;

    s_cfl_scalars[0] = nu0;
    s_cfl_scalars[1] = nuu0;
    s_cfl_scalars[2] = nuvt0;
    s_cfl_scalars[3] = bi1 * nuvt1 + bi0 * nuvt0;
  }

  // Stage all 10x10 = 100 velocity cells (interior 8x8 + 1-cell halo in vpar & mu) using 64 pairs.
  // Loop runs 2 iterations: pass 0 loads cells 0..63, pass 1 loads cells 64..99 (warp-convergent).
  const int cell_pair = tid >> 1;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx100 = pass * LBO_1X2V_CELLS + cell_pair;
    const bool in_100 = (idx100 < 100);
    const int sv = in_100 ? (idx100 / 10) : 0;
    const int sm = in_100 ? (idx100 - sv * 10) : 0;
    const int r = r_begin - 1 + sv;
    const int imu = m_begin - 1 + sm;
    const bool valid = in_100 && (r >= v_lo) && (r <= v_hi) && (imu >= m_lo) && (imu <= m_hi);

    double fv[6];
    double inv_j = 1.0;
    if (valid) {
      const long linc = phase_base_conf + (long)r * prm.pa[2] + (long)imu * prm.pa[3];
      const double *f_ptr = prm.fin_d + linc * 12L;
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = f_ptr[lbo_phase_idx(pmap, v)];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          const long jlinc = jacv_base_conf + (long)r * prm.ja[2] + (long)imu * prm.ja[3];
          inv_j = 1.0 / __ldg(&prm.jacobvel_d[jlinc]);
        }
      }
    } else {
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = 0.0;
      }
    }

    // Warp-convergent 2-lane WHT across all 128 threads.
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      fv[v] = lbo_wht_fwd2(fv[v], lane_q);
    }
    if (in_100) {
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        s_f[sv][v][sm][lane_q] = fv[v];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          s_inv_jacv[sv][sm] = inv_j;
        }
      }
    }
  }
  __syncthreads();

  const int dv = cell_pair / LBO_1X2V_TMU;
  const int dm = cell_pair - dv * LBO_1X2V_TMU;
  const int r = r_begin + dv;
  const int imu = m_begin + dm;
  const bool active = (r <= v_hi) && (imu <= m_hi);
  active_out = active;

  const bool admits_drag = (s_admits[0] != 0);
  const bool admits_diff = (s_admits[1] != 0);

  double rh[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double cfl_lbo = 0.0;

  if (active && (admits_drag || admits_diff)) {
    const bool has_vl = (r > v_lo);
    const bool has_vr = (r < v_hi);
    const bool has_ml = (imu > m_lo);
    const bool has_mr = (imu < m_hi);

    const long vidx_c = prm.va[0] + (long)r * prm.va[1] + (long)imu * prm.va[2];
    const double vm0 = __ldg(&prm.vmap_d[vidx_c * 4L + 0]);
    const double vm1 = __ldg(&prm.vmap_d[vidx_c * 4L + 1]);
    const double vm2 = __ldg(&prm.vmap_d[vidx_c * 4L + 2]);
    const double vm3 = __ldg(&prm.vmap_d[vidx_c * 4L + 3]);
    const double vp0 = __ldg(&prm.vp_d[vidx_c * 2L + 0]);
    const double vp1 = __ldg(&prm.vp_d[vidx_c * 2L + 1]);
    const double inv_vp0 = 1.0 / vp0;
    const double inv_vp1 = 1.0 / vp1;

    // Exact 1x2v CFL rate on lane_q == 0 (matching lbo_gyrokinetic_{drag,diff}_vol_1x2v_ser_p1.c).
    if (lane_q == 0) {
      double cfl_drag = 0.0;
      if (admits_drag) {
        const double alpha0 =
          (prm.rdv2_0 * (2.0 * s_cfl_scalars[1] - 1.414213562373095 * s_cfl_scalars[0] * vm0)) /
          vp0;
        const double alpha12 = -(2.828427124746191 * s_cfl_scalars[0] * prm.rdv2_1 * vm2) / vp1;
        cfl_drag = fabs(0.8838834764831842 * alpha0) + fabs(0.5303300858899105 * alpha12);
      }
      double cfl_diff = 0.0;
      if (admits_diff) {
        const double rdv_vp0_sq4 = 4.0 / (prm.dx1 * prm.dx1 * vp0 * vp0);
        const double rdv_vp1_sq4 = 4.0 / (prm.dx2 * prm.dx2 * vp1 * vp1);
        const double fac_vp0 = s_cfl_scalars[2] * rdv_vp0_sq4;
        const double fac_mu0 = 1.4142135623730951 * s_cfl_scalars[3] * rdv_vp1_sq4 * prm.mass;
        cfl_diff = fabs(2.0 * fac_mu0 * vm2 + 6.363961030678928 * fac_vp0);
      }
      cfl_lbo = cfl_drag + cfl_diff;
    }

    const int rv = dv + 1;
    const int mc = dm + 1;

    // -------------------------------------------------------------------------
    // Drag: volume + surfvpar + surfmu
    // -------------------------------------------------------------------------
    if (admits_drag) {
      const double nu_q = s_conf[0][lane_q];
      const double nuu_q = s_conf[1][lane_q];

      // 1. drag_vol
      {
        const double fc0 = s_f[rv][0][mc][lane_q];
        const double fc1 = s_f[rv][1][mc][lane_q];
        const double fc2 = s_f[rv][2][mc][lane_q];
        const double fc3 = s_f[rv][3][mc][lane_q];
        const double fc4 = s_f[rv][4][mc][lane_q];
        const double fc5 = s_f[rv][5][mc][lane_q];

        const double a_v0 = (prm.rdv2_0 * inv_vp0) * (2.0 * nuu_q - LBO_SQRT2 * vm0 * nu_q);
        const double a_v1 = -(LBO_SQRT2 * prm.rdv2_0 * inv_vp0 * vm1) * nu_q;
        const double a_m0 = -(2.0 * LBO_SQRT2 * prm.rdv2_1 * inv_vp1 * vm2) * nu_q;
        const double a_m1 = -(2.0 * LBO_SQRT2 * prm.rdv2_1 * inv_vp1 * vm3) * nu_q;

        rh[1] += LBO_HALF_SQRT3 * (a_v0 * fc0 + a_v1 * fc1);
        rh[2] += LBO_HALF_SQRT3 * (a_m0 * fc0 + a_m1 * fc2);
        rh[3] += LBO_HALF_SQRT3 * (a_m0 * fc1 + a_m1 * fc3 + a_v0 * fc2 + a_v1 * fc3);
        rh[4] += LBO_SQRT3 * (a_v1 * fc4) + LBO_HALF_SQRT15 * (a_v0 * fc1 + a_v1 * fc0);
        rh[5] += LBO_HALF_SQRT3 * (a_m0 * fc4 + a_m1 * fc5) + LBO_SQRT3 * (a_v1 * fc5) +
                 LBO_HALF_SQRT15 * (a_v0 * fc3 + a_v1 * fc2);
      }

      // 2. drag_surfvpar
      {
        const double c_vp = 0.25 * prm.rdv2_0;
        double gl0 = 0.0, gl1 = 0.0, gr0 = 0.0, gr1 = 0.0;
        if (has_vl) {
          const double al = 2.0 * nuu_q + (-LBO_SQRT2 * vm0 + LBO_SQRT6 * vm1) * nu_q;
          double f0, f1, ivp;
          if (al > 0.0) {
            ivp = 1.0 / __ldg(&prm.vp_d[(vidx_c - prm.va[1]) * 2L + 0]);
            f0 = s_f[rv - 1][0][mc][lane_q] + LBO_SQRT3 * s_f[rv - 1][1][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv - 1][4][mc][lane_q];
            f1 = s_f[rv - 1][2][mc][lane_q] + LBO_SQRT3 * s_f[rv - 1][3][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv - 1][5][mc][lane_q];
          } else {
            ivp = inv_vp0;
            f0 = s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv][4][mc][lane_q];
            f1 = s_f[rv][2][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv][5][mc][lane_q];
          }
          const double sc = c_vp * al * ivp;
          gl0 = sc * f0;
          gl1 = sc * f1;
        }
        if (has_vr) {
          const double ar = 2.0 * nuu_q + (-LBO_SQRT2 * vm0 - LBO_SQRT6 * vm1) * nu_q;
          double f0, f1, ivp;
          if (ar > 0.0) {
            ivp = inv_vp0;
            f0 = s_f[rv][0][mc][lane_q] + LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv][4][mc][lane_q];
            f1 = s_f[rv][2][mc][lane_q] + LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv][5][mc][lane_q];
          } else {
            ivp = 1.0 / __ldg(&prm.vp_d[(vidx_c + prm.va[1]) * 2L + 0]);
            f0 = s_f[rv + 1][0][mc][lane_q] - LBO_SQRT3 * s_f[rv + 1][1][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv + 1][4][mc][lane_q];
            f1 = s_f[rv + 1][2][mc][lane_q] - LBO_SQRT3 * s_f[rv + 1][3][mc][lane_q] +
                 LBO_SQRT5 * s_f[rv + 1][5][mc][lane_q];
          }
          const double sc = c_vp * ar * ivp;
          gr0 = sc * f0;
          gr1 = sc * f1;
        }
        rh[0] += gl0 - gr0;
        rh[1] += -LBO_SQRT3 * (gl0 + gr0);
        rh[4] += LBO_SQRT5 * (gl0 - gr0);
        rh[2] += gl1 - gr1;
        rh[3] += -LBO_SQRT3 * (gl1 + gr1);
        rh[5] += LBO_SQRT5 * (gl1 - gr1);
      }

      // 3. drag_surfmu
      {
        const double c_mu = 0.5 * prm.rdv2_1;
        double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0;
        double gr0 = 0.0, gr1 = 0.0, gr2 = 0.0;
        if (has_ml) {
          const double sc = c_mu * (-LBO_SQRT2 * vm2 + LBO_SQRT6 * vm3) * nu_q * inv_vp1;
          gl0 = sc * (s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][2][mc][lane_q]);
          gl1 = sc * (s_f[rv][1][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q]);
          gl2 = sc * (s_f[rv][4][mc][lane_q] - LBO_SQRT3 * s_f[rv][5][mc][lane_q]);
        }
        if (has_mr) {
          const double inv_vp1_mr = 1.0 / __ldg(&prm.vp_d[(vidx_c + prm.va[2]) * 2L + 1]);
          const double sc = c_mu * (-LBO_SQRT2 * vm2 - LBO_SQRT6 * vm3) * nu_q * inv_vp1_mr;
          gr0 = sc * (s_f[rv][0][mc + 1][lane_q] - LBO_SQRT3 * s_f[rv][2][mc + 1][lane_q]);
          gr1 = sc * (s_f[rv][1][mc + 1][lane_q] - LBO_SQRT3 * s_f[rv][3][mc + 1][lane_q]);
          gr2 = sc * (s_f[rv][4][mc + 1][lane_q] - LBO_SQRT3 * s_f[rv][5][mc + 1][lane_q]);
        }
        rh[0] += gl0 - gr0;
        rh[2] += -LBO_SQRT3 * (gl0 + gr0);
        rh[1] += gl1 - gr1;
        rh[3] += -LBO_SQRT3 * (gl1 + gr1);
        rh[4] += gl2 - gr2;
        rh[5] += -LBO_SQRT3 * (gl2 + gr2);
      }
    }

    // -------------------------------------------------------------------------
    // Diffusion: volume + surfvpar + surfmu
    // -------------------------------------------------------------------------
    if (admits_diff) {
      const double inv_vp0_sq = inv_vp0 * inv_vp0;
      const double inv_vp1_sq = inv_vp1 * inv_vp1;
      const double nuvtsq_q = s_conf[2][lane_q];
      const double conffac_q = s_conf[3][lane_q];

      // 1. diff_vol
      {
        const double c_vp_vol = (prm.rdv2_0_sq * inv_vp0_sq) * LBO_THREE_SQRT5 * nuvtsq_q;
        const double c_mu_vol =
          (prm.rdv2_1_sq * inv_vp1_sq) * (LBO_THREE_HALF_SQRT2 * vm3) * conffac_q;
        rh[2] += c_mu_vol * s_f[rv][0][mc][lane_q];
        rh[3] += c_mu_vol * s_f[rv][1][mc][lane_q];
        rh[4] += c_vp_vol * s_f[rv][0][mc][lane_q];
        rh[5] += c_mu_vol * s_f[rv][4][mc][lane_q] + c_vp_vol * s_f[rv][2][mc][lane_q];
      }

      // 2. diff_surfvpar
      if constexpr (!MAPPED) {
        const double c_vp = prm.rdv2_0_sq * nuvtsq_q;
        if (has_vl) {
#pragma unroll
          for (int m_mode = 0; m_mode < 2; ++m_mode) {
            const int i0 = m_mode == 0 ? 0 : 2;
            const int i1 = m_mode == 0 ? 1 : 3;
            const int i2 = m_mode == 0 ? 4 : 5;
            const double fc0 = s_f[rv][i0][mc][lane_q];
            const double fc1 = s_f[rv][i1][mc][lane_q];
            const double fc2 = s_f[rv][i2][mc][lane_q];
            const double fl0 = s_f[rv - 1][i0][mc][lane_q];
            const double fl1 = s_f[rv - 1][i1][mc][lane_q];
            const double fl2 = s_f[rv - 1][i2][mc][lane_q];
            const double df = c_vp * (LBO_VP_WD0 * (fc0 - fl0) - LBO_VP_WD1 * (fl1 + fc1) +
                                      LBO_VP_WD2 * (fc2 - fl2));
            const double ff = c_vp * (-LBO_VP_WF0 * (fl0 + fc0) + LBO_VP_WF1 * (fc1 - fl1) -
                                      LBO_VP_WF2 * (fl2 + fc2));
            rh[i0] -= df;
            rh[i1] -= -LBO_SQRT3 * df + ff;
            rh[i2] -= LBO_SQRT5 * df - LBO_SQRT15 * ff;
          }
        } else {
          const double c_w = -LBO_HALF_SQRT3 * c_vp;
          const double ff0 = c_w * (s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][4][mc][lane_q]);
          const double ff1 = c_w * (s_f[rv][2][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][5][mc][lane_q]);
          rh[1] -= ff0;
          rh[4] -= -LBO_SQRT15 * ff0;
          rh[3] -= ff1;
          rh[5] -= -LBO_SQRT15 * ff1;
        }
        if (has_vr) {
#pragma unroll
          for (int m_mode = 0; m_mode < 2; ++m_mode) {
            const int i0 = m_mode == 0 ? 0 : 2;
            const int i1 = m_mode == 0 ? 1 : 3;
            const int i2 = m_mode == 0 ? 4 : 5;
            const double fc0 = s_f[rv][i0][mc][lane_q];
            const double fc1 = s_f[rv][i1][mc][lane_q];
            const double fc2 = s_f[rv][i2][mc][lane_q];
            const double fr0 = s_f[rv + 1][i0][mc][lane_q];
            const double fr1 = s_f[rv + 1][i1][mc][lane_q];
            const double fr2 = s_f[rv + 1][i2][mc][lane_q];
            const double df = c_vp * (LBO_VP_WD0 * (fr0 - fc0) - LBO_VP_WD1 * (fc1 + fr1) +
                                      LBO_VP_WD2 * (fr2 - fc2));
            const double ff = c_vp * (-LBO_VP_WF0 * (fc0 + fr0) + LBO_VP_WF1 * (fr1 - fc1) -
                                      LBO_VP_WF2 * (fc2 + fr2));
            rh[i0] += df;
            rh[i1] += LBO_SQRT3 * df + ff;
            rh[i2] += LBO_SQRT5 * df + LBO_SQRT15 * ff;
          }
        } else {
          const double c_w = -LBO_HALF_SQRT3 * c_vp;
          const double ff0 = c_w * (s_f[rv][0][mc][lane_q] + LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][4][mc][lane_q]);
          const double ff1 = c_w * (s_f[rv][2][mc][lane_q] + LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][5][mc][lane_q]);
          rh[1] += ff0;
          rh[4] += LBO_SQRT15 * ff0;
          rh[3] += ff1;
          rh[5] += LBO_SQRT15 * ff1;
        }
      } else {
        const double dvc_vp = LBO_SQRT6 * vm1;
        const double inv_dvc = 1.0 / dvc_vp;
        const double inv_jc = s_inv_jacv[rv][mc];
        const long jlinc_c = jacv_base_conf + (long)r * prm.ja[2] + (long)imu * prm.ja[3];
        const double jc = __ldg(&prm.jacobvel_d[jlinc_c]);
        const double c_df = (vp1 * prm.rdv2_0) * nuvtsq_q;
        const double c_ff = (jc * inv_vp0_sq * prm.rdv2_0_sq) * nuvtsq_q;

        if (has_vl) {
          const double dvl_vp = LBO_SQRT6 * __ldg(&prm.vmap_d[(vidx_c - prm.va[1]) * 4L + 1]);
          lbo_1x2v_diff_vpar_mapped_face(
            -1, dvl_vp, dvc_vp, 1.0 / (dvl_vp + dvc_vp), 1.0 / dvl_vp, inv_dvc,
            s_inv_jacv[rv - 1][mc], inv_jc, c_df, c_ff, rv - 1, rv, mc, lane_q, s_f, rh
          );
        } else {
          const double c_w = -LBO_HALF_SQRT3 * (inv_vp0_sq * prm.rdv2_0_sq * nuvtsq_q);
          const double ff0 = c_w * (s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][4][mc][lane_q]);
          const double ff1 = c_w * (s_f[rv][2][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][5][mc][lane_q]);
          rh[1] -= ff0;
          rh[4] -= -LBO_SQRT15 * ff0;
          rh[3] -= ff1;
          rh[5] -= -LBO_SQRT15 * ff1;
        }
        if (has_vr) {
          const double dvr_vp = LBO_SQRT6 * __ldg(&prm.vmap_d[(vidx_c + prm.va[1]) * 4L + 1]);
          lbo_1x2v_diff_vpar_mapped_face(
            1, dvc_vp, dvr_vp, 1.0 / (dvc_vp + dvr_vp), inv_dvc, 1.0 / dvr_vp, inv_jc,
            s_inv_jacv[rv + 1][mc], c_df, c_ff, rv, rv + 1, mc, lane_q, s_f, rh
          );
        } else {
          const double c_w = -LBO_HALF_SQRT3 * (inv_vp0_sq * prm.rdv2_0_sq * nuvtsq_q);
          const double ff0 = c_w * (s_f[rv][0][mc][lane_q] + LBO_SQRT3 * s_f[rv][1][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][4][mc][lane_q]);
          const double ff1 = c_w * (s_f[rv][2][mc][lane_q] + LBO_SQRT3 * s_f[rv][3][mc][lane_q] +
                                    LBO_SQRT5 * s_f[rv][5][mc][lane_q]);
          rh[1] += ff0;
          rh[4] += LBO_SQRT15 * ff0;
          rh[3] += ff1;
          rh[5] += LBO_SQRT15 * ff1;
        }
      }

      // 3. diff_surfmu
      {
        const double mu_l = LBO_INV_SQRT2 * vm2 - LBO_SQRT3_2 * vm3;
        const double mu_r = LBO_INV_SQRT2 * vm2 + LBO_SQRT3_2 * vm3;
        if constexpr (!MAPPED) {
          const double c_ml = (mu_l * prm.rdv2_1_sq) * conffac_q;
          const double c_mr = (mu_r * prm.rdv2_1_sq) * conffac_q;
          if (has_ml) {
#pragma unroll
            for (int v_mode = 0; v_mode < 3; ++v_mode) {
              const int i0 = v_mode == 0 ? 0 : (v_mode == 1 ? 1 : 4);
              const int i1 = v_mode == 0 ? 2 : (v_mode == 1 ? 3 : 5);
              const double fc0 = s_f[rv][i0][mc][lane_q];
              const double fc1 = s_f[rv][i1][mc][lane_q];
              const double fl0 = s_f[rv][i0][mc - 1][lane_q];
              const double fl1 = s_f[rv][i1][mc - 1][lane_q];
              const double df = c_ml * (LBO_MU_WD0 * (fc0 - fl0) - LBO_MU_WD1 * (fl1 + fc1));
              const double ff = c_ml * (-LBO_MU_WF0 * (fl0 + fc0) + LBO_MU_WF1 * (fc1 - fl1));
              rh[i0] -= df;
              rh[i1] -= -LBO_SQRT3 * df + ff;
            }
          } else {
            const double c_w = -LBO_HALF_SQRT3 * c_ml;
            rh[2] -= c_w * (s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][2][mc][lane_q]);
            rh[3] -= c_w * (s_f[rv][1][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q]);
            rh[5] -= c_w * (s_f[rv][4][mc][lane_q] - LBO_SQRT3 * s_f[rv][5][mc][lane_q]);
          }
          if (has_mr) {
#pragma unroll
            for (int v_mode = 0; v_mode < 3; ++v_mode) {
              const int i0 = v_mode == 0 ? 0 : (v_mode == 1 ? 1 : 4);
              const int i1 = v_mode == 0 ? 2 : (v_mode == 1 ? 3 : 5);
              const double fc0 = s_f[rv][i0][mc][lane_q];
              const double fc1 = s_f[rv][i1][mc][lane_q];
              const double fr0 = s_f[rv][i0][mc + 1][lane_q];
              const double fr1 = s_f[rv][i1][mc + 1][lane_q];
              const double df = c_mr * (LBO_MU_WD0 * (fr0 - fc0) - LBO_MU_WD1 * (fc1 + fr1));
              const double ff = c_mr * (-LBO_MU_WF0 * (fc0 + fr0) + LBO_MU_WF1 * (fr1 - fc1));
              rh[i0] += df;
              rh[i1] += LBO_SQRT3 * df + ff;
            }
          } else {
            const double c_w = -LBO_HALF_SQRT3 * c_mr;
            rh[2] += c_w * (s_f[rv][0][mc][lane_q] + LBO_SQRT3 * s_f[rv][2][mc][lane_q]);
            rh[3] += c_w * (s_f[rv][1][mc][lane_q] + LBO_SQRT3 * s_f[rv][3][mc][lane_q]);
            rh[5] += c_w * (s_f[rv][4][mc][lane_q] + LBO_SQRT3 * s_f[rv][5][mc][lane_q]);
          }
        } else {
          const double dmc_mu = LBO_SQRT6 * vm3;
          const double inv_dmc = 1.0 / dmc_mu;
          const double inv_jc = s_inv_jacv[rv][mc];
          const long jlinc_c = jacv_base_conf + (long)r * prm.ja[2] + (long)imu * prm.ja[3];
          const double jc = __ldg(&prm.jacobvel_d[jlinc_c]);
          const double c_df_base = (vp0 * prm.rdv2_1) * conffac_q;
          const double c_ff_base = (jc * inv_vp1_sq * prm.rdv2_1_sq) * conffac_q;

          if (has_ml) {
            const double dml_mu = LBO_SQRT6 * __ldg(&prm.vmap_d[(vidx_c - prm.va[2]) * 4L + 3]);
            lbo_1x2v_diff_mu_mapped_face(
              -1, dml_mu, dmc_mu, 1.0 / (dml_mu + dmc_mu), 1.0 / dml_mu, inv_dmc,
              s_inv_jacv[rv][mc - 1], inv_jc, c_df_base * mu_l, c_ff_base * mu_l, rv, mc - 1, mc,
              lane_q, s_f, rh
            );
          } else {
            const double c_w = -LBO_HALF_SQRT3 * (mu_l * inv_vp1_sq * prm.rdv2_1_sq * conffac_q);
            rh[2] -= c_w * (s_f[rv][0][mc][lane_q] - LBO_SQRT3 * s_f[rv][2][mc][lane_q]);
            rh[3] -= c_w * (s_f[rv][1][mc][lane_q] - LBO_SQRT3 * s_f[rv][3][mc][lane_q]);
            rh[5] -= c_w * (s_f[rv][4][mc][lane_q] - LBO_SQRT3 * s_f[rv][5][mc][lane_q]);
          }
          if (has_mr) {
            const double dmr_mu = LBO_SQRT6 * __ldg(&prm.vmap_d[(vidx_c + prm.va[2]) * 4L + 3]);
            lbo_1x2v_diff_mu_mapped_face(
              1, dmc_mu, dmr_mu, 1.0 / (dmc_mu + dmr_mu), inv_dmc, 1.0 / dmr_mu, inv_jc,
              s_inv_jacv[rv][mc + 1], c_df_base * mu_r, c_ff_base * mu_r, rv, mc, mc + 1, lane_q,
              s_f, rh
            );
          } else {
            const double c_w = -LBO_HALF_SQRT3 * (mu_r * inv_vp1_sq * prm.rdv2_1_sq * conffac_q);
            rh[2] += c_w * (s_f[rv][0][mc][lane_q] + LBO_SQRT3 * s_f[rv][2][mc][lane_q]);
            rh[3] += c_w * (s_f[rv][1][mc][lane_q] + LBO_SQRT3 * s_f[rv][3][mc][lane_q]);
            rh[5] += c_w * (s_f[rv][4][mc][lane_q] + LBO_SQRT3 * s_f[rv][5][mc][lane_q]);
          }
        }
      }
    }
  }

  // Warp-convergent inverse 2-lane WHT -> modal increment per (lane_q, v=0..5).
#pragma unroll
  for (int v = 0; v < 6; ++v) {
    rh_modal[v] = lbo_wht_inv2(rh[v], lane_q);
  }
  cfl_lbo_out = cfl_lbo;
}

// Standalone 1x2v p1 LBO kernel (accumulates onto rhs and cflrate).
template <bool MAPPED>
__global__
__launch_bounds__(LBO_1X2V_THREADS, 4) static void dg_up_lbo_gk_1x2v_wht_cu_ker(lbo_1x2v_params prm)
{
  __shared__ double s_f[LBO_1X2V_TV + 2][6][LBO_1X2V_TMU + 2][2];
  __shared__ double s_inv_jacv[LBO_1X2V_TV + 2][LBO_1X2V_TMU + 2];
  __shared__ double s_conf[4][2];
  __shared__ double s_cfl_scalars[4];
  __shared__ int s_admits[2];

  const int iz = prm.lo[0] + (int)blockIdx.x;
  const int r_begin = prm.lo[LBO_1X2V_VPAR] + (int)blockIdx.y * LBO_1X2V_TV;
  const int m_begin = prm.lo[LBO_1X2V_MU] + (int)blockIdx.z * LBO_1X2V_TMU;

  const int tid = (int)threadIdx.x;
  const int lane_q = tid & 1;
  const int cell_pair = tid >> 1;
  const uint64_t pmap = LBO_1X2V_PHASE_PACKED[lane_q];

  bool active = false;
  double rh_modal[6];
  double cfl_lbo = 0.0;
  lbo_1x2v_tile_compute<MAPPED>(
    prm, iz, r_begin, m_begin, tid, lane_q, pmap, s_f, s_inv_jacv, s_conf, s_cfl_scalars, s_admits,
    active, rh_modal, cfl_lbo
  );

  if (active) {
    const int dv = cell_pair / LBO_1X2V_TMU;
    const int dm = cell_pair - dv * LBO_1X2V_TMU;
    const int r = r_begin + dv;
    const int imu = m_begin + dm;
    const long linc =
      prm.pa[0] + (long)iz * prm.pa[1] + (long)r * prm.pa[2] + (long)imu * prm.pa[3];
    if (lane_q == 0) {
      prm.cfl_d[linc] += cfl_lbo;
    }
    double *rhs_cell = prm.rhs_d + linc * 12L;
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      rhs_cell[lbo_phase_idx(pmap, v)] += rh_modal[v];
    }
  }
}

// Mega-fused 1x2v p1 collisionless + LBO + block-max omega_cfl kernel.
struct cless_lbo_1x2v_params {
  gk_cless_1x2v_inl::gk_cless_1x2v_dev_args cless;
  lbo_1x2v_params lbo;
  double *omega_cfl_d;
  int ext_lo[3]; // Lower/upper bounds of the extended phase range (ghost layers).
  int ext_up[3];
  uint8_t write_cflrate;
};

template <bool MAPPED>
__global__
__launch_bounds__(LBO_1X2V_THREADS, 2) static void gk_cless_lbo_fused_1x2v_cu_ker(
  cless_lbo_1x2v_params P
)
{
  __shared__ double s_f[LBO_1X2V_TV + 2][6][LBO_1X2V_TMU + 2][2];
  __shared__ double s_inv_jacv[LBO_1X2V_TV + 2][LBO_1X2V_TMU + 2];
  __shared__ double s_conf[4][2];
  __shared__ double s_cfl_scalars[4];
  __shared__ int s_admits[2];
  __shared__ gk_cless_1x2v_inl::gk_cless_1x2v_conf_cache s_cc;
  __shared__ double s_lbo_rhs[LBO_1X2V_CELLS][12];
  __shared__ double s_lbo_cfl[LBO_1X2V_CELLS];
  __shared__ double s_warp_max[2];

  const int iz = P.lbo.lo[0] + (int)blockIdx.x;
  const int r_begin = P.lbo.lo[LBO_1X2V_VPAR] + (int)blockIdx.y * LBO_1X2V_TV;
  const int m_begin = P.lbo.lo[LBO_1X2V_MU] + (int)blockIdx.z * LBO_1X2V_TMU;

  const int tid = (int)threadIdx.x;
  const int lane_q = tid & 1;
  const int cell_pair = tid >> 1;
  const uint64_t pmap = LBO_1X2V_PHASE_PACKED[lane_q];

  if (tid == 1) {
    gk_cless_1x2v_inl::load_conf_cache(P.cless, iz, s_cc);
  }

  // Phase 1: LBO across all 128 threads (4 warps).
  bool active_lbo = false;
  double rh_modal[6];
  double cfl_lbo = 0.0;
  lbo_1x2v_tile_compute<MAPPED>(
    P.lbo, iz, r_begin, m_begin, tid, lane_q, pmap, s_f, s_inv_jacv, s_conf, s_cfl_scalars,
    s_admits, active_lbo, rh_modal, cfl_lbo
  );

  if (active_lbo) {
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      s_lbo_rhs[cell_pair][lbo_phase_idx(pmap, v)] = rh_modal[v];
    }
    if (lane_q == 0) {
      s_lbo_cfl[cell_pair] = cfl_lbo;
    }
  }
  __syncthreads();

  // Phase 2: Collisionless + combine + store + block-max omega_cfl across threads 0..63 (2 full warps).
  if (tid < LBO_1X2V_CELLS) {
    const int dv = tid / LBO_1X2V_TMU;
    const int dm = tid - dv * LBO_1X2V_TMU;
    const int ivp = r_begin + dv;
    const int imu = m_begin + dm;
    double cfl_total = 0.0;

    if (ivp <= P.lbo.up[LBO_1X2V_VPAR] && imu <= P.lbo.up[LBO_1X2V_MU]) {
      double out[12] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      double cfl_cless =
        gk_cless_1x2v_inl::eval_cell(P.cless, s_cc, P.lbo.fin_d, iz, ivp, imu, 0.0, out);

      if (P.cless.scale_fac != 1.0) {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
          out[k] *= P.cless.scale_fac;
        }
        cfl_cless *= P.cless.scale_fac;
      }

      const long linc = gk_cless_1x2v_inl::eval_ridx3(P.cless.phase_r, iz, ivp, imu);
      double *rhs_cell = P.lbo.rhs_d + linc * 12L;
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        rhs_cell[k] = out[k] + s_lbo_rhs[tid][k];
      }

      cfl_total = cfl_cless + s_lbo_cfl[tid];
      if (P.write_cflrate) {
        P.lbo.cfl_d[linc] = cfl_total;
      }

      // Zero every ghost cell of rhs (and cflrate if written) adjacent to this cell, in z,
      // vpar, mu and their corners, so that gkyl_array_clear(rhs, 0.0) (and
      // gkyl_array_clear(cflrate, 0.0)) can be skipped exactly: together the boundary cells of
      // phase_range cover the whole extended range. Interior cells skip the loops.
      const int zg_lo = (iz == P.lbo.lo[0]) ? P.ext_lo[0] : iz;
      const int zg_up = (iz == P.lbo.up[0]) ? P.ext_up[0] : iz;
      const int vg_lo = (ivp == P.lbo.lo[LBO_1X2V_VPAR]) ? P.ext_lo[LBO_1X2V_VPAR] : ivp;
      const int vg_up = (ivp == P.lbo.up[LBO_1X2V_VPAR]) ? P.ext_up[LBO_1X2V_VPAR] : ivp;
      const int mg_lo = (imu == P.lbo.lo[LBO_1X2V_MU]) ? P.ext_lo[LBO_1X2V_MU] : imu;
      const int mg_up = (imu == P.lbo.up[LBO_1X2V_MU]) ? P.ext_up[LBO_1X2V_MU] : imu;
      if (zg_lo != zg_up || vg_lo != vg_up || mg_lo != mg_up) {
        for (int izg = zg_lo; izg <= zg_up; ++izg) {
          for (int ivg = vg_lo; ivg <= vg_up; ++ivg) {
            for (int img = mg_lo; img <= mg_up; ++img) {
              if (izg == iz && ivg == ivp && img == imu) {
                continue;
              }
              const long glinc = gk_cless_1x2v_inl::eval_ridx3(P.cless.phase_r, izg, ivg, img);
              double *grhs = P.lbo.rhs_d + glinc * 12L;
#pragma unroll
              for (int k = 0; k < 12; ++k) {
                grhs[k] = 0.0;
              }
              if (P.write_cflrate) {
                P.lbo.cfl_d[glinc] = 0.0;
              }
            }
          }
        }
      }
    }

    // 2-warp (64-thread) max reduction into P.omega_cfl_d.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      int lo = __shfl_down_sync(0xffffffffu, __double2loint(cfl_total), offset);
      int hi = __shfl_down_sync(0xffffffffu, __double2hiint(cfl_total), offset);
      double other = __hiloint2double(hi, lo);
      cfl_total = fmax(cfl_total, other);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
      s_warp_max[warp] = cfl_total;
    }
  }
  __syncthreads();

  if (tid == 0) {
    double cta_max = fmax(s_warp_max[0], s_warp_max[1]);
    gk_cless_1x2v_inl::atomic_max_double(P.omega_cfl_d, cta_max);
  }
}

template <bool MAPPED>
static void
dg_up_lbo_gk_1x2v_advance_cu(
  struct dg_updater_lbo_gyrokinetic *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (update_rng->volume <= 0) {
    return;
  }

  const int nvpar = gkyl_range_shape(update_rng, LBO_1X2V_VPAR);
  const int nmu = gkyl_range_shape(update_rng, LBO_1X2V_MU);
  if (nvpar < 2 || nmu < 2) {
    struct timespec wst = gkyl_wall_clock();
    gkyl_hyper_dg_advance(up->coll.drag, update_rng, fin, cflrate, rhs);
    up->coll.drag_tm += gkyl_time_diff_now_sec(wst);
    wst = gkyl_wall_clock();
    gkyl_hyper_dg_advance(up->coll.diff, update_rng, fin, cflrate, rhs);
    up->coll.diff_tm += gkyl_time_diff_now_sec(wst);
    return;
  }

  assert(fin->ncomp == 12 && rhs->ncomp == 12 && cflrate->ncomp == 1);

  const int nz = gkyl_range_shape(update_rng, 0);
  const int nv_tiles = (nvpar + LBO_1X2V_TV - 1) / LBO_1X2V_TV;
  const int nm_tiles = (nmu + LBO_1X2V_TMU - 1) / LBO_1X2V_TMU;

  lbo_1x2v_params prm = {};
  prm.fin_d = (const double *)fin->data;
  prm.cfl_d = (double *)cflrate->data;
  prm.rhs_d = (double *)rhs->data;
  prm.vmap_d = (const double *)up->inp_3x2v.vmap->data;
  prm.vp_d = (const double *)up->inp_3x2v.vmap_prime->data;
  prm.jacobvel_d = (const double *)up->inp_3x2v.jacobvel->data;
  prm.bmag_inv_d = (const double *)up->inp_3x2v.bmag_inv->data;
  prm.nu_sum_d[0] = (const double *)up->inp_3x2v.nu_sum[0]->data;
  prm.nu_sum_d[1] = (const double *)up->inp_3x2v.nu_sum[1]->data;
  prm.nu_prim_d[0] = (const double *)up->inp_3x2v.nu_prim_moms_sum[0]->data;
  prm.nu_prim_d[1] = (const double *)up->inp_3x2v.nu_prim_moms_sum[1]->data;
  prm.m2self_d[0] = (const double *)up->inp_3x2v.m2self[0]->data;
  prm.m2self_d[1] = (const double *)up->inp_3x2v.m2self[1]->data;
  prm.dx1 = up->grid.dx[LBO_1X2V_VPAR];
  prm.dx2 = up->grid.dx[LBO_1X2V_MU];
  prm.rdv2_0 = 2.0 / prm.dx1;
  prm.rdv2_1 = 2.0 / prm.dx2;
  prm.rdv2_0_sq = prm.rdv2_0 * prm.rdv2_0;
  prm.rdv2_1_sq = prm.rdv2_1 * prm.rdv2_1;
  prm.mass = up->inp_3x2v.mass;
  prm.vpar_max = up->inp_3x2v.vpar_max;
  prm.vpar_max_sq = up->inp_3x2v.vpar_max_sq;
  for (int i = 0; i < 4; ++i) {
    prm.pa[i] = update_rng->ac[i];
    prm.ja[i] = up->inp_3x2v.jacobvel_range.ac[i];
  }
  for (int i = 0; i < 2; ++i) {
    prm.ca[i] = up->inp_3x2v.conf_range.ac[i];
  }
  for (int i = 0; i < 3; ++i) {
    prm.va[i] = up->inp_3x2v.vel_range.ac[i];
    prm.lo[i] = update_rng->lower[i];
    prm.up[i] = update_rng->upper[i];
  }

  struct timespec wst = gkyl_wall_clock();
  dim3 grid_dim((unsigned int)nz, (unsigned int)nv_tiles, (unsigned int)nm_tiles);
  dg_up_lbo_gk_1x2v_wht_cu_ker<MAPPED>
    <<<grid_dim, LBO_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(prm);
  up->coll.drag_tm += gkyl_time_diff_now_sec(wst);
}

} // namespace

extern "C" dg_updater_lbo_gyrokinetic_advance_t
gkyl_dg_updater_lbo_gyrokinetic_1x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range,
  const struct gkyl_dg_lbo_gyrokinetic_drag_auxfields *drag_inp,
  const struct gkyl_dg_lbo_gyrokinetic_diff_auxfields *diff_inp, double mass,
  const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map,
  struct dg_updater_lbo_gyrokinetic_3x2v_inp *inp
)
{
  if (cbasis->ndim != 1 || pbasis->ndim != 3 || cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY ||
      cbasis->poly_order != 1 || pbasis->b_type != GKYL_BASIS_MODAL_GKHYBRID ||
      pbasis->num_basis != 12) {
    return 0;
  }

  assert(
    vel_map->vmap->ncomp == 4 && vel_map->vmap_prime->ncomp == 2 && vel_map->jacobvel->ncomp == 1
  );
  assert(
    gk_geom->geo_corn.bmag_inv->ncomp == 2 && drag_inp->nuSum->ncomp == 2 &&
    diff_inp->nuSum->ncomp == 2 && drag_inp->nuPrimMomsSum->ncomp == 4 &&
    diff_inp->nuPrimMomsSum->ncomp == 4 && drag_inp->m2self->ncomp == 2 &&
    diff_inp->m2self->ncomp == 2
  );

  inp->conf_range = *conf_range;
  inp->vel_range = vel_map->local_vel;
  inp->jacobvel_range = vel_map->local;
  inp->vmap = vel_map->vmap;
  inp->vmap_prime = vel_map->vmap_prime;
  inp->jacobvel = vel_map->jacobvel;
  inp->bmag_inv = gk_geom->geo_corn.bmag_inv;
  inp->nu_sum[LBO_1X2V_DRAG] = drag_inp->nuSum;
  inp->nu_sum[LBO_1X2V_DIFF] = diff_inp->nuSum;
  inp->nu_prim_moms_sum[LBO_1X2V_DRAG] = drag_inp->nuPrimMomsSum;
  inp->nu_prim_moms_sum[LBO_1X2V_DIFF] = diff_inp->nuPrimMomsSum;
  inp->m2self[LBO_1X2V_DRAG] = drag_inp->m2self;
  inp->m2self[LBO_1X2V_DIFF] = diff_inp->m2self;
  inp->mass = mass;
  // Exact admission bounds of the drag and diffusion equations (vbounds = [vpar_lo, mu_lo, vpar_up, mu_up]).
  inp->vpar_max = GKYL_MAX2(fabs(vel_map->vbounds[0]), vel_map->vbounds[2]);
  inp->vpar_max_sq = inp->vpar_max * inp->vpar_max;
  inp->num_cbasis = cbasis->num_basis;

  return vel_map->is_identity ? dg_up_lbo_gk_1x2v_advance_cu<false> :
                                dg_up_lbo_gk_1x2v_advance_cu<true>;
}

extern "C" void
gkyl_gk_cless_lbo_fused_1x2v_advance_cu(
  const struct gkyl_gk_cless_lbo_fused_1x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs,
  double *omega_cfl_dev
)
{
  gkyl_cu_check_capture(cudaMemsetAsync(omega_cfl_dev, 0, sizeof(double), gkyl_cu_active_stream()));
  if (inp->cless.phase_range.volume <= 0) {
    return;
  }

  const struct gkyl_range *pr = &inp->cless.phase_range;
  const int nz = gkyl_range_shape(pr, 0);
  const int nvpar = gkyl_range_shape(pr, LBO_1X2V_VPAR);
  const int nmu = gkyl_range_shape(pr, LBO_1X2V_MU);
  assert(nvpar >= 2 && nmu >= 2);
  assert(fin->ncomp == 12 && rhs->ncomp == 12);

  cless_lbo_1x2v_params P = {};

  // Collisionless params.
  P.cless.phi = (const double *)phi->data;
  P.cless.bmag = (const double *)inp->cless.gk_geom->geo_corn.bmag->data;
  P.cless.dcbB = (const double *)inp->cless.gk_geom->geo_int.dualcurlbhatoverB->data;
  P.cless.B3B = (const double *)inp->cless.gk_geom->geo_int.B3overB->data;
  P.cless.biJB = (const double *)inp->cless.gk_geom->geo_int.bioverJB->data;
  P.cless.dgs = (const struct gkyl_dg_surf_geom *)inp->cless.dg_geom->surf_geom[0]->data;
  P.cless.gkdgs = (const struct gkyl_gk_dg_surf_geom *)inp->cless.gk_dg_geom->surf_geom[0]->data;
  P.cless.dgv = (const struct gkyl_dg_vol_geom *)inp->cless.dg_geom->vol_geom->data;
  P.cless.gkdgv = (const struct gkyl_gk_dg_vol_geom *)inp->cless.gk_dg_geom->vol_geom->data;
  P.cless.dgs_ncomp =
    (int)(inp->cless.dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_dg_surf_geom));
  P.cless.gkdgs_ncomp =
    (int)(inp->cless.gk_dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));
  P.cless.dgv_ncomp = (int)(inp->cless.dg_geom->vol_geom->esznc / sizeof(struct gkyl_dg_vol_geom));
  P.cless.gkdgv_ncomp =
    (int)(inp->cless.gk_dg_geom->vol_geom->esznc / sizeof(struct gkyl_gk_dg_vol_geom));

  P.cless.vmap = (const double *)inp->cless.vel_map->vmap->data;
  P.cless.vmap_sq = (const double *)inp->cless.vel_map->vmap_sq->data;
  P.cless.vmap_prime = (const double *)inp->cless.vel_map->vmap_prime->data;
  P.cless.vmap_ncomp = (int)inp->cless.vel_map->vmap->ncomp;
  P.cless.vmap_sq_ncomp = (int)inp->cless.vel_map->vmap_sq->ncomp;
  P.cless.vmap_prime_ncomp = (int)inp->cless.vel_map->vmap_prime->ncomp;

  P.cless.conf_r = gk_cless_1x2v_inl::pack_ridx1(inp->cless.conf_range);
  P.cless.dgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->cless.dg_geom->range);
  P.cless.gkdgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->cless.gk_dg_geom->range);
  P.cless.vel_r = gk_cless_1x2v_inl::pack_ridx2(inp->cless.vel_map->local_vel);
  P.cless.phase_r = gk_cless_1x2v_inl::pack_ridx3(*pr);

  for (int d = 0; d < 3; ++d) {
    P.cless.lo[d] = pr->lower[d];
    P.cless.up[d] = pr->upper[d];
    P.cless.dx[d] = inp->cless.phase_grid.dx[d];
  }
  P.cless.q = inp->cless.charge;
  P.cless.m = inp->cless.mass;
  P.cless.scale_fac = inp->cless.scale_fac;
  P.cless.zero_flux_lo = inp->cless.zero_flux_lo ? 1u : 0u;
  P.cless.zero_flux_up = inp->cless.zero_flux_up ? 1u : 0u;
  P.cless.phys_upper_z = (pr->upper[0] == inp->cless.phase_grid.cells[0]) ? 1u : 0u;

  // LBO params.
  P.lbo.fin_d = (const double *)fin->data;
  P.lbo.cfl_d = cflrate ? (double *)cflrate->data : nullptr;
  P.lbo.rhs_d = (double *)rhs->data;
  P.lbo.vmap_d = P.cless.vmap;
  P.lbo.vp_d = P.cless.vmap_prime;
  P.lbo.jacobvel_d = (const double *)inp->cless.vel_map->jacobvel->data;
  P.lbo.bmag_inv_d = (const double *)inp->cless.gk_geom->geo_corn.bmag_inv->data;
  P.lbo.nu_sum_d[0] = (const double *)inp->nu_sum->data;
  P.lbo.nu_sum_d[1] = P.lbo.nu_sum_d[0];
  P.lbo.nu_prim_d[0] = (const double *)inp->nu_prim_moms_sum->data;
  P.lbo.nu_prim_d[1] = P.lbo.nu_prim_d[0];
  P.lbo.m2self_d[0] = (const double *)inp->m2self->data;
  P.lbo.m2self_d[1] = P.lbo.m2self_d[0];
  P.lbo.dx1 = inp->cless.phase_grid.dx[LBO_1X2V_VPAR];
  P.lbo.dx2 = inp->cless.phase_grid.dx[LBO_1X2V_MU];
  P.lbo.rdv2_0 = 2.0 / P.lbo.dx1;
  P.lbo.rdv2_1 = 2.0 / P.lbo.dx2;
  P.lbo.rdv2_0_sq = P.lbo.rdv2_0 * P.lbo.rdv2_0;
  P.lbo.rdv2_1_sq = P.lbo.rdv2_1 * P.lbo.rdv2_1;
  P.lbo.mass = inp->cless.mass;
  P.lbo.vpar_max = inp->vpar_max;
  P.lbo.vpar_max_sq = inp->vpar_max_sq;
  for (int i = 0; i < 4; ++i) {
    P.lbo.pa[i] = pr->ac[i];
    P.lbo.ja[i] = inp->cless.vel_map->local.ac[i];
  }
  for (int i = 0; i < 2; ++i) {
    P.lbo.ca[i] = inp->cless.conf_range.ac[i];
  }
  for (int i = 0; i < 3; ++i) {
    P.lbo.va[i] = inp->cless.vel_map->local_vel.ac[i];
    P.lbo.lo[i] = pr->lower[i];
    P.lbo.up[i] = pr->upper[i];
  }

  P.omega_cfl_d = omega_cfl_dev;
  for (int d = 0; d < 3; ++d) {
    P.ext_lo[d] = inp->cless.phase_ext_range.lower[d];
    P.ext_up[d] = inp->cless.phase_ext_range.upper[d];
  }
  P.write_cflrate = inp->write_cflrate ? 1u : 0u;

  const int nv_tiles = (nvpar + LBO_1X2V_TV - 1) / LBO_1X2V_TV;
  const int nm_tiles = (nmu + LBO_1X2V_TMU - 1) / LBO_1X2V_TMU;
  dim3 grid_dim((unsigned int)nz, (unsigned int)nv_tiles, (unsigned int)nm_tiles);

  if (inp->is_vel_mapped) {
    gk_cless_lbo_fused_1x2v_cu_ker<true>
      <<<grid_dim, LBO_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(P);
  } else {
    gk_cless_lbo_fused_1x2v_cu_ker<false>
      <<<grid_dim, LBO_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(P);
  }
}
