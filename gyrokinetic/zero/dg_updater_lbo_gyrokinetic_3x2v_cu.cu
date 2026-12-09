/* -*- c++ -*- */

// Device kernel for 3x2v p1 (serendipity conf, gkhybrid phase) gyrokinetic Lenard-Bernstein
// collisions (both identity and non-uniform velocity maps), compiled with -rdc=false for
// STACK:0, LOCAL:0, zero indirect device calls, and minimal hoisted FP64 reciprocals.
//
// Mathematical & performance architecture:
//   - The 48-mode 3x2v p1 gkhybrid basis is the exact tensor product
//       Q_1(x, y, z) [8 conf modes] (x) (P_2(vpar) (x) P_1(mu)) [6 velocity modes].
//   - At the 2^3 = 8 Gauss-Legendre-2 conf nodes (+/-1/sqrt(3))^3, every Q_1 basis function
//     evaluates to +/-1/sqrt(8), so forward modal -> conf-nodal is a multiply-free 3-stage
//     Walsh-Hadamard butterfly (__shfl_xor_sync, 8 lanes per phase cell, 4 cells per warp)
//     and inverse conf-nodal -> modal is its transpose scaled by 1/8.
//   - Every conf-space product in all 14 LBO Maxima kernels (drag + diff, vol + surf + boundary,
//     mapped + notmapped) is Q_1 * Q_1 -> Q_1 (integrand deg <= 3), so 8-node conf GL2 is
//     algebraically exact. Axisymmetric bmag_inv reads only modes [0, 1, 3, 5], and
//     P_{Q_1}(2*m*bmag_inv_{0,1,3,5} * nuVtSqSum) evaluated at GL2 nodes equals
//     2*m*b_eff(q)*nuVtSq(q) identically.
//   - Every diffusion recovery surface term (both mapped and notmapped, vpar and mu) factors
//     to exact rank-2 per face (recovered derivative df_face and value f_face). For <MAP=1>,
//     all 15 per-cell velocity reciprocals are computed in parallel across the 8 conf lanes
//     in just 2 warp-convergent 1.0/x operations and stored in bank-conflict-free warp-local
//     SMEM s_rcp[row][cell_in_cta] (stride 18).
//   - Each CTA owns 1 configuration cell (ix, iy, iz) x a (Tvpar_chunk=16, Tmu=8) velocity tile
//     using 128 threads (4 warps = 2 active vpar rows x 8 mu cols x 8 conf lanes/cell),
//     streaming along vpar through a 4-row circular SMEM ring buffer with conflict-free layout
//     s_f[slot & 3][v = 0..5][mu_col = 0..9][q = 0..7] (~16.4-19.2 KiB static SMEM total,
//     fitting every GPU sm_75..sm_120 with zero dynamic SMEM opt-in and zero unstaged fallback).
//   - Register-resident accumulation writes rhs[48] in a single coalesced RMW per cell and
//     computes cflrate bit-for-bit identically to the two hyper-DG passes.

#include <assert.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
}

#include <gkyl_gk_3x2v_cu_priv.h>

namespace
{

enum {
  LBO_3X2V_DRAG = 0,
  LBO_3X2V_DIFF = 1,
  LBO_3X2V_VPAR = 3,
  LBO_3X2V_MU = 4,
  LBO_3X2V_THREADS = 128, // 4 warps = 16 cells (2 vpar rows x 8 mu cols) x 8 conf lanes
  LBO_3X2V_TV_CHUNK = 16,
  LBO_3X2V_TMU = 8
};

// Exact binary64 constants matching the generated Maxima 3x2v_ser_p1 LBO kernels.
static constexpr double LBO_SQRT2 = 1.414213562373095048801688724209698079;
static constexpr double LBO_INV_SQRT2 = 0.707106781186547524400844362104849039;
static constexpr double LBO_INV_SQRT8 = 0.353553390593273762200422181052424520;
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

// Compact kernel launch parameters (~360 B in CONSTANT[0], replacing 1.7 KiB of raw Gkeyll structs).
struct lbo_3x2v_params {
  const double *fin_d;
  double *cfl_d;
  double *rhs_d;
  const struct gkyl_array *vmap;
  const struct gkyl_array *vmap_prime;
  const struct gkyl_array *jacobvel;
  const struct gkyl_array *bmag_inv;
  const struct gkyl_array *nu_sum[2];
  const struct gkyl_array *nu_prim[2];
  const struct gkyl_array *m2self[2];
  double dx3;
  double dx4;
  double rdv2_0;
  double rdv2_1;
  double rdv2_0_sq;
  double rdv2_1_sq;
  double mass;
  double vpar_max;
  double vpar_max_sq;
  long pa[6];
  long ja[6];
  long ca[4];
  long va[3];
  int lo[5];
  int up[5];
  uint32_t ncy;
  uint32_t ncz;
};

// Packed Gkeyll 48-mode 3x2v gkhybrid basis offsets for each WHT conf lane q = 0..7 across
// the 6 velocity modes {1, vpar, mu, vpar*mu, P_2(vpar), P_2(vpar)*mu} (byte v holds mode v).
// Loaded once per thread into a single register before the step loop (zero inner-loop LUT LDGs).
__constant__ static const uint64_t LBO_PHASE_PACKED[8] = {
  0ULL | (4ULL << 8) | (5ULL << 16) | (15ULL << 24) | (32ULL << 32) | (36ULL << 40),
  1ULL | (9ULL << 8) | (12ULL << 16) | (23ULL << 24) | (33ULL << 32) | (40ULL << 40),
  2ULL | (10ULL << 8) | (13ULL << 16) | (24ULL << 24) | (34ULL << 32) | (41ULL << 40),
  6ULL | (17ULL << 8) | (20ULL << 16) | (28ULL << 24) | (37ULL << 32) | (44ULL << 40),
  3ULL | (11ULL << 8) | (14ULL << 16) | (25ULL << 24) | (35ULL << 32) | (42ULL << 40),
  7ULL | (18ULL << 8) | (21ULL << 16) | (29ULL << 24) | (38ULL << 32) | (45ULL << 40),
  8ULL | (19ULL << 8) | (22ULL << 16) | (30ULL << 24) | (39ULL << 32) | (46ULL << 40),
  16ULL | (26ULL << 8) | (27ULL << 16) | (31ULL << 24) | (43ULL << 32) | (47ULL << 40)
};

__device__ __forceinline__ static int
lbo_phase_idx(uint64_t pmap, int v)
{
  return (int)((pmap >> (8 * v)) & 0xffULL);
}

// 32-bit int warp shuffle XOR of an IEEE-754 double with optional sign-bit XOR on the partner.
// Avoids 64-bit __shfl_xor_sync sm_80 CALL stubs and eliminates branchy DADD negation / FSEL.
__device__ __forceinline__ static double
lbo_shfl_xor_f64_sign(double v, int mask, uint32_t flip_sign_mask)
{
  int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), mask);
  int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), mask);
  hi = (int)((uint32_t)hi ^ flip_sign_mask);
  return __hiloint2double(hi, lo);
}

__device__ __forceinline__ static double
lbo_shfl_xor_f64(double v, int mask)
{
  return lbo_shfl_xor_f64_sign(v, mask, 0u);
}

// Multiply-free 3-stage forward Walsh-Hadamard transform (H_3 * c) across 8 consecutive lanes.
// Must be invoked warp-convergently (all 32 lanes active).
__device__ __forceinline__ static double
lbo_wht_fwd8(double v, int lane_q)
{
  v += lbo_shfl_xor_f64_sign(v, 1, (lane_q & 1) ? 0u : 0x80000000u);
  v += lbo_shfl_xor_f64_sign(v, 2, (lane_q & 2) ? 0u : 0x80000000u);
  v += lbo_shfl_xor_f64_sign(v, 4, (lane_q & 4) ? 0u : 0x80000000u);
  return v;
}

// Inverse Walsh-Hadamard transform ((1/8) * H_3^T * f) across 8 consecutive lanes.
// Must be invoked warp-convergently (all 32 lanes active).
__device__ __forceinline__ static double
lbo_wht_inv8(double v, int lane_q)
{
  v += lbo_shfl_xor_f64_sign(v, 1, (lane_q & 1) ? 0x80000000u : 0u);
  v += lbo_shfl_xor_f64_sign(v, 2, (lane_q & 2) ? 0x80000000u : 0u);
  v += lbo_shfl_xor_f64_sign(v, 4, (lane_q & 4) ? 0x80000000u : 0u);
  return 0.125 * v;
}

// Exact admission predicate matching dg_lbo_gyrokinetic_drag_cu.cu / diff_cu.cu literally
// (preserves IEEE division sign, zero, and NaN behavior).
__device__ __forceinline__ static bool
lbo_admits(
  const double *nu_sum, const double *nu_prim, const double *m2self, double vpar_max,
  double vpar_max_sq
)
{
  const double nu0 = nu_sum[0];
  const double nu_u0 = nu_prim[0];
  const double nu_vtsq0 = nu_prim[8];
  return (fabs(nu_u0 / nu0) < vpar_max) && (nu_vtsq0 > 0.0) && (nu_vtsq0 / nu0 < vpar_max_sq) &&
         (m2self[0] > 0.0);
}

// Accumulate one mapped vpar diffusion face into rh[0..5] without holding weight arrays in regs.
// sign_face == -1 for left face (xi = -1, subtract pf_l), +1 for right face (xi = +1, add pf_r).
__device__ __forceinline__ static void
lbo_diff_vpar_mapped_face(
  int sign_face, double a, double b, double inv_s, double inv_a, double inv_b, double inv_ja,
  double inv_jb, double c_df, double c_ff, int slot_a, int slot_b, int mc, int lane_q,
  const double s_f[4][6][LBO_3X2V_TMU + 2][8], double rh[6]
)
{
  const double p = a * inv_s;
  const double q = b * inv_s;
  const double p2 = p * p;
  const double q2 = q * q;
  const double p3 = p2 * p;
  const double q3 = q2 * q;

  // Recover derivative flux df for both mu modes (m_mode = 0: {0,1,4}, m_mode = 1: {2,3,5}).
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

    df0 = c_df * (wa0 * s_f[slot_a][0][mc][lane_q] + wa1 * s_f[slot_a][1][mc][lane_q] +
                  wa2 * s_f[slot_a][4][mc][lane_q] + wb0 * s_f[slot_b][0][mc][lane_q] +
                  wb1 * s_f[slot_b][1][mc][lane_q] + wb2 * s_f[slot_b][4][mc][lane_q]);
    df1 = c_df * (wa0 * s_f[slot_a][2][mc][lane_q] + wa1 * s_f[slot_a][3][mc][lane_q] +
                  wa2 * s_f[slot_a][5][mc][lane_q] + wb0 * s_f[slot_b][2][mc][lane_q] +
                  wb1 * s_f[slot_b][3][mc][lane_q] + wb2 * s_f[slot_b][5][mc][lane_q]);
  }

  // Recover value penalty ff for both mu modes (reusing the same registers).
  double ff0, ff1;
  {
    const double wa0 = (-LBO_HALF_SQRT3 * q3 * (10.0 * p2 + 5.0 * p * q + q2)) * inv_ja;
    const double wa1 = (-1.5 * q3 * (7.0 * p2 + 5.0 * p * q + q2)) * inv_ja;
    const double wa2 = (-LBO_TENTH_SQRT15 * q3 * (14.0 * p2 + 16.0 * p * q + 5.0 * q2)) * inv_ja;
    const double wb0 = (-LBO_HALF_SQRT3 * p3 * (10.0 * q2 + 5.0 * q * p + p2)) * inv_jb;
    const double wb1 = (1.5 * p3 * (7.0 * q2 + 5.0 * q * p + p2)) * inv_jb;
    const double wb2 = (-LBO_TENTH_SQRT15 * p3 * (14.0 * q2 + 16.0 * q * p + 5.0 * p2)) * inv_jb;

    ff0 = c_ff * (wa0 * s_f[slot_a][0][mc][lane_q] + wa1 * s_f[slot_a][1][mc][lane_q] +
                  wa2 * s_f[slot_a][4][mc][lane_q] + wb0 * s_f[slot_b][0][mc][lane_q] +
                  wb1 * s_f[slot_b][1][mc][lane_q] + wb2 * s_f[slot_b][4][mc][lane_q]);
    ff1 = c_ff * (wa0 * s_f[slot_a][2][mc][lane_q] + wa1 * s_f[slot_a][3][mc][lane_q] +
                  wa2 * s_f[slot_a][5][mc][lane_q] + wb0 * s_f[slot_b][2][mc][lane_q] +
                  wb1 * s_f[slot_b][3][mc][lane_q] + wb2 * s_f[slot_b][5][mc][lane_q]);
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

// Accumulate one mapped mu diffusion face into rh[0..5] without holding weight arrays in regs.
__device__ __forceinline__ static void
lbo_diff_mu_mapped_face(
  int sign_face, double a, double b, double inv_s, double inv_a, double inv_b, double inv_ja,
  double inv_jb, double c_df, double c_ff, int slot_c, int mc_a, int mc_b, int lane_q,
  const double s_f[4][6][LBO_3X2V_TMU + 2][8], double rh[6]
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
    const double fa0 = s_f[slot_c][i0][mc_a][lane_q];
    const double fa1 = s_f[slot_c][i1][mc_a][lane_q];
    const double fb0 = s_f[slot_c][i0][mc_b][lane_q];
    const double fb1 = s_f[slot_c][i1][mc_b][lane_q];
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

// Stage two vpar rows (r0 -> slot0, r1 -> slot1) into the conflict-free transposed SMEM ring.
// Marked __noinline__? No: compiled with -rdc=false, force-inlined inside a 2-iter init loop
// so there is only 1 staging loop + 1 step reload site (compact I-cache, STACK:0).
template <bool MAPPED>
__device__ __forceinline__ static void
lbo_stage_two_rows(
  const struct lbo_3x2v_params &prm, const double *jacobvel_d, long phase_base_conf,
  long jacv_base_conf, int m_begin, int m_end, int r0, int slot0, int r1, int slot1, int tid,
  int lane_q, uint64_t pmap, int dv_local, int dm_local, bool need_mu_halo,
  double s_f[4][6][LBO_3X2V_TMU + 2][8], double s_inv_jacv[4][LBO_3X2V_TMU + 2]
)
{
  const int v_lo = prm.lo[LBO_3X2V_VPAR];
  const int v_hi = prm.up[LBO_3X2V_VPAR];
  const int m_lo = prm.lo[LBO_3X2V_MU];
  const int m_hi = prm.up[LBO_3X2V_MU];
  const long stride_v = prm.pa[4];
  const long stride_m = prm.pa[5];
  const long jstride_v = prm.ja[4];
  const long jstride_m = prm.ja[5];

  // Pass 1: 2 rows x 8 interior mu columns = 16 cells across all 128 threads (warp-convergent).
  {
    const int r = (dv_local == 0) ? r0 : r1;
    const int slot = (dv_local == 0) ? slot0 : slot1;
    const int imu = m_begin + dm_local;
    const bool valid = (r >= v_lo) && (r <= v_hi) && (imu <= m_end);

    double fv[6];
    double inv_j = 1.0;
    if (valid) {
      const long linc = phase_base_conf + (long)r * stride_v + (long)imu * stride_m;
      const double *f_ptr = prm.fin_d + linc * 48L;
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = f_ptr[lbo_phase_idx(pmap, v)];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          const long jlinc = jacv_base_conf + (long)r * jstride_v + (long)imu * jstride_m;
          inv_j = 1.0 / __ldg(&jacobvel_d[jlinc]);
        }
      }
    } else {
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = 0.0;
      }
    }

#pragma unroll
    for (int v = 0; v < 6; ++v) {
      fv[v] = lbo_wht_fwd8(fv[v], lane_q);
    }

    if (valid) {
      const int m_col = dm_local + 1;
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        s_f[slot][v][m_col][lane_q] = fv[v];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          s_inv_jacv[slot][m_col] = inv_j;
        }
      }
    }
  }

  // Pass 2: left/right mu halo columns (m_col = 0 and m_col = 9) for r0 and r1 (warp 0 only).
  // __all_sync proves warp-uniformity to sm_75..sm_89 ptxas, eliminating shflsync CALL stubs.
  if (need_mu_halo && __all_sync(0xffffffffu, tid < 32)) {
    const int hcell = tid >> 3; // 0:(r0,left), 1:(r0,right), 2:(r1,left), 3:(r1,right)
    const int r = (hcell < 2) ? r0 : r1;
    const int slot = (hcell < 2) ? slot0 : slot1;
    const bool is_right = (hcell & 1) != 0;
    const int imu = is_right ? (m_begin + LBO_3X2V_TMU) : (m_begin - 1);
    const int m_col = is_right ? (LBO_3X2V_TMU + 1) : 0;
    const bool valid = (r >= v_lo) && (r <= v_hi) && (imu >= m_lo) && (imu <= m_hi);

    double fv[6];
    double inv_j = 1.0;
    if (valid) {
      const long linc = phase_base_conf + (long)r * stride_v + (long)imu * stride_m;
      const double *f_ptr = prm.fin_d + linc * 48L;
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = f_ptr[lbo_phase_idx(pmap, v)];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          const long jlinc = jacv_base_conf + (long)r * jstride_v + (long)imu * jstride_m;
          inv_j = 1.0 / __ldg(&jacobvel_d[jlinc]);
        }
      }
    } else {
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        fv[v] = 0.0;
      }
    }

#pragma unroll
    for (int v = 0; v < 6; ++v) {
      fv[v] = lbo_wht_fwd8(fv[v], lane_q);
    }

    if (valid) {
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        s_f[slot][v][m_col][lane_q] = fv[v];
      }
      if constexpr (MAPPED) {
        if (lane_q == 0) {
          s_inv_jacv[slot][m_col] = inv_j;
        }
      }
    }
  }
}

template <bool MAPPED>
__global__ static void
__launch_bounds__(LBO_3X2V_THREADS, 4) dg_up_lbo_gk_3x2v_wht_cu_ker(struct lbo_3x2v_params prm)
{
  constexpr int LBO_RCP_ROWS = MAPPED ? 15 : 5;
  __shared__ double s_f[4][6][LBO_3X2V_TMU + 2][8];
  __shared__ double s_inv_jacv[4][LBO_3X2V_TMU + 2];
  // Transposed with stride 18 (= 2 mod 16 double-banks): 0 conflicts on both writes and reads.
  __shared__ double s_rcp[LBO_RCP_ROWS][18];
  __shared__ double s_conf[4][8]; // [0]=nu_d, [1]=nuU_d, [2]=nuVtSq_f, [3]=confFac_f
  __shared__ double s_cfl_scalars[4]; // [0]=nuSum_d[0], [1]=nuUSum_d[0], [2]=nuVtSq_f[0], [3]=b*n
  __shared__ const double *s_ptrs[3]; // [0]=vmap_d, [1]=vmap_prime_d, [2]=jacobvel_d
  __shared__ int s_admits[2];

  const int tid = (int)threadIdx.x;
  const int lane_q = tid & 7;
  const uint64_t pmap = LBO_PHASE_PACKED[lane_q];
  const int cell_in_cta = tid >> 3;
  const int dv_local = cell_in_cta >> 3; // 0 or 1
  const int dm_local = cell_in_cta & 7; // 0..7

  // Decode configuration-space cell (ix, iy, iz) in 32-bit unsigned arithmetic (zero 64-bit div).
  const uint32_t c_flat = blockIdx.x;
  const uint32_t iz_off = c_flat % prm.ncz;
  const uint32_t c_xy = c_flat / prm.ncz;
  const uint32_t iy_off = c_xy % prm.ncy;
  const uint32_t ix_off = c_xy / prm.ncy;
  const int ix = prm.lo[0] + (int)ix_off;
  const int iy = prm.lo[1] + (int)iy_off;
  const int iz = prm.lo[2] + (int)iz_off;
  const long cidx = prm.ca[0] + (long)ix * prm.ca[1] + (long)iy * prm.ca[2] + (long)iz * prm.ca[3];

  // Decode velocity tile bounds (uniform across CTA).
  const int v_lo = prm.lo[LBO_3X2V_VPAR];
  const int v_hi = prm.up[LBO_3X2V_VPAR];
  const int m_lo = prm.lo[LBO_3X2V_MU];
  const int m_hi = prm.up[LBO_3X2V_MU];
  const int r_begin = v_lo + (int)blockIdx.y * LBO_3X2V_TV_CHUNK;
  const int r_end_raw = r_begin + LBO_3X2V_TV_CHUNK - 1;
  const int r_end = (r_end_raw < v_hi) ? r_end_raw : v_hi;
  const int m_begin = m_lo + (int)blockIdx.z * LBO_3X2V_TMU;
  const int m_end_raw = m_begin + LBO_3X2V_TMU - 1;
  const int m_end = (m_end_raw < m_hi) ? m_end_raw : m_hi;
  const int n_steps = ((r_end - r_begin + 1) + 1) >> 1;

  // Phase 0 (once per CTA, warp 0): resolve device data pointers, independent admission & conf GL2.
  // __all_sync proves warp-uniformity to sm_75..sm_89 ptxas, eliminating shflsync CALL stubs.
  if (__all_sync(0xffffffffu, tid < 32)) {
    double nu_d = 0.0, nuu_d = 0.0, nuvtsq_f = 0.0, b_eff = 0.0;
    if (tid < 8) {
      // Natural binary tensor-product ordering of Q_1 conf modes (modes 3 and 4 swapped).
      const int cm = (tid == 3) ? 4 : ((tid == 4) ? 3 : tid);
      const double *nu_drag_p = (const double *)prm.nu_sum[LBO_3X2V_DRAG]->data + cidx * 8L;
      const double *nup_drag_p = (const double *)prm.nu_prim[LBO_3X2V_DRAG]->data + cidx * 16L;
      const double *nup_diff_p = (const double *)prm.nu_prim[LBO_3X2V_DIFF]->data + cidx * 16L;
      const double *bmag_inv_p = (const double *)prm.bmag_inv->data + cidx * 8L;

      nu_d = nu_drag_p[cm];
      nuu_d = nup_drag_p[cm];
      nuvtsq_f = nup_diff_p[8 + cm];
      // Axisymmetric bmag_inv: LBO Maxima kernels read only modes [0, 1, 3, 5].
      b_eff = (cm == 0 || cm == 1 || cm == 3 || cm == 5) ? bmag_inv_p[cm] : 0.0;

      if (tid == 0) {
        const double *m2_drag_p = (const double *)prm.m2self[LBO_3X2V_DRAG]->data + cidx * 8L;
        const double *nu_diff_p = (const double *)prm.nu_sum[LBO_3X2V_DIFF]->data + cidx * 8L;
        const double *m2_diff_p = (const double *)prm.m2self[LBO_3X2V_DIFF]->data + cidx * 8L;

        s_admits[LBO_3X2V_DRAG] =
          lbo_admits(nu_drag_p, nup_drag_p, m2_drag_p, prm.vpar_max, prm.vpar_max_sq) ? 1 : 0;
        s_admits[LBO_3X2V_DIFF] =
          lbo_admits(nu_diff_p, nup_diff_p, m2_diff_p, prm.vpar_max, prm.vpar_max_sq) ? 1 : 0;

        s_cfl_scalars[0] = nu_drag_p[0];
        s_cfl_scalars[1] = nup_drag_p[0];
        s_cfl_scalars[2] = nup_diff_p[8];
        // Exact summation order from lbo_gyrokinetic_diff_vol_3x2v_ser_p1.c:34.
        s_cfl_scalars[3] = bmag_inv_p[5] * nup_diff_p[13] + bmag_inv_p[3] * nup_diff_p[11] +
                           bmag_inv_p[1] * nup_diff_p[9] + bmag_inv_p[0] * nup_diff_p[8];

        s_ptrs[0] = (const double *)prm.vmap->data;
        s_ptrs[1] = (const double *)prm.vmap_prime->data;
        s_ptrs[2] = (const double *)prm.jacobvel->data;
      }
    }

    const double nu_d_q = lbo_wht_fwd8(nu_d, lane_q) * LBO_INV_SQRT8;
    const double nuu_d_q = lbo_wht_fwd8(nuu_d, lane_q) * LBO_INV_SQRT8;
    const double nuvtsq_f_q = lbo_wht_fwd8(nuvtsq_f, lane_q) * LBO_INV_SQRT8;
    const double b_eff_q = lbo_wht_fwd8(b_eff, lane_q) * LBO_INV_SQRT8;

    if (tid < 8) {
      s_conf[0][tid] = nu_d_q;
      s_conf[1][tid] = nuu_d_q;
      s_conf[2][tid] = nuvtsq_f_q;
      s_conf[3][tid] = 2.0 * prm.mass * b_eff_q * nuvtsq_f_q;
    }
  }
  __syncthreads();

  const bool admits_drag = s_admits[LBO_3X2V_DRAG] != 0;
  const bool admits_diff = s_admits[LBO_3X2V_DIFF] != 0;
  const long phase_base_conf =
    prm.pa[0] + (long)ix * prm.pa[1] + (long)iy * prm.pa[2] + (long)iz * prm.pa[3];

  // Unadmitted conf cell fast path: skip all fin/rhs memory traffic, still normalize cflrate +0.0.
  if (!admits_drag && !admits_diff) {
    if (lane_q == 0) {
      const int imu = m_begin + dm_local;
      if (imu <= m_end) {
        for (int r = r_begin + dv_local; r <= r_end; r += 2) {
          const long linc = phase_base_conf + (long)r * prm.pa[4] + (long)imu * prm.pa[5];
          prm.cfl_d[linc] = __dadd_rn(prm.cfl_d[linc], 0.0);
        }
      }
    }
    return;
  }

  const double *vmap_d = s_ptrs[0];
  const double *vp_d = s_ptrs[1];
  const double *jacobvel_d = s_ptrs[2];
  const long jacv_base_conf =
    prm.ja[0] + (long)ix * prm.ja[1] + (long)iy * prm.ja[2] + (long)iz * prm.ja[3];
  const bool need_mu_halo = (m_begin > m_lo) || (m_begin + LBO_3X2V_TMU <= m_hi);

  // Phase 1: pre-load initial 4 ring rows [r_begin - 1 .. r_begin + 2] into slots [0..3].
  for (int ip = 0; ip < 2; ++ip) {
    lbo_stage_two_rows<MAPPED>(
      prm, jacobvel_d, phase_base_conf, jacv_base_conf, m_begin, m_end, r_begin - 1 + 2 * ip,
      2 * ip, r_begin + 2 * ip, 2 * ip + 1, tid, lane_q, pmap, dv_local, dm_local, need_mu_halo,
      s_f, s_inv_jacv
    );
  }
  __syncthreads(); // Initial RAW barrier.

  // Phase 2: stream 2 vpar rows per step across [r_begin .. r_end] (uniform CTA loop).
  for (int step = 0; step < n_steps; ++step) {
    const int r_base = r_begin + 2 * step;
    const int r = r_base + dv_local;
    const int imu = m_begin + dm_local;
    const bool active = (r <= r_end) && (imu <= m_end);
    const bool has_vl = active && (r > v_lo);
    const bool has_vr = active && (r < v_hi);
    const bool has_ml = active && (imu > m_lo);
    const bool has_mr = active && (imu < m_hi);

    // Compute all per-cell velocity reciprocals in parallel across the 8 conf lanes
    // (1 reciprocal op for <MAP=0>, 2 reciprocal ops for <MAP=1>) and park them in warp-local
    // SMEM s_rcp[slot_k][cell_in_cta] so zero reciprocal or vmap regs stay live across sub-phases.
    // Slot map:
    //   [0]=1/vp0, [1]=1/vp1, [2]=1/vp0_l, [3]=1/vp0_r, [4]=1/vp1_mr,
    //   [5]=1/dvc, [6]=1/dvl, [7]=1/dvr,
    //   [8]=1/(dvl+dvc), [9]=1/(dvc+dvr), [10]=1/dmc, [11]=1/dml, [12]=1/dmr,
    //   [13]=1/(dml+dmc), [14]=1/(dmc+dmr).
    const long vidx_c = active ? (prm.va[0] + (long)r * prm.va[1] + (long)imu * prm.va[2]) : 0L;
    {
      double denom1 = 1.0;
      double denom2 = 1.0;
      if (active) {
        if (lane_q == 0) {
          denom1 = __ldg(&vp_d[vidx_c * 2L + 0]);
        } else if (lane_q == 1) {
          denom1 = __ldg(&vp_d[vidx_c * 2L + 1]);
        } else if (lane_q == 2 && has_vl) {
          denom1 = __ldg(&vp_d[(vidx_c - prm.va[1]) * 2L + 0]);
        } else if (lane_q == 3 && has_vr) {
          denom1 = __ldg(&vp_d[(vidx_c + prm.va[1]) * 2L + 0]);
        } else if (lane_q == 4 && has_mr) {
          denom1 = __ldg(&vp_d[(vidx_c + prm.va[2]) * 2L + 1]);
        } else if constexpr (MAPPED) {
          if (lane_q == 5) {
            denom1 = LBO_SQRT6 * __ldg(&vmap_d[vidx_c * 4L + 1]);
          } else if (lane_q == 6 && has_vl) {
            denom1 = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c - prm.va[1]) * 4L + 1]);
          } else if (lane_q == 7 && has_vr) {
            denom1 = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c + prm.va[1]) * 4L + 1]);
          }
        }

        if constexpr (MAPPED) {
          if (lane_q == 0 && has_vl) {
            denom2 = LBO_SQRT6 * (__ldg(&vmap_d[(vidx_c - prm.va[1]) * 4L + 1]) +
                                  __ldg(&vmap_d[vidx_c * 4L + 1]));
          } else if (lane_q == 1 && has_vr) {
            denom2 = LBO_SQRT6 * (__ldg(&vmap_d[vidx_c * 4L + 1]) +
                                  __ldg(&vmap_d[(vidx_c + prm.va[1]) * 4L + 1]));
          } else if (lane_q == 2) {
            denom2 = LBO_SQRT6 * __ldg(&vmap_d[vidx_c * 4L + 3]);
          } else if (lane_q == 3 && has_ml) {
            denom2 = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c - prm.va[2]) * 4L + 3]);
          } else if (lane_q == 4 && has_mr) {
            denom2 = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c + prm.va[2]) * 4L + 3]);
          } else if (lane_q == 5 && has_ml) {
            denom2 = LBO_SQRT6 * (__ldg(&vmap_d[(vidx_c - prm.va[2]) * 4L + 3]) +
                                  __ldg(&vmap_d[vidx_c * 4L + 3]));
          } else if (lane_q == 6 && has_mr) {
            denom2 = LBO_SQRT6 * (__ldg(&vmap_d[vidx_c * 4L + 3]) +
                                  __ldg(&vmap_d[(vidx_c + prm.va[2]) * 4L + 3]));
          }
        }
      }
      if (MAPPED || lane_q < 5) {
        s_rcp[lane_q][cell_in_cta] = 1.0 / denom1;
      }
      if constexpr (MAPPED) {
        if (lane_q < 7) {
          s_rcp[8 + lane_q][cell_in_cta] = 1.0 / denom2;
        }
      }
      __syncwarp();
    }

    // Evaluate all 4 exact CFL quotients in 1 warp-parallel FP64 division across lane_q = 0..3
    // (cuts 4 serialized lane-0 div.rn.f64 calls to 1 parallel division, bit-for-bit cfl_diffs==0)
    // and commit cflrate immediately so no CFL registers stay live across drag/diff.
    {
      double cfl_num = 0.0;
      double cfl_den = 1.0;
      if (active) {
        if (lane_q == 0 && admits_drag) {
          // Exact literal drag_vol alphaDrag[0] (nuu0 + nuu0 preserves DADD + DFMA contraction).
          const double nuu0_x2 = s_cfl_scalars[1] + s_cfl_scalars[1];
          cfl_num = prm.rdv2_0 * (nuu0_x2 - 1.414213562373095 * s_cfl_scalars[0] *
                                              __ldg(&vmap_d[vidx_c * 4L + 0]));
          cfl_den = __ldg(&vp_d[vidx_c * 2L + 0]);
        } else if (lane_q == 1 && admits_drag) {
          cfl_num =
            -(2.828427124746191 * s_cfl_scalars[0] * prm.rdv2_1 * __ldg(&vmap_d[vidx_c * 4L + 2]));
          cfl_den = __ldg(&vp_d[vidx_c * 2L + 1]);
        } else if (lane_q == 2 && admits_diff) {
          const double vp0 = __ldg(&vp_d[vidx_c * 2L + 0]);
          cfl_num = 4.0;
          cfl_den = prm.dx3 * prm.dx3 * vp0 * vp0;
        } else if (lane_q == 3 && admits_diff) {
          const double vp1 = __ldg(&vp_d[vidx_c * 2L + 1]);
          cfl_num = 4.0;
          cfl_den = prm.dx4 * prm.dx4 * vp1 * vp1;
        }
      }
      const double cfl_q = cfl_num / cfl_den;
      const double q_xor1 = lbo_shfl_xor_f64(cfl_q, 1);
      const double q_xor2 = lbo_shfl_xor_f64(cfl_q, 2);
      const double q_xor3 = lbo_shfl_xor_f64(cfl_q, 3);
      if (active && lane_q == 0) {
        double cfl_drag = 0.0;
        if (admits_drag) {
          cfl_drag = fabs(0.441941738241592 * cfl_q) + fabs(0.2651650429449552 * q_xor1);
        }
        double cfl_diff = 0.0;
        if (admits_diff) {
          const double fac_vp0 = s_cfl_scalars[2] * q_xor2;
          const double fac_mu0 = 0.7071067811865475 * q_xor3 * s_cfl_scalars[3] * prm.mass;
          const double vm2_cfl = __ldg(&vmap_d[vidx_c * 4L + 2]);
          cfl_diff = fabs(fac_mu0 * vm2_cfl + 3.181980515339463 * fac_vp0);
        }
        const long linc = phase_base_conf + (long)r * prm.pa[4] + (long)imu * prm.pa[5];
        double cfl = prm.cfl_d[linc];
        cfl = __dadd_rn(cfl, cfl_drag);
        cfl = __dadd_rn(cfl, cfl_diff);
        prm.cfl_d[linc] = cfl;
      }
    }

    double rh[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (active) {
      const int s_l = (r - r_begin) & 3;
      const int s_c = (r - r_begin + 1) & 3;
      const int s_r = (r - r_begin + 2) & 3;
      const int mc = dm_local + 1;

      // -----------------------------------------------------------------------
      // Drag: volume + surfvpar + surfmu (reads s_f[s_c] & s_rcp directly)
      // -----------------------------------------------------------------------
      if (admits_drag) {
        const double nu_q = s_conf[0][lane_q];
        const double nuu_q = s_conf[1][lane_q];
        const double vm0 = __ldg(&vmap_d[vidx_c * 4L + 0]);
        const double vm1 = __ldg(&vmap_d[vidx_c * 4L + 1]);
        const double vm2 = __ldg(&vmap_d[vidx_c * 4L + 2]);
        const double vm3 = __ldg(&vmap_d[vidx_c * 4L + 3]);
        const double inv_vp0 = s_rcp[0][cell_in_cta];
        const double inv_vp1 = s_rcp[1][cell_in_cta];

        // 1. drag_vol
        {
          const double fc0 = s_f[s_c][0][mc][lane_q];
          const double fc1 = s_f[s_c][1][mc][lane_q];
          const double fc2 = s_f[s_c][2][mc][lane_q];
          const double fc3 = s_f[s_c][3][mc][lane_q];
          const double fc4 = s_f[s_c][4][mc][lane_q];
          const double fc5 = s_f[s_c][5][mc][lane_q];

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

        // 2. drag_surfvpar (exact al > 0.0 == alphaDrSurf < 0.0 upwind branch, matching
        // lbo_gyrokinetic_drag_surfvpar_3x2v_ser_p1.c:47,54 including 0.0 and NaN).
        {
          const double c_vp = 0.25 * prm.rdv2_0;
          double gl0 = 0.0, gl1 = 0.0, gr0 = 0.0, gr1 = 0.0;
          if (has_vl) {
            const double al = 2.0 * nuu_q + (-LBO_SQRT2 * vm0 + LBO_SQRT6 * vm1) * nu_q;
            double f0, f1, ivp;
            if (al > 0.0) {
              ivp = s_rcp[2][cell_in_cta];
              f0 = s_f[s_l][0][mc][lane_q] + LBO_SQRT3 * s_f[s_l][1][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_l][4][mc][lane_q];
              f1 = s_f[s_l][2][mc][lane_q] + LBO_SQRT3 * s_f[s_l][3][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_l][5][mc][lane_q];
            } else {
              ivp = inv_vp0;
              f0 = s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_c][4][mc][lane_q];
              f1 = s_f[s_c][2][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_c][5][mc][lane_q];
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
              f0 = s_f[s_c][0][mc][lane_q] + LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_c][4][mc][lane_q];
              f1 = s_f[s_c][2][mc][lane_q] + LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_c][5][mc][lane_q];
            } else {
              ivp = s_rcp[3][cell_in_cta];
              f0 = s_f[s_r][0][mc][lane_q] - LBO_SQRT3 * s_f[s_r][1][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_r][4][mc][lane_q];
              f1 = s_f[s_r][2][mc][lane_q] - LBO_SQRT3 * s_f[s_r][3][mc][lane_q] +
                   LBO_SQRT5 * s_f[s_r][5][mc][lane_q];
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

        // 3. drag_surfmu (always upwind from above: fc on left face, fr on right face).
        {
          const double c_mu = 0.5 * prm.rdv2_1;
          double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0;
          double gr0 = 0.0, gr1 = 0.0, gr2 = 0.0;
          if (has_ml) {
            const double sc = c_mu * (-LBO_SQRT2 * vm2 + LBO_SQRT6 * vm3) * nu_q * inv_vp1;
            gl0 = sc * (s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][2][mc][lane_q]);
            gl1 = sc * (s_f[s_c][1][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q]);
            gl2 = sc * (s_f[s_c][4][mc][lane_q] - LBO_SQRT3 * s_f[s_c][5][mc][lane_q]);
          }
          if (has_mr) {
            const double sc =
              c_mu * (-LBO_SQRT2 * vm2 - LBO_SQRT6 * vm3) * nu_q * s_rcp[4][cell_in_cta];
            gr0 = sc * (s_f[s_c][0][mc + 1][lane_q] - LBO_SQRT3 * s_f[s_c][2][mc + 1][lane_q]);
            gr1 = sc * (s_f[s_c][1][mc + 1][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc + 1][lane_q]);
            gr2 = sc * (s_f[s_c][4][mc + 1][lane_q] - LBO_SQRT3 * s_f[s_c][5][mc + 1][lane_q]);
          }
          rh[0] += gl0 - gr0;
          rh[2] += -LBO_SQRT3 * (gl0 + gr0);
          rh[1] += gl1 - gr1;
          rh[3] += -LBO_SQRT3 * (gl1 + gr1);
          rh[4] += gl2 - gr2;
          rh[5] += -LBO_SQRT3 * (gl2 + gr2);
        }
      }

      // -----------------------------------------------------------------------
      // Diffusion: volume + surfvpar + surfmu
      // -----------------------------------------------------------------------
      if (admits_diff) {
        const double inv_vp0 = s_rcp[0][cell_in_cta];
        const double inv_vp1 = s_rcp[1][cell_in_cta];
        const double inv_vp0_sq = inv_vp0 * inv_vp0;
        const double inv_vp1_sq = inv_vp1 * inv_vp1;

        // 1. diff_vol
        {
          const double nuvtsq_q = s_conf[2][lane_q];
          const double conffac_q = s_conf[3][lane_q];
          const double vm3 = __ldg(&vmap_d[vidx_c * 4L + 3]);
          const double c_vp_vol = (prm.rdv2_0_sq * inv_vp0_sq) * LBO_THREE_SQRT5 * nuvtsq_q;
          const double c_mu_vol =
            (prm.rdv2_1_sq * inv_vp1_sq) * (LBO_THREE_HALF_SQRT2 * vm3) * conffac_q;
          rh[2] += c_mu_vol * s_f[s_c][0][mc][lane_q];
          rh[3] += c_mu_vol * s_f[s_c][1][mc][lane_q];
          rh[4] += c_vp_vol * s_f[s_c][0][mc][lane_q];
          rh[5] += c_mu_vol * s_f[s_c][4][mc][lane_q] + c_vp_vol * s_f[s_c][2][mc][lane_q];
        }

        // 2. diff_surfvpar (rank-2 recovery; zero-flux boundary keeps IBP2 term).
        {
          const double nuvtsq_q = s_conf[2][lane_q];
          if constexpr (!MAPPED) {
            const double c_vp = prm.rdv2_0_sq * nuvtsq_q;
            if (has_vl) {
#pragma unroll
              for (int m_mode = 0; m_mode < 2; ++m_mode) {
                const int i0 = m_mode == 0 ? 0 : 2;
                const int i1 = m_mode == 0 ? 1 : 3;
                const int i2 = m_mode == 0 ? 4 : 5;
                const double fc0 = s_f[s_c][i0][mc][lane_q];
                const double fc1 = s_f[s_c][i1][mc][lane_q];
                const double fc2 = s_f[s_c][i2][mc][lane_q];
                const double fl0 = s_f[s_l][i0][mc][lane_q];
                const double fl1 = s_f[s_l][i1][mc][lane_q];
                const double fl2 = s_f[s_l][i2][mc][lane_q];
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
              const double ff0 =
                c_w * (s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][4][mc][lane_q]);
              const double ff1 =
                c_w * (s_f[s_c][2][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][5][mc][lane_q]);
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
                const double fc0 = s_f[s_c][i0][mc][lane_q];
                const double fc1 = s_f[s_c][i1][mc][lane_q];
                const double fc2 = s_f[s_c][i2][mc][lane_q];
                const double fr0 = s_f[s_r][i0][mc][lane_q];
                const double fr1 = s_f[s_r][i1][mc][lane_q];
                const double fr2 = s_f[s_r][i2][mc][lane_q];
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
              const double ff0 =
                c_w * (s_f[s_c][0][mc][lane_q] + LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][4][mc][lane_q]);
              const double ff1 =
                c_w * (s_f[s_c][2][mc][lane_q] + LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][5][mc][lane_q]);
              rh[1] += ff0;
              rh[4] += LBO_SQRT15 * ff0;
              rh[3] += ff1;
              rh[5] += LBO_SQRT15 * ff1;
            }
          } else {
            const double dvc_vp = LBO_SQRT6 * __ldg(&vmap_d[vidx_c * 4L + 1]);
            const double inv_jc = s_inv_jacv[s_c][mc];
            const long jlinc_c = jacv_base_conf + (long)r * prm.ja[4] + (long)imu * prm.ja[5];
            const double jc = __ldg(&jacobvel_d[jlinc_c]);
            const double vp1 = __ldg(&vp_d[vidx_c * 2L + 1]);
            const double c_df = (vp1 * prm.rdv2_0) * nuvtsq_q;
            const double c_ff = (jc * inv_vp0_sq * prm.rdv2_0_sq) * nuvtsq_q;

            if (has_vl) {
              const double dvl_vp = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c - prm.va[1]) * 4L + 1]);
              lbo_diff_vpar_mapped_face(
                -1, dvl_vp, dvc_vp, s_rcp[8][cell_in_cta], s_rcp[6][cell_in_cta],
                s_rcp[5][cell_in_cta], s_inv_jacv[s_l][mc], inv_jc, c_df, c_ff, s_l, s_c, mc,
                lane_q, s_f, rh
              );
            } else {
              const double c_w = -LBO_HALF_SQRT3 * (inv_vp0_sq * prm.rdv2_0_sq * nuvtsq_q);
              const double ff0 =
                c_w * (s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][4][mc][lane_q]);
              const double ff1 =
                c_w * (s_f[s_c][2][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][5][mc][lane_q]);
              rh[1] -= ff0;
              rh[4] -= -LBO_SQRT15 * ff0;
              rh[3] -= ff1;
              rh[5] -= -LBO_SQRT15 * ff1;
            }

            if (has_vr) {
              const double dvr_vp = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c + prm.va[1]) * 4L + 1]);
              lbo_diff_vpar_mapped_face(
                1, dvc_vp, dvr_vp, s_rcp[9][cell_in_cta], s_rcp[5][cell_in_cta],
                s_rcp[7][cell_in_cta], inv_jc, s_inv_jacv[s_r][mc], c_df, c_ff, s_c, s_r, mc,
                lane_q, s_f, rh
              );
            } else {
              const double c_w = -LBO_HALF_SQRT3 * (inv_vp0_sq * prm.rdv2_0_sq * nuvtsq_q);
              const double ff0 =
                c_w * (s_f[s_c][0][mc][lane_q] + LBO_SQRT3 * s_f[s_c][1][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][4][mc][lane_q]);
              const double ff1 =
                c_w * (s_f[s_c][2][mc][lane_q] + LBO_SQRT3 * s_f[s_c][3][mc][lane_q] +
                       LBO_SQRT5 * s_f[s_c][5][mc][lane_q]);
              rh[1] += ff0;
              rh[4] += LBO_SQRT15 * ff0;
              rh[3] += ff1;
              rh[5] += LBO_SQRT15 * ff1;
            }
          }
        }

        // 3. diff_surfmu (rank-2 recovery; zero-flux boundary keeps IBP2 term).
        {
          const double conffac_q = s_conf[3][lane_q];
          const double vm2 = __ldg(&vmap_d[vidx_c * 4L + 2]);
          const double vm3 = __ldg(&vmap_d[vidx_c * 4L + 3]);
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
                const double fc0 = s_f[s_c][i0][mc][lane_q];
                const double fc1 = s_f[s_c][i1][mc][lane_q];
                const double fl0 = s_f[s_c][i0][mc - 1][lane_q];
                const double fl1 = s_f[s_c][i1][mc - 1][lane_q];
                const double df = c_ml * (LBO_MU_WD0 * (fc0 - fl0) - LBO_MU_WD1 * (fl1 + fc1));
                const double ff = c_ml * (-LBO_MU_WF0 * (fl0 + fc0) + LBO_MU_WF1 * (fc1 - fl1));
                rh[i0] -= df;
                rh[i1] -= -LBO_SQRT3 * df + ff;
              }
            } else {
              const double c_w = -LBO_HALF_SQRT3 * c_ml;
              rh[2] -= c_w * (s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][2][mc][lane_q]);
              rh[3] -= c_w * (s_f[s_c][1][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q]);
              rh[5] -= c_w * (s_f[s_c][4][mc][lane_q] - LBO_SQRT3 * s_f[s_c][5][mc][lane_q]);
            }

            if (has_mr) {
#pragma unroll
              for (int v_mode = 0; v_mode < 3; ++v_mode) {
                const int i0 = v_mode == 0 ? 0 : (v_mode == 1 ? 1 : 4);
                const int i1 = v_mode == 0 ? 2 : (v_mode == 1 ? 3 : 5);
                const double fc0 = s_f[s_c][i0][mc][lane_q];
                const double fc1 = s_f[s_c][i1][mc][lane_q];
                const double fr0 = s_f[s_c][i0][mc + 1][lane_q];
                const double fr1 = s_f[s_c][i1][mc + 1][lane_q];
                const double df = c_mr * (LBO_MU_WD0 * (fr0 - fc0) - LBO_MU_WD1 * (fc1 + fr1));
                const double ff = c_mr * (-LBO_MU_WF0 * (fc0 + fr0) + LBO_MU_WF1 * (fr1 - fc1));
                rh[i0] += df;
                rh[i1] += LBO_SQRT3 * df + ff;
              }
            } else {
              const double c_w = -LBO_HALF_SQRT3 * c_mr;
              rh[2] += c_w * (s_f[s_c][0][mc][lane_q] + LBO_SQRT3 * s_f[s_c][2][mc][lane_q]);
              rh[3] += c_w * (s_f[s_c][1][mc][lane_q] + LBO_SQRT3 * s_f[s_c][3][mc][lane_q]);
              rh[5] += c_w * (s_f[s_c][4][mc][lane_q] + LBO_SQRT3 * s_f[s_c][5][mc][lane_q]);
            }
          } else {
            const double dmc_mu = LBO_SQRT6 * vm3;
            const double inv_jc = s_inv_jacv[s_c][mc];
            const long jlinc_c = jacv_base_conf + (long)r * prm.ja[4] + (long)imu * prm.ja[5];
            const double jc = __ldg(&jacobvel_d[jlinc_c]);
            const double vp0 = __ldg(&vp_d[vidx_c * 2L + 0]);
            const double c_df_base = (vp0 * prm.rdv2_1) * conffac_q;
            const double c_ff_base = (jc * inv_vp1_sq * prm.rdv2_1_sq) * conffac_q;

            if (has_ml) {
              const double dml_mu = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c - prm.va[2]) * 4L + 3]);
              lbo_diff_mu_mapped_face(
                -1, dml_mu, dmc_mu, s_rcp[13][cell_in_cta], s_rcp[11][cell_in_cta],
                s_rcp[10][cell_in_cta], s_inv_jacv[s_c][mc - 1], inv_jc, c_df_base * mu_l,
                c_ff_base * mu_l, s_c, mc - 1, mc, lane_q, s_f, rh
              );
            } else {
              const double c_w = -LBO_HALF_SQRT3 * (mu_l * inv_vp1_sq * prm.rdv2_1_sq * conffac_q);
              rh[2] -= c_w * (s_f[s_c][0][mc][lane_q] - LBO_SQRT3 * s_f[s_c][2][mc][lane_q]);
              rh[3] -= c_w * (s_f[s_c][1][mc][lane_q] - LBO_SQRT3 * s_f[s_c][3][mc][lane_q]);
              rh[5] -= c_w * (s_f[s_c][4][mc][lane_q] - LBO_SQRT3 * s_f[s_c][5][mc][lane_q]);
            }

            if (has_mr) {
              const double dmr_mu = LBO_SQRT6 * __ldg(&vmap_d[(vidx_c + prm.va[2]) * 4L + 3]);
              lbo_diff_mu_mapped_face(
                1, dmc_mu, dmr_mu, s_rcp[14][cell_in_cta], s_rcp[10][cell_in_cta],
                s_rcp[12][cell_in_cta], inv_jc, s_inv_jacv[s_c][mc + 1], c_df_base * mu_r,
                c_ff_base * mu_r, s_c, mc, mc + 1, lane_q, s_f, rh
              );
            } else {
              const double c_w = -LBO_HALF_SQRT3 * (mu_r * inv_vp1_sq * prm.rdv2_1_sq * conffac_q);
              rh[2] += c_w * (s_f[s_c][0][mc][lane_q] + LBO_SQRT3 * s_f[s_c][2][mc][lane_q]);
              rh[3] += c_w * (s_f[s_c][1][mc][lane_q] + LBO_SQRT3 * s_f[s_c][3][mc][lane_q]);
              rh[5] += c_w * (s_f[s_c][4][mc][lane_q] + LBO_SQRT3 * s_f[s_c][5][mc][lane_q]);
            }
          }
        }
      }
    }

    // Phase 3: Warp-convergent inverse WHT + single coalesced rhs RMW + exact cflrate update.
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      rh[v] = lbo_wht_inv8(rh[v], lane_q);
    }

    if (active) {
      const long linc = phase_base_conf + (long)r * prm.pa[4] + (long)imu * prm.pa[5];
      double *rhs_cell = prm.rhs_d + linc * 48L;
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        rhs_cell[lbo_phase_idx(pmap, v)] += rh[v];
      }
    }

    // Advance circular ring buffer by 2 rows with explicit WAR and RAW barriers.
    if (step + 1 < n_steps) {
      __syncthreads(); // WAR barrier: all warps finished reading slots (2*step, 2*step + 1) & 3.
      const int r_new0 = r_base + 3;
      const int r_new1 = r_base + 4;
      lbo_stage_two_rows<MAPPED>(
        prm, jacobvel_d, phase_base_conf, jacv_base_conf, m_begin, m_end, r_new0,
        (r_new0 - r_begin + 1) & 3, r_new1, (r_new1 - r_begin + 1) & 3, tid, lane_q, pmap, dv_local,
        dm_local, need_mu_halo, s_f, s_inv_jacv
      );
      __syncthreads(); // RAW barrier: new rows visible before step + 1.
    }
  }
}

template <bool MAPPED>
static void
dg_up_lbo_gk_3x2v_advance_cu(
  struct dg_updater_lbo_gyrokinetic *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (update_rng->volume <= 0) {
    return; // Empty range: zero blocks is an invalid launch configuration.
  }

  const int nvpar = gkyl_range_shape(update_rng, LBO_3X2V_VPAR);
  const int nmu = gkyl_range_shape(update_rng, LBO_3X2V_MU);
  if (nvpar < 2 || nmu < 2) {
    // Degenerate 1-cell velocity dimension reads a ghost cell via boundary_surf(edge=-1):
    // delegate directly to the already-constructed hyper-DG solvers.
    struct timespec wst = gkyl_wall_clock();
    gkyl_hyper_dg_advance(up->coll.drag, update_rng, fin, cflrate, rhs);
    up->coll.drag_tm += gkyl_time_diff_now_sec(wst);
    wst = gkyl_wall_clock();
    gkyl_hyper_dg_advance(up->coll.diff, update_rng, fin, cflrate, rhs);
    up->coll.diff_tm += gkyl_time_diff_now_sec(wst);
    return;
  }

  assert(fin->ncomp == 48 && rhs->ncomp == 48 && cflrate->ncomp == 1);

  const long ncx = gkyl_range_shape(update_rng, 0);
  const long ncy = gkyl_range_shape(update_rng, 1);
  const long ncz = gkyl_range_shape(update_rng, 2);
  const long nconf = ncx * ncy * ncz;
  const int nv_chunks = (nvpar + LBO_3X2V_TV_CHUNK - 1) / LBO_3X2V_TV_CHUNK;
  const int nm_tiles = (nmu + LBO_3X2V_TMU - 1) / LBO_3X2V_TMU;

  // Guard CUDA grid dimensions (gridDim.x < 2^31, gridDim.y/z <= 65535).
  assert(nconf > 0 && nconf < (1L << 31));
  assert(nv_chunks > 0 && nv_chunks <= 65535);
  assert(nm_tiles > 0 && nm_tiles <= 65535);

  struct lbo_3x2v_params prm = {};
  prm.fin_d = (const double *)fin->data;
  prm.cfl_d = (double *)cflrate->data;
  prm.rhs_d = (double *)rhs->data;
  prm.vmap = up->inp_3x2v.vmap;
  prm.vmap_prime = up->inp_3x2v.vmap_prime;
  prm.jacobvel = up->inp_3x2v.jacobvel;
  prm.bmag_inv = up->inp_3x2v.bmag_inv;
  prm.nu_sum[0] = up->inp_3x2v.nu_sum[0];
  prm.nu_sum[1] = up->inp_3x2v.nu_sum[1];
  prm.nu_prim[0] = up->inp_3x2v.nu_prim_moms_sum[0];
  prm.nu_prim[1] = up->inp_3x2v.nu_prim_moms_sum[1];
  prm.m2self[0] = up->inp_3x2v.m2self[0];
  prm.m2self[1] = up->inp_3x2v.m2self[1];
  prm.dx3 = up->grid.dx[LBO_3X2V_VPAR];
  prm.dx4 = up->grid.dx[LBO_3X2V_MU];
  prm.rdv2_0 = 2.0 / prm.dx3;
  prm.rdv2_1 = 2.0 / prm.dx4;
  prm.rdv2_0_sq = prm.rdv2_0 * prm.rdv2_0;
  prm.rdv2_1_sq = prm.rdv2_1 * prm.rdv2_1;
  prm.mass = up->inp_3x2v.mass;
  prm.vpar_max = up->inp_3x2v.vpar_max;
  prm.vpar_max_sq = up->inp_3x2v.vpar_max_sq;
  for (int i = 0; i < 6; ++i) {
    prm.pa[i] = update_rng->ac[i];
    prm.ja[i] = up->inp_3x2v.jacobvel_range.ac[i];
  }
  for (int i = 0; i < 4; ++i) {
    prm.ca[i] = up->inp_3x2v.conf_range.ac[i];
  }
  for (int i = 0; i < 3; ++i) {
    prm.va[i] = up->inp_3x2v.vel_range.ac[i];
  }
  for (int i = 0; i < 5; ++i) {
    prm.lo[i] = update_rng->lower[i];
    prm.up[i] = update_rng->upper[i];
  }
  prm.ncy = (uint32_t)ncy;
  prm.ncz = (uint32_t)ncz;

  struct timespec wst = gkyl_wall_clock();
  dim3 grid_dim((unsigned int)nconf, (unsigned int)nv_chunks, (unsigned int)nm_tiles);
  dg_up_lbo_gk_3x2v_wht_cu_ker<MAPPED>
    <<<grid_dim, LBO_3X2V_THREADS, 0, gkyl_cu_active_stream()>>>(prm);
  up->coll.drag_tm += gkyl_time_diff_now_sec(wst);
}

} // namespace

dg_updater_lbo_gyrokinetic_advance_t
gkyl_dg_updater_lbo_gyrokinetic_3x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range,
  const struct gkyl_dg_lbo_gyrokinetic_drag_auxfields *drag_inp,
  const struct gkyl_dg_lbo_gyrokinetic_diff_auxfields *diff_inp, double mass,
  const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map,
  struct dg_updater_lbo_gyrokinetic_3x2v_inp *inp
)
{
  if (cbasis->ndim != GK_3X2V_CDIM || pbasis->ndim != GK_3X2V_PDIM ||
      cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || cbasis->poly_order != 1 ||
      pbasis->b_type != GKYL_BASIS_MODAL_GKHYBRID || pbasis->num_basis != 48) {
    return 0;
  }

  assert(
    vel_map->vmap->ncomp == 4 && vel_map->vmap_prime->ncomp == 2 && vel_map->jacobvel->ncomp == 1
  );

  const int vdim = GK_3X2V_PDIM - GK_3X2V_CDIM;
  inp->conf_range = *conf_range;
  inp->vel_range = vel_map->local_vel;
  inp->jacobvel_range = vel_map->local;
  inp->vmap = vel_map->vmap->on_dev;
  inp->vmap_prime = vel_map->vmap_prime->on_dev;
  inp->jacobvel = vel_map->jacobvel->on_dev;
  inp->bmag_inv = gk_geom->geo_corn.bmag_inv->on_dev;
  inp->nu_sum[LBO_3X2V_DRAG] = drag_inp->nuSum->on_dev;
  inp->nu_prim_moms_sum[LBO_3X2V_DRAG] = drag_inp->nuPrimMomsSum->on_dev;
  inp->m2self[LBO_3X2V_DRAG] = drag_inp->m2self->on_dev;
  inp->nu_sum[LBO_3X2V_DIFF] = diff_inp->nuSum->on_dev;
  inp->nu_prim_moms_sum[LBO_3X2V_DIFF] = diff_inp->nuPrimMomsSum->on_dev;
  inp->m2self[LBO_3X2V_DIFF] = diff_inp->m2self->on_dev;
  inp->mass = mass;
  // Exact admission bounds of the drag and diffusion equations (dg_lbo_gyrokinetic_drag_cu.cu).
  inp->vpar_max = GKYL_MAX2(fabs(vel_map->vbounds[0]), vel_map->vbounds[vdim]);
  inp->vpar_max_sq = pow(inp->vpar_max, 2);
  inp->num_cbasis = cbasis->num_basis;

  return vel_map->is_identity ? dg_up_lbo_gk_3x2v_advance_cu<false> :
                                dg_up_lbo_gk_3x2v_advance_cu<true>;
}
