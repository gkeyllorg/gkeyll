/* -*- c++ -*- */

// Direct non-RDC (-rdc=false) CUDA fast path for 2x2v serendipity p=2 collisionless
// Vlasov-Maxwell (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, identity
// pos/vel maps, C0 linear velocity map, HO nq=4 velocity surface flux, velocity
// zero-flux boundaries).
//
// Fused 2D (ivx, ivy) 4x4 velocity-tile kernel (128 threads = 4 warps/CTA, ~22.5 KiB
// static SMEM -> 4 CTAs/SM on sm_120/sm_89/sm_86, 2 unconditional CTA barriers B0/B1
// + optional CTA-uniform B2 when m1i_out != NULL):
//   - Eliminates global vel_flux_surf allocation and prior clear(rhs)/clear(cflrate)
//     when overwrite flags are set.
//   - Reuses SymPy-verified 2D conf triple-product C_g (8x8) and GL4 V2d/Vw2d tables
//     from gkyl_vlasov_colless_p2_tables_priv.h.
//   - Constant-sign modal velocity-face collapse with conservative CFL bound + exact
//     64-node GL4 Lax flux fallback (with bitwise exponent-safe band-peeling).
//   - Pure-modal E_vol + Bz_vol (exact 2v velocity operators, exponent-safe hot/cold
//     split, non-contracted Bz_vol inner arithmetic).
//   - Optional unconditional 16-component fused M1i (dH/dv) accumulation.
//   - Strictly STACK:0 LOCAL:0 and USE_STRICT_FP=1 clean.

#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_colless_2x2v_p2_priv.h>
#include <gkyl_util.h>
}

#include <gkyl_vlasov_colless_p2_tables_priv.h>

namespace
{

constexpr int C22_WARP_SIZE = 32;
constexpr int C22_WARPS_PER_BLOCK = 4;
constexpr int C22_THREADS = C22_WARPS_PER_BLOCK * C22_WARP_SIZE;
constexpr int C22_TX = 4;
constexpr int C22_TY = 4;
constexpr int C22_CONF_TILE = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
constexpr int C22_MIN_CTAS = 4;
constexpr int C22_SMEM_PER_SM = 233472;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
constexpr int C22_MIN_CTAS = 4;
constexpr int C22_SMEM_PER_SM = 233472;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
constexpr int C22_MIN_CTAS = 3;
constexpr int C22_SMEM_PER_SM = 167936;
#elif defined(__CUDA_ARCH__) && \
  (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr int C22_MIN_CTAS = 4;
constexpr int C22_SMEM_PER_SM = 102400;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
constexpr int C22_MIN_CTAS = 2;
constexpr int C22_SMEM_PER_SM = 65536;
#else
constexpr int C22_MIN_CTAS = 3;
constexpr int C22_SMEM_PER_SM = 98304;
#endif

// Strict-FP-aware FMA helper (honors USE_STRICT_FP=1 / -DGKYL_FP_CONTRACT_OFF).
__device__ __forceinline__ double
c22_fma(double a, double b, double c)
{
#ifdef GKYL_FP_CONTRACT_OFF
  return a * b + c;
#else
  return fma(a, b, c);
#endif
}

__device__ __forceinline__ double
c22_mul_rn(double a, double b)
{
  return __dmul_rn(a, b);
}

__device__ __forceinline__ double
c22_add_rn(double a, double b)
{
  return __dadd_rn(a, b);
}

// Exact 1D orthonormal Legendre & 2v Hamiltonian constants (CRITICAL: 2v has 1/2
// vs 3v's 1/(2*sqrt(2)) — NEVER reuse 3v DH_LIN/DH_QUAD!).
constexpr double C22_C0 = 0.70710678118654752440; // sqrt(1/2)
constexpr double C22_C1 = 1.22474487139158904910; // sqrt(3/2)
constexpr double C22_C2 = 1.58113883008418966599; // sqrt(5/2)

constexpr double C22_SQRT3 = 1.73205080756887729353; // sqrt(3)
constexpr double C22_SQRT5 = 2.23606797749978969641; // sqrt(5)
constexpr double C22_SQRT15 = 3.87298334620741688518; // sqrt(15)
constexpr double C22_INV_SQRT3 = 0.57735026918962576451; // 1/sqrt(3)
constexpr double C22_TWO_INV_SQRT5 = 0.89442719099991587856; // 2/sqrt(5)
constexpr double C22_TWO_INV_SQRT15 = 0.51639777949432220593; // 2/sqrt(15)

constexpr double C22_DH_LIN = 0.86602540378443864676; // sqrt(3)/2
constexpr double C22_DH_QUAD = 3.35410196624968454461; // 3*sqrt(5)/2
constexpr double C22_MV_01 = 1.93649167310370844259; // sqrt(15)/2 = DH_QUAD/sqrt(3)
constexpr double C22_MV_12 = 1.73205080756887729353; // sqrt(3) = DH_QUAD*2/sqrt(15)

// 4-pt Gauss-Legendre positive abscissas & orthonormal Legendre values/weights.
constexpr double C22_GL4_AX0 = 0.86113631159405257522;
constexpr double C22_GL4_AX1 = 0.33998104358485626480;
constexpr double C22_P1_0 = 1.05467228119388508190;
constexpr double C22_P1_1 = 0.41639003950091302267;
constexpr double C22_P2_0 = 0.96818446468440310935;
constexpr double C22_P2_1 = -0.51643051323177747462;
constexpr double C22_W0_0 = 0.24597051986528997762;
constexpr double C22_W0_1 = 0.46113626132125761868;
constexpr double C22_W1_0 = 0.36687286304546407177;
constexpr double C22_W1_1 = 0.27154674679354467980;
constexpr double C22_W2_0 = 0.33678765702728169062;

// Exact 2x2v serendipity p=2 structured (u, a) <-> stock flat phase[0..47] bijection.
// Structured index: u=0..3 -> u*8 + a (a=0..7); u=4..7 -> 32 + (u-4)*4 + a (a=0..3).
__device__ static const int8_t ro_phase_idx_2x2v[8][8] = {
  {0, 1, 2, 5, 11, 12, 19, 20}, // u=0 (0,0)
  {3, 6, 7, 15, 21, 22, 32, 33}, // u=1 (1,0)
  {4, 8, 9, 16, 25, 26, 35, 36}, // u=2 (0,1)
  {10, 17, 18, 31, 37, 38, 44, 45}, // u=3 (1,1)
  {13, 23, 24, 34, -1, -1, -1, -1}, // u=4 (2,0)
  {14, 28, 29, 41, -1, -1, -1, -1}, // u=5 (0,2)
  {27, 39, 40, 46, -1, -1, -1, -1}, // u=6 (2,1)
  {30, 42, 43, 47, -1, -1, -1, -1} // u=7 (1,2)
};

// Inverse bijection: flat stock index m (0..47) -> structured slot s (0..47).
__device__ static const uint8_t ro_stock_to_struct_2x2v[48] = {
  0,  1,  2,  8,  16, 3,  9,  10, 17, 18, 24, 4,  5,  32, 36, 11, 19, 25, 26, 6,  7,  12, 13, 33,
  34, 20, 21, 40, 37, 38, 44, 27, 14, 15, 35, 22, 23, 28, 29, 41, 42, 39, 45, 46, 30, 31, 43, 47
};

// 2D conf mode a -> x-degree cx and y-degree cy:
// a:  0:(0,0), 1:(1,0), 2:(0,1), 3:(1,1), 4:(2,0), 5:(0,2), 6:(2,1), 7:(1,2)
__device__ __forceinline__ int
c22_conf_dx(int a)
{
  return (int)((0x12021010u >> (a * 4)) & 3u);
}

__device__ __forceinline__ int
c22_conf_dy(int a)
{
  return (int)((0x21201100u >> (a * 4)) & 3u);
}

__device__ __forceinline__ int
c22_struct_idx(int u, int a)
{
  return (u < 4) ? (u * 8 + a) : (32 + (u - 4) * 4 + a);
}

__device__ __forceinline__ double
c22_read_ua(const double *f_struct, int u, int a)
{
  if (u >= 4 && a >= 4) {
    return 0.0;
  }
  return f_struct[c22_struct_idx(u, a)];
}

// 32-slot packed tile mapping (excludes 4 unused corners of 6x6 halo):
//   Interior (lx=0..3, ly=0..3): ly*4 + lx (0..15)
//   Left halo (lx=-1, ly=0..3):  16 + ly   (16..19)
//   Right halo (lx=4, ly=0..3):  20 + ly   (20..23)
//   Bottom halo (ly=-1, lx=0..3):24 + lx   (24..27)
//   Top halo (ly=4, lx=0..3):    28 + lx   (28..31)
__device__ __forceinline__ int
c22_tile_slot(int ly, int lx)
{
  if (lx >= 0 && lx < C22_TX && ly >= 0 && ly < C22_TY) {
    return ly * C22_TX + lx;
  }
  if (lx < 0) {
    return 16 + ly;
  }
  if (lx >= C22_TX) {
    return 20 + ly;
  }
  if (ly < 0) {
    return 24 + lx;
  }
  return 28 + lx;
}

// Exact IEEE-754 binary64 bitwise safe-band & power-of-2 scaling helpers
// (zero libdevice frexp/ldexp calls, strictly STACK:0 LOCAL:0).
__device__ __forceinline__ bool
c22_is_finite(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return exp_bits != 0x7ff00000u;
}

__device__ __forceinline__ bool
c22_in_safe_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x33700000u) <= 0x19000000u; // unbiased e in [-200, +200]
}

__device__ __forceinline__ bool
c22_in_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  if ((hi | lo) == 0u) {
    return true;
  }
  return c22_in_safe_band_nz(x);
}

__device__ __forceinline__ bool
c22_in_modal_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  if ((hi | lo) == 0u) {
    return true;
  }
  const unsigned exp_bits = hi & 0x7ff00000u;
  return (exp_bits - 0x33200000u) <= 0x19a00000u; // unbiased e in [-205, +205]
}

__device__ __forceinline__ double
c22_pow2(int k)
{
  // Exact 2^k for k in [-1022, +1023] via IEEE-754 bit construction.
  const unsigned hi = (unsigned)(k + 1023) << 20;
  return __hiloint2double((int)hi, 0);
}

__device__ __forceinline__ int
c22_unbiased_exp(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  if ((hi | lo) == 0u) {
    return -2000;
  }
  const int e = (int)(hi >> 20);
  if (e == 0x7ff) {
    return 2000;
  }
  if (e == 0) {
    // Subnormal: normalize by multiplying by 2^54.
    const double xn = x * c22_pow2(54);
    const unsigned hin = ((unsigned)__double2hiint(xn)) & 0x7fffffffu;
    return (int)(hin >> 20) - 1023 - 54;
  }
  return e - 1023;
}

__device__ __forceinline__ double
c22_ldexp_pow2(double x, int k)
{
  if (k == 0 || x == 0.0 || !c22_is_finite(x)) {
    return x;
  }
  while (k > 1023) {
    x *= c22_pow2(1023);
    k -= 1023;
  }
  while (k < -1022) {
    x *= c22_pow2(-1022);
    k += 1022;
  }
  return x * c22_pow2(k);
}

// Exponent-safe CFL computation: 2.5 * dv1 * alpha_max / cfl_jmin.
__device__ __forceinline__ double
c22_safe_cfl(double dv1, double amax, double cfl_jmin)
{
  if (!c22_is_finite(dv1) || !c22_is_finite(amax) || !c22_is_finite(cfl_jmin) || amax == 0.0) {
    return (2.5 * dv1 * amax) / cfl_jmin;
  }
  if (c22_in_safe_band_nz(dv1) && c22_in_safe_band_nz(amax) && c22_in_safe_band_nz(cfl_jmin)) {
    return (2.5 * dv1 * amax) / cfl_jmin;
  }
  const int ed = c22_unbiased_exp(dv1);
  const int ea = c22_unbiased_exp(amax);
  const int ej = c22_unbiased_exp(cfl_jmin);
  const double d_s = c22_ldexp_pow2(dv1, -ed);
  const double a_s = c22_ldexp_pow2(amax, -ea);
  const double j_s = c22_ldexp_pow2(cfl_jmin, -ej);
  return c22_ldexp_pow2((2.5 * d_s * a_s) / j_s, ed + ea - ej);
}

// Exponent-safe Lorentz alpha = e_val + b_val * vt_val (handles Inf/NaN/overflow).
__device__ __forceinline__ double
c22_lorentz_alpha_cold(double e_val, double b_val, double vt_val)
{
  if (b_val == 0.0 && c22_is_finite(vt_val)) {
    return e_val;
  }
  if (!c22_is_finite(e_val) || !c22_is_finite(b_val) || !c22_is_finite(vt_val)) {
    return c22_add_rn(e_val, c22_mul_rn(b_val, vt_val));
  }
  const int eb = c22_unbiased_exp(b_val);
  const int ev = c22_unbiased_exp(vt_val);
  const int ee = c22_unbiased_exp(e_val);
  const int ep = (eb == -2000 || ev == -2000) ? -2000 : (eb + ev);
  const int emax = (ee > ep) ? ee : ep;
  if (emax == -2000) {
    return 0.0;
  }
  if (emax >= -200 && emax <= 200 && eb >= -400 && eb <= 400 && ev >= -400 && ev <= 400) {
    return c22_add_rn(e_val, c22_mul_rn(b_val, vt_val));
  }
  const double e_s = (ee == -2000) ? 0.0 : c22_ldexp_pow2(e_val, -emax);
  const double bv_s = (ep == -2000) ?
                        0.0 :
                        c22_mul_rn(c22_ldexp_pow2(b_val, -eb), c22_ldexp_pow2(vt_val, -ev)) *
                          c22_ldexp_pow2(1.0, ep - emax);
  return c22_ldexp_pow2(c22_add_rn(e_s, bv_s), emax);
}

// Exponent-safe pointwise Lax flux: 0.5 * jac * (alpha*(fr+fl) - |alpha|*(fr-fl)).
__device__ __forceinline__ double
c22_lax_node_cold(double jac, double alpha, double fl, double fr)
{
  const double aa = fabs(alpha);
  if (!c22_is_finite(jac) || !c22_is_finite(alpha) || !c22_is_finite(fl) || !c22_is_finite(fr)) {
    return 0.5 * jac * (alpha * (fr + fl) - aa * (fr - fl));
  }
  if (alpha == 0.0 || jac == 0.0 || (fl == 0.0 && fr == 0.0)) {
    return 0.0;
  }
  const double f_up = (alpha > 0.0) ? fl : fr;
  if (f_up == 0.0) {
    return 0.0;
  }
  const int ej = c22_unbiased_exp(jac);
  const int ea = c22_unbiased_exp(alpha);
  const int ef = c22_unbiased_exp(f_up);
  const double val = c22_mul_rn(
    c22_mul_rn(c22_ldexp_pow2(jac, -ej), c22_ldexp_pow2(alpha, -ea)), c22_ldexp_pow2(f_up, -ef)
  );
  return c22_ldexp_pow2(val, ej + ea + ef);
}

struct c22_geom {
  long pa[5]; // phase_range (local_ext) acoeff[0..4]
  long ra[5]; // rhs_range acoeff[0..4]
  long ca[3]; // conf_range acoeff[0..2]
  long va[3]; // vel_range acoeff[0..2]
  long ha[3]; // hamil_range acoeff[0..2]

  int lo[4];
  int up[4];
  int shape[4];

  double glo2; // phase_grid->lower[2] (vx)
  double glo3; // phase_grid->lower[3] (vy)
  double dx[4];
  double rdx[4]; // 2.0 / dx[d]
  double skip_thresh_scaled;
  int zero_flux[8];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

__device__ __forceinline__ long
ridx_2d(const long a[3], int i0, int i1)
{
  return a[0] + (long)i0 * a[1] + (long)i1 * a[2];
}

__device__ __forceinline__ long
ridx_4d(const long a[5], int i0, int i1, int i2, int i3)
{
  return a[0] + (long)i0 * a[1] + (long)i1 * a[2] + (long)i2 * a[3] + (long)i3 * a[4];
}

__device__ __forceinline__ void
c22_decode_tiled_conf(int c_lin, const struct c22_geom &geo, int &ix, int &iy)
{
  const int nx = geo.shape[0];
  const int ny = geo.shape[1];
  const int ntx = (nx + C22_CONF_TILE - 1) / C22_CONF_TILE;
  const int cells_per_row_strip = nx * C22_CONF_TILE;
  const int ty = c_lin / cells_per_row_strip;
  const int rem_strip = c_lin - ty * cells_per_row_strip;
  const int ty_h = ((ty + 1) * C22_CONF_TILE <= ny) ? C22_CONF_TILE : (ny - ty * C22_CONF_TILE);
  const int tile_cells = C22_CONF_TILE * ty_h;
  const int tx = rem_strip / tile_cells;
  const int rem_tile = rem_strip - tx * tile_cells;
  const int tx_w = ((tx + 1) * C22_CONF_TILE <= nx) ? C22_CONF_TILE : (nx - tx * C22_CONF_TILE);
  (void)ntx;
  const int ly = rem_tile / tx_w;
  const int lx = rem_tile - ly * tx_w;
  ix = tx * C22_CONF_TILE + lx;
  iy = ty * C22_CONF_TILE + ly;
}

struct c22_smem {
  // 32-slot packed velocity tile (16 interior + 16 halos, stride 49 = zero bank conflicts).
  double f_tile[32][49];

  // Shared velocity face fluxes (compact orthonormal [0..19]) & CFL rates.
  double fhat_vx[C22_TY][C22_TX + 1][20];
  double fhat_vy[C22_TY + 1][C22_TX][20];
  double cfl_vx[C22_TY][C22_TX + 1];
  double cfl_vy[C22_TY + 1][C22_TX];

  // Conf-space EM operators (stride 9 = zero bank conflicts) and 16-node GL4 values.
  double C_Ex[8][9];
  double C_Ey[8][9];
  double C_Bz[8][9];
  double Ex_nod[16];
  double Ey_nod[16];
  double Bz_nod[16];

  // Configuration-space position Jacobian inverses: [0..2]=x(lo,c,hi), [3..5]=y(lo,c,hi).
  double jpos_inv[6];

  // Disjoint Phase 1 per-warp buffer (48 doubles/warp) / Phase 2f M1i reduction (16 doubles/warp),
  // strictly separated by CTA barrier B1.
  union {
    double warp_buf[C22_WARPS_PER_BLOCK][48];
    double m1i_warp[C22_WARPS_PER_BLOCK][16];
  } u;

  // Per-component EM flags (bit0: nonzero, bit1: has_nonfinite, bit2: out_of_band).
  uint32_t eb_flags_w[3];
};

// Velocity trace at normal face +-1 for structured f_s[48] -> out[20] ((k_vt, a) layout).
// k_vt=0 (0..7): a=0..7; k_vt=1 (8..15): a=0..7; k_vt=2 (16..19): a=0..3.
__device__ __forceinline__ double
c22_trace_vel_mode(const double *f_s, int dir, int mode20, double ev1)
{
  const int k_vt = mode20 >> 3;
  const int a = mode20 & 7;
  if (dir == 0) {
    // vx normal, vy transverse:
    // k_vt=0: u=(0, 1, 4); k_vt=1: u=(2, 3, 6); k_vt=2: u=(5, 7, -1)
    if (k_vt == 0) {
      double v = c22_fma(ev1, f_s[8 + a], C22_C0 * f_s[a]);
      if (a < 4) {
        v = c22_fma(C22_C2, f_s[32 + a], v);
      }
      return v;
    }
    if (k_vt == 1) {
      double v = c22_fma(ev1, f_s[24 + a], C22_C0 * f_s[16 + a]);
      if (a < 4) {
        v = c22_fma(C22_C2, f_s[40 + a], v);
      }
      return v;
    }
    return c22_fma(ev1, f_s[44 + a], C22_C0 * f_s[36 + a]);
  } else {
    // vy normal, vx transverse:
    // k_vt=0: u=(0, 2, 5); k_vt=1: u=(1, 3, 7); k_vt=2: u=(4, 6, -1)
    if (k_vt == 0) {
      double v = c22_fma(ev1, f_s[16 + a], C22_C0 * f_s[a]);
      if (a < 4) {
        v = c22_fma(C22_C2, f_s[36 + a], v);
      }
      return v;
    }
    if (k_vt == 1) {
      double v = c22_fma(ev1, f_s[24 + a], C22_C0 * f_s[8 + a]);
      if (a < 4) {
        v = c22_fma(C22_C2, f_s[44 + a], v);
      }
      return v;
    }
    return c22_fma(ev1, f_s[40 + a], C22_C0 * f_s[32 + a]);
  }
}

// Exponent-safe trace of a single mode on the cold velocity-face path.
__device__ __forceinline__ double
c22_trace_vel_mode_cold(const double *f_s, int dir, int mode20, double ev1, int ef_shift)
{
  const int k_vt = mode20 >> 3;
  const int a = mode20 & 7;
  double f0 = 0.0, f1 = 0.0, f2 = 0.0;
  if (dir == 0) {
    if (k_vt == 0) {
      f0 = f_s[a];
      f1 = f_s[8 + a];
      f2 = (a < 4) ? f_s[32 + a] : 0.0;
    } else if (k_vt == 1) {
      f0 = f_s[16 + a];
      f1 = f_s[24 + a];
      f2 = (a < 4) ? f_s[40 + a] : 0.0;
    } else {
      f0 = f_s[36 + a];
      f1 = f_s[44 + a];
    }
  } else {
    if (k_vt == 0) {
      f0 = f_s[a];
      f1 = f_s[16 + a];
      f2 = (a < 4) ? f_s[36 + a] : 0.0;
    } else if (k_vt == 1) {
      f0 = f_s[8 + a];
      f1 = f_s[24 + a];
      f2 = (a < 4) ? f_s[44 + a] : 0.0;
    } else {
      f0 = f_s[32 + a];
      f1 = f_s[40 + a];
    }
  }
  const double s0 = c22_mul_rn(C22_C0, c22_ldexp_pow2(f0, ef_shift));
  const double s1 = c22_mul_rn(ev1, c22_ldexp_pow2(f1, ef_shift));
  const double s2 = (f2 != 0.0) ? c22_mul_rn(C22_C2, c22_ldexp_pow2(f2, ef_shift)) : 0.0;
  return c22_add_rn(c22_add_rn(s0, s1), s2);
}

// Warp-level evaluation of ONE interior 2x2v velocity face (dir=0: vx, dir=1: vy).
__device__ __forceinline__ void
c22_eval_vel_face_warp(
  int lane, int dir, const struct c22_geom &geo, const struct c22_smem &s,
  const double *__restrict__ qmem_d, bool has_E_nz, bool has_Bz_nz, bool eb_has_nonfinite,
  bool eb_band_ok, const double *__restrict__ f_l, const double *__restrict__ f_r,
  const double *__restrict__ h_r, const double *__restrict__ jvs_l,
  const double *__restrict__ jvs_r, double *__restrict__ scr, double *__restrict__ m_out,
  double *__restrict__ cfl_out
)
{
  // Exact 2v jacob_vel_surf stride-4 convention:
  //   vx (dir=0): jac = jvs_r[4], cfl_jmin = min(jvs_l[0], jvs_r[0]), +Bz * dH/dvy / jvs_r[4]
  //   vy (dir=1): jac = jvs_r[0], cfl_jmin = min(jvs_l[4], jvs_r[4]), -Bz * dH/dvx / jvs_r[0]
  const double jac = (dir == 0) ? jvs_r[4] : jvs_r[0];
  const double cfl_jmin = (dir == 0) ? fmin(jvs_l[0], jvs_r[0]) : fmin(jvs_l[4], jvs_r[4]);
  const double sgn_B = (dir == 0) ? 1.0 : -1.0;
  const double rdx_n = (dir == 0) ? geo.rdx[2] : geo.rdx[3];
  const double rdx_t = (dir == 0) ? geo.rdx[3] : geo.rdx[2];
  const double h_lin = (dir == 0) ? h_r[2] : h_r[1];
  const double h_quad = (dir == 0) ? h_r[5] : h_r[4];
  const double *E_nod = (dir == 0) ? s.Ex_nod : s.Ey_nod;
  const double(*C_E)[9] = (dir == 0) ? s.C_Ex : s.C_Ey;

  // Check if distribution functions on both sides lie in safe band.
  bool f_ok_lane = c22_in_safe_band(f_l[lane]) && c22_in_safe_band(f_r[lane]);
  if (lane < 16) {
    f_ok_lane = f_ok_lane && c22_in_safe_band(f_l[32 + lane]) && c22_in_safe_band(f_r[32 + lane]);
  }
  const bool f_band_ok = __all_sync(0xffffffffu, f_ok_lane);

  // Transverse velocity parameters derived directly from hamiltonian (hamil[1,2,4,5]).
  double v_t_mid = 0.0;
  double v_t_lin = 0.0;
  bool vel_band_ok = c22_in_safe_band_nz(jac) && c22_in_safe_band_nz(rdx_n);
  if (has_Bz_nz) {
    vel_band_ok = vel_band_ok && c22_in_safe_band_nz(rdx_t) && c22_in_safe_band(h_lin) &&
                  c22_in_safe_band(h_quad);
    if (vel_band_ok) {
      const double inv_j = rdx_t / jac;
      v_t_mid = inv_j * (C22_DH_LIN * h_lin);
      v_t_lin = inv_j * (C22_DH_QUAD * h_quad);
      vel_band_ok = c22_in_safe_band(v_t_mid) && c22_in_safe_band(v_t_lin);
    }
  }

  // Exact 64-node GL4 sign & peak check across 32 lanes (i=lane&15, vh=lane>>4 -> 2 vt nodes/lane).
  const int i_conf = lane & 15;
  const int vh = lane >> 4;
  const double ax_vh = vh ? C22_GL4_AX1 : C22_GL4_AX0;

  double amax_cfl = 0.0;
  int const_sign = 0;

  if (eb_band_ok && vel_band_ok && f_band_ok) {
    const double e_i = has_E_nz ? E_nod[i_conf] : 0.0;
    const double b_i = has_Bz_nz ? (sgn_B * s.Bz_nod[i_conf]) : 0.0;
    const double vt_lo = c22_fma(-ax_vh, v_t_lin, v_t_mid);
    const double vt_hi = c22_fma(ax_vh, v_t_lin, v_t_mid);
    const double a_lo = has_Bz_nz ? c22_fma(b_i, vt_lo, e_i) : e_i;
    const double a_hi = has_Bz_nz ? c22_fma(b_i, vt_hi, e_i) : e_i;

    const double a_scale =
      fabs(e_i) + (has_Bz_nz ? (fabs(b_i) * (fabs(v_t_mid) + fabs(v_t_lin) * ax_vh)) : 0.0);
    const double margin_lane = 32.0 * DBL_EPSILON * a_scale;
    const bool lane_pos = (a_lo >= margin_lane) && (a_hi >= margin_lane);
    const bool lane_neg = (a_lo <= -margin_lane) && (a_hi <= -margin_lane);

    double amax_peak = fmax(fabs(a_lo), fabs(a_hi));
    double margin_max = margin_lane;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      amax_peak = fmax(amax_peak, __shfl_xor_sync(0xffffffffu, amax_peak, off));
      margin_max = fmax(margin_max, __shfl_xor_sync(0xffffffffu, margin_max, off));
    }

    const bool rate_ok = (margin_max <= 1e-12 * amax_peak);
    if (rate_ok) {
      if (__all_sync(0xffffffffu, lane_pos)) {
        const_sign = 1;
        amax_cfl = amax_peak + margin_max;
      } else if (__all_sync(0xffffffffu, lane_neg)) {
        const_sign = -1;
        amax_cfl = amax_peak + margin_max;
      }
    }
  }

  if (const_sign != 0) {
    // ------------------------------------------------------------------------
    // Fast Path: Exact constant-sign modal velocity-face collapse!
    //   M_ortho = jac * ((C_E + sgn_B*v_t_mid*C_Bz) @ F_up + sgn_B*v_t_lin * C_Bz @ (X_1d @ F_up))
    // ------------------------------------------------------------------------
    const double *f_up = (const_sign > 0) ? f_l : f_r;
    const double ev1 = (const_sign > 0) ? C22_C1 : -C22_C1;
    if (lane < 20) {
      scr[lane] = c22_trace_vel_mode(f_up, dir, lane, ev1);
    }
    __syncwarp();

    if (lane < 20) {
      const int k_vt = lane >> 3;
      const int ap = lane & 7;
      const int na = (k_vt < 2) ? 8 : 4;
      const double *ce_row = C_E[ap];
      const double *cb_row = s.C_Bz[ap];
      const double *f_row = scr + k_vt * 8;
      double acc = 0.0;
      if (!has_Bz_nz) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b < na) {
            acc = c22_fma(ce_row[b], f_row[b], acc);
          }
        }
      } else {
        const double b_mid = sgn_B * v_t_mid;
        const double b_lin = sgn_B * v_t_lin;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b < na) {
            const double cm = has_E_nz ? c22_fma(b_mid, cb_row[b], ce_row[b]) : (b_mid * cb_row[b]);
            acc = c22_fma(cm, f_row[b], acc);
          }
        }
        if (b_lin != 0.0) {
          double acc_x = 0.0;
          if (k_vt == 0) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              acc_x = c22_fma(cb_row[b], C22_INV_SQRT3 * scr[8 + b], acc_x);
            }
          } else if (k_vt == 1) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              double xf = C22_INV_SQRT3 * scr[b];
              if (b < 4) {
                xf = c22_fma(C22_TWO_INV_SQRT15, scr[16 + b], xf);
              }
              acc_x = c22_fma(cb_row[b], xf, acc_x);
            }
          } else {
            // k_vt == 2 (ap < 4): X_1d @ F_up uses ALL b=0..7 from scr[8..15]!
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              acc_x = c22_fma(cb_row[b], C22_TWO_INV_SQRT15 * scr[8 + b], acc_x);
            }
          }
          acc = c22_fma(b_lin, acc_x, acc);
        }
      }
      m_out[lane] = jac * acc;
    }
    __syncwarp();
  } else if (eb_band_ok && vel_band_ok && f_band_ok) {
    // ------------------------------------------------------------------------
    // In-Band Exact 64-Node GL4 Lax Flux Fallback (mixed-sign faces).
    // ------------------------------------------------------------------------
    if (lane < 20) {
      scr[lane] = c22_trace_vel_mode(f_l, dir, lane, C22_C1);
      scr[20 + lane] = c22_trace_vel_mode(f_r, dir, lane, -C22_C1);
    }
    __syncwarp();

    double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0;
    double gr0 = 0.0, gr1 = 0.0, gr2 = 0.0;
#pragma unroll
    for (int a = 0; a < 8; ++a) {
      const double v = __ldg(&gkyl_vc_p2_V2d[i_conf][a]);
      gl0 = c22_fma(v, scr[a], gl0);
      gl1 = c22_fma(v, scr[8 + a], gl1);
      gr0 = c22_fma(v, scr[20 + a], gr0);
      gr1 = c22_fma(v, scr[28 + a], gr1);
      if (a < 4) {
        gl2 = c22_fma(v, scr[16 + a], gl2);
        gr2 = c22_fma(v, scr[36 + a], gr2);
      }
    }

    const double p1_vh = vh ? C22_P1_1 : C22_P1_0;
    const double p2_vh = vh ? C22_P2_1 : C22_P2_0;
    const double el = c22_fma(p2_vh, gl2, C22_C0 * gl0);
    const double ol = p1_vh * gl1;
    const double fl_lo = el - ol;
    const double fl_hi = el + ol;

    const double er = c22_fma(p2_vh, gr2, C22_C0 * gr0);
    const double or_v = p1_vh * gr1;
    const double fr_lo = er - or_v;
    const double fr_hi = er + or_v;

    const double e_i = has_E_nz ? E_nod[i_conf] : 0.0;
    const double b_i = has_Bz_nz ? (sgn_B * s.Bz_nod[i_conf]) : 0.0;
    const double vt_lo = c22_fma(-ax_vh, v_t_lin, v_t_mid);
    const double vt_hi = c22_fma(ax_vh, v_t_lin, v_t_mid);
    const double a_lo = has_Bz_nz ? c22_fma(b_i, vt_lo, e_i) : e_i;
    const double a_hi = has_Bz_nz ? c22_fma(b_i, vt_hi, e_i) : e_i;

    const double aa_lo = fabs(a_lo);
    const double aa_hi = fabs(a_hi);
    const double half_jac = 0.5 * jac;
    const double f_lo = half_jac * (a_lo * (fr_lo + fl_lo) - aa_lo * (fr_lo - fl_lo));
    const double f_hi = half_jac * (a_hi * (fr_hi + fl_hi) - aa_hi * (fr_hi - fl_hi));

    // Conservative CFL as on a constant-sign face: the landed node speeds are within
    // gamma_4 * a_scale of the exact ones (with or without FMA contraction), while the
    // stock path rounds its own way, so the peak alone may undershoot both by a few ulp.
    // Add the same margin (2^-47 * a_scale >= 63 u S), which makes amax_cfl >= the exact
    // peak speed under both contracted and uncontracted IEEE-754 rounding.
    const double a_scale =
      fabs(e_i) + (has_Bz_nz ? (fabs(b_i) * (fabs(v_t_mid) + fabs(v_t_lin) * ax_vh)) : 0.0);
    double margin_max = 32.0 * DBL_EPSILON * a_scale;
    double amax_lane = fmax(aa_lo, aa_hi);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      amax_lane = fmax(amax_lane, __shfl_xor_sync(0xffffffffu, amax_lane, off));
      margin_max = fmax(margin_max, __shfl_xor_sync(0xffffffffu, margin_max, off));
    }
    amax_cfl = amax_lane + margin_max;

    // Project along v_t (j=0..3 -> k_vt=0,1,2) via 1 warp shuffle.
    const double s_val = f_lo + f_hi;
    const double d_val = f_hi - f_lo;
    const double w0_vh = vh ? C22_W0_1 : C22_W0_0;
    const double w1_vh = vh ? C22_W1_1 : C22_W1_0;
    const double w2_vh = vh ? -C22_W2_0 : C22_W2_0;

    double t0 = w0_vh * s_val;
    double t1 = w1_vh * d_val;
    double t2 = w2_vh * s_val;
    t0 += __shfl_xor_sync(0xffffffffu, t0, 16);
    t1 += __shfl_xor_sync(0xffffffffu, t1, 16);
    t2 += __shfl_xor_sync(0xffffffffu, t2, 16);

    __syncwarp(); // Safe to overwrite scr[0..47].
    if (vh == 0) {
      scr[i_conf] = t0;
      scr[16 + i_conf] = t1;
      scr[32 + i_conf] = t2;
    }
    __syncwarp();

    if (lane < 20) {
      const int k_vt = lane >> 3;
      const int ap = lane & 7;
      const double *t_row = scr + k_vt * 16;
      double acc = 0.0;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc = c22_fma(__ldg(&gkyl_vc_p2_Vw2d_T[ap][i]), t_row[i], acc);
      }
      m_out[lane] = acc;
    }
    __syncwarp();
  } else {
    // ------------------------------------------------------------------------
    // Cold Exponent-Safe / Nonfinite 64-Node GL4 Fallback (never overflows/underflows).
    // ------------------------------------------------------------------------
    // Find max finite exponent of f_l/f_r across the warp to peel f into [-1, 1].
    int ef_lane = -2000;
    bool f_has_nf_lane = !c22_is_finite(f_l[lane]) || !c22_is_finite(f_r[lane]);
    if (c22_is_finite(f_l[lane])) {
      const int e = c22_unbiased_exp(f_l[lane]);
      if (e > ef_lane) {
        ef_lane = e;
      }
    }
    if (c22_is_finite(f_r[lane])) {
      const int e = c22_unbiased_exp(f_r[lane]);
      if (e > ef_lane) {
        ef_lane = e;
      }
    }
    if (lane < 16) {
      const double fl2 = f_l[32 + lane];
      const double fr2 = f_r[32 + lane];
      f_has_nf_lane = f_has_nf_lane || !c22_is_finite(fl2) || !c22_is_finite(fr2);
      if (c22_is_finite(fl2)) {
        const int e = c22_unbiased_exp(fl2);
        if (e > ef_lane) {
          ef_lane = e;
        }
      }
      if (c22_is_finite(fr2)) {
        const int e = c22_unbiased_exp(fr2);
        if (e > ef_lane) {
          ef_lane = e;
        }
      }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      const int oe = __shfl_xor_sync(0xffffffffu, ef_lane, off);
      if (oe > ef_lane) {
        ef_lane = oe;
      }
    }
    const bool f_has_nf = __any_sync(0xffffffffu, f_has_nf_lane);
    const int ef_shift = (f_has_nf || ef_lane == -2000) ? 0 : -ef_lane;

    if (lane < 20) {
      scr[lane] = c22_trace_vel_mode_cold(f_l, dir, lane, C22_C1, ef_shift);
      scr[20 + lane] = c22_trace_vel_mode_cold(f_r, dir, lane, -C22_C1, ef_shift);
    }
    __syncwarp();

    // Re-evaluate E(i) and Bz(i) exponent-safely directly from modal qmem_d.
    double e_i = 0.0;
    double b_i = 0.0;
    if (has_E_nz && qmem_d) {
      const double *em = (dir == 0) ? &qmem_d[0] : &qmem_d[8];
      int ee = -2000;
      bool enf = false;
#pragma unroll 1
      for (int a = 0; a < 8; ++a) {
        if (!c22_is_finite(em[a])) {
          enf = true;
        } else {
          const int e = c22_unbiased_exp(em[a]);
          if (e > ee) {
            ee = e;
          }
        }
      }
      const int esh = (enf || ee == -2000) ? 0 : -ee;
      double acc = 0.0;
#pragma unroll 1
      for (int a = 0; a < 8; ++a) {
        acc = c22_add_rn(
          acc, c22_mul_rn(__ldg(&gkyl_vc_p2_V2d[i_conf][a]), c22_ldexp_pow2(em[a], esh))
        );
      }
      e_i = c22_ldexp_pow2(acc, -esh);
    }
    if (has_Bz_nz && qmem_d) {
      const double *bm = &qmem_d[40];
      int eb = -2000;
      bool bnf = false;
#pragma unroll 1
      for (int a = 0; a < 8; ++a) {
        if (!c22_is_finite(bm[a])) {
          bnf = true;
        } else {
          const int e = c22_unbiased_exp(bm[a]);
          if (e > eb) {
            eb = e;
          }
        }
      }
      const int bsh = (bnf || eb == -2000) ? 0 : -eb;
      double acc = 0.0;
#pragma unroll 1
      for (int a = 0; a < 8; ++a) {
        acc = c22_add_rn(
          acc, c22_mul_rn(__ldg(&gkyl_vc_p2_V2d[i_conf][a]), c22_ldexp_pow2(bm[a], bsh))
        );
      }
      b_i = sgn_B * c22_ldexp_pow2(acc, -bsh);
    }

    // Exponent-safe transverse velocity at x_lo = -ax_vh and x_hi = +ax_vh.
    double vt_lo = 0.0;
    double vt_hi = 0.0;
    if (has_Bz_nz) {
      const double dhl = C22_DH_LIN * h_lin;
      const double dhq = C22_DH_QUAD * h_quad;
      if (!c22_is_finite(rdx_t) || !c22_is_finite(jac) || !c22_is_finite(h_lin) ||
          !c22_is_finite(h_quad)) {
        const double inv_j = rdx_t / jac;
        vt_lo = inv_j * c22_add_rn(dhl, c22_mul_rn(-ax_vh, dhq));
        vt_hi = inv_j * c22_add_rn(dhl, c22_mul_rn(ax_vh, dhq));
      } else {
        const int er = c22_unbiased_exp(rdx_t);
        const int ej = c22_unbiased_exp(jac);
        const int eh1 = c22_unbiased_exp(h_lin);
        const int eh2 = c22_unbiased_exp(h_quad);
        const int eh = (eh1 > eh2) ? eh1 : eh2;
        if (eh > -2000) {
          const double r_s = c22_ldexp_pow2(rdx_t, -er);
          const double j_s = c22_ldexp_pow2(jac, -ej);
          const double h1_s = c22_ldexp_pow2(h_lin, -eh);
          const double h2_s = c22_ldexp_pow2(h_quad, -eh);
          const double fac = r_s / j_s;
          vt_lo =
            c22_ldexp_pow2(fac * (C22_DH_LIN * h1_s - ax_vh * C22_DH_QUAD * h2_s), er + eh - ej);
          vt_hi =
            c22_ldexp_pow2(fac * (C22_DH_LIN * h1_s + ax_vh * C22_DH_QUAD * h2_s), er + eh - ej);
        }
      }
    }

    const double a_lo = c22_lorentz_alpha_cold(e_i, b_i, vt_lo);
    const double a_hi = c22_lorentz_alpha_cold(e_i, b_i, vt_hi);
    double amax_lane = fmax(fabs(a_lo), fabs(a_hi));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      amax_lane = fmax(amax_lane, __shfl_xor_sync(0xffffffffu, amax_lane, off));
    }
    amax_cfl = amax_lane;

    // Scale alpha*jac across the warp so quadrature projection never overflows/underflows.
    double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0;
    double gr0 = 0.0, gr1 = 0.0, gr2 = 0.0;
#pragma unroll 1
    for (int a = 0; a < 8; ++a) {
      const double v = __ldg(&gkyl_vc_p2_V2d[i_conf][a]);
      gl0 = c22_add_rn(gl0, c22_mul_rn(v, scr[a]));
      gl1 = c22_add_rn(gl1, c22_mul_rn(v, scr[8 + a]));
      gr0 = c22_add_rn(gr0, c22_mul_rn(v, scr[20 + a]));
      gr1 = c22_add_rn(gr1, c22_mul_rn(v, scr[28 + a]));
      if (a < 4) {
        gl2 = c22_add_rn(gl2, c22_mul_rn(v, scr[16 + a]));
        gr2 = c22_add_rn(gr2, c22_mul_rn(v, scr[36 + a]));
      }
    }
    const double p1_vh = vh ? C22_P1_1 : C22_P1_0;
    const double p2_vh = vh ? C22_P2_1 : C22_P2_0;
    const double fl_lo =
      c22_add_rn(c22_mul_rn(C22_C0, gl0), c22_mul_rn(p2_vh, gl2)) - c22_mul_rn(p1_vh, gl1);
    const double fl_hi =
      c22_add_rn(c22_mul_rn(C22_C0, gl0), c22_mul_rn(p2_vh, gl2)) + c22_mul_rn(p1_vh, gl1);
    const double fr_lo =
      c22_add_rn(c22_mul_rn(C22_C0, gr0), c22_mul_rn(p2_vh, gr2)) - c22_mul_rn(p1_vh, gr1);
    const double fr_hi =
      c22_add_rn(c22_mul_rn(C22_C0, gr0), c22_mul_rn(p2_vh, gr2)) + c22_mul_rn(p1_vh, gr1);

    const bool flux_has_nf = f_has_nf || eb_has_nonfinite || !c22_is_finite(jac) ||
                             __any_sync(0xffffffffu, !c22_is_finite(a_lo) || !c22_is_finite(a_hi));
    int ea_max = -2000;
    if (!flux_has_nf) {
      const int e0 = c22_unbiased_exp(a_lo);
      const int e1 = c22_unbiased_exp(a_hi);
      ea_max = (e0 > e1) ? e0 : e1;
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        const int oe = __shfl_xor_sync(0xffffffffu, ea_max, off);
        if (oe > ea_max) {
          ea_max = oe;
        }
      }
    }
    const int ej_shift =
      (!flux_has_nf && c22_is_finite(jac) && jac != 0.0) ? -c22_unbiased_exp(jac) : 0;
    const int ea_shift = (!flux_has_nf && ea_max > -2000) ? -ea_max : 0;

    const double jac_s = c22_ldexp_pow2(jac, ej_shift);
    const double alo_s = c22_ldexp_pow2(a_lo, ea_shift);
    const double ahi_s = c22_ldexp_pow2(a_hi, ea_shift);
    const double f_lo = flux_has_nf ?
                          c22_lax_node_cold(jac_s, alo_s, fl_lo, fr_lo) :
                          (0.5 * jac_s * (alo_s * (fr_lo + fl_lo) - fabs(alo_s) * (fr_lo - fl_lo)));
    const double f_hi = flux_has_nf ?
                          c22_lax_node_cold(jac_s, ahi_s, fl_hi, fr_hi) :
                          (0.5 * jac_s * (ahi_s * (fr_hi + fl_hi) - fabs(ahi_s) * (fr_hi - fl_hi)));

    const double s_val = f_lo + f_hi;
    const double d_val = f_hi - f_lo;
    const double w0_vh = vh ? C22_W0_1 : C22_W0_0;
    const double w1_vh = vh ? C22_W1_1 : C22_W1_0;
    const double w2_vh = vh ? -C22_W2_0 : C22_W2_0;

    double t0 = w0_vh * s_val;
    double t1 = w1_vh * d_val;
    double t2 = w2_vh * s_val;
    t0 += __shfl_xor_sync(0xffffffffu, t0, 16);
    t1 += __shfl_xor_sync(0xffffffffu, t1, 16);
    t2 += __shfl_xor_sync(0xffffffffu, t2, 16);

    __syncwarp();
    if (vh == 0) {
      scr[i_conf] = t0;
      scr[16 + i_conf] = t1;
      scr[32 + i_conf] = t2;
    }
    __syncwarp();

    const int unshift = -(ef_shift + ej_shift + ea_shift);
    if (lane < 20) {
      const int k_vt = lane >> 3;
      const int ap = lane & 7;
      const double *t_row = scr + k_vt * 16;
      double acc = 0.0;
#pragma unroll 1
      for (int i = 0; i < 16; ++i) {
        acc = c22_add_rn(acc, c22_mul_rn(__ldg(&gkyl_vc_p2_Vw2d_T[ap][i]), t_row[i]));
      }
      m_out[lane] = flux_has_nf ? acc : c22_ldexp_pow2(acc, unshift);
    }
    __syncwarp();
  }

  // Exact 2-cell skip gate on CFL ONLY (matches stock vel_flux_surf).
  if (lane == 0) {
    const bool skip_cfl = (geo.skip_thresh_scaled > 0.0) &&
                          (fabs(f_l[0]) < geo.skip_thresh_scaled) &&
                          (fabs(f_r[0]) < geo.skip_thresh_scaled);
    *cfl_out = skip_cfl ? 0.0 : c22_safe_cfl(rdx_n, amax_cfl, cfl_jmin);
  }
}

// Apply 8x8 sparse streaming velocity operator Gx = h0x*I + h1x*Mx (dir=0) or
// Gy = h0y*I + h1y*My (dir=1) to v[0..7] -> g[0..7].
// Note: when n_u == 4 (cy == 2 or cx == 2), v[4..7] == 0 so g[0..3] uses only v[0..3]!
__device__ __forceinline__ void
c22_apply_Gx(const double v[8], double h1, double h4, double g[8])
{
  const double c0 = C22_DH_LIN * h1;
  const double c1 = C22_MV_01 * h4;
  const double c2 = C22_MV_12 * h4;
  g[0] = c22_fma(c1, v[1], c0 * v[0]);
  g[1] = c22_fma(c0, v[1], c22_fma(c1, v[0], c2 * v[4]));
  g[2] = c22_fma(c1, v[3], c0 * v[2]);
  g[3] = c22_fma(c0, v[3], c22_fma(c1, v[2], c2 * v[6]));
  g[4] = c22_fma(c2, v[1], c0 * v[4]);
  g[5] = c22_fma(c1, v[7], c0 * v[5]);
  g[6] = c22_fma(c2, v[3], c0 * v[6]);
  g[7] = c22_fma(c1, v[5], c0 * v[7]);
}

__device__ __forceinline__ void
c22_apply_Gy(const double v[8], double h2, double h5, double g[8])
{
  const double c0 = C22_DH_LIN * h2;
  const double c1 = C22_MV_01 * h5;
  const double c2 = C22_MV_12 * h5;
  g[0] = c22_fma(c1, v[2], c0 * v[0]);
  g[1] = c22_fma(c1, v[3], c0 * v[1]);
  g[2] = c22_fma(c0, v[2], c22_fma(c1, v[0], c2 * v[5]));
  g[3] = c22_fma(c0, v[3], c22_fma(c1, v[1], c2 * v[7]));
  g[4] = c22_fma(c1, v[6], c0 * v[4]);
  g[5] = c22_fma(c2, v[2], c0 * v[5]);
  g[6] = c22_fma(c1, v[4], c0 * v[6]);
  g[7] = c22_fma(c2, v[3], c0 * v[7]);
}

// Evaluate x-face trace at cy (0, 1, 2) for all u=0..7 from a GLOBAL (stock-order) or
// SMEM (structured-order) cell.
__device__ __forceinline__ void
c22_trace_x_struct(const double *f_s, int cy, double ev1, double sc, double out_v[8])
{
  if (cy == 0) {
    // conf modes a = 0, 1, 4 (a=4 only for u<4)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] =
        sc * c22_fma(C22_C2, f_s[base + 4], c22_fma(ev1, f_s[base + 1], C22_C0 * f_s[base]));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const int base = 32 + (u - 4) * 4;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 1], C22_C0 * f_s[base]);
    }
  } else if (cy == 1) {
    // conf modes a = 2, 3, 6 (a=6 only for u<4)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] =
        sc * c22_fma(C22_C2, f_s[base + 6], c22_fma(ev1, f_s[base + 3], C22_C0 * f_s[base + 2]));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const int base = 32 + (u - 4) * 4;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 3], C22_C0 * f_s[base + 2]);
    }
  } else {
    // cy == 2: conf modes a = 5, 7 (only u=0..3 exist!)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 7], C22_C0 * f_s[base + 5]);
    }
    out_v[4] = 0.0;
    out_v[5] = 0.0;
    out_v[6] = 0.0;
    out_v[7] = 0.0;
  }
}

__device__ __forceinline__ void
c22_trace_x_stock(const double *f_g, int cy, double ev1, double sc, double out_v[8])
{
  if (cy == 0) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f0 = f_g[__ldg(&ro_phase_idx_2x2v[u][0])];
      const double f1 = f_g[__ldg(&ro_phase_idx_2x2v[u][1])];
      const double f4 = f_g[__ldg(&ro_phase_idx_2x2v[u][4])];
      out_v[u] = sc * c22_fma(C22_C2, f4, c22_fma(ev1, f1, C22_C0 * f0));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const double f0 = f_g[__ldg(&ro_phase_idx_2x2v[u][0])];
      const double f1 = f_g[__ldg(&ro_phase_idx_2x2v[u][1])];
      out_v[u] = sc * c22_fma(ev1, f1, C22_C0 * f0);
    }
  } else if (cy == 1) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f2 = f_g[__ldg(&ro_phase_idx_2x2v[u][2])];
      const double f3 = f_g[__ldg(&ro_phase_idx_2x2v[u][3])];
      const double f6 = f_g[__ldg(&ro_phase_idx_2x2v[u][6])];
      out_v[u] = sc * c22_fma(C22_C2, f6, c22_fma(ev1, f3, C22_C0 * f2));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const double f2 = f_g[__ldg(&ro_phase_idx_2x2v[u][2])];
      const double f3 = f_g[__ldg(&ro_phase_idx_2x2v[u][3])];
      out_v[u] = sc * c22_fma(ev1, f3, C22_C0 * f2);
    }
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f5 = f_g[__ldg(&ro_phase_idx_2x2v[u][5])];
      const double f7 = f_g[__ldg(&ro_phase_idx_2x2v[u][7])];
      out_v[u] = sc * c22_fma(ev1, f7, C22_C0 * f5);
    }
    out_v[4] = 0.0;
    out_v[5] = 0.0;
    out_v[6] = 0.0;
    out_v[7] = 0.0;
  }
}

__device__ __forceinline__ void
c22_trace_y_struct(const double *f_s, int cx, double ev1, double sc, double out_v[8])
{
  if (cx == 0) {
    // conf modes a = 0, 2, 5 (a=5 only for u<4)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] =
        sc * c22_fma(C22_C2, f_s[base + 5], c22_fma(ev1, f_s[base + 2], C22_C0 * f_s[base]));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const int base = 32 + (u - 4) * 4;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 2], C22_C0 * f_s[base]);
    }
  } else if (cx == 1) {
    // conf modes a = 1, 3, 7 (a=7 only for u<4)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] =
        sc * c22_fma(C22_C2, f_s[base + 7], c22_fma(ev1, f_s[base + 3], C22_C0 * f_s[base + 1]));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const int base = 32 + (u - 4) * 4;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 3], C22_C0 * f_s[base + 1]);
    }
  } else {
    // cx == 2: conf modes a = 4, 6 (only u=0..3 exist!)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int base = u * 8;
      out_v[u] = sc * c22_fma(ev1, f_s[base + 6], C22_C0 * f_s[base + 4]);
    }
    out_v[4] = 0.0;
    out_v[5] = 0.0;
    out_v[6] = 0.0;
    out_v[7] = 0.0;
  }
}

__device__ __forceinline__ void
c22_trace_y_stock(const double *f_g, int cx, double ev1, double sc, double out_v[8])
{
  if (cx == 0) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f0 = f_g[__ldg(&ro_phase_idx_2x2v[u][0])];
      const double f2 = f_g[__ldg(&ro_phase_idx_2x2v[u][2])];
      const double f5 = f_g[__ldg(&ro_phase_idx_2x2v[u][5])];
      out_v[u] = sc * c22_fma(C22_C2, f5, c22_fma(ev1, f2, C22_C0 * f0));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const double f0 = f_g[__ldg(&ro_phase_idx_2x2v[u][0])];
      const double f2 = f_g[__ldg(&ro_phase_idx_2x2v[u][2])];
      out_v[u] = sc * c22_fma(ev1, f2, C22_C0 * f0);
    }
  } else if (cx == 1) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f1 = f_g[__ldg(&ro_phase_idx_2x2v[u][1])];
      const double f3 = f_g[__ldg(&ro_phase_idx_2x2v[u][3])];
      const double f7 = f_g[__ldg(&ro_phase_idx_2x2v[u][7])];
      out_v[u] = sc * c22_fma(C22_C2, f7, c22_fma(ev1, f3, C22_C0 * f1));
    }
#pragma unroll
    for (int u = 4; u < 8; ++u) {
      const double f1 = f_g[__ldg(&ro_phase_idx_2x2v[u][1])];
      const double f3 = f_g[__ldg(&ro_phase_idx_2x2v[u][3])];
      out_v[u] = sc * c22_fma(ev1, f3, C22_C0 * f1);
    }
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const double f4 = f_g[__ldg(&ro_phase_idx_2x2v[u][4])];
      const double f6 = f_g[__ldg(&ro_phase_idx_2x2v[u][6])];
      out_v[u] = sc * c22_fma(ev1, f6, C22_C0 * f4);
    }
    out_v[4] = 0.0;
    out_v[5] = 0.0;
    out_v[6] = 0.0;
    out_v[7] = 0.0;
  }
}

// -----------------------------------------------------------------------------
// Exponent-separated (mantissa, exponent) arithmetic for the cold E_vol + Bz_vol path.
// Every product and partial sum carries an explicit integer exponent, so terms spanning
// the full IEEE-754 binary64 range (including subnormals) never spuriously overflow or
// flush to zero; nonfinite inputs propagate through plain IEEE arithmetic. All arrays
// are compile-time indexed (STACK:0 LOCAL:0).
// -----------------------------------------------------------------------------

// Split finite nonzero x = m * 2^e_out with |m| in [1, 2) (subnormals normalized);
// zero and nonfinite x are returned unchanged with e_out = 0.
__device__ __forceinline__ double
c22_norm_split(double x, int &e_out)
{
  const unsigned hi = (unsigned)__double2hiint(x);
  const unsigned lo = (unsigned)__double2loint(x);
  unsigned exp_bits = hi & 0x7ff00000u;
  if (exp_bits == 0x7ff00000u || (((hi & 0x7fffffffu) | lo) == 0u)) {
    e_out = 0;
    return x;
  }
  int bias_adj = 0;
  if (exp_bits == 0u) {
    x *= __hiloint2double(0x43500000, 0); // 2^+54
    bias_adj = -54;
    exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  }
  e_out = (int)(exp_bits >> 20) - 1023 + bias_adj;
  const unsigned norm_hi = (((unsigned)__double2hiint(x)) & 0x800fffffu) | 0x3ff00000u;
  return __hiloint2double((int)norm_hi, __double2loint(x));
}

// Exactly-rounded x * 2^e over the full binary64 range (single rounding into subnormals).
__device__ __forceinline__ double
c22_ldexp_exact(double x, int e)
{
  int ex;
  const double m = c22_norm_split(x, ex);
  const unsigned hi = (unsigned)__double2hiint(m);
  const unsigned lo = (unsigned)__double2loint(m);
  if ((hi & 0x7ff00000u) == 0x7ff00000u || (((hi & 0x7fffffffu) | lo) == 0u)) {
    return m;
  }
  const int et = ex + e;
  if (et > 1023) {
    const double p1023 = __hiloint2double(0x7fe00000, 0); // 2^+1023
    return (m * p1023) * p1023;
  }
  if (et < -1075) {
    return m * 0.0;
  }
  if (et >= -1022) {
    return m * __hiloint2double((1023 + et) << 20, 0);
  }
  return (m * __hiloint2double(0x00100000, 0)) * __hiloint2double((1023 + (et + 1022)) << 20, 0);
}

// (am * 2^ae) * (bm * 2^be) -> (mantissa * 2^oe), preserving nonfinite IEEE classes.
__device__ __forceinline__ double
c22_xmul(double am, int ae, double bm, int be, int &oe)
{
  if (!c22_is_finite(am) || !c22_is_finite(bm) || am == 0.0 || bm == 0.0) {
    oe = 0;
    return c22_mul_rn(am, bm);
  }
  int ea = 0, eb = 0, ep = 0;
  const double ma = c22_norm_split(am, ea);
  const double mb = c22_norm_split(bm, eb);
  const double mp = c22_norm_split(c22_mul_rn(ma, mb), ep);
  oe = ae + be + ea + eb + ep;
  return mp;
}

// (am, ae) += (bm, be) with exact exponent alignment, preserving nonfinite IEEE classes.
__device__ __forceinline__ void
c22_xadd(double &am, int &ae, double bm, int be)
{
  if (!c22_is_finite(am) || !c22_is_finite(bm)) {
    am = c22_add_rn(am, bm);
    ae = 0;
    return;
  }
  if (bm == 0.0) {
    return;
  }
  if (am == 0.0) {
    int eb = 0;
    am = c22_norm_split(bm, eb);
    ae = be + eb;
    return;
  }
  int ea = 0, eb = 0;
  double ma = c22_norm_split(am, ea);
  double mb = c22_norm_split(bm, eb);
  ea += ae;
  eb += be;
  if (eb > ea) {
    const double tm = ma;
    ma = mb;
    mb = tm;
    const int te = ea;
    ea = eb;
    eb = te;
  }
  const int diff = ea - eb;
  if (diff > 60) {
    am = ma;
    ae = ea;
    return;
  }
  const double s = c22_add_rn(ma, c22_ldexp_exact(mb, -diff));
  if (s == 0.0) {
    am = 0.0;
    ae = 0;
    return;
  }
  int es = 0;
  am = c22_norm_split(s, es);
  ae = ea + es;
}

// Greedy descending (nonfinite first, then exponent, then |mantissa|) exact accumulation of
// N exponent-separated terms (zero terms are skipped). Equal-magnitude opposite-sign pairs are
// adjacent and cancel exactly before smaller terms are added. Outer selection loop is a
// runtime loop; every array access is compile-time indexed (no stack frame).
template <int N>
__device__ __forceinline__ double
c22_xsum_desc(const double (&tm)[N], const int (&te)[N], int &oe)
{
  double sm = 0.0;
  int se = 0;
  unsigned used = 0u;
#pragma unroll 1
  for (int it = 0; it < N; ++it) {
    int best = -1;
    bool best_nf = false;
    int best_e = 0;
    double best_a = 0.0;
    double best_m = 0.0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if ((used & (1u << i)) == 0u) {
        if (!c22_is_finite(tm[i])) {
          if (!best_nf) {
            best_nf = true;
            best = i;
            best_m = tm[i];
            best_e = 0;
          }
        } else if (!best_nf && tm[i] != 0.0) {
          const double ai = fabs(tm[i]);
          if (best < 0 || te[i] > best_e || (te[i] == best_e && ai > best_a)) {
            best = i;
            best_e = te[i];
            best_a = ai;
            best_m = tm[i];
          }
        }
      }
    }
    if (best < 0) {
      break;
    }
    used |= (1u << best);
    c22_xadd(sm, se, best_m, best_e);
  }
  oe = se;
  return sm;
}

// Exponent-separated symmetric 2D conf triple-product entry C_g[a][b] = sum_t c_t * g[k_t]
// read directly from modal g in global memory (row-major upper-triangle table,
// idx(lo, hi) = 8*lo - lo*(lo-1)/2 + (hi - lo)). Returns false for a structural zero.
__device__ __forceinline__ bool
c22_cg_entry_x(int a, int b, const double *__restrict__ g, double &cm, int &ce)
{
  const int lo = (a < b) ? a : b;
  const int hi = (a < b) ? b : a;
  const int idx = 8 * lo - (lo * (lo - 1)) / 2 + (hi - lo);
  double tm[3];
  int te[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int k = (int)__ldg(&gkyl_vc_p2_cg_u_k[idx][t]);
    tm[t] = 0.0;
    te[t] = 0;
    if (k >= 0) {
      tm[t] = c22_xmul(__ldg(&gkyl_vc_p2_cg_u_c[idx][t]), 0, g[k], 0, te[t]);
    }
  }
  cm = c22_xsum_desc<3>(tm, te, ce);
  return __ldg(&gkyl_vc_p2_cg_u_k[idx][0]) >= 0;
}

// Exponent-separated row a of C_g (8 entries, compile-time indexed).
__device__ __forceinline__ void
c22_cg_row_x(int a, const double *__restrict__ g, double (&cm)[8], int (&ce)[8], bool (&cp)[8])
{
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    cp[b] = c22_cg_entry_x(a, b, g, cm[b], ce[b]);
  }
}

// Exponent-separated dot product sum_b C_g[a][b] * f(u, b) over the structured f tile
// (u < 4: 8 conf modes at u*8; u >= 4: 4 conf modes at 32 + (u-4)*4). Structural zeros of
// C_g are skipped exactly like the stock generated kernels.
template <int U>
__device__ __forceinline__ double
c22_cg_dot_x(
  const double (&cm)[8], const int (&ce)[8], const bool (&cp)[8], const double *__restrict__ fc,
  int &oe
)
{
  constexpr int NB = (U < 4) ? 8 : 4;
  constexpr int BASE = (U < 4) ? (U * 8) : (32 + (U - 4) * 4);
  double tm[8];
  int te[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    tm[b] = 0.0;
    te[b] = 0;
    if (b < NB && cp[b]) {
      tm[b] = c22_xmul(cm[b], ce[b], fc[BASE + b], 0, te[b]);
    }
  }
  return c22_xsum_desc<8>(tm, te, oe);
}

// r += (s_m * 2^s_e) * (d_m * 2^d_e), rounded once into binary64.
__device__ __forceinline__ void
c22_xaccum(double &r, double s_m, int s_e, double d_m, int d_e)
{
  int pe = 0;
  const double pm = c22_xmul(s_m, s_e, d_m, d_e, pe);
  r = c22_add_rn(r, c22_ldexp_exact(pm, pe));
}

// Exponent-separated (coef * h) * (bm * 2^be) Bz_vol velocity-operator term.
__device__ __forceinline__ double
c22_bterm_x(double coef, double h, double bm, int be, int &oe)
{
  int e1 = 0;
  const double p1 = c22_xmul(coef, 0, h, 0, e1);
  return c22_xmul(p1, e1, bm, be, oe);
}

// Exponent-safe cold evaluation of E_vol + Bz_vol for conf mode `a`: exponent-separated
// C_g entries, products, and greedy descending exact accumulation per output (wide-span
// safe: no global per-cell exponent shift, so tiny modes are never flushed by large ones),
// with E and Bz contributions accumulated into r in separate passes.
__device__ __forceinline__ void
c22_eb_vol_cold(
  int a, const struct c22_geom &geo, const double *__restrict__ qmem_d, bool has_Ex_nz,
  bool has_Ey_nz, bool has_Bz_nz, const double *__restrict__ fc, double jvx_inv, double jvy_inv,
  double h1, double h2, double h4, double h5, double r[8]
)
{
  if (!qmem_d) {
    return;
  }
  double cm[8];
  int ce[8];
  bool cp[8];

  // Ex_vol: r[1,3] (+ r[4,6,7] for a < 4) via dv10 / jacob_vx.
  if (has_Ex_nz) {
    c22_cg_row_x(a, &qmem_d[0], cm, ce, cp);
    int es = 0, e3 = 0, e15 = 0;
    const double sm = c22_xmul(geo.rdx[2], 0, jvx_inv, 0, es);
    const double s3 = c22_xmul(sm, es, C22_SQRT3, 0, e3);
    const double s15 = c22_xmul(sm, es, C22_SQRT15, 0, e15);
    int de = 0;
    double dm = c22_cg_dot_x<0>(cm, ce, cp, fc, de);
    c22_xaccum(r[1], s3, e3, dm, de);
    dm = c22_cg_dot_x<2>(cm, ce, cp, fc, de);
    c22_xaccum(r[3], s3, e3, dm, de);
    if (a < 4) {
      dm = c22_cg_dot_x<1>(cm, ce, cp, fc, de);
      c22_xaccum(r[4], s15, e15, dm, de);
      dm = c22_cg_dot_x<3>(cm, ce, cp, fc, de);
      c22_xaccum(r[6], s15, e15, dm, de);
      dm = c22_cg_dot_x<5>(cm, ce, cp, fc, de);
      c22_xaccum(r[7], s3, e3, dm, de);
    }
  }

  // Ey_vol: r[2,3] (+ r[5,6,7] for a < 4) via dv11 / jacob_vy.
  if (has_Ey_nz) {
    c22_cg_row_x(a, &qmem_d[8], cm, ce, cp);
    int es = 0, e3 = 0, e15 = 0;
    const double sm = c22_xmul(geo.rdx[3], 0, jvy_inv, 0, es);
    const double s3 = c22_xmul(sm, es, C22_SQRT3, 0, e3);
    const double s15 = c22_xmul(sm, es, C22_SQRT15, 0, e15);
    int de = 0;
    double dm = c22_cg_dot_x<0>(cm, ce, cp, fc, de);
    c22_xaccum(r[2], s3, e3, dm, de);
    dm = c22_cg_dot_x<1>(cm, ce, cp, fc, de);
    c22_xaccum(r[3], s3, e3, dm, de);
    if (a < 4) {
      dm = c22_cg_dot_x<2>(cm, ce, cp, fc, de);
      c22_xaccum(r[5], s15, e15, dm, de);
      dm = c22_cg_dot_x<4>(cm, ce, cp, fc, de);
      c22_xaccum(r[6], s3, e3, dm, de);
      dm = c22_cg_dot_x<3>(cm, ce, cp, fc, de);
      c22_xaccum(r[7], s15, e15, dm, de);
    }
  }

  // Bz_vol: velocity-contracted C_Bz @ f (bz[u]), then the exact 2v (dH/dv) operator with
  // hamil[1,2,4,5], every product exponent-separated; NO 1/jacob_vel factor (matches stock).
  if (has_Bz_nz) {
    c22_cg_row_x(a, &qmem_d[40], cm, ce, cp);
    double bm[8];
    int be[8];
    bm[0] = c22_cg_dot_x<0>(cm, ce, cp, fc, be[0]);
    bm[1] = c22_cg_dot_x<1>(cm, ce, cp, fc, be[1]);
    bm[2] = c22_cg_dot_x<2>(cm, ce, cp, fc, be[2]);
    bm[3] = c22_cg_dot_x<3>(cm, ce, cp, fc, be[3]);
    bm[4] = c22_cg_dot_x<4>(cm, ce, cp, fc, be[4]);
    bm[5] = c22_cg_dot_x<5>(cm, ce, cp, fc, be[5]);
    bm[6] = 0.0;
    bm[7] = 0.0;
    be[6] = 0;
    be[7] = 0;
    if (a < 4) {
      bm[6] = c22_cg_dot_x<6>(cm, ce, cp, fc, be[6]);
      bm[7] = c22_cg_dot_x<7>(cm, ce, cp, fc, be[7]);
    }
    int esb = 0;
    const double sbm = c22_xmul(geo.rdx[2], 0, geo.rdx[3], 0, esb);

    constexpr double K3L = C22_SQRT3 * C22_DH_LIN;
    constexpr double K15L = C22_SQRT15 * C22_DH_LIN;
    constexpr double KQ = C22_DH_QUAD;
    constexpr double K5Q = C22_SQRT5 * C22_DH_QUAD;
    constexpr double K2Q = 2.0 * C22_DH_QUAD;
    constexpr double K25Q = C22_TWO_INV_SQRT5 * C22_DH_QUAD;

    int oe = 0;
    {
      // r[1]: sqrt3*h0y*bz0 + h1y*bz2
      double tm[2];
      int te[2];
      tm[0] = c22_bterm_x(K3L, h2, bm[0], be[0], te[0]);
      tm[1] = c22_bterm_x(KQ, h5, bm[2], be[2], te[1]);
      const double s = c22_xsum_desc<2>(tm, te, oe);
      c22_xaccum(r[1], sbm, esb, s, oe);
    }
    {
      // r[2]: -sqrt3*h0x*bz0 - h1x*bz1
      double tm[2];
      int te[2];
      tm[0] = c22_bterm_x(-K3L, h1, bm[0], be[0], te[0]);
      tm[1] = c22_bterm_x(-KQ, h4, bm[1], be[1], te[1]);
      const double s = c22_xsum_desc<2>(tm, te, oe);
      c22_xaccum(r[2], sbm, esb, s, oe);
    }
    {
      // r[3]: [sqrt3*h0y*bz2 + h1y*(bz0 + (2/sqrt5)*bz5)] - [sqrt3*h0x*bz1 + h1x*(bz0 + (2/sqrt5)*bz4)]
      double tm[6];
      int te[6];
      tm[0] = c22_bterm_x(K3L, h2, bm[2], be[2], te[0]);
      tm[1] = c22_bterm_x(KQ, h5, bm[0], be[0], te[1]);
      tm[2] = c22_bterm_x(K25Q, h5, bm[5], be[5], te[2]);
      tm[3] = c22_bterm_x(-K3L, h1, bm[1], be[1], te[3]);
      tm[4] = c22_bterm_x(-KQ, h4, bm[0], be[0], te[4]);
      tm[5] = c22_bterm_x(-K25Q, h4, bm[4], be[4], te[5]);
      const double s = c22_xsum_desc<6>(tm, te, oe);
      c22_xaccum(r[3], sbm, esb, s, oe);
    }
    if (a < 4) {
      {
        // r[4]: sqrt15*h0y*bz1 + sqrt5*h1y*bz3
        double tm[2];
        int te[2];
        tm[0] = c22_bterm_x(K15L, h2, bm[1], be[1], te[0]);
        tm[1] = c22_bterm_x(K5Q, h5, bm[3], be[3], te[1]);
        const double s = c22_xsum_desc<2>(tm, te, oe);
        c22_xaccum(r[4], sbm, esb, s, oe);
      }
      {
        // r[5]: -sqrt15*h0x*bz2 - sqrt5*h1x*bz3
        double tm[2];
        int te[2];
        tm[0] = c22_bterm_x(-K15L, h1, bm[2], be[2], te[0]);
        tm[1] = c22_bterm_x(-K5Q, h4, bm[3], be[3], te[1]);
        const double s = c22_xsum_desc<2>(tm, te, oe);
        c22_xaccum(r[5], sbm, esb, s, oe);
      }
      {
        // r[6]: [sqrt15*h0y*bz3 + h1y*(sqrt5*bz1 + 2*bz7)] - [sqrt3*h0x*bz4 + (2/sqrt5)*h1x*bz1]
        double tm[5];
        int te[5];
        tm[0] = c22_bterm_x(K15L, h2, bm[3], be[3], te[0]);
        tm[1] = c22_bterm_x(K5Q, h5, bm[1], be[1], te[1]);
        tm[2] = c22_bterm_x(K2Q, h5, bm[7], be[7], te[2]);
        tm[3] = c22_bterm_x(-K3L, h1, bm[4], be[4], te[3]);
        tm[4] = c22_bterm_x(-K25Q, h4, bm[1], be[1], te[4]);
        const double s = c22_xsum_desc<5>(tm, te, oe);
        c22_xaccum(r[6], sbm, esb, s, oe);
      }
      {
        // r[7]: [sqrt3*h0y*bz5 + (2/sqrt5)*h1y*bz2] - [sqrt15*h0x*bz3 + h1x*(sqrt5*bz2 + 2*bz6)]
        double tm[5];
        int te[5];
        tm[0] = c22_bterm_x(K3L, h2, bm[5], be[5], te[0]);
        tm[1] = c22_bterm_x(K25Q, h5, bm[2], be[2], te[1]);
        tm[2] = c22_bterm_x(-K15L, h1, bm[3], be[3], te[2]);
        tm[3] = c22_bterm_x(-K5Q, h4, bm[2], be[2], te[3]);
        tm[4] = c22_bterm_x(-K2Q, h4, bm[6], be[6], te[4]);
        const double s = c22_xsum_desc<5>(tm, te, oe);
        c22_xaccum(r[7], sbm, esb, s, oe);
      }
    }
  }
}

__global__ void
__launch_bounds__(C22_THREADS, C22_MIN_CTAS) c22_fused_advance_ker(
  const struct c22_geom geo, const double *__restrict__ jacob_pos, int jpos_nc,
  const double *__restrict__ jacob_vel, int jvel_nc, const double *__restrict__ jvs, int jvs_nc,
  const double *__restrict__ hamil, int hamil_nc, const double *__restrict__ qmem, int qmem_nc,
  const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
  double *__restrict__ rhs, int rhs_nc, double *__restrict__ m1i_out, int m1i_nc
)
{
  __shared__ struct c22_smem s;

#if defined(__CUDA_ARCH__)
  constexpr int smem_per_cta = ((int)sizeof(s) + 1024 + 127) / 128 * 128;
  static_assert(
    C22_MIN_CTAS * smem_per_cta <= C22_SMEM_PER_SM,
    "c22_fused_advance_ker: MIN_CTAS exceeds SM shared memory"
  );
#endif

  const int n_conf = geo.shape[0] * geo.shape[1];
  const int v_tile = blockIdx.x / n_conf;
  const int c_lin = blockIdx.x - v_tile * n_conf;

  int ix, iy;
  c22_decode_tiled_conf(c_lin, geo, ix, iy);
  const int i0 = geo.lo[0] + ix;
  const int i1 = geo.lo[1] + iy;
  const long cidx = ridx_2d(geo.ca, i0, i1);

  const int n_vxt = (geo.shape[2] + C22_TX - 1) / C22_TX;
  const int vy_tile = v_tile / n_vxt;
  const int vx_tile = v_tile - vy_tile * n_vxt;
  const int vx0 = vx_tile * C22_TX;
  const int vy0 = vy_tile * C22_TY;

  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const bool is_x_lo = (geo.zero_flux[0] != 0) && (ix == 0);
  const bool is_x_hi = (geo.zero_flux[4] != 0) && (ix == geo.shape[0] - 1);
  const bool is_y_lo = (geo.zero_flux[1] != 0) && (iy == 0);
  const bool is_y_hi = (geo.zero_flux[5] != 0) && (iy == geo.shape[1] - 1);

  const double *qmem_d = qmem ? (qmem + cidx * (long)qmem_nc) : nullptr;

  // --------------------------------------------------------------------------
  // Phase 0: UNCONDITIONAL EM setup (warps 0..2: C_Ex, C_Ey, C_Bz + 16-node GL4)
  //          + jpos_inv (warp 3) + 32-slot cooperative f_tile load -> Barrier B0.
  // --------------------------------------------------------------------------
  if (warp_id < 3) {
    const bool active_comp = (qmem_d != nullptr) && ((warp_id < 2) ? geo.has_E : geo.has_B);
    const int q_off = (warp_id == 0) ? 0 : ((warp_id == 1) ? 8 : 40);
    double g[8];
    bool nz = false;
    bool nf = false;
    bool oob = false;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const double v = active_comp ? qmem_d[q_off + k] : 0.0;
      g[k] = v;
      if (v != 0.0) {
        nz = true;
      }
      if (!c22_is_finite(v)) {
        nf = true;
      } else if (!c22_in_modal_safe_band(v)) {
        oob = true;
      }
    }
    double *C_dst = (warp_id == 0) ? &s.C_Ex[0][0] :
                                     ((warp_id == 1) ? &s.C_Ey[0][0] : &s.C_Bz[0][0]);
    double *nod_dst = (warp_id == 0) ? s.Ex_nod : ((warp_id == 1) ? s.Ey_nod : s.Bz_nod);
    // gkyl_vc_p2_build_cg_8x8_lane indexes g[] with runtime table indices; stage the 8 modes
    // in this warp's private Phase-1 buffer row (first reused only after B0) so that access
    // hits shared memory instead of forcing g[8] into a local stack frame.
    double *g_stage = s.u.warp_buf[warp_id];
    if (lane < 8) {
      g_stage[lane] = active_comp ? qmem_d[q_off + lane] : 0.0;
    }
    __syncwarp();
    gkyl_vc_p2_build_cg_8x8_lane(lane, g_stage, C_dst, 9);

    bool nod_nf_lane = false;
    bool nod_oob_lane = false;
    if (lane < 16) {
      double acc = 0.0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc = c22_fma(__ldg(&gkyl_vc_p2_V2d[lane][k]), g[k], acc);
      }
      nod_dst[lane] = acc;
      if (!c22_is_finite(acc)) {
        nod_nf_lane = true;
      } else if (!c22_in_safe_band(acc)) {
        nod_oob_lane = true;
      }
    }
    const bool any_nod_nf = __any_sync(0xffffffffu, nod_nf_lane);
    const bool any_nod_oob = __any_sync(0xffffffffu, nod_oob_lane);
    if (lane == 0) {
      uint32_t fl = 0u;
      if (nz || nf || any_nod_nf) {
        fl |= 1u;
      }
      if (nf || any_nod_nf) {
        fl |= 2u;
      }
      if (oob || any_nod_oob) {
        fl |= 4u;
      }
      s.eb_flags_w[warp_id] = fl;
    }
  } else {
    // Warp 3: load configuration-space position Jacobian inverses (stride-3 jacob_pos).
    if (lane < 6) {
      double jv = 0.0;
      if (lane == 0 && !is_x_lo) {
        jv = 1.0 / jacob_pos[(cidx - geo.ca[1]) * (long)jpos_nc + 0];
      } else if (lane == 1) {
        jv = 1.0 / jacob_pos[cidx * (long)jpos_nc + 0];
      } else if (lane == 2 && !is_x_hi) {
        jv = 1.0 / jacob_pos[(cidx + geo.ca[1]) * (long)jpos_nc + 0];
      } else if (lane == 3 && !is_y_lo) {
        jv = 1.0 / jacob_pos[(cidx - geo.ca[2]) * (long)jpos_nc + 3];
      } else if (lane == 4) {
        jv = 1.0 / jacob_pos[cidx * (long)jpos_nc + 3];
      } else if (lane == 5 && !is_y_hi) {
        jv = 1.0 / jacob_pos[(cidx + geo.ca[2]) * (long)jpos_nc + 3];
      }
      s.jpos_inv[lane] = jv;
    }
  }

  // Cooperative coalesced load of 32 velocity-tile slots into s.f_tile[slot][0..47].
  for (int slot = warp_id; slot < 32; slot += C22_WARPS_PER_BLOCK) {
    int lx, ly;
    if (slot < 16) {
      ly = slot >> 2;
      lx = slot & 3;
    } else if (slot < 20) {
      lx = -1;
      ly = slot - 16;
    } else if (slot < 24) {
      lx = C22_TX;
      ly = slot - 20;
    } else if (slot < 28) {
      ly = -1;
      lx = slot - 24;
    } else {
      ly = C22_TY;
      lx = slot - 28;
    }
    const int ivx = vx0 + lx;
    const int ivy = vy0 + ly;
    if (ivx >= 0 && ivx < geo.shape[2] && ivy >= 0 && ivy < geo.shape[3]) {
      const long pidx = ridx_4d(geo.pa, i0, i1, geo.lo[2] + ivx, geo.lo[3] + ivy);
      const double *f_src = fin + pidx * (long)fin_nc;
      s.f_tile[slot][__ldg(&ro_stock_to_struct_2x2v[lane])] = f_src[lane];
      if (lane < 16) {
        s.f_tile[slot][__ldg(&ro_stock_to_struct_2x2v[32 + lane])] = f_src[32 + lane];
      }
    }
  }

  __syncthreads(); // B0

  // Decode CTA-wide EM flags.
  const uint32_t fl_ex = s.eb_flags_w[0];
  const uint32_t fl_ey = s.eb_flags_w[1];
  const uint32_t fl_bz = s.eb_flags_w[2];
  const bool has_Ex_nz = (fl_ex & 1u) != 0u;
  const bool has_Ey_nz = (fl_ey & 1u) != 0u;
  const bool has_Bz_nz = (fl_bz & 1u) != 0u;
  const bool eb_has_nonfinite = ((fl_ex | fl_ey | fl_bz) & 2u) != 0u;
  const bool eb_band_ok = ((fl_ex | fl_ey | fl_bz) & 6u) == 0u;

  // --------------------------------------------------------------------------
  // Phase 1: Shared Velocity Faces (20 vx faces + 20 vy faces, 1 warp/face) -> Barrier B1.
  // --------------------------------------------------------------------------
  double *my_scr = s.u.warp_buf[warp_id];
  for (int face_id = warp_id; face_id < 40; face_id += C22_WARPS_PER_BLOCK) {
    if (face_id < 20) {
      // vx face: ly in 0..3, lx_f in 0..4
      const int ly = face_id / (C22_TX + 1);
      const int lx_f = face_id - ly * (C22_TX + 1);
      const int ivy = vy0 + ly;
      const int ivx_r = vx0 + lx_f;
      const bool active = (ivy < geo.shape[3]) && (ivx_r > 0) && (ivx_r < geo.shape[2]);
      if (!active) {
        if (lane < 20) {
          s.fhat_vx[ly][lx_f][lane] = 0.0;
        }
        if (lane == 0) {
          s.cfl_vx[ly][lx_f] = 0.0;
        }
      } else {
        const int ivx_l = ivx_r - 1;
        const int g_vx_l = geo.lo[2] + ivx_l;
        const int g_vx_r = geo.lo[2] + ivx_r;
        const int g_vy = geo.lo[3] + ivy;
        const double *f_l = s.f_tile[c22_tile_slot(ly, lx_f - 1)];
        const double *f_r = s.f_tile[c22_tile_slot(ly, lx_f)];
        const double *h_r = hamil + ridx_2d(geo.ha, g_vx_r, g_vy) * (long)hamil_nc;
        const double *jvs_l = jvs + ridx_2d(geo.va, g_vx_l, g_vy) * (long)jvs_nc;
        const double *jvs_r = jvs + ridx_2d(geo.va, g_vx_r, g_vy) * (long)jvs_nc;
        c22_eval_vel_face_warp(
          lane, 0, geo, s, qmem_d, has_Ex_nz, has_Bz_nz, eb_has_nonfinite, eb_band_ok, f_l, f_r,
          h_r, jvs_l, jvs_r, my_scr, s.fhat_vx[ly][lx_f], &s.cfl_vx[ly][lx_f]
        );
      }
    } else {
      // vy face: ly_f in 0..4, lx in 0..3
      const int k = face_id - 20;
      const int ly_f = k >> 2;
      const int lx = k & 3;
      const int ivx = vx0 + lx;
      const int ivy_r = vy0 + ly_f;
      const bool active = (ivx < geo.shape[2]) && (ivy_r > 0) && (ivy_r < geo.shape[3]);
      if (!active) {
        if (lane < 20) {
          s.fhat_vy[ly_f][lx][lane] = 0.0;
        }
        if (lane == 0) {
          s.cfl_vy[ly_f][lx] = 0.0;
        }
      } else {
        const int ivy_l = ivy_r - 1;
        const int g_vx = geo.lo[2] + ivx;
        const int g_vy_l = geo.lo[3] + ivy_l;
        const int g_vy_r = geo.lo[3] + ivy_r;
        const double *f_l = s.f_tile[c22_tile_slot(ly_f - 1, lx)];
        const double *f_r = s.f_tile[c22_tile_slot(ly_f, lx)];
        const double *h_r = hamil + ridx_2d(geo.ha, g_vx, g_vy_r) * (long)hamil_nc;
        const double *jvs_l = jvs + ridx_2d(geo.va, g_vx, g_vy_l) * (long)jvs_nc;
        const double *jvs_r = jvs + ridx_2d(geo.va, g_vx, g_vy_r) * (long)jvs_nc;
        c22_eval_vel_face_warp(
          lane, 1, geo, s, qmem_d, has_Ey_nz, has_Bz_nz, eb_has_nonfinite, eb_band_ok, f_l, f_r,
          h_r, jvs_l, jvs_r, my_scr, s.fhat_vy[ly_f][lx], &s.cfl_vy[ly_f][lx]
        );
      }
    }
  }

  __syncthreads(); // B1

  // --------------------------------------------------------------------------
  // Phase 2: Cell Update (16 cells x 8 threads/cell) + Unconditional Fused M1i.
  //          Each thread owns conf mode a = tid & 7 across all valid u=0..7!
  // --------------------------------------------------------------------------
  const int cell = tid >> 3;
  const int a = tid & 7;
  const int ly = cell >> 2;
  const int lx = cell & 3;
  const int ivx = vx0 + lx;
  const int ivy = vy0 + ly;
  const bool valid_cell = (ivx < geo.shape[2]) && (ivy < geo.shape[3]);

  double m1x_acc = 0.0;
  double m1y_acc = 0.0;

  if (valid_cell) {
    const int i2 = geo.lo[2] + ivx;
    const int i3 = geo.lo[3] + ivy;
    const long pidx = ridx_4d(geo.pa, i0, i1, i2, i3);
    const long ridx = ridx_4d(geo.ra, i0, i1, i2, i3);
    const long hidx = ridx_2d(geo.ha, i2, i3);
    const long vidx = ridx_2d(geo.va, i2, i3);

    const double *fc = s.f_tile[cell];
    const double *ham = hamil + hidx * (long)hamil_nc;
    const double *jvel = jacob_vel + vidx * (long)jvel_nc;

    const double h1 = ham[1];
    const double h2 = ham[2];
    const double h4 = ham[4];
    const double h5 = ham[5];
    const double jvx_inv = 1.0 / jvel[0];
    const double jvy_inv = 1.0 / jvel[3];
    const double jpos_x_inv = s.jpos_inv[1];
    const double jpos_y_inv = s.jpos_inv[4];

    // 2a. Unconditional fused M1i (never skipped by skip_cell_thresh).
    if (m1i_out) {
      const double vol_fact = 0.25 * geo.dx[2] * geo.dx[3];
      const double f0_a = fc[a];
      const double f1_a = fc[8 + a];
      const double f2_a = fc[16 + a];
      m1x_acc =
        c22_fma(C22_SQRT15 * f1_a, h4, C22_SQRT3 * f0_a * h1) * geo.rdx[2] * jvx_inv * vol_fact;
      m1y_acc =
        c22_fma(C22_SQRT15 * f2_a, h5, C22_SQRT3 * f0_a * h2) * geo.rdx[3] * jvy_inv * vol_fact;
    }

    double r[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double cfl_cell = 0.0;
    const double fc0_abs = fabs(fc[0]);
    const bool skip_vol = (fc0_abs < geo.skip_thresh_scaled);

    // 2b. Volume Terms (streaming x/y vol + pure-modal E_vol & Bz_vol).
    if (!skip_vol) {
      // Streaming x volume: Dx_c row `a` has at most 1 nonzero source column src_ax!
      // a=1: (0, sqrt3), a=3: (2, sqrt3), a=4: (1, sqrt15), a=6: (3, sqrt15), a=7: (5, sqrt3)
      int src_ax = -1;
      double d_fac_x = 0.0;
      if (a == 1) {
        src_ax = 0;
        d_fac_x = C22_SQRT3;
      } else if (a == 3) {
        src_ax = 2;
        d_fac_x = C22_SQRT3;
      } else if (a == 4) {
        src_ax = 1;
        d_fac_x = C22_SQRT15;
      } else if (a == 6) {
        src_ax = 3;
        d_fac_x = C22_SQRT15;
      } else if (a == 7) {
        src_ax = 5;
        d_fac_x = C22_SQRT3;
      }
      if (src_ax >= 0) {
        double fv[8], gv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          fv[u] = c22_read_ua(fc, u, src_ax);
        }
        c22_apply_Gx(fv, h1, h4, gv);
        const double sc_x = (d_fac_x * geo.rdx[0] * geo.rdx[2]) * jpos_x_inv * jvx_inv;
        const int u_lim = (a < 4) ? 8 : 4;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < u_lim) {
            r[u] = c22_fma(sc_x, gv[u], r[u]);
          }
        }
      }

      // Streaming y volume: Dy_c row `a` has at most 1 nonzero source column src_ay!
      // a=2: (0, sqrt3), a=3: (1, sqrt3), a=5: (2, sqrt15), a=6: (4, sqrt3), a=7: (3, sqrt15)
      int src_ay = -1;
      double d_fac_y = 0.0;
      if (a == 2) {
        src_ay = 0;
        d_fac_y = C22_SQRT3;
      } else if (a == 3) {
        src_ay = 1;
        d_fac_y = C22_SQRT3;
      } else if (a == 5) {
        src_ay = 2;
        d_fac_y = C22_SQRT15;
      } else if (a == 6) {
        src_ay = 4;
        d_fac_y = C22_SQRT3;
      } else if (a == 7) {
        src_ay = 3;
        d_fac_y = C22_SQRT15;
      }
      if (src_ay >= 0) {
        double fv[8], gv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          fv[u] = c22_read_ua(fc, u, src_ay);
        }
        c22_apply_Gy(fv, h2, h5, gv);
        const double sc_y = (d_fac_y * geo.rdx[1] * geo.rdx[3]) * jpos_y_inv * jvy_inv;
        const int u_lim = (a < 4) ? 8 : 4;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < u_lim) {
            r[u] = c22_fma(sc_y, gv[u], r[u]);
          }
        }
      }

      // E_vol + Bz_vol (pure modal via s.C_Ex, s.C_Ey, s.C_Bz).
      if (has_Ex_nz || has_Ey_nz || has_Bz_nz) {
        // Check cell safe band across the 8 threads of this cell (6 modes/thread = 48 modes).
        bool f_ok = c22_in_safe_band(fc[a]) && c22_in_safe_band(fc[8 + a]) &&
                    c22_in_safe_band(fc[16 + a]) && c22_in_safe_band(fc[24 + a]);
        if (a < 4) {
          f_ok = f_ok && c22_in_safe_band(fc[32 + a]) && c22_in_safe_band(fc[36 + a]) &&
                 c22_in_safe_band(fc[40 + a]) && c22_in_safe_band(fc[44 + a]);
        }
        const unsigned grp_mask = 0xffu << (lane & 24);
        const bool f_cell_band_ok = (__ballot_sync(grp_mask, f_ok) & grp_mask) == grp_mask;
        const bool h_vol_ok = c22_in_safe_band_nz(geo.rdx[2]) && c22_in_safe_band_nz(geo.rdx[3]) &&
                              c22_in_safe_band_nz(jvx_inv) && c22_in_safe_band_nz(jvy_inv) &&
                              (!has_Bz_nz || (c22_in_safe_band(h1) && c22_in_safe_band(h2) &&
                                              c22_in_safe_band(h4) && c22_in_safe_band(h5)));

        if (eb_band_ok && f_cell_band_ok && h_vol_ok) {
          // Hot path: pure-modal C_Ex, C_Ey, C_Bz (~130 FMAs/thread, zero shuffles!).
          if (has_Ex_nz) {
            const double *ce = s.C_Ex[a];
            const double sc_ex = geo.rdx[2] * jvx_inv;
            double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0, e5 = 0.0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              const double c = ce[b];
              e0 = c22_fma(c, fc[b], e0);
              e2 = c22_fma(c, fc[16 + b], e2);
              if (a < 4) {
                e1 = c22_fma(c, fc[8 + b], e1);
                e3 = c22_fma(c, fc[24 + b], e3);
                if (b < 4) {
                  e5 = c22_fma(c, fc[36 + b], e5);
                }
              }
            }
            r[1] = c22_fma(sc_ex * C22_SQRT3, e0, r[1]);
            r[3] = c22_fma(sc_ex * C22_SQRT3, e2, r[3]);
            if (a < 4) {
              r[4] = c22_fma(sc_ex * C22_SQRT15, e1, r[4]);
              r[6] = c22_fma(sc_ex * C22_SQRT15, e3, r[6]);
              r[7] = c22_fma(sc_ex * C22_SQRT3, e5, r[7]);
            }
          }
          if (has_Ey_nz) {
            const double *ce = s.C_Ey[a];
            const double sc_ey = geo.rdx[3] * jvy_inv;
            double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0, e4 = 0.0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              const double c = ce[b];
              e0 = c22_fma(c, fc[b], e0);
              e1 = c22_fma(c, fc[8 + b], e1);
              if (a < 4) {
                e2 = c22_fma(c, fc[16 + b], e2);
                e3 = c22_fma(c, fc[24 + b], e3);
                if (b < 4) {
                  e4 = c22_fma(c, fc[32 + b], e4);
                }
              }
            }
            r[2] = c22_fma(sc_ey * C22_SQRT3, e0, r[2]);
            r[3] = c22_fma(sc_ey * C22_SQRT3, e1, r[3]);
            if (a < 4) {
              r[5] = c22_fma(sc_ey * C22_SQRT15, e2, r[5]);
              r[6] = c22_fma(sc_ey * C22_SQRT3, e4, r[6]);
              r[7] = c22_fma(sc_ey * C22_SQRT15, e3, r[7]);
            }
          }
          if (has_Bz_nz) {
            const double *cb = s.C_Bz[a];
            const double sc_bz = geo.rdx[2] * geo.rdx[3];
            const double h0x = C22_DH_LIN * h1;
            const double h0y = C22_DH_LIN * h2;
            const double h1x = C22_DH_QUAD * h4;
            const double h1y = C22_DH_QUAD * h5;
            double bz[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#pragma unroll
            for (int b = 0; b < 8; ++b) {
              const double c = cb[b];
              bz[0] = c22_fma(c, fc[b], bz[0]);
              bz[1] = c22_fma(c, fc[8 + b], bz[1]);
              bz[2] = c22_fma(c, fc[16 + b], bz[2]);
              bz[3] = c22_fma(c, fc[24 + b], bz[3]);
              if (b < 4) {
                bz[4] = c22_fma(c, fc[32 + b], bz[4]);
                bz[5] = c22_fma(c, fc[36 + b], bz[5]);
                if (a < 4) {
                  bz[6] = c22_fma(c, fc[40 + b], bz[6]);
                  bz[7] = c22_fma(c, fc[44 + b], bz[7]);
                }
              }
            }
            // Non-contracted inner products in Bz_vol for strict-FP & cancellation hygiene.
            r[1] = c22_add_rn(
              r[1],
              c22_mul_rn(
                sc_bz,
                c22_add_rn(c22_mul_rn(c22_mul_rn(C22_SQRT3, h0y), bz[0]), c22_mul_rn(h1y, bz[2]))
              )
            );
            r[2] = c22_add_rn(
              r[2],
              c22_mul_rn(
                sc_bz,
                c22_add_rn(c22_mul_rn(c22_mul_rn(-C22_SQRT3, h0x), bz[0]), c22_mul_rn(-h1x, bz[1]))
              )
            );
            {
              const double ty = c22_add_rn(
                c22_mul_rn(c22_mul_rn(C22_SQRT3, h0y), bz[2]),
                c22_mul_rn(h1y, c22_add_rn(bz[0], c22_mul_rn(C22_TWO_INV_SQRT5, bz[5])))
              );
              const double tx = c22_add_rn(
                c22_mul_rn(c22_mul_rn(C22_SQRT3, h0x), bz[1]),
                c22_mul_rn(h1x, c22_add_rn(bz[0], c22_mul_rn(C22_TWO_INV_SQRT5, bz[4])))
              );
              r[3] = c22_add_rn(r[3], c22_mul_rn(sc_bz, c22_add_rn(ty, -tx)));
            }
            if (a < 4) {
              r[4] = c22_add_rn(
                r[4], c22_mul_rn(
                        sc_bz, c22_add_rn(
                                 c22_mul_rn(c22_mul_rn(C22_SQRT15, h0y), bz[1]),
                                 c22_mul_rn(c22_mul_rn(C22_SQRT5, h1y), bz[3])
                               )
                      )
              );
              r[5] = c22_add_rn(
                r[5], c22_mul_rn(
                        sc_bz, c22_add_rn(
                                 c22_mul_rn(c22_mul_rn(-C22_SQRT15, h0x), bz[2]),
                                 c22_mul_rn(c22_mul_rn(-C22_SQRT5, h1x), bz[3])
                               )
                      )
              );
              {
                const double ty = c22_add_rn(
                  c22_mul_rn(c22_mul_rn(C22_SQRT15, h0y), bz[3]),
                  c22_mul_rn(h1y, c22_add_rn(c22_mul_rn(C22_SQRT5, bz[1]), c22_mul_rn(2.0, bz[7])))
                );
                const double tx = c22_add_rn(
                  c22_mul_rn(c22_mul_rn(C22_SQRT3, h0x), bz[4]),
                  c22_mul_rn(c22_mul_rn(C22_TWO_INV_SQRT5, h1x), bz[1])
                );
                r[6] = c22_add_rn(r[6], c22_mul_rn(sc_bz, c22_add_rn(ty, -tx)));
              }
              {
                const double ty = c22_add_rn(
                  c22_mul_rn(c22_mul_rn(C22_SQRT3, h0y), bz[5]),
                  c22_mul_rn(c22_mul_rn(C22_TWO_INV_SQRT5, h1y), bz[2])
                );
                const double tx = c22_add_rn(
                  c22_mul_rn(c22_mul_rn(C22_SQRT15, h0x), bz[3]),
                  c22_mul_rn(h1x, c22_add_rn(c22_mul_rn(C22_SQRT5, bz[2]), c22_mul_rn(2.0, bz[6])))
                );
                r[7] = c22_add_rn(r[7], c22_mul_rn(sc_bz, c22_add_rn(ty, -tx)));
              }
            }
          }
        } else {
          c22_eb_vol_cold(
            a, geo, qmem_d, has_Ex_nz, has_Ey_nz, has_Bz_nz, fc, jvx_inv, jvy_inv, h1, h2, h4, h5, r
          );
        }
      }
    }

    // 2c. Streaming Surfaces: x-direction (surfx / boundary_surfx).
    {
      const int cx = c22_conf_dx(a);
      const int cy = c22_conf_dy(a);
      const bool wv_pos = (geo.glo2 + ((double)i2 - 0.5) * geo.dx[2]) > 0.0;
      const double sc_sx = geo.rdx[0] * geo.rdx[2];
      const int u_lim = (a < 4) ? 8 : 4;

      if (is_x_lo && is_x_hi) {
        // 1-cell conf axis with zero-flux at both ends: zero flux & zero cfl_x.
      } else if (is_x_lo || is_x_hi) {
        const int edge = is_x_lo ? -1 : 1;
        const double *f_edge = fin + (pidx - (long)edge * geo.pa[1]) * (long)fin_nc;
        if (!(fabs(f_edge[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled)) {
          const double jpos_edge_inv = (edge == -1) ? s.jpos_inv[2] : s.jpos_inv[0];
          const bool use_skin = (edge == -1) ? wv_pos : !wv_pos;
          const double ev1 = wv_pos ? C22_C1 : -C22_C1;
          const double sc_up = (use_skin ? jpos_x_inv : jpos_edge_inv) * jvx_inv;
          double fup[8], gh[8];
          if (use_skin) {
            c22_trace_x_struct(fc, cy, ev1, sc_up, fup);
          } else {
            c22_trace_x_stock(f_edge, cy, ev1, sc_up, fup);
          }
          c22_apply_Gx(fup, h1, h4, gh);
          const double w_cx = (cx == 0) ? ((edge == -1) ? -C22_C0 : C22_C0) :
                                          ((cx == 1) ? -C22_C1 : ((edge == -1) ? -C22_C2 : C22_C2));
          const double fac = sc_sx * w_cx;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (u < u_lim) {
              r[u] = c22_fma(fac, gh[u], r[u]);
            }
          }
        }
      } else {
        const double *f_xl = fin + (pidx - geo.pa[1]) * (long)fin_nc;
        const double *f_xr = fin + (pidx + geo.pa[1]) * (long)fin_nc;
        const bool skip_sx =
          (geo.skip_thresh_scaled > 0.0) && (fabs(f_xl[0]) < geo.skip_thresh_scaled) &&
          (fc0_abs < geo.skip_thresh_scaled) && (fabs(f_xr[0]) < geo.skip_thresh_scaled);
        if (!skip_sx) {
          double up_l[8], up_r[8], gl[8], gr[8];
          if (wv_pos) {
            c22_trace_x_stock(f_xl, cy, C22_C1, s.jpos_inv[0] * jvx_inv, up_l);
            c22_trace_x_struct(fc, cy, C22_C1, jpos_x_inv * jvx_inv, up_r);
          } else {
            c22_trace_x_struct(fc, cy, -C22_C1, jpos_x_inv * jvx_inv, up_l);
            c22_trace_x_stock(f_xr, cy, -C22_C1, s.jpos_inv[2] * jvx_inv, up_r);
          }
          c22_apply_Gx(up_l, h1, h4, gl);
          c22_apply_Gx(up_r, h1, h4, gr);
          const double w_cx = (cx == 0) ? (sc_sx * C22_C0) :
                                          ((cx == 1) ? (-sc_sx * C22_C1) : (sc_sx * C22_C2));
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (u < u_lim) {
              const double comb = (cx == 1) ? (gl[u] + gr[u]) : (gl[u] - gr[u]);
              r[u] = c22_fma(w_cx, comb, r[u]);
            }
          }
          if (a == 0) {
            // Same left-to-right association as stock surfx: ((1.25*dv10)*dx10)*...
            cfl_cell +=
              fabs(1.25 * geo.rdx[2] * geo.rdx[0] * jpos_x_inv * (C22_SQRT3 * h1 * jvx_inv));
          }
        }
      }
    }

    // 2c'. Streaming Surfaces: y-direction (surfy / boundary_surfy).
    {
      const int cx = c22_conf_dx(a);
      const int cy = c22_conf_dy(a);
      const bool wv_pos = (geo.glo3 + ((double)i3 - 0.5) * geo.dx[3]) > 0.0;
      const double sc_sy = geo.rdx[1] * geo.rdx[3];
      const int u_lim = (a < 4) ? 8 : 4;

      if (is_y_lo && is_y_hi) {
        // 1-cell conf axis with zero-flux at both ends: zero flux & zero cfl_y.
      } else if (is_y_lo || is_y_hi) {
        const int edge = is_y_lo ? -1 : 1;
        const double *f_edge = fin + (pidx - (long)edge * geo.pa[2]) * (long)fin_nc;
        if (!(fabs(f_edge[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled)) {
          const double jpos_edge_inv = (edge == -1) ? s.jpos_inv[5] : s.jpos_inv[3];
          const bool use_skin = (edge == -1) ? wv_pos : !wv_pos;
          const double ev1 = wv_pos ? C22_C1 : -C22_C1;
          const double sc_up = (use_skin ? jpos_y_inv : jpos_edge_inv) * jvy_inv;
          double fup[8], gh[8];
          if (use_skin) {
            c22_trace_y_struct(fc, cx, ev1, sc_up, fup);
          } else {
            c22_trace_y_stock(f_edge, cx, ev1, sc_up, fup);
          }
          c22_apply_Gy(fup, h2, h5, gh);
          const double w_cy = (cy == 0) ? ((edge == -1) ? -C22_C0 : C22_C0) :
                                          ((cy == 1) ? -C22_C1 : ((edge == -1) ? -C22_C2 : C22_C2));
          const double fac = sc_sy * w_cy;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (u < u_lim) {
              r[u] = c22_fma(fac, gh[u], r[u]);
            }
          }
        }
      } else {
        const double *f_yl = fin + (pidx - geo.pa[2]) * (long)fin_nc;
        const double *f_yr = fin + (pidx + geo.pa[2]) * (long)fin_nc;
        const bool skip_sy =
          (geo.skip_thresh_scaled > 0.0) && (fabs(f_yl[0]) < geo.skip_thresh_scaled) &&
          (fc0_abs < geo.skip_thresh_scaled) && (fabs(f_yr[0]) < geo.skip_thresh_scaled);
        if (!skip_sy) {
          double up_l[8], up_r[8], gl[8], gr[8];
          if (wv_pos) {
            c22_trace_y_stock(f_yl, cx, C22_C1, s.jpos_inv[3] * jvy_inv, up_l);
            c22_trace_y_struct(fc, cx, C22_C1, jpos_y_inv * jvy_inv, up_r);
          } else {
            c22_trace_y_struct(fc, cx, -C22_C1, jpos_y_inv * jvy_inv, up_l);
            c22_trace_y_stock(f_yr, cx, -C22_C1, s.jpos_inv[5] * jvy_inv, up_r);
          }
          c22_apply_Gy(up_l, h2, h5, gl);
          c22_apply_Gy(up_r, h2, h5, gr);
          const double w_cy = (cy == 0) ? (sc_sy * C22_C0) :
                                          ((cy == 1) ? (-sc_sy * C22_C1) : (sc_sy * C22_C2));
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (u < u_lim) {
              const double comb = (cy == 1) ? (gl[u] + gr[u]) : (gl[u] - gr[u]);
              r[u] = c22_fma(w_cy, comb, r[u]);
            }
          }
          if (a == 0) {
            // Same left-to-right association as stock surfy: ((1.25*dv11)*dx11)*...
            cfl_cell +=
              fabs(1.25 * geo.rdx[3] * geo.rdx[1] * jpos_y_inv * (C22_SQRT3 * h2 * jvy_inv));
          }
        }
      }
    }

    // 2d. Velocity Surface Lift (vx and vy faces, exact 2-/3-cell skip check).
    {
      const double *f_vxl = (ivx > 0) ? s.f_tile[c22_tile_slot(ly, lx - 1)] : nullptr;
      const double *f_vxr = (ivx + 1 < geo.shape[2]) ? s.f_tile[c22_tile_slot(ly, lx + 1)] :
                                                       nullptr;
      const bool skip_vx = (geo.skip_thresh_scaled > 0.0) && (fc0_abs < geo.skip_thresh_scaled) &&
                           (!f_vxl || fabs(f_vxl[0]) < geo.skip_thresh_scaled) &&
                           (!f_vxr || fabs(f_vxr[0]) < geo.skip_thresh_scaled);
      if (!skip_vx) {
        const double *ml = s.fhat_vx[ly][lx];
        const double *mr = s.fhat_vx[ly][lx + 1];
        const double dv1_x = geo.rdx[2];
        const double d0 = ml[a] - mr[a];
        const double s0 = ml[a] + mr[a];
        const double d1 = ml[8 + a] - mr[8 + a];
        const double s1 = ml[8 + a] + mr[8 + a];
        r[0] = c22_fma(dv1_x * C22_C0, d0, r[0]);
        r[1] = c22_fma(-dv1_x * C22_C1, s0, r[1]);
        r[2] = c22_fma(dv1_x * C22_C0, d1, r[2]);
        r[3] = c22_fma(-dv1_x * C22_C1, s1, r[3]);
        if (a < 4) {
          const double d2 = ml[16 + a] - mr[16 + a];
          const double s2 = ml[16 + a] + mr[16 + a];
          r[4] = c22_fma(dv1_x * C22_C2, d0, r[4]);
          r[6] = c22_fma(dv1_x * C22_C2, d1, r[6]);
          r[5] = c22_fma(dv1_x * C22_C0, d2, r[5]);
          r[7] = c22_fma(-dv1_x * C22_C1, s2, r[7]);
        }
      }
    }
    {
      const double *f_vyl = (ivy > 0) ? s.f_tile[c22_tile_slot(ly - 1, lx)] : nullptr;
      const double *f_vyr = (ivy + 1 < geo.shape[3]) ? s.f_tile[c22_tile_slot(ly + 1, lx)] :
                                                       nullptr;
      const bool skip_vy = (geo.skip_thresh_scaled > 0.0) && (fc0_abs < geo.skip_thresh_scaled) &&
                           (!f_vyl || fabs(f_vyl[0]) < geo.skip_thresh_scaled) &&
                           (!f_vyr || fabs(f_vyr[0]) < geo.skip_thresh_scaled);
      if (!skip_vy) {
        const double *ml = s.fhat_vy[ly][lx];
        const double *mr = s.fhat_vy[ly + 1][lx];
        const double dv1_y = geo.rdx[3];
        const double d0 = ml[a] - mr[a];
        const double s0 = ml[a] + mr[a];
        const double d1 = ml[8 + a] - mr[8 + a];
        const double s1 = ml[8 + a] + mr[8 + a];
        r[0] = c22_fma(dv1_y * C22_C0, d0, r[0]);
        r[2] = c22_fma(-dv1_y * C22_C1, s0, r[2]);
        r[1] = c22_fma(dv1_y * C22_C0, d1, r[1]);
        r[3] = c22_fma(-dv1_y * C22_C1, s1, r[3]);
        if (a < 4) {
          const double d2 = ml[16 + a] - mr[16 + a];
          const double s2 = ml[16 + a] + mr[16 + a];
          r[5] = c22_fma(dv1_y * C22_C2, d0, r[5]);
          r[7] = c22_fma(dv1_y * C22_C2, d1, r[7]);
          r[4] = c22_fma(dv1_y * C22_C0, d2, r[4]);
          r[6] = c22_fma(-dv1_y * C22_C1, s2, r[6]);
        }
      }
    }

    if (a == 0) {
      // Add ONLY interior lower-face velocity CFL (matches stock vel_flux_surf).
      cfl_cell += s.cfl_vx[ly][lx] + s.cfl_vy[ly][lx];
    }

    // 2e. Writeback to global rhs and cflrate.
    double *rhs_d = rhs + ridx * (long)rhs_nc;
    if (geo.overwrite_rhs) {
      rhs_d[__ldg(&ro_phase_idx_2x2v[0][a])] = r[0];
      rhs_d[__ldg(&ro_phase_idx_2x2v[1][a])] = r[1];
      rhs_d[__ldg(&ro_phase_idx_2x2v[2][a])] = r[2];
      rhs_d[__ldg(&ro_phase_idx_2x2v[3][a])] = r[3];
      if (a < 4) {
        rhs_d[__ldg(&ro_phase_idx_2x2v[4][a])] = r[4];
        rhs_d[__ldg(&ro_phase_idx_2x2v[5][a])] = r[5];
        rhs_d[__ldg(&ro_phase_idx_2x2v[6][a])] = r[6];
        rhs_d[__ldg(&ro_phase_idx_2x2v[7][a])] = r[7];
      }
    } else {
      rhs_d[__ldg(&ro_phase_idx_2x2v[0][a])] += r[0];
      rhs_d[__ldg(&ro_phase_idx_2x2v[1][a])] += r[1];
      rhs_d[__ldg(&ro_phase_idx_2x2v[2][a])] += r[2];
      rhs_d[__ldg(&ro_phase_idx_2x2v[3][a])] += r[3];
      if (a < 4) {
        rhs_d[__ldg(&ro_phase_idx_2x2v[4][a])] += r[4];
        rhs_d[__ldg(&ro_phase_idx_2x2v[5][a])] += r[5];
        rhs_d[__ldg(&ro_phase_idx_2x2v[6][a])] += r[6];
        rhs_d[__ldg(&ro_phase_idx_2x2v[7][a])] += r[7];
      }
    }

    if (a == 0) {
      double *cfl_d = cflrate + pidx * (long)cfl_nc;
      if (geo.overwrite_cflrate) {
        cfl_d[0] = cfl_cell;
      } else {
        cfl_d[0] += cfl_cell;
      }
    }
  }

  // 2f. CTA-uniform optional fused M1i reduction (16 components per (ix, iy) cell).
  if (m1i_out) {
    // 8-lane grouped warp reduction across the 4 cells in each warp.
    m1x_acc += __shfl_down_sync(0xffffffffu, m1x_acc, 16);
    m1x_acc += __shfl_down_sync(0xffffffffu, m1x_acc, 8);
    m1y_acc += __shfl_down_sync(0xffffffffu, m1y_acc, 16);
    m1y_acc += __shfl_down_sync(0xffffffffu, m1y_acc, 8);

    if (lane < 8) {
      s.u.m1i_warp[warp_id][lane] = m1x_acc;
      s.u.m1i_warp[warp_id][8 + lane] = m1y_acc;
    }
    __syncthreads(); // B2: CTA-uniform when m1i_out != NULL.

    if (tid < 16) {
      const double sum =
        s.u.m1i_warp[0][tid] + s.u.m1i_warp[1][tid] + s.u.m1i_warp[2][tid] + s.u.m1i_warp[3][tid];
      atomicAdd(&m1i_out[cidx * (long)m1i_nc + tid], sum);
    }
  }
}

} // namespace

extern "C" {

bool
gkyl_dg_vlasov_colless_2x2v_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id, enum gkyl_field_id field_id,
  const struct gkyl_vlasov_position_map *pos_map, const struct gkyl_vlasov_velocity_map *vel_map,
  bool has_E, bool has_B, bool has_phi, bool has_rad, bool use_lo,
  const int zero_flux_flags[2 * GKYL_MAX_DIM], bool use_gpu
)
{
  (void)has_E;
  (void)has_B;
  if (!use_gpu || !conf_basis || !phase_basis || !pos_map || !vel_map || !zero_flux_flags) {
    return false;
  }
  if (conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || conf_basis->ndim != 2 ||
      conf_basis->poly_order != 2) {
    return false;
  }
  if (phase_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || phase_basis->ndim != 4 ||
      phase_basis->poly_order != 2) {
    return false;
  }
  if (model_id != GKYL_MODEL_DEFAULT || hamil_id != GKYL_HAMIL_VEL_SPARSE ||
      field_id != GKYL_FIELD_E_B) {
    return false;
  }
  if (!pos_map->is_identity || !vel_map->is_identity ||
      vel_map->rep != GKYL_VLASOV_VMAP_C0_LINEAR) {
    return false;
  }
  if (has_phi || has_rad || use_lo) {
    return false;
  }
  // Velocity directions (d = 2, 3) must have zero-flux BCs on both ends (upper offset d + pdim = d + 4).
  for (int d = 2; d < 4; ++d) {
    if (!zero_flux_flags[d] || !zero_flux_flags[d + 4]) {
      return false;
    }
  }
  return true;
}

void
gkyl_dg_vlasov_colless_2x2v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_2x2v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
)
{
  assert(
    inp && inp->phase_grid && inp->conf_range && inp->vel_range && inp->hamil_range &&
    inp->phase_range && inp->jacob_pos && inp->jacob_vel && inp->jacob_vel_surf && inp->hamil &&
    fin && cflrate && rhs
  );
  assert(inp->phase_grid->ndim == 4);
  assert(inp->conf_range->ndim == 2);
  assert(inp->vel_range->ndim == 2);
  assert(inp->hamil_range->ndim == 2);
  assert(inp->phase_range->ndim == 4);

  // rhs_range only needs the same shape as phase_range (e.g. ghostless local_packed fnew);
  // geo.ra[0] is shifted below so phase indices (i0..i3) map phase_lo -> rhs_lo.
  const struct gkyl_range *rhs_rng = inp->rhs_range ? inp->rhs_range : inp->phase_range;
  assert(rhs_rng->ndim == 4);
  for (int d = 0; d < 4; ++d) {
    assert(
      rhs_rng->upper[d] - rhs_rng->lower[d] ==
      inp->phase_range->upper[d] - inp->phase_range->lower[d]
    );
  }

  if (m1i_out) {
    gkyl_array_clear_range(m1i_out, 0.0, inp->conf_range);
  }
  if (inp->phase_range->volume == 0) {
    return;
  }

  struct c22_geom geo = {};
  for (int d = 0; d < 5; ++d) {
    geo.pa[d] = inp->phase_range->ac[d];
    geo.ra[d] = rhs_rng->ac[d];
  }
  for (int d = 0; d < 3; ++d) {
    geo.ca[d] = inp->conf_range->ac[d];
    geo.va[d] = inp->vel_range->ac[d];
    geo.ha[d] = inp->hamil_range->ac[d];
  }
  for (int d = 0; d < 4; ++d) {
    geo.lo[d] = inp->phase_range->lower[d];
    geo.up[d] = inp->phase_range->upper[d];
    geo.shape[d] = geo.up[d] - geo.lo[d] + 1;
    geo.dx[d] = inp->phase_grid->dx[d];
    geo.rdx[d] = 2.0 / geo.dx[d];
  }
  {
    // rhs_range lower-index shift: ridx_4d(geo.ra, phase idx) == gkyl_range_idx(rhs_rng, rhs idx).
    const long r_base = gkyl_range_idx(rhs_rng, rhs_rng->lower);
    geo.ra[0] = r_base - (long)geo.lo[0] * geo.ra[1] - (long)geo.lo[1] * geo.ra[2] -
                (long)geo.lo[2] * geo.ra[3] - (long)geo.lo[3] * geo.ra[4];
  }
  geo.glo2 = inp->phase_grid->lower[2];
  geo.glo3 = inp->phase_grid->lower[3];
  // Scale skip_cell_thresh identically to dg_vlasov / dg_vlasov_vel_flux_surf
  // (in IEEE-754 binary64, pow(sqrt(2.0), 4.0) is 1 ULP above 4.0).
  const int pdim = 4;
  geo.skip_thresh_scaled =
    (inp->skip_cell_thresh > 0.0) ? (inp->skip_cell_thresh * pow(sqrt(2.0), (double)pdim)) : -1.0;
  for (int d = 0; d < 8; ++d) {
    geo.zero_flux[d] = inp->zero_flux_flags[d];
  }
  geo.has_E = inp->has_E;
  geo.has_B = inp->has_B;
  geo.overwrite_rhs = inp->overwrite_rhs;
  geo.overwrite_cflrate = inp->overwrite_cflrate;

  const int n_conf = geo.shape[0] * geo.shape[1];
  const int n_vxt = (geo.shape[2] + C22_TX - 1) / C22_TX;
  const int n_vyt = (geo.shape[3] + C22_TY - 1) / C22_TY;
  const int nblocks = n_conf * n_vxt * n_vyt;

  const double *jpos_d = (const double *)inp->jacob_pos->data;
  const int jpos_nc = (int)(inp->jacob_pos->esznc / sizeof(double));
  const double *jvel_d = (const double *)inp->jacob_vel->data;
  const int jvel_nc = (int)(inp->jacob_vel->esznc / sizeof(double));
  const double *jvs_d = (const double *)inp->jacob_vel_surf->data;
  const int jvs_nc = (int)(inp->jacob_vel_surf->esznc / sizeof(double));
  const double *hamil_d = (const double *)inp->hamil->data;
  const int hamil_nc = (int)(inp->hamil->esznc / sizeof(double));
  const double *qmem_d = inp->qmem ? (const double *)inp->qmem->data : nullptr;
  const int qmem_nc = inp->qmem ? (int)(inp->qmem->esznc / sizeof(double)) : 0;
  const double *fin_d = (const double *)fin->data;
  const int fin_nc = (int)(fin->esznc / sizeof(double));
  double *cfl_d = (double *)cflrate->data;
  const int cfl_nc = (int)(cflrate->esznc / sizeof(double));
  double *rhs_d = (double *)rhs->data;
  const int rhs_nc = (int)(rhs->esznc / sizeof(double));
  double *m1i_d = m1i_out ? (double *)m1i_out->data : nullptr;
  const int m1i_nc = m1i_out ? (int)(m1i_out->esznc / sizeof(double)) : 0;

  c22_fused_advance_ker<<<nblocks, C22_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, jpos_d, jpos_nc, jvel_d, jvel_nc, jvs_d, jvs_nc, hamil_d, hamil_nc, qmem_d, qmem_nc, fin_d,
    fin_nc, cfl_d, cfl_nc, rhs_d, rhs_nc, m1i_d, m1i_nc
  );
}

} // extern "C"
