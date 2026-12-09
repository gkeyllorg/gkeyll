/* -*- c++ -*- */

// Direct non-RDC CUDA fast path for 2x3v serendipity p2 collisionless Vlasov-Maxwell
// (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, identity pos/vel maps,
// C0 linear velocity map, HO velocity surface flux, velocity zero-flux boundaries).
//
// Provides both split kernels and the fused production kernel:
//   1. colless2_vel_flux_surf_ker (split): direct 1-warp-per-cell HO Lax velocity surface flux
//      via 1D-1D tensor-factored 4-point Gauss-Legendre transforms (~23.7k FLOPs/cell).
//   2. colless2_hyper_dg_ker (split): direct 1-warp-per-cell hyper-DG (volume + conf/vel surf)
//      with exact 4x4 conf-nodal E_vol + B_vol, exact bitwise B == 0 gate, and (x, y)-tiled
//      block scheduling for L2 streaming neighbor reuse.
//   3. colless2_fused_advance_ker (fused): 2x2 (ivx, ivy) velocity-tile sweep over ivz
//      with 3 CTA barriers (B0/B1/B2), eliminating
//      the global vel_flux_surf array completely, using SymPy-verified conf-nodal E_vol + B_vol
//      from gkyl_vlasov_colless_p2_tables_priv.h, and optionally fusing M1i accumulation.

#include <cassert>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_colless_2x3v_p2_priv.h>
#include <gkyl_util.h>
}

#include <gkyl_vlasov_colless_p2_tables_priv.h>

namespace
{

constexpr int COLLESS2_WARP_SIZE = 32;
constexpr int COLLESS2_WARPS_PER_BLOCK = 4;
constexpr int COLLESS2_THREADS = COLLESS2_WARPS_PER_BLOCK * COLLESS2_WARP_SIZE;

// Minimum resident CTAs per SM (128 threads each), tuned per architecture for maximum occupancy
// with zero local-memory spills under Gkeyll's production NVCC flags
// (-Xptxas --disable-optimizer-constants, verified via ptxas -v and cuobjdump on libg0vlasov.so).
constexpr int COLLESS2_VF_MIN_CTAS = 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
constexpr int COLLESS2_HDG_MIN_CTAS = 6;
constexpr int COLLESS2_FUSED_MIN_CTAS = 5;
constexpr int COLLESS2_SMEM_PER_SM = 233472; // 228 KiB (sm_90)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
constexpr int COLLESS2_HDG_MIN_CTAS = 6;
constexpr int COLLESS2_FUSED_MIN_CTAS = 4;
constexpr int COLLESS2_SMEM_PER_SM = 233472; // 228 KiB (sm_100 / sm_103)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
constexpr int COLLESS2_HDG_MIN_CTAS = 4;
constexpr int COLLESS2_FUSED_MIN_CTAS = 4;
constexpr int COLLESS2_SMEM_PER_SM = 167936; // 164 KiB (sm_80)
#elif defined(__CUDA_ARCH__) && \
  (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr int COLLESS2_HDG_MIN_CTAS = 4;
constexpr int COLLESS2_FUSED_MIN_CTAS = 4;
constexpr int COLLESS2_SMEM_PER_SM = 102400; // 100 KiB (sm_86 / sm_89 / sm_120)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
constexpr int COLLESS2_HDG_MIN_CTAS = 2;
constexpr int COLLESS2_FUSED_MIN_CTAS = 2;
constexpr int COLLESS2_SMEM_PER_SM = 65536; // 64 KiB (sm_75)
#else
// Conservative portable floor for sm_70 (96 KiB) and fallback.
constexpr int COLLESS2_HDG_MIN_CTAS = 4;
constexpr int COLLESS2_FUSED_MIN_CTAS = 3;
constexpr int COLLESS2_SMEM_PER_SM = 98304; // 96 KiB floor
#endif

// Strict-FP-aware FMA helper: honors USE_STRICT_FP=1 (-DGKYL_FP_CONTRACT_OFF --fmad=false).
__device__ __forceinline__ double
colless2_fma(double a, double b, double c)
{
#ifdef GKYL_FP_CONTRACT_OFF
  return a * b + c;
#else
  return fma(a, b, c);
#endif
}

// Datacenter FP64 Tensor Core (DMMA) allowlist:
//   - Disabled under USE_STRICT_FP=1 (-DGKYL_FP_CONTRACT_OFF).
//   - Enabled ONLY on full-rate FP64 Tensor Core datacenter architectures
//     (sm_80 A100, sm_90 H100, sm_100 B200, sm_103 B300); strictly OFF on
//     consumer/workstation GPUs (sm_75, sm_86, sm_89, sm_120).
#if !defined(GKYL_FP_CONTRACT_OFF) && defined(__CUDA_ARCH__) && \
  (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
#define COLLESS2_USE_DMMA 1
#else
#define COLLESS2_USE_DMMA 0
#endif

#if COLLESS2_USE_DMMA && (__CUDA_ARCH__ == 900)
#define COLLESS2_USE_DMMA_HOPPER 1
#else
#define COLLESS2_USE_DMMA_HOPPER 0
#endif

#if COLLESS2_USE_DMMA
__device__ __forceinline__ void
colless2_dmma_m8n8k4(double &d0, double &d1, double a0, double b0, double c0, double c1)
{
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
               : "=d"(d0), "=d"(d1)
               : "d"(a0), "d"(b0), "d"(c0), "d"(c1));
}

__device__ __forceinline__ void
colless2_dmma_m16n8k8(
  double &d0, double &d1, double &d2, double &d3, double a0, double a1, double a2, double a3,
  double b0, double b1, double c0, double c1, double c2, double c3
)
{
#if COLLESS2_USE_DMMA_HOPPER
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
               : "=d"(d0), "=d"(d1), "=d"(d2), "=d"(d3)
               : "d"(a0), "d"(a1), "d"(a2), "d"(a3), "d"(b0), "d"(b1), "d"(c0), "d"(c1), "d"(c2),
                 "d"(c3));
#else
  colless2_dmma_m8n8k4(d0, d1, a0, b0, c0, c1);
  colless2_dmma_m8n8k4(d0, d1, a2, b1, d0, d1);
  colless2_dmma_m8n8k4(d2, d3, a1, b0, c2, c3);
  colless2_dmma_m8n8k4(d2, d3, a3, b1, d2, d3);
#endif
}

__device__ __forceinline__ void
colless2_dmma_m16n8k16(
  double &d0, double &d1, double &d2, double &d3, double a0, double a1, double a2, double a3,
  double a4, double a5, double a6, double a7, double b0, double b1, double b2, double b3, double c0,
  double c1, double c2, double c3
)
{
#if COLLESS2_USE_DMMA_HOPPER
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7, %8, %9, %10, %11}, "
               "{%12, %13, %14, %15}, {%16, %17, %18, %19};\n"
               : "=d"(d0), "=d"(d1), "=d"(d2), "=d"(d3)
               : "d"(a0), "d"(a1), "d"(a2), "d"(a3), "d"(a4), "d"(a5), "d"(a6), "d"(a7), "d"(b0),
                 "d"(b1), "d"(b2), "d"(b3), "d"(c0), "d"(c1), "d"(c2), "d"(c3));
#else
  colless2_dmma_m16n8k8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
  colless2_dmma_m16n8k8(d0, d1, d2, d3, a4, a5, a6, a7, b2, b3, d0, d1, d2, d3);
#endif
}
#endif

template <typename T>
__device__ __forceinline__ T
colless2_ldg(const T *ptr)
{
  return __ldg(ptr);
}

// (x, y) tile side for L2-resident streaming neighbor reuse in hyper_dg.
constexpr int COLLESS2_CONF_TILE = 8;

// Exact 1D orthonormal Legendre and 4-point Gauss-Legendre constants.
constexpr double COLLESS2_C0 = 0.70710678118654752440; // sqrt(1/2)
constexpr double COLLESS2_C1 = 1.22474487139158904910; // sqrt(3/2)
constexpr double COLLESS2_C2 = 1.58113883008418966599; // sqrt(5/2)

constexpr double COLLESS2_D1_1 = 1.73205080756887729353; // sqrt(3)
constexpr double COLLESS2_D1_2 = 3.87298334620741688518; // sqrt(15)

constexpr double COLLESS2_SQRT_3_8 = 0.61237243569579452455; // sqrt(3/8)
constexpr double COLLESS2_THREE_SQRT_5_8 = 2.37170824512628449899; // 3*sqrt(5/8)
constexpr double COLLESS2_MV_X01 = 1.36930639376291529159; // 3*sqrt(5/8) / sqrt(3) = sqrt(15/8)
constexpr double COLLESS2_MV_X12 = 1.22474487139158904910; // 3*sqrt(5/8) * 2/sqrt(15) = sqrt(3/2)

// Exact surfx/surfy CFL constant from vlasov_hamil_vel_sparse_surf{x,y}_2x3v_ser_p2.c:
// 0.8838834764831842 * 1.7320508075688772 = (5/4) * sqrt(3/2).
constexpr double COLLESS2_CONF_CFL_FAC = 0.8838834764831842;
constexpr double COLLESS2_SQRT_3 = 1.7320508075688772;

// 4-point Gauss-Legendre abscissas (symmetric: x[3-q] = -x[q]) and weights (w[3-q] = w[q]).
constexpr double COLLESS2_GL4_X0 = -0.86113631159405257522;
constexpr double COLLESS2_GL4_X1 = -0.33998104358485626480;

// Orthonormal Legendre values at positive nodes: P1(|x_q|) > 0, P2(x_0) > 0, P2(x_1) < 0.
constexpr double COLLESS2_P1_0 = 1.05467228119388508190; // sqrt(3/2) * |x0|
constexpr double COLLESS2_P1_1 = 0.41639003950091302267; // sqrt(3/2) * |x1|
constexpr double COLLESS2_P2_0 = 0.96818446468440310935; // sqrt(5/2) * (1.5*x0^2 - 0.5)
constexpr double COLLESS2_P2_1 = -0.51643051323177747462; // sqrt(5/2) * (1.5*x1^2 - 0.5)

// Weighted Gauss-Legendre projection factors: w_q * P_p(|x_q|).
// Note w0*P2(x0) = -w1*P2(x1) identically since integral P2 dx = 0.
constexpr double COLLESS2_W0_0 = 0.24597051986528997762;
constexpr double COLLESS2_W0_1 = 0.46113626132125761868;
constexpr double COLLESS2_W1_0 = 0.36687286304546407177;
constexpr double COLLESS2_W1_1 = 0.27154674679354467980;
constexpr double COLLESS2_W2_0 = 0.33678765702728169062;

__device__ __forceinline__ int
colless2_deg_to_c(int p0, int p1)
{
  // Exact inverse of 2D serendipity p2 degrees (0..7), -1 for (2, 2).
  if (p0 == 0) {
    return (p1 == 0) ? 0 : ((p1 == 1) ? 2 : 5);
  }
  if (p0 == 1) {
    return (p1 == 0) ? 1 : ((p1 == 1) ? 3 : 7);
  }
  return (p1 == 0) ? 4 : ((p1 == 1) ? 6 : -1);
}

__device__ __forceinline__ int
colless2_c_deg_d(int c, int d)
{
  // c=0..7: px={0,1,0,1,2,0,2,1}, py={0,0,1,1,0,2,1,2}
  unsigned mask = (d == 0) ? 0x12021010u : 0x21201100u;
  return (int)((mask >> (c * 4)) & 3u);
}

__device__ __forceinline__ int
colless2_u_nconf(int u)
{
  return (u < 7 || u == 10) ? 8 : 4;
}

__device__ __forceinline__ double
colless2_gl4_x(int q)
{
  double ax = (q == 1 || q == 2) ? -COLLESS2_GL4_X1 : -COLLESS2_GL4_X0;
  return (q < 2) ? -ax : ax;
}

// Exact IEEE-754 binary64 bitwise safe-band predicates and pure-register power-of-2
// rescaling helpers (zero libdevice frexp/ldexp calls, zero stack/local spills):
//   - colless2_in_safe_band_nz(x): strictly nonzero finite double with unbiased exponent
//     e in [-200, +200] (2^-200 <= |x| < 2^201; biased bits [0x33700000u, 0x4c700000u]).
//   - colless2_in_safe_band(x): x == +-0.0 OR colless2_in_safe_band_nz(x).
//   - colless2_in_modal_safe_band(x): x == +-0.0 OR unbiased e in [-205, +205] (so modal qmem
//     producing nodal E/B at the exact +-200 boundary passes while C_E/C_B stay strictly normal).
__device__ __forceinline__ bool
colless2_in_safe_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x33700000u) <= 0x19000000u;
}

__device__ __forceinline__ bool
colless2_in_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x33700000u) <= 0x19000000u);
}

__device__ __forceinline__ bool
colless2_in_modal_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x33200000u) <= 0x19a00000u);
}

__device__ __forceinline__ bool
colless2_is_finite(double x)
{
  return (((unsigned)__double2hiint(x)) & 0x7ff00000u) != 0x7ff00000u;
}

__device__ __forceinline__ bool
colless2_is_finite_nonzero(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  return ((hi & 0x7ff00000u) != 0x7ff00000u) && ((hi | lo) != 0u);
}

// Split finite nonzero double x into signed m in [1, 2) and unbiased exponent e_out such that
// x == m * 2^e_out identically (normalizes subnormals via * 2^54 with zero rounding).
// Uses 32-bit __hiloint2double constants so ptxas never hoists 64-bit literals across loops.
// For +-0.0 / Inf / NaN, returns x unchanged and sets e_out = 0.
__device__ __forceinline__ double
colless2_norm_split(double x, int &e_out)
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

// Bit-exact pure-register ldexp(x, e) with zero double rounding into subnormals.
__device__ __forceinline__ double
colless2_ldexp_exact(double x, int e)
{
  int ex;
  const double m = colless2_norm_split(x, ex);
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

// Exponent-safe 3-factor product a * b * c (fast path when all 3 lie in safe band [-200, +200]).
__device__ __forceinline__ double
colless2_safe_mul3(double a, double b, double c)
{
  if (colless2_in_safe_band(a) && colless2_in_safe_band(b) && colless2_in_safe_band(c)) {
    return (a * b) * c;
  }
  int ea, eb, ec;
  const double ma = colless2_norm_split(a, ea);
  const double mb = colless2_norm_split(b, eb);
  const double mc = colless2_norm_split(c, ec);
  return colless2_ldexp_exact((ma * mb) * mc, ea + eb + ec);
}

__device__ __forceinline__ double
colless2_safe_mul4(double a, double b, double c, double d)
{
  if (colless2_in_safe_band(a) && colless2_in_safe_band(b) && colless2_in_safe_band(c) &&
      colless2_in_safe_band(d)) {
    return (a * b) * (c * d);
  }
  int ea, eb, ec, ed;
  const double ma = colless2_norm_split(a, ea);
  const double mb = colless2_norm_split(b, eb);
  const double mc = colless2_norm_split(c, ec);
  const double md = colless2_norm_split(d, ed);
  return colless2_ldexp_exact((ma * mb) * (mc * md), ea + eb + ec + ed);
}

// Exponent-safe Hamiltonian streaming/volume factor ((rdx_x * jpos_inv) / jv_d) * (rdx_v * h * c).
// Folds conf-space rdx_x with velocity-space rdx_v*h before forming any intermediate product so
// compensating extremes (e.g. rdx_x = 2^-600, rdx_v = 2^600, h = 2^600) stay strictly finite.
__device__ __forceinline__ double
colless2_safe_hvol_fac(
  double rdx_x, double jpos_inv, double rdx_v, double jv_d, double jv_inv, double h, double c
)
{
  if (colless2_in_safe_band(rdx_x) && colless2_in_safe_band(jpos_inv) &&
      colless2_in_safe_band(rdx_v) && (jv_d > 0.0) && colless2_in_safe_band_nz(jv_d) &&
      colless2_in_safe_band(h)) {
    return ((rdx_x * jpos_inv) * jv_inv) * ((rdx_v * h) * c);
  }
  if (colless2_is_finite(rdx_x) && colless2_is_finite(jpos_inv) && colless2_is_finite(rdx_v) &&
      (jv_d > 0.0) && colless2_is_finite_nonzero(jv_d) && colless2_is_finite(h)) {
    if (!(colless2_is_finite_nonzero(rdx_x) && colless2_is_finite_nonzero(jpos_inv) &&
          colless2_is_finite_nonzero(rdx_v) && colless2_is_finite_nonzero(h))) {
      return 0.0;
    }
    int ex, ejp, ev, ejv = 0, eh, ec;
    const double mx = colless2_norm_split(rdx_x, ex);
    const double mjp = colless2_norm_split(jpos_inv, ejp);
    const double mv = colless2_norm_split(rdx_v, ev);
    const double mjv = (jv_d == 1.0) ? 1.0 : colless2_norm_split(jv_d, ejv);
    const double mh = colless2_norm_split(h, eh);
    const double mc = colless2_norm_split(c, ec);
    const double q = ((jv_d == 1.0) ? (mx * mjp) : ((mx * mjp) / mjv)) * ((mv * mh) * mc);
    return colless2_ldexp_exact(q, ex + ejp - ejv + ev + eh + ec);
  }
  const double sc = (jv_d == 1.0) ? (rdx_x * jpos_inv) : ((rdx_x * jpos_inv) / jv_d);
  return sc * ((rdx_v * h) * c);
}

// Exponent-safe (cf * dot) * 2^shift for fused E_vol: hot path (shift == 0) is a single FMUL;
// cold path avoids premature cf * dot overflow/underflow before applying negative/positive shift.
__device__ __forceinline__ double
colless2_safe_mul_ldexp(double cf, double dot, int shift)
{
  if (shift == 0) {
    return cf * dot;
  }
  if (colless2_is_finite_nonzero(cf) && colless2_is_finite_nonzero(dot)) {
    int ec, ed;
    const double mc = colless2_norm_split(cf, ec);
    const double md = colless2_norm_split(dot, ed);
    return colless2_ldexp_exact(mc * md, ec + ed + shift);
  }
  return colless2_ldexp_exact(cf * dot, shift);
}

// Exact unbiased binary64 exponent for a finite nonzero double (normalizes subnormals via * 2^54).
__device__ __forceinline__ int
colless2_double_exp(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  if (exp_bits != 0u) {
    return (int)(exp_bits >> 20) - 1023;
  }
  x *= __hiloint2double(0x43500000, 0);
  return (int)((((unsigned)__double2hiint(x)) & 0x7ff00000u) >> 20) - (1023 + 54);
}

// Exponent-safe gap-peeling helper over up to 8 modal values in vals[0..n-1] (active bits in
// rem_mask). Guarantees:
//   - Nonfinite active values are skipped during Phase-0 band peeling (handled by Phase 1).
//   - If all active finite nonzero values span <= max_span, takes all in one midpoint-centered pass.
//   - Otherwise cuts at the largest adjacent exponent gap within [e_hi - max_span, e_hi] (preferring
//     wider prefix on tie). By Pigeonhole over <= 8 scalars, max gap >= ceil((max_span+1)/7)
//     (>= 66 > 64 for max_span=455; >= 56 > 53 for max_span=390), so cancelling pairs never split,
//     every scaled value lies in [2^-(max_span/2), 2^(max_span/2 + 1)), and the loop terminates in
//     <= 5 bands across all IEEE-754 exponents [-1074, +1023].
__device__ __forceinline__ void
colless2_peel_8_band(
  const double *__restrict__ vals, int n, uint8_t rem_mask, int max_span, int &exp_out,
  uint8_t &pass_mask_out, uint8_t &next_mask_out
)
{
  const uint8_t active_mask = (uint8_t)(rem_mask & (uint8_t)((1u << n) - 1u));
  uint8_t nz_mask = 0u;
  int e_hi = -2000;
  int e_lo = 2000;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    if (((active_mask >> i) & 1u) == 0u) {
      continue;
    }
    const double v = vals[i];
    if (colless2_is_finite_nonzero(v)) {
      const int ei = colless2_double_exp(v);
      nz_mask |= (uint8_t)(1u << i);
      if (ei > e_hi) {
        e_hi = ei;
      }
      if (ei < e_lo) {
        e_lo = ei;
      }
    }
  }
  if (nz_mask == 0u) {
    exp_out = 0;
    pass_mask_out = 0u;
    next_mask_out = 0u;
    return;
  }
  if (e_hi - e_lo <= max_span) {
    exp_out = (e_hi + e_lo) / 2;
    pass_mask_out = nz_mask;
    next_mask_out = 0u;
    return;
  }

  int best_gap = -1;
  int best_span = -1;
  int e_cut = e_hi;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    if (((nz_mask >> i) & 1u) == 0u) {
      continue;
    }
    const int ei = colless2_double_exp(vals[i]);
    const int span = e_hi - ei;
    if (span > max_span) {
      continue;
    }
    int next_lo = -2000;
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
      if (((nz_mask >> j) & 1u) == 0u) {
        continue;
      }
      const int ej = colless2_double_exp(vals[j]);
      if (ej < ei && ej > next_lo) {
        next_lo = ej;
      }
    }
    if (next_lo > -2000) {
      const int gap = ei - next_lo;
      if (gap > best_gap || (gap == best_gap && span > best_span)) {
        best_gap = gap;
        best_span = span;
        e_cut = ei;
      }
    }
  }

  uint8_t pass_mask = 0u;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    if (((nz_mask >> i) & 1u) == 0u) {
      continue;
    }
    const int ei = colless2_double_exp(vals[i]);
    if (ei >= e_cut) {
      pass_mask |= (uint8_t)(1u << i);
    }
  }
  exp_out = (e_hi + e_cut) / 2;
  pass_mask_out = pass_mask;
  next_mask_out = (uint8_t)(nz_mask & ~pass_mask);
}

// Cold lane-0 gap-peeling helper over all finite nonzero entries of vals[0..n-1] with unbiased
// exponent < e_ceil (used for 112-mode structured f_c in wide-span B_vol so arbitrary 2D (u, c)
// spans never split cancelling clusters or erase small modes). Uses SMEM occ_u32[0..13] (448 bits;
// requires max_span <= 447) as an occupancy bitmap so zero local memory is allocated. Nonfinite
// entries are skipped during Phase-0 peeling (handled by Phase 1); returns e_cut_out = 2000 when
// no finite nonzero entries remain below e_ceil.
__device__ __forceinline__ void
colless2_peel_array_band(
  const double *__restrict__ vals, int n, int e_ceil, int max_span, uint32_t *__restrict__ occ_u32,
  int &e_cut_out, int &exp_out, int &next_ceil_out
)
{
  int e_hi = -2000;
  int e_lo = 2000;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const double v = vals[i];
    if (colless2_is_finite_nonzero(v)) {
      const int ei = colless2_double_exp(v);
      if (ei < e_ceil) {
        if (ei > e_hi) {
          e_hi = ei;
        }
        if (ei < e_lo) {
          e_lo = ei;
        }
      }
    }
  }
  if (e_hi == -2000) {
    e_cut_out = 2000;
    exp_out = 0;
    next_ceil_out = -2000;
    return;
  }
  if (e_hi - e_lo <= max_span) {
    e_cut_out = e_lo;
    exp_out = (e_hi + e_lo) / 2;
    next_ceil_out = -2000;
    return;
  }

#pragma unroll 1
  for (int w = 0; w < 14; ++w) {
    occ_u32[w] = 0u;
  }
  int e_below = -2000;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const double v = vals[i];
    if (colless2_is_finite_nonzero(v)) {
      const int ei = colless2_double_exp(v);
      if (ei < e_ceil) {
        const int off = e_hi - ei;
        if (off <= max_span) {
          occ_u32[off >> 5] |= (1u << (off & 31));
        } else if (ei > e_below) {
          e_below = ei;
        }
      }
    }
  }

  int prev_off = 0;
  int best_gap = -1;
  int best_cut_off = 0;
#pragma unroll 1
  for (int off = 1; off <= max_span; ++off) {
    if (((occ_u32[off >> 5] >> (off & 31)) & 1u) != 0u) {
      const int gap = off - prev_off;
      if (gap >= best_gap) {
        best_gap = gap;
        best_cut_off = prev_off;
      }
      prev_off = off;
    }
  }
  {
    const int last_gap = (e_hi - prev_off) - e_below;
    if (last_gap >= best_gap) {
      best_gap = last_gap;
      best_cut_off = prev_off;
    }
  }
  const int e_cut = e_hi - best_cut_off;
  e_cut_out = e_cut;
  exp_out = (e_hi + e_cut) / 2;
  next_ceil_out = e_cut;
}

// Warp-cooperative per-velocity-mode (u in 0..19) scan & scaling of structured f_c[0..111] into
// buf[0..111] with per-u power-of-2 shifts stored in buf[112..131] for fused E_vol.
// Hot path (all 112 modes in safe band [-200, +200]): sets f_in_band_out = true, *f_wide_out = false,
// *f_has_nf_out = false and returns f_c directly with zero writes to buf. On out-of-band inputs,
// each velocity mode u is scaled independently across ONLY its own 8 (u<8) or 4 (u>=8) conf modes
// with max_hi (750 when E is in-band [-205, +205], 550 when E is out-of-band with max_hi_E = 450),
// *f_wide_out is set true if any finite velocity mode u has conf-mode exponent span > 450, and
// *f_has_nf_out is set true if any entry of f_c[0..111] is nonfinite.
__device__ __forceinline__ const double *
colless2_prep_f_per_u_struct(
  int lane, const double *__restrict__ f_c, double *__restrict__ buf, bool &f_in_band_out,
  int max_hi = 550, bool *f_wide_out = nullptr, bool *f_has_nf_out = nullptr
)
{
  int oob = 0;
#pragma unroll
  for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
    if (!colless2_in_safe_band(f_c[s_idx])) {
      oob = 1;
    }
  }
  if (!__any_sync(0xffffffffu, oob)) {
    f_in_band_out = true;
    if (f_wide_out != nullptr) {
      *f_wide_out = false;
    }
    if (f_has_nf_out != nullptr) {
      *f_has_nf_out = false;
    }
    return f_c;
  }
  f_in_band_out = false;
  int u_wide = 0;
  int u_nf = 0;
  if (lane < 20) {
    const int base = (lane < 8) ? (lane * 8) : (64 + (lane - 8) * 4);
    const int nc = (lane < 8) ? 8 : 4;
    int nf = 0;
    int nz = 0;
    int u_oob = 0;
    int emax = -1075;
    int emin = 1024;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const double v = f_c[base + c];
      if (!colless2_in_safe_band(v)) {
        u_oob = 1;
      }
      if (!colless2_is_finite(v)) {
        nf = 1;
      } else if (colless2_is_finite_nonzero(v)) {
        nz = 1;
        int ec = 0;
        (void)colless2_norm_split(v, ec);
        if (ec > emax) {
          emax = ec;
        }
        if (ec < emin) {
          emin = ec;
        }
      }
    }
    int eu = 0;
    if (u_oob && !nf && nz) {
      const int mid = (emax + emin) / 2;
      eu = (emax - max_hi > mid) ? (emax - max_hi) : mid;
    }
    if (nf != 0) {
      u_nf = 1;
    }
    if (!nf && nz && (emax - emin > 450)) {
      u_wide = 1;
    }
    buf[112 + lane] = (double)eu;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const double v = f_c[base + c];
      buf[base + c] = (eu != 0) ? colless2_ldexp_exact(v, -eu) : v;
    }
  }
  const bool any_wide = __any_sync(0xffffffffu, u_wide != 0);
  const bool any_nf = __any_sync(0xffffffffu, u_nf != 0);
  if (f_wide_out != nullptr) {
    *f_wide_out = any_wide;
  }
  if (f_has_nf_out != nullptr) {
    *f_has_nf_out = any_nf;
  }
  __syncwarp();
  return buf;
}

// Warp-cooperative per-velocity-mode (u in 0..19) scan of structured f_c[0..111] for fused B_vol.
// Hot path (all 112 modes in safe band [-200, +200]): sets f_in_band_out = true, u_rem_out = 0,
// *f_same_u_wide_out = false, *f_has_nf_out = false. Non-finite or all-zero f_c: sets u_rem_out = 0
// (and *f_has_nf_out = true when nonfinite). Finite out-of-band f_c: sets u_rem_out to the 20-bit
// bitmask of nonzero velocity modes, leaves each lane u < 20 holding (eu_max_out, eu_min_out), and
// sets *f_same_u_wide_out = true if the full 112-mode exponent span exceeds 330 (within or across u).
__device__ __forceinline__ void
colless2_bvol_scan_f_u(
  int lane, const double *__restrict__ f_c, bool &f_in_band_out, int &eu_max_out, int &eu_min_out,
  uint32_t &u_rem_out, bool *f_same_u_wide_out = nullptr, bool *f_has_nf_out = nullptr,
  int *f_exp_single_out = nullptr
)
{
  int oob = 0;
#pragma unroll
  for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
    if (!colless2_in_safe_band(f_c[s_idx])) {
      oob = 1;
    }
  }
  if (!__any_sync(0xffffffffu, oob)) {
    f_in_band_out = true;
    eu_max_out = -1075;
    eu_min_out = 1024;
    u_rem_out = 0u;
    if (f_same_u_wide_out != nullptr) {
      *f_same_u_wide_out = false;
    }
    if (f_has_nf_out != nullptr) {
      *f_has_nf_out = false;
    }
    if (f_exp_single_out != nullptr) {
      *f_exp_single_out = 0;
    }
    return;
  }
  f_in_band_out = false;
  int nf = 0;
  int nz = 0;
  int emax = -1075;
  int emin = 1024;
  if (lane < 20) {
    const int base = (lane < 8) ? (lane * 8) : (64 + (lane - 8) * 4);
    const int nc = (lane < 8) ? 8 : 4;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
      const double v = f_c[base + c];
      if (!colless2_is_finite(v)) {
        nf = 1;
      } else if (colless2_is_finite_nonzero(v)) {
        nz = 1;
        int ec = 0;
        (void)colless2_norm_split(v, ec);
        if (ec > emax) {
          emax = ec;
        }
        if (ec < emin) {
          emin = ec;
        }
      }
    }
  }
  eu_max_out = emax;
  eu_min_out = emin;
  if (__any_sync(0xffffffffu, nf)) {
    u_rem_out = 0u;
    if (f_same_u_wide_out != nullptr) {
      *f_same_u_wide_out = false;
    }
    if (f_has_nf_out != nullptr) {
      *f_has_nf_out = true;
    }
    if (f_exp_single_out != nullptr) {
      *f_exp_single_out = 0;
    }
    return;
  }
  if (f_has_nf_out != nullptr) {
    *f_has_nf_out = false;
  }
  u_rem_out = __ballot_sync(0xffffffffu, (lane < 20) && (nz != 0));
  if (f_same_u_wide_out != nullptr || f_exp_single_out != nullptr) {
    int e_all_hi = (lane < 20 && nz != 0) ? emax : -2000;
    int e_all_lo = (lane < 20 && nz != 0) ? emin : 2000;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      e_all_hi = max(e_all_hi, __shfl_xor_sync(0xffffffffu, e_all_hi, mask));
      e_all_lo = min(e_all_lo, __shfl_xor_sync(0xffffffffu, e_all_lo, mask));
    }
    if (f_same_u_wide_out != nullptr) {
      *f_same_u_wide_out = (u_rem_out != 0u) && (e_all_hi - e_all_lo > 330);
    }
    if (f_exp_single_out != nullptr) {
      *f_exp_single_out = (u_rem_out != 0u) ? ((e_all_hi + e_all_lo) / 2) : 0;
    }
  }
}

// Peel one exponent band of velocity modes from u_rem for fused B_vol (all 32 lanes participate
// uniformly; lanes 0..19 supply eu_max/eu_min from colless2_bvol_scan_f_u).
//   - If all remaining modes span <= 330 exponents, takes u_rem in one midpoint-centered pass.
//   - Otherwise cuts at the widest/largest > 64-exponent adjacent gap in [e_hi - 200, e_hi]
//     (expanding to [e_hi - 330, e_hi], or largest-gap fallback on unbroken <= 64-spaced chains)
//     so tight cancelling clusters are never split across passes, capping e_hi - f_exp <=
//     (b_in_band ? 550 : 450) so M_B + M_h + M_f <= 780 << 1006 while preserving wide same-u spans.
__attribute__((unused)) __device__ __forceinline__ void
colless2_bvol_peel_f_u(
  int lane, uint32_t u_rem, int eu_max, int eu_min, bool b_in_band, uint32_t &u_pass_out,
  uint32_t &u_next_out, int &f_exp_out
)
{
  const bool in_rem = (lane < 20) && (((u_rem >> lane) & 1u) != 0u);
  int e_hi = in_rem ? eu_max : -2000;
  int e_lo_all = in_rem ? eu_min : 2000;
  int e_lo_umax = in_rem ? eu_max : 2000;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const int ohi = __shfl_xor_sync(0xffffffffu, e_hi, mask);
    const int olo = __shfl_xor_sync(0xffffffffu, e_lo_all, mask);
    const int olu = __shfl_xor_sync(0xffffffffu, e_lo_umax, mask);
    if (ohi > e_hi) {
      e_hi = ohi;
    }
    if (olo < e_lo_all) {
      e_lo_all = olo;
    }
    if (olu < e_lo_umax) {
      e_lo_umax = olu;
    }
  }
  if (e_hi - e_lo_all <= 330) {
    u_pass_out = u_rem;
    u_next_out = 0u;
    f_exp_out = (e_hi + e_lo_all) / 2;
    return;
  }

  // For each active mode u, find the exact next strictly lower eu_max in u_rem across all 32 lanes.
  int next_lo = -2000;
#pragma unroll 1
  for (int v = 0; v < 20; ++v) {
    const int ev = __shfl_sync(0xffffffffu, eu_max, v);
    if (in_rem && (((u_rem >> v) & 1u) != 0u) && ev < eu_max && ev > next_lo) {
      next_lo = ev;
    }
  }
  // Rank candidate cuts in [e_hi - 330, e_hi]: Tier 3 (gap > 64, span <= 200) > Tier 2 (gap > 64,
  // span <= 330) > Tier 1 (largest gap <= 64 fallback in [e_hi - 330, e_hi]), breaking ties by
  // larger gap then wider pass span (exact 24-bit packed key: gap <= 2097 < 2^12, span <= 330 < 2^10).
  int best_key = 0;
  int e_cut = e_hi;
  if (in_rem && next_lo > -2000) {
    const int span = e_hi - eu_max;
    if (span <= 330) {
      const int gap = eu_max - next_lo;
      const int tier = (gap > 64) ? ((span <= 200) ? 3 : 2) : 1;
      best_key = (tier << 22) | (gap << 10) | span;
      e_cut = eu_max;
    }
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const int okey = __shfl_xor_sync(0xffffffffu, best_key, mask);
    const int ocut = __shfl_xor_sync(0xffffffffu, e_cut, mask);
    if (okey > best_key) {
      best_key = okey;
      e_cut = ocut;
    }
  }

  const int max_hi_f = b_in_band ? 550 : 450;
  if ((e_hi - e_lo_umax <= 200) && (best_key < (3 << 22))) {
    u_pass_out = u_rem;
    u_next_out = 0u;
    const int mid = (e_hi + e_lo_all) / 2;
    f_exp_out = (e_hi - max_hi_f > mid) ? (e_hi - max_hi_f) : mid;
    return;
  }

  const bool in_pass = in_rem && (eu_max >= e_cut);
  u_pass_out = __ballot_sync(0xffffffffu, in_pass);
  u_next_out = u_rem & ~u_pass_out;
  int e_min_pass = in_pass ? eu_min : 2000;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const int om = __shfl_xor_sync(0xffffffffu, e_min_pass, mask);
    if (om < e_min_pass) {
      e_min_pass = om;
    }
  }
  const int mid = (e_hi + e_min_pass) / 2;
  f_exp_out = (e_hi - max_hi_f > mid) ? (e_hi - max_hi_f) : mid;
}

// Exponent-safe nodal dH/dv matching stock's
//   (rdx / jv) * (GKYL_VC_P2_DH_LIN * h_lin + (COLLESS2_THREE_SQRT_5_8 * x_q) * h_quad)
// with zero intermediate overflow or underflow for all finite inputs (jv > 0).
__device__ __forceinline__ double
colless2_safe_dh_dv_node(double rdx, double jv, double h_lin, double h_quad, double x_q)
{
  const double c_quad_q = COLLESS2_THREE_SQRT_5_8 * x_q;
  if (!(colless2_is_finite(rdx) && colless2_is_finite_nonzero(jv) && (jv > 0.0) &&
        colless2_is_finite(h_lin) && colless2_is_finite(h_quad))) {
    const double sc = (jv == 1.0) ? rdx : (rdx / jv);
    return sc * colless2_fma(c_quad_q, h_quad, GKYL_VC_P2_DH_LIN * h_lin);
  }
  if (!colless2_is_finite_nonzero(rdx)) {
    return 0.0;
  }
  const bool nz_l = colless2_is_finite_nonzero(h_lin);
  const bool nz_q = colless2_is_finite_nonzero(h_quad);
  if (!nz_l && !nz_q) {
    return 0.0;
  }
  int er, ej = 0;
  const double mr = colless2_norm_split(rdx, er);
  const double mj = (jv == 1.0) ? 1.0 : colless2_norm_split(jv, ej);
  const double sc_m = (jv == 1.0) ? mr : (mr / mj);
  const int sc_e = er - ej;
  int el = 0, eq = 0;
  const double ml = nz_l ? colless2_norm_split(h_lin, el) : 0.0;
  const double mq = nz_q ? colless2_norm_split(h_quad, eq) : 0.0;
  const int emax = (!nz_l) ? eq : ((!nz_q || el >= eq) ? el : eq);
  const int dl = el - emax;
  const int dq = eq - emax;
  const double hl_s = (nz_l && dl >= -100) ? (ml * __hiloint2double((1023 + dl) << 20, 0)) : 0.0;
  const double hq_s = (nz_q && dq >= -100) ? (mq * __hiloint2double((1023 + dq) << 20, 0)) : 0.0;
  const double dH_s = colless2_fma(c_quad_q, hq_s, GKYL_VC_P2_DH_LIN * hl_s);
  return colless2_ldexp_exact(sc_m * dH_s, sc_e + emax);
}

// Exponent-safe velocity-face CFL rate (2.5 * dv1 * amax) / jmin.
// Fast path covers all E=200/E_modal=205/M=32 accepted faces (dv1, jmin in [-200, +200], amax in
// [-614, +614] => num in [2^-813, 2^817], num / jmin in [2^-1014, 2^1018], zero overflow/underflow).
__device__ __forceinline__ double
colless2_safe_cfl(double dv1, double amax, double jmin)
{
  const unsigned hi_a = ((unsigned)__double2hiint(amax)) & 0x7fffffffu;
  const unsigned lo_a = (unsigned)__double2loint(amax);
  const unsigned exp_a = hi_a & 0x7ff00000u;
  const bool amax_ok = ((hi_a | lo_a) == 0u) || ((exp_a - 0x19900000u) <= 0x4cc00000u);
  if (colless2_in_safe_band_nz(dv1) && (jmin > 0.0) && colless2_in_safe_band_nz(jmin) && amax_ok) {
    const double num = (2.5 * dv1) * amax;
    return (jmin == 1.0) ? num : (num / jmin);
  }
  if (colless2_is_finite_nonzero(dv1) && colless2_is_finite_nonzero(amax) && (jmin > 0.0) &&
      colless2_is_finite_nonzero(jmin)) {
    int ed, ea, ej = 0;
    const double md = colless2_norm_split(dv1, ed);
    const double ma = colless2_norm_split(amax, ea);
    const double mj = (jmin == 1.0) ? 1.0 : colless2_norm_split(jmin, ej);
    const double q = (jmin == 1.0) ? ((2.5 * md) * ma) : (((2.5 * md) * ma) / mj);
    return colless2_ldexp_exact(q, ed + ea - ej);
  }
  if (colless2_is_finite(dv1) && ((hi_a | lo_a) == 0u) && (jmin > 0.0) &&
      colless2_is_finite(jmin)) {
    return 0.0;
  }
  const double num = (2.5 * dv1) * amax;
  return (jmin == 1.0) ? num : (num / jmin);
}

// Stock-order Lorentz acceleration E + (bp*vp - bn*vn) with power-of-2 overflow-cancellation guard.
// Sums opposing magnetic terms first (matching stock B_ho_alpha_quad + E_ho_alpha_quad) and falls
// back to exact power-of-2 0.25/4.0 rescaling only when finite inputs spuriously overflow.
__device__ __forceinline__ double
colless2_lorentz_alpha_cold(double E, double bp, double vp, double bn, double vn, double a_raw)
{
  if (colless2_is_finite(E) && colless2_is_finite(bp) && colless2_is_finite(vp) &&
      colless2_is_finite(bn) && colless2_is_finite(vn)) {
    const double bs = colless2_fma(0.25 * bp, vp, -(0.25 * bn) * vn);
    return 4.0 * ((0.25 * E) + bs);
  }
  return a_raw;
}

__device__ __forceinline__ double
colless2_lorentz_alpha(double E, double bp, double vp, double bn, double vn)
{
  const double b_sum = colless2_fma(bp, vp, -bn * vn);
  const double a = E + b_sum;
  if (!colless2_is_finite(a)) {
    return colless2_lorentz_alpha_cold(E, bp, vp, bn, vn, a);
  }
  return a;
}

// Phase mode index (0..111, or -1 if absent) for 3D vel mode u (0..19) and 2D conf mode c (0..7).
__device__ static const int8_t c_phase_idx[20][8] = {
  {0, 1, 2, 6, 16, 17, 31, 32},        {3, 7, 8, 21, 33, 34, 56, 57},
  {4, 9, 10, 22, 37, 38, 59, 60},      {5, 12, 13, 25, 43, 44, 68, 69},
  {11, 23, 24, 51, 61, 62, 87, 88},    {14, 26, 27, 52, 70, 71, 91, 92},
  {15, 28, 29, 53, 74, 75, 94, 95},    {18, 35, 36, 58, -1, -1, -1, -1},
  {19, 40, 41, 65, -1, -1, -1, -1},    {20, 47, 48, 80, -1, -1, -1, -1},
  {30, 54, 55, 86, 96, 97, 107, 108},  {39, 63, 64, 89, -1, -1, -1, -1},
  {42, 66, 67, 90, -1, -1, -1, -1},    {45, 72, 73, 93, -1, -1, -1, -1},
  {46, 77, 78, 100, -1, -1, -1, -1},   {49, 81, 82, 103, -1, -1, -1, -1},
  {50, 83, 84, 104, -1, -1, -1, -1},   {76, 98, 99, 109, -1, -1, -1, -1},
  {79, 101, 102, 110, -1, -1, -1, -1}, {85, 105, 106, 111, -1, -1, -1, -1}
};

// Inverse map: flat phase mode m (0..111) -> u*8 + c.
__device__ static const uint8_t c_m_to_uc[112] = {
  0,   1,   2,   8,   16,  24,  3,   9,   10,  17,  18,  32,  25,  26, 40,  48,  4,   5,   56,
  64,  72,  11,  19,  33,  34,  27,  41,  42,  49,  50,  80,  6,   7,  12,  13,  57,  58,  20,
  21,  88,  65,  66,  96,  28,  29,  104, 112, 73,  74,  120, 128, 35, 43,  51,  81,  82,  14,
  15,  59,  22,  23,  36,  37,  89,  90,  67,  97,  98,  30,  31,  44, 45,  105, 106, 52,  53,
  136, 113, 114, 144, 75,  121, 122, 129, 130, 152, 83,  38,  39,  91, 99,  46,  47,  107, 54,
  55,  84,  85,  137, 138, 115, 145, 146, 123, 131, 153, 154, 86,  87, 139, 147, 155
};

// 3D serendipity p2 velocity polynomial degrees (pvx, pvy, pvz) for u = 0..19.
__device__ static const uint8_t c_u_deg[20][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                                  {1, 1, 0}, {1, 0, 1}, {0, 1, 1}, {2, 0, 0},
                                                  {0, 2, 0}, {0, 0, 2}, {1, 1, 1}, {2, 1, 0},
                                                  {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {1, 0, 2},
                                                  {0, 1, 2}, {2, 1, 1}, {1, 2, 1}, {1, 1, 2}};

// Inverse 3D velocity degree map: (pvx, pvy, pvz) -> u (0..19) or -1.
__device__ static const int8_t c_deg_to_u[3][3][3] = {
  {{0, 3, 9}, {2, 6, 16}, {8, 14, -1}},
  {{1, 5, 15}, {4, 10, 19}, {12, 18, -1}},
  {{7, 13, -1}, {11, 17, -1}, {-1, -1, -1}}
};

// Velocity surface decomposition: for vel dir d (0..2), transverse 2D mode b (0..7),
// normal degree pd (0..2) -> 3D vel mode u (0..19) or -1.
__device__ static const int8_t c_u_for_db[3][8][3] = {
  {{0, 1, 7},
   {2, 4, 11},
   {3, 5, 13},
   {6, 10, 17},
   {8, 12, -1},
   {9, 15, -1},
   {14, 18, -1},
   {16, 19, -1}},
  {{0, 2, 8},
   {1, 4, 12},
   {3, 6, 14},
   {5, 10, 18},
   {7, 11, -1},
   {9, 16, -1},
   {13, 17, -1},
   {15, 19, -1}},
  {{0, 3, 9},
   {1, 5, 15},
   {2, 6, 16},
   {4, 10, 19},
   {7, 13, -1},
   {8, 14, -1},
   {11, 17, -1},
   {12, 18, -1}}
};

// Transverse 2D velocity surface mode b (0..7) for each vel dir d (0..2) and 3D mode u (0..19).
__device__ static const uint8_t c_u_to_b[3][20] = {
  {0, 0, 1, 2, 1, 2, 3, 0, 4, 5, 3, 1, 4, 2, 6, 5, 7, 3, 6, 7},
  {0, 1, 0, 2, 1, 3, 2, 4, 0, 5, 3, 4, 1, 6, 2, 7, 5, 6, 3, 7},
  {0, 1, 2, 0, 3, 1, 2, 4, 5, 0, 3, 6, 7, 4, 5, 1, 2, 6, 7, 3}
};

// Exact diagonal scaling between orthonormal surface projection and Gkeyll's Cw/Vw modal
// vel_flux_surf convention (s1d = {sqrt(2), 5/sqrt(6), -10*sqrt(10)/13}).
__device__ static const double c_s_diag[8] = {
  2.0,
  2.8867513459481291,
  2.8867513459481291,
  4.1666666666666670,
  -3.4401045807689079,
  -3.4401045807689079,
  -4.9653632643684844,
  -4.9653632643684844
};

__device__ static const double c_s_diag_inv[8] = {
  0.5,
  0.34641016151377541,
  0.34641016151377541,
  0.24,
  -0.29068883707497262,
  -0.29068883707497262,
  -0.20139513400278564,
  -0.20139513400278564
};

// Surface modal layout (identical across v0, v1, v2): k (0..47) -> (conf a, vel b).
__device__ static const uint8_t c_ka[48] = {0, 1, 2, 0, 0, 3, 1, 2, 1, 2, 0, 4, 5, 0, 0, 3,
                                            3, 1, 2, 6, 7, 4, 5, 1, 2, 4, 5, 0, 1, 2, 0, 3,
                                            6, 7, 3, 6, 7, 4, 5, 1, 2, 3, 1, 2, 6, 7, 3, 3};

__device__ static const uint8_t c_kb[48] = {0, 0, 0, 1, 2, 0, 1, 1, 2, 2, 3, 0, 0, 4, 5, 1,
                                            2, 3, 3, 0, 0, 1, 1, 4, 4, 2, 2, 6, 5, 5, 7, 3,
                                            1, 1, 4, 2, 2, 3, 3, 6, 6, 5, 7, 7, 3, 3, 6, 7};

struct colless2_geom {
  int shape[5];
  int lower_v[2];
  long f_base;
  long f_stride[5];
  long rhs_base;
  long rhs_stride[5];
  long vf_base;
  long vf_stride[5];
  long conf_base;
  long conf_stride[2];
  long vel_base;
  long vel_stride[3];
  long hamil_base;
  long hamil_stride[3];
  double dxv[5];
  double rdx[5];
  double vol_fact_v;
  double grid_lower_v[2];
  double skip_thresh;
  int zero_flux_flags[10];
  int has_E;
  int has_B;
  int overwrite_rhs;
  int overwrite_cflrate;
  int n_vblocks;
};

struct colless2_eb_smem {
  double E[3][16];
  double B[3][16];
  int E_exp[3];
  int B_exp[3];
  int b_zero;
};

struct colless2_vf_warp_smem {
  double F_c[20][8];
  double Gl[8][16];
  double Gr[8][16];
  double dv_m[3][4];
  double cfl_tot;
  double fl_mode0;
  double half_jac;
};

struct colless2_hdg_warp_smem {
  double F_c[20][8];
  double Out_u[20][8];
  // Buffer reused across volume (F_nod[20][16]), conf surf (F_nb[112] + fUpwind[2][3][20]),
  // and vel surf (M_l[8][8] + M_r[8][8]).
  double tmp[320];
  // Per-cell velocity scalars stored in SMEM to avoid register spills across architectures.
  double mv_d[3];
  double mv_01[3];
  double mv_12[3];
  double jv_inv[3];
  double jv[3];
  int f_exp_u[20];
};

static struct colless2_geom
colless2_build_geom(const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp)
{
  struct colless2_geom geo = {};
  const struct gkyl_range *pr = inp->phase_range;
  const struct gkyl_range *rr = inp->rhs_range ? inp->rhs_range : pr;
  const struct gkyl_range *vfr = inp->vel_flux_range ? inp->vel_flux_range : pr;

  for (int d = 0; d < 5; ++d) {
    geo.shape[d] = pr->upper[d] - pr->lower[d] + 1;
    geo.f_stride[d] = pr->ac[d + 1];
    geo.rhs_stride[d] = rr->ac[d + 1];
    geo.vf_stride[d] = vfr->ac[d + 1];
    geo.dxv[d] = inp->phase_grid->dx[d];
    geo.rdx[d] = 2.0 / geo.dxv[d];
  }
  geo.vol_fact_v = 0.125 * geo.dxv[2] * geo.dxv[3] * geo.dxv[4];
  geo.lower_v[0] = pr->lower[2];
  geo.lower_v[1] = pr->lower[3];
  geo.grid_lower_v[0] = inp->phase_grid->lower[2];
  geo.grid_lower_v[1] = inp->phase_grid->lower[3];

  geo.f_base = gkyl_range_idx(pr, pr->lower);
  geo.rhs_base = gkyl_range_idx(rr, rr->lower);
  geo.vf_base = gkyl_range_idx(vfr, vfr->lower);

  int conf_lo[2] = {pr->lower[0], pr->lower[1]};
  geo.conf_base = gkyl_range_idx(inp->conf_range, conf_lo);
  geo.conf_stride[0] = inp->conf_range->ac[1];
  geo.conf_stride[1] = inp->conf_range->ac[2];

  int vel_lo[3] = {pr->lower[2], pr->lower[3], pr->lower[4]};
  geo.vel_base = gkyl_range_idx(inp->vel_range, vel_lo);
  geo.vel_stride[0] = inp->vel_range->ac[1];
  geo.vel_stride[1] = inp->vel_range->ac[2];
  geo.vel_stride[2] = inp->vel_range->ac[3];

  geo.hamil_base = gkyl_range_idx(inp->hamil_range, vel_lo);
  geo.hamil_stride[0] = inp->hamil_range->ac[1];
  geo.hamil_stride[1] = inp->hamil_range->ac[2];
  geo.hamil_stride[2] = inp->hamil_range->ac[3];

  // Match dg_vlasov.c / dg_vlasov_vel_flux_surf.c threshold scaling bit-for-bit under both
  // FAST (-ffast-math) and USE_STRICT_FP=1 builds by using runtime pdim (inp->phase_range->ndim).
  if (inp->skip_cell_thresh > 0.0) {
    int pdim = inp->phase_range->ndim;
    geo.skip_thresh = inp->skip_cell_thresh * pow(sqrt(2.0), pdim);
  } else {
    geo.skip_thresh = -1.0;
  }

  for (int i = 0; i < 10; ++i) {
    geo.zero_flux_flags[i] = inp->zero_flux_flags[i];
  }
  geo.has_E = inp->has_E ? 1 : 0;
  geo.has_B = inp->has_B ? 1 : 0;
  geo.overwrite_rhs = inp->overwrite_rhs ? 1 : 0;
  geo.overwrite_cflrate = inp->overwrite_cflrate ? 1 : 0;

  long nv = (long)geo.shape[2] * geo.shape[3] * geo.shape[4];
  long n_vblk = (nv + COLLESS2_WARPS_PER_BLOCK - 1) / COLLESS2_WARPS_PER_BLOCK;
  assert(n_vblk > 0 && n_vblk <= INT_MAX);
  geo.n_vblocks = (int)n_vblk;
  return geo;
}

// 1D 3-mode Legendre evaluation folded into 2D 8-mode serendipity p2 evaluation at the 4x4
// Gauss-Legendre nodes (idx = q0*4 + q1).
// Folds C0 into pass 1 of r0 (exact Cm_2x constants, <= 0.746) and pre-scales r1/r2 by exact
// power-of-2 0.5 in pass 1 with 2.0*P1 / 2.0*P2 in pass 2 so no single mode v[0..7] that stays
// finite in stock Cm_2x ever spuriously overflows in pass 1.
__device__ __forceinline__ void
colless2_eval2d_8to16(const double v[8], double *out16)
{
  constexpr double c0_p1_0 = 0.745765921961681566; // sqrt(3)/2 * |x0|
  constexpr double c0_p1_1 = 0.294432220549629975; // sqrt(3)/2 * |x1|
  constexpr double c0_p2_0 = 0.684609800417808834; // sqrt(5)/2 * (1.5*x0^2 - 0.5)
  constexpr double c0_p2_1 = -0.365171517917838917; // sqrt(5)/2 * (1.5*x1^2 - 0.5)
  constexpr double h_c0 = 0.5 * COLLESS2_C0;
  constexpr double h_p1_0 = 0.5 * COLLESS2_P1_0;
  constexpr double h_p1_1 = 0.5 * COLLESS2_P1_1;
  constexpr double h_p2_0 = 0.5 * COLLESS2_P2_0;
  constexpr double h_p2_1 = 0.5 * COLLESS2_P2_1;
  constexpr double d_p1_0 = 2.0 * COLLESS2_P1_0;
  constexpr double d_p1_1 = 2.0 * COLLESS2_P1_1;
  constexpr double d_p2_0 = 2.0 * COLLESS2_P2_0;
  constexpr double d_p2_1 = 2.0 * COLLESS2_P2_1;

  double r0[4], r1[4], r2[4];
  {
    const double h0 = 0.5 * v[0];
    const double e0 = colless2_fma(c0_p2_0, v[5], h0);
    const double o0 = c0_p1_0 * v[2];
    r0[0] = e0 - o0;
    r0[3] = e0 + o0;
    const double e1 = colless2_fma(c0_p2_1, v[5], h0);
    const double o1 = c0_p1_1 * v[2];
    r0[1] = e1 - o1;
    r0[2] = e1 + o1;
  }
  {
    const double c0a1 = h_c0 * v[1];
    const double e0 = colless2_fma(h_p2_0, v[7], c0a1);
    const double o0 = h_p1_0 * v[3];
    r1[0] = e0 - o0;
    r1[3] = e0 + o0;
    const double e1 = colless2_fma(h_p2_1, v[7], c0a1);
    const double o1 = h_p1_1 * v[3];
    r1[1] = e1 - o1;
    r1[2] = e1 + o1;
  }
  {
    const double c0v4 = h_c0 * v[4];
    const double o0 = h_p1_0 * v[6];
    const double o1 = h_p1_1 * v[6];
    r2[0] = c0v4 - o0;
    r2[3] = c0v4 + o0;
    r2[1] = c0v4 - o1;
    r2[2] = c0v4 + o1;
  }

#pragma unroll
  for (int q1 = 0; q1 < 4; ++q1) {
    const double e0 = colless2_fma(d_p2_0, r2[q1], r0[q1]);
    const double o0 = d_p1_0 * r1[q1];
    out16[0 * 4 + q1] = e0 - o0;
    out16[3 * 4 + q1] = e0 + o0;
    const double e1 = colless2_fma(d_p2_1, r2[q1], r0[q1]);
    const double o1 = d_p1_1 * r1[q1];
    out16[1 * 4 + q1] = e1 - o1;
    out16[2 * 4 + q1] = e1 + o1;
  }
}

// Exponent-separated 2D 8-mode serendipity evaluation at the 4x4 GL4 nodes.
// Fast path (all 8 modes in colless2_in_modal_safe_band [-205, +205] or any mode non-finite):
// sets e_out = 0 and evaluates raw v[0..7] directly (preserving IEEE NaN/Inf). Cold path scales
// finite out-of-band modes by 2^(-e_out) (e_out = max(emax - 450, (emax + emin) / 2)) so sums
// exceeding DBL_MAX or subnormals never overflow/underflow before multiplying by small/large f.
__device__ __forceinline__ void
colless2_eval2d_8to16_split(const double v[8], double *out16, int &e_out)
{
  bool all_in_band = true;
  bool all_finite = true;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    all_in_band = all_in_band && colless2_in_modal_safe_band(v[c]);
    all_finite = all_finite && colless2_is_finite(v[c]);
  }
  if (all_in_band || !all_finite) {
    e_out = 0;
    colless2_eval2d_8to16(v, out16);
    return;
  }
  int emax = -1075;
  int emin = 1024;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    if (colless2_is_finite_nonzero(v[c])) {
      int ec = 0;
      (void)colless2_norm_split(v[c], ec);
      if (ec > emax) {
        emax = ec;
      }
      if (ec < emin) {
        emin = ec;
      }
    }
  }
  const int mid = (emax + emin) / 2;
  const int es = (emax - 450 > mid) ? (emax - 450) : mid;
  double vs[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    vs[c] = colless2_ldexp_exact(v[c], -es);
  }
  colless2_eval2d_8to16(vs, out16);
  e_out = es;
}

// Exponent-safe 2D 8-mode serendipity evaluation at the 4x4 GL4 nodes returning FP64 values.
__device__ __forceinline__ void
colless2_eval2d_8to16_safe(const double v[8], double *out16)
{
  int es = 0;
  colless2_eval2d_8to16_split(v, out16, es);
  if (es != 0) {
#pragma unroll 1
    for (int q = 0; q < 16; ++q) {
      out16[q] = colless2_ldexp_exact(out16[q], es);
    }
  }
}

// Warp-shuffle 2D 16->8 Gauss-Legendre weighted projection inside each 16-lane half-warp.
// Lane q = (lane & 15) = q0*4 + q1 supplies nodal value v at (q0, q1).
// Returns modal coefficient c = colless2_deg_to_c(q0, q1) on the 8 valid lanes (q0<3 && q1<3 && !(2,2)).
__device__ __forceinline__ double
colless2_warp_proj16_to_8(double v, int lane)
{
  const int q = lane & 15;
  const int q0 = q >> 2;
  const int q1 = q & 3;

  // Step 1: 1D projection along q1 (4 lanes: 0,1,2,3 -> modes py=0,1,2 at q1=0,1,2).
  double v_sw1 = __shfl_xor_sync(0xffffffffu, v, 3);
  double s1 = v + v_sw1;
  double d1 = (q1 < 2) ? (v_sw1 - v) : (v - v_sw1);
  double s1_o = __shfl_xor_sync(0xffffffffu, s1, 1);
  double d1_o = __shfl_xor_sync(0xffffffffu, d1, 1);
  double r_py = 0.0;
  if (q1 == 0) {
    r_py = colless2_fma(COLLESS2_W0_0, s1, COLLESS2_W0_1 * s1_o);
  } else if (q1 == 1) {
    r_py = colless2_fma(COLLESS2_W1_0, d1_o, COLLESS2_W1_1 * d1);
  } else if (q1 == 2) {
    r_py = COLLESS2_W2_0 * (s1_o - s1);
  }

  // Step 2: 1D projection along q0 (stride-4 lanes -> modes px=0,1,2 at q0=0,1,2).
  double r_sw0 = __shfl_xor_sync(0xffffffffu, r_py, 12);
  double s0 = r_py + r_sw0;
  double d0 = (q0 < 2) ? (r_sw0 - r_py) : (r_py - r_sw0);
  double s0_o = __shfl_xor_sync(0xffffffffu, s0, 4);
  double d0_o = __shfl_xor_sync(0xffffffffu, d0, 4);
  double out = 0.0;
  if (q0 == 0) {
    out = colless2_fma(COLLESS2_W0_0, s0, COLLESS2_W0_1 * s0_o);
  } else if (q0 == 1) {
    out = colless2_fma(COLLESS2_W1_0, d0_o, COLLESS2_W1_1 * d0);
  } else if (q0 == 2) {
    out = COLLESS2_W2_0 * (s0_o - s0);
  }
  return out;
}

// Block-cooperative load & 4x4 conf-nodal evaluation of E[3][16], B[3][16], and exact b_zero.
// When split_exp is true (split hyper_dg volume), keeps out-of-band nodal E/B normalized with
// common power-of-2 exponents in E_exp[3]/B_exp[3] (0 on hot in-band path); when false (split
// vel_flux_surf), shifts nodal E/B back into FP64. Caller executes __syncthreads() afterward.
__device__ __forceinline__ void
colless2_load_eb_block(
  int lane, const struct colless2_geom &geo, const double *__restrict__ qmem_cell,
  struct colless2_eb_smem &s_eb, bool split_exp = false
)
{
  // Exact IEEE-754 bitwise-zero gate on all 24 B modes (qmem[24..47]):
  // +/-0.0 -> 0; any finite nonzero, subnormal, Inf, or NaN -> 1 (safe under --use_fast_math).
  int b_nz = 0;
  if (geo.has_B && qmem_cell != nullptr && lane < 24) {
    b_nz = ((__double_as_longlong(qmem_cell[24 + lane]) & 0x7fffffffffffffffLL) != 0LL) ? 1 : 0;
  }
  int any_b = __any_sync(0xffffffffu, b_nz);
  if (lane == 0) {
    s_eb.b_zero = any_b ? 0 : 1;
  }

  // Lanes 0..2 evaluate E[0..2]; lanes 3..5 evaluate B[0..2].
  if (lane < 6) {
    int is_b = (lane >= 3) ? 1 : 0;
    int comp = is_b ? (lane - 3) : lane;
    double *dst = is_b ? s_eb.B[comp] : s_eb.E[comp];
    int *exp_dst = is_b ? &s_eb.B_exp[comp] : &s_eb.E_exp[comp];
    bool active = (qmem_cell != nullptr) && (is_b ? (any_b != 0) : (geo.has_E != 0));
    if (active) {
      double m[8];
      const double *src = qmem_cell + lane * 8;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        m[c] = src[c];
      }
      if (split_exp) {
        int es = 0;
        colless2_eval2d_8to16_split(m, dst, es);
        *exp_dst = es;
      } else {
        colless2_eval2d_8to16_safe(m, dst);
      }
    } else {
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        dst[q] = 0.0;
      }
      if (split_exp) {
        *exp_dst = 0;
      }
    }
  }
}

// Coalesced warp load of f[0..111] into unpacked SMEM F[20][8] (with absent slots zeroed).
__device__ __forceinline__ void
colless2_load_f_unpacked(int lane, const double *__restrict__ f_cell, double F[20][8])
{
  double *flat = &F[0][0];
#pragma unroll
  for (int i = lane; i < 160; i += COLLESS2_WARP_SIZE) {
    flat[i] = 0.0;
  }
  __syncwarp();
#pragma unroll
  for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
    flat[colless2_ldg(&c_m_to_uc[m])] = f_cell[m];
  }
  __syncwarp();
}

// Exact (x, y)-tiled bijection [0, Nx * Ny) -> (ix, iy) for L2 streaming neighbor locality
// with zero dummy padding CTAs (every launched CTA is valid and enters all barriers).
__device__ __forceinline__ void
colless2_decode_tiled_conf(int c_lin, const struct colless2_geom &geo, int &ix, int &iy)
{
  const int nx = geo.shape[0];
  const int ny = geo.shape[1];
  const int row_strip = COLLESS2_CONF_TILE * nx;
  const int ty = c_lin / row_strip;
  const int rem_strip = c_lin - ty * row_strip;
  const int y0 = ty * COLLESS2_CONF_TILE;
  const int tile_h = (ny - y0 < COLLESS2_CONF_TILE) ? (ny - y0) : COLLESS2_CONF_TILE;
  const int tile_area = COLLESS2_CONF_TILE * tile_h;
  const int tx = rem_strip / tile_area;
  const int rem_tile = rem_strip - tx * tile_area;
  const int x0 = tx * COLLESS2_CONF_TILE;
  const int tile_w = (nx - x0 < COLLESS2_CONF_TILE) ? (nx - x0) : COLLESS2_CONF_TILE;
  const int ly = rem_tile / tile_w;
  const int lx = rem_tile - ly * tile_w;
  ix = x0 + lx;
  iy = y0 + ly;
}

// ============================================================================
// Direct non-RDC 2x3v p2 velocity surface flux kernel
// ============================================================================
__global__ void
__launch_bounds__(COLLESS2_THREADS, COLLESS2_VF_MIN_CTAS) colless2_vel_flux_surf_ker(
  const struct colless2_geom geo, const double *__restrict__ hamil, int hamil_nc,
  const double *__restrict__ qmem, int qmem_nc, const double *__restrict__ jvs, int jvs_nc,
  const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
  double *__restrict__ vel_flux_surf, int vf_nc
)
{
  __shared__ struct colless2_eb_smem s_eb;
  __shared__ struct colless2_vf_warp_smem s_warp[COLLESS2_WARPS_PER_BLOCK];

#if defined(__CUDA_ARCH__)
  constexpr int smem_per_cta = ((int)(sizeof(s_eb) + sizeof(s_warp)) + 1024 + 127) / 128 * 128;
  static_assert(
    COLLESS2_VF_MIN_CTAS * smem_per_cta <= COLLESS2_SMEM_PER_SM,
    "colless2_vel_flux_surf_ker: MIN_CTAS exceeds SM shared memory"
  );
#endif

  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  const int lane = threadIdx.x & 31;

  const int c_lin = blockIdx.x / geo.n_vblocks;
  const int v_blk = blockIdx.x - c_lin * geo.n_vblocks;
  const int ix = c_lin / geo.shape[1];
  const int iy = c_lin - ix * geo.shape[1];

  const long cidx = geo.conf_base + ix * geo.conf_stride[0] + iy * geo.conf_stride[1];
  if (warp_id == 0) {
    const double *qmem_cell = qmem ? (qmem + cidx * qmem_nc) : nullptr;
    colless2_load_eb_block(lane, geo, qmem_cell, s_eb);
  }
  __syncthreads();

  const long nv = (long)geo.shape[2] * geo.shape[3] * geo.shape[4];
  const long v_lin = (long)v_blk * COLLESS2_WARPS_PER_BLOCK + warp_id;
  if (v_lin >= nv) {
    return;
  }

  const int nvz = geo.shape[4];
  const int nvy_nvz = geo.shape[3] * nvz;
  const int ivx = (int)(v_lin / nvy_nvz);
  const int rem = (int)(v_lin - (long)ivx * nvy_nvz);
  const int ivy = rem / nvz;
  const int ivz = rem - ivy * nvz;

  const long vidx_c =
    geo.vel_base + ivx * geo.vel_stride[0] + ivy * geo.vel_stride[1] + ivz * geo.vel_stride[2];
  struct colless2_vf_warp_smem &sw = s_warp[warp_id];

  if (!s_eb.b_zero && lane < 12) {
    const long hidx = geo.hamil_base + ivx * geo.hamil_stride[0] + ivy * geo.hamil_stride[1] +
                      ivz * geo.hamil_stride[2];
    int m = lane >> 2;
    int q = lane & 3;
    const double *jvs_c = jvs + vidx_c * jvs_nc;
    const double *hamil_c = hamil + hidx * hamil_nc;
    const double rdx_m = geo.rdx[2 + m];
    const double jv_m = jvs_c[4 * m];
    const double h1_m = hamil_c[1 + m];
    const double h7_m = hamil_c[7 + m];
    const double x_q = colless2_gl4_x(q);
    bool ok_m = colless2_in_safe_band_nz(rdx_m) && (jv_m > 0.0) && colless2_in_safe_band_nz(jv_m) &&
                colless2_in_safe_band(h1_m) && colless2_in_safe_band(h7_m);
    double sc = 0.0;
    if (ok_m) {
      sc = (jv_m == 1.0) ? rdx_m : (rdx_m / jv_m);
      ok_m = colless2_in_safe_band_nz(sc);
    }
    sw.dv_m[m][q] =
      ok_m ?
        colless2_fma(COLLESS2_THREE_SQRT_5_8 * x_q, sc * h7_m, COLLESS2_SQRT_3_8 * (sc * h1_m)) :
        colless2_safe_dh_dv_node(rdx_m, jv_m, h1_m, h7_m, x_q);
  }
  const long pidx_c = geo.f_base + ix * geo.f_stride[0] + iy * geo.f_stride[1] +
                      ivx * geo.f_stride[2] + ivy * geo.f_stride[3] + ivz * geo.f_stride[4];
  const long vf_idx = geo.vf_base + ix * geo.vf_stride[0] + iy * geo.vf_stride[1] +
                      ivx * geo.vf_stride[2] + ivy * geo.vf_stride[3] + ivz * geo.vf_stride[4];
  colless2_load_f_unpacked(lane, fin + pidx_c * fin_nc, sw.F_c);
  if (lane == 0) {
    sw.cfl_tot = 0.0;
  }
  __syncwarp();

#pragma unroll 1
  for (int dir = 0; dir < 3; ++dir) {
    int iv_d = (dir == 0) ? ivx : ((dir == 1) ? ivy : ivz);
    if (iv_d == 0) {
      continue;
    }

    // Step 1: Coalesced load of f_l[0..111] into Gl[0..7][0..15] (128 doubles available).
    {
      const double *f_l_ptr = fin + (pidx_c - geo.f_stride[2 + dir]) * fin_nc;
      double *fl_flat = &sw.Gl[0][0];
#pragma unroll
      for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
        fl_flat[m] = f_l_ptr[m];
      }
      if (lane == 0) {
        int t0 = (dir == 0) ? 1 : 0;
        int t1 = (dir == 2) ? 1 : 2;
        const double *jvs_c = jvs + vidx_c * jvs_nc;
        sw.half_jac = 0.5 * jvs_c[4 * t0] * jvs_c[4 * t1];
      }
      __syncwarp();
      if (lane == 0) {
        sw.fl_mode0 = fl_flat[0];
      }
    }

    // Step 2: Evaluate Fl_cb[8][8] -> Gr[c][0..7] and Fr_cb[8][8] -> Gr[c][8..15] across 32 lanes.
    {
      const double *fl_flat = &sw.Gl[0][0];
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        int k = lane + step * 32;
        int c = k >> 3;
        int b = k & 7;
        int u0 = colless2_ldg(&c_u_for_db[dir][b][0]);
        int u1 = colless2_ldg(&c_u_for_db[dir][b][1]);
        int u2 = colless2_ldg(&c_u_for_db[dir][b][2]);

        double vl = 0.0, vr = 0.0;
        if (u0 >= 0) {
          int m0 = colless2_ldg(&c_phase_idx[u0][c]);
          if (m0 >= 0) {
            vl = COLLESS2_C0 * fl_flat[m0];
            vr = COLLESS2_C0 * sw.F_c[u0][c];
          }
        }
        if (u1 >= 0) {
          int m1 = colless2_ldg(&c_phase_idx[u1][c]);
          if (m1 >= 0) {
            vl = colless2_fma(COLLESS2_C1, fl_flat[m1], vl);
            vr = colless2_fma(-COLLESS2_C1, sw.F_c[u1][c], vr);
          }
        }
        if (u2 >= 0) {
          int m2 = colless2_ldg(&c_phase_idx[u2][c]);
          if (m2 >= 0) {
            vl = colless2_fma(COLLESS2_C2, fl_flat[m2], vl);
            vr = colless2_fma(COLLESS2_C2, sw.F_c[u2][c], vr);
          }
        }
        sw.Gr[c][b] = vl;
        sw.Gr[c][8 + b] = vr;
      }
    }
    __syncwarp();

    // Step 3: 1D-1D transform b (0..7) -> j (0..15) across all 32 lanes:
    // lanes 0..15 transform Fl -> Gl[c][0..15], lanes 16..31 transform Fr -> Gr[c][0..15].
    {
      int side = lane >> 4;
      int sub = lane & 15;
      int c = sub >> 1;
      int half = sub & 1; // 0: j0 in {0, 3}, 1: j0 in {1, 2}
      const double *src_b = &sw.Gr[c][side * 8];
      double v0 = src_b[0], v1 = src_b[1], v2 = src_b[2], v3 = src_b[3];
      double v4 = src_b[4], v5 = src_b[5], v6 = src_b[6], v7 = src_b[7];
      __syncwarp(); // Safe to overwrite Gr after all lanes read Gr into registers.

      const double p1_h = half ? COLLESS2_P1_1 : COLLESS2_P1_0;
      const double p2_h = half ? COLLESS2_P2_1 : COLLESS2_P2_0;
      const int j0_lo = half ? 1 : 0;
      const int j0_hi = half ? 2 : 3;
      double *dst_row = side ? sw.Gr[c] : sw.Gl[c];

      // Process j1 = 0..3 one node at a time to keep live registers minimal.
#pragma unroll 1
      for (int j1 = 0; j1 < 4; ++j1) {
        bool inner = (j1 == 1 || j1 == 2);
        double p1s = ((j1 >= 2) ? 1.0 : -1.0) * (inner ? COLLESS2_P1_1 : COLLESS2_P1_0);
        double p2_1 = inner ? COLLESS2_P2_1 : COLLESS2_P2_0;

        double r0 = colless2_fma(p1s, v2, colless2_fma(p2_1, v5, COLLESS2_C0 * v0));
        double r1 = colless2_fma(p1s, v3, colless2_fma(p2_1, v7, COLLESS2_C0 * v1));
        double r2 = colless2_fma(p1s, v6, COLLESS2_C0 * v4);
        double e = colless2_fma(p2_h, r2, COLLESS2_C0 * r0);
        double o = p1_h * r1;
        dst_row[j0_lo * 4 + j1] = e - o;
        dst_row[j0_hi * 4 + j1] = e + o;
      }
    }
    __syncwarp();

    // Step 4: Fused conf_eval (c -> i) + alpha + Lax flux + proj_i (i -> a) in registers!
    // Lane mapping: j = lane & 15, i_half = lane >> 4 (0: i0 in {0, 3}, 1: i0 in {1, 2}).
    const int j = lane & 15;
    const int i_half = lane >> 4;
    const int j0 = j >> 2;
    const int j1 = j & 3;
    double alpha_max_lane = 0.0;

    {
      const int i0_lo = i_half ? 1 : 0;
      const int i0_hi = i_half ? 2 : 3;
      const int t0 = (dir == 0) ? 1 : 0;
      const int t1 = (dir == 2) ? 1 : 2;
      const int b_pos = (dir == 0) ? 2 : ((dir == 1) ? 0 : 1);
      const int b_neg = (dir == 0) ? 1 : ((dir == 1) ? 2 : 0);
      const int b_zero = s_eb.b_zero;
      const double dv_pos = b_zero ? 0.0 : ((dir == 1) ? sw.dv_m[2][j1] : sw.dv_m[t0][j0]);
      const double dv_neg = b_zero ? 0.0 : ((dir == 1) ? sw.dv_m[0][j0] : sw.dv_m[t1][j1]);
      const double half_jac = sw.half_jac;

      double sum_s0 = 0.0, sum_s1 = 0.0, sum_s2 = 0.0;
      double sum_d0 = 0.0, sum_d1 = 0.0, sum_d2 = 0.0;

      // Single 4-iteration loop over q1 = 0, 1, 2, 3. Since w{0,1,2}_i0 depend only on i_half,
      // only 6 (s/d x py=0,1,2) accumulators are needed before scaling by w*_i0 after the loop.
#pragma unroll 1
      for (int q1 = 0; q1 < 4; ++q1) {
        const bool inner = (q1 == 1 || q1 == 2);
        const double sgn = (q1 >= 2) ? 1.0 : -1.0;
        const double p1_i0 = i_half ? COLLESS2_P1_1 : COLLESS2_P1_0;
        const double p2_i0 = i_half ? COLLESS2_P2_1 : COLLESS2_P2_0;
        const double p1s = sgn * (inner ? COLLESS2_P1_1 : COLLESS2_P1_0);
        const double p2_q1 = inner ? COLLESS2_P2_1 : COLLESS2_P2_0;

        double fl_lo, fl_hi;
        {
          double r0 = colless2_fma(
            p1s, sw.Gl[2][j], colless2_fma(p2_q1, sw.Gl[5][j], COLLESS2_C0 * sw.Gl[0][j])
          );
          double r1 = colless2_fma(
            p1s, sw.Gl[3][j], colless2_fma(p2_q1, sw.Gl[7][j], COLLESS2_C0 * sw.Gl[1][j])
          );
          double r2 = colless2_fma(p1s, sw.Gl[6][j], COLLESS2_C0 * sw.Gl[4][j]);
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fl_lo = e - o;
          fl_hi = e + o;
        }
        double fr_lo, fr_hi;
        {
          double r0 = colless2_fma(
            p1s, sw.Gr[2][j], colless2_fma(p2_q1, sw.Gr[5][j], COLLESS2_C0 * sw.Gr[0][j])
          );
          double r1 = colless2_fma(
            p1s, sw.Gr[3][j], colless2_fma(p2_q1, sw.Gr[7][j], COLLESS2_C0 * sw.Gr[1][j])
          );
          double r2 = colless2_fma(p1s, sw.Gr[6][j], COLLESS2_C0 * sw.Gr[4][j]);
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fr_lo = e - o;
          fr_hi = e + o;
        }

        int idx_lo = i0_lo * 4 + q1;
        double a_lo = s_eb.E[dir][idx_lo];
        if (!b_zero) {
          a_lo = colless2_lorentz_alpha(
            a_lo, s_eb.B[b_pos][idx_lo], dv_pos, s_eb.B[b_neg][idx_lo], dv_neg
          );
        }
        double aa_lo = fabs(a_lo);
        alpha_max_lane = fmax(alpha_max_lane, aa_lo);
        double f_lo = half_jac * (a_lo * (fr_lo + fl_lo) - aa_lo * (fr_lo - fl_lo));

        int idx_hi = i0_hi * 4 + q1;
        double a_hi = s_eb.E[dir][idx_hi];
        if (!b_zero) {
          a_hi = colless2_lorentz_alpha(
            a_hi, s_eb.B[b_pos][idx_hi], dv_pos, s_eb.B[b_neg][idx_hi], dv_neg
          );
        }
        double aa_hi = fabs(a_hi);
        alpha_max_lane = fmax(alpha_max_lane, aa_hi);
        double f_hi = half_jac * (a_hi * (fr_hi + fl_hi) - aa_hi * (fr_hi - fl_hi));

        double s_val = f_lo + f_hi;
        double d_val = f_hi - f_lo;

        double w0_q1 = inner ? COLLESS2_W0_1 : COLLESS2_W0_0;
        double w1_q1 = sgn * (inner ? COLLESS2_W1_1 : COLLESS2_W1_0);
        double w2_q1 = inner ? -COLLESS2_W2_0 : COLLESS2_W2_0;

        sum_s0 = colless2_fma(w0_q1, s_val, sum_s0);
        sum_s1 = colless2_fma(w1_q1, s_val, sum_s1);
        sum_s2 = colless2_fma(w2_q1, s_val, sum_s2);
        sum_d0 = colless2_fma(w0_q1, d_val, sum_d0);
        sum_d1 = colless2_fma(w1_q1, d_val, sum_d1);
        sum_d2 = colless2_fma(w2_q1, d_val, sum_d2);
      }

      // Scale by i_half weights, reduce across i_half (0 and 1), and store T[a][j] into Gl[a][j].
      __syncwarp(); // Ensure all lanes finished reading Gl before overwriting with T.
      double w0_i0 = i_half ? COLLESS2_W0_1 : COLLESS2_W0_0;
      double w1_i0 = i_half ? COLLESS2_W1_1 : COLLESS2_W1_0;
      double w2_i0 = i_half ? -COLLESS2_W2_0 : COLLESS2_W2_0;
      double t, s;
      t = w0_i0 * sum_s0;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[0][j] = s;
      }
      t = w1_i0 * sum_d0;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[1][j] = s;
      }
      t = w0_i0 * sum_s1;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[2][j] = s;
      }
      t = w1_i0 * sum_d1;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[3][j] = s;
      }
      t = w2_i0 * sum_s0;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[4][j] = s;
      }
      t = w0_i0 * sum_s2;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[5][j] = s;
      }
      t = w2_i0 * sum_s1;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[6][j] = s;
      }
      t = w1_i0 * sum_d2;
      s = t + __shfl_xor_sync(0xffffffffu, t, 16);
      if (i_half == 0) {
        sw.Gl[7][j] = s;
      }
    }
    __syncwarp();

    // Warp-wide alpha_max reduction.
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      alpha_max_lane = fmax(alpha_max_lane, __shfl_xor_sync(0xffffffffu, alpha_max_lane, mask));
    }

    // Step 5: Project j (0..15) -> b (0..7) via 4-shuffle warp butterfly, apply Cw/Vw scaling,
    // and store M_cw[a][b] into Gr[a][b].
    const int jb_valid = (j0 < 3 && j1 < 3 && !(j0 == 2 && j1 == 2)) ? colless2_deg_to_c(j0, j1) :
                                                                       -1;
#pragma unroll 1
    for (int a_pair = 0; a_pair < 4; ++a_pair) {
      int a = a_pair * 2 + i_half;
      double val = sw.Gl[a][j];
      double m_ab = colless2_warp_proj16_to_8(val, lane);
      if (jb_valid >= 0) {
        sw.Gr[a][jb_valid] =
          m_ab * (colless2_ldg(&c_s_diag[a]) * colless2_ldg(&c_s_diag[jb_valid]));
      }
    }
    __syncwarp();

    // Step 6: Coalesced global write of 48 modal surface flux components for dir.
    double *flux_dir = vel_flux_surf + vf_idx * vf_nc + 48 * dir;
    flux_dir[lane] = sw.Gr[colless2_ldg(&c_ka[lane])][colless2_ldg(&c_kb[lane])];
    if (lane < 16) {
      int k = lane + 32;
      flux_dir[k] = sw.Gr[colless2_ldg(&c_ka[k])][colless2_ldg(&c_kb[k])];
    }
    __syncwarp();

    if (lane == 0) {
      double cfl_d = 0.0;
      if (!(fabs(sw.fl_mode0) < geo.skip_thresh && fabs(sw.F_c[0][0]) < geo.skip_thresh)) {
        double dv1 = geo.rdx[2 + dir];
        const double *jvs_c = jvs + vidx_c * jvs_nc;
        const double *jvs_l = jvs + (vidx_c - geo.vel_stride[dir]) * jvs_nc;
        double j_min = fmin(jvs_l[4 * dir], jvs_c[4 * dir]);
        cfl_d = colless2_safe_cfl(dv1, alpha_max_lane, j_min);
      }
      sw.cfl_tot += cfl_d;
    }
  }

  if (lane == 0) {
    double *cfl_cell = cflrate + pidx_c * cfl_nc;
    if (geo.overwrite_cflrate) {
      cfl_cell[0] = sw.cfl_tot;
    } else {
      cfl_cell[0] += sw.cfl_tot;
    }
  }
}

// ============================================================================
// Shared pure-modal E_vol / B_vol indexing, exponent-prep & band-peeled helpers
// (used by both colless2_hyper_dg_ker and colless2_fused_advance_ker).
// ============================================================================
__device__ __forceinline__ int
colless2_struct_idx(int u, int c)
{
  return (u < 8) ? (u * 8 + c) : (64 + (u - 8) * 4 + c);
}

template <bool OutUnpackedVel3>
__device__ __forceinline__ int
colless2_out_slot(int u_canon, int a)
{
  return OutUnpackedVel3 ? (colless2_ldg(&gkyl_vc_p2_u_to_vel3[u_canon]) * 8 + a) :
                           colless2_struct_idx(u_canon, a);
}

// Prepare E_vol scale and exact integer power-of-2 shift (0 on normal in-band inputs).
__device__ __forceinline__ void
colless2_evol_prep(
  double rdx_d, double jv_d, double jv_inv_d, int e_exp, bool e_in_band, double &e_sc_out,
  int &evol_shift_out
)
{
  if (e_in_band && colless2_in_safe_band_nz(rdx_d) && (jv_d > 0.0) &&
      colless2_in_safe_band_nz(jv_d)) {
    e_sc_out = rdx_d * jv_inv_d;
    evol_shift_out = 0;
    return;
  }
  if (e_exp != INT_MIN && colless2_is_finite(rdx_d) && (jv_d > 0.0) &&
      colless2_is_finite_nonzero(jv_d)) {
    if (!colless2_is_finite_nonzero(rdx_d)) {
      e_sc_out = 0.0;
      evol_shift_out = 0;
      return;
    }
    int er = 0, ej = 0;
    const double mr = colless2_norm_split(rdx_d, er);
    const double mj = (jv_d == 1.0) ? 1.0 : colless2_norm_split(jv_d, ej);
    e_sc_out = (jv_d == 1.0) ? mr : (mr / mj);
    evol_shift_out = er - ej + e_exp;
    return;
  }
  e_sc_out = (jv_d == 1.0) ? rdx_d : (rdx_d / jv_d);
  evol_shift_out = 0;
}

// Prepare B_vol scaled Hamiltonian coefficients h0_out[3], h1_out[3] and exact power-of-2 shift
// (bvol_shift = 0 on normal in-band inputs; band-peeled on wide-span finite out-of-band inputs
// when h_next_mask != nullptr so orthogonal axes spanning arbitrary IEEE-754 exponents stay
// strictly bounded in [2^-200, 2^1) with zero contraction overflow or axis underflow).
__device__ __forceinline__ void
colless2_bvol_prep_h(
  int m, double r_a, double r_b, double jv_m, const double h_lin[3], const double h_quad[3],
  int b_exp, bool b_in_band, double h0_out[3], double h1_out[3], int &bvol_shift_out,
  int h_rem_mask = 0xF, int *h_next_mask = nullptr
)
{
  const int ax_a = (m == 0) ? 1 : ((m == 1) ? 2 : 0);
  const int ax_b = (m == 0) ? 2 : ((m == 1) ? 0 : 1);
  const double hla = h_lin[ax_a];
  const double hlb = h_lin[ax_b];
  const double hqa = h_quad[ax_a];
  const double hqb = h_quad[ax_b];

  const bool bvol_in_band = (h_rem_mask == 0xF) && b_in_band && colless2_in_safe_band(r_a) &&
                            colless2_in_safe_band(r_b) && colless2_in_safe_band(jv_m) &&
                            colless2_in_safe_band(hla) && colless2_in_safe_band(hlb) &&
                            colless2_in_safe_band(hqa) && colless2_in_safe_band(hqb);
  h0_out[m] = 0.0;
  h1_out[m] = 0.0;
  if (bvol_in_band) {
    const double b_sc = (r_a * r_b) * jv_m;
    h0_out[ax_a] = (b_sc * hla) * GKYL_VC_P2_DH_LIN;
    h0_out[ax_b] = (b_sc * hlb) * GKYL_VC_P2_DH_LIN;
    h1_out[ax_a] = (b_sc * hqa) * GKYL_VC_P2_DH_QUAD;
    h1_out[ax_b] = (b_sc * hqb) * GKYL_VC_P2_DH_QUAD;
    bvol_shift_out = 0;
    if (h_next_mask != nullptr) {
      *h_next_mask = 0;
    }
    return;
  }
  const bool bvol_finite = (b_exp != INT_MIN) && colless2_is_finite(r_a) &&
                           colless2_is_finite(r_b) && colless2_is_finite(jv_m) &&
                           colless2_is_finite(hla) && colless2_is_finite(hlb) &&
                           colless2_is_finite(hqa) && colless2_is_finite(hqb);
  if (bvol_finite) {
    if (!(colless2_is_finite_nonzero(r_a) && colless2_is_finite_nonzero(r_b) &&
          colless2_is_finite_nonzero(jv_m))) {
      h0_out[ax_a] = 0.0;
      h0_out[ax_b] = 0.0;
      h1_out[ax_a] = 0.0;
      h1_out[ax_b] = 0.0;
      bvol_shift_out = 0;
      if (h_next_mask != nullptr) {
        *h_next_mask = 0;
      }
      return;
    }
    int era = 0, erb = 0, ejv = 0;
    const double mra = colless2_norm_split(r_a, era);
    const double mrb = colless2_norm_split(r_b, erb);
    const double mjv = colless2_norm_split(jv_m, ejv);
    const double m_bsc = (mra * mrb) * mjv;
    const int e_bsc = era + erb + ejv;

    const double h_raw[4] = {hla, hlb, hqa, hqb};
    int eh[4] = {-1075, -1075, -1075, -1075};
    int nz_mask = 0;
    int e_h_max = -1075;
    int e_h_min = 1024;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (((h_rem_mask >> k) & 1) && colless2_is_finite_nonzero(h_raw[k])) {
        int ek = 0;
        (void)colless2_norm_split(h_raw[k], ek);
        eh[k] = ek;
        nz_mask |= (1 << k);
        if (ek > e_h_max) {
          e_h_max = ek;
        }
        if (ek < e_h_min) {
          e_h_min = ek;
        }
      }
    }
    if (nz_mask == 0) {
      h0_out[ax_a] = 0.0;
      h0_out[ax_b] = 0.0;
      h1_out[ax_a] = 0.0;
      h1_out[ax_b] = 0.0;
      bvol_shift_out = 0;
      if (h_next_mask != nullptr) {
        *h_next_mask = 0;
      }
      return;
    }
    int e_h = e_h_max;
    int pass_mask = nz_mask;
    if (h_next_mask != nullptr) {
      // Peel remaining Hamiltonian scalars by sorting the <= 4 active exponents descending and
      // cutting at the largest adjacent gap with s0 - s_j <= 200 (preferring wider prefix on tie).
      // By Pigeonhole over <= 4 scalars spanning > 200, max gap is always >= ceil(201/3) = 67 > 64,
      // guaranteeing zero splitting of <= 66-spaced cancelling clusters while keeping M_h == 0 and
      // min scaled |h| >= 2^-200 across arbitrary axis spans.
      if (e_h_max - e_h_min > 200) {
        auto swap_desc = [](int &a, int &b) {
          if (a < b) {
            const int t = a;
            a = b;
            b = t;
          }
        };
        int s0 = (nz_mask & 1) ? eh[0] : -2000;
        int s1 = (nz_mask & 2) ? eh[1] : -2000;
        int s2 = (nz_mask & 4) ? eh[2] : -2000;
        int s3 = (nz_mask & 8) ? eh[3] : -2000;
        swap_desc(s0, s1);
        swap_desc(s2, s3);
        swap_desc(s0, s2);
        swap_desc(s1, s3);
        swap_desc(s1, s2);

        int e_cut = s0;
        int best_gap = -1;
        if (s1 > -2000) {
          best_gap = s0 - s1;
          e_cut = s0;
        }
        if (s2 > -2000 && (s0 - s1) <= 200) {
          const int gap = s1 - s2;
          if (gap >= best_gap) {
            best_gap = gap;
            e_cut = s1;
          }
        }
        if (s3 > -2000 && (s0 - s2) <= 200) {
          const int gap = s2 - s3;
          if (gap >= best_gap) {
            best_gap = gap;
            e_cut = s2;
          }
        }
        pass_mask = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (((nz_mask >> k) & 1) && eh[k] >= e_cut) {
            pass_mask |= (1 << k);
          }
        }
      }
      *h_next_mask = nz_mask & ~pass_mask;
    } else if (e_h_max - e_h_min > 900) {
      // Single-pass fallback when caller does not supply h_next_mask.
      e_h = (e_h_max + e_h_min) / 2;
      if (e_h < e_h_max - 330) {
        e_h = e_h_max - 330;
      }
    }
    h0_out[ax_a] =
      (pass_mask & 1) ? ((m_bsc * colless2_ldexp_exact(hla, -e_h)) * GKYL_VC_P2_DH_LIN) : 0.0;
    h0_out[ax_b] =
      (pass_mask & 2) ? ((m_bsc * colless2_ldexp_exact(hlb, -e_h)) * GKYL_VC_P2_DH_LIN) : 0.0;
    h1_out[ax_a] =
      (pass_mask & 4) ? ((m_bsc * colless2_ldexp_exact(hqa, -e_h)) * GKYL_VC_P2_DH_QUAD) : 0.0;
    h1_out[ax_b] =
      (pass_mask & 8) ? ((m_bsc * colless2_ldexp_exact(hqb, -e_h)) * GKYL_VC_P2_DH_QUAD) : 0.0;
    bvol_shift_out = e_bsc + e_h + b_exp;
    return;
  }
  const double b_sc = colless2_safe_mul3(r_a, r_b, jv_m);
  h0_out[ax_a] = colless2_safe_mul3(b_sc, hla, GKYL_VC_P2_DH_LIN);
  h0_out[ax_b] = colless2_safe_mul3(b_sc, hlb, GKYL_VC_P2_DH_LIN);
  h1_out[ax_a] = colless2_safe_mul3(b_sc, hqa, GKYL_VC_P2_DH_QUAD);
  h1_out[ax_b] = colless2_safe_mul3(b_sc, hqb, GKYL_VC_P2_DH_QUAD);
  bvol_shift_out = (b_exp != INT_MIN) ? b_exp : 0;
  if (h_next_mask != nullptr) {
    *h_next_mask = 0;
  }
}

// Evaluate single symmetric 8x8 conf triple-product matrix entry C_g[a][b] from modal g[0..7].
__device__ __forceinline__ double
colless2_cg_entry(int a, int b, const double *__restrict__ g)
{
  const int lo = (a < b) ? a : b;
  const int hi = (a < b) ? b : a;
  const int idx = lo * 8 - ((lo * (lo - 1)) >> 1) + (hi - lo);
  double val = 0.0;
  const int k0 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][0]);
  if (k0 >= 0) {
    val = colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][0]) * g[k0];
    const int k1 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][1]);
    if (k1 >= 0) {
      val = colless2_fma(colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][1]), g[k1], val);
      const int k2 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][2]);
      if (k2 >= 0) {
        val = colless2_fma(colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][2]), g[k2], val);
      }
    }
  }
  return val;
}

// Cold pure-modal band-peeled E_vol for a single electric direction d in {0, 1, 2}.
// Executed in lane 0 (cold wide-span path only, zero warp-wide register pressure on sm_90).
// Uses warp-private buf[0..151]: C_band[8][8] in 0..63, q_band[8] in 72..79, f_band[8] in
// 80..87, and isolated per-direction e_acc[64] in 88..151 (added to out_ptr once after all bands
// complete). When rdx/jv/E[d] are finite, Phase 0 peels E[d] and ALL finite f_c entries across all
// 12 rows (max_span=455), while Phase 1 runs one normalized-E pass ONLY on rows with nonfinite f_c
// (adding only nonfinite dot products so finite modes are preserved 100%). Nonfinite/zero rdx/jv
// or nonfinite E[d] run one unmasked raw Phase-1 pass.
template <bool OutUnpackedVel3>
__device__ __forceinline__ void
colless2_evol_band_peeled_dir(
  int lane, int d, const struct colless2_geom &geo, const double *__restrict__ q_src, double jv_d,
  double jv_inv_d, const double *__restrict__ f_c, double *__restrict__ buf,
  double *__restrict__ out_ptr
)
{
  if (lane == 0) {
    const double rdx_d = geo.rdx[2 + d];
    double e_sc = 0.0;
    int evol_shift_base = 0;
    colless2_evol_prep(rdx_d, jv_d, jv_inv_d, 0, false, e_sc, evol_shift_base);

    bool q_has_nf = !colless2_is_finite_nonzero(rdx_d) || !(jv_d > 0.0) ||
                    !colless2_is_finite_nonzero(jv_d);
#pragma unroll 1
    for (int c = 0; c < 8; ++c) {
      if (!colless2_is_finite(q_src[c])) {
        q_has_nf = true;
      }
    }

    uint16_t r_nf_mask = q_has_nf ? 0xFFFu : 0u;
    if (!q_has_nf) {
#pragma unroll 1
      for (int r = 0; r < 12; ++r) {
        const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
        const int nc_src = (u_src < 8) ? 8 : 4;
        const double *f_src = f_c + ((u_src < 8) ? (u_src * 8) : (64 + (u_src - 8) * 4));
#pragma unroll 1
        for (int c = 0; c < nc_src; ++c) {
          if (!colless2_is_finite(f_src[c])) {
            r_nf_mask |= (uint16_t)(1u << r);
            break;
          }
        }
      }
    }

    double *e_acc = buf + 88;
#pragma unroll 1
    for (int i = 0; i < 64; ++i) {
      e_acc[i] = 0.0;
    }

#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
      const bool is_raw = (phase == 1);
      if ((!is_raw && q_has_nf) || (is_raw && r_nf_mask == 0u)) {
        continue;
      }
      const bool nf_f_only = is_raw && !q_has_nf;
      uint8_t q_rem = 0xFFu;
#pragma unroll 1
      while (q_rem != 0u) {
        int q_exp = 0;
        if (is_raw) {
          q_rem = 0u;
#pragma unroll 1
          for (int c = 0; c < 8; ++c) {
            double qv = q_src[c];
            if (nf_f_only) {
              int dummy_e = 0;
              qv = colless2_norm_split(qv, dummy_e);
            }
            buf[72 + c] = qv;
          }
        } else {
          uint8_t q_pass = 0u;
          uint8_t q_next = 0u;
          colless2_peel_8_band(q_src, 8, q_rem, 455, q_exp, q_pass, q_next);
          q_rem = q_next;
          if (q_pass == 0u) {
            break;
          }
#pragma unroll 1
          for (int c = 0; c < 8; ++c) {
            buf[72 + c] = (((q_pass >> c) & 1u) != 0u) ? colless2_ldexp_exact(q_src[c], -q_exp) :
                                                         0.0;
          }
        }
#pragma unroll 1
        for (int idx = 0; idx < GKYL_VC_P2_CG_UTRI; ++idx) {
          const int a = colless2_ldg(&gkyl_vc_p2_cg_u_a[idx]);
          const int b = colless2_ldg(&gkyl_vc_p2_cg_u_b[idx]);
          double val = 0.0;
          const int k0 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][0]);
          if (k0 >= 0) {
            val = colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][0]) * buf[72 + k0];
            const int k1 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][1]);
            if (k1 >= 0) {
              val = colless2_fma(colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][1]), buf[72 + k1], val);
              const int k2 = colless2_ldg(&gkyl_vc_p2_cg_u_k[idx][2]);
              if (k2 >= 0) {
                val = colless2_fma(colless2_ldg(&gkyl_vc_p2_cg_u_c[idx][2]), buf[72 + k2], val);
              }
            }
          }
          buf[a * 8 + b] = val;
          if (a != b) {
            buf[b * 8 + a] = val;
          }
        }
#pragma unroll 1
        for (int r = 0; r < 12; ++r) {
          if (is_raw && (((r_nf_mask >> r) & 1u) == 0u)) {
            continue;
          }
          const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
          const int nc_src = (u_src < 8) ? 8 : 4;
          const int nc_out = (r < 4) ? 8 : 4;
          const int acc_base = (r < 4) ? (r * 8) : (32 + (r - 4) * 4);
          const double *f_src = f_c + ((u_src < 8) ? (u_src * 8) : (64 + (u_src - 8) * 4));
          const double cf = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][r]);
          uint8_t f_rem = (uint8_t)((1u << nc_src) - 1u);
#pragma unroll 1
          while (f_rem != 0u) {
            int f_exp = 0;
            if (is_raw) {
              f_rem = 0u;
#pragma unroll 1
              for (int c = 0; c < nc_src; ++c) {
                buf[80 + c] = f_src[c];
              }
            } else {
              uint8_t f_pass = 0u;
              uint8_t f_next = 0u;
              colless2_peel_8_band(f_src, nc_src, f_rem, 455, f_exp, f_pass, f_next);
              f_rem = f_next;
              if (f_pass == 0u) {
                break;
              }
#pragma unroll 1
              for (int c = 0; c < nc_src; ++c) {
                buf[80 + c] =
                  (((f_pass >> c) & 1u) != 0u) ? colless2_ldexp_exact(f_src[c], -f_exp) : 0.0;
              }
            }
#pragma unroll 1
            for (int a = 0; a < nc_out; ++a) {
              double dot = 0.0;
#pragma unroll 1
              for (int c = 0; c < nc_src; ++c) {
                const double fv = buf[80 + c];
                if (!nf_f_only || !colless2_is_finite(fv)) {
                  dot = colless2_fma(buf[a * 8 + c], fv, dot);
                }
              }
              if (nf_f_only) {
                if (!colless2_is_finite(dot)) {
                  e_acc[acc_base + a] += cf * dot;
                }
              } else {
                e_acc[acc_base + a] +=
                  colless2_safe_mul_ldexp(cf, dot, evol_shift_base + q_exp + f_exp);
              }
            }
          }
        }
      }
    }

#pragma unroll 1
    for (int r = 0; r < 12; ++r) {
      const int u_out = colless2_ldg(&gkyl_vc_p2_md0_up[d][r]);
      const int nc_out = (r < 4) ? 8 : 4;
      const int acc_base = (r < 4) ? (r * 8) : (32 + (r - 4) * 4);
#pragma unroll 1
      for (int a = 0; a < nc_out; ++a) {
        out_ptr[colless2_out_slot<OutUnpackedVel3>(u_out, a)] += e_acc[acc_base + a];
      }
    }
  }
  __syncwarp();
}

// Cold pure-modal band-peeled E_vol across all 3 directions for fused structured layout.
__device__ __forceinline__ void
colless2_evol_band_peeled_struct(
  int lane, const struct colless2_geom &geo, const double *__restrict__ qmem_cell,
  const double *__restrict__ jvel_c, const double *__restrict__ jv_inv,
  const double *__restrict__ f_c, double *__restrict__ buf, double *__restrict__ out_112
)
{
#pragma unroll 1
  for (int d = 0; d < 3; ++d) {
    colless2_evol_band_peeled_dir<false>(
      lane, d, geo, qmem_cell + d * 8, jvel_c[3 * d], jv_inv[d], f_c, buf, out_112
    );
  }
}

// Cold pure-modal band-peeled B_vol for a single magnetic component m in {0, 1, 2}.
// Uses only warp-private buf[0..153] (S_B[8][17] in 0..135, q_band[8] in 136..143,
// C_B_band row a in 144..151; temporary occ_u32 in 0..6 and h0/h1 in 148..153).
// When (r_a, r_b, jv_m) are finite nonzero and B[m] is finite:
//   - Phase 0 peels B[m] (max_span=390), ALL finite structured f_c entries (max_span=390), and
//     finite h scalars (max_span=200) into lane-local (b_acc0, b_acc1, b_acc2).
//   - Phase 1 runs one normalized-finite pass whenever h or f_c has any nonfinite entry (all
//     finite nonzero r_a, r_b, jv_m, h, f_c, B[m] normalized via colless2_norm_split so no finite
//     intermediate can overflow/underflow, while only nonfinite S_B entries accumulate into b_acc).
// When (r_a, r_b, jv_m) are zero/nonfinite or B[m] is nonfinite, Phase 1 runs one raw pass.
// All 92 outputs accumulate into lane-local (b_acc0, b_acc1, b_acc2) and add to out_ptr ONCE after
// all bands complete so multi-band B_m cancellation never wipes prior E_vol / hamil_vol outputs.
template <bool OutUnpackedVel3>
__device__ __forceinline__ void
colless2_bvol_band_peeled_struct(
  int lane, int m, const struct colless2_geom &geo, const double *__restrict__ b_src,
  const double *__restrict__ jv_m_ptr, const double h_lin[3], const double h_quad[3],
  const double *__restrict__ f_c, double *__restrict__ buf, double *__restrict__ out_ptr
)
{
  int f_nf_lane = 0;
#pragma unroll 1
  for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
    if (!colless2_is_finite(f_c[s_idx])) {
      f_nf_lane = 1;
    }
  }
  const int f_has_nf_bit = __any_sync(0xffffffffu, f_nf_lane != 0) ? 1 : 0;

  int q_nf_lane = 0;
  if (lane < 8 && !colless2_is_finite(b_src[lane])) {
    q_nf_lane = 1;
  }
  const int q_has_nf_bit = __any_sync(0xffffffffu, q_nf_lane != 0) ? 1 : 0;

  int bmeta_0 = 0;
  if (lane == 0) {
    const int ax_a = (m == 0) ? 1 : ((m == 1) ? 2 : 0);
    const int ax_b = (m == 0) ? 2 : ((m == 1) ? 0 : 1);
    const double r_a = geo.rdx[2 + ax_a];
    const double r_b = geo.rdx[2 + ax_b];
    const double jv_m = *jv_m_ptr;
    const double hla = h_lin[ax_a];
    const double hlb = h_lin[ax_b];
    const double hqa = h_quad[ax_a];
    const double hqb = h_quad[ax_b];
    const int finite_in_0 = (colless2_is_finite_nonzero(r_a) && colless2_is_finite_nonzero(r_b) &&
                             colless2_is_finite_nonzero(jv_m) && !q_has_nf_bit) ?
                              1 :
                              0;
    int h_fin_0 = 0;
    int h_nf_0 = 0;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const double hk = (k == 0) ? hla : ((k == 1) ? hlb : ((k == 2) ? hqa : hqb));
      if (!colless2_is_finite(hk)) {
        h_nf_0 |= (1 << k);
      } else if (colless2_is_finite_nonzero(hk)) {
        h_fin_0 |= (1 << k);
      }
    }
    bmeta_0 = (f_has_nf_bit << 15) | (finite_in_0 << 8) | (h_nf_0 << 4) | h_fin_0;
  }
  // h_state packs: bits 0..3 = h_fin, bits 4..7 = h_nf, bit 8 = finite_in, bit 9 = phase (is_raw),
  // bits 10..13 = h_rem, bit 15 = f_has_nf, bits 16..31 = signed bvol_shift.
  uint32_t h_state = (uint32_t)__shfl_sync(0xffffffffu, bmeta_0, 0);

  double b_acc0 = 0.0;
  double b_acc1 = 0.0;
  double b_acc2 = 0.0;

#pragma unroll 1
  for (int phase = 0; phase < 2; ++phase) {
    h_state = (h_state & ~0x200u) | ((uint32_t)phase << 9);
    if ((phase == 0 && (((h_state & 0x100u) == 0u) || ((h_state & 0xFu) == 0u))) ||
        (phase == 1 && (((h_state & 0x100u) != 0u) && ((h_state & 0x80F0u) == 0u)))) {
      continue;
    }

    // q_packed packs: bits 0..7 = q_rem, bits 8..15 = q_pass, bits 16..31 = signed q_exp.
    uint32_t q_packed = 0xFFu;
#pragma unroll 1
    while ((q_packed & 0xFFu) != 0u) {
      if ((h_state & 0x200u) != 0u) {
        q_packed = 0u;
      } else {
        uint32_t qp_0 = 0u;
        if (lane == 0) {
          int q_exp_0 = 0;
          uint8_t q_pass_0 = 0u;
          uint8_t q_next_0 = 0u;
          colless2_peel_8_band(
            b_src, 8, (uint8_t)(q_packed & 0xFFu), 390, q_exp_0, q_pass_0, q_next_0
          );
          qp_0 = ((uint32_t)(uint16_t)(int16_t)q_exp_0 << 16) | ((uint32_t)q_pass_0 << 8) |
                 (uint32_t)q_next_0;
        }
        q_packed = __shfl_sync(0xffffffffu, qp_0, 0);
        if (((q_packed >> 8) & 0xFFu) == 0u) {
          break;
        }
      }

      // f_ceil_packed packs: bits 0..15 = signed f_ceil, bits 16..31 = signed f_next_ceil.
      uint32_t f_ceil_packed = (uint32_t)(uint16_t)(int16_t)1024;
#pragma unroll 1
      while ((int)(int16_t)(f_ceil_packed & 0xFFFFu) > -2000) {
        uint32_t f_ce_packed = 0u;
        if ((h_state & 0x200u) != 0u) {
          f_ceil_packed = ((uint32_t)(uint16_t)(int16_t)-2000 << 16) | (f_ceil_packed & 0xFFFFu);
        } else {
          uint32_t fce_0 = 0u;
          int f_next_0 = -2000;
          if (lane == 0) {
            int f_cut_0 = 2000;
            int f_exp_0 = 0;
            colless2_peel_array_band(
              f_c, 112, (int)(int16_t)(f_ceil_packed & 0xFFFFu), 390,
              reinterpret_cast<uint32_t *>(buf), f_cut_0, f_exp_0, f_next_0
            );
            fce_0 = ((uint32_t)(uint16_t)(int16_t)f_cut_0 << 16) | (uint16_t)(int16_t)f_exp_0;
          }
          f_ce_packed = __shfl_sync(0xffffffffu, fce_0, 0);
          f_ceil_packed =
            ((uint32_t)(uint16_t)(int16_t)__shfl_sync(0xffffffffu, f_next_0, 0) << 16) |
            (f_ceil_packed & 0xFFFFu);
          __syncwarp();
          if ((int)(int16_t)(f_ce_packed >> 16) == 2000) {
            break;
          }
        }

        h_state = (h_state & ~0x3C00u) |
                  ((((h_state & 0x200u) != 0u) ? 1u : (h_state & 0xFu)) << 10);
#pragma unroll 1
        while (((h_state >> 10) & 0xFu) != 0u) {
          uint32_t h_step_0 = 0u;
          if (lane == 0) {
            const int ax_a = (m == 0) ? 1 : ((m == 1) ? 2 : 0);
            const int ax_b = (m == 0) ? 2 : ((m == 1) ? 0 : 1);
            const double r_a = geo.rdx[2 + ax_a];
            const double r_b = geo.rdx[2 + ax_b];
            const double jv_m = *jv_m_ptr;
            const double hla = h_lin[ax_a];
            const double hlb = h_lin[ax_b];
            const double hqa = h_quad[ax_a];
            const double hqb = h_quad[ax_b];
            buf[148 + m] = 0.0;
            buf[151 + m] = 0.0;
            int bvol_shift_0 = 0;
            uint32_t h_next_0 = 0u;
            uint32_t h_active_0 = 1u;
            if ((h_state & 0x200u) == 0u) {
              buf[144] = (h_state & 1u) ? hla : 0.0;
              buf[145] = (h_state & 2u) ? hlb : 0.0;
              buf[146] = (h_state & 4u) ? hqa : 0.0;
              buf[147] = (h_state & 8u) ? hqb : 0.0;
              int e_h = 0;
              uint8_t h_pass = 0u;
              uint8_t h_next_8 = 0u;
              colless2_peel_8_band(
                buf + 144, 4, (uint8_t)((h_state >> 10) & 0xFu), 200, e_h, h_pass, h_next_8
              );
              h_next_0 = (uint32_t)h_next_8;
              if (h_pass == 0u) {
                h_active_0 = 0u;
              } else {
                int era = 0, erb = 0, ejv = 0;
                const double mra = colless2_norm_split(r_a, era);
                const double mrb = colless2_norm_split(r_b, erb);
                const double mjv = colless2_norm_split(jv_m, ejv);
                const double m_bsc = (mra * mrb) * mjv;
                buf[148 + ax_a] =
                  (h_pass & 1u) ? ((m_bsc * colless2_ldexp_exact(hla, -e_h)) * GKYL_VC_P2_DH_LIN) :
                                  0.0;
                buf[148 + ax_b] =
                  (h_pass & 2u) ? ((m_bsc * colless2_ldexp_exact(hlb, -e_h)) * GKYL_VC_P2_DH_LIN) :
                                  0.0;
                buf[151 + ax_a] =
                  (h_pass & 4u) ? ((m_bsc * colless2_ldexp_exact(hqa, -e_h)) * GKYL_VC_P2_DH_QUAD) :
                                  0.0;
                buf[151 + ax_b] =
                  (h_pass & 8u) ? ((m_bsc * colless2_ldexp_exact(hqb, -e_h)) * GKYL_VC_P2_DH_QUAD) :
                                  0.0;
                const int q_exp_l = (int)(int16_t)(q_packed >> 16);
                const int f_exp_l = (int)(int16_t)(f_ce_packed & 0xFFFFu);
                bvol_shift_0 = era + erb + ejv + e_h + q_exp_l + f_exp_l;
              }
            } else {
              const bool nf_hf_0 = ((h_state & 0x100u) != 0u);
              if (nf_hf_0) {
                int dummy_e = 0;
                const double mra = colless2_norm_split(r_a, dummy_e);
                const double mrb = colless2_norm_split(r_b, dummy_e);
                const double mjv = colless2_norm_split(jv_m, dummy_e);
                const double b_sc = (mra * mrb) * mjv;
                const uint32_t h_use = ((h_state & 0x8000u) != 0u) ? 0xFu : ((h_state >> 4) & 0xFu);
                buf[148 + ax_a] =
                  (h_use & 1u) ? ((b_sc * colless2_norm_split(hla, dummy_e)) * GKYL_VC_P2_DH_LIN) :
                                 0.0;
                buf[148 + ax_b] =
                  (h_use & 2u) ? ((b_sc * colless2_norm_split(hlb, dummy_e)) * GKYL_VC_P2_DH_LIN) :
                                 0.0;
                buf[151 + ax_a] =
                  (h_use & 4u) ? ((b_sc * colless2_norm_split(hqa, dummy_e)) * GKYL_VC_P2_DH_QUAD) :
                                 0.0;
                buf[151 + ax_b] =
                  (h_use & 8u) ? ((b_sc * colless2_norm_split(hqb, dummy_e)) * GKYL_VC_P2_DH_QUAD) :
                                 0.0;
              } else {
                const double b_sc = colless2_safe_mul3(r_a, r_b, jv_m);
                buf[148 + ax_a] = colless2_safe_mul3(b_sc, hla, GKYL_VC_P2_DH_LIN);
                buf[148 + ax_b] = colless2_safe_mul3(b_sc, hlb, GKYL_VC_P2_DH_LIN);
                buf[151 + ax_a] = colless2_safe_mul3(b_sc, hqa, GKYL_VC_P2_DH_QUAD);
                buf[151 + ax_b] = colless2_safe_mul3(b_sc, hqb, GKYL_VC_P2_DH_QUAD);
              }
            }
            h_step_0 = ((uint32_t)(uint16_t)(int16_t)bvol_shift_0 << 16) | (h_active_0 << 14) |
                       (h_next_0 << 10);
          }
          const uint32_t h_step = __shfl_sync(0xffffffffu, h_step_0, 0);
          h_state = (h_state & 0x83FFu) | (h_step & 0xFFFF3C00u);
          __syncwarp();
          if ((h_step & 0x4000u) == 0u) {
            break;
          }

          // Compute S_B[0..7][0..16] into buf[0..135] with ONE eval_ub_col callsite:
          // cq=0..3 stages f_col[0..19] in buf[68..87] while writing buf[0..67];
          // cq=4..7 stages f_col[0..7] in buf[136..143] while writing buf[68..135].
#pragma unroll 1
          for (int cq = 0; cq < 8; ++cq) {
            const int n_u = (cq < 4) ? 20 : 8;
            double *f_col = (cq < 4) ? (buf + 68) : (buf + 136);
            if (lane < n_u) {
              double fv = f_c[colless2_struct_idx(lane, cq)];
              if ((h_state & 0x200u) == 0u) {
                if (!colless2_is_finite_nonzero(fv)) {
                  fv = 0.0;
                } else {
                  const int ei = colless2_double_exp(fv);
                  const int f_cut_l = (int)(int16_t)(f_ce_packed >> 16);
                  const int f_ceil_l = (int)(int16_t)(f_ceil_packed & 0xFFFFu);
                  if (ei >= f_cut_l && ei < f_ceil_l) {
                    const int f_exp_l = (int)(int16_t)(f_ce_packed & 0xFFFFu);
                    if (f_exp_l != 0) {
                      fv = colless2_ldexp_exact(fv, -f_exp_l);
                    }
                  } else {
                    fv = 0.0;
                  }
                }
              } else if ((h_state & 0x100u) != 0u) {
                int dummy_e = 0;
                fv = colless2_norm_split(fv, dummy_e);
              }
              f_col[lane] = fv;
            }
            __syncwarp();
            if (lane == 0) {
              gkyl_vc_p2_eval_ub_col(
                m, f_col, (cq >= 4) ? 1 : 0, buf + 148, buf + 151, buf + cq * 17
              );
            }
            __syncwarp();
          }

          if (lane < 8) {
            if ((h_state & 0x200u) != 0u) {
              double bv = b_src[lane];
              if ((h_state & 0x100u) != 0u) {
                int dummy_e = 0;
                bv = colless2_norm_split(bv, dummy_e);
              }
              buf[136 + lane] = bv;
            } else {
              const int q_exp_l = (int)(int16_t)(q_packed >> 16);
              const uint8_t q_pass_l = (uint8_t)((q_packed >> 8) & 0xFFu);
              buf[136 + lane] = (((q_pass_l >> lane) & 1u) != 0u) ?
                                  colless2_ldexp_exact(b_src[lane], -q_exp_l) :
                                  0.0;
            }
          }
          __syncwarp();

          const int bvol_shift = (int)(int16_t)(h_state >> 16);
          const bool nf_hf_only = ((h_state & 0x300u) == 0x300u);
#pragma unroll 1
          for (int a = 0; a < 8; ++a) {
            if (lane < 8) {
              buf[144 + lane] = colless2_cg_entry(a, lane, buf + 136);
            }
            __syncwarp();

            const int a_base = (a < 4) ? (a * 17) : (68 + (a - 4) * 6);
            const int n_r = (a < 4) ? 17 : 6;
            const int r = (int)(((unsigned)(lane - a_base)) & 31u);
            if (r < n_r) {
              double dot = 0.0;
#pragma unroll 1
              for (int c = 0; c < 8; ++c) {
                const double sv = buf[c * 17 + r];
                if (!nf_hf_only || !colless2_is_finite(sv)) {
                  dot = colless2_fma(sv, buf[144 + c], dot);
                }
              }
              if (bvol_shift != 0) {
                dot = colless2_ldexp_exact(dot, bvol_shift);
              }
              const int slot = (a_base + r) >> 5;
              if (slot == 0) {
                b_acc0 += dot;
              } else if (slot == 1) {
                b_acc1 += dot;
              } else {
                b_acc2 += dot;
              }
            }
            __syncwarp();
          }
        }

        f_ceil_packed >>= 16;
      }
    }
  }

#pragma unroll 1
  for (int a = 0; a < 8; ++a) {
    const int a_base = (a < 4) ? (a * 17) : (68 + (a - 4) * 6);
    const int n_r = (a < 4) ? 17 : 6;
    const int r = (int)(((unsigned)(lane - a_base)) & 31u);
    if (r < n_r) {
      const int slot = (a_base + r) >> 5;
      const double val = (slot == 0) ? b_acc0 : ((slot == 1) ? b_acc1 : b_acc2);
      const int u_out = colless2_ldg(&gkyl_vc_p2_ub_rows[m][r]);
      out_ptr[colless2_out_slot<OutUnpackedVel3>(u_out, a)] += val;
    }
  }
  __syncwarp();
}

// ============================================================================
// Direct non-RDC 2x3v p2 hyper-DG kernel
// ============================================================================
__global__ void
__launch_bounds__(COLLESS2_THREADS, COLLESS2_HDG_MIN_CTAS) colless2_hyper_dg_ker(
  const struct colless2_geom geo, const double *__restrict__ jacob_pos, int jpos_nc,
  const double *__restrict__ jacob_vel, int jvel_nc, const double *__restrict__ hamil, int hamil_nc,
  const double *__restrict__ qmem, int qmem_nc, const double *__restrict__ vel_flux_surf, int vf_nc,
  const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
  double *__restrict__ rhs, int rhs_nc
)
{
  __shared__ struct colless2_eb_smem s_eb;
  __shared__ double s_jpos_inv[2][3]; // [dir][0=l, 1=c, 2=r]
  __shared__ struct colless2_hdg_warp_smem s_warp[COLLESS2_WARPS_PER_BLOCK];

#if defined(__CUDA_ARCH__)
  constexpr int smem_per_cta =
    ((int)(sizeof(s_eb) + sizeof(s_jpos_inv) + sizeof(s_warp)) + 1024 + 127) / 128 * 128;
  static_assert(
    COLLESS2_HDG_MIN_CTAS * smem_per_cta <= COLLESS2_SMEM_PER_SM,
    "colless2_hyper_dg_ker: MIN_CTAS exceeds SM shared memory"
  );
#endif

  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  const int lane = threadIdx.x & 31;

  const int n_conf = geo.shape[0] * geo.shape[1];
  const int v_blk = blockIdx.x / n_conf;
  const int c_lin = blockIdx.x - v_blk * n_conf;

  int ix, iy;
  colless2_decode_tiled_conf(c_lin, geo, ix, iy);

  const long cidx = geo.conf_base + ix * geo.conf_stride[0] + iy * geo.conf_stride[1];
  if (warp_id == 0) {
    const double *qmem_cell = qmem ? (qmem + cidx * qmem_nc) : nullptr;
    colless2_load_eb_block(lane, geo, qmem_cell, s_eb, true);
    if (lane < 6) {
      int d = lane / 3;
      int s = lane - d * 3; // 0: -1, 1: 0, 2: +1
      int c_pos = (d == 0) ? ix : iy;
      bool skip_nb = (s == 0 && geo.zero_flux_flags[d] && c_pos == 0) ||
                     (s == 2 && geo.zero_flux_flags[d + 5] && c_pos == geo.shape[d] - 1);
      if (skip_nb) {
        s_jpos_inv[d][s] = 1.0;
      } else {
        long nb_cidx = cidx + (long)(s - 1) * geo.conf_stride[d];
        s_jpos_inv[d][s] = 1.0 / jacob_pos[nb_cidx * jpos_nc + 3 * d];
      }
    }
  }
  __syncthreads();

  const long nv = (long)geo.shape[2] * geo.shape[3] * geo.shape[4];
  const long v_lin = (long)v_blk * COLLESS2_WARPS_PER_BLOCK + warp_id;
  if (v_lin >= nv) {
    return;
  }

  const int nvz = geo.shape[4];
  const int nvy_nvz = geo.shape[3] * nvz;
  const int ivx = (int)(v_lin / nvy_nvz);
  const int rem = (int)(v_lin - (long)ivx * nvy_nvz);
  const int ivy = rem / nvz;
  const int ivz = rem - ivy * nvz;

  const long pidx_c = geo.f_base + ix * geo.f_stride[0] + iy * geo.f_stride[1] +
                      ivx * geo.f_stride[2] + ivy * geo.f_stride[3] + ivz * geo.f_stride[4];
  const long rhs_idx = geo.rhs_base + ix * geo.rhs_stride[0] + iy * geo.rhs_stride[1] +
                       ivx * geo.rhs_stride[2] + ivy * geo.rhs_stride[3] + ivz * geo.rhs_stride[4];
  const long vf_idx = geo.vf_base + ix * geo.vf_stride[0] + iy * geo.vf_stride[1] +
                      ivx * geo.vf_stride[2] + ivy * geo.vf_stride[3] + ivz * geo.vf_stride[4];
  const long vidx_c =
    geo.vel_base + ivx * geo.vel_stride[0] + ivy * geo.vel_stride[1] + ivz * geo.vel_stride[2];
  const long hidx = geo.hamil_base + ivx * geo.hamil_stride[0] + ivy * geo.hamil_stride[1] +
                    ivz * geo.hamil_stride[2];

  const double *f_c_ptr = fin + pidx_c * fin_nc;
  const double *jvel_c = jacob_vel + vidx_c * jvel_nc;
  const double *hamil_c = hamil + hidx * hamil_nc;

  struct colless2_hdg_warp_smem &sw = s_warp[warp_id];
  colless2_load_f_unpacked(lane, f_c_ptr, sw.F_c);

  // Zero Out_u[20][8] in SMEM.
  double *out_flat = &sw.Out_u[0][0];
#pragma unroll
  for (int i = lane; i < 160; i += COLLESS2_WARP_SIZE) {
    out_flat[i] = 0.0;
  }
  __syncwarp();

  if (lane < 3) {
    double jv_d = jvel_c[3 * lane];
    sw.jv[lane] = jv_d;
    sw.jv_inv[lane] = (jv_d == 1.0) ? 1.0 : (1.0 / jv_d);
  }
  __syncwarp();

  const double fc_mode0 = sw.F_c[0][0];

  // --------------------------------------------------------------------------
  // 1. Volume term: hamil_vol + pure modal C_E / C_B E_vol + B_vol
  // --------------------------------------------------------------------------
  if (!(fabs(fc_mode0) < geo.skip_thresh)) {
    // 1a. hamil_vol directly in modal basis across all 32 lanes: fold conf-space scale
    //     (rdx_x * jpos_inv / jv_d) with (dv1, hamil, const) via colless2_safe_hvol_fac so
    //     compensating rdx_x and rdx_v*h extremes never overflow prematurely.
    if (lane < 6) {
      const int ax = (lane >= 3) ? 1 : 0;
      const int k = lane - ax * 3;
      const double h_v = (k == 0) ? hamil_c[1 + ax] : hamil_c[7 + ax];
      const double c_v = (k == 0) ? COLLESS2_SQRT_3_8 :
                                    ((k == 1) ? COLLESS2_MV_X01 : COLLESS2_MV_X12);
      sw.tmp[lane] = colless2_safe_hvol_fac(
        geo.rdx[ax], s_jpos_inv[ax][1], geo.rdx[2 + ax], sw.jv[ax], sw.jv_inv[ax], h_v, c_v
      );
    }
    __syncwarp();
    const double hmd0 = sw.tmp[0], hm01_0 = sw.tmp[1], hm12_0 = sw.tmp[2];
    const double hmd1 = sw.tmp[3], hm01_1 = sw.tmp[4], hm12_1 = sw.tmp[5];
#pragma unroll 1
    for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
      int uc = colless2_ldg(&c_m_to_uc[m]);
      int u_out = uc >> 3;
      int c_out = uc & 7;
      int px = colless2_c_deg_d(c_out, 0);
      int py = colless2_c_deg_d(c_out, 1);
      int pvx = colless2_ldg(&c_u_deg[u_out][0]);
      int pvy = colless2_ldg(&c_u_deg[u_out][1]);
      int pvz = colless2_ldg(&c_u_deg[u_out][2]);
      double acc = 0.0;

      if (px > 0) {
        int c_in = colless2_deg_to_c(px - 1, py);
        double d_fac = (px == 1) ? COLLESS2_D1_1 : COLLESS2_D1_2;
        double s = hmd0 * sw.F_c[u_out][c_in];
        if (pvx == 0) {
          int u_in = colless2_ldg(&c_deg_to_u[1][pvy][pvz]);
          if (u_in >= 0) {
            s = colless2_fma(hm01_0, sw.F_c[u_in][c_in], s);
          }
        } else if (pvx == 1) {
          int u_lo = colless2_ldg(&c_deg_to_u[0][pvy][pvz]);
          if (u_lo >= 0) {
            s = colless2_fma(hm01_0, sw.F_c[u_lo][c_in], s);
          }
          int u_hi = colless2_ldg(&c_deg_to_u[2][pvy][pvz]);
          if (u_hi >= 0) {
            s = colless2_fma(hm12_0, sw.F_c[u_hi][c_in], s);
          }
        } else {
          int u_lo = colless2_ldg(&c_deg_to_u[1][pvy][pvz]);
          if (u_lo >= 0) {
            s = colless2_fma(hm12_0, sw.F_c[u_lo][c_in], s);
          }
        }
        acc = colless2_fma(d_fac, s, acc);
      }

      if (py > 0) {
        int c_in = colless2_deg_to_c(px, py - 1);
        double d_fac = (py == 1) ? COLLESS2_D1_1 : COLLESS2_D1_2;
        double s = hmd1 * sw.F_c[u_out][c_in];
        if (pvy == 0) {
          int u_in = colless2_ldg(&c_deg_to_u[pvx][1][pvz]);
          if (u_in >= 0) {
            s = colless2_fma(hm01_1, sw.F_c[u_in][c_in], s);
          }
        } else if (pvy == 1) {
          int u_lo = colless2_ldg(&c_deg_to_u[pvx][0][pvz]);
          if (u_lo >= 0) {
            s = colless2_fma(hm01_1, sw.F_c[u_lo][c_in], s);
          }
          int u_hi = colless2_ldg(&c_deg_to_u[pvx][2][pvz]);
          if (u_hi >= 0) {
            s = colless2_fma(hm12_1, sw.F_c[u_hi][c_in], s);
          }
        } else {
          int u_lo = colless2_ldg(&c_deg_to_u[pvx][1][pvz]);
          if (u_lo >= 0) {
            s = colless2_fma(hm12_1, sw.F_c[u_lo][c_in], s);
          }
        }
        acc = colless2_fma(d_fac, s, acc);
      }

      out_flat[uc] = acc;
    }
    __syncwarp();

    // 1b. Pure modal C_E / C_B E_vol + B_vol (skipped completely if no E and B == 0;
    //     separate E_vol and per-component B_vol passes prevent cross-term absorption,
    //     with exact band-peeled cold paths matching stock on arbitrary wide-span inputs).
    const double *qmem_cell = qmem ? (qmem + cidx * qmem_nc) : nullptr;
    const int b_zero = s_eb.b_zero;
    if (geo.has_E || !b_zero) {
      double *f_s = sw.tmp + 208; // Canonical structured f[112] in sw.tmp[208..319]
      int f_oob = 0;
      int f_nf = 0;
#pragma unroll
      for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
        const int u_canon = (s_idx < 64) ? (s_idx >> 3) : (8 + ((s_idx - 64) >> 2));
        const int c = (s_idx < 64) ? (s_idx & 7) : ((s_idx - 64) & 3);
        const double fv = sw.F_c[colless2_ldg(&gkyl_vc_p2_u_to_vel3[u_canon])][c];
        f_s[s_idx] = fv;
        if (!colless2_in_safe_band(fv)) {
          f_oob = 1;
        }
        if (!colless2_is_finite(fv)) {
          f_nf = 1;
        }
      }
      const bool f_in_band = !__any_sync(0xffffffffu, f_oob);
      const bool f_has_nf = __any_sync(0xffffffffu, f_nf);
      __syncwarp();

      if (geo.has_E && qmem_cell != nullptr) {
#pragma unroll 1
        for (int d = 0; d < 3; ++d) {
          const double *q_src = qmem_cell + d * 8;
          int nz = 0;
          int nf = 0;
          int oob = 0;
          if (lane < 8) {
            const double v = q_src[lane];
            const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
            if ((bits & 0x7fffffffffffffffULL) != 0ULL) {
              nz = 1;
            }
            if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
              nf = 1;
            }
            if (!colless2_in_modal_safe_band(v)) {
              oob = 1;
            }
          }
          const int any_nz = __any_sync(0xffffffffu, nz);
          const int any_nf = __any_sync(0xffffffffu, nf);
          const int any_oob = __any_sync(0xffffffffu, oob);
          if (!any_nz && !f_has_nf) {
            continue;
          }
          const double rdx_d = geo.rdx[2 + d];
          const double jv_d = sw.jv[d];
          const bool e_hot = (!any_oob) && f_in_band && colless2_in_safe_band_nz(rdx_d) &&
                             (jv_d > 0.0) && colless2_in_safe_band_nz(jv_d);
          const bool ej_has_nf = !colless2_is_finite_nonzero(rdx_d) || !(jv_d > 0.0) ||
                                 !colless2_is_finite_nonzero(jv_d);
          if (e_hot || any_nf || ej_has_nf) {
            gkyl_vc_p2_build_cg_8x8_lane(lane, q_src, sw.tmp, 9);
            __syncwarp();
            const double e_sc = e_hot ? (rdx_d * sw.jv_inv[d]) :
                                        ((jv_d == 1.0) ? rdx_d : (rdx_d / jv_d));
            // Pass 1: r = 0..3 (u_out < 8, a = 0..7) -> 32 outputs, 1 per lane.
            {
              const int r = lane >> 3;
              const int a = lane & 7;
              const int u_out = colless2_ldg(&gkyl_vc_p2_md0_up[d][r]);
              const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
              const double cf = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][r]);
              const double *ce_row = sw.tmp + a * 9;
              const double *f_src = f_s + u_src * 8;
              double dot = 0.0;
#pragma unroll
              for (int c = 0; c < 8; ++c) {
                dot = colless2_fma(ce_row[c], f_src[c], dot);
              }
              const int v_out = colless2_ldg(&gkyl_vc_p2_u_to_vel3[u_out]);
              sw.Out_u[v_out][a] = colless2_fma(cf, dot, sw.Out_u[v_out][a]);
            }
            // Pass 2: r = 4..11 (u_out >= 8, a = 0..3) -> 32 outputs, 1 per lane.
            {
              const int r = 4 + (lane >> 2);
              const int a = lane & 3;
              const int u_out = colless2_ldg(&gkyl_vc_p2_md0_up[d][r]);
              const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
              const double cf = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][r]);
              const double *ce_row = sw.tmp + a * 9;
              double dot = 0.0;
              if (u_src < 8) {
                const double *f_src = f_s + u_src * 8;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  dot = colless2_fma(ce_row[c], f_src[c], dot);
                }
              } else {
                const double *f_src = f_s + 64 + (u_src - 8) * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  dot = colless2_fma(ce_row[c], f_src[c], dot);
                }
              }
              const int v_out = colless2_ldg(&gkyl_vc_p2_u_to_vel3[u_out]);
              sw.Out_u[v_out][a] = colless2_fma(cf, dot, sw.Out_u[v_out][a]);
            }
            __syncwarp();
          } else {
            colless2_evol_band_peeled_dir<true>(
              lane, d, geo, q_src, jv_d, sw.jv_inv[d], f_s, sw.tmp, &sw.Out_u[0][0]
            );
          }
        }
      }

      if (!b_zero && qmem_cell != nullptr) {
#pragma unroll 1
        for (int m = 0; m < 3; ++m) {
          const double *b_src = qmem_cell + 24 + m * 8;
          int nz = 0;
          int nf = 0;
          int oob = 0;
          if (lane < 8) {
            const double v = b_src[lane];
            const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
            if ((bits & 0x7fffffffffffffffULL) != 0ULL) {
              nz = 1;
            }
            if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
              nf = 1;
            }
            if (!colless2_in_modal_safe_band(v)) {
              oob = 1;
            }
          }
          const int any_nz = __any_sync(0xffffffffu, nz);
          const int any_nf = __any_sync(0xffffffffu, nf);
          const int any_oob = __any_sync(0xffffffffu, oob);
          if (!any_nz) {
            continue;
          }
          const int ax_a = (m == 0) ? 1 : ((m == 1) ? 2 : 0);
          const int ax_b = (m == 0) ? 2 : ((m == 1) ? 0 : 1);
          const double r_a = geo.rdx[2 + ax_a];
          const double r_b = geo.rdx[2 + ax_b];
          const double jv_m = sw.jv[m];
          const bool b_hot =
            (!any_oob) && f_in_band && colless2_in_safe_band(r_a) && colless2_in_safe_band(r_b) &&
            colless2_in_safe_band(jv_m) && colless2_in_safe_band(hamil_c[1 + ax_a]) &&
            colless2_in_safe_band(hamil_c[1 + ax_b]) && colless2_in_safe_band(hamil_c[7 + ax_a]) &&
            colless2_in_safe_band(hamil_c[7 + ax_b]);
          const bool scale_nf = !colless2_is_finite_nonzero(r_a) ||
                                !colless2_is_finite_nonzero(r_b) ||
                                !colless2_is_finite_nonzero(jv_m);
          if (b_hot || any_nf || scale_nf) {
#pragma unroll
            for (int idx = lane; idx < 80; idx += COLLESS2_WARP_SIZE) {
              const int u = idx >> 2;
              const int c = idx & 3;
              sw.tmp[68 + c * 20 + u] = f_s[colless2_struct_idx(u, c)];
            }
            if (lane == 0) {
              int bvol_shift_unused = 0;
              colless2_bvol_prep_h(
                m, r_a, r_b, jv_m, hamil_c + 1, hamil_c + 7, b_hot ? 0 : INT_MIN, b_hot,
                sw.tmp + 148, sw.tmp + 151, bvol_shift_unused
              );
            }
            __syncwarp();
            if (lane < 4) {
              gkyl_vc_p2_eval_ub_col(
                m, sw.tmp + 68 + lane * 20, 0, sw.tmp + 148, sw.tmp + 151, sw.tmp + lane * 17
              );
            }
            __syncwarp();
            if (lane >= 4 && lane < 8) {
              double f8[8];
#pragma unroll
              for (int u = 0; u < 8; ++u) {
                f8[u] = f_s[u * 8 + lane];
              }
              gkyl_vc_p2_eval_ub_col(m, f8, 1, sw.tmp + 148, sw.tmp + 151, sw.tmp + lane * 17);
            }
            __syncwarp();
            // Build C_B[m] directly into sw.tmp[136..207] (disjoint from S_B in 0..135 & f_s in 208..319).
            gkyl_vc_p2_build_cg_8x8_lane(lane, b_src, sw.tmp + 136, 9);
            __syncwarp();
#pragma unroll 1
            for (int idx = lane; idx < 92; idx += COLLESS2_WARP_SIZE) {
              const int r = (idx < 48) ? (idx >> 3) : (6 + ((idx - 48) >> 2));
              const int a = (idx < 48) ? (idx & 7) : ((idx - 48) & 3);
              const int u_out = colless2_ldg(&gkyl_vc_p2_ub_rows[m][r]);
              const double *cb_row = sw.tmp + 136 + a * 9;
              double dot = 0.0;
#pragma unroll 1
              for (int c = 0; c < 8; ++c) {
                dot = colless2_fma(sw.tmp[c * 17 + r], cb_row[c], dot);
              }
              const int v_out = colless2_ldg(&gkyl_vc_p2_u_to_vel3[u_out]);
              sw.Out_u[v_out][a] += dot;
            }
            __syncwarp();
          } else {
            colless2_bvol_band_peeled_struct<true>(
              lane, m, geo, b_src, &sw.jv[m], hamil_c + 1, hamil_c + 7, f_s, sw.tmp, &sw.Out_u[0][0]
            );
          }
        }
      }
      __syncwarp();
    }
  }

  // --------------------------------------------------------------------------
  // 2. Configuration-space streaming: surfx & surfy (upwind neighbor only)
  // --------------------------------------------------------------------------
  double cfl_tot = 0.0;
#pragma unroll 1
  for (int d = 0; d < 2; ++d) {
    const int t = 1 - d;
    const int ic_d = (d == 0) ? ix : iy;
    const int iv_d = (d == 0) ? ivx : ivy;
    const bool is_lo_zf = (geo.zero_flux_flags[d] != 0) && (ic_d == 0);
    const bool is_hi_zf = (geo.zero_flux_flags[d + 5] != 0) && (ic_d == geo.shape[d] - 1);
    if (is_lo_zf && is_hi_zf) {
      continue;
    }
    const bool is_bnd = is_lo_zf || is_hi_zf;
    const int edge = is_lo_zf ? -1 :
                                1; // Fixes stock hyper_dg_cu.cu:64 edge=-1 bug when shape[d]==1.

    const long pidx_l = pidx_c - geo.f_stride[d];
    const long pidx_r = pidx_c + geo.f_stride[d];
    const long pidx_edge = (edge == -1) ? pidx_r : pidx_l;

    // Exact skip_cell_thresh check matching dg_vlasov_priv.h surf / boundary_surf.
    if (geo.skip_thresh > 0.0) {
      bool skip = false;
      if (is_bnd) {
        double fe0 = fin[pidx_edge * fin_nc];
        skip = (fabs(fe0) < geo.skip_thresh && fabs(fc_mode0) < geo.skip_thresh);
      } else {
        double fl0 = fin[pidx_l * fin_nc];
        double fr0 = fin[pidx_r * fin_nc];
        skip =
          (fabs(fl0) < geo.skip_thresh && fabs(fc_mode0) < geo.skip_thresh &&
           fabs(fr0) < geo.skip_thresh);
      }
      if (skip) {
        continue;
      }
    }

    const double wv = geo.grid_lower_v[d] + (geo.lower_v[d] + iv_d - 0.5) * geo.dxv[2 + d];
    const bool wv_pos = (wv > 0.0);

    // Load ONLY the upwind neighbor when needed (0 loads for outgoing boundary faces).
    bool need_nb = true;
    long pidx_nb = pidx_l;
    double jpos_nb_inv = s_jpos_inv[d][0];
    if (is_bnd) {
      if (edge == -1) {
        need_nb = !wv_pos;
        pidx_nb = pidx_r;
        jpos_nb_inv = s_jpos_inv[d][2];
      } else {
        need_nb = wv_pos;
        pidx_nb = pidx_l;
        jpos_nb_inv = s_jpos_inv[d][0];
      }
    } else {
      pidx_nb = wv_pos ? pidx_l : pidx_r;
      jpos_nb_inv = wv_pos ? s_jpos_inv[d][0] : s_jpos_inv[d][2];
    }

    // Load neighbor into sw.tmp[0..159] unpacked (u*8 + c) when needed.
    double *fnb_flat = sw.tmp;
    if (need_nb) {
#pragma unroll
      for (int i = lane; i < 160; i += COLLESS2_WARP_SIZE) {
        fnb_flat[i] = 0.0;
      }
      __syncwarp();
      const double *f_nb_ptr = fin + pidx_nb * fin_nc;
#pragma unroll
      for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
        fnb_flat[colless2_ldg(&c_m_to_uc[m])] = f_nb_ptr[m];
      }
      __syncwarp();
    }

    // Evaluate upwind face values fUpwind_l[pt*20 + u] and fUpwind_r[pt*20 + u] in sw.tmp[160..279].
    double *fup_l = sw.tmp + 160;
    double *fup_r = sw.tmp + 220;
    const double jv_d_inv = sw.jv_inv[d];
    const double inv_jc = s_jpos_inv[d][1] * jv_d_inv;
    const double inv_jnb = jpos_nb_inv * jv_d_inv;

    for (int idx_s = lane; idx_s < 60; idx_s += COLLESS2_WARP_SIZE) {
      int pt = idx_s / 20;
      int u = idx_s - pt * 20;
      int nconf = colless2_u_nconf(u);
      int c0 = (d == 0) ? colless2_deg_to_c(0, pt) : colless2_deg_to_c(pt, 0);
      int c1 = (d == 0) ? colless2_deg_to_c(1, pt) : colless2_deg_to_c(pt, 1);
      int c2 = (d == 0) ? colless2_deg_to_c(2, pt) : colless2_deg_to_c(pt, 2);

      double vl = 0.0, vr = 0.0;
      if (c0 >= 0 && c0 < nconf) {
        double ev_c1 = wv_pos ? COLLESS2_C1 : -COLLESS2_C1;
        auto eval_side = [&](const double *arr_u) -> double {
          double res = COLLESS2_C0 * arr_u[c0];
          if (c1 >= 0 && c1 < nconf) {
            res = colless2_fma(ev_c1, arr_u[c1], res);
          }
          if (c2 >= 0 && c2 < nconf) {
            res = colless2_fma(COLLESS2_C2, arr_u[c2], res);
          }
          return res;
        };

        if (is_bnd) {
          if (edge == -1) {
            vr = wv_pos ? (eval_side(sw.F_c[u]) * inv_jc) : (eval_side(fnb_flat + u * 8) * inv_jnb);
          } else {
            vl = wv_pos ? (eval_side(fnb_flat + u * 8) * inv_jnb) : (eval_side(sw.F_c[u]) * inv_jc);
          }
        } else {
          if (wv_pos) {
            vl = eval_side(fnb_flat + u * 8) * inv_jnb;
            vr = eval_side(sw.F_c[u]) * inv_jc;
          } else {
            vl = eval_side(sw.F_c[u]) * inv_jc;
            vr = eval_side(fnb_flat + u * 8) * inv_jnb;
          }
        }
      }
      fup_l[idx_s] = vl;
      fup_r[idx_s] = vr;
    }
    __syncwarp();

    // Multiply by sc * dH/dv_d (folding geo.rdx[d] with dv1_d * h) and scatter into Out_u[u][c].
    const double dv1_d = geo.rdx[2 + d];
    const double sc = geo.rdx[d];
    const double md = colless2_safe_mul4(sc, dv1_d, hamil_c[1 + d], COLLESS2_SQRT_3_8);
    const double m01 = colless2_safe_mul4(sc, dv1_d, hamil_c[7 + d], COLLESS2_MV_X01);
    const double m12 = colless2_safe_mul4(sc, dv1_d, hamil_c[7 + d], COLLESS2_MV_X12);
#pragma unroll 1
    for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
      int uc = colless2_ldg(&c_m_to_uc[m]);
      int u = uc >> 3;
      int c = uc & 7;
      int pd = colless2_c_deg_d(c, d);
      int pt = colless2_c_deg_d(c, t);
      int pv0 = colless2_ldg(&c_u_deg[u][0]), pv1 = colless2_ldg(&c_u_deg[u][1]),
          pv2 = colless2_ldg(&c_u_deg[u][2]);
      int pvd = (d == 0) ? pv0 : pv1;

      int base_pt = pt * 20;
      double gl = md * fup_l[base_pt + u];
      double gr = md * fup_r[base_pt + u];
      if (pvd == 0) {
        int u_hi = (d == 0) ? colless2_ldg(&c_deg_to_u[1][pv1][pv2]) :
                              colless2_ldg(&c_deg_to_u[pv0][1][pv2]);
        if (u_hi >= 0) {
          gl = colless2_fma(m01, fup_l[base_pt + u_hi], gl);
          gr = colless2_fma(m01, fup_r[base_pt + u_hi], gr);
        }
      } else if (pvd == 1) {
        int u_lo = (d == 0) ? colless2_ldg(&c_deg_to_u[0][pv1][pv2]) :
                              colless2_ldg(&c_deg_to_u[pv0][0][pv2]);
        if (u_lo >= 0) {
          gl = colless2_fma(m01, fup_l[base_pt + u_lo], gl);
          gr = colless2_fma(m01, fup_r[base_pt + u_lo], gr);
        }
        int u_hi = (d == 0) ? colless2_ldg(&c_deg_to_u[2][pv1][pv2]) :
                              colless2_ldg(&c_deg_to_u[pv0][2][pv2]);
        if (u_hi >= 0) {
          gl = colless2_fma(m12, fup_l[base_pt + u_hi], gl);
          gr = colless2_fma(m12, fup_r[base_pt + u_hi], gr);
        }
      } else {
        int u_lo = (d == 0) ? colless2_ldg(&c_deg_to_u[1][pv1][pv2]) :
                              colless2_ldg(&c_deg_to_u[pv0][1][pv2]);
        if (u_lo >= 0) {
          gl = colless2_fma(m12, fup_l[base_pt + u_lo], gl);
          gr = colless2_fma(m12, fup_r[base_pt + u_lo], gr);
        }
      }

      double ev_l = (pd == 0) ? COLLESS2_C0 : ((pd == 1) ? -COLLESS2_C1 : COLLESS2_C2);
      double ev_r = (pd == 0) ? COLLESS2_C0 : ((pd == 1) ? COLLESS2_C1 : COLLESS2_C2);
      out_flat[uc] += ev_l * gl - ev_r * gr;
    }
    __syncwarp();

    if (!is_bnd && lane == 0) {
      cfl_tot += fabs(colless2_safe_hvol_fac(
        sc, s_jpos_inv[d][1], dv1_d, sw.jv[d], jv_d_inv, hamil_c[1 + d],
        COLLESS2_CONF_CFL_FAC * COLLESS2_SQRT_3
      ));
    }
  }

  // --------------------------------------------------------------------------
  // 3. Velocity-space surface terms: ho_surfv{x,y,z} from vel_flux_surf
  // --------------------------------------------------------------------------
  double *m_l_flat = sw.tmp; // 64 doubles: [8][8]
  double *m_r_flat = sw.tmp + 64; // 64 doubles: [8][8]

#pragma unroll 1
  for (int d = 0; d < 3; ++d) {
    const int iv_d = (d == 0) ? ivx : ((d == 1) ? ivy : ivz);
    const bool at_lo = (iv_d == 0);
    const bool at_hi = (iv_d == geo.shape[2 + d] - 1);
    if (at_lo && at_hi) {
      continue;
    }

    // Exact skip_cell_thresh check matching dg_vlasov_priv.h.
    if (geo.skip_thresh > 0.0) {
      bool skip = false;
      if (at_lo) {
        double fr0 = fin[(pidx_c + geo.f_stride[2 + d]) * fin_nc];
        skip = (fabs(fr0) < geo.skip_thresh && fabs(fc_mode0) < geo.skip_thresh);
      } else if (at_hi) {
        double fl0 = fin[(pidx_c - geo.f_stride[2 + d]) * fin_nc];
        skip = (fabs(fl0) < geo.skip_thresh && fabs(fc_mode0) < geo.skip_thresh);
      } else {
        double fl0 = fin[(pidx_c - geo.f_stride[2 + d]) * fin_nc];
        double fr0 = fin[(pidx_c + geo.f_stride[2 + d]) * fin_nc];
        skip =
          (fabs(fl0) < geo.skip_thresh && fabs(fc_mode0) < geo.skip_thresh &&
           fabs(fr0) < geo.skip_thresh);
      }
      if (skip) {
        continue;
      }
    }

    // Zero M_l[64] and M_r[64] (4 doubles/lane).
#pragma unroll
    for (int i = lane; i < 128; i += COLLESS2_WARP_SIZE) {
      sw.tmp[i] = 0.0;
    }
    __syncwarp();

    // Unpack vel_flux_surf lower & upper faces, removing Cw/Vw diagonal scaling.
    if (!at_lo) {
      const double *fl_src = vel_flux_surf + vf_idx * vf_nc + 48 * d;
      int a0 = colless2_ldg(&c_ka[lane]), b0 = colless2_ldg(&c_kb[lane]);
      m_l_flat[a0 * 8 + b0] =
        fl_src[lane] * (colless2_ldg(&c_s_diag_inv[a0]) * colless2_ldg(&c_s_diag_inv[b0]));
      if (lane < 16) {
        int k = lane + 32;
        int a1 = colless2_ldg(&c_ka[k]), b1 = colless2_ldg(&c_kb[k]);
        m_l_flat[a1 * 8 + b1] =
          fl_src[k] * (colless2_ldg(&c_s_diag_inv[a1]) * colless2_ldg(&c_s_diag_inv[b1]));
      }
    }
    if (!at_hi) {
      const long vf_idx_r = vf_idx + geo.vf_stride[2 + d];
      const double *fr_src = vel_flux_surf + vf_idx_r * vf_nc + 48 * d;
      int a0 = colless2_ldg(&c_ka[lane]), b0 = colless2_ldg(&c_kb[lane]);
      m_r_flat[a0 * 8 + b0] =
        fr_src[lane] * (colless2_ldg(&c_s_diag_inv[a0]) * colless2_ldg(&c_s_diag_inv[b0]));
      if (lane < 16) {
        int k = lane + 32;
        int a1 = colless2_ldg(&c_ka[k]), b1 = colless2_ldg(&c_kb[k]);
        m_r_flat[a1 * 8 + b1] =
          fr_src[k] * (colless2_ldg(&c_s_diag_inv[a1]) * colless2_ldg(&c_s_diag_inv[b1]));
      }
    }
    __syncwarp();

    const double sc = geo.rdx[2 + d];
#pragma unroll
    for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
      int uc = colless2_ldg(&c_m_to_uc[m]);
      int u = uc >> 3;
      int c = uc & 7;
      int b = colless2_ldg(&c_u_to_b[d][u]);
      int pd = colless2_ldg(&c_u_deg[u][d]);
      double ev_l = (pd == 0) ? COLLESS2_C0 : ((pd == 1) ? -COLLESS2_C1 : COLLESS2_C2);
      double ev_r = (pd == 0) ? COLLESS2_C0 : ((pd == 1) ? COLLESS2_C1 : COLLESS2_C2);
      double ml = m_l_flat[c * 8 + b];
      double mr = m_r_flat[c * 8 + b];
      out_flat[uc] = colless2_fma(sc, ev_l * ml - ev_r * mr, out_flat[uc]);
    }
    __syncwarp();
  }

  // --------------------------------------------------------------------------
  // 4. Coalesced single-pass global writeback to rhs and cflrate
  // --------------------------------------------------------------------------
  double *rhs_cell = rhs + rhs_idx * rhs_nc;
  if (geo.overwrite_rhs) {
#pragma unroll
    for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
      rhs_cell[m] = out_flat[colless2_ldg(&c_m_to_uc[m])];
    }
  } else {
#pragma unroll
    for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
      rhs_cell[m] += out_flat[colless2_ldg(&c_m_to_uc[m])];
    }
  }

  if (lane == 0) {
    cflrate[pidx_c * cfl_nc] += cfl_tot;
  }
}

// ============================================================================
// Fused 2x2 (ivx, ivy) tile sweeping ivz (3-barrier CTA protocol).
// Stage 4A portable core:
//   - Contiguous structured CANON_VEL_DEGS (64 + 48) SMEM layout (unpacked once on fin load,
//     repacked once on rhs store; zero phase_idx / pm_s / pm_m lookups inside the ivz sweep).
//   - Phase-0 symmetric conf triple-product matrices C_E[3][8][9] & C_B[3][8][9], per-component
//     bitwise b_mask, and IEEE exponent-0x7ff eb_has_nonfinite check.
//   - Pure modal C_E / C_B E_vol + B_vol (zero F_nod[20][17] SMEM, per-component B_m skipping).
//   - Exact constant-sign modal velocity-face collapse via 16-lane GL4 corner sign/CFL test
//     (with outgoing external f_ext load skip when geo.skip_thresh <= 0.0) + exact 256-node
//     fallback for mixed-sign / non-finite E/B faces.
//   - Compile-time bit-op dH/dv neighbors, 48-thread disjoint conf_surf_xy, and (a, b)-native
//     48-thread velocity-face scatter combining prev_fz + vz_up in a single pass.
// ============================================================================
// Exact bit-op dH/dv_d neighbor velocity modes (u01 for p<->1, u12 for 1<->2) in CANON_VEL_DEGS.
__device__ __forceinline__ void
colless2_canon_vel_nb(int d, int u, int &u01, int &u12)
{
  if (d == 0) {
    u01 = (u < 8) ? (u ^ 4) : ((u >= 12) ? ((u < 16) ? (u + 4) : (u - 4)) : -1);
    u12 = (u >= 4 && u < 12) ? (u ^ 12) : -1;
  } else {
    u01 = (u < 12) ? (u ^ 1) : ((u & 1) ? (u ^ 2) : -1);
    u12 = ((u < 8) && (u & 1)) ? (u + 11) : ((u >= 12 && !(u & 1)) ? (u - 11) : -1);
  }
}

struct colless2_fused_eb_smem {
  double E[3][16];
  double B[3][16];
  double C_E[3][8][9];
  double C_B[3][8][9];
  double E_scale[3];
  double B_scale[3];
  const double *qmem_cell;
  int E_exp[3];
  int B_exp[3];
  int b_mask;
  int b_zero;
  int eb_has_nonfinite;
  int eb_nf_mask;
  int eb_safe_mask;
  int eb_wide_mask;
};

struct colless2_fused_warp_smem {
  double Out[112];
  double prev_fz[48];
  double m1i[24];
  // Reused across:
  //  - Phase 0 out-of-band C_E/C_B normalization: buf[0..7] (warp-private, dead before B0)
  //  - pure modal B_vol: S_B[17][9] = 153 doubles (h0/h1 in 148..153)
  //  - conf_surf_xy: fnb[112] -> fup_l[48] + fup_r[48] = 96 doubles
  //  - vel_face const-sign: f_ext[112] -> F_up[8][9] (72) + F_X[8][9] (72) = 144 doubles
  //  - vel_face mixed-sign: f_ext[112] -> Fl_cb[8][9] (72) + Fr_cb[8][9] (72) = 144 doubles
  //                         -> T[8][17] (136) -> m_out[48]
  double buf[154];
  double h_lin[3];
  double h_quad[3];
  double jv_inv[3];
  double prev_fz_cfl;
  double prev_fz_fl0;
  double cfl_tot;
  long pidx_xy;
  long rhs_xy;
  long vidx_xy;
  long hidx_xy;
  int ivx;
  int ivy;
  uint8_t skip_v_mask;
  uint8_t flags; // bit0=valid_w, bit1=has_x_partner, bit2=has_y_partner
  uint8_t fmeta; // bit0..1=fdir, bit2=is_lower, bit3=add_cfl
  uint8_t pad;
};

struct colless2_fused_smem {
  struct colless2_fused_eb_smem eb;
  double jpos_inv[2][3];
  double F_buf[2][COLLESS2_WARPS_PER_BLOCK][112];
  double iface_x[2][48];
  double iface_y[2][48];
  double icfl_x[2];
  double icfl_y[2];
  long cidx;
  int ix;
  int iy;
  struct colless2_fused_warp_smem warp[COLLESS2_WARPS_PER_BLOCK];
};

// Warp-cooperative builder for symmetric 8x8 conf triple-product matrix C_g[8][9] with exact
// power-of-2 exponent separation on finite out-of-band modal fields.
//   - Inactive / all-zero: zeroes C_g, sets *exp_dst = 0.
//   - Normal in-band [-205, +205]: builds raw C_g directly, sets *exp_dst = 0.
//   - Non-finite (Inf/NaN): builds raw C_g directly, sets *exp_dst = INT_MIN.
//   - Finite out-of-band: rescales src[0..7] by 2^(-q_exp) into warp_buf[0..7] using midpoint
//     centering clamped to e_max - q_exp <= max_hi (450 for E, 330 for B) so co-present wide-span
//     modes stay strictly normal without overflowing C_g @ f_scaled or C_B @ S_B_scaled.
__device__ __forceinline__ void
colless2_fused_build_cg_scaled(
  int lane, bool active, const double *__restrict__ src, double *__restrict__ cg_dst,
  int *__restrict__ exp_dst, double *__restrict__ warp_buf, int max_hi = 450
)
{
  int nz = 0;
  int nf = 0;
  int oob = 0;
  double v = 0.0;
  if (active && lane < 8) {
    v = src[lane];
    const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
    if ((bits & 0x7fffffffffffffffULL) != 0ULL) {
      nz = 1;
    }
    if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
      nf = 1;
    }
    if (!colless2_in_modal_safe_band(v)) {
      oob = 1;
    }
  }
  const int any_nz = __any_sync(0xffffffffu, nz);
  if (!any_nz) {
#pragma unroll
    for (int i = lane; i < 72; i += COLLESS2_WARP_SIZE) {
      cg_dst[i] = 0.0;
    }
    if (lane == 0) {
      *exp_dst = 0;
    }
    return;
  }
  const int any_nf = __any_sync(0xffffffffu, nf);
  const int any_oob = __any_sync(0xffffffffu, oob);
  if (!any_oob || any_nf) {
    gkyl_vc_p2_build_cg_8x8_lane(lane, src, cg_dst, 9);
    if (lane == 0) {
      *exp_dst = any_nf ? INT_MIN : 0;
    }
    return;
  }
  int emax = -1075;
  int emin = 1024;
  if (lane < 8 && nz) {
    int ec = 0;
    (void)colless2_norm_split(v, ec);
    emax = ec;
    emin = ec;
  }
  emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 4));
  emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
  emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
  emax = __shfl_sync(0xffffffffu, emax, 0);
  emin = min(emin, __shfl_xor_sync(0xffffffffu, emin, 4));
  emin = min(emin, __shfl_xor_sync(0xffffffffu, emin, 2));
  emin = min(emin, __shfl_xor_sync(0xffffffffu, emin, 1));
  emin = __shfl_sync(0xffffffffu, emin, 0);
  const int mid = (emax + emin) / 2;
  const int q_exp = (emax - max_hi > mid) ? (emax - max_hi) : mid;
  if (lane < 8) {
    warp_buf[lane] = colless2_ldexp_exact(v, -q_exp);
  }
  __syncwarp();
  gkyl_vc_p2_build_cg_8x8_lane(lane, warp_buf, cg_dst, 9);
  __syncwarp();
  if (lane == 0) {
    *exp_dst = q_exp;
  }
}

// Phase-0 CTA-cooperative load of E/B nodal tables, raw modal L1 scales (E_scale/B_scale),
// exact 3-bit b_mask, IEEE exponent-0x7ff non-finite flag, and exponent-separated symmetric
// 8x8 conf triple-product matrices C_E[3][8][9] & C_B[3][8][9] (+ E_exp[3], B_exp[3]).
// Must be followed by CTA barrier B0 (__syncthreads()) before any warp reads s_eb.
__device__ __forceinline__ void
colless2_fused_load_eb_cta(
  int warp_id, int lane, const struct colless2_geom &geo, const double *__restrict__ qmem_cell,
  struct colless2_fused_eb_smem &s_eb, double *__restrict__ warp_buf
)
{
  if (warp_id == 0) {
    int e_nf = 0;
    int b_nf = 0;
    int b_nz = 0;
    int e_oob = 0;
    int b_oob = 0;
    if (qmem_cell != nullptr && lane < 24) {
      if (geo.has_E) {
        double ev = qmem_cell[lane];
        unsigned long long ebits = (unsigned long long)__double_as_longlong(ev);
        if ((ebits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
          e_nf = 1;
        }
        if (!colless2_in_modal_safe_band(ev)) {
          e_oob = 1;
        }
      }
      if (geo.has_B) {
        double bv = qmem_cell[24 + lane];
        unsigned long long bbits = (unsigned long long)__double_as_longlong(bv);
        if ((bbits & 0x7fffffffffffffffULL) != 0ULL) {
          b_nz = 1;
        }
        if ((bbits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
          b_nf = 1;
        }
        if (!colless2_in_modal_safe_band(bv)) {
          b_oob = 1;
        }
      }
    }
    unsigned e_nf_ballot = __ballot_sync(0xffffffffu, e_nf != 0);
    unsigned b_nf_ballot = __ballot_sync(0xffffffffu, b_nf != 0);
    unsigned b_ballot = __ballot_sync(0xffffffffu, b_nz != 0);
    unsigned e_oob_ballot = __ballot_sync(0xffffffffu, e_oob != 0);
    unsigned b_oob_ballot = __ballot_sync(0xffffffffu, b_oob != 0);
    int b_mask = ((b_ballot & 0x0000ffu) ? 1 : 0) | ((b_ballot & 0x00ff00u) ? 2 : 0) |
                 ((b_ballot & 0xff0000u) ? 4 : 0);
    int eb_nf_mask = ((e_nf_ballot & 0x0000ffu) ? 1 : 0) | ((e_nf_ballot & 0x00ff00u) ? 2 : 0) |
                     ((e_nf_ballot & 0xff0000u) ? 4 : 0) | ((b_nf_ballot & 0x0000ffu) ? 8 : 0) |
                     ((b_nf_ballot & 0x00ff00u) ? 16 : 0) | ((b_nf_ballot & 0xff0000u) ? 32 : 0);
    int eb_safe_mask =
      (((e_oob_ballot & 0x0000ffu) == 0u) ? 1 : 0) | (((e_oob_ballot & 0x00ff00u) == 0u) ? 2 : 0) |
      (((e_oob_ballot & 0xff0000u) == 0u) ? 4 : 0) | (((b_oob_ballot & 0x0000ffu) == 0u) ? 8 : 0) |
      (((b_oob_ballot & 0x00ff00u) == 0u) ? 16 : 0) | (((b_oob_ballot & 0xff0000u) == 0u) ? 32 : 0);
    int eb_wide_mask = 0;
    if ((e_oob_ballot | b_oob_ballot) != 0u) {
      int e_hi = -1075;
      int e_lo = 1024;
      int b_hi = -1075;
      int b_lo = 1024;
      if (qmem_cell != nullptr && lane < 24) {
        if (geo.has_E) {
          const double ev = qmem_cell[lane];
          if (colless2_is_finite_nonzero(ev)) {
            int ec = 0;
            (void)colless2_norm_split(ev, ec);
            e_hi = ec;
            e_lo = ec;
          }
        }
        if (geo.has_B) {
          const double bv = qmem_cell[24 + lane];
          if (colless2_is_finite_nonzero(bv)) {
            int bc = 0;
            (void)colless2_norm_split(bv, bc);
            b_hi = bc;
            b_lo = bc;
          }
        }
      }
#pragma unroll
      for (int mask = 4; mask >= 1; mask >>= 1) {
        e_hi = max(e_hi, __shfl_xor_sync(0xffffffffu, e_hi, mask));
        e_lo = min(e_lo, __shfl_xor_sync(0xffffffffu, e_lo, mask));
        b_hi = max(b_hi, __shfl_xor_sync(0xffffffffu, b_hi, mask));
        b_lo = min(b_lo, __shfl_xor_sync(0xffffffffu, b_lo, mask));
      }
      const bool is_grp_head = (lane == 0 || lane == 8 || lane == 16);
      const unsigned ew_bal = __ballot_sync(0xffffffffu, is_grp_head && (e_hi - e_lo > 450));
      const unsigned bw_bal = __ballot_sync(0xffffffffu, is_grp_head && (b_hi - b_lo > 330));
      eb_wide_mask = (((ew_bal & 0x000001u) ? 1 : 0) | ((ew_bal & 0x000100u) ? 2 : 0) |
                      ((ew_bal & 0x010000u) ? 4 : 0) | ((bw_bal & 0x000001u) ? 8 : 0) |
                      ((bw_bal & 0x000100u) ? 16 : 0) | ((bw_bal & 0x010000u) ? 32 : 0)) &
                     ~eb_nf_mask;
    }
    if (lane == 0) {
      s_eb.qmem_cell = qmem_cell;
      s_eb.b_mask = b_mask;
      s_eb.b_zero = (b_mask == 0) ? 1 : 0;
      s_eb.eb_has_nonfinite = (eb_nf_mask != 0) ? 1 : 0;
      s_eb.eb_nf_mask = eb_nf_mask;
      s_eb.eb_safe_mask = eb_safe_mask;
      s_eb.eb_wide_mask = eb_wide_mask;
    }

    if (lane < 6) {
      int is_b = (lane >= 3) ? 1 : 0;
      int comp = is_b ? (lane - 3) : lane;
      double *dst = is_b ? s_eb.B[comp] : s_eb.E[comp];
      double *scale_dst = is_b ? &s_eb.B_scale[comp] : &s_eb.E_scale[comp];
      bool active = (qmem_cell != nullptr) &&
                    (is_b ? ((b_mask & (1 << comp)) != 0) : (geo.has_E != 0));
      if (active) {
        double m[8];
        const double *src = qmem_cell + lane * 8;
        double l1 = 0.0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          m[c] = src[c];
          l1 += fabs(m[c]);
        }
        *scale_dst = l1;
        colless2_eval2d_8to16_safe(m, dst);
      } else {
        *scale_dst = 0.0;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          dst[q] = 0.0;
        }
      }
    }
  }

  // Warps 0, 1, 2 build C_E[comp] and C_B[comp] (+ E_exp/B_exp) independently in parallel
  // (zero inter-warp dependencies before B0; each warp uses its own warp_buf[0..7] on cold path).
  if (warp_id < 3) {
    const int comp = warp_id;
    colless2_fused_build_cg_scaled(
      lane, geo.has_E && (qmem_cell != nullptr), qmem_cell ? (qmem_cell + comp * 8) : nullptr,
      &s_eb.C_E[comp][0][0], &s_eb.E_exp[comp], warp_buf, 450
    );
    colless2_fused_build_cg_scaled(
      lane, geo.has_B && (qmem_cell != nullptr), qmem_cell ? (qmem_cell + 24 + comp * 8) : nullptr,
      &s_eb.C_B[comp][0][0], &s_eb.B_exp[comp], warp_buf, 330
    );
  }
}

// Evaluate one side (left: ev1=+C1, right: ev1=-C1) of structured 112-mode f_s into F_cb[c][b].
__device__ __forceinline__ double
colless2_fused_trace_vel_cb(const double *__restrict__ f_s, int dir, int c, int b, double ev1)
{
  if (c >= 4 && b >= 4) {
    return 0.0;
  }
  const int u0 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][0]);
  const int u1 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][1]);
  double v = colless2_fma(
    ev1, f_s[colless2_struct_idx(u1, c)], COLLESS2_C0 * f_s[colless2_struct_idx(u0, c)]
  );
  if (c < 4 && b < 4) {
    const int u2 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][2]);
    v = colless2_fma(COLLESS2_C2, f_s[64 + (u2 - 8) * 4 + c], v);
  }
  return v;
}

// Compute compact 48-mode (a, b)-native orthonormal HO Lax velocity surface flux into m_out[0..47].
// m_out may safely alias sw.buf[0..47]. Returns exact face CFL in lane 0.
// If one side is an external cell, pass nullptr for that SMEM pointer and pass f_ext_glob;
// when const-sign upwind selects the resident side and geo.skip_thresh <= 0.0, f_ext_glob is NOT read!
__device__ __forceinline__ double
colless2_fused_compute_vel_face(
  int lane, int dir, const struct colless2_geom &geo, const struct colless2_fused_eb_smem &eb,
  const double *__restrict__ hamil_r, const double *__restrict__ jvs_l,
  const double *__restrict__ jvs_r, const double *__restrict__ f_l_smem,
  const double *__restrict__ f_r_smem, const double *__restrict__ f_ext_glob,
  double *__restrict__ m_out, struct colless2_fused_warp_smem &sw
)
{
  const int t0 = (dir == 0) ? 1 : 0;
  const int t1 = (dir == 2) ? 1 : 2;
  const int b_pos = (dir == 0) ? 2 : ((dir == 1) ? 0 : 1);
  const int b_neg = (dir == 0) ? 1 : ((dir == 1) ? 2 : 0);
  const int has_bp = (eb.b_mask & (1 << b_pos)) != 0;
  const int has_bn = (eb.b_mask & (1 << b_neg)) != 0;
  const int b_dir_zero = !(has_bp || has_bn);

  // Raw-input safe-band precondition (unbiased exponent e in [-200, +200] for every raw input,
  // modal qmem in [-205, +205]) guarantees zero intermediate underflow, zero subnormals (even
  // under 106-bit FMA cancellation), and zero overflow across v_{p,n}, B*v, a_mid, a_rad, a_scale,
  // a_margin, a_peak+a_margin, C_E/C_B modal fast path, and returned CFL (2.5 * dv1 * amax / j_min
  // in [2^-1014, 2^1011] with amax_ok widened to [-614, +614]).
  const double dv1_dir = geo.rdx[2 + dir];
  const double jvl_dir = jvs_l[4 * dir];
  const double jvr_dir = jvs_r[4 * dir];
  const double cfl_jmin_raw = fmin(jvl_dir, jvr_dir);
  const int req_eb_mask = (1 << dir) | (has_bp ? (8 << b_pos) : 0) | (has_bn ? (8 << b_neg) : 0);
  const bool face_band_ok = colless2_in_safe_band_nz(dv1_dir) && (jvl_dir > 0.0) &&
                            colless2_in_safe_band_nz(jvl_dir) && (jvr_dir > 0.0) &&
                            colless2_in_safe_band_nz(jvr_dir) &&
                            ((eb.eb_safe_mask & req_eb_mask) == req_eb_mask);

  // Critical (#112): dir == 1 (vy) swaps t0/t1 so B_pos = Bx pairs with t1 (vz) and B_neg = Bz with t0 (vx).
  const int axis_p = (dir == 1) ? t1 : t0;
  const int axis_n = (dir == 1) ? t0 : t1;
  double v_p_mid = 0.0, v_p_lin = 0.0, v_n_mid = 0.0, v_n_lin = 0.0;
  bool vel_band_ok = true;
  if (has_bp) {
    const double rdx_p = geo.rdx[2 + axis_p];
    const double jvp = jvs_r[4 * axis_p];
    const double hp_lin = hamil_r[1 + axis_p];
    const double hp_quad = hamil_r[7 + axis_p];
    bool ok_p = colless2_in_safe_band_nz(rdx_p) && (jvp > 0.0) && colless2_in_safe_band_nz(jvp) &&
                colless2_in_safe_band(hp_lin) && colless2_in_safe_band(hp_quad);
    if (ok_p) {
      const double scp = (jvp == 1.0) ? rdx_p : (rdx_p / jvp);
      ok_p = colless2_in_safe_band_nz(scp);
      if (ok_p) {
        v_p_mid = (scp * hp_lin) * GKYL_VC_P2_DH_LIN;
        v_p_lin = (scp * hp_quad) * COLLESS2_THREE_SQRT_5_8;
      }
    }
    vel_band_ok = vel_band_ok && ok_p;
  }
  if (has_bn) {
    const double rdx_n = geo.rdx[2 + axis_n];
    const double jvn = jvs_r[4 * axis_n];
    const double hn_lin = hamil_r[1 + axis_n];
    const double hn_quad = hamil_r[7 + axis_n];
    bool ok_n = colless2_in_safe_band_nz(rdx_n) && (jvn > 0.0) && colless2_in_safe_band_nz(jvn) &&
                colless2_in_safe_band(hn_lin) && colless2_in_safe_band(hn_quad);
    if (ok_n) {
      const double scn = (jvn == 1.0) ? rdx_n : (rdx_n / jvn);
      ok_n = colless2_in_safe_band_nz(scn);
      if (ok_n) {
        v_n_mid = (scn * hn_lin) * GKYL_VC_P2_DH_LIN;
        v_n_lin = (scn * hn_quad) * COLLESS2_THREE_SQRT_5_8;
      }
    }
    vel_band_ok = vel_band_ok && ok_n;
  }
  // Cold out-of-band velocity evaluation (warp-uniform, never taken on normal physics):
  // precompute the 8 exponent-safe nodal dH/dv values into unused sw.buf[144..151] in lane 0
  // (looping over q prevents ptxas from LICM-hoisting gl4_x(lane&3) to the kernel prologue).
  if (!vel_band_ok) {
    if (lane == 0) {
#pragma unroll 1
      for (int side = 0; side < 2; ++side) {
        const bool act = (side == 0) ? (has_bp != 0) : (has_bn != 0);
        const int ax = (side == 0) ? axis_p : axis_n;
        const double rdx_a = act ? geo.rdx[2 + ax] : 0.0;
        const double jv_a = act ? jvs_r[4 * ax] : 1.0;
        const double h1_a = act ? hamil_r[1 + ax] : 0.0;
        const double h7_a = act ? hamil_r[7 + ax] : 0.0;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          sw.buf[144 + side * 4 + q] =
            act ? colless2_safe_dh_dv_node(rdx_a, jv_a, h1_a, h7_a, colless2_gl4_x(q)) : 0.0;
        }
      }
    }
    __syncwarp();
  }

  // Exact 16-lane GL4 corner sign & max|alpha| test (warp-uniform raw modal scale):
  // accepts const_sign != 0 ONLY when ALL raw face inputs lie inside the [-200, +200] safe band
  // ([-205, +205] modal), a_scale != 0, |a_mid| - a_rad > 32 * DBL_EPSILON * a_scale (bounding
  // raw-modal + raw-vel + interval + nodal rounding error unconditionally), and
  // a_margin <= 1e-12 * a_peak.
  double amax_lane = 0.0;
  bool lane_pos = true;
  bool lane_neg = true;
  if (lane < 16) {
    double a_mid = eb.E[dir][lane];
    double bp = has_bp ? eb.B[b_pos][lane] : 0.0;
    double bn = has_bn ? eb.B[b_neg][lane] : 0.0;
    const bool dom_ok = face_band_ok && vel_band_ok && colless2_in_safe_band(a_mid) &&
                        (!has_bp || colless2_in_safe_band(bp)) &&
                        (!has_bn || colless2_in_safe_band(bn));
    if (dom_ok) {
      double a_rad = 0.0;
      double a_scale = eb.E_scale[dir];
      if (!b_dir_zero) {
        a_mid = a_mid + colless2_fma(bp, v_p_mid, -bn * v_n_mid);
        a_rad = GKYL_VC_P2_GL4_XMAX * (fabs(bp * v_p_lin) + fabs(bn * v_n_lin));
        if (has_bp) {
          a_scale += eb.B_scale[b_pos] * (fabs(v_p_mid) + GKYL_VC_P2_GL4_XMAX * fabs(v_p_lin));
        }
        if (has_bn) {
          a_scale += eb.B_scale[b_neg] * (fabs(v_n_mid) + GKYL_VC_P2_GL4_XMAX * fabs(v_n_lin));
        }
      }
      const double a_margin = 32.0 * DBL_EPSILON * a_scale;
      const double a_peak = fabs(a_mid) + a_rad;
      const bool rate_ok = (a_scale != 0.0) && (a_margin <= 1.0e-12 * a_peak);
      lane_pos = (a_mid - a_rad > a_margin) && rate_ok;
      lane_neg = (a_mid + a_rad < -a_margin) && rate_ok;
      amax_lane = a_peak + a_margin;
    } else {
      lane_pos = false;
      lane_neg = false;
    }
  }
  const bool all_pos = (!eb.eb_has_nonfinite) && __all_sync(0xffffffffu, lane_pos);
  const bool all_neg = (!eb.eb_has_nonfinite) && __all_sync(0xffffffffu, lane_neg);
  const int const_sign = all_pos ? 1 : (all_neg ? -1 : 0);

  // Lazy coalesced load of external neighbor f_ext into sw.buf[0..111] ONLY when needed!
  if (f_ext_glob != nullptr) {
    const bool ext_is_left = (f_l_smem == nullptr);
    const bool need_ext = (const_sign == 0) || (geo.skip_thresh > 0.0) ||
                          (ext_is_left ? (const_sign > 0) : (const_sign < 0));
    if (need_ext) {
#pragma unroll
      for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
        sw.buf[colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])] = f_ext_glob[m];
      }
      __syncwarp();
      if (ext_is_left) {
        f_l_smem = sw.buf;
      } else {
        f_r_smem = sw.buf;
      }
    }
  }

  const double jac = jvs_r[4 * t0] * jvs_r[4 * t1];
  // Park cfl_jmin and dv1_dir in unused sw.buf[152..153] so neither stays live across the
  // 256-node DMMA fallback (keeps sm_90 strictly STACK:0). Negative sentinel skips CFL.
  if (lane == 0) {
    bool skip_cfl = false;
    if (geo.skip_thresh > 0.0) {
      skip_cfl = (fabs(f_l_smem[0]) < geo.skip_thresh && fabs(f_r_smem[0]) < geo.skip_thresh);
    }
    sw.buf[152] = skip_cfl ? -1.0 : cfl_jmin_raw;
    sw.buf[153] = dv1_dir;
  }
  double amax_out = 0.0;

  // --------------------------------------------------------------------------
  // Fast Path: Exact constant-sign modal velocity-face collapse (83-98% of faces!)
  //   F_lax = +jac * alpha * F_up  (for BOTH alpha >= 0 [F_up=Fl] and alpha <= 0 [F_up=Fr]!)
  //   M_ortho = jac * (C_mid @ F_up + v_p_lin * C_Bp @ (F_up @ X_p) - v_n_lin * C_Bn @ (F_up @ X_n))
  // --------------------------------------------------------------------------
  if (const_sign != 0) {
#pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
      amax_lane = fmax(amax_lane, __shfl_xor_sync(0xffffffffu, amax_lane, mask));
    }

    const double *f_up = (const_sign > 0) ? f_l_smem : f_r_smem;
    const double ev1 = (const_sign > 0) ? COLLESS2_C1 : -COLLESS2_C1;

    // Evaluate F_up[8][9] in registers first so we can safely overwrite sw.buf[0..71].
    const int c0 = lane >> 3;
    const int b0 = lane & 7;
    const double v0 = colless2_fused_trace_vel_cb(f_up, dir, c0, b0, ev1);
    const int c1 = 4 + ((lane & 15) >> 2);
    const int b1 = (lane < 16) ? (lane & 3) : (4 + (lane & 3));
    const double v1 = (lane < 16) ? colless2_fused_trace_vel_cb(f_up, dir, c1, b1, ev1) : 0.0;
    __syncwarp();
    sw.buf[c0 * 9 + b0] = v0;
    sw.buf[c1 * 9 + b1] = v1;
    __syncwarp();

    // Compute compact 48-entry M_ortho into m_out[0..47].
#if COLLESS2_USE_DMMA
    const int g = lane >> 2;
    const int t = lane & 3;
    double mc0 = 0.0, mc1 = 0.0;
    {
      double a_lo = eb.C_E[dir][g][t];
      double a_hi = eb.C_E[dir][g][t + 4];
      if (!b_dir_zero) {
        if (has_bp) {
          a_lo = colless2_fma(v_p_mid, eb.C_B[b_pos][g][t], a_lo);
          a_hi = colless2_fma(v_p_mid, eb.C_B[b_pos][g][t + 4], a_hi);
        }
        if (has_bn) {
          a_lo = colless2_fma(-v_n_mid, eb.C_B[b_neg][g][t], a_lo);
          a_hi = colless2_fma(-v_n_mid, eb.C_B[b_neg][g][t + 4], a_hi);
        }
      }
      colless2_dmma_m8n8k4(mc0, mc1, a_lo, sw.buf[t * 9 + g], mc0, mc1);
      colless2_dmma_m8n8k4(mc0, mc1, a_hi, sw.buf[(t + 4) * 9 + g], mc0, mc1);
    }
    if (b_dir_zero) {
      __syncwarp();
    } else {
      if (has_bp) {
        if (lane < 8) {
          if (dir == 1) {
            gkyl_vc_p2_apply_X1_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          } else {
            gkyl_vc_p2_apply_X0_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          }
        }
        __syncwarp();
        colless2_dmma_m8n8k4(
          mc0, mc1, v_p_lin * eb.C_B[b_pos][g][t], sw.buf[72 + t * 9 + g], mc0, mc1
        );
        colless2_dmma_m8n8k4(
          mc0, mc1, v_p_lin * eb.C_B[b_pos][g][t + 4], sw.buf[72 + (t + 4) * 9 + g], mc0, mc1
        );
        __syncwarp();
      }
      if (has_bn) {
        if (lane < 8) {
          if (dir == 1) {
            gkyl_vc_p2_apply_X0_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          } else {
            gkyl_vc_p2_apply_X1_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          }
        }
        __syncwarp();
        colless2_dmma_m8n8k4(
          mc0, mc1, -v_n_lin * eb.C_B[b_neg][g][t], sw.buf[72 + t * 9 + g], mc0, mc1
        );
        colless2_dmma_m8n8k4(
          mc0, mc1, -v_n_lin * eb.C_B[b_neg][g][t + 4], sw.buf[72 + (t + 4) * 9 + g], mc0, mc1
        );
        __syncwarp();
      }
    }
    if (g < 4) {
      m_out[g * 8 + 2 * t] = jac * mc0;
      m_out[g * 8 + 2 * t + 1] = jac * mc1;
    } else if (t < 2) {
      m_out[32 + (g - 4) * 4 + 2 * t] = jac * mc0;
      m_out[32 + (g - 4) * 4 + 2 * t + 1] = jac * mc1;
    }
    __syncwarp();
    amax_out = amax_lane;
#else
    // Compute compact 48-entry M_ortho: k0 = lane (a0=0..3, b0=0..7), k1 = lane+32 (a1=4..7, b1=0..3).
    const int a0 = c0;
    const int a1 = 4 + (lane >> 2);
    const int b1_out = lane & 3;
    double acc0 = 0.0;
    double acc1 = 0.0;

    if (b_dir_zero) {
      const double *ce0 = eb.C_E[dir][a0];
      const double *ce1 = (lane < 16) ? eb.C_E[dir][a1] : nullptr;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc0 = colless2_fma(ce0[c], sw.buf[c * 9 + b0], acc0);
        if (lane < 16) {
          acc1 = colless2_fma(ce1[c], sw.buf[c * 9 + b1_out], acc1);
        }
      }
      __syncwarp();
    } else {
      const double *ce0 = eb.C_E[dir][a0];
      const double *cbp0 = eb.C_B[b_pos][a0];
      const double *cbn0 = eb.C_B[b_neg][a0];
      const double *ce1 = (lane < 16) ? eb.C_E[dir][a1] : nullptr;
      const double *cbp1 = (lane < 16) ? eb.C_B[b_pos][a1] : nullptr;
      const double *cbn1 = (lane < 16) ? eb.C_B[b_neg][a1] : nullptr;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        double cm0 = ce0[c];
        if (has_bp) {
          cm0 = colless2_fma(v_p_mid, cbp0[c], cm0);
        }
        if (has_bn) {
          cm0 = colless2_fma(-v_n_mid, cbn0[c], cm0);
        }
        acc0 = colless2_fma(cm0, sw.buf[c * 9 + b0], acc0);
        if (lane < 16) {
          double cm1 = ce1[c];
          if (has_bp) {
            cm1 = colless2_fma(v_p_mid, cbp1[c], cm1);
          }
          if (has_bn) {
            cm1 = colless2_fma(-v_n_mid, cbn1[c], cm1);
          }
          acc1 = colless2_fma(cm1, sw.buf[c * 9 + b1_out], acc1);
        }
      }

      if (has_bp) {
        // Note: reads sw.buf[0..71] (F_up) and writes sw.buf[72..143] (disjoint!).
        if (lane < 8) {
          if (dir == 1) {
            gkyl_vc_p2_apply_X1_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          } else {
            gkyl_vc_p2_apply_X0_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          }
        }
        __syncwarp();
        double d0 = 0.0, d1 = 0.0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          d0 = colless2_fma(cbp0[c], sw.buf[72 + c * 9 + b0], d0);
          if (lane < 16) {
            d1 = colless2_fma(cbp1[c], sw.buf[72 + c * 9 + b1_out], d1);
          }
        }
        acc0 = colless2_fma(v_p_lin, d0, acc0);
        if (lane < 16) {
          acc1 = colless2_fma(v_p_lin, d1, acc1);
        }
        __syncwarp();
      }

      if (has_bn) {
        if (lane < 8) {
          if (dir == 1) {
            gkyl_vc_p2_apply_X0_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          } else {
            gkyl_vc_p2_apply_X1_row(sw.buf + lane * 9, sw.buf + 72 + lane * 9);
          }
        }
        __syncwarp();
        double d0 = 0.0, d1 = 0.0;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          d0 = colless2_fma(cbn0[c], sw.buf[72 + c * 9 + b0], d0);
          if (lane < 16) {
            d1 = colless2_fma(cbn1[c], sw.buf[72 + c * 9 + b1_out], d1);
          }
        }
        acc0 = colless2_fma(-v_n_lin, d0, acc0);
        if (lane < 16) {
          acc1 = colless2_fma(-v_n_lin, d1, acc1);
        }
        __syncwarp();
      }
    }

    m_out[lane] = jac * acc0;
    if (lane < 16) {
      m_out[32 + lane] = jac * acc1;
    }
    __syncwarp();
    amax_out = amax_lane;
#endif
  } else {
    // --------------------------------------------------------------------------
    // Exact 256-Node Fallback (mixed-sign faces & non-finite E/B)
    // --------------------------------------------------------------------------
    // Evaluate Fl_cb[8][9] and Fr_cb[8][9] in registers first so we can safely overwrite sw.buf.
    {
      const int c0 = lane >> 3;
      const int b0 = lane & 7;
      const double vl0 = colless2_fused_trace_vel_cb(f_l_smem, dir, c0, b0, COLLESS2_C1);
      const double vr0 = colless2_fused_trace_vel_cb(f_r_smem, dir, c0, b0, -COLLESS2_C1);
      const int c1 = 4 + ((lane & 15) >> 2);
      const int b1 = (lane < 16) ? (lane & 3) : (4 + (lane & 3));
      const double vl1 =
        (lane < 16) ? colless2_fused_trace_vel_cb(f_l_smem, dir, c1, b1, COLLESS2_C1) : 0.0;
      const double vr1 =
        (lane < 16) ? colless2_fused_trace_vel_cb(f_r_smem, dir, c1, b1, -COLLESS2_C1) : 0.0;
      __syncwarp();
      sw.buf[c0 * 9 + b0] = vl0;
      sw.buf[c1 * 9 + b1] = vl1;
      sw.buf[72 + c0 * 9 + b0] = vr0;
      sw.buf[72 + c1 * 9 + b1] = vr1;
      // Materialize dv_p[0..3] and dv_n[0..3] into unused sw.buf[144..151] on the in-band
      // fallback path too (out-of-band already populated 144..151 above) so v_p/v_n scalars and
      // vel_band_ok die before DMMA Stage 1 (keeps sm_90 strictly STACK:0).
      if (vel_band_ok && !b_dir_zero && lane == 0) {
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          const double xq = colless2_gl4_x(q);
          sw.buf[144 + q] = colless2_fma(v_p_lin, xq, v_p_mid);
          sw.buf[148 + q] = colless2_fma(v_n_lin, xq, v_n_mid);
        }
      }
      __syncwarp();
    }

    const double half_jac = 0.5 * jac;
    double alpha_max_lane = 0.0;

#if COLLESS2_USE_DMMA
    {
      const int g = lane >> 2;
      const int t = lane & 3;
      if (b_dir_zero) {
        // Stacked [Fl_cb^T; Fr_cb^T] DMMA (2x m16n8k8 + pointwise Lax + 4x m8n8k4; zero shuffles).
        const double sa0 = sw.buf[t * 9 + g];
        const double sa1 = sw.buf[72 + t * 9 + g];
        const double sa2 = sw.buf[(t + 4) * 9 + g];
        const double sa3 = sw.buf[72 + (t + 4) * 9 + g];
        double bl0, bl1, br0, br1, bl2, bl3, br2, br3;
        colless2_dmma_m16n8k8(
          bl0, bl1, br0, br1, sa0, sa1, sa2, sa3, colless2_ldg(&gkyl_vc_p2_dmma_Vb_left[0][lane]),
          colless2_ldg(&gkyl_vc_p2_dmma_Vb_left[1][lane]), 0.0, 0.0, 0.0, 0.0
        );
        colless2_dmma_m16n8k8(
          bl2, bl3, br2, br3, sa0, sa1, sa2, sa3, colless2_ldg(&gkyl_vc_p2_dmma_Vb_right[0][lane]),
          colless2_ldg(&gkyl_vc_p2_dmma_Vb_right[1][lane]), 0.0, 0.0, 0.0, 0.0
        );

        auto lax_b0 = [&](double fl_v, double fr_v, int i_idx) -> double {
          double a = eb.E[dir][i_idx];
          double aa = fabs(a);
          alpha_max_lane = fmax(alpha_max_lane, aa);
          return half_jac * (a * (fr_v + fl_v) - aa * (fr_v - fl_v));
        };
        const double fx0 = lax_b0(bl0, br0, t);
        const double fx1 = lax_b0(bl1, br1, t + 4);
        const double fx2 = lax_b0(bl2, br2, t + 8);
        const double fx3 = lax_b0(bl3, br3, t + 12);

        double mt0 = 0.0, mt1 = 0.0;
        colless2_dmma_m8n8k4(mt0, mt1, fx0, colless2_ldg(&gkyl_vc_p2_dmma_Wb[0][lane]), mt0, mt1);
        colless2_dmma_m8n8k4(mt0, mt1, fx1, colless2_ldg(&gkyl_vc_p2_dmma_Wb[1][lane]), mt0, mt1);
        colless2_dmma_m8n8k4(mt0, mt1, fx2, colless2_ldg(&gkyl_vc_p2_dmma_Wb[2][lane]), mt0, mt1);
        colless2_dmma_m8n8k4(mt0, mt1, fx3, colless2_ldg(&gkyl_vc_p2_dmma_Wb[3][lane]), mt0, mt1);

        __syncwarp(); // Safe to write m_out (which may alias sw.buf[0..47]).
        if (t < 2) {
          m_out[(2 * t) * 8 + g] = mt0;
          m_out[(2 * t + 1) * 8 + g] = mt1;
        } else if (g < 4) {
          m_out[32 + (2 * t - 4) * 4 + g] = mt0;
          m_out[32 + (2 * t - 3) * 4 + g] = mt1;
        }
        __syncwarp();
      } else {
        // Zero-shuffle P_8/P_16 register-chained 256-node DMMA pipeline:
        // Stage 1 (2x m16n8k8) -> Stage 2+3 interleaved Left/Right (4x m16n8k8 + HO Lax) ->
        // Stage 4 (1x m16n8k16) -> Stage 5 (SMEM transpose T[8][17] + 4x m8n8k4).
        const int p8_g = ((g & 1) << 2) | (g >> 1);
        const double fl_b0 = sw.buf[p8_g * 9 + t];
        const double fl_b1 = sw.buf[p8_g * 9 + (t + 4)];
        const double fr_b0 = sw.buf[72 + p8_g * 9 + t];
        const double fr_b1 = sw.buf[72 + p8_g * 9 + (t + 4)];

        double gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3;
        {
          const double va0 = colless2_ldg(&gkyl_vc_p2_dmma_Va[0][lane]);
          const double va1 = colless2_ldg(&gkyl_vc_p2_dmma_Va[1][lane]);
          const double va2 = colless2_ldg(&gkyl_vc_p2_dmma_Va[2][lane]);
          const double va3 = colless2_ldg(&gkyl_vc_p2_dmma_Va[3][lane]);
          colless2_dmma_m16n8k8(
            gl0, gl1, gl2, gl3, va0, va1, va2, va3, fl_b0, fl_b1, 0.0, 0.0, 0.0, 0.0
          );
          colless2_dmma_m16n8k8(
            gr0, gr1, gr2, gr3, va0, va1, va2, va3, fr_b0, fr_b1, 0.0, 0.0, 0.0, 0.0
          );
        }

        // Read pre-materialized dv_p/dv_n and E/B directly from SMEM (volatile prevents ptxas CSE
        // from keeping all 5 operands live across Stage 2/3 DMMA & cold guard on sm_90 REG=96).
        const volatile double *dv_smem = sw.buf + 144;
        const volatile double *e_smem = eb.E[dir];
        const volatile double *bp_smem = eb.B[b_pos];
        const volatile double *bn_smem = eb.B[b_neg];
        auto lax_pt = [&](double fl_v, double fr_v, int i_idx, int q_p, int q_n) -> double {
          double a = e_smem[i_idx] +
                     colless2_fma(bp_smem[i_idx], dv_smem[q_p], -bn_smem[i_idx] * dv_smem[4 + q_n]);
          if (!colless2_is_finite(a)) {
            a = colless2_lorentz_alpha_cold(
              e_smem[i_idx], bp_smem[i_idx], dv_smem[q_p], bn_smem[i_idx], dv_smem[4 + q_n], a
            );
          }
          double aa = fabs(a);
          alpha_max_lane = fmax(alpha_max_lane, aa);
          return half_jac * (a * (fr_v + fl_v) - aa * (fr_v - fl_v));
        };

        const int q_p_lo = (dir == 1) ? (g & 3) : (g >> 2);
        const int q_n_lo = (dir == 1) ? (g >> 2) : (g & 3);
        const int q_p_hi = (dir == 1) ? (g & 3) : ((g >> 2) + 2);
        const int q_n_hi = (dir == 1) ? ((g >> 2) + 2) : (g & 3);

        double fx0, fx1, fx2, fx3;
        {
          const double vbl0 = colless2_ldg(&gkyl_vc_p2_dmma_Vb_left[0][lane]);
          const double vbl1 = colless2_ldg(&gkyl_vc_p2_dmma_Vb_left[1][lane]);
          double fl_L0, fl_L1, fl_L2, fl_L3, fr_L0, fr_L1, fr_L2, fr_L3;
          colless2_dmma_m16n8k8(
            fl_L0, fl_L1, fl_L2, fl_L3, gl0, gl2, gl1, gl3, vbl0, vbl1, 0.0, 0.0, 0.0, 0.0
          );
          colless2_dmma_m16n8k8(
            fr_L0, fr_L1, fr_L2, fr_L3, gr0, gr2, gr1, gr3, vbl0, vbl1, 0.0, 0.0, 0.0, 0.0
          );
          fx0 = lax_pt(fl_L0, fr_L0, t, q_p_lo, q_n_lo);
          fx1 = lax_pt(fl_L2, fr_L2, t, q_p_hi, q_n_hi);
          fx2 = lax_pt(fl_L1, fr_L1, t + 4, q_p_lo, q_n_lo);
          fx3 = lax_pt(fl_L3, fr_L3, t + 4, q_p_hi, q_n_hi);
        }

        double fx4, fx5, fx6, fx7;
        {
          const double vbr0 = colless2_ldg(&gkyl_vc_p2_dmma_Vb_right[0][lane]);
          const double vbr1 = colless2_ldg(&gkyl_vc_p2_dmma_Vb_right[1][lane]);
          double fl_R0, fl_R1, fl_R2, fl_R3, fr_R0, fr_R1, fr_R2, fr_R3;
          colless2_dmma_m16n8k8(
            fl_R0, fl_R1, fl_R2, fl_R3, gl0, gl2, gl1, gl3, vbr0, vbr1, 0.0, 0.0, 0.0, 0.0
          );
          colless2_dmma_m16n8k8(
            fr_R0, fr_R1, fr_R2, fr_R3, gr0, gr2, gr1, gr3, vbr0, vbr1, 0.0, 0.0, 0.0, 0.0
          );
          fx4 = lax_pt(fl_R0, fr_R0, t + 8, q_p_lo, q_n_lo);
          fx5 = lax_pt(fl_R2, fr_R2, t + 8, q_p_hi, q_n_hi);
          fx6 = lax_pt(fl_R1, fr_R1, t + 12, q_p_lo, q_n_lo);
          fx7 = lax_pt(fl_R3, fr_R3, t + 12, q_p_hi, q_n_hi);
        }

        double tt0, tt1, tt2, tt3;
        colless2_dmma_m16n8k16(
          tt0, tt1, tt2, tt3, fx0, fx1, fx2, fx3, fx4, fx5, fx6, fx7,
          colless2_ldg(&gkyl_vc_p2_dmma_Wb[0][lane]), colless2_ldg(&gkyl_vc_p2_dmma_Wb[1][lane]),
          colless2_ldg(&gkyl_vc_p2_dmma_Wb[2][lane]), colless2_ldg(&gkyl_vc_p2_dmma_Wb[3][lane]),
          0.0, 0.0, 0.0, 0.0
        );

        __syncwarp(); // All reads of Fl_cb/Fr_cb in sw.buf[0..143] done!
        sw.buf[(2 * t) * 17 + g] = tt0;
        sw.buf[(2 * t + 1) * 17 + g] = tt1;
        sw.buf[(2 * t) * 17 + (g + 8)] = tt2;
        sw.buf[(2 * t + 1) * 17 + (g + 8)] = tt3;
        __syncwarp();

        double m0 = 0.0, m1 = 0.0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          colless2_dmma_m8n8k4(
            m0, m1, sw.buf[g * 17 + (t + 4 * s)], colless2_ldg(&gkyl_vc_p2_dmma_Wa[s][lane]), m0, m1
          );
        }
        __syncwarp(); // Safe to write m_out even if aliasing sw.buf[0..47].
        if (g < 4) {
          m_out[g * 8 + 2 * t] = m0;
          m_out[g * 8 + 2 * t + 1] = m1;
        } else if (t < 2) {
          m_out[32 + (g - 4) * 4 + 2 * t] = m0;
          m_out[32 + (g - 4) * 4 + 2 * t + 1] = m1;
        }
        __syncwarp();
      }
    }
#else
    if (b_dir_zero) {
      // B_pos == B_neg == 0 (mixed-sign E_dir or non-finite E_dir): Vw2d^T * V2d == I_8x8.
      const int col = lane & 7;
      const int i_half = (lane >> 3) & 1;
      const int q1_beg = (lane >> 4) * 2;
      const int i0_lo = i_half ? 1 : 0;
      const int i0_hi = i_half ? 2 : 3;
      const double *src_l = sw.buf + col;
      const double *src_r = sw.buf + 72 + col;

      double sum_s0 = 0.0, sum_s1 = 0.0, sum_s2 = 0.0;
      double sum_d0 = 0.0, sum_d1 = 0.0, sum_d2 = 0.0;
#pragma unroll 1
      for (int qi = 0; qi < 2; ++qi) {
        const int q1 = q1_beg + qi;
        const bool inner = (q1 == 1 || q1 == 2);
        const double sgn = (q1 >= 2) ? 1.0 : -1.0;
        const double p1_i0 = i_half ? COLLESS2_P1_1 : COLLESS2_P1_0;
        const double p2_i0 = i_half ? COLLESS2_P2_1 : COLLESS2_P2_0;
        const double p1s = sgn * (inner ? COLLESS2_P1_1 : COLLESS2_P1_0);
        const double p2_q1 = inner ? COLLESS2_P2_1 : COLLESS2_P2_0;

        double fl_lo, fl_hi;
        {
          double r0 =
            colless2_fma(p1s, src_l[18], colless2_fma(p2_q1, src_l[45], COLLESS2_C0 * src_l[0]));
          double r1 =
            colless2_fma(p1s, src_l[27], colless2_fma(p2_q1, src_l[63], COLLESS2_C0 * src_l[9]));
          double r2 = colless2_fma(p1s, src_l[54], COLLESS2_C0 * src_l[36]);
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fl_lo = e - o;
          fl_hi = e + o;
        }
        double fr_lo, fr_hi;
        {
          double r0 =
            colless2_fma(p1s, src_r[18], colless2_fma(p2_q1, src_r[45], COLLESS2_C0 * src_r[0]));
          double r1 =
            colless2_fma(p1s, src_r[27], colless2_fma(p2_q1, src_r[63], COLLESS2_C0 * src_r[9]));
          double r2 = colless2_fma(p1s, src_r[54], COLLESS2_C0 * src_r[36]);
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fr_lo = e - o;
          fr_hi = e + o;
        }

        const double a_lo = eb.E[dir][i0_lo * 4 + q1];
        const double aa_lo = fabs(a_lo);
        alpha_max_lane = fmax(alpha_max_lane, aa_lo);
        const double f_lo = half_jac * (a_lo * (fr_lo + fl_lo) - aa_lo * (fr_lo - fl_lo));

        const double a_hi = eb.E[dir][i0_hi * 4 + q1];
        const double aa_hi = fabs(a_hi);
        alpha_max_lane = fmax(alpha_max_lane, aa_hi);
        const double f_hi = half_jac * (a_hi * (fr_hi + fl_hi) - aa_hi * (fr_hi - fl_hi));

        const double s_val = f_lo + f_hi;
        const double d_val = f_hi - f_lo;
        const double w0_q1 = inner ? COLLESS2_W0_1 : COLLESS2_W0_0;
        const double w1_q1 = sgn * (inner ? COLLESS2_W1_1 : COLLESS2_W1_0);
        const double w2_q1 = inner ? -COLLESS2_W2_0 : COLLESS2_W2_0;

        sum_s0 = colless2_fma(w0_q1, s_val, sum_s0);
        sum_s1 = colless2_fma(w1_q1, s_val, sum_s1);
        sum_s2 = colless2_fma(w2_q1, s_val, sum_s2);
        sum_d0 = colless2_fma(w0_q1, d_val, sum_d0);
        sum_d1 = colless2_fma(w1_q1, d_val, sum_d1);
        sum_d2 = colless2_fma(w2_q1, d_val, sum_d2);
      }

      __syncwarp(); // Safe to overwrite m_out (which may alias sw.buf[0..47]).
      const double w0_i0 = i_half ? COLLESS2_W0_1 : COLLESS2_W0_0;
      const double w1_i0 = i_half ? COLLESS2_W1_1 : COLLESS2_W1_0;
      const double w2_i0 = i_half ? -COLLESS2_W2_0 : COLLESS2_W2_0;
      auto emit_b0 = [&](int a_idx, double t) {
        t += __shfl_xor_sync(0xffffffffu, t, 8);
        double s = t + __shfl_xor_sync(0xffffffffu, t, 16);
        if (a_idx < 4) {
          if (lane < 8) {
            m_out[a_idx * 8 + col] = s;
          }
        } else if (lane < 4) {
          m_out[32 + (a_idx - 4) * 4 + col] = s;
        }
      };
      emit_b0(0, w0_i0 * sum_s0);
      emit_b0(1, w1_i0 * sum_d0);
      emit_b0(2, w0_i0 * sum_s1);
      emit_b0(3, w1_i0 * sum_d1);
      emit_b0(4, w2_i0 * sum_s0);
      emit_b0(5, w0_i0 * sum_s2);
      emit_b0(6, w2_i0 * sum_s1);
      emit_b0(7, w1_i0 * sum_d2);
      __syncwarp();
    } else {
      // Full 256-node B != 0 fallback: evaluate gl[0..7] & gr[0..7] in registers from broadcast
      // Fl_cb/Fr_cb SMEM loads (fits inside buf[154] with zero Gl/Gr SMEM!).
      const int j = lane & 15;
      const int i_half = lane >> 4;
      const int j0 = j >> 2;
      const int j1 = j & 3;
      const double p1_j0 =
        ((j0 >= 2) ? 1.0 : -1.0) * ((j0 == 1 || j0 == 2) ? COLLESS2_P1_1 : COLLESS2_P1_0);
      const double p2_j0 = (j0 == 1 || j0 == 2) ? COLLESS2_P2_1 : COLLESS2_P2_0;
      const double p1_j1 =
        ((j1 >= 2) ? 1.0 : -1.0) * ((j1 == 1 || j1 == 2) ? COLLESS2_P1_1 : COLLESS2_P1_0);
      const double p2_j1 = (j1 == 1 || j1 == 2) ? COLLESS2_P2_1 : COLLESS2_P2_0;

      auto eval_fb_at_j = [&](const volatile double *src72, int c) -> double {
        const volatile double *v = src72 + c * 9;
        double r0 = colless2_fma(p1_j1, v[2], colless2_fma(p2_j1, v[5], COLLESS2_C0 * v[0]));
        double r1 = colless2_fma(p1_j1, v[3], colless2_fma(p2_j1, v[7], COLLESS2_C0 * v[1]));
        double r2 = colless2_fma(p1_j1, v[6], COLLESS2_C0 * v[4]);
        return colless2_fma(p1_j0, r1, colless2_fma(p2_j0, r2, COLLESS2_C0 * r0));
      };

      // Keep only gl[8] in registers (16 regs) and stream gr[0..7] per q1 to stay STACK:0 on all arches.
      double gl[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        gl[c] = eval_fb_at_j(sw.buf, c);
      }

      const int q_p = (dir == 1) ? j1 : j0;
      const int q_n = (dir == 1) ? j0 : j1;

      const int i0_lo = i_half ? 1 : 0;
      const int i0_hi = i_half ? 2 : 3;
      const double p1_i0 = i_half ? COLLESS2_P1_1 : COLLESS2_P1_0;
      const double p2_i0 = i_half ? COLLESS2_P2_1 : COLLESS2_P2_0;

      double sum_s0 = 0.0, sum_s1 = 0.0, sum_s2 = 0.0;
      double sum_d0 = 0.0, sum_d1 = 0.0, sum_d2 = 0.0;
#pragma unroll 1
      for (int q1 = 0; q1 < 4; ++q1) {
        auto eval_a_smem = [&](int idx) -> double {
          const volatile double *e_p = eb.E[dir];
          const volatile double *bp_p = eb.B[b_pos];
          const volatile double *bn_p = eb.B[b_neg];
          const volatile double *dv_p = sw.buf + 144;
          double a = e_p[idx] + colless2_fma(bp_p[idx], dv_p[q_p], -bn_p[idx] * dv_p[4 + q_n]);
          if (!colless2_is_finite(a)) {
            a = colless2_lorentz_alpha_cold(
              e_p[idx], bp_p[idx], dv_p[q_p], bn_p[idx], dv_p[4 + q_n], a
            );
          }
          return a;
        };

        const double a_lo = eval_a_smem(i0_lo * 4 + q1);
        const double a_hi = eval_a_smem(i0_hi * 4 + q1);

        const bool inner = (q1 == 1 || q1 == 2);
        const double sgn = (q1 >= 2) ? 1.0 : -1.0;
        const double p1s = sgn * (inner ? COLLESS2_P1_1 : COLLESS2_P1_0);
        const double p2_q1 = inner ? COLLESS2_P2_1 : COLLESS2_P2_0;

        double fl_lo, fl_hi;
        {
          double r0 = colless2_fma(p1s, gl[2], colless2_fma(p2_q1, gl[5], COLLESS2_C0 * gl[0]));
          double r1 = colless2_fma(p1s, gl[3], colless2_fma(p2_q1, gl[7], COLLESS2_C0 * gl[1]));
          double r2 = colless2_fma(p1s, gl[6], COLLESS2_C0 * gl[4]);
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fl_lo = e - o;
          fl_hi = e + o;
        }
        double fr_lo, fr_hi;
        {
          const volatile double *fr72 = sw.buf + 72;
          double r0 = colless2_fma(
            p1s, eval_fb_at_j(fr72, 2),
            colless2_fma(p2_q1, eval_fb_at_j(fr72, 5), COLLESS2_C0 * eval_fb_at_j(fr72, 0))
          );
          double r1 = colless2_fma(
            p1s, eval_fb_at_j(fr72, 3),
            colless2_fma(p2_q1, eval_fb_at_j(fr72, 7), COLLESS2_C0 * eval_fb_at_j(fr72, 1))
          );
          double r2 = colless2_fma(p1s, eval_fb_at_j(fr72, 6), COLLESS2_C0 * eval_fb_at_j(fr72, 4));
          double e = colless2_fma(p2_i0, r2, COLLESS2_C0 * r0);
          double o = p1_i0 * r1;
          fr_lo = e - o;
          fr_hi = e + o;
        }

        const double aa_lo = fabs(a_lo);
        alpha_max_lane = fmax(alpha_max_lane, aa_lo);
        const double f_lo = half_jac * (a_lo * (fr_lo + fl_lo) - aa_lo * (fr_lo - fl_lo));

        const double aa_hi = fabs(a_hi);
        alpha_max_lane = fmax(alpha_max_lane, aa_hi);
        const double f_hi = half_jac * (a_hi * (fr_hi + fl_hi) - aa_hi * (fr_hi - fl_hi));

        const double s_val = f_lo + f_hi;
        const double d_val = f_hi - f_lo;
        const double w0_q1 = inner ? COLLESS2_W0_1 : COLLESS2_W0_0;
        const double w1_q1 = sgn * (inner ? COLLESS2_W1_1 : COLLESS2_W1_0);
        const double w2_q1 = inner ? -COLLESS2_W2_0 : COLLESS2_W2_0;

        sum_s0 = colless2_fma(w0_q1, s_val, sum_s0);
        sum_s1 = colless2_fma(w1_q1, s_val, sum_s1);
        sum_s2 = colless2_fma(w2_q1, s_val, sum_s2);
        sum_d0 = colless2_fma(w0_q1, d_val, sum_d0);
        sum_d1 = colless2_fma(w1_q1, d_val, sum_d1);
        sum_d2 = colless2_fma(w2_q1, d_val, sum_d2);
      }

      __syncwarp(); // Safe to store T[8][17] into sw.buf[0..135].
      const double w0_i0 = i_half ? COLLESS2_W0_1 : COLLESS2_W0_0;
      const double w1_i0 = i_half ? COLLESS2_W1_1 : COLLESS2_W1_0;
      const double w2_i0 = i_half ? -COLLESS2_W2_0 : COLLESS2_W2_0;
      auto emit_t = [&](int a_idx, double t) {
        double s = t + __shfl_xor_sync(0xffffffffu, t, 16);
        if (i_half == 0) {
          sw.buf[a_idx * 17 + j] = s;
        }
      };
      emit_t(0, w0_i0 * sum_s0);
      emit_t(1, w1_i0 * sum_d0);
      emit_t(2, w0_i0 * sum_s1);
      emit_t(3, w1_i0 * sum_d1);
      emit_t(4, w2_i0 * sum_s0);
      emit_t(5, w0_i0 * sum_s2);
      emit_t(6, w2_i0 * sum_s1);
      emit_t(7, w1_i0 * sum_d2);
      __syncwarp();

      // Project j (0..15) -> b (0..7) into registers, then write compact m_out[0..47].
      double m_res[4];
#pragma unroll
      for (int a_pair = 0; a_pair < 4; ++a_pair) {
        int a = a_pair * 2 + i_half;
        m_res[a_pair] = colless2_warp_proj16_to_8(sw.buf[a * 17 + j], lane);
      }
      __syncwarp(); // All reads of T[8][17] done; safe to write m_out even if aliasing sw.buf.
      const int jb_valid = (j0 < 3 && j1 < 3 && !(j0 == 2 && j1 == 2)) ? colless2_deg_to_c(j0, j1) :
                                                                         -1;
      if (jb_valid >= 0) {
#pragma unroll
        for (int a_pair = 0; a_pair < 4; ++a_pair) {
          int a = a_pair * 2 + i_half;
          if (a < 4) {
            m_out[a * 8 + jb_valid] = m_res[a_pair];
          } else if (jb_valid < 4) {
            m_out[32 + (a - 4) * 4 + jb_valid] = m_res[a_pair];
          }
        }
      }
      __syncwarp();
    }
#endif

#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      alpha_max_lane = fmax(alpha_max_lane, __shfl_xor_sync(0xffffffffu, alpha_max_lane, mask));
    }
    amax_out = alpha_max_lane;
  }

  if (lane != 0) {
    return 0.0;
  }
  const double cfl_jmin = sw.buf[152];
  if (cfl_jmin < 0.0) {
    return 0.0;
  }
  return colless2_safe_cfl(sw.buf[153], amax_out, cfl_jmin);
}

// Disjoint 48-thread scatter of a compact (a, b)-native velocity face m_face[0..47] into
// structured Out[112] (zero write conflicts, zero pm_s/pm_m table lookups).
__device__ __forceinline__ void
colless2_fused_scatter_vel_face_struct(
  int lane, int dir, bool is_lower, double dv1_d, const double *__restrict__ m_face,
  double *__restrict__ out_112
)
{
  const double sgn = is_lower ? dv1_d : -dv1_d;
  const double w0 = sgn * COLLESS2_C0;
  const double w1 = sgn * (is_lower ? -COLLESS2_C1 : COLLESS2_C1);
  const double w2 = sgn * COLLESS2_C2;

  {
    const int a = lane >> 3;
    const int b = lane & 7;
    const double mv = m_face[lane];
    const int u0 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][0]);
    const int u1 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][1]);
    const int s0 = colless2_struct_idx(u0, a);
    const int s1 = colless2_struct_idx(u1, a);
    out_112[s0] = colless2_fma(w0, mv, out_112[s0]);
    out_112[s1] = colless2_fma(w1, mv, out_112[s1]);
    if (b < 4) {
      const int u2 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][2]);
      const int s2 = 64 + (u2 - 8) * 4 + a;
      out_112[s2] = colless2_fma(w2, mv, out_112[s2]);
    }
  }
  if (lane < 16) {
    const int a = 4 + (lane >> 2);
    const int b = lane & 3;
    const double mv = m_face[32 + lane];
    const int u0 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][0]);
    const int u1 = colless2_ldg(&gkyl_vc_p2_u_for_db[dir][b][1]);
    const int s0 = u0 * 8 + a;
    const int s1 = u1 * 8 + a;
    out_112[s0] = colless2_fma(w0, mv, out_112[s0]);
    out_112[s1] = colless2_fma(w1, mv, out_112[s1]);
  }
  __syncwarp();
}

// Combined 48-thread scatter of carried lower vz face (prev_fz) and newly computed upper vz face
// (m_hi) into structured Out[112], updating prev_fz <- m_hi in the same pass.
__device__ __forceinline__ void
colless2_fused_scatter_vz_pair_struct(
  int lane, bool has_lo, bool has_hi, bool do_scatter, double dv1_z, double *__restrict__ prev_fz,
  const double *__restrict__ m_hi, double *__restrict__ out_112
)
{
  const double w0 = dv1_z * COLLESS2_C0;
  const double w1 = -dv1_z * COLLESS2_C1;
  const double w2 = dv1_z * COLLESS2_C2;

  {
    const double vlo = has_lo ? prev_fz[lane] : 0.0;
    const double vhi = has_hi ? m_hi[lane] : 0.0;
    if (do_scatter) {
      const int a = lane >> 3;
      const int b = lane & 7;
      const double diff = vlo - vhi;
      const double sum = vlo + vhi;
      const int u0 = colless2_ldg(&gkyl_vc_p2_u_for_db[2][b][0]);
      const int u1 = colless2_ldg(&gkyl_vc_p2_u_for_db[2][b][1]);
      const int s0 = colless2_struct_idx(u0, a);
      const int s1 = colless2_struct_idx(u1, a);
      out_112[s0] = colless2_fma(w0, diff, out_112[s0]);
      out_112[s1] = colless2_fma(w1, sum, out_112[s1]);
      if (b < 4) {
        const int u2 = colless2_ldg(&gkyl_vc_p2_u_for_db[2][b][2]);
        const int s2 = 64 + (u2 - 8) * 4 + a;
        out_112[s2] = colless2_fma(w2, diff, out_112[s2]);
      }
    }
    if (has_hi) {
      prev_fz[lane] = vhi;
    }
  }
  if (lane < 16) {
    const int k = 32 + lane;
    const double vlo = has_lo ? prev_fz[k] : 0.0;
    const double vhi = has_hi ? m_hi[k] : 0.0;
    if (do_scatter) {
      const int a = 4 + (lane >> 2);
      const int b = lane & 3;
      const double diff = vlo - vhi;
      const double sum = vlo + vhi;
      const int u0 = colless2_ldg(&gkyl_vc_p2_u_for_db[2][b][0]);
      const int u1 = colless2_ldg(&gkyl_vc_p2_u_for_db[2][b][1]);
      const int s0 = u0 * 8 + a;
      const int s1 = u1 * 8 + a;
      out_112[s0] = colless2_fma(w0, diff, out_112[s0]);
      out_112[s1] = colless2_fma(w1, sum, out_112[s1]);
    }
    if (has_hi) {
      prev_fz[k] = vhi;
    }
  }
  __syncwarp();
}

__global__ void
__launch_bounds__(COLLESS2_THREADS, COLLESS2_FUSED_MIN_CTAS) colless2_fused_advance_ker(
  const struct colless2_geom geo, const double *__restrict__ jacob_pos, int jpos_nc,
  const double *__restrict__ jacob_vel, int jvel_nc, const double *__restrict__ jvs, int jvs_nc,
  const double *__restrict__ hamil, int hamil_nc, const double *__restrict__ qmem, int qmem_nc,
  const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
  double *__restrict__ rhs, int rhs_nc, double *__restrict__ m1i_out, int m1i_nc
)
{
  __shared__ struct colless2_fused_smem s;

#if defined(__CUDA_ARCH__)
  constexpr int smem_per_cta = ((int)sizeof(s) + 1024 + 127) / 128 * 128;
  static_assert(
    COLLESS2_FUSED_MIN_CTAS * smem_per_cta <= COLLESS2_SMEM_PER_SM,
    "colless2_fused_advance_ker: MIN_CTAS exceeds SM shared memory"
  );
#endif

  const int n_conf = geo.shape[0] * geo.shape[1];
  const int v_tile = blockIdx.x / n_conf;
  const int c_lin = blockIdx.x - v_tile * n_conf;

  int ix, iy;
  colless2_decode_tiled_conf(c_lin, geo, ix, iy);

  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  const int lane = threadIdx.x & 31;
  struct colless2_fused_warp_smem &sw = s.warp[warp_id];

  // --------------------------------------------------------------------------
  // Phase 0: Load s.eb (E/B nodal + C_E/C_B + b_mask/eb_has_nonfinite) +
  // s.jpos_inv, store CTA/warp metadata, preload structured F_buf[0][w] (iz=0),
  // zero prev_fz and m1i accumulators -> Barrier B0.
  // --------------------------------------------------------------------------
  {
    const int n_vxt = (geo.shape[2] + 1) >> 1;
    const int vy_tile = v_tile / n_vxt;
    const int vx_tile = v_tile - vy_tile * n_vxt;
    const int tx = warp_id & 1;
    const int ty = warp_id >> 1;
    const int ivx = vx_tile * 2 + tx;
    const int ivy = vy_tile * 2 + ty;
    const bool valid_w = (ivx < geo.shape[2]) && (ivy < geo.shape[3]);
    const bool has_x_partner = (vx_tile * 2 + 1 < geo.shape[2]);
    const bool has_y_partner = (vy_tile * 2 + 1 < geo.shape[3]);
    const long cidx = geo.conf_base + ix * geo.conf_stride[0] + iy * geo.conf_stride[1];
    const long pidx_xy = geo.f_base + ix * geo.f_stride[0] + iy * geo.f_stride[1] +
                         ivx * geo.f_stride[2] + ivy * geo.f_stride[3];

    const double *qmem_cell = qmem ? (qmem + cidx * qmem_nc) : nullptr;
    colless2_fused_load_eb_cta(warp_id, lane, geo, qmem_cell, s.eb, sw.buf);

    if (warp_id == 0) {
      if (lane == 0) {
        s.cidx = cidx;
        s.ix = ix;
        s.iy = iy;
      }
      if (lane < 6) {
        int d = lane / 3;
        int side = lane - d * 3;
        int c_pos = (d == 0) ? ix : iy;
        bool skip_nb = (side == 0 && geo.zero_flux_flags[d] && c_pos == 0) ||
                       (side == 2 && geo.zero_flux_flags[d + 5] && c_pos == geo.shape[d] - 1);
        if (skip_nb) {
          s.jpos_inv[d][side] = 1.0;
        } else {
          long nb_cidx = cidx + (long)(side - 1) * geo.conf_stride[d];
          double jp = jacob_pos[nb_cidx * jpos_nc + 3 * d];
          s.jpos_inv[d][side] = (jp == 1.0) ? 1.0 : (1.0 / jp);
        }
      }
    }
    if (lane == 0) {
      sw.pidx_xy = pidx_xy;
      sw.rhs_xy = geo.rhs_base + ix * geo.rhs_stride[0] + iy * geo.rhs_stride[1] +
                  ivx * geo.rhs_stride[2] + ivy * geo.rhs_stride[3];
      sw.vidx_xy = geo.vel_base + ivx * geo.vel_stride[0] + ivy * geo.vel_stride[1];
      sw.hidx_xy = geo.hamil_base + ivx * geo.hamil_stride[0] + ivy * geo.hamil_stride[1];
      sw.ivx = ivx;
      sw.ivy = ivy;
      sw.flags = (valid_w ? 1 : 0) | (has_x_partner ? 2 : 0) | (has_y_partner ? 4 : 0);
      sw.prev_fz_cfl = 0.0;
      sw.prev_fz_fl0 = 0.0;
    }
    if (m1i_out != nullptr && lane < 24) {
      sw.m1i[lane] = 0.0;
    }
    if (valid_w) {
      const double *f0_ptr = fin + pidx_xy * fin_nc;
#pragma unroll
      for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
        s.F_buf[0][warp_id][colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])] = f0_ptr[m];
      }
      sw.prev_fz[lane] = 0.0;
      if (lane < 16) {
        sw.prev_fz[lane + 32] = 0.0;
      }
    }
  }
  __syncthreads(); // B0

  const int nvz = geo.shape[4];

  // --------------------------------------------------------------------------
  // Sweep iz = 0 .. Nvz - 1 (all 4 warps reach B1 and B2 uniformly every step!)
  // --------------------------------------------------------------------------
#pragma unroll 1
  for (int iz = 0; iz < nvz; ++iz) {
    const bool valid_w = (sw.flags & 1) != 0;

    // Loop stage 1 preload: preload structured F_buf[nxt][w] for iz + 1 if in-range.
    if (valid_w && (iz + 1 < nvz)) {
      const int nxt_p = 1 - (iz & 1);
      const long pidx_nxt = sw.pidx_xy + (long)(iz + 1) * geo.f_stride[4];
      const double *fnxt_ptr = fin + pidx_nxt * fin_nc;
#pragma unroll
      for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
        s.F_buf[nxt_p][warp_id][colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])] = fnxt_ptr[m];
      }
    }

    // Loop stage 1 compute: volume + conf surf + M1i + 4 vel faces (vz_up, vx_ext, vy_ext, v_int).
    if (valid_w) {
      const double *f_c = s.F_buf[iz & 1][warp_id];

#pragma unroll
      for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
        sw.Out[s_idx] = 0.0;
      }
      if (lane < 3) {
        const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
        const long hidx_c = sw.hidx_xy + (long)iz * geo.hamil_stride[2];
        double jv_d = jacob_vel[vidx_c * jvel_nc + 3 * lane];
        sw.jv_inv[lane] = (jv_d == 1.0) ? 1.0 : (1.0 / jv_d);
        sw.h_lin[lane] = hamil[hidx_c * hamil_nc + 1 + lane];
        sw.h_quad[lane] = hamil[hidx_c * hamil_nc + 7 + lane];
      }
      if (lane == 0) {
        sw.cfl_tot = 0.0;
        sw.skip_v_mask = 0;
      }
      __syncwarp();

      // Optional fused M1i accumulation (24 lanes, direct structured lookup, zero tables).
      if (m1i_out != nullptr && lane < 24) {
        const int d = lane >> 3;
        const int c = lane & 7;
        const int u_vd = (d == 0) ? 4 : d;
        const double fac = geo.rdx[2 + d] * sw.jv_inv[d] * geo.vol_fact_v;
        const double contrib =
          colless2_fma(
            COLLESS2_D1_2 * f_c[u_vd * 8 + c], sw.h_quad[d], COLLESS2_D1_1 * f_c[c] * sw.h_lin[d]
          ) *
          fac;
        sw.m1i[lane] += contrib;
      }

      // Compute exact per-direction velocity skip mask in lane 0 when skip_cell_thresh > 0.
      // Note: stock_to_struct_2x[0] == 0 so f_c[0] is always mode 0.
      if (geo.skip_thresh > 0.0 && lane == 0) {
        const int curr_s = iz & 1;
        const int nxt_s = 1 - curr_s;
        const long pidx_c = sw.pidx_xy + (long)iz * geo.f_stride[4];
        const double fc0 = f_c[0];
        const int ivx = sw.ivx;
        const int ivy = sw.ivy;
        const int tx = warp_id & 1;
        const int ty = warp_id >> 1;
        int smask = 0;

        if (geo.shape[2] == 1) {
          smask |= 1;
        } else {
          double fl0 = (ivx > 0) ? (tx ? s.F_buf[curr_s][warp_id - 1][0] :
                                         fin[(pidx_c - geo.f_stride[2]) * fin_nc]) :
                                   0.0;
          double fr0 = (ivx + 1 < geo.shape[2]) ?
                         (tx == 0 ? s.F_buf[curr_s][warp_id + 1][0] :
                                    fin[(pidx_c + geo.f_stride[2]) * fin_nc]) :
                         0.0;
          bool sk = (ivx == 0) ? (fabs(fr0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                    (ivx + 1 == geo.shape[2]) ?
                                 (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                                 (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh &&
                                  fabs(fr0) < geo.skip_thresh);
          if (sk) {
            smask |= 1;
          }
        }
        if (geo.shape[3] == 1) {
          smask |= 2;
        } else {
          double fl0 = (ivy > 0) ? (ty ? s.F_buf[curr_s][warp_id - 2][0] :
                                         fin[(pidx_c - geo.f_stride[3]) * fin_nc]) :
                                   0.0;
          double fr0 = (ivy + 1 < geo.shape[3]) ?
                         (ty == 0 ? s.F_buf[curr_s][warp_id + 2][0] :
                                    fin[(pidx_c + geo.f_stride[3]) * fin_nc]) :
                         0.0;
          bool sk = (ivy == 0) ? (fabs(fr0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                    (ivy + 1 == geo.shape[3]) ?
                                 (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                                 (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh &&
                                  fabs(fr0) < geo.skip_thresh);
          if (sk) {
            smask |= 2;
          }
        }
        if (nvz == 1) {
          smask |= 4;
        } else {
          double fl0 = (iz > 0) ? sw.prev_fz_fl0 : 0.0;
          double fr0 = (iz + 1 < nvz) ? s.F_buf[nxt_s][warp_id][0] : 0.0;
          bool sk = (iz == 0)       ? (fabs(fr0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                    (iz + 1 == nvz) ? (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh) :
                                      (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh &&
                                       fabs(fr0) < geo.skip_thresh);
          if (sk) {
            smask |= 4;
          }
        }
        sw.skip_v_mask = smask;
      }
      __syncwarp();

      // ----------------------------------------------------------------------
      // 1. Volume term: bit-op hamil_vol + pure modal C_E / C_B E_vol + B_vol
      // ----------------------------------------------------------------------
      if (!(fabs(f_c[0]) < geo.skip_thresh)) {
        // 1a. hamil_vol directly in structured (64+48) layout (zero table lookups).
        // Compute all 6 exponent-safe ((rdx_x*jpos_inv/jv_d)*(dv1*hamil*const)) factors once in
        // lanes 0..5 -> sw.buf[0..5] (folds hvol_sc0/1 in, saving 2 regs + 2 inner FMULs).
        if (lane < 6) {
          const int ax = (lane >= 3) ? 1 : 0;
          const int k = lane - ax * 3;
          const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
          const double h_v = (k == 0) ? sw.h_lin[ax] : sw.h_quad[ax];
          const double c_v = (k == 0) ? COLLESS2_SQRT_3_8 :
                                        ((k == 1) ? COLLESS2_MV_X01 : COLLESS2_MV_X12);
          sw.buf[lane] = colless2_safe_hvol_fac(
            geo.rdx[ax], s.jpos_inv[ax][1], geo.rdx[2 + ax], jacob_vel[vidx_c * jvel_nc + 3 * ax],
            sw.jv_inv[ax], h_v, c_v
          );
        }
        __syncwarp();
        const double md0 = sw.buf[0];
        const double m01_0 = sw.buf[1];
        const double m12_0 = sw.buf[2];
        const double md1 = sw.buf[3];
        const double m01_1 = sw.buf[4];
        const double m12_1 = sw.buf[5];

#pragma unroll 1
        for (int s_idx = lane; s_idx < 112; s_idx += COLLESS2_WARP_SIZE) {
          const int u_out = (s_idx < 64) ? (s_idx >> 3) : (8 + ((s_idx - 64) >> 2));
          const int c_out = (s_idx < 64) ? (s_idx & 7) : ((s_idx - 64) & 3);
          const int px = colless2_c_deg_d(c_out, 0);
          const int py = colless2_c_deg_d(c_out, 1);
          double acc = 0.0;

          if (px > 0) {
            const int c_in = colless2_deg_to_c(px - 1, py);
            const double d_fac = (px == 1) ? COLLESS2_D1_1 : COLLESS2_D1_2;
            double s_v = md0 * f_c[colless2_struct_idx(u_out, c_in)];
            int u01, u12;
            colless2_canon_vel_nb(0, u_out, u01, u12);
            if (u01 >= 0 && (u01 < 8 || c_in < 4)) {
              s_v = colless2_fma(m01_0, f_c[colless2_struct_idx(u01, c_in)], s_v);
            }
            if (u12 >= 0 && (u12 < 8 || c_in < 4)) {
              s_v = colless2_fma(m12_0, f_c[colless2_struct_idx(u12, c_in)], s_v);
            }
            acc = colless2_fma(d_fac, s_v, acc);
          }

          if (py > 0) {
            const int c_in = colless2_deg_to_c(px, py - 1);
            const double d_fac = (py == 1) ? COLLESS2_D1_1 : COLLESS2_D1_2;
            double s_v = md1 * f_c[colless2_struct_idx(u_out, c_in)];
            int u01, u12;
            colless2_canon_vel_nb(1, u_out, u01, u12);
            if (u01 >= 0 && (u01 < 8 || c_in < 4)) {
              s_v = colless2_fma(m01_1, f_c[colless2_struct_idx(u01, c_in)], s_v);
            }
            if (u12 >= 0 && (u12 < 8 || c_in < 4)) {
              s_v = colless2_fma(m12_1, f_c[colless2_struct_idx(u12, c_in)], s_v);
            }
            acc = colless2_fma(d_fac, s_v, acc);
          }

          sw.Out[s_idx] = acc;
        }
        __syncwarp();

        // 1b. Pure modal C_E / C_B E_vol + B_vol (zero F_nod SMEM, per-component B_m skip,
        //     with per-velocity-mode f scaling & band-peeled h/f cold paths).
        if (geo.has_E) {
          const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
#if COLLESS2_USE_DMMA
          bool f_in_band = true;
          bool f_wide = false;
          bool f_has_nf = false;
          const int evol_f_max_hi = ((s.eb.eb_safe_mask & 7) == 7) ? 750 : 550;
          const double *f_use = colless2_prep_f_per_u_struct(
            lane, f_c, sw.buf, f_in_band, evol_f_max_hi, &f_wide, &f_has_nf
          );
          const int eb_wide_e = *static_cast<const volatile int *>(&s.eb.eb_wide_mask) & 7;
          if (eb_wide_e != 0 || f_wide || f_has_nf) {
            const double *qmem_c =
              *reinterpret_cast<const double *const volatile *>(&s.eb.qmem_cell);
            if (qmem_c != nullptr) {
              colless2_evol_band_peeled_struct(
                lane, geo, qmem_c, jacob_vel + vidx_c * jvel_nc, sw.jv_inv, f_c, sw.buf, sw.Out
              );
            }
          } else {
            const int g = lane >> 2;
            const int t = lane & 3;
#pragma unroll 1
            for (int d = 0; d < 3; ++d) {
              double e_sc = 0.0;
              int evol_shift = 0;
              colless2_evol_prep(
                geo.rdx[2 + d], jacob_vel[vidx_c * jvel_nc + 3 * d], sw.jv_inv[d], s.eb.E_exp[d],
                ((s.eb.eb_safe_mask & (1 << d)) != 0) && f_in_band, e_sc, evol_shift
              );
              // Contract C_E with f_use (== f_c on hot in-band path, per-u 2^-f_exp_u[u] scaled on
              // OOB f_c) and apply cf0/cf1 + evol_shift + f_exp_u[u_src] AFTER DMMA so large f_c
              // never overflows inside C_E @ f_c and independent velocity modes never flush each other.
              const int u_src0 = colless2_ldg(&gkyl_vc_p2_md0_u[d][g]);
              const double a0 = f_use[colless2_struct_idx(u_src0, t)];
              const double a2 = (u_src0 < 8) ? f_use[u_src0 * 8 + (t + 4)] : 0.0;
              int u_src1 = 0;
              double a1 = 0.0, a3 = 0.0;
              if (g < 4) {
                u_src1 = colless2_ldg(&gkyl_vc_p2_md0_u[d][g + 8]);
                a1 = f_use[colless2_struct_idx(u_src1, t)];
                a3 = (u_src1 < 8) ? f_use[u_src1 * 8 + (t + 4)] : 0.0;
              }
              const double b0 = s.eb.C_E[d][t][g];
              const double b1 = s.eb.C_E[d][t + 4][g];
              double d0, d1, d2, d3;
              colless2_dmma_m16n8k8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0, 0.0, 0.0, 0.0);

              const double cf0 = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][g]);
              const int sh0 = evol_shift + (f_in_band ? 0 : (int)sw.buf[112 + u_src0]);
              d0 = colless2_safe_mul_ldexp(cf0, d0, sh0);
              d1 = colless2_safe_mul_ldexp(cf0, d1, sh0);

              const int u0_out = colless2_ldg(&gkyl_vc_p2_ue_rows[d][g]);
              if (u0_out < 8) {
                sw.Out[u0_out * 8 + 2 * t] += d0;
                sw.Out[u0_out * 8 + 2 * t + 1] += d1;
              } else if (t < 2) {
                sw.Out[64 + (u0_out - 8) * 4 + 2 * t] += d0;
                sw.Out[64 + (u0_out - 8) * 4 + 2 * t + 1] += d1;
              }
              if (g < 4 && t < 2) {
                const double cf1 = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][g + 8]);
                const int u1_out = colless2_ldg(&gkyl_vc_p2_ue_rows[d][g + 8]);
                const int sh1 = evol_shift + (f_in_band ? 0 : (int)sw.buf[112 + u_src1]);
                sw.Out[64 + (u1_out - 8) * 4 + 2 * t] += colless2_safe_mul_ldexp(cf1, d2, sh1);
                sw.Out[64 + (u1_out - 8) * 4 + 2 * t + 1] += colless2_safe_mul_ldexp(cf1, d3, sh1);
              }
              __syncwarp();
            }
          }
#else
          bool f_in_band = true;
          bool f_wide = false;
          bool f_has_nf = false;
          const int evol_f_max_hi = ((s.eb.eb_safe_mask & 7) == 7) ? 750 : 550;
          const double *f_use = colless2_prep_f_per_u_struct(
            lane, f_c, sw.buf, f_in_band, evol_f_max_hi, &f_wide, &f_has_nf
          );
          const int eb_wide_e = *static_cast<const volatile int *>(&s.eb.eb_wide_mask) & 7;
          if (eb_wide_e != 0 || f_wide || f_has_nf) {
            const double *qmem_c =
              *reinterpret_cast<const double *const volatile *>(&s.eb.qmem_cell);
            if (qmem_c != nullptr) {
              colless2_evol_band_peeled_struct(
                lane, geo, qmem_c, jacob_vel + vidx_c * jvel_nc, sw.jv_inv, f_c, sw.buf, sw.Out
              );
            }
          } else {
#pragma unroll 1
            for (int d = 0; d < 3; ++d) {
              double e_sc = 0.0;
              int evol_shift = 0;
              colless2_evol_prep(
                geo.rdx[2 + d], jacob_vel[vidx_c * jvel_nc + 3 * d], sw.jv_inv[d], s.eb.E_exp[d],
                ((s.eb.eb_safe_mask & (1 << d)) != 0) && f_in_band, e_sc, evol_shift
              );
              // Pass 1: r = 0..3 (u_out < 8, a = 0..7) -> 32 outputs, 1 per lane!
              {
                const int r = lane >> 3;
                const int a = lane & 7;
                const int u_out = colless2_ldg(&gkyl_vc_p2_md0_up[d][r]);
                const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
                const double cf = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][r]);
                const double *ce_row = s.eb.C_E[d][a];
                const double *f_src = f_use + u_src * 8; // u_src < 8 for all r = 0..3.
                double dot = 0.0;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  dot = colless2_fma(ce_row[c], f_src[c], dot);
                }
                const int s_out = u_out * 8 + a;
                const int sh = evol_shift + (f_in_band ? 0 : (int)sw.buf[112 + u_src]);
                if (sh != 0) {
                  sw.Out[s_out] += colless2_safe_mul_ldexp(cf, dot, sh);
                } else {
                  sw.Out[s_out] = colless2_fma(cf, dot, sw.Out[s_out]);
                }
              }
              // Pass 2: r = 4..11 (u_out >= 8, a = 0..3) -> 32 outputs, 1 per lane!
              {
                const int r = 4 + (lane >> 2);
                const int a = lane & 3;
                const int u_out = colless2_ldg(&gkyl_vc_p2_md0_up[d][r]);
                const int u_src = colless2_ldg(&gkyl_vc_p2_md0_u[d][r]);
                const double cf = e_sc * colless2_ldg(&gkyl_vc_p2_md0_c[d][r]);
                const double *ce_row = s.eb.C_E[d][a];
                double dot = 0.0;
                if (u_src < 8) {
                  const double *f_src = f_use + u_src * 8;
#pragma unroll
                  for (int c = 0; c < 8; ++c) {
                    dot = colless2_fma(ce_row[c], f_src[c], dot);
                  }
                } else {
                  const double *f_src = f_use + 64 + (u_src - 8) * 4;
#pragma unroll
                  for (int c = 0; c < 4; ++c) {
                    dot = colless2_fma(ce_row[c], f_src[c], dot);
                  }
                }
                const int s_out = 64 + (u_out - 8) * 4 + a;
                const int sh = evol_shift + (f_in_band ? 0 : (int)sw.buf[112 + u_src]);
                if (sh != 0) {
                  sw.Out[s_out] += colless2_safe_mul_ldexp(cf, dot, sh);
                } else {
                  sw.Out[s_out] = colless2_fma(cf, dot, sw.Out[s_out]);
                }
              }
              __syncwarp();
            }
          }
#endif
        }

        const int b_mask = s.eb.b_mask;
        if (b_mask != 0) {
          const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
          bool f_in_band = true;
          bool f_wide_b = false;
          bool f_has_nf_b = false;
          int f_exp_single = 0;
          int eu_max_unused = -1075;
          int eu_min_unused = 1024;
          uint32_t u_rem_unused = 0u;
          colless2_bvol_scan_f_u(
            lane, f_c, f_in_band, eu_max_unused, eu_min_unused, u_rem_unused, &f_wide_b,
            &f_has_nf_b, &f_exp_single
          );
          int peel_b_mask_0 = 0;
          if (lane == 0) {
            const int eb_wide_b = *static_cast<const volatile int *>(&s.eb.eb_wide_mask) & 0x38;
            const int eb_safe_b = s.eb.eb_safe_mask & 0x38;
            const double *jvel_c = jacob_vel + vidx_c * jvel_nc;
#pragma unroll 1
            for (int m = 0; m < 3; ++m) {
              if ((b_mask & (1 << m)) == 0) {
                continue;
              }
              const int ax_a = (m == 0) ? 1 : ((m == 1) ? 2 : 0);
              const int ax_b = (m == 0) ? 2 : ((m == 1) ? 0 : 1);
              const double r_a = geo.rdx[2 + ax_a];
              const double r_b = geo.rdx[2 + ax_b];
              const double jv_m = jvel_c[3 * m];
              const double hla = sw.h_lin[ax_a];
              const double hlb = sw.h_lin[ax_b];
              const double hqa = sw.h_quad[ax_a];
              const double hqb = sw.h_quad[ax_b];
              const bool bm_safe = (eb_safe_b & (8 << m)) != 0;
              const bool m_in_band = bm_safe && f_in_band && colless2_in_safe_band(r_a) &&
                                     colless2_in_safe_band(r_b) && colless2_in_safe_band(jv_m) &&
                                     colless2_in_safe_band(hla) && colless2_in_safe_band(hlb) &&
                                     colless2_in_safe_band(hqa) && colless2_in_safe_band(hqb);
              if (m_in_band) {
                continue;
              }
              bool need_peel = ((eb_wide_b & (8 << m)) != 0) || f_wide_b || f_has_nf_b ||
                               !colless2_is_finite(hla) || !colless2_is_finite(hlb) ||
                               !colless2_is_finite(hqa) || !colless2_is_finite(hqb);
              if (!need_peel) {
                int eh_hi = -1075;
                int eh_lo = 1024;
#pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                  const double hk = (k == 0) ? hla : ((k == 1) ? hlb : ((k == 2) ? hqa : hqb));
                  if (colless2_is_finite_nonzero(hk)) {
                    const int ek = colless2_double_exp(hk);
                    if (ek > eh_hi) {
                      eh_hi = ek;
                    }
                    if (ek < eh_lo) {
                      eh_lo = ek;
                    }
                  }
                }
                if (eh_hi - eh_lo > 200) {
                  need_peel = true;
                }
              }
              if (need_peel) {
                peel_b_mask_0 |= (1 << m);
              }
            }
          }
          const int peel_b_mask = __shfl_sync(0xffffffffu, peel_b_mask_0, 0);
          if (peel_b_mask != 0) {
            const double *qmem_c =
              *reinterpret_cast<const double *const volatile *>(&s.eb.qmem_cell);
            if (qmem_c != nullptr) {
#pragma unroll 1
              for (int m = 0; m < 3; ++m) {
                if ((peel_b_mask & (1 << m)) != 0) {
                  colless2_bvol_band_peeled_struct<false>(
                    lane, m, geo, qmem_c + 24 + m * 8, jacob_vel + vidx_c * jvel_nc + 3 * m,
                    sw.h_lin, sw.h_quad, f_c, sw.buf, sw.Out
                  );
                }
              }
            }
          }
          const int fast_b_mask = b_mask & ~peel_b_mask;
#pragma unroll 1
          for (int m = 0; m < 3; ++m) {
            if ((fast_b_mask & (1 << m)) == 0) {
              continue;
            }
            // Transpose c=0..3, u=0..19 (80 doubles) into sw.buf[68..147] across all 32 lanes
            // so eval_ub_col reads directly from SMEM (0 registers for f_col[20] & y17[17]!).
            if (f_in_band || f_exp_single == 0) {
#pragma unroll
              for (int idx = lane; idx < 80; idx += COLLESS2_WARP_SIZE) {
                const int u = idx >> 2;
                const int c = idx & 3;
                sw.buf[68 + c * 20 + u] = f_c[colless2_struct_idx(u, c)];
              }
            } else {
#pragma unroll 1
              for (int idx = lane; idx < 80; idx += COLLESS2_WARP_SIZE) {
                const int u = idx >> 2;
                const int c = idx & 3;
                sw.buf[68 + c * 20 + u] =
                  colless2_ldexp_exact(f_c[colless2_struct_idx(u, c)], -f_exp_single);
              }
            }

            // Prepare shared h0[3], h1[3] in sw.buf[148..153] and exact power-of-2 shift
            // bvol_shift (0 on hot in-band path; single-pass finite out-of-band path).
            int bvol_shift_0 = 0;
            if (lane == 0) {
              const double r_a = (m == 0) ? geo.rdx[3] : ((m == 1) ? geo.rdx[4] : geo.rdx[2]);
              const double r_b = (m == 0) ? geo.rdx[4] : ((m == 1) ? geo.rdx[2] : geo.rdx[3]);
              const double jv_m = jacob_vel[vidx_c * jvel_nc + 3 * m];
              colless2_bvol_prep_h(
                m, r_a, r_b, jv_m, sw.h_lin, sw.h_quad, s.eb.B_exp[m],
                ((s.eb.eb_safe_mask & (8 << m)) != 0) && f_in_band, sw.buf + 148, sw.buf + 151,
                bvol_shift_0
              );
              bvol_shift_0 += f_exp_single;
            }
            const int bvol_shift = __shfl_sync(0xffffffffu, bvol_shift_0, 0);
            __syncwarp();
            if (lane < 4) {
              const double h0[3] = {sw.buf[148], sw.buf[149], sw.buf[150]};
              const double h1[3] = {sw.buf[151], sw.buf[152], sw.buf[153]};
              gkyl_vc_p2_eval_ub_col(m, sw.buf + 68 + lane * 20, 0, h0, h1, sw.buf + lane * 17);
            }
            __syncwarp();

            // Pass B (c=4..7, c_is_quad=1): only reads u=0..7, writes S_B[4..7][0..16] to sw.buf[68..135].
            if (lane >= 4 && lane < 8) {
              const double h0[3] = {sw.buf[148], sw.buf[149], sw.buf[150]};
              const double h1[3] = {sw.buf[151], sw.buf[152], sw.buf[153]};
              double f8[8];
              if (f_in_band || f_exp_single == 0) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                  f8[u] = f_c[u * 8 + lane];
                }
              } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                  f8[u] = colless2_ldexp_exact(f_c[u * 8 + lane], -f_exp_single);
                }
              }
              gkyl_vc_p2_eval_ub_col(m, f8, 1, h0, h1, sw.buf + lane * 17);
            }
            __syncwarp();

#if COLLESS2_USE_DMMA
            {
              const int g = lane >> 2;
              const int t = lane & 3;
              const double a0 = sw.buf[t * 17 + g];
              const double a1 = sw.buf[t * 17 + (g + 8)];
              const double a2 = sw.buf[(t + 4) * 17 + g];
              const double a3 = sw.buf[(t + 4) * 17 + (g + 8)];
              const double b0 = s.eb.C_B[m][t][g];
              const double b1 = s.eb.C_B[m][t + 4][g];
              double d0, d1, d2, d3;
              colless2_dmma_m16n8k8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0, 0.0, 0.0, 0.0);
              if (bvol_shift != 0) {
                d0 = colless2_ldexp_exact(d0, bvol_shift);
                d1 = colless2_ldexp_exact(d1, bvol_shift);
                d2 = colless2_ldexp_exact(d2, bvol_shift);
                d3 = colless2_ldexp_exact(d3, bvol_shift);
              }

              const int u0_out = colless2_ldg(&gkyl_vc_p2_ub_rows[m][g]);
              if (u0_out < 8) {
                sw.Out[u0_out * 8 + 2 * t] += d0;
                sw.Out[u0_out * 8 + 2 * t + 1] += d1;
              } else if (t < 2) {
                const int base0 = 64 + (u0_out - 8) * 4;
                sw.Out[base0 + 2 * t] += d0;
                sw.Out[base0 + 2 * t + 1] += d1;
              }
              if (t < 2) {
                const int u1_out = colless2_ldg(&gkyl_vc_p2_ub_rows[m][g + 8]);
                const int base1 = 64 + (u1_out - 8) * 4;
                sw.Out[base1 + 2 * t] += d2;
                sw.Out[base1 + 2 * t + 1] += d3;
              }
              // 17th row (r=16 -> u=19, a=0..3) in 4 lanes (disjoint from rows 0..15).
              if (lane < 4) {
                const int u16 = colless2_ldg(&gkyl_vc_p2_ub_rows[m][16]);
                const double *cb_row = s.eb.C_B[m][lane];
                double dot = 0.0;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  dot = colless2_fma(sw.buf[c * 17 + 16], cb_row[c], dot);
                }
                if (bvol_shift != 0) {
                  dot = colless2_ldexp_exact(dot, bvol_shift);
                }
                const int s_out = 64 + (u16 - 8) * 4 + lane;
                sw.Out[s_out] += dot;
              }
            }
#else
#pragma unroll 1
            for (int idx = lane; idx < 92; idx += COLLESS2_WARP_SIZE) {
              const int r = (idx < 48) ? (idx >> 3) : (6 + ((idx - 48) >> 2));
              const int a = (idx < 48) ? (idx & 7) : ((idx - 48) & 3);
              const int u_out = colless2_ldg(&gkyl_vc_p2_ub_rows[m][r]);
              const double *cb_row = s.eb.C_B[m][a];
              double dot = 0.0;
#pragma unroll
              for (int c = 0; c < 8; ++c) {
                dot = colless2_fma(sw.buf[c * 17 + r], cb_row[c], dot);
              }
              if (bvol_shift != 0) {
                dot = colless2_ldexp_exact(dot, bvol_shift);
              }
              const int s_out = colless2_struct_idx(u_out, a);
              sw.Out[s_out] += dot;
            }
#endif
            __syncwarp();
          }
        }
      }

      // ----------------------------------------------------------------------
      // 2. Configuration-space streaming: surfx & surfy (48-thread disjoint)
      // ----------------------------------------------------------------------
#pragma unroll 1
      for (int d = 0; d < 2; ++d) {
        const long pidx_c = sw.pidx_xy + (long)iz * geo.f_stride[4];
        const int ic_d = (d == 0) ? s.ix : s.iy;
        const int iv_d = (d == 0) ? sw.ivx : sw.ivy;
        const bool is_lo_zf = (geo.zero_flux_flags[d] != 0) && (ic_d == 0);
        const bool is_hi_zf = (geo.zero_flux_flags[d + 5] != 0) && (ic_d == geo.shape[d] - 1);
        if (is_lo_zf && is_hi_zf) {
          continue;
        }
        const bool is_bnd = is_lo_zf || is_hi_zf;
        const int edge = is_lo_zf ? -1 : 1;

        const long pidx_l = pidx_c - geo.f_stride[d];
        const long pidx_r = pidx_c + geo.f_stride[d];
        const long pidx_edge = (edge == -1) ? pidx_r : pidx_l;

        if (geo.skip_thresh > 0.0) {
          double fc0 = f_c[0];
          bool skip = false;
          if (is_bnd) {
            double fe0 = fin[pidx_edge * fin_nc];
            skip = (fabs(fe0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh);
          } else {
            double fl0 = fin[pidx_l * fin_nc];
            double fr0 = fin[pidx_r * fin_nc];
            skip =
              (fabs(fl0) < geo.skip_thresh && fabs(fc0) < geo.skip_thresh &&
               fabs(fr0) < geo.skip_thresh);
          }
          if (skip) {
            continue;
          }
        }

        const double wv = geo.grid_lower_v[d] + (geo.lower_v[d] + iv_d - 0.5) * geo.dxv[2 + d];
        const bool wv_pos = (wv > 0.0);

        bool need_nb = true;
        long pidx_nb = pidx_l;
        double jpos_nb_inv = s.jpos_inv[d][0];
        if (is_bnd) {
          if (edge == -1) {
            need_nb = !wv_pos;
            pidx_nb = pidx_r;
            jpos_nb_inv = s.jpos_inv[d][2];
          } else {
            need_nb = wv_pos;
            pidx_nb = pidx_l;
            jpos_nb_inv = s.jpos_inv[d][0];
          }
        } else {
          pidx_nb = wv_pos ? pidx_l : pidx_r;
          jpos_nb_inv = wv_pos ? s.jpos_inv[d][0] : s.jpos_inv[d][2];
        }

        // Load structured upwind neighbor into sw.buf[0..111].
        double *fnb = sw.buf;
        if (need_nb) {
          const double *f_nb_ptr = fin + pidx_nb * fin_nc;
#pragma unroll
          for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
            fnb[colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])] = f_nb_ptr[m];
          }
          __syncwarp();
        }

        const double jv_d_inv = sw.jv_inv[d];
        const double inv_jc = s.jpos_inv[d][1] * jv_d_inv;
        const double inv_jnb = jpos_nb_inv * jv_d_inv;
        const double ev_c1 = wv_pos ? COLLESS2_C1 : -COLLESS2_C1;

        const double *src_l_arr = nullptr;
        const double *src_r_arr = nullptr;
        double sc_l_arr = 0.0;
        double sc_r_arr = 0.0;
        if (is_bnd) {
          if (edge == -1) {
            src_r_arr = wv_pos ? f_c : fnb;
            sc_r_arr = wv_pos ? inv_jc : inv_jnb;
          } else {
            src_l_arr = wv_pos ? fnb : f_c;
            sc_l_arr = wv_pos ? inv_jnb : inv_jc;
          }
        } else {
          src_l_arr = wv_pos ? fnb : f_c;
          sc_l_arr = wv_pos ? inv_jnb : inv_jc;
          src_r_arr = wv_pos ? f_c : fnb;
          sc_r_arr = wv_pos ? inv_jc : inv_jnb;
        }

        // Evaluate 48 upwind face values (pt=0: u=0..19, pt=1: u=0..19, pt=2: u=0..7) in registers
        // so sw.buf[0..95] can safely store fup_l[48] + fup_r[48] in place!
        auto eval_conf_idx = [&](int idx, double &vl, double &vr) {
          const int pt = (idx < 20) ? 0 : ((idx < 40) ? 1 : 2);
          const int u = idx - pt * 20;
          const int c0 = (pt == 0) ? 0 : ((pt == 1) ? ((d == 0) ? 2 : 1) : ((d == 0) ? 5 : 4));
          const int c1 = (pt == 0) ? ((d == 0) ? 1 : 2) : ((pt == 1) ? 3 : ((d == 0) ? 7 : 6));
          const int c2 = (pt == 0) ? ((d == 0) ? 4 : 5) : ((d == 0) ? 6 : 7);
          const int base = (u < 8) ? (u * 8) : (64 + (u - 8) * 4);
          vl = 0.0;
          if (src_l_arr != nullptr) {
            double res =
              colless2_fma(ev_c1, src_l_arr[base + c1], COLLESS2_C0 * src_l_arr[base + c0]);
            if (u < 8 && pt < 2) {
              res = colless2_fma(COLLESS2_C2, src_l_arr[base + c2], res);
            }
            vl = res * sc_l_arr;
          }
          vr = 0.0;
          if (src_r_arr != nullptr) {
            double res =
              colless2_fma(ev_c1, src_r_arr[base + c1], COLLESS2_C0 * src_r_arr[base + c0]);
            if (u < 8 && pt < 2) {
              res = colless2_fma(COLLESS2_C2, src_r_arr[base + c2], res);
            }
            vr = res * sc_r_arr;
          }
        };

        double vl0, vr0, vl1 = 0.0, vr1 = 0.0;
        eval_conf_idx(lane, vl0, vr0);
        if (lane < 16) {
          eval_conf_idx(lane + 32, vl1, vr1);
        }
        __syncwarp(); // All reads of fnb in sw.buf[0..111] done!
        double *fup_l = sw.buf;
        double *fup_r = sw.buf + 48;
        fup_l[lane] = vl0;
        fup_r[lane] = vr0;
        if (lane < 16) {
          fup_l[lane + 32] = vl1;
          fup_r[lane + 32] = vr1;
        }
        __syncwarp();

        // 48-thread disjoint (sc * dH/dv_d) multiply + scatter into sw.Out[0..111] (zero conflicts).
        const double dv1_d = geo.rdx[2 + d];
        const double sc = geo.rdx[d];
        if (lane < 3) {
          const double h_v = (lane == 0) ? sw.h_lin[d] : sw.h_quad[d];
          const double c_v = (lane == 0) ? COLLESS2_SQRT_3_8 :
                                           ((lane == 1) ? COLLESS2_MV_X01 : COLLESS2_MV_X12);
          sw.buf[96 + lane] = colless2_safe_mul4(sc, dv1_d, h_v, c_v);
        }
        __syncwarp();
        const double md = sw.buf[96];
        const double m01 = sw.buf[97];
        const double m12 = sw.buf[98];

#pragma unroll 1
        for (int idx = lane; idx < 48; idx += COLLESS2_WARP_SIZE) {
          const int pt = (idx < 20) ? 0 : ((idx < 40) ? 1 : 2);
          const int base_pt = pt * 20;
          const int u = idx - base_pt;
          double gl = md * fup_l[idx];
          double gr = md * fup_r[idx];
          int u01, u12;
          colless2_canon_vel_nb(d, u, u01, u12);
          if (u01 >= 0 && (pt < 2 || u01 < 8)) {
            gl = colless2_fma(m01, fup_l[base_pt + u01], gl);
            gr = colless2_fma(m01, fup_r[base_pt + u01], gr);
          }
          if (u12 >= 0 && (pt < 2 || u12 < 8)) {
            gl = colless2_fma(m12, fup_l[base_pt + u12], gl);
            gr = colless2_fma(m12, fup_r[base_pt + u12], gr);
          }

          const int c0 = (pt == 0) ? 0 : ((pt == 1) ? ((d == 0) ? 2 : 1) : ((d == 0) ? 5 : 4));
          const int c1 = (pt == 0) ? ((d == 0) ? 1 : 2) : ((pt == 1) ? 3 : ((d == 0) ? 7 : 6));
          const int base = (u < 8) ? (u * 8) : (64 + (u - 8) * 4);
          const double diff = gl - gr;
          const double sum = gl + gr;
          sw.Out[base + c0] = colless2_fma(COLLESS2_C0, diff, sw.Out[base + c0]);
          sw.Out[base + c1] = colless2_fma(-COLLESS2_C1, sum, sw.Out[base + c1]);
          if (u < 8 && pt < 2) {
            const int c2 = (pt == 0) ? ((d == 0) ? 4 : 5) : ((d == 0) ? 6 : 7);
            sw.Out[base + c2] = colless2_fma(COLLESS2_C2, diff, sw.Out[base + c2]);
          }
        }
        __syncwarp();

        if (!is_bnd && lane == 0) {
          const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
          sw.cfl_tot += fabs(colless2_safe_hvol_fac(
            sc, s.jpos_inv[d][1], dv1_d, jacob_vel[vidx_c * jvel_nc + 3 * d], jv_d_inv, sw.h_lin[d],
            COLLESS2_CONF_CFL_FAC * COLLESS2_SQRT_3
          ));
        }
      }

      // ----------------------------------------------------------------------
      // 3. Single rolled loop over all 4 velocity faces owned by this warp
      //    (keeps only one inlined copy of compute_vel_face for I-cache & regs):
      //    fstep=0: vz_up + combined scatter with carried prev_fz from iz-1
      //    fstep=1: vx_ext (lower if tx==0, upper if tx==1; lazy f_ext load!)
      //    fstep=2: vy_ext (lower if ty==0, upper if ty==1; lazy f_ext load!)
      //    fstep=3: v_int (owned interior face stored into s.iface_{x,y} before B1)
      // ----------------------------------------------------------------------
#pragma unroll 1
      for (int fstep = 0; fstep < 4; ++fstep) {
        const long pidx_c = sw.pidx_xy + (long)iz * geo.f_stride[4];
        const long vidx_c = sw.vidx_xy + (long)iz * geo.vel_stride[2];
        const long hidx_c = sw.hidx_xy + (long)iz * geo.hamil_stride[2];
        const int ivx = sw.ivx;
        const int ivy = sw.ivy;
        const int tx = warp_id & 1;
        const int ty = warp_id >> 1;
        const int flags = sw.flags;

        bool active = false;
        int fdir = 0;
        bool is_lower_for_me = false;
        bool add_cfl_to_me = false;
        const double *fl_s = f_c;
        const double *fr_s = f_c;
        const double *f_ext_glob = nullptr;
        double *m_out = sw.buf;
        long vidx_l = vidx_c, vidx_r = vidx_c, hidx_r = hidx_c;

        if (fstep == 0) {
          fdir = 2;
          if (iz + 1 < nvz) {
            active = true;
            fl_s = f_c;
            fr_s = s.F_buf[1 - (iz & 1)][warp_id];
            vidx_r = vidx_c + geo.vel_stride[2];
            hidx_r = hidx_c + geo.hamil_stride[2];
          }
        } else if (fstep == 1) {
          fdir = 0;
          if (tx == 0 && ivx > 0) {
            active = true;
            is_lower_for_me = true;
            add_cfl_to_me = true;
            fl_s = nullptr;
            fr_s = f_c;
            f_ext_glob = fin + (pidx_c - geo.f_stride[2]) * fin_nc;
            vidx_l = vidx_c - geo.vel_stride[0];
          } else if (tx == 1 && (ivx + 1 < geo.shape[2])) {
            active = true;
            fl_s = f_c;
            fr_s = nullptr;
            f_ext_glob = fin + (pidx_c + geo.f_stride[2]) * fin_nc;
            vidx_r = vidx_c + geo.vel_stride[0];
            hidx_r = hidx_c + geo.hamil_stride[0];
          }
        } else if (fstep == 2) {
          fdir = 1;
          if (ty == 0 && ivy > 0) {
            active = true;
            is_lower_for_me = true;
            add_cfl_to_me = true;
            fl_s = nullptr;
            fr_s = f_c;
            f_ext_glob = fin + (pidx_c - geo.f_stride[3]) * fin_nc;
            vidx_l = vidx_c - geo.vel_stride[1];
          } else if (ty == 1 && (ivy + 1 < geo.shape[3])) {
            active = true;
            fl_s = f_c;
            fr_s = nullptr;
            f_ext_glob = fin + (pidx_c + geo.f_stride[3]) * fin_nc;
            vidx_r = vidx_c + geo.vel_stride[1];
            hidx_r = hidx_c + geo.hamil_stride[1];
          }
        } else {
          const int curr_f = iz & 1;
          if (warp_id == 0 && (flags & 2)) {
            active = true;
            fdir = 0;
            fl_s = s.F_buf[curr_f][0];
            fr_s = s.F_buf[curr_f][1];
            m_out = s.iface_x[0];
            vidx_r = vidx_c + geo.vel_stride[0];
            hidx_r = hidx_c + geo.hamil_stride[0];
          } else if (warp_id == 3) {
            active = true;
            fdir = 0;
            is_lower_for_me = true;
            add_cfl_to_me = true;
            fl_s = s.F_buf[curr_f][2];
            fr_s = s.F_buf[curr_f][3];
            m_out = s.iface_x[1];
            vidx_l = vidx_c - geo.vel_stride[0];
          } else if (warp_id == 2) {
            active = true;
            fdir = 1;
            is_lower_for_me = true;
            add_cfl_to_me = true;
            fl_s = s.F_buf[curr_f][0];
            fr_s = s.F_buf[curr_f][2];
            m_out = s.iface_y[0];
            vidx_l = vidx_c - geo.vel_stride[1];
          } else if (warp_id == 1 && (flags & 4)) {
            active = true;
            fdir = 1;
            fl_s = s.F_buf[curr_f][1];
            fr_s = s.F_buf[curr_f][3];
            m_out = s.iface_y[1];
            vidx_r = vidx_c + geo.vel_stride[1];
            hidx_r = hidx_c + geo.hamil_stride[1];
          }
        }

        if (lane == 0 && active) {
          sw.fmeta = fdir | (is_lower_for_me ? 4 : 0) | (add_cfl_to_me ? 8 : 0);
        }

        double cfl_f = 0.0;
        if (active) {
          cfl_f = colless2_fused_compute_vel_face(
            lane, fdir, geo, s.eb, hamil + hidx_r * hamil_nc, jvs + vidx_l * jvs_nc,
            jvs + vidx_r * jvs_nc, fl_s, fr_s, f_ext_glob, m_out, sw
          );
        }

        if (fstep == 0) {
          const bool has_lo = (iz > 0);
          const bool has_hi = active;
          if (has_lo || has_hi) {
            colless2_fused_scatter_vz_pair_struct(
              lane, has_lo, has_hi, (sw.skip_v_mask & 4) == 0, geo.rdx[4], sw.prev_fz, sw.buf,
              sw.Out
            );
            if (lane == 0) {
              if (has_lo) {
                sw.cfl_tot += sw.prev_fz_cfl;
              }
              if (has_hi) {
                sw.prev_fz_cfl = cfl_f;
                sw.prev_fz_fl0 = f_c[0];
              }
            }
          }
          continue;
        }

        if (!active) {
          continue;
        }

        const int fmeta = sw.fmeta;
        const int fdir_out = fmeta & 3;
        const bool lower_out = (fmeta & 4) != 0;
        const bool cfl_out = (fmeta & 8) != 0;

        if (lane == 0) {
          if (cfl_out) {
            sw.cfl_tot += cfl_f;
          } else if (fstep == 3) {
            if (warp_id == 0) {
              s.icfl_x[0] = cfl_f;
            } else if (warp_id == 1) {
              s.icfl_y[1] = cfl_f;
            }
          }
        }

        if ((sw.skip_v_mask & (1 << fdir_out)) == 0) {
          colless2_fused_scatter_vel_face_struct(
            lane, fdir_out, lower_out, geo.rdx[2 + fdir_out], m_out, sw.Out
          );
        } else {
          // A1 WAR guard: finish all lanes' sw.fmeta reads before lane 0 overwrites it next fstep.
          __syncwarp();
        }
      }
    }
    __syncthreads(); // B1: all s.iface_{x,y} and s.icfl_{x,y} ready; all F_buf[nxt] loaded.

    // ------------------------------------------------------------------------
    // Loop stage 2 consume: Consume partner interior face, write rhs & cflrate
    // ------------------------------------------------------------------------
    if (valid_w) {
      const int flags = sw.flags;
      const int skip_v_mask = sw.skip_v_mask;
      int p_dir = -1;
      bool p_lower = false;
      const double *p_src = nullptr;
      if (warp_id == 0 && (flags & 4)) {
        p_dir = 1;
        p_lower = false;
        p_src = s.iface_y[0];
      } else if (warp_id == 1) {
        if (lane == 0) {
          sw.cfl_tot += s.icfl_x[0];
        }
        p_dir = 0;
        p_lower = true;
        p_src = s.iface_x[0];
      } else if (warp_id == 2 && (flags & 2)) {
        p_dir = 0;
        p_lower = false;
        p_src = s.iface_x[1];
      } else if (warp_id == 3) {
        if (lane == 0) {
          sw.cfl_tot += s.icfl_y[1];
        }
        p_dir = 1;
        p_lower = true;
        p_src = s.iface_y[1];
      }
      if (p_dir >= 0 && (skip_v_mask & (1 << p_dir)) == 0) {
        colless2_fused_scatter_vel_face_struct(
          lane, p_dir, p_lower, geo.rdx[2 + p_dir], p_src, sw.Out
        );
      }

      // Single coalesced writeback to rhs (repacking structured Out[112] -> stock layout).
      const long rhs_idx = sw.rhs_xy + (long)iz * geo.rhs_stride[4];
      double *rhs_cell = rhs + rhs_idx * rhs_nc;
      if (geo.overwrite_rhs) {
#pragma unroll
        for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
          rhs_cell[m] = sw.Out[colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])];
        }
      } else {
#pragma unroll
        for (int m = lane; m < 112; m += COLLESS2_WARP_SIZE) {
          rhs_cell[m] += sw.Out[colless2_ldg(&gkyl_vc_p2_stock_to_struct_2x[m])];
        }
      }

      if (lane == 0) {
        const long pidx_c = sw.pidx_xy + (long)iz * geo.f_stride[4];
        double *cfl_cell = cflrate + pidx_c * cfl_nc;
        if (geo.overwrite_cflrate) {
          cfl_cell[0] = sw.cfl_tot;
        } else {
          cfl_cell[0] += sw.cfl_tot;
        }
      }
    }
    __syncthreads(); // B2: protects s.iface_{x,y} and s.F_buf[curr] before next iz!
  }

  // Epilogue: 1 CTA-level atomicAdd of 24 doubles into m1i_out when fused M1i is requested.
  // B2 at iz = Nvz - 1 already synchronized s.m1i[0..3][0..23] across all 4 warps.
  if (m1i_out != nullptr && warp_id == 0 && lane < 24) {
    double sum =
      (s.warp[0].m1i[lane] + s.warp[1].m1i[lane]) + (s.warp[2].m1i[lane] + s.warp[3].m1i[lane]);
    atomicAdd(m1i_out + s.cidx * m1i_nc + lane, sum);
  }
}

} // namespace

extern "C" {

bool
gkyl_dg_vlasov_colless_2x3v_p2_supported(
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
  if (conf_basis->ndim != 2 || conf_basis->poly_order != 2 ||
      conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || conf_basis->num_basis != 8) {
    return false;
  }
  if (phase_basis->ndim != 5 || phase_basis->poly_order != 2 ||
      phase_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || phase_basis->num_basis != 112) {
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
  // Require velocity zero-flux boundaries on all 6 velocity edges; conf edges may be 0 or 1.
  if (!zero_flux_flags[2] || !zero_flux_flags[3] || !zero_flux_flags[4] || !zero_flux_flags[7] ||
      !zero_flux_flags[8] || !zero_flux_flags[9]) {
    return false;
  }
  return true;
}

void
gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *vel_flux_surf
)
{
  if (inp->phase_range->volume <= 0) {
    return;
  }
  struct colless2_geom geo = colless2_build_geom(inp);
  long nblocks_l = (long)geo.shape[0] * geo.shape[1] * geo.n_vblocks;
  assert(nblocks_l > 0 && nblocks_l <= INT_MAX);
  int nblocks = (int)nblocks_l;

  colless2_vel_flux_surf_ker<<<nblocks, COLLESS2_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)inp->hamil->data, (int)inp->hamil->ncomp,
    inp->qmem ? (const double *)inp->qmem->data : nullptr, inp->qmem ? (int)inp->qmem->ncomp : 0,
    (const double *)inp->jacob_vel_surf->data, (int)inp->jacob_vel_surf->ncomp,
    (const double *)fin->data, (int)fin->ncomp, (double *)cflrate->data, (int)cflrate->ncomp,
    (double *)vel_flux_surf->data, (int)vel_flux_surf->ncomp
  );
}

void
gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  const struct gkyl_array *vel_flux_surf, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (inp->phase_range->volume <= 0) {
    return;
  }
  struct colless2_geom geo = colless2_build_geom(inp);
  long nblocks_l = (long)geo.n_vblocks * ((long)geo.shape[0] * geo.shape[1]);
  assert(nblocks_l > 0 && nblocks_l <= INT_MAX);
  int nblocks = (int)nblocks_l;

  colless2_hyper_dg_ker<<<nblocks, COLLESS2_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)inp->jacob_pos->data, (int)inp->jacob_pos->ncomp,
    (const double *)inp->jacob_vel->data, (int)inp->jacob_vel->ncomp,
    (const double *)inp->hamil->data, (int)inp->hamil->ncomp,
    inp->qmem ? (const double *)inp->qmem->data : nullptr, inp->qmem ? (int)inp->qmem->ncomp : 0,
    (const double *)vel_flux_surf->data, (int)vel_flux_surf->ncomp, (const double *)fin->data,
    (int)fin->ncomp, (double *)cflrate->data, (int)cflrate->ncomp, (double *)rhs->data,
    (int)rhs->ncomp
  );
}

void
gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_2x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
)
{
  if (m1i_out) {
    gkyl_array_clear_range(m1i_out, 0.0, inp->conf_range);
  }
  if (inp->phase_range->volume <= 0) {
    return;
  }
  struct colless2_geom geo = colless2_build_geom(inp);
  long n_vxt = (geo.shape[2] + 1) >> 1;
  long n_vyt = (geo.shape[3] + 1) >> 1;
  long nblocks_l = (n_vxt * n_vyt) * ((long)geo.shape[0] * geo.shape[1]);
  assert(nblocks_l > 0 && nblocks_l <= INT_MAX);
  int nblocks = (int)nblocks_l;

  colless2_fused_advance_ker<<<nblocks, COLLESS2_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)inp->jacob_pos->data, (int)inp->jacob_pos->ncomp,
    (const double *)inp->jacob_vel->data, (int)inp->jacob_vel->ncomp,
    (const double *)inp->jacob_vel_surf->data, (int)inp->jacob_vel_surf->ncomp,
    (const double *)inp->hamil->data, (int)inp->hamil->ncomp,
    inp->qmem ? (const double *)inp->qmem->data : nullptr, inp->qmem ? (int)inp->qmem->ncomp : 0,
    (const double *)fin->data, (int)fin->ncomp, (double *)cflrate->data, (int)cflrate->ncomp,
    (double *)rhs->data, (int)rhs->ncomp, m1i_out ? (double *)m1i_out->data : nullptr,
    m1i_out ? (int)m1i_out->ncomp : 0
  );
}

} // extern "C"
