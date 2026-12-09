/* -*- c++ -*- */

// Direct non-RDC CUDA fused fast path for 1x2v serendipity p=2 collisionless
// Vlasov-Maxwell updates (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE,
// GKYL_FIELD_E_B, identity position/velocity maps, HO velocity surface fluxes,
// velocity zero-flux boundaries).
//
// Architecture:
//   - Compiled with -rdc=false (STACK:0, LOCAL:0), honoring USE_STRICT_FP=1.
//   - 2D (ivx, ivy) velocity tile per (ix) CTA (no ivz sweep, no double-buffering):
//       * <TX=16, TY=2> when Nvy <= 2 (~18.7 KiB SMEM).
//       * <TX=8,  TY=4> when Nvy >= 3 (~16.4 KiB SMEM).
//   - Phase 0: Warp 0 prepares 1D conf fields (Ex, Ey, Bz modal + 4-pt GL4 + symmetric 3x3
//     contraction matrices); all 128 threads cooperatively load interior + in-bounds vel halo
//     f_tile (skipping OOB vel boundaries & unused corners). Barrier B0.
//   - Phase 1: 8 half-warps (16 lanes each, strictly masked via half_mask = 0x0000ffff /
//     0xffff0000 for Volta/Blackwell ITS) compute each unique interior vx- and vy-face flux
//     ONCE via exact 16-node (4x4 GL4) tensor-factored Lax flux with exponent-safe band
//     peeling. Barrier B1.
//   - Phase 2: 4 threads/cell (sub = tid & 3, each owning 5 phase modes: u=sub [3] +
//     u=sub+4 [2]) compute x-streaming vol/surf, pure-modal E_vol + Bz_vol (hot/cold
//     exponent-safe paths), lift vx-/vx+/vy-/vy+ fluxes from SMEM, write rhs & cflrate, and
//     unconditionally accumulate M1i (6 components) into CTA-local warp/SMEM reduction
//     (Barrier B2 iff m1i_out != NULL) -> 6 scalar atomicAdds per CTA.

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov_colless_1x2v_p2_priv.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

namespace
{

constexpr int C12_THREADS = 128; // 4 warps = 8 half-warps = 32 cells * 4 threads/cell.
constexpr int C12_WARPS = 4;
constexpr int C12_NPHASE = 20;
constexpr int C12_NSURF = 8;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
constexpr int C12_MIN_CTAS = 4;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
constexpr int C12_MIN_CTAS = 6;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
constexpr int C12_MIN_CTAS = 4;
#else
constexpr int C12_MIN_CTAS = 3;
#endif

// Exact orthonormal 1D Legendre & 2v Hamiltonian constants (verified symbolically against
// stock 1x2v_ser_p2 C kernels; note 2v has no P0(vz)=1/sqrt(2) factor so DH_LIN/DH_QUAD
// are sqrt(2) larger than 3v).
constexpr double C12_C0 = 0.707106781186547573; // 1/sqrt(2)
constexpr double C12_C1 = 1.22474487139158894; // sqrt(3/2)
constexpr double C12_C2 = 1.58113883008418976; // sqrt(5/2)
constexpr double C12_SQRT3 = 1.73205080756887719; // sqrt(3)
constexpr double C12_SQRT5 = 2.23606797749978981; // sqrt(5)
constexpr double C12_SQRT15 = 3.87298334620741702; // sqrt(15)
constexpr double C12_TWO_INV_SQRT5 = 0.894427190999915855; // 2/sqrt(5)
constexpr double C12_DH_LIN = 0.866025403784438647; // sqrt(3)/2
constexpr double C12_DH_QUAD = 3.35410196624968473; // 3*sqrt(5)/2
constexpr double C12_MV_01 = 1.93649167310370851; // sqrt(15)/2

// 1D 4-point Gauss-Legendre orthonormal Legendre values at positive nodes x_0 > x_1 > 0.
constexpr double C12_P1_0 = 1.05467228119388534;
constexpr double C12_P1_1 = 0.416390039500913023;
constexpr double C12_P2_0 = 0.968184464684403112;
constexpr double C12_P2_1 = -0.516430513231777466;

// Weighted Gauss-Legendre projection factors w_q * P_m(|x_q|).
constexpr double C12_W0_0 = 0.245970519865289949;
constexpr double C12_W0_1 = 0.461136261321257568;
constexpr double C12_W1_0 = 0.366872863045464126;
constexpr double C12_W1_1 = 0.271546746793544624;
constexpr double C12_W2_0 = 0.336787657027281695;

// 2v |dH/dv_t| quadratic factor (3*sqrt(5)/2)*|x_q| at GL4 nodes.
constexpr double C12_D1_GL4_0 = 2.88833899592661281;
constexpr double C12_D1_GL4_1 = 1.14033108677558603;

// 1D orthonormal p=2 Legendre triple-product constants.
constexpr double C12_M1D_C1 = 0.632455532033675882; // sqrt(2/5)
constexpr double C12_M1D_C2 = 0.451753951452625646; // sqrt(10)/7

// Canonical 1x2v structured layout: phase_idx[u][a] for u in 0..7, a in 0..2 (-1 if absent).
__device__ static const int8_t ro_phase_idx_1x2v[8][3] = {{0, 1, 7},    {2, 4, 11},  {3, 5, 13},
                                                          {6, 10, 17},  {8, 12, -1}, {9, 15, -1},
                                                          {14, 18, -1}, {16, 19, -1}};

// Velocity-face trace map [vdir][surf_s][normal_m] -> phase mode or -1 (vdir=0:vx, 1:vy).
__device__ static const int8_t ro_vel_trace_1x2v[2][8][3] = {
  // vx (d=1)
  {{0, 2, 8},
   {1, 4, 12},
   {3, 6, 14},
   {5, 10, 18},
   {7, 11, -1},
   {9, 16, -1},
   {13, 17, -1},
   {15, 19, -1}},
  // vy (d=2)
  {{0, 3, 9},
   {1, 5, 15},
   {2, 6, 16},
   {4, 10, 19},
   {7, 13, -1},
   {8, 14, -1},
   {11, 17, -1},
   {12, 18, -1}}
};

// Inverse phase->(surf_s, normal_m) tables for velocity surface lift (vdir=0:vx, 1:vy).
__device__ static const int8_t ro_pm_s_1x2v[2][20] = {
  // vx
  {0, 1, 0, 2, 1, 3, 2, 4, 0, 5, 3, 4, 1, 6, 2, 7, 5, 6, 3, 7},
  // vy
  {0, 1, 2, 0, 3, 1, 2, 4, 5, 0, 3, 6, 7, 4, 5, 1, 2, 6, 7, 3}
};
__device__ static const int8_t ro_pm_m_1x2v[2][20] = {
  // vx
  {0, 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 1, 2, 0, 2, 0, 1, 1, 2, 1},
  // vy
  {0, 0, 0, 1, 0, 1, 1, 0, 0, 2, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2}
};

// Geometry / stride descriptor passed by value to the CUDA kernel.
struct colless_1x2v_geom {
  long pa[4]; // phase_range linear coeffs (a0 + i0*a1 + i1*a2 + i2*a3).
  long ra[4]; // rhs_range linear coeffs shifted so (i0,i1,i2) maps phase_lo -> rhs_lo.
  long ca[2]; // conf_range linear coeffs (a0 + i0*a1).
  long va[3]; // vel_range linear coeffs (a0 + i1*a1 + i2*a2).
  long ha[3]; // hamil_range linear coeffs (a0 + i1*a1 + i2*a2).
  int lo[3]; // phase_range lower[0..2].
  int hi[3]; // phase_range upper[0..2].
  int shape[3]; // phase_range shape[0..2].
  double glo1; // phase_grid->lower[1] (for wv = xc[1]).
  double dx[3];
  double rdx[3]; // 2.0 / dx[d].
  double skip_thresh_scaled;
  int zero_flux[6];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

static struct colless_1x2v_geom
build_colless_1x2v_geom(const struct gkyl_dg_vlasov_colless_1x2v_p2_inp *inp)
{
  struct colless_1x2v_geom g = {};
  const struct gkyl_range *pr = inp->phase_range;
  const struct gkyl_range *rr = inp->rhs_range ? inp->rhs_range : pr;
  const struct gkyl_range *cr = inp->conf_range;
  const struct gkyl_range *vr = inp->vel_range;
  const struct gkyl_range *hr = inp->hamil_range;

  for (int d = 0; d < 3; ++d) {
    g.lo[d] = pr->lower[d];
    g.hi[d] = pr->upper[d];
    g.shape[d] = pr->upper[d] - pr->lower[d] + 1;
    assert(rr->upper[d] - rr->lower[d] + 1 == g.shape[d]);
    g.dx[d] = inp->phase_grid->dx[d];
    g.rdx[d] = 2.0 / inp->phase_grid->dx[d];
  }
  g.glo1 = inp->phase_grid->lower[1];

  g.pa[0] = pr->ac[0];
  g.pa[1] = pr->ac[1];
  g.pa[2] = pr->ac[2];
  g.pa[3] = pr->ac[3];

  g.ra[1] = rr->ac[1];
  g.ra[2] = rr->ac[2];
  g.ra[3] = rr->ac[3];
  const long r_base = gkyl_range_idx(rr, rr->lower);
  g.ra[0] = r_base - g.lo[0] * g.ra[1] - g.lo[1] * g.ra[2] - g.lo[2] * g.ra[3];

  g.ca[0] = cr->ac[0];
  g.ca[1] = cr->ac[1];
  g.va[0] = vr->ac[0];
  g.va[1] = vr->ac[1];
  g.va[2] = vr->ac[2];
  g.ha[0] = hr->ac[0];
  g.ha[1] = hr->ac[1];
  g.ha[2] = hr->ac[2];

  // Match stock dg_vlasov / dg_vlasov_vel_flux_surf exact scaling: skip_cell_thresh * pow(sqrt(2), pdim).
  const int pdim = 3;
  g.skip_thresh_scaled =
    (inp->skip_cell_thresh > 0.0) ? (inp->skip_cell_thresh * pow(sqrt(2.0), (double)pdim)) : -1.0;
  for (int d = 0; d < 6; ++d) {
    g.zero_flux[d] = inp->zero_flux_flags[d];
  }
  g.has_E = inp->has_E;
  g.has_B = inp->has_B;
  g.overwrite_rhs = inp->overwrite_rhs;
  g.overwrite_cflrate = inp->overwrite_cflrate;
  return g;
}

__device__ __forceinline__ long
ridx_1d(const long a[2], int i0)
{
  return a[0] + (long)i0 * a[1];
}

__device__ __forceinline__ long
ridx_2d(const long a[3], int i0, int i1)
{
  return a[0] + (long)i0 * a[1] + (long)i1 * a[2];
}

__device__ __forceinline__ long
ridx_3d(const long a[4], int i0, int i1, int i2)
{
  return a[0] + (long)i0 * a[1] + (long)i1 * a[2] + (long)i2 * a[3];
}

// -----------------------------------------------------------------------------
// IEEE-754 strict-FP & exponent-safe arithmetic helpers (zero libdevice calls,
// zero stack, matching 1x3v/2x3v strict-FP guarantees).
// -----------------------------------------------------------------------------

__device__ __forceinline__ double
c12_fma(double a, double b, double c)
{
#ifdef GKYL_FP_CONTRACT_OFF
  return a * b + c;
#else
  return fma(a, b, c);
#endif
}

__device__ __forceinline__ double
c12_mul_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

__device__ __forceinline__ double
c12_add_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

__device__ __forceinline__ bool
c12_is_finite(double x)
{
  return (((unsigned)__double2hiint(x)) & 0x7ff00000u) != 0x7ff00000u;
}

__device__ __forceinline__ bool
c12_is_finite_nonzero(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  return ((hi & 0x7ff00000u) != 0x7ff00000u) && ((hi | lo) != 0u);
}

// Safe band e in [-200, +200] (biased [823, 1223] = [0x337, 0x4c7], span 0x190).
__device__ __forceinline__ bool
c12_in_safe_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x33700000u) <= 0x19000000u;
}

__device__ __forceinline__ bool
c12_in_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x33700000u) <= 0x19000000u);
}

// Tighter volume band e in [-120, +120] (biased [903, 1143] = [0x387, 0x477], span 0x0f0)
// so triple products rdx * rdx * B * h * f stay strictly normal without scaling.
__device__ __forceinline__ bool
c12_in_vol_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x38700000u) <= 0x0f000000u;
}

__device__ __forceinline__ bool
c12_in_vol_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x38700000u) <= 0x0f000000u);
}

__device__ __forceinline__ double
c12_norm_split(double x, int &e_out)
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

__device__ __forceinline__ double
c12_ldexp_exact(double x, int e)
{
  int ex;
  const double m = c12_norm_split(x, ex);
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

// Exponent-separated multiply: (am * 2^ae) * (bm * 2^be) -> (out_m * 2^out_e).
__device__ __forceinline__ double
c12_scaled_mul(double am, int ae, double bm, int be, int &oe)
{
  if (!c12_is_finite(am) || !c12_is_finite(bm)) {
    oe = 0;
    return am * bm;
  }
  if (am == 0.0 || bm == 0.0) {
    oe = 0;
    return am * bm;
  }
  int ea = 0, eb = 0, ep = 0;
  const double ma = c12_norm_split(am, ea);
  const double mb = c12_norm_split(bm, eb);
  const double mp = c12_norm_split(c12_mul_rn(ma, mb), ep);
  oe = ae + be + ea + eb + ep;
  return mp;
}

// Exponent-separated accumulate: (am, ae) += (bm, be), preserving nonfinite IEEE classes.
__device__ __forceinline__ void
c12_scaled_add(double &am, int &ae, double bm, int be)
{
  if (!c12_is_finite(am) || !c12_is_finite(bm)) {
    am = c12_add_rn(am, bm);
    ae = 0;
    return;
  }
  if (bm == 0.0) {
    return;
  }
  if (am == 0.0) {
    int eb = 0;
    am = c12_norm_split(bm, eb);
    ae = be + eb;
    return;
  }
  int ea = 0, eb = 0;
  double ma = c12_norm_split(am, ea);
  double mb = c12_norm_split(bm, eb);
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
  const double s = c12_add_rn(ma, c12_ldexp_exact(mb, -diff));
  if (s == 0.0) {
    am = 0.0;
    ae = 0;
    return;
  }
  int es = 0;
  am = c12_norm_split(s, es);
  ae = ea + es;
}

// Descending-exponent 3-way scaled sum (exact order-invariant cancellation on wide-span modes).
__device__ __forceinline__ double
c12_scaled_add3(double m0, int e0, double m1, int e1, double m2, int e2, int &oe)
{
  // Put nonfinite first, else sort descending by (is_nz, exp, |m|).
  auto swap_pair = [](double &a, int &ea, double &b, int &eb) {
    const double tm = a;
    a = b;
    b = tm;
    const int te = ea;
    ea = eb;
    eb = te;
  };
  auto less_prio = [](double a, int ea, double b, int eb) -> bool {
    const bool fa = c12_is_finite(a);
    const bool fb = c12_is_finite(b);
    if (fa != fb) {
      return fa; // nonfinite has higher priority
    }
    if (!fa) {
      return false;
    }
    const bool za = (a == 0.0);
    const bool zb = (b == 0.0);
    if (za != zb) {
      return za;
    }
    if (za) {
      return false;
    }
    if (ea != eb) {
      return ea < eb;
    }
    return fabs(a) < fabs(b);
  };
  if (less_prio(m0, e0, m1, e1)) {
    swap_pair(m0, e0, m1, e1);
  }
  if (less_prio(m1, e1, m2, e2)) {
    swap_pair(m1, e1, m2, e2);
  }
  if (less_prio(m0, e0, m1, e1)) {
    swap_pair(m0, e0, m1, e1);
  }
  double sm = m0;
  int se = e0;
  c12_scaled_add(sm, se, m1, e1);
  c12_scaled_add(sm, se, m2, e2);
  oe = se;
  return sm;
}

// Exponent-safe 1D p=2 modal eval at GL4 node (p1, p2) with C0*f0 + p1*f1 + p2*f2.
__device__ __forceinline__ double
c12_eval_1d_safe(double f0, double f1, double f2, double p1, double p2)
{
  if (c12_in_safe_band(f0) && c12_in_safe_band(f1) && c12_in_safe_band(f2)) {
    return c12_fma(p2, f2, c12_fma(p1, f1, C12_C0 * f0));
  }
  int e0 = 0, e1 = 0, e2 = 0, oe = 0;
  const double m0 = c12_scaled_mul(C12_C0, 0, f0, 0, e0);
  const double m1 = c12_scaled_mul(p1, 0, f1, 0, e1);
  const double m2 = c12_scaled_mul(p2, 0, f2, 0, e2);
  const double sm = c12_scaled_add3(m0, e0, m1, e1, m2, e2, oe);
  return c12_ldexp_exact(sm, oe);
}

// Exponent-safe (rdx / jv) * h * c.
__device__ __forceinline__ double
c12_safe_dh_term(double rdx, double jv, double h, double c)
{
  if (c12_in_safe_band_nz(rdx) && (jv > 0.0) && c12_in_safe_band_nz(jv) && c12_in_safe_band(h)) {
    const double sc = (jv == 1.0) ? rdx : (rdx / jv);
    return (sc * h) * c;
  }
  if (c12_is_finite(rdx) && (jv > 0.0) && c12_is_finite_nonzero(jv) && c12_is_finite(h)) {
    if (h == 0.0 || rdx == 0.0) {
      return 0.0;
    }
    int er = 0, ej = 0, eh = 0, ec = 0;
    const double mr = c12_norm_split(rdx, er);
    const double mj = (jv == 1.0) ? 1.0 : c12_norm_split(jv, ej);
    const double mh = c12_norm_split(h, eh);
    const double mc = c12_norm_split(c, ec);
    const double q = (jv == 1.0) ? ((mr * mh) * mc) : (((mr / mj) * mh) * mc);
    return c12_ldexp_exact(q, er - ej + eh + ec);
  }
  const double sc = (jv == 1.0) ? rdx : (rdx / jv);
  return (sc * h) * c;
}

// Exponent-safe velocity CFL frequency: 2.5 * dv1 * amax / jmin, with exact (jmin==1.0) fast path.
__device__ __forceinline__ double
c12_safe_cfl(double dv1, double amax, double jmin)
{
  const unsigned hi_a = ((unsigned)__double2hiint(amax)) & 0x7fffffffu;
  const unsigned lo_a = (unsigned)__double2loint(amax);
  const unsigned exp_a = hi_a & 0x7ff00000u;
  const bool amax_ok = ((hi_a | lo_a) == 0u) || ((exp_a - 0x19d00000u) <= 0x4c400000u);
  if (c12_in_safe_band_nz(dv1) && (jmin > 0.0) && c12_in_safe_band_nz(jmin) && amax_ok) {
    const double num = (2.5 * dv1) * amax;
    return (jmin == 1.0) ? num : (num / jmin);
  }
  if (c12_is_finite_nonzero(dv1) && c12_is_finite_nonzero(amax) && (jmin > 0.0) &&
      c12_is_finite_nonzero(jmin)) {
    int ed = 0, ea = 0, ej = 0;
    const double md = c12_norm_split(dv1, ed);
    const double ma = c12_norm_split(amax, ea);
    const double mj = (jmin == 1.0) ? 1.0 : c12_norm_split(jmin, ej);
    const double q = (jmin == 1.0) ? ((2.5 * md) * ma) : (((2.5 * md) * ma) / mj);
    return c12_ldexp_exact(q, ed + ea - ej);
  }
  if (c12_is_finite(dv1) && ((hi_a | lo_a) == 0u) && (jmin > 0.0) && c12_is_finite(jmin)) {
    return 0.0;
  }
  const double num = (2.5 * dv1) * amax;
  return (jmin == 1.0) ? num : (num / jmin);
}

// Exponent-safe Lorentz force E + sgn_b * Bz * dH_dv_t (2v has a single magnetic term).
__device__ __forceinline__ double
c12_lorentz_alpha_2v(double E, double Bz_signed, double dh_t)
{
  if (c12_in_safe_band(E) && c12_in_safe_band(Bz_signed) && c12_in_safe_band(dh_t)) {
    return c12_fma(Bz_signed, dh_t, E);
  }
  if (c12_is_finite(E) && c12_is_finite(Bz_signed) && c12_is_finite(dh_t)) {
    int eb = 0, ee = 0;
    const double mb = c12_scaled_mul(Bz_signed, 0, dh_t, 0, eb);
    double sm = c12_norm_split(E, ee);
    c12_scaled_add(sm, ee, mb, eb);
    return c12_ldexp_exact(sm, ee);
  }
  return c12_fma(Bz_signed, dh_t, E);
}

// Build symmetric 3x3 1D modal multiplication matrix M(g) = [m00, m01, m02, m11, m12, m22].
__device__ __forceinline__ void
c12_build_m3(double g0, double g1, double g2, double m[6])
{
  const double m00 = C12_C0 * g0;
  m[0] = m00;
  m[1] = C12_C0 * g1;
  m[2] = C12_C0 * g2;
  m[3] = c12_fma(C12_M1D_C1, g2, m00);
  m[4] = C12_M1D_C1 * g1;
  m[5] = c12_fma(C12_M1D_C2, g2, m00);
}

// Build exponent-separated symmetric 3x3 modal matrix M(g * 2^eg) -> (mm[6], me[6]).
__device__ __forceinline__ void
c12_build_m3_scaled(
  double g0, int eg0, double g1, int eg1, double g2, int eg2, double mm[6], int me[6]
)
{
  mm[0] = c12_scaled_mul(g0, eg0, C12_C0, 0, me[0]);
  mm[1] = c12_scaled_mul(g1, eg1, C12_C0, 0, me[1]);
  mm[2] = c12_scaled_mul(g2, eg2, C12_C0, 0, me[2]);
  mm[4] = c12_scaled_mul(g1, eg1, C12_M1D_C1, 0, me[4]);
  int ec1 = 0, ec2 = 0;
  const double c1g2 = c12_scaled_mul(g2, eg2, C12_M1D_C1, 0, ec1);
  const double c2g2 = c12_scaled_mul(g2, eg2, C12_M1D_C2, 0, ec2);
  mm[3] = mm[0];
  me[3] = me[0];
  c12_scaled_add(mm[3], me[3], c1g2, ec1);
  mm[5] = mm[0];
  me[5] = me[0];
  c12_scaled_add(mm[5], me[5], c2g2, ec2);
}

__device__ __forceinline__ int
c12_sym3_idx(int a, int b)
{
  const int lo = (a < b) ? a : b;
  const int hi = (a < b) ? b : a;
  return (lo == 0) ? hi : ((lo == 1) ? (2 + hi) : 5);
}

// Streaming 2v Ghat multiplication by dH/dvx in 8-mode 2v basis (matching surfx_1x2v).
__device__ __forceinline__ double
c12_ghat_x_row(int u, const double fv[8], double h1, double h4)
{
  const double d = C12_DH_LIN * h1;
  switch (u) {
    case 0:
      return c12_fma(C12_MV_01 * h4, fv[1], d * fv[0]);
    case 1:
      return c12_fma(h4, c12_fma(C12_SQRT3, fv[4], C12_MV_01 * fv[0]), d * fv[1]);
    case 2:
      return c12_fma(C12_MV_01 * h4, fv[3], d * fv[2]);
    case 3:
      return c12_fma(h4, c12_fma(C12_SQRT3, fv[6], C12_MV_01 * fv[2]), d * fv[3]);
    case 4:
      return c12_fma(C12_SQRT3 * h4, fv[1], d * fv[4]);
    case 5:
      return c12_fma(C12_MV_01 * h4, fv[7], d * fv[5]);
    case 6:
      return c12_fma(C12_SQRT3 * h4, fv[3], d * fv[6]);
    default: // u == 7
      return c12_fma(C12_MV_01 * h4, fv[5], d * fv[7]);
  }
}

// Compute 1x2v Bz_vol velocity-contracted value for (u, conf_col b) on hot path using
// non-contracted IEEE mul/add so symmetric pairs cancel identically to 0.0.
__device__ __forceinline__ double
c12_bvol_vel_hot(int u, int b, const double *fc, double H1, double H2, double H4, double H5)
{
  auto f_ub = [&](int uu) -> double {
    const int m = __ldg(&ro_phase_idx_1x2v[uu][b]);
    return (m >= 0) ? fc[m] : 0.0;
  };
  switch (u) {
    case 1:
      return c12_add_rn(c12_mul_rn(C12_SQRT3 * H2, f_ub(0)), c12_mul_rn(H5, f_ub(2)));
    case 2:
      return -c12_add_rn(c12_mul_rn(C12_SQRT3 * H1, f_ub(0)), c12_mul_rn(H4, f_ub(1)));
    case 3: {
      const double f0 = f_ub(0);
      const double t0 = c12_add_rn(c12_mul_rn(H5, f0), -c12_mul_rn(H4, f0));
      const double t1 =
        c12_add_rn(c12_mul_rn(C12_SQRT3 * H2, f_ub(2)), -c12_mul_rn(C12_SQRT3 * H1, f_ub(1)));
      double t2 = 0.0;
      if (b < 2) {
        t2 = c12_add_rn(
          c12_mul_rn(C12_TWO_INV_SQRT5 * H5, f_ub(5)), -c12_mul_rn(C12_TWO_INV_SQRT5 * H4, f_ub(4))
        );
      }
      return c12_add_rn(c12_add_rn(t0, t1), t2);
    }
    case 4:
      return c12_add_rn(c12_mul_rn(C12_SQRT15 * H2, f_ub(1)), c12_mul_rn(C12_SQRT5 * H5, f_ub(3)));
    case 5:
      return -c12_add_rn(c12_mul_rn(C12_SQRT15 * H1, f_ub(2)), c12_mul_rn(C12_SQRT5 * H4, f_ub(3)));
    case 6: {
      const double f1 = f_ub(1);
      const double t0 =
        c12_add_rn(c12_mul_rn(C12_SQRT5 * H5, f1), -c12_mul_rn(C12_TWO_INV_SQRT5 * H4, f1));
      const double t1 = c12_mul_rn(C12_SQRT15 * H2, f_ub(3));
      double t2 = 0.0;
      if (b < 2) {
        t2 = c12_add_rn(c12_mul_rn(2.0 * H5, f_ub(7)), -c12_mul_rn(C12_SQRT3 * H1, f_ub(4)));
      }
      return c12_add_rn(c12_add_rn(t0, t1), t2);
    }
    case 7: {
      const double f2 = f_ub(2);
      const double t0 =
        c12_add_rn(c12_mul_rn(C12_TWO_INV_SQRT5 * H5, f2), -c12_mul_rn(C12_SQRT5 * H4, f2));
      const double t1 = -c12_mul_rn(C12_SQRT15 * H1, f_ub(3));
      double t2 = 0.0;
      if (b < 2) {
        t2 = c12_add_rn(c12_mul_rn(C12_SQRT3 * H2, f_ub(5)), -c12_mul_rn(2.0 * H4, f_ub(6)));
      }
      return c12_add_rn(c12_add_rn(t0, t1), t2);
    }
    default:
      return 0.0;
  }
}

// Exponent-separated Bz_vol velocity sum for (u, conf_col b) on cold path.
__device__ __forceinline__ double
c12_bvol_vel_cold(
  int u, int b, const double *fc, double h1m, int eh1, double h2m, int eh2, double h4m, int eh4,
  double h5m, int eh5, int &oe
)
{
  // Each term owns a fixed compile-time slot k (absent modes leave an exact 0.0 that the
  // greedy pass skips), so tm/te are only ever indexed by constants: no stack frame.
  double tm[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  int te[6] = {0, 0, 0, 0, 0, 0};
  auto push_term = [&](int k, double hm, int eh, double c_sc, int uu) {
    const int m = __ldg(&ro_phase_idx_1x2v[uu][b]);
    if (m < 0) {
      return;
    }
    int e1 = 0, e2 = 0;
    const double p1 = c12_scaled_mul(hm, eh, c_sc, 0, e1);
    tm[k] = c12_scaled_mul(p1, e1, fc[m], 0, e2);
    te[k] = e2;
  };
  switch (u) {
    case 1:
      push_term(0, h2m, eh2, C12_SQRT3, 0);
      push_term(1, h5m, eh5, 1.0, 2);
      break;
    case 2:
      push_term(0, -h1m, eh1, C12_SQRT3, 0);
      push_term(1, -h4m, eh4, 1.0, 1);
      break;
    case 3:
      push_term(0, h5m, eh5, 1.0, 0);
      push_term(1, -h4m, eh4, 1.0, 0);
      push_term(2, h2m, eh2, C12_SQRT3, 2);
      push_term(3, -h1m, eh1, C12_SQRT3, 1);
      push_term(4, h5m, eh5, C12_TWO_INV_SQRT5, 5);
      push_term(5, -h4m, eh4, C12_TWO_INV_SQRT5, 4);
      break;
    case 4:
      push_term(0, h2m, eh2, C12_SQRT15, 1);
      push_term(1, h5m, eh5, C12_SQRT5, 3);
      break;
    case 5:
      push_term(0, -h1m, eh1, C12_SQRT15, 2);
      push_term(1, -h4m, eh4, C12_SQRT5, 3);
      break;
    case 6:
      push_term(0, h2m, eh2, C12_SQRT15, 3);
      push_term(1, h5m, eh5, C12_SQRT5, 1);
      push_term(2, -h4m, eh4, C12_TWO_INV_SQRT5, 1);
      push_term(3, h5m, eh5, 2.0, 7);
      push_term(4, -h1m, eh1, C12_SQRT3, 4);
      break;
    case 7:
      push_term(0, h5m, eh5, C12_TWO_INV_SQRT5, 2);
      push_term(1, -h4m, eh4, C12_SQRT5, 2);
      push_term(2, -h1m, eh1, C12_SQRT15, 3);
      push_term(3, h2m, eh2, C12_SQRT3, 5);
      push_term(4, -h4m, eh4, 2.0, 6);
      break;
    default:
      oe = 0;
      return 0.0;
  }
  // Greedy descending-(nonfinite, exp, |m|) accumulation (lowest slot wins ties, zeros are
  // skipped). The selected term is carried in registers instead of re-reading tm[best].
  double sm = 0.0;
  int se = 0;
  unsigned used = 0u;
#pragma unroll 1
  for (int it = 0; it < 6; ++it) {
    int best = -1;
    bool best_nf = false;
    int best_e = 0;
    double best_a = 0.0;
    double best_m = 0.0;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      if ((used & (1u << i)) == 0u) {
        if (!c12_is_finite(tm[i])) {
          if (!best_nf) {
            best_nf = true;
            best = i;
            best_m = tm[i];
            best_e = te[i];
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
    c12_scaled_add(sm, se, best_m, best_e);
  }
  oe = se;
  return sm;
}

// Compute a single 1x2v HO velocity face (16 GL4 nodes) cooperatively on one half-warp
// (q = tid & 15, half_mask = 0x0000ffffu or 0xffff0000u). Stores fhat[0..7] and cfl_out.
__device__ __forceinline__ void
c12_eval_ho_vel_face_hw(
  int vdir, int q, unsigned half_mask, bool has_E, bool has_B_cell, double rdx_v, double rdx_t,
  const double *E_gl4, const double *Bz_gl4, const double *fL, const double *fR, double h_lin,
  double h_quad, double jvs_t, double jvs_n_l, double jvs_n_r, double skip_thresh_scaled,
  double *fhat_out, double *cfl_out
)
{
  const int base_lane = (half_mask == 0x0000ffffu) ? 0 : 16;

  // Step 1: 16 lanes evaluate 8 left surface trace modes (q=0..7, at +1) and
  // 8 right surface trace modes (q=8..15, at -1) from fL / fR in SMEM.
  const int s_idx = q & 7;
  const bool is_r = (q >= 8);
  const double *f_src = is_r ? fR : fL;
  const int m0 = __ldg(&ro_vel_trace_1x2v[vdir][s_idx][0]);
  const int m1 = __ldg(&ro_vel_trace_1x2v[vdir][s_idx][1]);
  const int m2 = __ldg(&ro_vel_trace_1x2v[vdir][s_idx][2]);
  const double v0 = f_src[m0];
  const double v1 = f_src[m1];
  const double v2 = (m2 >= 0) ? f_src[m2] : 0.0;
  const double c1_sgn = is_r ? -C12_C1 : C12_C1;

  double trace_val;
  if (c12_in_safe_band(v0) && c12_in_safe_band(v1) && c12_in_safe_band(v2)) {
    trace_val = c12_fma(C12_C2, v2, c12_fma(c1_sgn, v1, C12_C0 * v0));
  } else {
    int e0 = 0, e1 = 0, e2 = 0, oe = 0;
    const double t0 = c12_scaled_mul(C12_C0, 0, v0, 0, e0);
    const double t1 = c12_scaled_mul(c1_sgn, 0, v1, 0, e1);
    const double t2 = c12_scaled_mul(C12_C2, 0, v2, 0, e2);
    const double sm = c12_scaled_add3(t0, e0, t1, e1, t2, e2, oe);
    trace_val = c12_ldexp_exact(sm, oe);
  }

  // Broadcast all 8 left and 8 right trace modes across the half-warp.
  double sl[8], sr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    sl[k] = __shfl_sync(half_mask, trace_val, base_lane + k);
    sr[k] = __shfl_sync(half_mask, trace_val, base_lane + 8 + k);
  }

  // Step 2: Evaluate f_L, f_R and alpha at GL4 node q = (i_x = q >> 2, j_v = q & 3).
  const int ix = q >> 2;
  const int jv = q & 3;
  const double p1_x = (ix == 0) ? -C12_P1_0 :
                                  ((ix == 1) ? -C12_P1_1 : ((ix == 2) ? C12_P1_1 : C12_P1_0));
  const double p2_x = (ix == 0 || ix == 3) ? C12_P2_0 : C12_P2_1;
  const double p1_v = (jv == 0) ? -C12_P1_0 :
                                  ((jv == 1) ? -C12_P1_1 : ((jv == 2) ? C12_P1_1 : C12_P1_0));
  const double p2_v = (jv == 0 || jv == 3) ? C12_P2_0 : C12_P2_1;

  // 2d_ser_p2(x, vt): k_vt=0 -> [0,1,4], k_vt=1 -> [2,3,6], k_vt=2 -> [5,7].
  const bool f_all_safe =
    c12_in_safe_band(sl[0]) && c12_in_safe_band(sl[1]) && c12_in_safe_band(sl[2]) &&
    c12_in_safe_band(sl[3]) && c12_in_safe_band(sl[4]) && c12_in_safe_band(sl[5]) &&
    c12_in_safe_band(sl[6]) && c12_in_safe_band(sl[7]) && c12_in_safe_band(sr[0]) &&
    c12_in_safe_band(sr[1]) && c12_in_safe_band(sr[2]) && c12_in_safe_band(sr[3]) &&
    c12_in_safe_band(sr[4]) && c12_in_safe_band(sr[5]) && c12_in_safe_band(sr[6]) &&
    c12_in_safe_band(sr[7]);

  double fl_q, fr_q;
  if (f_all_safe) {
    const double vl0 = c12_fma(p2_x, sl[4], c12_fma(p1_x, sl[1], C12_C0 * sl[0]));
    const double vl1 = c12_fma(p2_x, sl[6], c12_fma(p1_x, sl[3], C12_C0 * sl[2]));
    const double vl2 = c12_fma(p1_x, sl[7], C12_C0 * sl[5]);
    fl_q = c12_fma(p2_v, vl2, c12_fma(p1_v, vl1, C12_C0 * vl0));

    const double vr0 = c12_fma(p2_x, sr[4], c12_fma(p1_x, sr[1], C12_C0 * sr[0]));
    const double vr1 = c12_fma(p2_x, sr[6], c12_fma(p1_x, sr[3], C12_C0 * sr[2]));
    const double vr2 = c12_fma(p1_x, sr[7], C12_C0 * sr[5]);
    fr_q = c12_fma(p2_v, vr2, c12_fma(p1_v, vr1, C12_C0 * vr0));
  } else {
    const double vl0 = c12_eval_1d_safe(sl[0], sl[1], sl[4], p1_x, p2_x);
    const double vl1 = c12_eval_1d_safe(sl[2], sl[3], sl[6], p1_x, p2_x);
    const double vl2 = c12_eval_1d_safe(sl[5], sl[7], 0.0, p1_x, 0.0);
    fl_q = c12_eval_1d_safe(vl0, vl1, vl2, p1_v, p2_v);

    const double vr0 = c12_eval_1d_safe(sr[0], sr[1], sr[4], p1_x, p2_x);
    const double vr1 = c12_eval_1d_safe(sr[2], sr[3], sr[6], p1_x, p2_x);
    const double vr2 = c12_eval_1d_safe(sr[5], sr[7], 0.0, p1_x, 0.0);
    fr_q = c12_eval_1d_safe(vr0, vr1, vr2, p1_v, p2_v);
  }

  // Lorentz acceleration alpha_q = E_gl4[ix] + (+/-Bz_gl4[ix]) * dH_dv_t(jv).
  double alpha = has_E ? E_gl4[ix] : 0.0;
  if (has_B_cell) {
    const double dh_c1 = (jv == 0) ?
                           -C12_D1_GL4_0 :
                           ((jv == 1) ? -C12_D1_GL4_1 : ((jv == 2) ? C12_D1_GL4_1 : C12_D1_GL4_0));
    const double dh0 = c12_safe_dh_term(rdx_t, jvs_t, h_lin, C12_DH_LIN);
    const double dh1 = c12_safe_dh_term(rdx_t, jvs_t, h_quad, dh_c1);
    double dh_t;
    if (c12_in_safe_band(dh0) && c12_in_safe_band(dh1)) {
      dh_t = dh0 + dh1;
    } else if (c12_is_finite(dh0) && c12_is_finite(dh1)) {
      int e0 = 0, e1 = 0;
      double m0 = c12_norm_split(dh0, e0);
      const double m1 = c12_norm_split(dh1, e1);
      c12_scaled_add(m0, e0, m1, e1);
      dh_t = c12_ldexp_exact(m0, e0);
    } else {
      dh_t = dh0 + dh1;
    }
    const double bz_sgn = (vdir == 0) ? Bz_gl4[ix] : -Bz_gl4[ix];
    alpha = c12_lorentz_alpha_2v(alpha, bz_sgn, dh_t);
  }

  // Exact pointwise Lax flux: F_q = 0.5 * jac * (alpha*(fr+fl) - |alpha|*(fr-fl)).
  // On finite wide-span inputs, rescale by common power-of-2 exponent so neither
  // alpha*f nor the GL4 projection overflows/underflows spuriously.
  const double a_abs = fabs(alpha);
  const bool lax_safe = c12_in_safe_band(alpha) && c12_in_safe_band(fl_q) &&
                        c12_in_safe_band(fr_q) && c12_in_safe_band_nz(jvs_t);
  const bool all_lax_safe = (__all_sync(half_mask, lax_safe) != 0);

  double F_q;
  int F_scale = 0;
  if (all_lax_safe) {
    F_q = 0.5 * jvs_t * (alpha * (fr_q + fl_q) - a_abs * (fr_q - fl_q));
  } else {
    int e_a = 0, e_fl = 0, e_fr = 0, e_j = 0;
    double ma = c12_norm_split(alpha, e_a);
    double mfl = c12_norm_split(fl_q, e_fl);
    double mfr = c12_norm_split(fr_q, e_fr);
    double mj = c12_norm_split(jvs_t, e_j);
    double Fm;
    int Fe = 0;
    if (c12_is_finite(alpha) && c12_is_finite(fl_q) && c12_is_finite(fr_q) &&
        c12_is_finite(jvs_t)) {
      if (alpha == 0.0 || jvs_t == 0.0) {
        Fm = 0.0;
        Fe = 0;
      } else {
        // When finite, 0.5*(alpha*(fr+fl) - |alpha|*(fr-fl)) == (alpha > 0 ? alpha*fl : alpha*fr).
        const double f_up = (alpha > 0.0) ? mfl : mfr;
        const int e_up = (alpha > 0.0) ? e_fl : e_fr;
        if (f_up == 0.0) {
          Fm = 0.0;
          Fe = 0;
        } else {
          int e1 = 0;
          const double p1 = c12_scaled_mul(ma, e_a, f_up, e_up, e1);
          Fm = c12_scaled_mul(p1, e1, mj, e_j, Fe);
        }
      }
    } else {
      Fm = 0.5 * jvs_t * (alpha * (fr_q + fl_q) - a_abs * (fr_q - fl_q));
      Fe = 0;
    }
    // Find max finite nonzero exponent across the 16 GL4 nodes for common-scale projection.
    const bool fnz = c12_is_finite_nonzero(Fm);
    int emax = fnz ? Fe : -1000000;
    emax = max(emax, __shfl_xor_sync(half_mask, emax, 8));
    emax = max(emax, __shfl_xor_sync(half_mask, emax, 4));
    emax = max(emax, __shfl_xor_sync(half_mask, emax, 2));
    emax = max(emax, __shfl_xor_sync(half_mask, emax, 1));
    if (emax <= -1000000) {
      F_scale = 0;
      F_q = Fm;
    } else {
      F_scale = emax;
      F_q = c12_is_finite(Fm) ? c12_ldexp_exact(Fm, Fe - F_scale) : Fm;
    }
  }

  // Step 3: Half-warp max reduction for CFL (strictly using half_mask, XOR deltas 8,4,2,1).
  double a_max = a_abs;
  a_max = fmax(a_max, __shfl_xor_sync(half_mask, a_max, 8));
  a_max = fmax(a_max, __shfl_xor_sync(half_mask, a_max, 4));
  a_max = fmax(a_max, __shfl_xor_sync(half_mask, a_max, 2));
  a_max = fmax(a_max, __shfl_xor_sync(half_mask, a_max, 1));
  if (q == 0) {
    if (fabs(fL[0]) < skip_thresh_scaled && fabs(fR[0]) < skip_thresh_scaled) {
      *cfl_out = 0.0;
    } else {
      const double jmin = fmin(jvs_n_l, jvs_n_r);
      *cfl_out = c12_safe_cfl(rdx_v, a_max, jmin);
    }
  }

  // Step 4: Exact 1D-1D even/odd GL4 projection (16 nodes -> 8 surface modes) using STRICT
  // half_mask with XOR deltas {3, 1, 12, 4} (never crossing half-warp boundary).
  const double F_opp_v = __shfl_xor_sync(half_mask, F_q, 3);
  const double F_ev_v = F_q + F_opp_v;
  const double F_od_v = F_opp_v - F_q;
  const double F_ev_v1 = __shfl_xor_sync(half_mask, F_ev_v, 1);
  const double F_od_v1 = __shfl_xor_sync(half_mask, F_od_v, 1);

  const double tv0 = c12_fma(C12_W0_0, F_ev_v, C12_W0_1 * F_ev_v1);
  const double tv1 = c12_fma(C12_W1_0, F_od_v, C12_W1_1 * F_od_v1);
  const double tv2 = C12_W2_0 * (F_ev_v - F_ev_v1);

  // Both shuffles are issued unconditionally by all 16 lanes of the half-warp: a
  // __shfl_sync whose mask names lanes that do not execute it is undefined under ITS.
  const int src_j0 = base_lane + (ix << 2);
  const double tv1_j0 = __shfl_sync(half_mask, tv1, src_j0);
  const double tv2_j0 = __shfl_sync(half_mask, tv2, src_j0);
  const double t_k = (jv == 0) ? tv0 : ((jv == 1) ? tv1_j0 : ((jv == 2) ? tv2_j0 : 0.0));

  const double t_opp_x = __shfl_xor_sync(half_mask, t_k, 12);
  const double t_ev_x = t_k + t_opp_x;
  const double t_od_x = t_opp_x - t_k;
  const double t_ev_x1 = __shfl_xor_sync(half_mask, t_ev_x, 4);
  const double t_od_x1 = __shfl_xor_sync(half_mask, t_od_x, 4);

  if (ix == 0 && jv < 3) {
    const double mx0 = c12_fma(C12_W0_0, t_ev_x, C12_W0_1 * t_ev_x1);
    const double mx1 = c12_fma(C12_W1_0, t_od_x, C12_W1_1 * t_od_x1);
    const double mx2 = C12_W2_0 * (t_ev_x - t_ev_x1);
    if (jv == 0) {
      fhat_out[0] = (F_scale == 0) ? mx0 : c12_ldexp_exact(mx0, F_scale);
      fhat_out[1] = (F_scale == 0) ? mx1 : c12_ldexp_exact(mx1, F_scale);
      fhat_out[4] = (F_scale == 0) ? mx2 : c12_ldexp_exact(mx2, F_scale);
    } else if (jv == 1) {
      fhat_out[2] = (F_scale == 0) ? mx0 : c12_ldexp_exact(mx0, F_scale);
      fhat_out[3] = (F_scale == 0) ? mx1 : c12_ldexp_exact(mx1, F_scale);
      fhat_out[6] = (F_scale == 0) ? mx2 : c12_ldexp_exact(mx2, F_scale);
    } else { // jv == 2
      fhat_out[5] = (F_scale == 0) ? mx0 : c12_ldexp_exact(mx0, F_scale);
      fhat_out[7] = (F_scale == 0) ? mx1 : c12_ldexp_exact(mx1, F_scale);
    }
  }
}

// -----------------------------------------------------------------------------
// Fused 1x2v serendipity p=2 collisionless kernel (templated on 2D tile <TX,TY>).
// -----------------------------------------------------------------------------

// Compile-time unrolled E/B volume and velocity surface lift helpers (zero local/stack frame).
template <int A>
__device__ __forceinline__ double
c12_e_vol_hot_mode(
  int u_out, double sc_ex, double sc_ey, const double *__restrict__ s_CEx,
  const double *__restrict__ s_CEy, const double *__restrict__ fc
)
{
  double s = 0.0;
  // Ex contributions: M_vx0 = [(1,0,sqrt3),(3,2,sqrt3),(4,1,sqrt15),(6,3,sqrt15),(7,5,sqrt3)]
  int ux = -1;
  double cx = 0.0;
  if (u_out == 1) {
    ux = 0;
    cx = C12_SQRT3;
  } else if (u_out == 3) {
    ux = 2;
    cx = C12_SQRT3;
  } else if (u_out == 4) {
    ux = 1;
    cx = C12_SQRT15;
  } else if (u_out == 6) {
    ux = 3;
    cx = C12_SQRT15;
  } else if (u_out == 7) {
    ux = 5;
    cx = C12_SQRT3;
  }
  if (ux >= 0) {
    double sx = 0.0;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const int m = __ldg(&ro_phase_idx_1x2v[ux][b]);
      if (m >= 0) {
        sx = c12_fma(s_CEx[c12_sym3_idx(A, b)], fc[m], sx);
      }
    }
    s = c12_fma(cx * sc_ex, sx, s);
  }
  // Ey contributions: M_vy0 = [(2,0,sqrt3),(3,1,sqrt3),(5,2,sqrt15),(6,4,sqrt3),(7,3,sqrt15)]
  int uy = -1;
  double cy = 0.0;
  if (u_out == 2) {
    uy = 0;
    cy = C12_SQRT3;
  } else if (u_out == 3) {
    uy = 1;
    cy = C12_SQRT3;
  } else if (u_out == 5) {
    uy = 2;
    cy = C12_SQRT15;
  } else if (u_out == 6) {
    uy = 4;
    cy = C12_SQRT3;
  } else if (u_out == 7) {
    uy = 3;
    cy = C12_SQRT15;
  }
  if (uy >= 0) {
    double sy = 0.0;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const int m = __ldg(&ro_phase_idx_1x2v[uy][b]);
      if (m >= 0) {
        sy = c12_fma(s_CEy[c12_sym3_idx(A, b)], fc[m], sy);
      }
    }
    s = c12_fma(cy * sc_ey, sy, s);
  }
  return s;
}

template <int A>
__device__ __forceinline__ double
c12_e_vol_cold_mode(
  int u_out, double sEx_m, int sEx_e, double sEy_m, int sEy_e, const double mEx[6],
  const int eEx[6], const double mEy[6], const int eEy[6], const double *__restrict__ fc
)
{
  double ex_m = 0.0, ey_m = 0.0;
  int ex_e = 0, ey_e = 0;
  int ux = -1;
  double cx = 0.0;
  if (u_out == 1) {
    ux = 0;
    cx = C12_SQRT3;
  } else if (u_out == 3) {
    ux = 2;
    cx = C12_SQRT3;
  } else if (u_out == 4) {
    ux = 1;
    cx = C12_SQRT15;
  } else if (u_out == 6) {
    ux = 3;
    cx = C12_SQRT15;
  } else if (u_out == 7) {
    ux = 5;
    cx = C12_SQRT3;
  }
  if (ux >= 0) {
    double pm0 = 0.0, pm1 = 0.0, pm2 = 0.0;
    int pe0 = 0, pe1 = 0, pe2 = 0;
    const int m0 = __ldg(&ro_phase_idx_1x2v[ux][0]);
    const int m1 = __ldg(&ro_phase_idx_1x2v[ux][1]);
    const int m2 = __ldg(&ro_phase_idx_1x2v[ux][2]);
    if (m0 >= 0) {
      pm0 = c12_scaled_mul(mEx[c12_sym3_idx(A, 0)], eEx[c12_sym3_idx(A, 0)], fc[m0], 0, pe0);
    }
    if (m1 >= 0) {
      pm1 = c12_scaled_mul(mEx[c12_sym3_idx(A, 1)], eEx[c12_sym3_idx(A, 1)], fc[m1], 0, pe1);
    }
    if (m2 >= 0) {
      pm2 = c12_scaled_mul(mEx[c12_sym3_idx(A, 2)], eEx[c12_sym3_idx(A, 2)], fc[m2], 0, pe2);
    }
    int es = 0, ec = 0;
    const double sm = c12_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, es);
    const double sc = c12_scaled_mul(sEx_m, sEx_e, cx, 0, ec);
    ex_m = c12_scaled_mul(sc, ec, sm, es, ex_e);
  }
  int uy = -1;
  double cy = 0.0;
  if (u_out == 2) {
    uy = 0;
    cy = C12_SQRT3;
  } else if (u_out == 3) {
    uy = 1;
    cy = C12_SQRT3;
  } else if (u_out == 5) {
    uy = 2;
    cy = C12_SQRT15;
  } else if (u_out == 6) {
    uy = 4;
    cy = C12_SQRT3;
  } else if (u_out == 7) {
    uy = 3;
    cy = C12_SQRT15;
  }
  if (uy >= 0) {
    double pm0 = 0.0, pm1 = 0.0, pm2 = 0.0;
    int pe0 = 0, pe1 = 0, pe2 = 0;
    const int m0 = __ldg(&ro_phase_idx_1x2v[uy][0]);
    const int m1 = __ldg(&ro_phase_idx_1x2v[uy][1]);
    const int m2 = __ldg(&ro_phase_idx_1x2v[uy][2]);
    if (m0 >= 0) {
      pm0 = c12_scaled_mul(mEy[c12_sym3_idx(A, 0)], eEy[c12_sym3_idx(A, 0)], fc[m0], 0, pe0);
    }
    if (m1 >= 0) {
      pm1 = c12_scaled_mul(mEy[c12_sym3_idx(A, 1)], eEy[c12_sym3_idx(A, 1)], fc[m1], 0, pe1);
    }
    if (m2 >= 0) {
      pm2 = c12_scaled_mul(mEy[c12_sym3_idx(A, 2)], eEy[c12_sym3_idx(A, 2)], fc[m2], 0, pe2);
    }
    int es = 0, ec = 0;
    const double sm = c12_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, es);
    const double sc = c12_scaled_mul(sEy_m, sEy_e, cy, 0, ec);
    ey_m = c12_scaled_mul(sc, ec, sm, es, ey_e);
  }
  c12_scaled_add(ex_m, ex_e, ey_m, ey_e);
  return c12_ldexp_exact(ex_m, ex_e);
}

template <int NCONF>
__device__ __forceinline__ void
c12_b_vol_cold_add(
  int u_out, const double *__restrict__ fc, double h1m, int eh1, double h2m, int eh2, double h4m,
  int eh4, double h5m, int eh5, const double mBz[6], const int eBz[6], double sb_m, int esb,
  double &a0, double &a1, double &a2
)
{
  if (u_out == 0) {
    return;
  }
  int ve0 = 0, ve1 = 0, ve2 = 0;
  const double vm0 = c12_bvol_vel_cold(u_out, 0, fc, h1m, eh1, h2m, eh2, h4m, eh4, h5m, eh5, ve0);
  const double vm1 = c12_bvol_vel_cold(u_out, 1, fc, h1m, eh1, h2m, eh2, h4m, eh4, h5m, eh5, ve1);
  const double vm2 = c12_bvol_vel_cold(u_out, 2, fc, h1m, eh1, h2m, eh2, h4m, eh4, h5m, eh5, ve2);
  {
    int pe0 = 0, pe1 = 0, pe2 = 0, es = 0, ef = 0;
    const double pm0 = c12_scaled_mul(mBz[0], eBz[0], vm0, ve0, pe0);
    const double pm1 = c12_scaled_mul(mBz[1], eBz[1], vm1, ve1, pe1);
    const double pm2 = c12_scaled_mul(mBz[2], eBz[2], vm2, ve2, pe2);
    const double sm = c12_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, es);
    const double fm = c12_scaled_mul(sb_m, esb, sm, es, ef);
    a0 += c12_ldexp_exact(fm, ef);
  }
  if (NCONF >= 2) {
    int pe0 = 0, pe1 = 0, pe2 = 0, es = 0, ef = 0;
    const double pm0 = c12_scaled_mul(mBz[1], eBz[1], vm0, ve0, pe0);
    const double pm1 = c12_scaled_mul(mBz[3], eBz[3], vm1, ve1, pe1);
    const double pm2 = c12_scaled_mul(mBz[4], eBz[4], vm2, ve2, pe2);
    const double sm = c12_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, es);
    const double fm = c12_scaled_mul(sb_m, esb, sm, es, ef);
    a1 += c12_ldexp_exact(fm, ef);
  }
  if (NCONF >= 3) {
    int pe0 = 0, pe1 = 0, pe2 = 0, es = 0, ef = 0;
    const double pm0 = c12_scaled_mul(mBz[2], eBz[2], vm0, ve0, pe0);
    const double pm1 = c12_scaled_mul(mBz[4], eBz[4], vm1, ve1, pe1);
    const double pm2 = c12_scaled_mul(mBz[5], eBz[5], vm2, ve2, pe2);
    const double sm = c12_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, es);
    const double fm = c12_scaled_mul(sb_m, esb, sm, es, ef);
    a2 += c12_ldexp_exact(fm, ef);
  }
}

template <int TX, int TY>
__global__ void
__launch_bounds__(C12_THREADS, C12_MIN_CTAS) dg_vlasov_colless_1x2v_p2_fused_cu_kernel(
  struct colless_1x2v_geom geo, int ntiles_vx, int ntiles_v, const double *__restrict__ jacob_pos,
  int jpos_nc, const double *__restrict__ jacob_vel, int jvel_nc,
  const double *__restrict__ jacob_vel_surf, int jvs_nc, const double *__restrict__ hamil,
  int hamil_nc, const double *__restrict__ qmem, int qmem_nc, const double *__restrict__ fin,
  int fin_nc, double *__restrict__ cflrate, int cfl_nc, double *__restrict__ rhs, int rhs_nc,
  double *__restrict__ m1i_out, int m1i_nc
)
{
  static_assert(TX * TY == 32, "1x2v fused tile must cover 32 cells per CTA");

  constexpr int HALO_X = TX + 2;
  constexpr int HALO_Y = TY + 2;

  __shared__ double f_tile[HALO_Y][HALO_X][C12_NPHASE];
  __shared__ double fhat_vx[TY][TX + 1][C12_NSURF];
  __shared__ double fhat_vy[TY + 1][TX][C12_NSURF];
  __shared__ double cfl_vx[TY][TX + 1];
  __shared__ double cfl_vy[TY + 1][TX];

  __shared__ double s_Ex[3], s_Ey[3], s_Bz[3];
  __shared__ double s_Ex_gl4[4], s_Ey_gl4[4], s_Bz_gl4[4];
  __shared__ double s_CEx[6], s_CEy[6], s_CBz[6];
  __shared__ double s_jpos_inv[3]; // [0]: ix-1, [1]: ix, [2]: ix+1.
  __shared__ double s_m1i_warp[C12_WARPS][6];
  __shared__ int s_flags; // bit 0: has_B_cell, bit 1: eb_in_vol_band, bit 2: is_x_lo, bit 3: is_x_hi.

  const int tid = (int)threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int ix_off = (int)blockIdx.x / ntiles_v;
  const int tile_v = (int)blockIdx.x - ix_off * ntiles_v;
  const int tile_vx = tile_v % ntiles_vx;
  const int tile_vy = tile_v / ntiles_vx;

  const int i0 = geo.lo[0] + ix_off;
  const int tile_x0 = tile_vx * TX;
  const int tile_y0 = tile_vy * TY;
  const int nvx = geo.shape[1];
  const int nvy = geo.shape[2];
  const int tx_valid = min(TX, nvx - tile_x0);
  const int ty_valid = min(TY, nvy - tile_y0);

  // ===========================================================================
  // Phase 0: Conf-space setup (warp 0) + cooperative f_tile load (all 128 threads).
  // ===========================================================================
  if (tid == 0) {
    const long cidx = ridx_1d(geo.ca, i0);
    const bool is_x_lo = (geo.zero_flux[0] != 0) && (i0 == geo.lo[0]);
    const bool is_x_hi = (geo.zero_flux[3] != 0) && (i0 == geo.hi[0]);

    const double jc = jacob_pos[cidx * (long)jpos_nc];
    s_jpos_inv[1] = 1.0 / jc;
    s_jpos_inv[0] = is_x_lo ? 0.0 : (1.0 / jacob_pos[(cidx - geo.ca[1]) * (long)jpos_nc]);
    s_jpos_inv[2] = is_x_hi ? 0.0 : (1.0 / jacob_pos[(cidx + geo.ca[1]) * (long)jpos_nc]);

    double ex0 = 0.0, ex1 = 0.0, ex2 = 0.0;
    double ey0 = 0.0, ey1 = 0.0, ey2 = 0.0;
    double bz0 = 0.0, bz1 = 0.0, bz2 = 0.0;
    bool has_B_cell = false;
    if (qmem) {
      const double *qm = qmem + cidx * (long)qmem_nc;
      if (geo.has_E) {
        ex0 = qm[0];
        ex1 = qm[1];
        ex2 = qm[2];
        ey0 = qm[3];
        ey1 = qm[4];
        ey2 = qm[5];
      }
      if (geo.has_B) {
        bz0 = qm[15];
        bz1 = qm[16];
        bz2 = qm[17];
        // Exact bitwise nonzero test: NaN/Inf count as nonzero.
        auto is_nz_bits = [](double v) -> bool {
          const unsigned hi = ((unsigned)__double2hiint(v)) & 0x7fffffffu;
          const unsigned lo = (unsigned)__double2loint(v);
          return (hi | lo) != 0u;
        };
        has_B_cell = is_nz_bits(bz0) || is_nz_bits(bz1) || is_nz_bits(bz2);
      }
    }
    s_Ex[0] = ex0;
    s_Ex[1] = ex1;
    s_Ex[2] = ex2;
    s_Ey[0] = ey0;
    s_Ey[1] = ey1;
    s_Ey[2] = ey2;
    s_Bz[0] = bz0;
    s_Bz[1] = bz1;
    s_Bz[2] = bz2;

    c12_build_m3(ex0, ex1, ex2, s_CEx);
    c12_build_m3(ey0, ey1, ey2, s_CEy);
    c12_build_m3(bz0, bz1, bz2, s_CBz);

    const double p1_arr[4] = {-C12_P1_0, -C12_P1_1, C12_P1_1, C12_P1_0};
    const double p2_arr[4] = {C12_P2_0, C12_P2_1, C12_P2_1, C12_P2_0};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      s_Ex_gl4[q] = geo.has_E ? c12_eval_1d_safe(ex0, ex1, ex2, p1_arr[q], p2_arr[q]) : 0.0;
      s_Ey_gl4[q] = geo.has_E ? c12_eval_1d_safe(ey0, ey1, ey2, p1_arr[q], p2_arr[q]) : 0.0;
      s_Bz_gl4[q] = has_B_cell ? c12_eval_1d_safe(bz0, bz1, bz2, p1_arr[q], p2_arr[q]) : 0.0;
    }

    const bool eb_ok =
      (!geo.has_E || (c12_in_vol_band(ex0) && c12_in_vol_band(ex1) && c12_in_vol_band(ex2) &&
                      c12_in_vol_band(ey0) && c12_in_vol_band(ey1) && c12_in_vol_band(ey2))) &&
      (!has_B_cell || (c12_in_vol_band(bz0) && c12_in_vol_band(bz1) && c12_in_vol_band(bz2))) &&
      c12_in_vol_band_nz(geo.rdx[1]) && c12_in_vol_band_nz(geo.rdx[2]);

    s_flags = (has_B_cell ? 1 : 0) | (eb_ok ? 2 : 0) | (is_x_lo ? 4 : 0) | (is_x_hi ? 8 : 0);
  }

  // Cooperative f_tile load across all 4 warps (20 lanes per slot; skips OOB vel boundaries
  // and unused diagonal corners).
  constexpr int NSLOTS = HALO_X * HALO_Y;
  for (int slot = warp_id; slot < NSLOTS; slot += C12_WARPS) {
    const int ly = slot / HALO_X;
    const int lx = slot - ly * HALO_X;
    const bool in_x = (lx >= 1 && lx <= tx_valid);
    const bool in_y = (ly >= 1 && ly <= ty_valid);
    // Need interior (in_x && in_y), left/right x-halo (in_y && (lx==0 || lx==tx_valid+1)),
    // and bottom/top y-halo (in_x && (ly==0 || ly==ty_valid+1)).
    const bool needed = (in_x && in_y) || (in_y && (lx == 0 || lx == tx_valid + 1)) ||
                        (in_x && (ly == 0 || ly == ty_valid + 1));
    if (needed) {
      const int gx = tile_x0 + lx - 1;
      const int gy = tile_y0 + ly - 1;
      if (gx >= 0 && gx < nvx && gy >= 0 && gy < nvy) {
        if (lane < C12_NPHASE) {
          const long pidx = ridx_3d(geo.pa, i0, geo.lo[1] + gx, geo.lo[2] + gy);
          f_tile[ly][lx][lane] = fin[pidx * (long)fin_nc + lane];
        }
      }
    }
  }

  __syncthreads(); // B0: s_* conf data and f_tile visible to all threads.

  const int flags = s_flags;
  const bool has_B_cell = (flags & 1) != 0;
  const bool eb_vol_ok = (flags & 2) != 0;
  const bool is_x_lo = (flags & 4) != 0;
  const bool is_x_hi = (flags & 8) != 0;

  // ===========================================================================
  // Phase 1: Shared interior velocity face fluxes (8 half-warps = 128 threads).
  // Every half-warp uses STRICT half_mask (0x0000ffffu / 0xffff0000u).
  // ===========================================================================
  const int hw_id = tid >> 4; // 0..7
  const int q16 = tid & 15; // 0..15
  const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  // 1a. vx-faces: (tx_valid + 1) * ty_valid faces.
  const int n_vx_faces = (tx_valid + 1) * ty_valid;
  for (int fidx = hw_id; fidx < n_vx_faces; fidx += 8) {
    const int ly_f = fidx / (tx_valid + 1);
    const int lx_f = fidx - ly_f * (tx_valid + 1);
    const int gx_r = tile_x0 + lx_f;
    const int gy = tile_y0 + ly_f;

    if (gx_r == 0 || gx_r == nvx || (!geo.has_E && !has_B_cell)) {
      // Zero-flux velocity domain boundary or zero Lorentz force.
      if (q16 < C12_NSURF) {
        fhat_vx[ly_f][lx_f][q16] = 0.0;
      }
      if (q16 == 0) {
        cfl_vx[ly_f][lx_f] = 0.0;
      }
    } else {
      const int i1_r = geo.lo[1] + gx_r;
      const int i2_c = geo.lo[2] + gy;
      const long hidx_r = ridx_2d(geo.ha, i1_r, i2_c);
      const long vidx_r = ridx_2d(geo.va, i1_r, i2_c);
      const long vidx_l = vidx_r - geo.va[1];
      const double *ham_r = hamil + hidx_r * (long)hamil_nc;
      const double *jvs_r = jacob_vel_surf + vidx_r * (long)jvs_nc;
      const double *jvs_l = jacob_vel_surf + vidx_l * (long)jvs_nc;

      // vx-face: transverse dir is vy -> hamil[2], hamil[5], jvs_r[4]; normal CFL uses jvs[0].
      c12_eval_ho_vel_face_hw(
        0, q16, half_mask, geo.has_E, has_B_cell, geo.rdx[1], geo.rdx[2], s_Ex_gl4, s_Bz_gl4,
        f_tile[ly_f + 1][lx_f], f_tile[ly_f + 1][lx_f + 1], ham_r[2], ham_r[5], jvs_r[4], jvs_l[0],
        jvs_r[0], geo.skip_thresh_scaled, fhat_vx[ly_f][lx_f], &cfl_vx[ly_f][lx_f]
      );
    }
  }

  // 1b. vy-faces: tx_valid * (ty_valid + 1) faces.
  const int n_vy_faces = tx_valid * (ty_valid + 1);
  for (int fidx = hw_id; fidx < n_vy_faces; fidx += 8) {
    const int ly_f = fidx / tx_valid;
    const int lx_f = fidx - ly_f * tx_valid;
    const int gx = tile_x0 + lx_f;
    const int gy_r = tile_y0 + ly_f;

    if (gy_r == 0 || gy_r == nvy || (!geo.has_E && !has_B_cell)) {
      if (q16 < C12_NSURF) {
        fhat_vy[ly_f][lx_f][q16] = 0.0;
      }
      if (q16 == 0) {
        cfl_vy[ly_f][lx_f] = 0.0;
      }
    } else {
      const int i1_c = geo.lo[1] + gx;
      const int i2_r = geo.lo[2] + gy_r;
      const long hidx_r = ridx_2d(geo.ha, i1_c, i2_r);
      const long vidx_r = ridx_2d(geo.va, i1_c, i2_r);
      const long vidx_l = vidx_r - geo.va[2];
      const double *ham_r = hamil + hidx_r * (long)hamil_nc;
      const double *jvs_r = jacob_vel_surf + vidx_r * (long)jvs_nc;
      const double *jvs_l = jacob_vel_surf + vidx_l * (long)jvs_nc;

      // vy-face: SWAPS jvs stride-4 indices! Transverse dir is vx -> hamil[1], hamil[4], jvs_r[0];
      // normal CFL uses jvs[4].
      c12_eval_ho_vel_face_hw(
        1, q16, half_mask, geo.has_E, has_B_cell, geo.rdx[2], geo.rdx[1], s_Ey_gl4, s_Bz_gl4,
        f_tile[ly_f][lx_f + 1], f_tile[ly_f + 1][lx_f + 1], ham_r[1], ham_r[4], jvs_r[0], jvs_l[4],
        jvs_r[4], geo.skip_thresh_scaled, fhat_vy[ly_f][lx_f], &cfl_vy[ly_f][lx_f]
      );
    }
  }

  __syncthreads(); // B1: fhat_vx, fhat_vy, cfl_vx, cfl_vy visible to all threads.

  // ===========================================================================
  // Phase 2: Per-cell update (4 threads/cell, zero early exits before B2).
  // sub = tid & 3 owns exactly 5 phase modes: u0 = sub (a=0,1,2) + u1 = sub+4 (a=0,1).
  // ===========================================================================
  const int cell = tid >> 2; // 0..31
  const int sub = tid & 3; // 0..3
  const int lx = cell & (TX - 1);
  const int ly = cell / TX;
  const bool valid_cell = (lx < tx_valid) && (ly < ty_valid);

  double m1x_acc = 0.0;
  double m1y_acc = 0.0;

  if (valid_cell) {
    const int gx = tile_x0 + lx;
    const int gy = tile_y0 + ly;
    const int i1 = geo.lo[1] + gx;
    const int i2 = geo.lo[2] + gy;
    const long pidx = ridx_3d(geo.pa, i0, i1, i2);
    const long ridx = ridx_3d(geo.ra, i0, i1, i2);
    const long hidx = ridx_2d(geo.ha, i1, i2);
    const long vidx = ridx_2d(geo.va, i1, i2);

    const double *fc = f_tile[ly + 1][lx + 1];
    const double *ham = hamil + hidx * (long)hamil_nc;
    const double *jvel = jacob_vel + vidx * (long)jvel_nc;

    const double h1 = ham[1];
    const double h2 = ham[2];
    const double h4 = ham[4];
    const double h5 = ham[5];
    const double jvx = jvel[0];
    const double jvy = jvel[3];
    const double jvx_inv = 1.0 / jvx;
    const double jvy_inv = 1.0 / jvy;
    const double jpos_c_inv = s_jpos_inv[1];

    // Unconditional fused M1i (never skipped by skip_cell_thresh).
    if (m1i_out && sub < 3) {
      const double vol_fact = 0.25 * geo.dx[1] * geo.dx[2];
      const double fc0 = fc[__ldg(&ro_phase_idx_1x2v[0][sub])];
      const double fvx1 = fc[__ldg(&ro_phase_idx_1x2v[1][sub])];
      const double fvy1 = fc[__ldg(&ro_phase_idx_1x2v[2][sub])];
      m1x_acc =
        c12_fma(C12_SQRT15 * fvx1, h4, C12_SQRT3 * fc0 * h1) * geo.rdx[1] * jvx_inv * vol_fact;
      m1y_acc =
        c12_fma(C12_SQRT15 * fvy1, h5, C12_SQRT3 * fc0 * h2) * geo.rdx[2] * jvy_inv * vol_fact;
    }

    const int u0 = sub; // 0..3 (3 conf modes a=0,1,2)
    const int u1 = sub + 4; // 4..7 (2 conf modes a=0,1)
    double r0_0 = 0.0, r0_1 = 0.0, r0_2 = 0.0;
    double r1_0 = 0.0, r1_1 = 0.0;
    double cfl_cell = 0.0;

    const double fc0_abs = fabs(fc[0]);
    const bool skip_vol = (fc0_abs < geo.skip_thresh_scaled);

    // 2a. X-streaming volume: d(vx * f)/dx (only a=1,2 for u0; only a=1 for u1).
    if (!skip_vol) {
      double fv_a0[8], fv_a1[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        fv_a0[u] = fc[__ldg(&ro_phase_idx_1x2v[u][0])];
        fv_a1[u] = fc[__ldg(&ro_phase_idx_1x2v[u][1])];
      }
      const double sc_hv = (geo.rdx[0] * geo.rdx[1]) * jpos_c_inv * jvx_inv;
      const double g0_u0 = c12_ghat_x_row(u0, fv_a0, h1, h4);
      const double g1_u0 = c12_ghat_x_row(u0, fv_a1, h1, h4);
      const double g0_u1 = c12_ghat_x_row(u1, fv_a0, h1, h4);
      r0_1 = (C12_SQRT3 * sc_hv) * g0_u0;
      r0_2 = (C12_SQRT15 * sc_hv) * g1_u0;
      r1_1 = (C12_SQRT3 * sc_hv) * g0_u1;
    }

    // 2b. X-streaming surface (surfx / boundary_surfx).
    {
      const bool wv_pos = (geo.glo1 + ((double)i1 - 0.5) * geo.dx[1]) > 0.0;
      const double dv10_dx10 = geo.rdx[0] * geo.rdx[1];
      if (is_x_lo && is_x_hi) {
        // 1-cell conf axis with zero-flux at both ends: zero flux and zero cfl_x.
      } else if (is_x_lo || is_x_hi) {
        // boundary_surfx: 2-cell skip check; returns 0.0 CFL.
        const int edge = is_x_lo ? -1 : 1;
        const double *f_edge = fin + (pidx - (long)edge * geo.pa[1]) * (long)fin_nc;
        if (!(fabs(f_edge[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled)) {
          const double jpos_edge_inv = (edge == -1) ? s_jpos_inv[2] : s_jpos_inv[0];
          const bool use_skin = (edge == -1) ? wv_pos : !wv_pos;
          const double *f_src = use_skin ? fc : f_edge;
          const double sc_up = (use_skin ? jpos_c_inv : jpos_edge_inv) * jvx_inv;
          const double sgn = wv_pos ? 1.0 : -1.0;
          double fup[8];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int m0 = __ldg(&ro_phase_idx_1x2v[u][0]);
            const int m1 = __ldg(&ro_phase_idx_1x2v[u][1]);
            const int m2 = __ldg(&ro_phase_idx_1x2v[u][2]);
            fup[u] =
              c12_fma(C12_C2, f_src[m2], c12_fma(sgn * C12_C1, f_src[m1], C12_C0 * f_src[m0])) *
              sc_up;
          }
#pragma unroll
          for (int u = 4; u < 8; ++u) {
            const int m0 = __ldg(&ro_phase_idx_1x2v[u][0]);
            const int m1 = __ldg(&ro_phase_idx_1x2v[u][1]);
            fup[u] = c12_fma(sgn * C12_C1, f_src[m1], C12_C0 * f_src[m0]) * sc_up;
          }
          const double g_u0 = c12_ghat_x_row(u0, fup, h1, h4) * dv10_dx10;
          const double g_u1 = c12_ghat_x_row(u1, fup, h1, h4) * dv10_dx10;
          const double s_ev = (edge == -1) ? -1.0 : 1.0;
          r0_0 = c12_fma(s_ev * C12_C0, g_u0, r0_0);
          r0_1 = c12_fma(-C12_C1, g_u0, r0_1);
          r0_2 = c12_fma(s_ev * C12_C2, g_u0, r0_2);
          r1_0 = c12_fma(s_ev * C12_C0, g_u1, r1_0);
          r1_1 = c12_fma(-C12_C1, g_u1, r1_1);
        }
      } else {
        // Interior surfx: 3-cell skip check; adds exact streaming CFL.
        const double *f_l = fin + (pidx - geo.pa[1]) * (long)fin_nc;
        const double *f_r = fin + (pidx + geo.pa[1]) * (long)fin_nc;
        if (!(fabs(f_l[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled &&
              fabs(f_r[0]) < geo.skip_thresh_scaled)) {
          const double *src_l = wv_pos ? f_l : fc;
          const double *src_r = wv_pos ? fc : f_r;
          const double sc_l = (wv_pos ? s_jpos_inv[0] : jpos_c_inv) * jvx_inv;
          const double sc_r = (wv_pos ? jpos_c_inv : s_jpos_inv[2]) * jvx_inv;
          const double sgn = wv_pos ? 1.0 : -1.0;
          double fupl[8], fupr[8];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int m0 = __ldg(&ro_phase_idx_1x2v[u][0]);
            const int m1 = __ldg(&ro_phase_idx_1x2v[u][1]);
            const int m2 = __ldg(&ro_phase_idx_1x2v[u][2]);
            fupl[u] =
              c12_fma(C12_C2, src_l[m2], c12_fma(sgn * C12_C1, src_l[m1], C12_C0 * src_l[m0])) *
              sc_l;
            fupr[u] =
              c12_fma(C12_C2, src_r[m2], c12_fma(sgn * C12_C1, src_r[m1], C12_C0 * src_r[m0])) *
              sc_r;
          }
#pragma unroll
          for (int u = 4; u < 8; ++u) {
            const int m0 = __ldg(&ro_phase_idx_1x2v[u][0]);
            const int m1 = __ldg(&ro_phase_idx_1x2v[u][1]);
            fupl[u] = c12_fma(sgn * C12_C1, src_l[m1], C12_C0 * src_l[m0]) * sc_l;
            fupr[u] = c12_fma(sgn * C12_C1, src_r[m1], C12_C0 * src_r[m0]) * sc_r;
          }
          const double gl0 = c12_ghat_x_row(u0, fupl, h1, h4) * dv10_dx10;
          const double gr0 = c12_ghat_x_row(u0, fupr, h1, h4) * dv10_dx10;
          const double gl1 = c12_ghat_x_row(u1, fupl, h1, h4) * dv10_dx10;
          const double gr1 = c12_ghat_x_row(u1, fupr, h1, h4) * dv10_dx10;
          r0_0 = c12_fma(C12_C0, gl0 - gr0, r0_0);
          r0_1 = c12_fma(-C12_C1, gl0 + gr0, r0_1);
          r0_2 = c12_fma(C12_C2, gl0 - gr0, r0_2);
          r1_0 = c12_fma(C12_C0, gl1 - gr1, r1_0);
          r1_1 = c12_fma(-C12_C1, gl1 + gr1, r1_1);
          if (sub == 0) {
            // Same left-to-right association as stock surfx: ((1.25*dv10)*dx10)*...
            cfl_cell +=
              fabs(1.25 * geo.rdx[1] * geo.rdx[0] * jpos_c_inv * (C12_SQRT3 * h1 * jvx_inv));
          }
        }
      }
    }

    // 2c. Pure-modal 1D 3x3 E_vol + Bz_vol (separated Pass E & Pass Bz; hot/cold safe).
    if (!skip_vol && (geo.has_E || has_B_cell)) {
      bool cell_vol_ok = eb_vol_ok && (jvx > 0.0) && (jvy > 0.0) && c12_in_vol_band_nz(jvx) &&
                         c12_in_vol_band_nz(jvy);
      if (cell_vol_ok && has_B_cell) {
        cell_vol_ok = c12_in_vol_band(h1) && c12_in_vol_band(h2) && c12_in_vol_band(h4) &&
                      c12_in_vol_band(h5);
      }
      if (cell_vol_ok) {
#pragma unroll
        for (int k = 0; k < C12_NPHASE; ++k) {
          cell_vol_ok = cell_vol_ok && c12_in_vol_band(fc[k]);
        }
      }

      if (cell_vol_ok) {
        // Hot path: direct symmetric 3x3 contraction.
        if (geo.has_E) {
          const double sc_ex = geo.rdx[1] * jvx_inv;
          const double sc_ey = geo.rdx[2] * jvy_inv;
          r0_0 += c12_e_vol_hot_mode<0>(u0, sc_ex, sc_ey, s_CEx, s_CEy, fc);
          r0_1 += c12_e_vol_hot_mode<1>(u0, sc_ex, sc_ey, s_CEx, s_CEy, fc);
          r0_2 += c12_e_vol_hot_mode<2>(u0, sc_ex, sc_ey, s_CEx, s_CEy, fc);
          r1_0 += c12_e_vol_hot_mode<0>(u1, sc_ex, sc_ey, s_CEx, s_CEy, fc);
          r1_1 += c12_e_vol_hot_mode<1>(u1, sc_ex, sc_ey, s_CEx, s_CEy, fc);
        }

        if (has_B_cell) {
          const double sc_bz = geo.rdx[1] * geo.rdx[2];
          const double H1 = C12_DH_LIN * h1;
          const double H2 = C12_DH_LIN * h2;
          const double H4 = C12_DH_QUAD * h4;
          const double H5 = C12_DH_QUAD * h5;
          if (u0 > 0) {
            const double vb0 = c12_bvol_vel_hot(u0, 0, fc, H1, H2, H4, H5);
            const double vb1 = c12_bvol_vel_hot(u0, 1, fc, H1, H2, H4, H5);
            const double vb2 = c12_bvol_vel_hot(u0, 2, fc, H1, H2, H4, H5);
            r0_0 =
              c12_fma(sc_bz, c12_fma(s_CBz[2], vb2, c12_fma(s_CBz[1], vb1, s_CBz[0] * vb0)), r0_0);
            r0_1 =
              c12_fma(sc_bz, c12_fma(s_CBz[4], vb2, c12_fma(s_CBz[3], vb1, s_CBz[1] * vb0)), r0_1);
            r0_2 =
              c12_fma(sc_bz, c12_fma(s_CBz[5], vb2, c12_fma(s_CBz[4], vb1, s_CBz[2] * vb0)), r0_2);
          }
          {
            const double vb0 = c12_bvol_vel_hot(u1, 0, fc, H1, H2, H4, H5);
            const double vb1 = c12_bvol_vel_hot(u1, 1, fc, H1, H2, H4, H5);
            const double vb2 = c12_bvol_vel_hot(u1, 2, fc, H1, H2, H4, H5);
            r1_0 =
              c12_fma(sc_bz, c12_fma(s_CBz[2], vb2, c12_fma(s_CBz[1], vb1, s_CBz[0] * vb0)), r1_0);
            r1_1 =
              c12_fma(sc_bz, c12_fma(s_CBz[4], vb2, c12_fma(s_CBz[3], vb1, s_CBz[1] * vb0)), r1_1);
          }
        }
      } else {
        // Cold path: exponent-separated Pass E and Pass Bz (preserves wide-span & nonfinite).
        if (geo.has_E) {
          int erx = 0, ejx = 0, ery = 0, ejy = 0;
          double sEx_m = 0.0, sEy_m = 0.0;
          int sEx_e = 0, sEy_e = 0;
          if (c12_is_finite(geo.rdx[1]) && (jvx > 0.0) && c12_is_finite_nonzero(jvx)) {
            const double mr = c12_norm_split(geo.rdx[1], erx);
            const double mj = (jvx == 1.0) ? 1.0 : c12_norm_split(jvx, ejx);
            int eq = 0;
            sEx_m = c12_norm_split((jvx == 1.0) ? mr : (mr / mj), eq);
            sEx_e = erx - ejx + eq;
          } else {
            sEx_m = geo.rdx[1] / jvx;
          }
          if (c12_is_finite(geo.rdx[2]) && (jvy > 0.0) && c12_is_finite_nonzero(jvy)) {
            const double mr = c12_norm_split(geo.rdx[2], ery);
            const double mj = (jvy == 1.0) ? 1.0 : c12_norm_split(jvy, ejy);
            int eq = 0;
            sEy_m = c12_norm_split((jvy == 1.0) ? mr : (mr / mj), eq);
            sEy_e = ery - ejy + eq;
          } else {
            sEy_m = geo.rdx[2] / jvy;
          }
          double mEx[6], mEy[6];
          int eEx[6], eEy[6];
          c12_build_m3_scaled(s_Ex[0], 0, s_Ex[1], 0, s_Ex[2], 0, mEx, eEx);
          c12_build_m3_scaled(s_Ey[0], 0, s_Ey[1], 0, s_Ey[2], 0, mEy, eEy);

          r0_0 += c12_e_vol_cold_mode<0>(u0, sEx_m, sEx_e, sEy_m, sEy_e, mEx, eEx, mEy, eEy, fc);
          r0_1 += c12_e_vol_cold_mode<1>(u0, sEx_m, sEx_e, sEy_m, sEy_e, mEx, eEx, mEy, eEy, fc);
          r0_2 += c12_e_vol_cold_mode<2>(u0, sEx_m, sEx_e, sEy_m, sEy_e, mEx, eEx, mEy, eEy, fc);
          r1_0 += c12_e_vol_cold_mode<0>(u1, sEx_m, sEx_e, sEy_m, sEy_e, mEx, eEx, mEy, eEy, fc);
          r1_1 += c12_e_vol_cold_mode<1>(u1, sEx_m, sEx_e, sEy_m, sEy_e, mEx, eEx, mEy, eEy, fc);
        }

        if (has_B_cell) {
          int esb = 0;
          const double sb_m = c12_scaled_mul(geo.rdx[1], 0, geo.rdx[2], 0, esb);
          double mBz[6];
          int eBz[6];
          c12_build_m3_scaled(s_Bz[0], 0, s_Bz[1], 0, s_Bz[2], 0, mBz, eBz);
          int eh1 = 0, eh2 = 0, eh4 = 0, eh5 = 0;
          const double h1m = c12_scaled_mul(h1, 0, C12_DH_LIN, 0, eh1);
          const double h2m = c12_scaled_mul(h2, 0, C12_DH_LIN, 0, eh2);
          const double h4m = c12_scaled_mul(h4, 0, C12_DH_QUAD, 0, eh4);
          const double h5m = c12_scaled_mul(h5, 0, C12_DH_QUAD, 0, eh5);

          c12_b_vol_cold_add<3>(
            u0, fc, h1m, eh1, h2m, eh2, h4m, eh4, h5m, eh5, mBz, eBz, sb_m, esb, r0_0, r0_1, r0_2
          );
          double dummy = 0.0;
          c12_b_vol_cold_add<2>(
            u1, fc, h1m, eh1, h2m, eh2, h4m, eh4, h5m, eh5, mBz, eBz, sb_m, esb, r1_0, r1_1, dummy
          );
        }
      }
    }

    // 2d. Velocity-space surface flux lift (vx & vy) with exact 2-/3-cell skip check.
    // Note: ONLY interior lower-face cfl_vx[ly][lx] and cfl_vy[ly][lx] are added to cfl_cell
    // (matching stock dg_vlasov_vel_flux_surf_cu.cu, which never double-counts upper faces).
    {
      const bool vx_lo_edge = (gx == 0);
      const bool vx_hi_edge = (gx == nvx - 1);
      const bool skip_vx =
        (vx_lo_edge && vx_hi_edge) ||
        (vx_lo_edge && fc0_abs < geo.skip_thresh_scaled &&
         fabs(f_tile[ly + 1][lx + 2][0]) < geo.skip_thresh_scaled) ||
        (vx_hi_edge && fabs(f_tile[ly + 1][lx][0]) < geo.skip_thresh_scaled &&
         fc0_abs < geo.skip_thresh_scaled) ||
        (!vx_lo_edge && !vx_hi_edge && fabs(f_tile[ly + 1][lx][0]) < geo.skip_thresh_scaled &&
         fc0_abs < geo.skip_thresh_scaled &&
         fabs(f_tile[ly + 1][lx + 2][0]) < geo.skip_thresh_scaled);

      const bool vy_lo_edge = (gy == 0);
      const bool vy_hi_edge = (gy == nvy - 1);
      const bool skip_vy =
        (vy_lo_edge && vy_hi_edge) ||
        (vy_lo_edge && fc0_abs < geo.skip_thresh_scaled &&
         fabs(f_tile[ly + 2][lx + 1][0]) < geo.skip_thresh_scaled) ||
        (vy_hi_edge && fabs(f_tile[ly][lx + 1][0]) < geo.skip_thresh_scaled &&
         fc0_abs < geo.skip_thresh_scaled) ||
        (!vy_lo_edge && !vy_hi_edge && fabs(f_tile[ly][lx + 1][0]) < geo.skip_thresh_scaled &&
         fc0_abs < geo.skip_thresh_scaled &&
         fabs(f_tile[ly + 2][lx + 1][0]) < geo.skip_thresh_scaled);

      auto lift_mode = [&](int mode, double &acc) {
        if (!skip_vx) {
          const int sx = __ldg(&ro_pm_s_1x2v[0][mode]);
          const int mx = __ldg(&ro_pm_m_1x2v[0][mode]);
          const double fl = fhat_vx[ly][lx][sx];
          const double fr = fhat_vx[ly][lx + 1][sx];
          const double pf = (mx == 0) ? C12_C0 : ((mx == 1) ? C12_C1 : C12_C2);
          const double comb = (mx == 1) ? -(fl + fr) : (fl - fr);
          acc = c12_fma(geo.rdx[1] * pf, comb, acc);
        }
        if (!skip_vy) {
          const int sy = __ldg(&ro_pm_s_1x2v[1][mode]);
          const int my = __ldg(&ro_pm_m_1x2v[1][mode]);
          const double fl = fhat_vy[ly][lx][sy];
          const double fr = fhat_vy[ly + 1][lx][sy];
          const double pf = (my == 0) ? C12_C0 : ((my == 1) ? C12_C1 : C12_C2);
          const double comb = (my == 1) ? -(fl + fr) : (fl - fr);
          acc = c12_fma(geo.rdx[2] * pf, comb, acc);
        }
      };

      const int m0_0 = __ldg(&ro_phase_idx_1x2v[u0][0]);
      const int m0_1 = __ldg(&ro_phase_idx_1x2v[u0][1]);
      const int m0_2 = __ldg(&ro_phase_idx_1x2v[u0][2]);
      const int m1_0 = __ldg(&ro_phase_idx_1x2v[u1][0]);
      const int m1_1 = __ldg(&ro_phase_idx_1x2v[u1][1]);
      lift_mode(m0_0, r0_0);
      lift_mode(m0_1, r0_1);
      lift_mode(m0_2, r0_2);
      lift_mode(m1_0, r1_0);
      lift_mode(m1_1, r1_1);

      if (sub == 0) {
        // Add ONLY interior lower-face velocity CFL (matches stock vel_flux_surf).
        cfl_cell += cfl_vx[ly][lx] + cfl_vy[ly][lx];
      }

      // 2e. Writeback to global rhs and cflrate.
      double *rhs_d = rhs + ridx * (long)rhs_nc;
      if (geo.overwrite_rhs) {
        rhs_d[m0_0] = r0_0;
        rhs_d[m0_1] = r0_1;
        rhs_d[m0_2] = r0_2;
        rhs_d[m1_0] = r1_0;
        rhs_d[m1_1] = r1_1;
      } else {
        rhs_d[m0_0] += r0_0;
        rhs_d[m0_1] += r0_1;
        rhs_d[m0_2] += r0_2;
        rhs_d[m1_0] += r1_0;
        rhs_d[m1_1] += r1_1;
      }
      if (sub == 0) {
        double *cfl_d = cflrate + pidx * (long)cfl_nc;
        if (geo.overwrite_cflrate) {
          cfl_d[0] = cfl_cell;
        } else {
          cfl_d[0] += cfl_cell;
        }
      }
    }
  }

  // 2f. CTA-uniform optional fused M1i reduction (6 components per x-cell).
  if (m1i_out) {
    // 4-lane grouped warp reduction across the 8 cells in each warp.
    m1x_acc += __shfl_down_sync(0xffffffffu, m1x_acc, 16);
    m1x_acc += __shfl_down_sync(0xffffffffu, m1x_acc, 8);
    m1x_acc += __shfl_down_sync(0xffffffffu, m1x_acc, 4);
    m1y_acc += __shfl_down_sync(0xffffffffu, m1y_acc, 16);
    m1y_acc += __shfl_down_sync(0xffffffffu, m1y_acc, 8);
    m1y_acc += __shfl_down_sync(0xffffffffu, m1y_acc, 4);

    if (lane < 3) {
      s_m1i_warp[warp_id][lane] = m1x_acc;
      s_m1i_warp[warp_id][3 + lane] = m1y_acc;
    }
    __syncthreads(); // B2: CTA-uniform when m1i_out != NULL.

    if (tid < 6) {
      const long cidx = ridx_1d(geo.ca, i0);
      const double sum =
        s_m1i_warp[0][tid] + s_m1i_warp[1][tid] + s_m1i_warp[2][tid] + s_m1i_warp[3][tid];
      atomicAdd(&m1i_out[cidx * (long)m1i_nc + tid], sum);
    }
  }
}

} // namespace

extern "C" {

bool
gkyl_dg_vlasov_colless_1x2v_p2_supported(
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
  if (conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || conf_basis->ndim != 1 ||
      conf_basis->poly_order != 2) {
    return false;
  }
  if (phase_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || phase_basis->ndim != 3 ||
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
  // Velocity directions (d = 1, 2) must have zero-flux BCs on both ends (upper offset d + pdim = d + 3).
  for (int d = 1; d < 3; ++d) {
    if (!zero_flux_flags[d] || !zero_flux_flags[d + 3]) {
      return false;
    }
  }
  return true;
}

void
gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_1x2v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs, struct gkyl_array *m1i_out
)
{
  assert(
    inp && inp->phase_grid && inp->conf_range && inp->vel_range && inp->hamil_range &&
    inp->phase_range
  );
  assert(
    inp->jacob_pos && inp->jacob_vel && inp->jacob_vel_surf && inp->hamil && fin && cflrate && rhs
  );
  assert(!(inp->has_E || inp->has_B) || inp->qmem);
  if (inp->phase_range->volume <= 0) {
    if (m1i_out) {
      gkyl_array_clear_range(m1i_out, 0.0, inp->conf_range);
    }
    return;
  }
  if (m1i_out) {
    assert(m1i_out->ncomp >= 6u);
    gkyl_array_clear_range(m1i_out, 0.0, inp->conf_range);
  }

  const struct colless_1x2v_geom geo = build_colless_1x2v_geom(inp);
  const int ncx = geo.shape[0];
  const int nvx = geo.shape[1];
  const int nvy = geo.shape[2];

  const double *jpos_d = (const double *)inp->jacob_pos->data;
  const int jpos_nc = (int)(inp->jacob_pos->esznc / sizeof(double));
  const double *jvel_d = (const double *)inp->jacob_vel->data;
  const int jvel_nc = (int)(inp->jacob_vel->esznc / sizeof(double));
  const double *jvs_d = (const double *)inp->jacob_vel_surf->data;
  const int jvs_nc = (int)(inp->jacob_vel_surf->esznc / sizeof(double));
  const double *ham_d = (const double *)inp->hamil->data;
  const int ham_nc = (int)(inp->hamil->esznc / sizeof(double));
  const double *qm_d = inp->qmem ? (const double *)inp->qmem->data : nullptr;
  const int qm_nc = inp->qmem ? (int)(inp->qmem->esznc / sizeof(double)) : 0;
  const double *fin_d = (const double *)fin->data;
  const int fin_nc = (int)(fin->esznc / sizeof(double));
  double *cfl_d = (double *)cflrate->data;
  const int cfl_nc = (int)(cflrate->esznc / sizeof(double));
  double *rhs_d = (double *)rhs->data;
  const int rhs_nc = (int)(rhs->esznc / sizeof(double));
  double *m1i_d = m1i_out ? (double *)m1i_out->data : nullptr;
  const int m1i_nc = m1i_out ? (int)(m1i_out->esznc / sizeof(double)) : 0;

  if (nvy <= 2) {
    const int ntiles_vx = (nvx + 15) / 16;
    const int ntiles_vy = (nvy + 1) / 2;
    const int ntiles_v = ntiles_vx * ntiles_vy;
    const long total_blocks = (long)ncx * (long)ntiles_v;
    assert(total_blocks > 0 && total_blocks <= INT_MAX);
    dg_vlasov_colless_1x2v_p2_fused_cu_kernel<16, 2>
      <<<(unsigned)total_blocks, C12_THREADS, 0, gkyl_cu_active_stream()>>>(
        geo, ntiles_vx, ntiles_v, jpos_d, jpos_nc, jvel_d, jvel_nc, jvs_d, jvs_nc, ham_d, ham_nc,
        qm_d, qm_nc, fin_d, fin_nc, cfl_d, cfl_nc, rhs_d, rhs_nc, m1i_d, m1i_nc
      );
  } else {
    const int ntiles_vx = (nvx + 7) / 8;
    const int ntiles_vy = (nvy + 3) / 4;
    const int ntiles_v = ntiles_vx * ntiles_vy;
    const long total_blocks = (long)ncx * (long)ntiles_v;
    assert(total_blocks > 0 && total_blocks <= INT_MAX);
    dg_vlasov_colless_1x2v_p2_fused_cu_kernel<8, 4>
      <<<(unsigned)total_blocks, C12_THREADS, 0, gkyl_cu_active_stream()>>>(
        geo, ntiles_vx, ntiles_v, jpos_d, jpos_nc, jvel_d, jvel_nc, jvs_d, jvs_nc, ham_d, ham_nc,
        qm_d, qm_nc, fin_d, fin_nc, cfl_d, cfl_nc, rhs_d, rhs_nc, m1i_d, m1i_nc
      );
  }
}

} // extern "C"
