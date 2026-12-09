/* -*- c++ -*- */

// Direct non-RDC CUDA fast path for 1x3v serendipity p=2 collisionless
// Vlasov-Maxwell updates (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE,
// GKYL_FIELD_E_B, identity position/velocity maps, HO surface fluxes).
//
// Performance architecture:
//   - All device helpers live in an anonymous namespace and are force-inlined
//     into the __global__ entry points (zero indirect device calls, zero stack
//     frames, zero local-memory spills on sm_80/sm_90/sm_120 under RDC builds).
//   - Lane-indexed lookup tables live in __device__ static const read-only
//     memory (accessed via __ldg / L1 RO cache) rather than broadcast-only
//     __constant__ memory, eliminating warp-divergent constant-cache replay.
//   - Orthonormal HO velocity surface fluxes use a register-resident 1D-1D-1D
//     even/odd Gauss-Legendre factorization with warp shuffles (zero V2d/Vw2d_T
//     table loads, zero intermediate F_nodal/t SMEM buffers, 32/32 active lanes).
//   - Pure-modal 1D 3x3 triple-product E_vol + B_vol uses row-length-sorted
//     287 B compact RO tables derived from gkyl_vlasov_colless_p2_tables.h with
//     strict E / Bx / By / Bz operator separation and hoisted per-cell/per-CTA
//     Jacobian reciprocals.

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov_colless_1x3v_p2_priv.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

#include <gkyl_vlasov_colless_p2_tables_priv.h>

namespace
{

constexpr int COLLESS1_WARP_SIZE = 32;
constexpr int COLLESS1_WARPS_PER_BLOCK = 4;
constexpr int COLLESS1_THREADS = COLLESS1_WARP_SIZE * COLLESS1_WARPS_PER_BLOCK;

// Slab geometry for the fused double-buffered 4x4 (ivx, ivy)
// ivz-streaming slab kernel (16 cells/slice, 4 warps/CTA, ~27.8 KiB static SMEM).
constexpr int COLLESS1_FUSED_TX = 4;
constexpr int COLLESS1_FUSED_TY = 4;
constexpr int COLLESS1_FUSED_NSLAB = COLLESS1_FUSED_TX * COLLESS1_FUSED_TY; // 16 cells/slice.
constexpr int COLLESS1_FUSED_WARPS = 4;
constexpr int COLLESS1_FUSED_THREADS = COLLESS1_WARP_SIZE * COLLESS1_FUSED_WARPS;

// Per-architecture minimum resident CTAs per SM tuned for zero local-memory
// spills under both -rdc=false (preferred self-contained TU build) and
// -rdc=true (fallback) with -Xptxas --disable-optimizer-constants.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
constexpr int COLLESS1_VFS_MIN_CTAS = 6;
constexpr int COLLESS1_HDG_MIN_CTAS = 6;
constexpr int COLLESS1_FUSED_MIN_CTAS = 3;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
constexpr int COLLESS1_VFS_MIN_CTAS = 6;
constexpr int COLLESS1_HDG_MIN_CTAS = 6;
constexpr int COLLESS1_FUSED_MIN_CTAS = 5;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#ifdef __CUDACC_RDC__
constexpr int COLLESS1_VFS_MIN_CTAS = 3;
constexpr int COLLESS1_HDG_MIN_CTAS = 4;
constexpr int COLLESS1_FUSED_MIN_CTAS = 2;
#else
constexpr int COLLESS1_VFS_MIN_CTAS = 4;
constexpr int COLLESS1_HDG_MIN_CTAS = 4;
constexpr int COLLESS1_FUSED_MIN_CTAS = 4;
#endif
#else
constexpr int COLLESS1_VFS_MIN_CTAS = 3;
constexpr int COLLESS1_HDG_MIN_CTAS = 4;
constexpr int COLLESS1_FUSED_MIN_CTAS = 3;
#endif

// Exact orthonormal 1D Legendre & 4-point Gauss-Legendre scalar constants
// (matching gkyl_vlasov_colless_p2_tables.h to full IEEE-754 double precision).
constexpr double COLLESS1_C0 = 0.707106781186547573; // sqrt(1/2).
constexpr double COLLESS1_C1 = 1.22474487139158894; // sqrt(3/2).
constexpr double COLLESS1_C2 = 1.58113883008418976; // sqrt(5/2).
constexpr double COLLESS1_SQRT3 = 1.73205080756887719; // sqrt(3).
constexpr double COLLESS1_SQRT5 = 2.23606797749978981; // sqrt(5).
constexpr double COLLESS1_TWO_INV_SQRT5 = 0.894427190999915855; // 2/sqrt(5).
constexpr double COLLESS1_SQRT15 = 3.87298334620741702; // sqrt(15).
constexpr double COLLESS1_DH_LIN = GKYL_VC_P2_DH_LIN; // sqrt(3)/(2*sqrt(2)).
constexpr double COLLESS1_DH_QUAD = GKYL_VC_P2_DH_QUAD; // 3*sqrt(5/8).
constexpr double COLLESS1_MV_01 = 1.3693063937629151; // sqrt(15/8).
constexpr double COLLESS1_SURFX_CFL = 0.8838834764831842;

// 1D 4-point Gauss-Legendre orthonormal Legendre values at positive nodes:
// P1(|x_q|) > 0, P2(x_0) > 0, P2(x_1) < 0.
constexpr double COLLESS1_P1_0 = 1.05467228119388534;
constexpr double COLLESS1_P1_1 = 0.416390039500913023;
constexpr double COLLESS1_P2_0 = 0.968184464684403112;
constexpr double COLLESS1_P2_1 = -0.516430513231777466;

// Weighted Gauss-Legendre projection factors w_q * P_m(|x_q|).
// Note w_0*P_2(x_0) = -w_1*P_2(x_1) identically.
constexpr double COLLESS1_W0_0 = 0.245970519865289949;
constexpr double COLLESS1_W0_1 = 0.461136261321257568;
constexpr double COLLESS1_W1_0 = 0.366872863045464126;
constexpr double COLLESS1_W1_1 = 0.271546746793544624;
constexpr double COLLESS1_W2_0 = 0.336787657027281695;

// Pre-multiplied |dH/dv_m| quadratic factors (3*sqrt(10)/4)*|x_q| at GL4 nodes.
constexpr double COLLESS1_D1_GL4_0 = 2.04236409038525180;
constexpr double COLLESS1_D1_GL4_1 = 0.806335844256842349;

// Exact 1D orthonormal p=2 Legendre triple-product constants (c0 = COLLESS1_C0 = 1/sqrt(2)).
constexpr double COLLESS1_M1D_C1 = 0.632455532033675882; // sqrt(2/5).
constexpr double COLLESS1_M1D_C2 = 0.451753951452625646; // sqrt(10)/7.

// -----------------------------------------------------------------------------
// Compact read-only lookup tables in global .rodata (L1 RO cache via __ldg).
// Keeps lane-divergent table accesses completely out of broadcast-only c[0x3].
// All values are exact algebraic projections of gkyl_vlasov_colless_p2_tables.h.
// -----------------------------------------------------------------------------

// Bitmask for ghat rows where c0 == COLLESS1_C1 (rows 7, 11, 13, 17) vs MV_01.
constexpr uint32_t COLLESS1_GHAT_C0_ALT_MASK = (1u << 7) | (1u << 11) | (1u << 13) | (1u << 17);

// Canonical phase index table mirroring gkyl_vc_p2_phase_idx_1x[20][3].
__device__ static const int8_t ro_phase_idx_1x[20][3] = {
  {0, 1, 11},   {3, 6, 21},   {4, 8, 25},   {10, 17, 37}, {2, 5, 19},   {7, 15, 32},  {9, 16, 35},
  {18, 31, 44}, {12, 20, -1}, {22, 33, -1}, {26, 36, -1}, {38, 45, -1}, {13, 23, -1}, {14, 28, -1},
  {27, 39, -1}, {30, 42, -1}, {24, 34, -1}, {29, 41, -1}, {40, 46, -1}, {43, 47, -1}
};

// Fixed 3-slot trace map (dir, surface mode s, normal degree m in 0..2 -> phase mode or -1).
// Mirrors gkyl_vc_p2_out_off_1x / out_mode_1x / out_m_1x with m=0 and m=1 always present.
__device__ static const int8_t ro_trace_mode[3][20][3] = {
  {{0, 2, 12},   {1, 5, 20},   {3, 7, 22},   {4, 9, 26},   {6, 15, 33},  {8, 16, 36},  {10, 18, 38},
   {11, 19, -1}, {13, 24, -1}, {14, 29, -1}, {17, 31, 45}, {21, 32, -1}, {23, 34, -1}, {25, 35, -1},
   {27, 40, -1}, {28, 41, -1}, {30, 43, -1}, {37, 44, -1}, {39, 46, -1}, {42, 47, -1}},
  {{0, 3, 13},   {1, 6, 23},   {2, 7, 24},   {4, 10, 27},  {5, 15, 34},  {8, 17, 39},  {9, 18, 40},
   {11, 21, -1}, {12, 22, -1}, {14, 30, -1}, {16, 31, 46}, {19, 32, -1}, {20, 33, -1}, {25, 37, -1},
   {26, 38, -1}, {28, 42, -1}, {29, 43, -1}, {35, 44, -1}, {36, 45, -1}, {41, 47, -1}},
  {{0, 4, 14},   {1, 8, 28},   {2, 9, 29},   {3, 10, 30},  {5, 16, 41},  {6, 17, 42},  {7, 18, 43},
   {11, 25, -1}, {12, 26, -1}, {13, 27, -1}, {15, 31, 47}, {19, 35, -1}, {20, 36, -1}, {21, 37, -1},
   {22, 38, -1}, {23, 39, -1}, {24, 40, -1}, {32, 44, -1}, {33, 45, -1}, {34, 46, -1}}
};

// Phase-mode -> surface-mode scatter maps mirroring gkyl_vc_p2_pm_{s,m}_1x.
__device__ static const uint8_t ro_pm_s_1x[3][48] = {
  {0, 1,  0, 2,  3,  1, 4,  2,  5,  3, 6,  7,  0, 8,  9, 4,  5,  10, 6,  7,  1,  11, 2,  12,
   8, 13, 3, 14, 15, 9, 16, 10, 11, 4, 12, 13, 5, 17, 6, 18, 14, 15, 19, 16, 17, 10, 18, 19},
  {0, 1,  2,  0, 3,  4,  1, 2,  5,  6,  3, 7,  8,  0,  9,  4, 10, 5,  6,  11, 12, 7,  8,  1,
   2, 13, 14, 3, 15, 16, 9, 10, 11, 12, 4, 17, 18, 13, 14, 5, 6,  19, 15, 16, 17, 18, 10, 19},
  {0,  1, 2, 3, 0, 4, 5, 6,  1,  2,  3,  7,  8,  9,  0,  10, 4,  5, 6, 11, 12, 13, 14, 15,
   16, 7, 8, 9, 1, 2, 3, 10, 17, 18, 19, 11, 12, 13, 14, 15, 16, 4, 5, 6,  17, 18, 19, 10}
};
__device__ static const uint8_t ro_pm_m_1x[3][48] = {
  {0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 2, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 0,
   1, 0, 2, 0, 0, 1, 0, 1, 1, 2, 1, 1, 2, 0, 2, 0, 1, 1, 0, 1, 1, 2, 1, 1},
  {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 2, 0, 1, 0, 1, 1, 0, 0, 1, 1, 2,
   2, 0, 0, 2, 0, 0, 1, 1, 1, 1, 2, 0, 0, 1, 1, 2, 2, 0, 1, 1, 1, 1, 2, 1},
  {0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 2, 0, 1, 1, 1, 0, 0, 0, 0, 0,
   0, 1, 1, 1, 2, 2, 2, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2}
};

// Exact diagonal scaling from orthonormal surface projection to Gkeyll's stock
// vel_flux_surf convention (r_a * r_b0 * r_b1, used only by split kernels).
__device__ static const double ro_stock_surf_scale[20] = {
  2.82842712474618985e+00,  4.08248290463862862e+00,  4.08248290463862862e+00,
  4.08248290463862862e+00,  5.89255650988789359e+00,  5.89255650988789359e+00,
  5.89255650988789359e+00,  -4.86504255410519626e+00, -4.86504255410519892e+00,
  -4.86504255410519892e+00, 8.50517271799714258e+00,  -7.02208407057904793e+00,
  -7.02208407057905060e+00, -7.02208407057904793e+00, -7.02208407057905060e+00,
  -7.02208407057905060e+00, -7.02208407057905060e+00, -1.01355053210524897e+01,
  -1.01355053210524932e+01, -1.01355053210524932e+01
};
__device__ static const double ro_stock_surf_scale_inv[20] = {
  3.53553390593273786e-01,  2.44948974278317910e-01,  2.44948974278317910e-01,
  2.44948974278317910e-01,  1.69705627484771471e-01,  1.69705627484771471e-01,
  1.69705627484771471e-01,  -2.05548047910944776e-01, -2.05548047910944665e-01,
  -2.05548047910944665e-01, 1.17575507653592592e-01,  -1.42407864951343277e-01,
  -1.42407864951343222e-01, -1.42407864951343277e-01, -1.42407864951343222e-01,
  -1.42407864951343222e-01, -1.42407864951343222e-01, -9.86630629972535117e-02,
  -9.86630629972534839e-02, -9.86630629972534839e-02
};

// Row-length-sorted 287 B compact RO tables for single-DFMA conf-nodal E_vol + B_vol
// (exact bit-packed representation of gkyl_vc_p2_md0_* and gkyl_vc_p2_mdd_*).
// Sorting the 19 nonzero canonical velocity rows by descending mdd row length
// eliminates intra-warp loop divergence across the 3 warp passes (8+8+3 rows),
// while pre-scaling a_buf[30][4] turns every md0/mdd entry into a single DFMA:
//   slots 0..2:   sqrt(3)*a0[0..2]       slots 3..5:   sqrt(15)*a0[0..2]
//   slots 6..11:  1.0*a1[0..5]           slots 12..17: (2/sqrt(5))*a1[0..5]
//   slots 18..23: sqrt(5)*a1[0..5]       slots 24..29: 2.0*a1[0..5]
__device__ static const uint8_t ro_eb_order[19] = {7,  11, 18, 19, 3, 5, 6, 9,  10, 14,
                                                   15, 16, 17, 1,  2, 4, 8, 12, 13};
// md0 packed uint8_t: (slot << 5) | u_in (slot in 0..5, u_in in 0..19).
__device__ static const uint8_t ro_md0_off[20] = {0,  3,  6,  9,  12, 14, 16, 18, 20, 22,
                                                  24, 26, 28, 30, 31, 32, 33, 34, 35, 36};
__device__ static const uint8_t ro_md0_pack[36] = {3,   38, 69,  103, 42,  73, 14,  135, 80,
                                                   15,  49, 167, 34,  65,  1,  36,  2,   68,
                                                   101, 40, 102, 72,  131, 76, 45,  163, 12,
                                                   133, 13, 166, 32,  64,  0,  100, 129, 162};
// mdd packed uint16_t: (slot << 5) | u_in (slot in 6..29, u_in in 0..19).
__device__ static const uint8_t ro_mdd_off[20] = {0,  12, 20, 28, 36, 42, 48, 54, 59, 64,
                                                  69, 74, 79, 84, 86, 88, 90, 92, 94, 96};
__device__ static const uint16_t ro_mdd_pack[96] = {
  194, 398, 225, 431, 260, 465, 290, 490, 321, 521, 356, 560, 582, 786, 613, 819,
  264, 486, 517, 360, 387, 236, 645, 851, 675, 875, 332, 549, 205, 419, 454, 301,
  707, 907, 742, 946, 256, 461, 294, 325, 352, 556, 192, 396, 227, 262, 288, 488,
  195, 224, 429, 320, 520, 357, 580, 784, 615, 266, 484, 583, 612, 817, 516, 361,
  641, 847, 679, 336, 545, 450, 305, 711, 738, 942, 385, 238, 647, 673, 873, 207,
  418, 706, 906, 743, 258, 292, 324, 353, 193, 226, 581, 614, 643, 677, 710, 739
};

struct colless_1x3v_geom {
  long volume;
  // Sub-range inverse indexing multipliers and bounds for phase_range.
  long ia1, ia2, ia3, ia4;
  int lo[4];
  int up[4];
  // Linear indexing strides for phase_range (fin, cflrate).
  long pa[5];
  // Linear indexing strides for rhs_range (adjusted for any lower-bound shift).
  long ra[5];
  // Linear indexing strides for vel_flux_range (adjusted for any lower-bound shift).
  long fa[5];
  // Linear indexing strides for conf_range (1D).
  long ca[2];
  // Linear indexing strides for vel_range (3D).
  long va[4];
  // Linear indexing strides for hamil_range (3D).
  long ha[4];
  // Grid geometry.
  double glo1; // phase_grid->lower[1] (for wv = xc[1]).
  double dx[4];
  double rdx[4]; // 2.0 / dx[d].
  double skip_thresh_scaled;
  int zero_flux[8];
  bool has_E;
  bool has_B;
  bool overwrite_rhs;
  bool overwrite_cflrate;
};

static struct colless_1x3v_geom
build_colless_1x3v_geom(const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp)
{
  struct colless_1x3v_geom geo = {};
  const struct gkyl_range *pr = inp->phase_range;
  const struct gkyl_range *rr = inp->rhs_range ? inp->rhs_range : pr;
  const struct gkyl_range *fr = inp->vel_flux_range ? inp->vel_flux_range : pr;
  const struct gkyl_range *cr = inp->conf_range;
  const struct gkyl_range *vr = inp->vel_range;
  const struct gkyl_range *hr = inp->hamil_range;

  geo.volume = pr->volume;
  geo.ia1 = pr->iac[1];
  geo.ia2 = pr->iac[2];
  geo.ia3 = pr->iac[3];
  geo.ia4 = pr->iac[4];
  for (int d = 0; d < 4; ++d) {
    geo.lo[d] = pr->lower[d];
    geo.up[d] = pr->upper[d];
    geo.dx[d] = inp->phase_grid->dx[d];
    geo.rdx[d] = 2.0 / inp->phase_grid->dx[d];
  }
  geo.glo1 = inp->phase_grid->lower[1];

  for (int d = 0; d < 5; ++d) {
    geo.pa[d] = pr->ac[d];
    geo.ra[d] = rr->ac[d];
    geo.fa[d] = fr->ac[d];
  }
  // Absorb any lower-index difference between phase_range and rhs_range /
  // vel_flux_range so both phase_range-aligned and 0-based packed ranges work.
  for (int d = 0; d < 4; ++d) {
    geo.ra[0] += (long)(rr->lower[d] - pr->lower[d]) * rr->ac[d + 1];
    geo.fa[0] += (long)(fr->lower[d] - pr->lower[d]) * fr->ac[d + 1];
  }

  geo.ca[0] = cr->ac[0];
  geo.ca[1] = cr->ac[1];
  for (int d = 0; d < 4; ++d) {
    geo.va[d] = vr->ac[d];
    geo.ha[d] = hr->ac[d];
  }

  // Scale skip_cell_thresh identically to dg_vlasov / dg_vlasov_vel_flux_surf
  // (in IEEE-754 binary64, pow(sqrt(2.0), 4.0) is 1 ULP above 4.0).
  geo.skip_thresh_scaled =
    (inp->skip_cell_thresh > 0.0) ? (inp->skip_cell_thresh * pow(sqrt(2.0), (double)4)) : -1.0;
  for (int d = 0; d < 8; ++d) {
    geo.zero_flux[d] = inp->zero_flux_flags[d];
  }
  geo.has_E = inp->has_E;
  geo.has_B = inp->has_B;
  geo.overwrite_rhs = inp->overwrite_rhs;
  geo.overwrite_cflrate = inp->overwrite_cflrate;
  return geo;
}

// FMA helper honoring USE_STRICT_FP=1 (-DGKYL_FP_CONTRACT_OFF --fmad=false).
__device__ __forceinline__ double
colless1_fma(double a, double b, double c)
{
#ifdef GKYL_FP_CONTRACT_OFF
  return a * b + c;
#else
  return fma(a, b, c);
#endif
}

// Non-contracted IEEE round-to-nearest-even multiply/add so symmetric opposite-sign
// products cancel to exact 0.0 in both FAST (-use_fast_math) and STRICT_FP builds.
__device__ __forceinline__ double
colless1_mul_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

__device__ __forceinline__ double
colless1_add_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

// Exact IEEE-754 binary64 bitwise safe-band predicates (unbiased e in [-200, +200]) and
// pure-register power-of-2 rescaling helpers (zero libdevice frexp/ldexp calls, zero stack).
__device__ __forceinline__ bool
colless1_in_safe_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x33700000u) <= 0x19000000u;
}

__device__ __forceinline__ bool
colless1_in_safe_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x33700000u) <= 0x19000000u);
}

__device__ __forceinline__ bool
colless1_is_finite(double x)
{
  return (((unsigned)__double2hiint(x)) & 0x7ff00000u) != 0x7ff00000u;
}

__device__ __forceinline__ bool
colless1_is_finite_nonzero(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  return ((hi & 0x7ff00000u) != 0x7ff00000u) && ((hi | lo) != 0u);
}

__device__ __forceinline__ double
colless1_norm_split(double x, int &e_out)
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
colless1_ldexp_exact(double x, int e)
{
  int ex;
  const double m = colless1_norm_split(x, ex);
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

__device__ __forceinline__ double
colless1_safe_cfl(double dv1, double amax, double jmin)
{
  const unsigned hi_a = ((unsigned)__double2hiint(amax)) & 0x7fffffffu;
  const unsigned lo_a = (unsigned)__double2loint(amax);
  const unsigned exp_a = hi_a & 0x7ff00000u;
  const bool amax_ok = ((hi_a | lo_a) == 0u) || ((exp_a - 0x19d00000u) <= 0x4c400000u);
  if (colless1_in_safe_band_nz(dv1) && (jmin > 0.0) && colless1_in_safe_band_nz(jmin) && amax_ok) {
    const double num = (2.5 * dv1) * amax;
    return (jmin == 1.0) ? num : (num / jmin);
  }
  if (colless1_is_finite_nonzero(dv1) && colless1_is_finite_nonzero(amax) && (jmin > 0.0) &&
      colless1_is_finite_nonzero(jmin)) {
    int ed, ea, ej = 0;
    const double md = colless1_norm_split(dv1, ed);
    const double ma = colless1_norm_split(amax, ea);
    const double mj = (jmin == 1.0) ? 1.0 : colless1_norm_split(jmin, ej);
    const double q = (jmin == 1.0) ? ((2.5 * md) * ma) : (((2.5 * md) * ma) / mj);
    return colless1_ldexp_exact(q, ed + ea - ej);
  }
  if (colless1_is_finite(dv1) && ((hi_a | lo_a) == 0u) && (jmin > 0.0) &&
      colless1_is_finite(jmin)) {
    return 0.0;
  }
  const double num = (2.5 * dv1) * amax;
  return (jmin == 1.0) ? num : (num / jmin);
}

// Stock-order Lorentz acceleration E + (b_first*dh_first + b_second*dh_second) with exact
// power-of-2 0.25/4.0 overflow-cancellation guard on finite inputs.
__device__ __forceinline__ double
colless1_lorentz_alpha(double E, double b_first, double dh_first, double b_second, double dh_second)
{
  const double b_sum = colless1_fma(b_first, dh_first, b_second * dh_second);
  double a = E + b_sum;
  if (!colless1_is_finite(a) && colless1_is_finite(E) && colless1_is_finite(b_first) &&
      colless1_is_finite(dh_first) && colless1_is_finite(b_second) &&
      colless1_is_finite(dh_second)) {
    const double bs = colless1_fma(0.25 * b_first, dh_first, (0.25 * b_second) * dh_second);
    a = 4.0 * ((0.25 * E) + bs);
  }
  return a;
}

// Exponent-safe (rdx / jv) * h * c: fast path uses precomputed jv_inv when all inputs lie in the
// [-200, +200] safe band (zero divisions on normal physics); cold path splits exact exponents so
// rdx * (1/jv) never spuriously overflows or underflows before applying h.
__device__ __forceinline__ double
colless1_safe_dh_term(double rdx, double jv, double jv_inv, double h, double c)
{
  if (colless1_in_safe_band_nz(rdx) && (jv > 0.0) && colless1_in_safe_band_nz(jv) &&
      colless1_in_safe_band(h)) {
    const double sc = (jv == 1.0) ? rdx : (rdx * jv_inv);
    return (sc * h) * c;
  }
  if (colless1_is_finite(rdx) && (jv > 0.0) && colless1_is_finite_nonzero(jv) &&
      colless1_is_finite(h)) {
    if (!colless1_is_finite_nonzero(rdx) || !colless1_is_finite_nonzero(h)) {
      return 0.0;
    }
    int er = 0, ej = 0, eh = 0, ec = 0;
    const double mr = colless1_norm_split(rdx, er);
    const double mj = (jv == 1.0) ? 1.0 : colless1_norm_split(jv, ej);
    const double mh = colless1_norm_split(h, eh);
    const double mc = colless1_norm_split(c, ec);
    const double q = ((jv == 1.0) ? mr : (mr / mj)) * (mh * mc);
    return colless1_ldexp_exact(q, er - ej + eh + ec);
  }
  const double sc = (jv == 1.0) ? rdx : (rdx / jv);
  return (sc * h) * c;
}

// Exponent-separated 1x3v B_vol prefactor r_a * r_b * jv * B_q -> m_b * 2^e_b.
// Hot path keeps e_b = 0 when all 4 factors lie in [-200, +200] (no exponent splitting).
__device__ __forceinline__ double
colless1_safe_bvol_prefac(double r_a, double r_b, double jv, double B_q, int &e_b)
{
  if (colless1_in_safe_band(r_a) && colless1_in_safe_band(r_b) && colless1_in_safe_band(jv) &&
      colless1_in_safe_band(B_q)) {
    e_b = 0;
    return (r_a * r_b) * (jv * B_q);
  }
  if (colless1_is_finite_nonzero(r_a) && colless1_is_finite_nonzero(r_b) &&
      colless1_is_finite_nonzero(jv) && colless1_is_finite_nonzero(B_q)) {
    int ea = 0, eb = 0, ej = 0, eq = 0;
    const double ma = colless1_norm_split(r_a, ea);
    const double mb = colless1_norm_split(r_b, eb);
    const double mj = colless1_norm_split(jv, ej);
    const double mq = colless1_norm_split(B_q, eq);
    e_b = ea + eb + ej + eq;
    return (ma * mb) * (mj * mq);
  }
  e_b = 0;
  if (colless1_is_finite(r_a) && colless1_is_finite(r_b) && colless1_is_finite(jv) &&
      colless1_is_finite(B_q)) {
    return 0.0;
  }
  return (r_a * r_b) * (jv * B_q);
}

// Tighter [-120, +120] volume safe band: guarantees all 6-factor B_vol*f products
// (<= 2^(+/-735)) and simultaneous 106-bit FMA cancellations stay strictly normal
// with zero overflow, zero underflow, and zero subnormals.
__device__ __forceinline__ bool
colless1_in_vol_band_nz(double x)
{
  const unsigned exp_bits = ((unsigned)__double2hiint(x)) & 0x7ff00000u;
  return (exp_bits - 0x38700000u) <= 0x0f000000u;
}

__device__ __forceinline__ bool
colless1_in_vol_band(double x)
{
  const unsigned hi = ((unsigned)__double2hiint(x)) & 0x7fffffffu;
  const unsigned lo = (unsigned)__double2loint(x);
  const unsigned exp_bits = hi & 0x7ff00000u;
  return ((hi | lo) == 0u) || ((exp_bits - 0x38700000u) <= 0x0f000000u);
}

// Exponent-separated (rdx / jv) * val -> m * 2^e_out (finite nonzero |m| in [1, 2)).
__device__ __forceinline__ double
colless1_scaled_dh_term(double rdx, double jv, double val, int &e_out)
{
  if (colless1_is_finite(rdx) && (jv > 0.0) && colless1_is_finite_nonzero(jv) &&
      colless1_is_finite(val)) {
    if (!colless1_is_finite_nonzero(rdx) || !colless1_is_finite_nonzero(val)) {
      e_out = 0;
      return 0.0;
    }
    int er = 0, ej = 0, ev = 0, eq = 0;
    const double mr = colless1_norm_split(rdx, er);
    const double mj = (jv == 1.0) ? 1.0 : colless1_norm_split(jv, ej);
    const double mv = colless1_norm_split(val, ev);
    const double q = ((jv == 1.0) ? mr : (mr / mj)) * mv;
    const double mq = colless1_norm_split(q, eq);
    e_out = er - ej + ev + eq;
    return mq;
  }
  e_out = 0;
  return ((jv == 1.0) ? rdx : (rdx / jv)) * val;
}

// Exponent-separated h * (mb * 2^eb) * c -> m * 2^e_out (finite nonzero |m| in [1, 2)).
__device__ __forceinline__ double
colless1_scaled_bvol_term(double h, double mb, int eb, double c, int &e_out)
{
  if (!colless1_is_finite(h) || !colless1_is_finite(mb)) {
    e_out = 0;
    return (h * mb) * c;
  }
  if (!colless1_is_finite_nonzero(h) || !colless1_is_finite_nonzero(mb)) {
    e_out = 0;
    return 0.0;
  }
  int eh = 0, em = 0, ec = 0, ep = 0;
  const double mh = colless1_norm_split(h, eh);
  const double mm = colless1_norm_split(mb, em);
  const double mc = colless1_norm_split(c, ec);
  const double p = (mh * mm) * mc;
  const double mp = colless1_norm_split(p, ep);
  e_out = eh + eb + em + ec + ep;
  return mp;
}

// Add bm * 2^be into am * 2^ae in exponent-separated form, preserving IEEE nonfinite semantics.
__device__ __forceinline__ void
colless1_scaled_add(double &am, int &ae, double bm, int be)
{
  if (!colless1_is_finite(am) || !colless1_is_finite(bm)) {
    if (!colless1_is_finite(am) && !colless1_is_finite(bm)) {
      am = am + bm;
    } else if (!colless1_is_finite(bm)) {
      am = bm;
    }
    ae = 0;
    return;
  }
  if (!colless1_is_finite_nonzero(bm)) {
    return;
  }
  int ebn = 0;
  bm = colless1_norm_split(bm, ebn);
  be += ebn;
  if (!colless1_is_finite_nonzero(am)) {
    am = bm;
    ae = be;
    return;
  }
  int ean = 0;
  am = colless1_norm_split(am, ean);
  ae += ean;
  if (ae < be) {
    const double tm = am;
    am = bm;
    bm = tm;
    const int te = ae;
    ae = be;
    be = te;
  }
  const int diff = ae - be;
  if (diff > 60) {
    return;
  }
  const double s = am + bm * __hiloint2double((1023 - diff) << 20, 0);
  if (!colless1_is_finite_nonzero(s)) {
    am = s;
    ae = 0;
    return;
  }
  int es = 0;
  am = colless1_norm_split(s, es);
  ae += es;
}

// Sum 3 scaled terms in descending-exponent order so exact cancellation of two huge terms
// preserves a much smaller third term at full precision.
__device__ __forceinline__ double
colless1_scaled_add3(double m0, int e0, double m1, int e1, double m2, int e2, int &e_out)
{
  const int k0 = colless1_is_finite_nonzero(m0) ? e0 : -1000000;
  const int k1 = colless1_is_finite_nonzero(m1) ? e1 : -1000000;
  const int k2 = colless1_is_finite_nonzero(m2) ? e2 : -1000000;
  int a_k = k0, b_k = k1, c_k = k2;
  if (a_k < b_k) {
    const double tm = m0;
    m0 = m1;
    m1 = tm;
    const int te = e0;
    e0 = e1;
    e1 = te;
    const int tk = a_k;
    a_k = b_k;
    b_k = tk;
  }
  if (b_k < c_k) {
    const double tm = m1;
    m1 = m2;
    m2 = tm;
    const int te = e1;
    e1 = e2;
    e2 = te;
    const int tk = b_k;
    b_k = c_k;
    c_k = tk;
  }
  if (a_k < b_k) {
    const double tm = m0;
    m0 = m1;
    m1 = tm;
    const int te = e0;
    e0 = e1;
    e1 = te;
  }
  colless1_scaled_add(m0, e0, m1, e1);
  colless1_scaled_add(m0, e0, m2, e2);
  e_out = e0;
  return m0;
}

// Multiply two exponent-separated values (am * 2^ae) * (bm * 2^be) -> m * 2^e_out,
// preserving IEEE nonfinite semantics (including 0 * Inf = NaN).
__device__ __forceinline__ double
colless1_scaled_mul(double am, int ae, double bm, int be, int &e_out)
{
  if (!colless1_is_finite(am) || !colless1_is_finite(bm)) {
    e_out = 0;
    return am * bm;
  }
  if (!colless1_is_finite_nonzero(am) || !colless1_is_finite_nonzero(bm)) {
    e_out = 0;
    return 0.0;
  }
  int ea = 0, eb = 0, ep = 0;
  const double na = colless1_norm_split(am, ea);
  const double nb = colless1_norm_split(bm, eb);
  const double mp = colless1_norm_split(na * nb, ep);
  e_out = ae + be + ea + eb + ep;
  return mp;
}

// Exponent-separated per-component B_bc velocity contraction for (row_slot, bc, conf mode b).
// Each (row_slot, bc) has <= 6 matching velocity entries (<= 2 md0 + <= 4 mdd); accumulating
// them in strictly descending (exponent, |mantissa|) order guarantees exact cancellation of
// matching huge pairs before smaller terms are added, with O(1) registers and zero spills.
__device__ __forceinline__ double
colless1_cold_bvol_vel_sum(
  int row_slot, int bc, int b, const double *fc_smem, const double *H_m, const double *H_e,
  int &s_e, bool &has_b
)
{
  const int c_pos = (bc == 2) ? 0 : (bc + 1);
  const int c_neg = (bc == 0) ? 2 : (bc - 1);
  const int d0_beg = __ldg(&ro_md0_off[row_slot]);
  const int n_d0 = __ldg(&ro_md0_off[row_slot + 1]) - d0_beg;
  const int dd_beg = __ldg(&ro_mdd_off[row_slot]);
  const int n_tot = n_d0 + (__ldg(&ro_mdd_off[row_slot + 1]) - dd_beg);

  double sm = 0.0;
  int se = 0;
  uint32_t used_mask = 0u;
  has_b = false;

#pragma unroll 1
  for (int step = 0; step < 6; ++step) {
    int best_bit = -1;
    int best_e = -2000000;
    double best_m = 0.0;
    bool best_nf = false;

#pragma unroll 1
    for (int bit = 0; bit < n_tot; ++bit) {
      if (used_mask & (1u << bit)) {
        continue;
      }
      int u_in = 0;
      int hd = 0;
      double c_sc = 0.0;
      bool neg = false;
      if (bit < n_d0) {
        const uint8_t entry = __ldg(&ro_md0_pack[d0_beg + bit]);
        const int slot = entry >> 5;
        const int comp = (slot < 3) ? slot : (slot - 3);
        if (comp != c_pos && comp != c_neg) {
          continue;
        }
        u_in = entry & 31;
        c_sc = (slot < 3) ? COLLESS1_SQRT3 : COLLESS1_SQRT15;
        neg = (comp != c_pos);
        hd = neg ? c_pos : c_neg;
      } else {
        const uint16_t entry = __ldg(&ro_mdd_pack[dd_beg + (bit - n_d0)]);
        const int slot = entry >> 5;
        const int blk = (slot - 6) / 6;
        const int p = (slot - 6) - blk * 6;
        const int p_pos = 2 * c_pos;
        const int p_neg = 2 * c_neg + 1;
        if (p != p_pos && p != p_neg) {
          continue;
        }
        u_in = entry & 31;
        c_sc = (blk == 0) ? 1.0 :
               (blk == 1) ? COLLESS1_TWO_INV_SQRT5 :
               (blk == 2) ? COLLESS1_SQRT5 :
                            2.0;
        neg = (p != p_pos);
        hd = 3 + (neg ? c_pos : c_neg);
      }
      const int m_in = __ldg(&ro_phase_idx_1x[u_in][b]);
      if (m_in < 0) {
        continue;
      }
      has_b = true;
      const double hm = neg ? -H_m[hd] : H_m[hd];
      const int he = (int)H_e[hd];
      int t1e = 0, te = 0;
      const double t1m = colless1_scaled_mul(hm, he, fc_smem[m_in], 0, t1e);
      const double tm = colless1_scaled_mul(t1m, t1e, c_sc, 0, te);
      if (!colless1_is_finite(tm)) {
        if (!best_nf) {
          best_nf = true;
          best_bit = bit;
          best_m = tm;
          best_e = 0;
        }
      } else if (!colless1_is_finite_nonzero(tm)) {
        used_mask |= (1u << bit);
      } else if (!best_nf) {
        if (best_bit < 0 || te > best_e || (te == best_e && fabs(tm) > fabs(best_m))) {
          best_bit = bit;
          best_e = te;
          best_m = tm;
        }
      }
    }

    if (best_bit < 0) {
      break;
    }
    used_mask |= (1u << best_bit);
    colless1_scaled_add(sm, se, best_m, best_e);
  }

  s_e = se;
  return sm;
}

// Warp butterfly shuffle and warp barrier helpers.
__device__ __forceinline__ double
fast_shfl_xor_f64(double val, int lane_mask)
{
  return __shfl_xor_sync(0xffffffffu, val, lane_mask);
}

__device__ __forceinline__ void
fast_syncwarp(void)
{
  __syncwarp();
}

__device__ __forceinline__ double
warp_reduce_max_32(double val)
{
  val = fmax(val, fast_shfl_xor_f64(val, 16));
  val = fmax(val, fast_shfl_xor_f64(val, 8));
  val = fmax(val, fast_shfl_xor_f64(val, 4));
  val = fmax(val, fast_shfl_xor_f64(val, 2));
  val = fmax(val, fast_shfl_xor_f64(val, 1));
  return val;
}

__device__ __forceinline__ double
warp_reduce_max_4conf(double val)
{
  // When B == 0, alpha only depends on q_conf = lane >> 3 (4 values across warp).
  val = fmax(val, fast_shfl_xor_f64(val, 16));
  val = fmax(val, fast_shfl_xor_f64(val, 8));
  return val;
}

// Fast 32-bit unsigned 4D index decode (avoids 96-insn __cuda_sm20_div_s64).
__device__ __forceinline__ void
decode_4d_idx(const struct colless_1x3v_geom &geo, uint32_t linc, int &i0, int &i1, int &i2, int &i3)
{
  const uint32_t ia1 = (uint32_t)geo.ia1;
  const uint32_t ia2 = (uint32_t)geo.ia2;
  const uint32_t ia3 = (uint32_t)geo.ia3;
  uint32_t rem = linc;
  const uint32_t q0 = rem / ia1;
  rem -= q0 * ia1;
  const uint32_t q1 = rem / ia2;
  rem -= q1 * ia2;
  const uint32_t q2 = rem / ia3;
  rem -= q2 * ia3;
  i0 = (int)q0 + geo.lo[0];
  i1 = (int)q1 + geo.lo[1];
  i2 = (int)q2 + geo.lo[2];
  i3 = (int)rem + geo.lo[3];
}

__device__ __forceinline__ long
ridx_4d(const long a[5], int i0, int i1, int i2, int i3)
{
  return (a[0] + (long)i0 * a[1]) + ((long)i1 * a[2] + (long)i2 * a[3] + (long)i3 * a[4]);
}

__device__ __forceinline__ long
ridx_3d(const long a[4], int i0, int i1, int i2)
{
  return (a[0] + (long)i0 * a[1]) + ((long)i1 * a[2] + (long)i2 * a[3]);
}

__device__ __forceinline__ long
ridx_1d(const long a[2], int i0)
{
  return a[0] + (long)i0 * a[1];
}

__device__ __forceinline__ bool
field_comp_nonzero(const double *comp)
{
  // Test IEEE-754 non-zero magnitude bits so +/-0.0 are zero while subnormals
  // and NaNs remain nonzero even under --use_fast_math / -ffinite-math-only.
  const uint64_t b0 = (uint64_t)__double_as_longlong(comp[0]);
  const uint64_t b1 = (uint64_t)__double_as_longlong(comp[1]);
  const uint64_t b2 = (uint64_t)__double_as_longlong(comp[2]);
  return (((b0 | b1 | b2) & 0x7fffffffffffffffULL) != 0ULL);
}

// Evaluate 1D conf-space orthonormal Legendre polynomial at GL4 node q in 0..3
// using register constants (zero table loads).
__device__ __forceinline__ double
eval_conf_gl4_mode(int q, double f0, double f1, double f2)
{
  const bool inner = (q == 1 || q == 2);
  const double sgn = (q >= 2) ? 1.0 : -1.0;
  const double p1 = sgn * (inner ? COLLESS1_P1_1 : COLLESS1_P1_0);
  const double p2 = inner ? COLLESS1_P2_1 : COLLESS1_P2_0;
  return colless1_fma(p2, f2, colless1_fma(p1, f1, COLLESS1_C0 * f0));
}

// Exponent-separated 1D conf-space GL4 evaluation into m * 2^e_out (|m| in [1, 2) when
// finite nonzero) without overflowing back to FP64 double when near-DBL_MAX modes sum past
// DBL_MAX. Preserves IEEE nonfinite semantics (NaN/Inf propagates directly).
__device__ __forceinline__ double
eval_conf_gl4_mode_split(int q, double f0, double f1, double f2, int &e_out)
{
  if (!(colless1_is_finite(f0) && colless1_is_finite(f1) && colless1_is_finite(f2))) {
    e_out = 0;
    return eval_conf_gl4_mode(q, f0, f1, f2);
  }
  int emax = -1075;
  if (colless1_is_finite_nonzero(f0)) {
    int e0 = 0;
    (void)colless1_norm_split(f0, e0);
    if (e0 > emax) {
      emax = e0;
    }
  }
  if (colless1_is_finite_nonzero(f1)) {
    int e1 = 0;
    (void)colless1_norm_split(f1, e1);
    if (e1 > emax) {
      emax = e1;
    }
  }
  if (colless1_is_finite_nonzero(f2)) {
    int e2 = 0;
    (void)colless1_norm_split(f2, e2);
    if (e2 > emax) {
      emax = e2;
    }
  }
  if (emax == -1075) {
    e_out = 0;
    return 0.0;
  }
  const double s0 = colless1_ldexp_exact(f0, -emax);
  const double s1 = colless1_ldexp_exact(f1, -emax);
  const double s2 = colless1_ldexp_exact(f2, -emax);
  const double v = eval_conf_gl4_mode(q, s0, s1, s2);
  if (!colless1_is_finite_nonzero(v)) {
    e_out = 0;
    return v;
  }
  int ev = 0;
  const double mv = colless1_norm_split(v, ev);
  e_out = emax + ev;
  return mv;
}

// Exponent-safe 1D conf-space GL4 evaluation: fast path when all 3 modes lie in [-200, +200] or
// any mode is non-finite; cold path evaluates via eval_conf_gl4_mode_split so cancelling extremes
// near DBL_MAX or subnormals never spuriously overflow or underflow.
__device__ __forceinline__ double
eval_conf_gl4_mode_safe(int q, double f0, double f1, double f2)
{
  if ((colless1_in_safe_band(f0) && colless1_in_safe_band(f1) && colless1_in_safe_band(f2)) ||
      !(colless1_is_finite(f0) && colless1_is_finite(f1) && colless1_is_finite(f2))) {
    return eval_conf_gl4_mode(q, f0, f1, f2);
  }
  int e = 0;
  const double m = eval_conf_gl4_mode_split(q, f0, f1, f2, e);
  return colless1_ldexp_exact(m, e);
}

// Load conf-nodal E[3][4] and B[3][4] into em_nodal[24] across lanes 0..23.
// Returns 3-bit mask of non-zero B components (bit 0: Bx, bit 1: By, bit 2: Bz).
__device__ __forceinline__ int
load_conf_em_nodal(
  const struct colless_1x3v_geom &geo, int lane, const double *qmem_d, double *em_nodal
)
{
  int b_mask = 0;
  if (geo.has_B && qmem_d) {
    if (field_comp_nonzero(qmem_d + 9)) {
      b_mask |= 1;
    }
    if (field_comp_nonzero(qmem_d + 12)) {
      b_mask |= 2;
    }
    if (field_comp_nonzero(qmem_d + 15)) {
      b_mask |= 4;
    }
  }
  if (lane < 12) {
    const int comp = lane >> 2;
    const int node = lane & 3;
    double eval = 0.0;
    if (geo.has_E && qmem_d) {
      const double *ef = qmem_d + comp * 3;
      eval = eval_conf_gl4_mode_safe(node, ef[0], ef[1], ef[2]);
    }
    em_nodal[lane] = eval;
  } else if (lane < 24) {
    const int idx_b = lane - 12;
    const int comp = idx_b >> 2;
    const int node = idx_b & 3;
    double bval = 0.0;
    if ((b_mask >> comp) & 1) {
      const double *bf = qmem_d + 9 + comp * 3;
      bval = eval_conf_gl4_mode_safe(node, bf[0], bf[1], bf[2]);
    }
    em_nodal[lane] = bval;
  }
  return b_mask;
}

// Compile-time bit-packed hot lane lookups (zero memory/LSU loads; exact match
// to ro_ab_to_s, ro_a{0,1,2}_mode, ro_mode_{a,u}, ro_ghat_v{0,1} verified by Python).
__device__ __forceinline__ int
ab0_to_s_fast(int b)
{
  return (int)((0x8392830c40ULL >> (b * 5)) & 31u);
}

__device__ __forceinline__ int
ab1_to_s_fast(int b)
{
  return (int)((0x9c9ec51481ULL >> (b * 5)) & 31u);
}

__device__ __forceinline__ int
ab2_to_s_fast(int b)
{
  return (int)((0x8b567u >> (b * 5)) & 31u);
}

__device__ __forceinline__ int
a0_mode_fast(int u)
{
  const uint64_t pack = (u < 10) ? 0x38d30a247103080ULL : 0xae899e75b698592ULL;
  const int sh = (u < 10) ? (u * 6) : ((u - 10) * 6);
  return (int)((pack >> sh) & 63u);
}

__device__ __forceinline__ int
a1_mode_fast(int u)
{
  const uint64_t pack = (u < 10) ? 0x71751140f206141ULL : 0xbeeb6aa6792285fULL;
  const int sh = (u < 10) ? (u * 6) : ((u - 10) * 6);
  return (int)((pack >> sh) & 63u);
}

__device__ __forceinline__ int
a2_mode_fast(int u)
{
  if (u < 7) {
    return (int)((0x258e06554cbULL >> (u * 6)) & 63u);
  }
  return (u == 10) ? 44 : -1;
}

__device__ __forceinline__ int
mode_a_fast(int m)
{
  return (m < 32) ? (int)((0x4108498540811404ULL >> (m * 2)) & 3u) :
                    (int)((0x56144996u >> ((m - 32) * 2)) & 3u);
}

__device__ __forceinline__ int
mode_u_fast(int m)
{
  const int blk = m / 12;
  const int idx = m - blk * 12;
  const uint64_t pack = (blk == 0) ? 0x018a32082310400ULL :
                        (blk == 1) ? 0x42c470a8c522507ULL :
                        (blk == 2) ? 0x2b164541e97346cULL :
                                     0x9ca2a9c1f2744cdULL;
  return (int)((pack >> (idx * 5)) & 31u);
}

__device__ __forceinline__ int
ghat_v0_fast(int u)
{
  const uint64_t pack = (u < 10) ? 0x1ec0a86229001ULL : 0x20e54d322a086ULL;
  const int sh = (u < 10) ? (u * 5) : ((u - 10) * 5);
  return (int)((pack >> sh) & 31u);
}

__device__ __forceinline__ int
ghat_v1_fast(int u)
{
  return (u == 1) ? 7 : ((u == 4) ? 11 : ((u == 5) ? 13 : ((u == 10) ? 17 : -1)));
}

__device__ __forceinline__ double
eval_ghat_row_from_20(int u, const double *vec20, double h1, double h7)
{
  const double c0 = ((COLLESS1_GHAT_C0_ALT_MASK >> u) & 1u) ? COLLESS1_C1 : COLLESS1_MV_01;
  double h7_sum = c0 * vec20[ghat_v0_fast(u)];
  const int v1 = ghat_v1_fast(u);
  if (v1 >= 0) {
    h7_sum = colless1_fma(COLLESS1_C1, vec20[v1], h7_sum);
  }
  return colless1_fma(h7, h7_sum, (COLLESS1_DH_LIN * h1) * vec20[u]);
}

// Compute x-face trace at xi_x = +1 (plus_side == true) or -1 (false) for
// velocity mode u in 0..19. Cold 0.25/4.0 guard (since (C0+C1+C2)/4 < 0.88)
// prevents spurious overflow on cancelling near-DBL_MAX modes or small scale.
__device__ __forceinline__ double
eval_x_trace_mode(int u, const double *f48, bool plus_side, double scale)
{
  const double f0 = COLLESS1_C0 * f48[a0_mode_fast(u)];
  const double f1 = COLLESS1_C1 * f48[a1_mode_fast(u)];
  double sum = plus_side ? (f0 + f1) : (f0 - f1);
  const int m2 = a2_mode_fast(u);
  if (m2 >= 0) {
    sum = colless1_fma(COLLESS1_C2, f48[m2], sum);
  }
  double res = sum * scale;
  if (!colless1_is_finite(res)) {
    const double v0 = f48[a0_mode_fast(u)];
    const double v1 = f48[a1_mode_fast(u)];
    const double v2 = (m2 >= 0) ? f48[m2] : 0.0;
    if (colless1_is_finite(v0) && colless1_is_finite(v1) && colless1_is_finite(v2) &&
        colless1_is_finite(scale)) {
      const double q0 = COLLESS1_C0 * (0.25 * v0);
      const double q1 = COLLESS1_C1 * (0.25 * v1);
      double qsum = plus_side ? (q0 + q1) : (q0 - q1);
      if (m2 >= 0) {
        qsum = colless1_fma(COLLESS1_C2, 0.25 * v2, qsum);
      }
      res = (fabs(scale) < 1.0) ? (qsum * (4.0 * scale)) : ((4.0 * qsum) * scale);
    }
  }
  return res;
}

// -----------------------------------------------------------------------------
// Shared pure-modal 1D 3x3 triple-product E_vol + B_vol engine with strict
// stock-faithful operator separation (Pass E, then per-component Pass B_bc).
//
// Preconditions:
//   - fc_smem[0..47] holds the cell's 48 phase modes (may alias wbuf[0..47]).
//   - qmem_c points to the cell's raw modal EM modes (nullptr-safe).
//   - em_nodal is unused here (kept in signature for caller parity with face ops).
//   - wbuf has >= 200 doubles; wbuf[0..47] is never overwritten so fc_smem stays
//     intact without copying.
//   - jvx/y/z and jvx/y/z_inv hold precomputed velocity Jacobians & reciprocals.
// Effects:
//   - Uses wbuf[48..89] (hot) or wbuf[48..171] (cold) and adds exact E_vol + B_vol
//     into rhs_cell[0..47].
//   - Hot path (all active inputs in [-120, +120]): 1 warp pass across lanes 0..18
//     with 0 shuffles; separates Pass E from per-component Pass B_bc and uses
//     non-contracted IEEE mul/add in B_bc velocity sums so cancelling h1=h2 or
//     h7=h8 pairs cancel cleanly before applying M(B_bc) or mixing across operators.
//   - Cold path (any out-of-band/nonfinite active input): exact per-mode exponent-
//     separated Pass E and per-component Pass B_bc using greedy descending-(exp,|m|)
//     velocity summation and descending-exponent 3-way conf/component sums so wide-
//     span E, B, h, and f never flush small modes or overflow before cancellation.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void
add_conf_nodal_eb_vol_fast(
  const struct colless_1x3v_geom &geo, int lane, bool has_B_nz, const double *em_nodal,
  const double *qmem_c, const double *hamil_d, double jvx, double jvy, double jvz, double jvx_inv,
  double jvy_inv, double jvz_inv, const double *fc_smem, double *wbuf, double *rhs_cell
)
{
  (void)em_nodal;
  if (!qmem_c) {
    return;
  }

  // Exact bit-level nonzero component mask on B (bc=0:Bx, 1:By, 2:Bz); NaN/Inf count as nonzero.
  unsigned b_nz_lane = 0u;
  if (has_B_nz && lane < 9) {
    const double qv = qmem_c[9 + lane];
    const unsigned hi = ((unsigned)__double2hiint(qv)) & 0x7fffffffu;
    const unsigned lo = (unsigned)__double2loint(qv);
    b_nz_lane = ((hi | lo) != 0u) ? 1u : 0u;
  }
  const unsigned b_ballot = __ballot_sync(0xffffffffu, b_nz_lane != 0u);
  const unsigned b_mask = (((b_ballot & 0x007u) != 0u) ? 1u : 0u) |
                          (((b_ballot & 0x038u) != 0u) ? 2u : 0u) |
                          (((b_ballot & 0x1c0u) != 0u) ? 4u : 0u);
  if (!geo.has_E && b_mask == 0u) {
    return;
  }

  // Check whether all active inputs lie in the [-120, +120] safe band.
  bool in_vol_band = colless1_in_vol_band(fc_smem[lane]);
  if (lane < 16) {
    in_vol_band = in_vol_band && colless1_in_vol_band(fc_smem[lane + 32]);
  }
  if (geo.has_E && lane < 9) {
    in_vol_band = in_vol_band && colless1_in_vol_band(qmem_c[lane]);
  }
  if (b_mask != 0u) {
    if (lane >= 9 && lane < 18) {
      in_vol_band = in_vol_band && colless1_in_vol_band(qmem_c[lane]);
    } else if (lane >= 18 && lane < 21) {
      const int d = lane - 18;
      if ((b_mask & ~(1u << d)) != 0u) {
        in_vol_band = in_vol_band && colless1_in_vol_band(hamil_d[1 + d]);
      }
    } else if (lane >= 21 && lane < 24) {
      const int d = lane - 21;
      if ((b_mask & ~(1u << d)) != 0u) {
        in_vol_band = in_vol_band && colless1_in_vol_band(hamil_d[7 + d]);
      }
    }
  }
  if (lane < 3) {
    const double rdx_d = (lane == 0) ? geo.rdx[1] : ((lane == 1) ? geo.rdx[2] : geo.rdx[3]);
    const double j_d = (lane == 0) ? jvx : ((lane == 1) ? jvy : jvz);
    in_vol_band = in_vol_band && colless1_in_vol_band_nz(rdx_d) && (j_d > 0.0) &&
                  colless1_in_vol_band_nz(j_d);
  }

  if (__all_sync(0xffffffffu, in_vol_band)) {
    // Hot path: all active inputs lie in [-120, +120].
    // Step 1: Precompute symmetric 3x3 modal matrices C_E[0..2] (wbuf[48..65]),
    // C_B[0..2] (wbuf[66..83]), and H[0..5] (wbuf[84..89]) uniformly on lane 0
    // (keeps geo.rdx / jv expressions in uniform registers without hoisting per-lane
    // R-registers across the fused iz loop). wbuf[0..47] stays untouched for fc_smem.
    if (lane == 0) {
      if (geo.has_E) {
#pragma unroll 1
        for (int c = 0; c < 3; ++c) {
          const double rdx_c = (c == 0) ? geo.rdx[1] : ((c == 1) ? geo.rdx[2] : geo.rdx[3]);
          const double jv = (c == 0) ? jvx : ((c == 1) ? jvy : jvz);
          const double jv_inv = (c == 0) ? jvx_inv : ((c == 1) ? jvy_inv : jvz_inv);
          const double sc = (jv == 1.0) ? rdx_c : (rdx_c * jv_inv);
          const double g0 = sc * qmem_c[c * 3];
          const double g1 = sc * qmem_c[c * 3 + 1];
          const double g2 = sc * qmem_c[c * 3 + 2];
          const double c0g0 = COLLESS1_C0 * g0;
          wbuf[48 + c * 6 + 0] = c0g0;
          wbuf[48 + c * 6 + 1] = COLLESS1_C0 * g1;
          wbuf[48 + c * 6 + 2] = COLLESS1_C0 * g2;
          wbuf[48 + c * 6 + 3] = colless1_add_rn(c0g0, colless1_mul_rn(COLLESS1_M1D_C1, g2));
          wbuf[48 + c * 6 + 4] = COLLESS1_M1D_C1 * g1;
          wbuf[48 + c * 6 + 5] = colless1_add_rn(c0g0, colless1_mul_rn(COLLESS1_M1D_C2, g2));
        }
      }
      if (b_mask != 0u) {
#pragma unroll 1
        for (int bc = 0; bc < 3; ++bc) {
          if (b_mask & (1u << bc)) {
            const double ra = (bc == 0) ? geo.rdx[2] : geo.rdx[1];
            const double rb = (bc == 2) ? geo.rdx[2] : geo.rdx[3];
            const double jv = (bc == 0) ? jvx : ((bc == 1) ? jvy : jvz);
            const double sc = (ra * rb) * jv;
            const double g0 = sc * qmem_c[9 + bc * 3];
            const double g1 = sc * qmem_c[10 + bc * 3];
            const double g2 = sc * qmem_c[11 + bc * 3];
            const double c0g0 = COLLESS1_C0 * g0;
            wbuf[66 + bc * 6 + 0] = c0g0;
            wbuf[66 + bc * 6 + 1] = COLLESS1_C0 * g1;
            wbuf[66 + bc * 6 + 2] = COLLESS1_C0 * g2;
            wbuf[66 + bc * 6 + 3] = colless1_add_rn(c0g0, colless1_mul_rn(COLLESS1_M1D_C1, g2));
            wbuf[66 + bc * 6 + 4] = COLLESS1_M1D_C1 * g1;
            wbuf[66 + bc * 6 + 5] = colless1_add_rn(c0g0, colless1_mul_rn(COLLESS1_M1D_C2, g2));
          }
          const bool h_act = ((b_mask & ~(1u << bc)) != 0u);
          wbuf[84 + bc] = h_act ? colless1_mul_rn(hamil_d[1 + bc], COLLESS1_DH_LIN) : 0.0;
          wbuf[87 + bc] = h_act ? colless1_mul_rn(hamil_d[7 + bc], COLLESS1_DH_QUAD) : 0.0;
        }
      }
    }
    fast_syncwarp();

    // Step 2: Single warp pass across all 19 nonzero velocity rows (lanes 0..18, 0 shuffles).
    if (lane < 19) {
      const int up = __ldg(&ro_eb_order[lane]);
      const int m_out2 = __ldg(&ro_phase_idx_1x[up][2]);

      // Pass E: pure modal C_E[comp] @ f[u_in][0..2].
      if (geo.has_E) {
        const int d0_beg = __ldg(&ro_md0_off[lane]);
        const int d0_end = __ldg(&ro_md0_off[lane + 1]);
        double re0 = 0.0, re1 = 0.0, re2 = 0.0;
#pragma unroll 1
        for (int t = d0_beg; t < d0_end; ++t) {
          const uint8_t entry = __ldg(&ro_md0_pack[t]);
          const int u_in = entry & 31;
          const int slot = entry >> 5;
          const int comp = (slot < 3) ? slot : (slot - 3);
          const double c_sc = (slot < 3) ? COLLESS1_SQRT3 : COLLESS1_SQRT15;
          const int m0 = __ldg(&ro_phase_idx_1x[u_in][0]);
          const int m1 = __ldg(&ro_phase_idx_1x[u_in][1]);
          const int m2 = __ldg(&ro_phase_idx_1x[u_in][2]);
          const double f0 = colless1_mul_rn(c_sc, fc_smem[m0]);
          const double f1 = colless1_mul_rn(c_sc, fc_smem[m1]);
          const double f2 = (m2 >= 0) ? colless1_mul_rn(c_sc, fc_smem[m2]) : 0.0;
          const double *ce = wbuf + 48 + comp * 6;
          const double t0 = colless1_add_rn(
            colless1_add_rn(colless1_mul_rn(ce[0], f0), colless1_mul_rn(ce[1], f1)),
            colless1_mul_rn(ce[2], f2)
          );
          const double t1 = colless1_add_rn(
            colless1_add_rn(colless1_mul_rn(ce[1], f0), colless1_mul_rn(ce[3], f1)),
            colless1_mul_rn(ce[4], f2)
          );
          re0 = colless1_add_rn(re0, t0);
          re1 = colless1_add_rn(re1, t1);
          if (m_out2 >= 0) {
            const double t2 = colless1_add_rn(
              colless1_add_rn(colless1_mul_rn(ce[2], f0), colless1_mul_rn(ce[4], f1)),
              colless1_mul_rn(ce[5], f2)
            );
            re2 = colless1_add_rn(re2, t2);
          }
        }
        rhs_cell[__ldg(&ro_phase_idx_1x[up][0])] += re0;
        rhs_cell[__ldg(&ro_phase_idx_1x[up][1])] += re1;
        if (m_out2 >= 0) {
          rhs_cell[m_out2] += re2;
        }
      }

      // Pass B: per-component velocity sums (dd blk0, dd blk1..3, then d0) then C_B[bc] @ s.
      if (b_mask != 0u) {
        double rb0 = 0.0, rb1 = 0.0, rb2 = 0.0;
#pragma unroll 1
        for (int bc = 0; bc < 3; ++bc) {
          if (!(b_mask & (1u << bc))) {
            continue;
          }
          const int c_pos = (bc == 2) ? 0 : (bc + 1);
          const int c_neg = (bc == 0) ? 2 : (bc - 1);
          double sdd0_0 = 0.0, sdd0_1 = 0.0, sdd0_2 = 0.0;
          double sdd1_0 = 0.0, sdd1_1 = 0.0, sdd1_2 = 0.0;
          {
            const int p_pos = 2 * c_pos;
            const int p_neg = 2 * c_neg + 1;
            const int dd_beg = __ldg(&ro_mdd_off[lane]);
            const int dd_end = __ldg(&ro_mdd_off[lane + 1]);
#pragma unroll 1
            for (int t = dd_beg; t < dd_end; ++t) {
              const uint16_t entry = __ldg(&ro_mdd_pack[t]);
              const int slot = entry >> 5;
              const int blk = (slot - 6) / 6;
              const int p = (slot - 6) - blk * 6;
              if (p != p_pos && p != p_neg) {
                continue;
              }
              const int u_in = entry & 31;
              const double c_sc = (blk == 0) ? 1.0 :
                                  (blk == 1) ? COLLESS1_TWO_INV_SQRT5 :
                                  (blk == 2) ? COLLESS1_SQRT5 :
                                               2.0;
              const double h_val = (p == p_pos) ? wbuf[87 + c_neg] : -wbuf[87 + c_pos];
              const double w = colless1_mul_rn(c_sc, h_val);
              const int m0 = __ldg(&ro_phase_idx_1x[u_in][0]);
              const int m1 = __ldg(&ro_phase_idx_1x[u_in][1]);
              const int m2 = __ldg(&ro_phase_idx_1x[u_in][2]);
              if (blk == 0) {
                sdd0_0 = colless1_add_rn(sdd0_0, colless1_mul_rn(w, fc_smem[m0]));
                sdd0_1 = colless1_add_rn(sdd0_1, colless1_mul_rn(w, fc_smem[m1]));
                if (m2 >= 0) {
                  sdd0_2 = colless1_add_rn(sdd0_2, colless1_mul_rn(w, fc_smem[m2]));
                }
              } else {
                sdd1_0 = colless1_add_rn(sdd1_0, colless1_mul_rn(w, fc_smem[m0]));
                sdd1_1 = colless1_add_rn(sdd1_1, colless1_mul_rn(w, fc_smem[m1]));
                if (m2 >= 0) {
                  sdd1_2 = colless1_add_rn(sdd1_2, colless1_mul_rn(w, fc_smem[m2]));
                }
              }
            }
          }
          const double sdd_0 = colless1_add_rn(sdd0_0, sdd1_0);
          const double sdd_1 = colless1_add_rn(sdd0_1, sdd1_1);
          const double sdd_2 = colless1_add_rn(sdd0_2, sdd1_2);
          double sd0_0 = 0.0, sd0_1 = 0.0, sd0_2 = 0.0;
          {
            const int d0_beg = __ldg(&ro_md0_off[lane]);
            const int d0_end = __ldg(&ro_md0_off[lane + 1]);
#pragma unroll 1
            for (int t = d0_beg; t < d0_end; ++t) {
              const uint8_t entry = __ldg(&ro_md0_pack[t]);
              const int slot = entry >> 5;
              const int comp = (slot < 3) ? slot : (slot - 3);
              if (comp != c_pos && comp != c_neg) {
                continue;
              }
              const int u_in = entry & 31;
              const double c_sc = (slot < 3) ? COLLESS1_SQRT3 : COLLESS1_SQRT15;
              const double h_val = (comp == c_pos) ? wbuf[84 + c_neg] : -wbuf[84 + c_pos];
              const double w = colless1_mul_rn(c_sc, h_val);
              const int m0 = __ldg(&ro_phase_idx_1x[u_in][0]);
              const int m1 = __ldg(&ro_phase_idx_1x[u_in][1]);
              const int m2 = __ldg(&ro_phase_idx_1x[u_in][2]);
              sd0_0 = colless1_add_rn(sd0_0, colless1_mul_rn(w, fc_smem[m0]));
              sd0_1 = colless1_add_rn(sd0_1, colless1_mul_rn(w, fc_smem[m1]));
              if (m2 >= 0) {
                sd0_2 = colless1_add_rn(sd0_2, colless1_mul_rn(w, fc_smem[m2]));
              }
            }
          }
          const double s0 = colless1_add_rn(sd0_0, sdd_0);
          const double s1 = colless1_add_rn(sd0_1, sdd_1);
          const double s2 = colless1_add_rn(sd0_2, sdd_2);
          const double *cb = wbuf + 66 + bc * 6;
          const double b0 = colless1_add_rn(
            colless1_add_rn(colless1_mul_rn(cb[0], s0), colless1_mul_rn(cb[1], s1)),
            colless1_mul_rn(cb[2], s2)
          );
          const double b1 = colless1_add_rn(
            colless1_add_rn(colless1_mul_rn(cb[1], s0), colless1_mul_rn(cb[3], s1)),
            colless1_mul_rn(cb[4], s2)
          );
          rb0 = colless1_add_rn(rb0, b0);
          rb1 = colless1_add_rn(rb1, b1);
          if (m_out2 >= 0) {
            const double b2 = colless1_add_rn(
              colless1_add_rn(colless1_mul_rn(cb[2], s0), colless1_mul_rn(cb[4], s1)),
              colless1_mul_rn(cb[5], s2)
            );
            rb2 = colless1_add_rn(rb2, b2);
          }
        }
        rhs_cell[__ldg(&ro_phase_idx_1x[up][0])] += rb0;
        rhs_cell[__ldg(&ro_phase_idx_1x[up][1])] += rb1;
        if (m_out2 >= 0) {
          rhs_cell[m_out2] += rb2;
        }
      }
    }
    fast_syncwarp();
    return;
  }

  // Cold path: exponent-separated pure-modal 3x3 triple-product contraction with
  // strictly separated Pass E and Pass B phases (disjoint register live ranges,
  // wbuf[0..47] untouched so fc_smem[0..47] stays intact without copying).
  if (geo.has_E) {
    if (lane == 0) {
#pragma unroll 1
      for (int c = 0; c < 3; ++c) {
        const double rdx_c = (c == 0) ? geo.rdx[1] : ((c == 1) ? geo.rdx[2] : geo.rdx[3]);
        const double jv = (c == 0) ? jvx : ((c == 1) ? jvy : jvz);
        int eg0 = 0, eg1 = 0, eg2 = 0;
        const double g0 = colless1_scaled_dh_term(rdx_c, jv, qmem_c[c * 3], eg0);
        const double g1 = colless1_scaled_dh_term(rdx_c, jv, qmem_c[c * 3 + 1], eg1);
        const double g2 = colless1_scaled_dh_term(rdx_c, jv, qmem_c[c * 3 + 2], eg2);
        int e00 = 0, e01 = 0, e02 = 0, e12 = 0, ec1g2 = 0, ec2g2 = 0;
        const double m00 = colless1_scaled_mul(g0, eg0, COLLESS1_C0, 0, e00);
        const double m01 = colless1_scaled_mul(g1, eg1, COLLESS1_C0, 0, e01);
        const double m02 = colless1_scaled_mul(g2, eg2, COLLESS1_C0, 0, e02);
        const double m12 = colless1_scaled_mul(g1, eg1, COLLESS1_M1D_C1, 0, e12);
        const double c1g2 = colless1_scaled_mul(g2, eg2, COLLESS1_M1D_C1, 0, ec1g2);
        const double c2g2 = colless1_scaled_mul(g2, eg2, COLLESS1_M1D_C2, 0, ec2g2);
        double m11 = m00;
        int e11 = e00;
        colless1_scaled_add(m11, e11, c1g2, ec1g2);
        double m22 = m00;
        int e22 = e00;
        colless1_scaled_add(m22, e22, c2g2, ec2g2);
        wbuf[48 + c * 6 + 0] = m00;
        wbuf[48 + c * 6 + 1] = m01;
        wbuf[48 + c * 6 + 2] = m02;
        wbuf[48 + c * 6 + 3] = m11;
        wbuf[48 + c * 6 + 4] = m12;
        wbuf[48 + c * 6 + 5] = m22;
        wbuf[66 + c * 6 + 0] = (double)e00;
        wbuf[66 + c * 6 + 1] = (double)e01;
        wbuf[66 + c * 6 + 2] = (double)e02;
        wbuf[66 + c * 6 + 3] = (double)e11;
        wbuf[66 + c * 6 + 4] = (double)e12;
        wbuf[66 + c * 6 + 5] = (double)e22;
      }
    }
    fast_syncwarp();

    if (lane < 19) {
      const int up = __ldg(&ro_eb_order[lane]);
      const int d0_beg = __ldg(&ro_md0_off[lane]);
      const int d0_end = __ldg(&ro_md0_off[lane + 1]);
#pragma unroll 1
      for (int a = 0; a < 3; ++a) {
        const int m_out = __ldg(&ro_phase_idx_1x[up][a]);
        if (m_out < 0) {
          continue;
        }
        double em0 = 0.0, em1 = 0.0, em2 = 0.0;
        int ee0 = 0, ee1 = 0, ee2 = 0;
#pragma unroll 1
        for (int t = d0_beg; t < d0_end; ++t) {
          const uint8_t entry = __ldg(&ro_md0_pack[t]);
          const int u_in = entry & 31;
          const int slot = entry >> 5;
          const int comp = (slot < 3) ? slot : (slot - 3);
          const double c_sc = (slot < 3) ? COLLESS1_SQRT3 : COLLESS1_SQRT15;
          double bm0 = 0.0, bm1 = 0.0, bm2 = 0.0;
          int be0 = 0, be1 = 0, be2 = 0;
#pragma unroll 1
          for (int b = 0; b < 3; ++b) {
            const int m_in = __ldg(&ro_phase_idx_1x[u_in][b]);
            if (m_in < 0) {
              continue;
            }
            const int lo = (a < b) ? a : b;
            const int hi = (a < b) ? b : a;
            const int sym = (lo == 0) ? hi : ((lo == 1) ? (2 + hi) : 5);
            const double mm = wbuf[48 + comp * 6 + sym];
            const int me = (int)wbuf[66 + comp * 6 + sym];
            int t1e = 0, t2e = 0;
            const double t1m = colless1_scaled_mul(mm, me, fc_smem[m_in], 0, t1e);
            const double t2m = colless1_scaled_mul(t1m, t1e, c_sc, 0, t2e);
            if (b == 0) {
              bm0 = t2m;
              be0 = t2e;
            } else if (b == 1) {
              bm1 = t2m;
              be1 = t2e;
            } else {
              bm2 = t2m;
              be2 = t2e;
            }
          }
          int te = 0;
          const double tm = colless1_scaled_add3(bm0, be0, bm1, be1, bm2, be2, te);
          const int idx_t = t - d0_beg;
          if (idx_t == 0) {
            em0 = tm;
            ee0 = te;
          } else if (idx_t == 1) {
            em1 = tm;
            ee1 = te;
          } else {
            em2 = tm;
            ee2 = te;
          }
        }
        int ee_tot = 0;
        const double em_tot = colless1_scaled_add3(em0, ee0, em1, ee1, em2, ee2, ee_tot);
        rhs_cell[m_out] += colless1_ldexp_exact(em_tot, ee_tot);
      }
    }
    fast_syncwarp();
  }

  if (b_mask != 0u) {
    // Reuse wbuf[48..83] for MB_m/e and wbuf[84..95] for H_m/e; stage bc=0,1 per-lane
    // accumulators in wbuf[96..171] so peak live registers stay minimal on sm_90.
    if (lane == 0) {
#pragma unroll 1
      for (int bc = 0; bc < 3; ++bc) {
        if (b_mask & (1u << bc)) {
          const double ra = (bc == 0) ? geo.rdx[2] : geo.rdx[1];
          const double rb = (bc == 2) ? geo.rdx[2] : geo.rdx[3];
          const double jv = (bc == 0) ? jvx : ((bc == 1) ? jvy : jvz);
          int eg0 = 0, eg1 = 0, eg2 = 0;
          const double g0 = colless1_safe_bvol_prefac(ra, rb, jv, qmem_c[9 + bc * 3], eg0);
          const double g1 = colless1_safe_bvol_prefac(ra, rb, jv, qmem_c[10 + bc * 3], eg1);
          const double g2 = colless1_safe_bvol_prefac(ra, rb, jv, qmem_c[11 + bc * 3], eg2);
          int e00 = 0, e01 = 0, e02 = 0, e12 = 0, ec1g2 = 0, ec2g2 = 0;
          const double m00 = colless1_scaled_mul(g0, eg0, COLLESS1_C0, 0, e00);
          const double m01 = colless1_scaled_mul(g1, eg1, COLLESS1_C0, 0, e01);
          const double m02 = colless1_scaled_mul(g2, eg2, COLLESS1_C0, 0, e02);
          const double m12 = colless1_scaled_mul(g1, eg1, COLLESS1_M1D_C1, 0, e12);
          const double c1g2 = colless1_scaled_mul(g2, eg2, COLLESS1_M1D_C1, 0, ec1g2);
          const double c2g2 = colless1_scaled_mul(g2, eg2, COLLESS1_M1D_C2, 0, ec2g2);
          double m11 = m00;
          int e11 = e00;
          colless1_scaled_add(m11, e11, c1g2, ec1g2);
          double m22 = m00;
          int e22 = e00;
          colless1_scaled_add(m22, e22, c2g2, ec2g2);
          wbuf[48 + bc * 6 + 0] = m00;
          wbuf[48 + bc * 6 + 1] = m01;
          wbuf[48 + bc * 6 + 2] = m02;
          wbuf[48 + bc * 6 + 3] = m11;
          wbuf[48 + bc * 6 + 4] = m12;
          wbuf[48 + bc * 6 + 5] = m22;
          wbuf[66 + bc * 6 + 0] = (double)e00;
          wbuf[66 + bc * 6 + 1] = (double)e01;
          wbuf[66 + bc * 6 + 2] = (double)e02;
          wbuf[66 + bc * 6 + 3] = (double)e11;
          wbuf[66 + bc * 6 + 4] = (double)e12;
          wbuf[66 + bc * 6 + 5] = (double)e22;
        }
        const bool h_act = ((b_mask & ~(1u << bc)) != 0u);
        int eh_l = 0, eh_q = 0;
        wbuf[84 + bc] =
          h_act ? colless1_scaled_bvol_term(hamil_d[1 + bc], 1.0, 0, COLLESS1_DH_LIN, eh_l) : 0.0;
        wbuf[90 + bc] = (double)eh_l;
        wbuf[87 + bc] =
          h_act ? colless1_scaled_bvol_term(hamil_d[7 + bc], 1.0, 0, COLLESS1_DH_QUAD, eh_q) : 0.0;
        wbuf[93 + bc] = (double)eh_q;
      }
    }
    fast_syncwarp();

    if (lane < 19) {
      const int up = __ldg(&ro_eb_order[lane]);
#pragma unroll 1
      for (int a = 0; a < 3; ++a) {
        const int m_out = __ldg(&ro_phase_idx_1x[up][a]);
        if (m_out < 0) {
          continue;
        }
        wbuf[96 + lane] = 0.0;
        wbuf[115 + lane] = 0.0;
        wbuf[134 + lane] = 0.0;
        wbuf[153 + lane] = 0.0;
        double cm2 = 0.0;
        int ce2 = 0;
#pragma unroll 1
        for (int bc = 0; bc < 3; ++bc) {
          if (!(b_mask & (1u << bc))) {
            continue;
          }
          double pm0 = 0.0, pm1 = 0.0, pm2 = 0.0;
          int pe0 = 0, pe1 = 0, pe2 = 0;
#pragma unroll 1
          for (int b = 0; b < 3; ++b) {
            int se = 0;
            bool has_b = false;
            const double sm =
              colless1_cold_bvol_vel_sum(lane, bc, b, fc_smem, wbuf + 84, wbuf + 90, se, has_b);
            if (!has_b) {
              continue;
            }
            const int lo = (a < b) ? a : b;
            const int hi = (a < b) ? b : a;
            const int sym = (lo == 0) ? hi : ((lo == 1) ? (2 + hi) : 5);
            const double mm = wbuf[48 + bc * 6 + sym];
            const int me = (int)wbuf[66 + bc * 6 + sym];
            int pe = 0;
            const double pm = colless1_scaled_mul(mm, me, sm, se, pe);
            if (b == 0) {
              pm0 = pm;
              pe0 = pe;
            } else if (b == 1) {
              pm1 = pm;
              pe1 = pe;
            } else {
              pm2 = pm;
              pe2 = pe;
            }
          }
          int ce = 0;
          const double cm = colless1_scaled_add3(pm0, pe0, pm1, pe1, pm2, pe2, ce);
          if (bc == 0) {
            wbuf[96 + lane] = cm;
            wbuf[115 + lane] = (double)ce;
          } else if (bc == 1) {
            wbuf[134 + lane] = cm;
            wbuf[153 + lane] = (double)ce;
          } else {
            cm2 = cm;
            ce2 = ce;
          }
        }
        int be_tot = 0;
        const double bm_tot = colless1_scaled_add3(
          wbuf[96 + lane], (int)wbuf[115 + lane], wbuf[134 + lane], (int)wbuf[153 + lane], cm2, ce2,
          be_tot
        );
        rhs_cell[m_out] += colless1_ldexp_exact(bm_tot, be_tot);
      }
    }
    fast_syncwarp();
  }
}

// -----------------------------------------------------------------------------
// Shared register-resident 1D-1D-1D orthonormal HO Lax velocity face engine.
//
// Preconditions:
//   - wbuf[0..19]   = sl[0..19] (+1 orthonormal face trace of left cell).
//   - wbuf[20..39]  = sr[0..19] (-1 orthonormal face trace of right cell).
//   - wbuf[128]     = 0.5 * jac_face.
//   - wbuf[129..134]= dh0_first, dh1_first_out, dh1_first_in, dh0_second, dh1_second_out, dh1_second_in.
// Effects:
//   - Uses wbuf[60..61] for the cold-path rescale flag and normalized half_jac,
//     and wbuf[64..127] as temporary fl_cb[4][8] / fr_cb[4][8].
//   - When compute_flux is true and any face trace or half_jac lies outside
//     [-200, +200], rescales wbuf[0..39] in place (per transverse velocity mode b
//     on !has_B_dir, globally on has_B_dir) and stages output exponents in
//     wbuf[40..47] until final projection.
//   - Writes the 20 orthonormal surface flux modes into wbuf[40..59] (if
//     compute_flux is true) and returns exact alpha_max in all lanes.
//   - Zero V2d/Vw2d_T loads, zero F_nodal/t SMEM buffers, zero LDC[R] reads.
// -----------------------------------------------------------------------------
__device__ __forceinline__ double
eval_ho_lax_face_ortho(
  int vdir, int lane, bool has_B_dir, bool compute_flux, const double *em_nodal, double *wbuf
)
{
  const int b_off_first = 12 + ((vdir == 2) ? 4 : 8);
  const int b_off_second = 12 + ((vdir == 0) ? 4 : 0);
  const int e_off = vdir * 4;

  if (lane == 0) {
    wbuf[60] = 0.0;
    wbuf[61] = wbuf[128];
  }
  if (compute_flux) {
    bool in_band = (lane == 0) ? colless1_in_safe_band(wbuf[128]) : true;
    if (lane < 20) {
      in_band = in_band && colless1_in_safe_band(wbuf[lane]) &&
                colless1_in_safe_band(wbuf[20 + lane]);
    }
    if (!__all_sync(0xffffffffu, in_band)) {
      int hj_exp = 0;
      if (lane == 0) {
        double hj = wbuf[128];
        if (!colless1_in_safe_band(hj) && colless1_is_finite_nonzero(hj)) {
          hj = colless1_norm_split(hj, hj_exp);
        }
        wbuf[61] = hj;
      }
      hj_exp = __shfl_sync(0xffffffffu, hj_exp, 0);

      // Partition the 20 surface modes across 8 transverse velocity groups b = lane >> 2
      // (ql = lane & 3 in 0..2 owns a = 0..2; ql = 3 is neutral). Pure-E faces keep per-b
      // exponents independent; E+B faces reduce across all 8 groups because V2d mixes them.
      const int b = lane >> 2;
      const int ql = lane & 3;
      const int s_own = (ql == 0) ? ab0_to_s_fast(b) :
                        (ql == 1) ? ab1_to_s_fast(b) :
                                    ((ql == 2 && b < 4) ? ab2_to_s_fast(b) : -1);
      int emax_b = -1075;
      if (s_own >= 0) {
#pragma unroll 1
        for (int s = 0; s < 2; ++s) {
          const double v = wbuf[s * 20 + s_own];
          const unsigned hi = ((unsigned)__double2hiint(v)) & 0x7fffffffu;
          const unsigned lo = (unsigned)__double2loint(v);
          const unsigned eb = hi & 0x7ff00000u;
          if (eb == 0x7ff00000u) {
            emax_b = 4096;
          } else if ((hi | lo) != 0u) {
            const int e = (int)(eb >> 20) - 1023;
            if (e > emax_b) {
              emax_b = e;
            }
          }
        }
      }
      int t = __shfl_xor_sync(0xffffffffu, emax_b, 2);
      if (t > emax_b) {
        emax_b = t;
      }
      t = __shfl_xor_sync(0xffffffffu, emax_b, 1);
      if (t > emax_b) {
        emax_b = t;
      }
      if (has_B_dir) {
        t = __shfl_xor_sync(0xffffffffu, emax_b, 16);
        if (t > emax_b) {
          emax_b = t;
        }
        t = __shfl_xor_sync(0xffffffffu, emax_b, 8);
        if (t > emax_b) {
          emax_b = t;
        }
        t = __shfl_xor_sync(0xffffffffu, emax_b, 4);
        if (t > emax_b) {
          emax_b = t;
        }
      }
      int f_exp_b = 0;
      if (emax_b != 4096) {
        if (emax_b > 200) {
          f_exp_b = emax_b - 200;
        } else if (emax_b > -1075 && emax_b < -200) {
          f_exp_b = emax_b + 200;
        }
      }
      if (f_exp_b != 0 && s_own >= 0) {
        // |f_exp_b| <= 823, so 2^(-f_exp_b) is always an exact normal power of two.
        const double sc_dn = __hiloint2double((1023 - f_exp_b) << 20, 0);
        wbuf[s_own] *= sc_dn;
        wbuf[20 + s_own] *= sc_dn;
      }
      const int tot_b = f_exp_b + hj_exp;
      if (ql == 0) {
        wbuf[40 + b] = (double)tot_b;
      }
      if (__any_sync(0xffffffffu, tot_b != 0) && lane == 0) {
        wbuf[60] = 1.0;
      }
      fast_syncwarp();
    }
  }

  // Stage 1b: Contract conf basis a=0..2 -> q_conf=0..3 across all 32 lanes
  // (1 lane per (b, q_conf)), storing fl_cb in wbuf[64..95] and fr_cb in wbuf[96..127].
  {
    const int b = lane >> 2;
    const int q_conf = lane & 3;
    const int s0 = ab0_to_s_fast(b);
    const int s1 = ab1_to_s_fast(b);
    const bool qc_inner = (q_conf == 1 || q_conf == 2);
    const double qc_sgn = (q_conf >= 2) ? 1.0 : -1.0;
    const double p1_c = qc_sgn * (qc_inner ? COLLESS1_P1_1 : COLLESS1_P1_0);
    double fl_cb = colless1_fma(p1_c, wbuf[s1], COLLESS1_C0 * wbuf[s0]);
    double fr_cb = colless1_fma(p1_c, wbuf[20 + s1], COLLESS1_C0 * wbuf[20 + s0]);
    if (b < 4) {
      const int s2 = ab2_to_s_fast(b);
      const double p2_c = qc_inner ? COLLESS1_P2_1 : COLLESS1_P2_0;
      fl_cb = colless1_fma(p2_c, wbuf[s2], fl_cb);
      fr_cb = colless1_fma(p2_c, wbuf[20 + s2], fr_cb);
    }
    wbuf[64 + (q_conf << 3) + b] = fl_cb;
    wbuf[96 + (q_conf << 3) + b] = fr_cb;
  }
  fast_syncwarp();

  const int q_conf = lane >> 3;
  const int my_b = lane & 7;
  const double half_jac = wbuf[61];
  double alpha_max = 0.0;
  double my_val = 0.0;

  if (!has_B_dir) {
    // Exact B_transverse == 0 algebraic identity:
    // alpha depends only on q_conf (independent of transverse velocity nodes),
    // and Vw2d_T * V2d == I_8x8 identically for 4-pt GL on p=2 serendipity.
    // Eliminates both 8->16 and 16->8 transverse velocity transforms completely!
    const double a = em_nodal[e_off + q_conf];
    const double aa = fabs(a);
    alpha_max = warp_reduce_max_4conf(aa);
    if (compute_flux) {
      const double fl_v = wbuf[64 + (q_conf << 3) + my_b];
      const double fr_v = wbuf[96 + (q_conf << 3) + my_b];
      my_val = half_jac * colless1_fma(a, fr_v + fl_v, -aa * (fr_v - fl_v));
    }
  } else {
    // Full 6-component E+B path: 32 lanes cover all 64 nodes via symmetric pairs
    // (j0_lo, j0_hi) at (q_conf = lane>>3, j0_half = (lane>>2)&1, j1 = lane&3).
    const int j0_half = (lane >> 2) & 1;
    const int j1 = lane & 3;
    const bool j1_inner = (j1 == 1 || j1 == 2);
    const double j1_sgn = (j1 >= 2) ? 1.0 : -1.0;

    double fl_lo, fl_hi, fr_lo, fr_hi;
    {
      const double p1_0 = j0_half ? COLLESS1_P1_1 : COLLESS1_P1_0;
      const double p2_0 = j0_half ? COLLESS1_P2_1 : COLLESS1_P2_0;
      const double p1_1 = j1_sgn * (j1_inner ? COLLESS1_P1_1 : COLLESS1_P1_0);
      const double p2_1 = j1_inner ? COLLESS1_P2_1 : COLLESS1_P2_0;

      const double *fl_row = wbuf + 64 + (q_conf << 3);
      {
        const double r0 =
          colless1_fma(p1_1, fl_row[2], colless1_fma(p2_1, fl_row[5], COLLESS1_C0 * fl_row[0]));
        const double r1 =
          colless1_fma(p1_1, fl_row[3], colless1_fma(p2_1, fl_row[7], COLLESS1_C0 * fl_row[1]));
        const double r2 = colless1_fma(p1_1, fl_row[6], COLLESS1_C0 * fl_row[4]);
        const double ev = colless1_fma(p2_0, r2, COLLESS1_C0 * r0);
        const double od = p1_0 * r1;
        fl_lo = ev - od;
        fl_hi = ev + od;
      }
      const double *fr_row = wbuf + 96 + (q_conf << 3);
      {
        const double r0 =
          colless1_fma(p1_1, fr_row[2], colless1_fma(p2_1, fr_row[5], COLLESS1_C0 * fr_row[0]));
        const double r1 =
          colless1_fma(p1_1, fr_row[3], colless1_fma(p2_1, fr_row[7], COLLESS1_C0 * fr_row[1]));
        const double r2 = colless1_fma(p1_1, fr_row[6], COLLESS1_C0 * fr_row[4]);
        const double ev = colless1_fma(p2_0, r2, COLLESS1_C0 * r0);
        const double od = p1_0 * r1;
        fr_lo = ev - od;
        fr_hi = ev + od;
      }
    }

    double f_lo, f_hi;
    {
      const double dh1_second = j1_sgn * (j1_inner ? wbuf[134] : wbuf[133]);
      const double dh1_first = j0_half ? wbuf[131] : wbuf[130];
      const double e_q = em_nodal[e_off + q_conf];
      const double b_first = em_nodal[b_off_first + q_conf];
      const double b_second = em_nodal[b_off_second + q_conf];
      const double dH_second = wbuf[132] + dh1_second;
      const double a_lo =
        colless1_lorentz_alpha(e_q, b_first, wbuf[129] - dh1_first, b_second, dH_second);
      const double a_hi =
        colless1_lorentz_alpha(e_q, b_first, wbuf[129] + dh1_first, b_second, dH_second);
      const double aa_lo = fabs(a_lo);
      const double aa_hi = fabs(a_hi);
      f_lo = half_jac * colless1_fma(a_lo, fr_lo + fl_lo, -aa_lo * (fr_lo - fl_lo));
      f_hi = half_jac * colless1_fma(a_hi, fr_hi + fl_hi, -aa_hi * (fr_hi - fl_hi));
      alpha_max = warp_reduce_max_32(fmax(aa_lo, aa_hi));
    }

    if (compute_flux) {
      // Stage 3a: Contract j0 (4 -> 3) via 3 warp-pair shuffles and store into
      // the now-free wbuf[64..111] = t[q_conf=0..3][d0=0..2][j1=0..3].
      const double s0 = f_lo + f_hi;
      const double d0_f = f_hi - f_lo;
      double t0 = (j0_half ? COLLESS1_W0_1 : COLLESS1_W0_0) * s0;
      t0 += fast_shfl_xor_f64(t0, 4);
      double t1 = (j0_half ? COLLESS1_W1_1 : COLLESS1_W1_0) * d0_f;
      t1 += fast_shfl_xor_f64(t1, 4);
      double t2 = (j0_half ? -COLLESS1_W2_0 : COLLESS1_W2_0) * s0;
      t2 += fast_shfl_xor_f64(t2, 4);

      // Sync before overwriting wbuf[64..111] (previously read as fl_row/fr_row).
      fast_syncwarp();
      if (j0_half == 0) {
        const int t_base = 64 + q_conf * 12 + j1;
        wbuf[t_base] = t0;
        wbuf[t_base + 4] = t1;
        wbuf[t_base + 8] = t2;
      }
      fast_syncwarp();

      // Stage 3b: Each lane (q_conf, my_b = lane & 7) contracts j1 (4 -> 1)
      // using exact even/odd GL4 symmetry (zero shuffles, <= 2 DFMAs/lane).
      const int d0_idx = (0x6244u >> (my_b << 1)) & 3u;
      const int d1_idx = (0x9850u >> (my_b << 1)) & 3u;
      const double *tp = wbuf + 64 + q_conf * 12 + (d0_idx << 2);
      const double v0 = tp[0];
      const double v1 = tp[1];
      const double v2 = tp[2];
      const double v3 = tp[3];
      if (d1_idx == 0) {
        my_val = colless1_fma(COLLESS1_W0_0, v0 + v3, COLLESS1_W0_1 * (v1 + v2));
      } else if (d1_idx == 1) {
        my_val = colless1_fma(COLLESS1_W1_0, v3 - v0, COLLESS1_W1_1 * (v2 - v1));
      } else {
        my_val = COLLESS1_W2_0 * ((v0 + v3) - (v1 + v2));
      }
    }
  }

  if (compute_flux) {
    // Shared inverse 1D conf projection (4 -> 3) via warp shuffles across q_conf,
    // storing all 20 orthonormal surface modes directly into wbuf[40..59].
    const bool qc_inner = (q_conf == 1 || q_conf == 2);
    const double qc_sgn = (q_conf >= 2) ? 1.0 : -1.0;
    double ma_out = 0.0;

    {
      double ma = (qc_inner ? COLLESS1_W0_1 : COLLESS1_W0_0) * my_val;
      ma += fast_shfl_xor_f64(ma, 16);
      ma += fast_shfl_xor_f64(ma, 8);
      if (q_conf == 0) {
        ma_out = ma;
      }
    }
    {
      double ma = (qc_sgn * (qc_inner ? COLLESS1_W1_1 : COLLESS1_W1_0)) * my_val;
      ma += fast_shfl_xor_f64(ma, 16);
      ma += fast_shfl_xor_f64(ma, 8);
      if (q_conf == 1) {
        ma_out = ma;
      }
    }
    {
      double ma = (qc_inner ? -COLLESS1_W2_0 : COLLESS1_W2_0) * my_val;
      ma += fast_shfl_xor_f64(ma, 16);
      ma += fast_shfl_xor_f64(ma, 8);
      if (q_conf == 2) {
        ma_out = ma;
      }
    }
    if (wbuf[60] != 0.0) {
      const int tot_exp = (int)wbuf[40 + my_b];
      if (lane < 20 && tot_exp != 0) {
        ma_out = colless1_ldexp_exact(ma_out, tot_exp);
      }
      fast_syncwarp();
    }
    if (lane < 20) {
      const int s_out = (q_conf == 0) ? ab0_to_s_fast(my_b) :
                        (q_conf == 1) ? ab1_to_s_fast(my_b) :
                                        ab2_to_s_fast(my_b);
      wbuf[40 + s_out] = ma_out;
    }
    fast_syncwarp();
  }
  return alpha_max;
}

// Compute even/odd +1 and/or -1 orthonormal surface traces from a 48-mode cell
// already loaded in cell_smem[0..47]. Cold 0.25/4.0 guard prevents spurious
// overflow on cancelling near-DBL_MAX modes since (C0+C1+C2)/4 < 0.88.
__device__ __forceinline__ void
trace_cell_from_smem(int vdir, int lane, const double *cell_smem, double *sr_out, double *sl_out)
{
  if (lane < 20) {
    const int m0 = __ldg(&ro_trace_mode[vdir][lane][0]);
    const int m1 = __ldg(&ro_trace_mode[vdir][lane][1]);
    const int m2 = __ldg(&ro_trace_mode[vdir][lane][2]);
    double even = COLLESS1_C0 * cell_smem[m0];
    if (m2 >= 0) {
      even = colless1_fma(COLLESS1_C2, cell_smem[m2], even);
    }
    const double odd = COLLESS1_C1 * cell_smem[m1];
    if (sr_out) {
      double sr = even - odd;
      if (!colless1_is_finite(sr)) {
        const double v0 = cell_smem[m0];
        const double v1 = cell_smem[m1];
        const double v2 = (m2 >= 0) ? cell_smem[m2] : 0.0;
        if (colless1_is_finite(v0) && colless1_is_finite(v1) && colless1_is_finite(v2)) {
          double qe = COLLESS1_C0 * (0.25 * v0);
          if (m2 >= 0) {
            qe = colless1_fma(COLLESS1_C2, 0.25 * v2, qe);
          }
          sr = 4.0 * (qe - COLLESS1_C1 * (0.25 * v1));
        }
      }
      sr_out[lane] = sr;
    }
    if (sl_out) {
      double sl = even + odd;
      if (!colless1_is_finite(sl)) {
        const double v0 = cell_smem[m0];
        const double v1 = cell_smem[m1];
        const double v2 = (m2 >= 0) ? cell_smem[m2] : 0.0;
        if (colless1_is_finite(v0) && colless1_is_finite(v1) && colless1_is_finite(v2)) {
          double qe = COLLESS1_C0 * (0.25 * v0);
          if (m2 >= 0) {
            qe = colless1_fma(COLLESS1_C2, 0.25 * v2, qe);
          }
          sl = 4.0 * (qe + COLLESS1_C1 * (0.25 * v1));
        }
      }
      sl_out[lane] = sl;
    }
  }
}

// -----------------------------------------------------------------------------
// Direct non-RDC 1x3v ser p2 velocity surface flux kernel.
// One warp (32 lanes) per phase cell, 4 warps/block, zero __syncthreads(),
// zero LDC[R] serialization, zero sm_80/sm_90/sm_120 spills.
// -----------------------------------------------------------------------------
__global__ void
__launch_bounds__(COLLESS1_THREADS, COLLESS1_VFS_MIN_CTAS)
  dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu_kernel(
    const struct colless_1x3v_geom geo, const double *__restrict__ jacob_vel_surf, int jvs_nc,
    const double *__restrict__ hamil, int hamil_nc, const double *__restrict__ qmem, int qmem_nc,
    const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
    double *__restrict__ vel_flux_surf, int vfs_nc
  )
{
  // Per-warp shared buffers (140 + 48 + 24 = 212 doubles + 4 ints; ~6.8 KiB/block).
  __shared__ double warp_buf[COLLESS1_WARPS_PER_BLOCK][140];
  __shared__ double fc_buf[COLLESS1_WARPS_PER_BLOCK][48];
  __shared__ double em_buf[COLLESS1_WARPS_PER_BLOCK][24];
  // vmeta: [0..2]=i1..i3, [3]=b_mask. Keeps cell metadata out of live regs across face eval.
  __shared__ int vmeta_buf[COLLESS1_WARPS_PER_BLOCK][4];

  const int lane = threadIdx.x & (COLLESS1_WARP_SIZE - 1);
  // Make warp_id explicitly warp-uniform so ptxas does not emit sm70 warp-sync CALLs.
  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  const long cell_lin = (long)blockIdx.x * COLLESS1_WARPS_PER_BLOCK + warp_id;
  if (cell_lin >= geo.volume) {
    return;
  }

  double *wbuf = warp_buf[warp_id];
  double *fc_smem = fc_buf[warp_id];
  double *ebuf = em_buf[warp_id];
  int *vmeta = vmeta_buf[warp_id];

  int i0, i1, i2, i3;
  decode_4d_idx(geo, (uint32_t)cell_lin, i0, i1, i2, i3);

  const long cidx = ridx_1d(geo.ca, i0);
  const long vidx = ridx_3d(geo.va, i1, i2, i3);
  const long hidx = ridx_3d(geo.ha, i1, i2, i3);
  const long pidx = ridx_4d(geo.pa, i0, i1, i2, i3);
  const long vfidx = ridx_4d(geo.fa, i0, i1, i2, i3);

  const double *f_c = fin + pidx * (long)fin_nc;
  fc_smem[lane] = f_c[lane];
  if (lane < 16) {
    fc_smem[lane + 32] = f_c[lane + 32];
  }

  const double *qmem_d = qmem ? (qmem + cidx * (long)qmem_nc) : nullptr;
  const int b_mask = load_conf_em_nodal(geo, lane, qmem_d, ebuf);
  const double *jvs_c = jacob_vel_surf + vidx * (long)jvs_nc;
  if (lane < 3) {
    wbuf[137 + lane] = 1.0 / jvs_c[lane * 4];
  }
  if (lane == 0) {
    vmeta[0] = i1;
    vmeta[1] = i2;
    vmeta[2] = i3;
    vmeta[3] = b_mask;
    wbuf[135] = 0.0; // cfl_acc.
  }
  fast_syncwarp();

  const double *hamil_d = hamil + hidx * (long)hamil_nc;
  double *flux_out = vel_flux_surf + vfidx * (long)vfs_nc;

#pragma unroll 1
  for (int vdir = 0; vdir < 3; ++vdir) {
    if (vmeta[vdir] == geo.lo[1 + vdir]) {
      continue;
    }

    const int d_first = (vdir == 0) ? 1 : 0;
    const int d_second = (vdir == 2) ? 1 : 2;
    const bool has_B_dir = ((vmeta[3] & (7 ^ (1 << vdir))) != 0);
    const double *f_l = fin + (pidx - geo.pa[2 + vdir]) * (long)fin_nc;

    wbuf[64 + lane] = f_l[lane];
    if (lane < 16) {
      wbuf[96 + lane] = f_l[lane + 32];
    }
    if (lane == 0) {
      const double jvs_first = jvs_c[d_first * 4];
      const double jvs_second = jvs_c[d_second * 4];
      wbuf[128] = 0.5 * jvs_first * jvs_second;
      if (has_B_dir) {
        const double rdx_f_sgn = (vdir == 1) ? -geo.rdx[1 + d_first] : geo.rdx[1 + d_first];
        const double rdx_s_sgn = (vdir == 1) ? geo.rdx[1 + d_second] : -geo.rdx[1 + d_second];
        const double jvs_f_inv = wbuf[137 + d_first];
        const double jvs_s_inv = wbuf[137 + d_second];
        wbuf[129] = colless1_safe_dh_term(
          rdx_f_sgn, jvs_first, jvs_f_inv, hamil_d[1 + d_first], COLLESS1_DH_LIN
        );
        wbuf[130] = colless1_safe_dh_term(
          rdx_f_sgn, jvs_first, jvs_f_inv, hamil_d[7 + d_first], COLLESS1_D1_GL4_0
        );
        wbuf[131] = colless1_safe_dh_term(
          rdx_f_sgn, jvs_first, jvs_f_inv, hamil_d[7 + d_first], COLLESS1_D1_GL4_1
        );
        wbuf[132] = colless1_safe_dh_term(
          rdx_s_sgn, jvs_second, jvs_s_inv, hamil_d[1 + d_second], COLLESS1_DH_LIN
        );
        wbuf[133] = colless1_safe_dh_term(
          rdx_s_sgn, jvs_second, jvs_s_inv, hamil_d[7 + d_second], COLLESS1_D1_GL4_0
        );
        wbuf[134] = colless1_safe_dh_term(
          rdx_s_sgn, jvs_second, jvs_s_inv, hamil_d[7 + d_second], COLLESS1_D1_GL4_1
        );
      }
      wbuf[136] = fabs(f_l[0]); // fl0_abs.
    }
    fast_syncwarp();

    trace_cell_from_smem(vdir, lane, wbuf + 64, nullptr, wbuf);
    trace_cell_from_smem(vdir, lane, fc_smem, wbuf + 20, nullptr);
    fast_syncwarp();

    const double alpha_max = eval_ho_lax_face_ortho(vdir, lane, has_B_dir, true, ebuf, wbuf);

    if (lane < 20) {
      flux_out[vdir * 20 + lane] = wbuf[40 + lane] * __ldg(&ro_stock_surf_scale[lane]);
    }
    if (lane == 0) {
      if (!(wbuf[136] < geo.skip_thresh_scaled && fabs(fc_smem[0]) < geo.skip_thresh_scaled)) {
        const long vidx_l = vidx - geo.va[1 + vdir];
        const double jvs_l_dir = jacob_vel_surf[vidx_l * (long)jvs_nc + vdir * 4];
        const double jmin = fmin(jvs_l_dir, jvs_c[vdir * 4]);
        wbuf[135] += colless1_safe_cfl(geo.rdx[1 + vdir], alpha_max, jmin);
      }
    }
    fast_syncwarp();
  }

  if (lane == 0) {
    double *cfl_d = cflrate + pidx * (long)cfl_nc;
    if (geo.overwrite_cflrate) {
      cfl_d[0] = wbuf[135];
    } else {
      cfl_d[0] += wbuf[135];
    }
  }
}

// -----------------------------------------------------------------------------
// Direct warp-cooperative 1x3v ser p2 hyper_dg kernel.
// Uses conf-nodal E_vol + B_vol, zero LDC[R] serialization, hoisted reciprocals,
// and zero sm_80/sm_90/sm_120 spills.
// -----------------------------------------------------------------------------
__global__ void
__launch_bounds__(COLLESS1_THREADS, COLLESS1_HDG_MIN_CTAS)
  dg_vlasov_colless_1x3v_p2_hyper_dg_cu_kernel(
    const struct colless_1x3v_geom geo, const double *__restrict__ jacob_pos, int jpos_nc,
    const double *__restrict__ jacob_vel, int jvel_nc, const double *__restrict__ hamil,
    int hamil_nc, const double *__restrict__ qmem, int qmem_nc,
    const double *__restrict__ vel_flux_surf, int vfs_nc, const double *__restrict__ fin,
    int fin_nc, double *__restrict__ cflrate, int cfl_nc, double *__restrict__ rhs, int rhs_nc
  )
{
  // Per-warp shared buffers:
  //   wbuf[200]: fc[0..47], xtmp[48..127], single-DFMA E/B_vol buffer[0..199], surfv flux[0..39]
  //   rhs_s[48]: cell RHS accumulator (eliminates live register pressure & global RMWs)
  //   em_s[24] : conf-nodal E[3][4] & B[3][4]
  //   jinv[6]  : [0..2]=1/jvel_d[0,3,6], [3..5]=1/jpos[i0-1, i0, i0+1]
  __shared__ double warp_buf[COLLESS1_WARPS_PER_BLOCK][200];
  __shared__ double rhs_smem[COLLESS1_WARPS_PER_BLOCK][48];
  __shared__ double em_smem[COLLESS1_WARPS_PER_BLOCK][24];
  __shared__ double jinv_smem[COLLESS1_WARPS_PER_BLOCK][6];

  const int lane = threadIdx.x & (COLLESS1_WARP_SIZE - 1);
  // Make warp_id explicitly warp-uniform so ptxas does not emit sm70 warp-sync CALLs.
  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  const long cell_lin = (long)blockIdx.x * COLLESS1_WARPS_PER_BLOCK + warp_id;
  if (cell_lin >= geo.volume) {
    return;
  }

  double *wbuf = warp_buf[warp_id];
  double *rhs_cell = rhs_smem[warp_id];
  double *em_nodal = em_smem[warp_id];
  double *jinv = jinv_smem[warp_id];

  int i0, i1, i2, i3;
  decode_4d_idx(geo, (uint32_t)cell_lin, i0, i1, i2, i3);

  const long cidx = ridx_1d(geo.ca, i0);
  const long vidx = ridx_3d(geo.va, i1, i2, i3);
  const long hidx = ridx_3d(geo.ha, i1, i2, i3);
  const long pidx = ridx_4d(geo.pa, i0, i1, i2, i3);

  const double *fin_c = fin + pidx * (long)fin_nc;
  wbuf[lane] = fin_c[lane];
  if (lane < 16) {
    wbuf[lane + 32] = fin_c[lane + 32];
  }

  const double *qmem_d = qmem ? (qmem + cidx * (long)qmem_nc) : nullptr;
  const bool has_B_nz = (load_conf_em_nodal(geo, lane, qmem_d, em_nodal) != 0);

  const double *hamil_d = hamil + hidx * (long)hamil_nc;
  const double *jvel_d = jacob_vel + vidx * (long)jvel_nc;
  const bool is_x_lo = (geo.zero_flux[0] != 0) && (i0 == geo.lo[0]);
  const bool is_x_hi = (geo.zero_flux[4] != 0) && (i0 == geo.up[0]);
  if (lane < 3) {
    jinv[lane] = 1.0 / jvel_d[lane * 3];
  } else if (lane < 6) {
    const int side = lane - 3;
    const bool skip_nb = (side == 0 && is_x_lo) || (side == 2 && is_x_hi);
    jinv[lane] = skip_nb ? 1.0 : (1.0 / jacob_pos[ridx_1d(geo.ca, i0 + side - 1) * (long)jpos_nc]);
  }
  fast_syncwarp();

  const int mode0 = lane;
  const int mode1 = lane + 32;
  const int a_m0 = mode_a_fast(mode0);
  const int u_m0 = mode_u_fast(mode0);
  const int a_m1 = (lane < 16) ? mode_a_fast(mode1) : 0;
  const int u_m1 = (lane < 16) ? mode_u_fast(mode1) : 0;

  double rhs0 = 0.0;
  double rhs1 = 0.0;
  double cfl_x = 0.0;
  const double fc0_abs = fabs(wbuf[0]);
  const double h1 = hamil_d[1];
  const double h7 = hamil_d[7];
  const double dv10_dx10 = geo.rdx[0] * geo.rdx[1];
  const double jvx_inv = jinv[0];
  const double jpos_c_inv = jinv[4];

  // 1a. Streaming volume term (hamil_vol) via 20-mode conf-sliced wbuf[48..127].
  if (!(fc0_abs < geo.skip_thresh_scaled)) {
    const double sc_hv = dv10_dx10 * jpos_c_inv * jvx_inv;
    double *hv = wbuf + 48;
    if (lane < 20) {
      hv[lane] = wbuf[a0_mode_fast(lane)];
      hv[20 + lane] = wbuf[a1_mode_fast(lane)];
    }
    fast_syncwarp();
    if (lane < 20) {
      hv[40 + lane] = eval_ghat_row_from_20(lane, hv, h1, h7);
      hv[60 + lane] = eval_ghat_row_from_20(lane, hv + 20, h1, h7);
    }
    fast_syncwarp();
    if (a_m0 >= 1) {
      const double g = (a_m0 == 1) ? hv[40 + u_m0] : hv[60 + u_m0];
      rhs0 = colless1_fma(((a_m0 == 1) ? COLLESS1_SQRT3 : COLLESS1_SQRT15) * sc_hv, g, rhs0);
    }
    if (lane < 16 && a_m1 >= 1) {
      const double g = (a_m1 == 1) ? hv[40 + u_m1] : hv[60 + u_m1];
      rhs1 = colless1_fma(((a_m1 == 1) ? COLLESS1_SQRT3 : COLLESS1_SQRT15) * sc_hv, g, rhs1);
    }
    fast_syncwarp();
  }

  // 1b. Configuration-space x-streaming surface (surfx / boundary_surfx) in wbuf[48..127].
  {
    double *xtmp = wbuf + 48;
    const double wv = geo.glo1 + ((double)i1 - 0.5) * geo.dx[1];
    const bool wv_pos = (wv > 0.0);

    if (is_x_lo && is_x_hi) {
      // 1-cell conf axis with both x-walls zero-flux: zero surface flux & cfl_x.
    } else if (is_x_lo || is_x_hi) {
      const int edge = is_x_lo ? -1 : 1;
      const int i0_edge = i0 - edge;
      const long pidx_edge = ridx_4d(geo.pa, i0_edge, i1, i2, i3);
      const double *f_edge = fin + pidx_edge * (long)fin_nc;
      if (!(fabs(f_edge[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled)) {
        const double jpos_edge_inv = (edge == -1) ? jinv[5] : jinv[3];
        const bool use_skin = (edge == -1) ? wv_pos : !wv_pos;
        const double *f_src = use_skin ? wbuf : f_edge;
        const double sc_up = (use_skin ? jpos_c_inv : jpos_edge_inv) * jvx_inv;

        if (lane < 20) {
          xtmp[lane] = eval_x_trace_mode(lane, f_src, wv_pos, sc_up);
        }
        fast_syncwarp();
        if (lane < 20) {
          xtmp[20 + lane] = eval_ghat_row_from_20(lane, xtmp, h1, h7);
        }
        fast_syncwarp();

        const double g0 = xtmp[20 + u_m0] * dv10_dx10;
        const double c_a0 = (a_m0 == 0) ? COLLESS1_C0 : ((a_m0 == 1) ? COLLESS1_C1 : COLLESS1_C2);
        const double sgn0 = (edge == -1) ? -1.0 : ((a_m0 == 1) ? -1.0 : 1.0);
        rhs0 = colless1_fma(sgn0 * c_a0, g0, rhs0);
        if (lane < 16) {
          const double g1 = xtmp[20 + u_m1] * dv10_dx10;
          const double c_a1 = (a_m1 == 0) ? COLLESS1_C0 : ((a_m1 == 1) ? COLLESS1_C1 : COLLESS1_C2);
          const double sgn1 = (edge == -1) ? -1.0 : ((a_m1 == 1) ? -1.0 : 1.0);
          rhs1 = colless1_fma(sgn1 * c_a1, g1, rhs1);
        }
        fast_syncwarp();
      }
    } else {
      const long pidx_l = ridx_4d(geo.pa, i0 - 1, i1, i2, i3);
      const long pidx_r = ridx_4d(geo.pa, i0 + 1, i1, i2, i3);
      const double *f_l = fin + pidx_l * (long)fin_nc;
      const double *f_r = fin + pidx_r * (long)fin_nc;
      if (!(fabs(f_l[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled &&
            fabs(f_r[0]) < geo.skip_thresh_scaled)) {
        const double *src_l = wv_pos ? f_l : wbuf;
        const double *src_r = wv_pos ? wbuf : f_r;
        const double sc_l = (wv_pos ? jinv[3] : jpos_c_inv) * jvx_inv;
        const double sc_r = (wv_pos ? jpos_c_inv : jinv[5]) * jvx_inv;

        if (lane < 20) {
          xtmp[lane] = eval_x_trace_mode(lane, src_l, wv_pos, sc_l);
          xtmp[20 + lane] = eval_x_trace_mode(lane, src_r, wv_pos, sc_r);
        }
        fast_syncwarp();
        if (lane < 20) {
          xtmp[40 + lane] = eval_ghat_row_from_20(lane, xtmp, h1, h7);
          xtmp[60 + lane] = eval_ghat_row_from_20(lane, xtmp + 20, h1, h7);
        }
        fast_syncwarp();

        const double gl0 = xtmp[40 + u_m0];
        const double gr0 = xtmp[60 + u_m0];
        if (a_m0 == 0) {
          rhs0 = colless1_fma(COLLESS1_C0 * dv10_dx10, gl0 - gr0, rhs0);
        } else if (a_m0 == 1) {
          rhs0 = colless1_fma(-COLLESS1_C1 * dv10_dx10, gr0 + gl0, rhs0);
        } else {
          rhs0 = colless1_fma(COLLESS1_C2 * dv10_dx10, gl0 - gr0, rhs0);
        }

        if (lane < 16) {
          const double gl1 = xtmp[40 + u_m1];
          const double gr1 = xtmp[60 + u_m1];
          if (a_m1 == 0) {
            rhs1 = colless1_fma(COLLESS1_C0 * dv10_dx10, gl1 - gr1, rhs1);
          } else if (a_m1 == 1) {
            rhs1 = colless1_fma(-COLLESS1_C1 * dv10_dx10, gr1 + gl1, rhs1);
          } else {
            rhs1 = colless1_fma(COLLESS1_C2 * dv10_dx10, gl1 - gr1, rhs1);
          }
        }

        if (lane == 0) {
          cfl_x =
            fabs(COLLESS1_SURFX_CFL * dv10_dx10 * jpos_c_inv * (COLLESS1_SQRT3 * h1 * jvx_inv));
        }
        fast_syncwarp();
      }
    }
  }

  rhs_cell[mode0] = rhs0;
  if (lane < 16) {
    rhs_cell[mode1] = rhs1;
  }
  fast_syncwarp();

  // 1c. Pure-modal 1D 3x3 E_vol + B_vol (reads fc in wbuf[0..47] without overwriting it).
  if (!(fc0_abs < geo.skip_thresh_scaled)) {
    const double *qmem_c = qmem ? (qmem + ridx_1d(geo.ca, i0) * (long)qmem_nc) : nullptr;
    add_conf_nodal_eb_vol_fast(
      geo, lane, has_B_nz, em_nodal, qmem_c, hamil_d, jvel_d[0], jvel_d[3], jvel_d[6], jinv[0],
      jinv[1], jinv[2], wbuf, wbuf, rhs_cell
    );
  }

  // 2. Velocity-space surface terms (ho_surfv / boundary_ho_surfv, 3 dirs).
  const long vfidx_c = ridx_4d(geo.fa, i0, i1, i2, i3);
#pragma unroll 1
  for (int vdir = 0; vdir < 3; ++vdir) {
    const int dir = 1 + vdir;
    const int v_coord = (vdir == 0) ? i1 : ((vdir == 1) ? i2 : i3);
    const bool is_v_lo = (geo.zero_flux[dir] != 0) && (v_coord == geo.lo[dir]);
    const bool is_v_hi = (geo.zero_flux[dir + 4] != 0) && (v_coord == geo.up[dir]);
    if (is_v_lo && is_v_hi) {
      // 1-cell velocity axis with both walls zero-flux: zero flux, no ghost read.
      continue;
    }

    bool do_surf = true;
    const double *flux_l_ptr = nullptr;
    const double *flux_r_ptr = nullptr;

    if (is_v_lo || is_v_hi) {
      const int edge = is_v_lo ? -1 : 1;
      const int i1_e = i1 - (vdir == 0 ? edge : 0);
      const int i2_e = i2 - (vdir == 1 ? edge : 0);
      const int i3_e = i3 - (vdir == 2 ? edge : 0);
      const long pidx_e = ridx_4d(geo.pa, i0, i1_e, i2_e, i3_e);
      if (fabs(fin[pidx_e * (long)fin_nc]) < geo.skip_thresh_scaled &&
          fc0_abs < geo.skip_thresh_scaled) {
        do_surf = false;
      } else if (edge == -1) {
        const long vfidx_e = ridx_4d(geo.fa, i0, i1_e, i2_e, i3_e);
        flux_r_ptr = vel_flux_surf + vfidx_e * (long)vfs_nc + vdir * 20;
      } else {
        flux_l_ptr = vel_flux_surf + vfidx_c * (long)vfs_nc + vdir * 20;
      }
    } else {
      const int i1_l = i1 - (vdir == 0 ? 1 : 0);
      const int i2_l = i2 - (vdir == 1 ? 1 : 0);
      const int i3_l = i3 - (vdir == 2 ? 1 : 0);
      const int i1_r = i1 + (vdir == 0 ? 1 : 0);
      const int i2_r = i2 + (vdir == 1 ? 1 : 0);
      const int i3_r = i3 + (vdir == 2 ? 1 : 0);
      const long pidx_l = ridx_4d(geo.pa, i0, i1_l, i2_l, i3_l);
      const long pidx_r = ridx_4d(geo.pa, i0, i1_r, i2_r, i3_r);
      if (fabs(fin[pidx_l * (long)fin_nc]) < geo.skip_thresh_scaled &&
          fc0_abs < geo.skip_thresh_scaled &&
          fabs(fin[pidx_r * (long)fin_nc]) < geo.skip_thresh_scaled) {
        do_surf = false;
      } else {
        const long vfidx_r = ridx_4d(geo.fa, i0, i1_r, i2_r, i3_r);
        flux_l_ptr = vel_flux_surf + vfidx_c * (long)vfs_nc + vdir * 20;
        flux_r_ptr = vel_flux_surf + vfidx_r * (long)vfs_nc + vdir * 20;
      }
    }

    if (!do_surf) {
      continue;
    }

    // Rescale stock vel_flux_surf back to orthonormal basis once per 20 modes.
    if (lane < 20) {
      const double inv_s = __ldg(&ro_stock_surf_scale_inv[lane]);
      wbuf[lane] = flux_l_ptr ? (flux_l_ptr[lane] * inv_s) : 0.0;
      wbuf[20 + lane] = flux_r_ptr ? (flux_r_ptr[lane] * inv_s) : 0.0;
    }
    fast_syncwarp();

    const double dv = geo.rdx[dir];
    {
      const int s0 = __ldg(&ro_pm_s_1x[vdir][mode0]);
      const int m0 = __ldg(&ro_pm_m_1x[vdir][mode0]);
      const double pf_r = (m0 == 0) ? COLLESS1_C0 : ((m0 == 1) ? COLLESS1_C1 : COLLESS1_C2);
      const double pf_l = (m0 == 1) ? -COLLESS1_C1 : pf_r;
      rhs_cell[mode0] =
        colless1_fma(dv, colless1_fma(pf_l, wbuf[s0], -pf_r * wbuf[20 + s0]), rhs_cell[mode0]);
    }
    if (lane < 16) {
      const int s1 = __ldg(&ro_pm_s_1x[vdir][mode1]);
      const int m1 = __ldg(&ro_pm_m_1x[vdir][mode1]);
      const double pf_r = (m1 == 0) ? COLLESS1_C0 : ((m1 == 1) ? COLLESS1_C1 : COLLESS1_C2);
      const double pf_l = (m1 == 1) ? -COLLESS1_C1 : pf_r;
      rhs_cell[mode1] =
        colless1_fma(dv, colless1_fma(pf_l, wbuf[s1], -pf_r * wbuf[20 + s1]), rhs_cell[mode1]);
    }
    fast_syncwarp();
  }

  // 3. Coalesced writeback to rhs and cflrate.
  const long ridx = ridx_4d(geo.ra, i0, i1, i2, i3);
  double *rhs_d = rhs + ridx * (long)rhs_nc;
  if (geo.overwrite_rhs) {
    rhs_d[mode0] = rhs_cell[mode0];
    if (lane < 16) {
      rhs_d[mode1] = rhs_cell[mode1];
    }
  } else {
    rhs_d[mode0] += rhs_cell[mode0];
    if (lane < 16) {
      rhs_d[mode1] += rhs_cell[mode1];
    }
  }

  if (lane == 0) {
    cflrate[pidx * (long)cfl_nc] += cfl_x;
  }
}

// -----------------------------------------------------------------------------
// Fused 1x3v serendipity p=2 collisionless kernel.
//
// Double-buffered 4x4 (ivx, ivy) ivz-streaming slab (~27.9 KiB static SMEM,
// 3.0x global fin reads, zero inner-loop FP64 divisions, 3 barriers/slice):
//   Phase 0 -> B0 (__syncthreads):
//     Warp 0 initializes em_nodal, tile_meta, jpos_inv, jxy_tbl[32], slice_j[0].
//     All 4 warps zero m1i_warp[w], vz_flux[c], vz_cfl[c], vz_flags[c] and load
//     iz = 0 valid cells into fin_slab[0][c] (c = w, w+4, w+8, w+12; col px = w).
//   For iz = 0..nvz-1 (cur = iz & 1, nxt = cur ^ 1):
//     Stage A (col px = w) -> B1 (__syncthreads):
//       Warp 0 precomputes slice_j[nxt][0..3] if iz+1 < nvz. All warps prefetch
//       fin_slab[nxt][c] (iz+1), accumulate M1i (unconditional), hamil_vol,
//       surfx (coalesced upwind load), scatter lower vz face from vz_flux[c]/
//       vz_cfl[c] (iz > 0), and add conf-nodal E/B_vol into rhs_cur[c].
//     Stage B (row py = w) -> B2 (__syncthreads):
//       Disjoint vx pencils reading interior cells from fin_slab[cur] + 2 halos.
//     Stage C (col px = w) -> fast_syncwarp (same col px = w ownership as Stage D):
//       Disjoint vy pencils reading interior cells from fin_slab[cur] + 2 halos.
//     Stage D (col px = w) -> B4 (__syncthreads):
//       Upper vz face (iz | iz+1) purely from fin_slab[cur] & fin_slab[nxt],
//       saving vz_flux/vz_cfl/vz_flags for iz+1, followed by coalesced writeback
//       of rhs_cur[c] -> rhs and cfl_cur[c] -> cflrate.
//   Phase E (after B4 of iz = nvz - 1):
//     Warp 0 reduces m1i_warp[0..3] and atomicAdds into m1i_out.
// -----------------------------------------------------------------------------

// Coalesced load of global fin_ptr[0..47] into wbuf[20..67], returning |fin_ptr[0]|
// and computing the +1 face trace (orthonormal surface basis) into wbuf[0..19].
__device__ __forceinline__ double
fused_trace_global_plus(int vdir, int lane, const double *fin_ptr, double *wbuf)
{
  wbuf[20 + lane] = fin_ptr[lane];
  if (lane < 16) {
    wbuf[52 + lane] = fin_ptr[lane + 32];
  }
  fast_syncwarp();
  const double f0_abs = fabs(wbuf[20]);
  trace_cell_from_smem(vdir, lane, wbuf + 20, nullptr, wbuf);
  fast_syncwarp();
  return f0_abs;
}

// Coalesced load of global fin_ptr[0..47] into wbuf[20..67] (preserving wbuf[0..19]),
// returning |fin_ptr[0]| and writing sr[0..19] (-1 face trace) to wbuf[20..39].
__device__ __forceinline__ double
fused_trace_global_minus(int vdir, int lane, const double *fin_ptr, double *wbuf)
{
  wbuf[20 + lane] = fin_ptr[lane];
  if (lane < 16) {
    wbuf[52 + lane] = fin_ptr[lane + 32];
  }
  fast_syncwarp();
  const double f0_abs = fabs(wbuf[20]);
  double sr_val = 0.0;
  if (lane < 20) {
    const int m0 = __ldg(&ro_trace_mode[vdir][lane][0]);
    const int m1 = __ldg(&ro_trace_mode[vdir][lane][1]);
    const int m2 = __ldg(&ro_trace_mode[vdir][lane][2]);
    double even = COLLESS1_C0 * wbuf[20 + m0];
    if (m2 >= 0) {
      even = colless1_fma(COLLESS1_C2, wbuf[20 + m2], even);
    }
    sr_val = even - COLLESS1_C1 * wbuf[20 + m1];
    if (!colless1_is_finite(sr_val)) {
      const double v0 = wbuf[20 + m0];
      const double v1 = wbuf[20 + m1];
      const double v2 = (m2 >= 0) ? wbuf[20 + m2] : 0.0;
      if (colless1_is_finite(v0) && colless1_is_finite(v1) && colless1_is_finite(v2)) {
        double qe = COLLESS1_C0 * (0.25 * v0);
        if (m2 >= 0) {
          qe = colless1_fma(COLLESS1_C2, 0.25 * v2, qe);
        }
        sr_val = 4.0 * (qe - COLLESS1_C1 * (0.25 * v1));
      }
    }
  }
  fast_syncwarp();
  if (lane < 20) {
    wbuf[20 + lane] = sr_val;
  }
  fast_syncwarp();
  return f0_abs;
}

// Walk one disjoint vx (vdir=0, row py=w) or vy (vdir=1, col px=w) pencil on
// the active 4x4 slab slice fin_slab[cur], reading interior cells from SMEM
// and at most 2 halo cells from global fin, with zero FP64 divisions.
__device__ __forceinline__ void
fused_slab_pencil_xy(
  int vdir, const struct colless_1x3v_geom &geo, int lane, bool has_B_dir, int i0, int i1_0,
  int i2_0, int i3, int g_base, int valid_len, int c_base, int c_stride, double jvs_first,
  double jvs_first_inv, double jvs_second, double jvs_second_inv, const double *cfl_jmin_tbl,
  const double *em_nodal, const double *hamil, int hamil_nc, const double *fin, int fin_nc,
  const double (*fin_cur)[48], double *wbuf, int *pmeta, const double **p_fin_base,
  double (*rhs_cur)[48], double *cfl_cur
)
{
  const int d_first = (vdir == 0) ? 1 : 0;
  const int d_second = 2;

  // Ensure all lanes finished reading pmeta/wbuf before lane 0 updates metadata.
  fast_syncwarp();

  if (lane == 0) {
    const double *hamil_p = hamil + ridx_3d(geo.ha, i1_0, i2_0, i3) * (long)hamil_nc;
    wbuf[128] = 0.5 * jvs_first * jvs_second;
    if (has_B_dir) {
      const double rdx_f_sgn = (vdir == 1) ? -geo.rdx[1 + d_first] : geo.rdx[1 + d_first];
      const double rdx_s_sgn = (vdir == 1) ? geo.rdx[1 + d_second] : -geo.rdx[1 + d_second];
      wbuf[129] = colless1_safe_dh_term(
        rdx_f_sgn, jvs_first, jvs_first_inv, hamil_p[1 + d_first], COLLESS1_DH_LIN
      );
      wbuf[130] = colless1_safe_dh_term(
        rdx_f_sgn, jvs_first, jvs_first_inv, hamil_p[7 + d_first], COLLESS1_D1_GL4_0
      );
      wbuf[131] = colless1_safe_dh_term(
        rdx_f_sgn, jvs_first, jvs_first_inv, hamil_p[7 + d_first], COLLESS1_D1_GL4_1
      );
      wbuf[132] = colless1_safe_dh_term(
        rdx_s_sgn, jvs_second, jvs_second_inv, hamil_p[1 + d_second], COLLESS1_DH_LIN
      );
      wbuf[133] = colless1_safe_dh_term(
        rdx_s_sgn, jvs_second, jvs_second_inv, hamil_p[7 + d_second], COLLESS1_D1_GL4_0
      );
      wbuf[134] = colless1_safe_dh_term(
        rdx_s_sgn, jvs_second, jvs_second_inv, hamil_p[7 + d_second], COLLESS1_D1_GL4_1
      );
    } else {
      wbuf[129] = 0.0;
      wbuf[130] = 0.0;
      wbuf[131] = 0.0;
      wbuf[132] = 0.0;
      wbuf[133] = 0.0;
      wbuf[134] = 0.0;
    }
    wbuf[156] = 0.0; // prev_prev_f0_abs.
    wbuf[157] = 0.0; // prev_f0_abs.
    wbuf[158] = 0.0; // cur_f0_abs.
    pmeta[0] = g_base;
    pmeta[1] = valid_len;
    pmeta[2] = c_base;
    pmeta[3] = 0;
    *p_fin_base = fin + ridx_4d(geo.pa, i0, i1_0, i2_0, i3) * (long)fin_nc;
  }
  fast_syncwarp();

  // Prime wbuf[0..19] = +1 trace of cell (g_base - 1) if interior tile boundary,
  // or cell (g_base) directly from SMEM if at lower velocity domain boundary.
  int p_start = 0;
  if (pmeta[0] == geo.lo[1 + vdir]) {
    if (pmeta[1] == 1 && pmeta[0] == geo.up[1 + vdir]) {
      return;
    }
    const double *fc0 = fin_cur[pmeta[2]];
    trace_cell_from_smem(vdir, lane, fc0, nullptr, wbuf);
    if (lane == 0) {
      wbuf[157] = fabs(fc0[0]);
    }
    p_start = 1;
  } else {
    const long fin_v_stride = geo.pa[2 + vdir] * (long)fin_nc;
    const double f0 = fused_trace_global_plus(vdir, lane, *p_fin_base - fin_v_stride, wbuf);
    if (lane == 0) {
      wbuf[157] = f0;
    }
  }
  fast_syncwarp();

#pragma unroll 1
  for (int p = p_start; p <= pmeta[1]; ++p) {
    const int g_r = pmeta[0] + p;
    if (p == pmeta[1] && g_r > geo.up[1 + vdir]) {
      break;
    }
    const long fin_v_stride = geo.pa[2 + vdir] * (long)fin_nc;
    double cur_f0_abs = 0.0;
    if (p < pmeta[1]) {
      const double *fc_r = fin_cur[pmeta[2] + p * c_stride];
      cur_f0_abs = fabs(fc_r[0]);
      trace_cell_from_smem(vdir, lane, fc_r, wbuf + 20, wbuf + 136);
      fast_syncwarp();
    } else {
      cur_f0_abs = fused_trace_global_minus(vdir, lane, *p_fin_base + (long)p * fin_v_stride, wbuf);
    }

    if (lane == 0) {
      wbuf[158] = cur_f0_abs;
      const bool has_left_in_tile = (p > 0);
      const bool has_right_in_tile = (p < pmeta[1]);
      bool active_l = has_left_in_tile;
      bool active_r = has_right_in_tile;
      bool active_cfl = has_right_in_tile;
      if (geo.skip_thresh_scaled > 0.0) {
        const int g_l = g_r - 1;
        const double prev_prev_f0_abs = wbuf[156];
        const double prev_f0_abs = wbuf[157];
        const bool s_l = (prev_f0_abs < geo.skip_thresh_scaled);
        const bool s_r = (cur_f0_abs < geo.skip_thresh_scaled);
        if (has_left_in_tile) {
          if (g_l == geo.lo[1 + vdir]) {
            active_l = !(s_l && s_r);
          } else {
            active_l = !((prev_prev_f0_abs < geo.skip_thresh_scaled) && s_l && s_r);
          }
        }
        if (has_right_in_tile) {
          active_cfl = !(s_l && s_r);
          if (g_r == geo.up[1 + vdir]) {
            active_r = !(s_l && s_r);
          } else {
            const double next_f0_abs = (p + 1 < pmeta[1]) ?
                                         fabs(fin_cur[pmeta[2] + (p + 1) * c_stride][0]) :
                                         fabs((*p_fin_base + (long)(p + 1) * fin_v_stride)[0]);
            active_r = !(s_l && s_r && (next_f0_abs < geo.skip_thresh_scaled));
          }
        }
      }
      pmeta[3] = (active_l ? 1 : 0) | (active_r ? 2 : 0) | (active_cfl ? 4 : 0);
    }
    fast_syncwarp();

    if (pmeta[3] != 0) {
      const bool need_flux = ((pmeta[3] & 3) != 0);
      const double alpha_max =
        eval_ho_lax_face_ortho(vdir, lane, has_B_dir, need_flux, em_nodal, wbuf);

      const int act_mask = pmeta[3];
      const double dv_dir = geo.rdx[1 + vdir];
      if (act_mask & 3) {
        const int c_r = pmeta[2] + p * c_stride;
        const int c_l = c_r - c_stride;

        const int s0 = __ldg(&ro_pm_s_1x[vdir][lane]);
        const int m0 = __ldg(&ro_pm_m_1x[vdir][lane]);
        const double pf_r0 = (m0 == 0) ? COLLESS1_C0 : ((m0 == 1) ? COLLESS1_C1 : COLLESS1_C2);
        const double pf_l0 = (m0 == 1) ? -COLLESS1_C1 : pf_r0;
        const double fv0 = dv_dir * wbuf[40 + s0];
        if (act_mask & 1) {
          rhs_cur[c_l][lane] = colless1_fma(-pf_r0, fv0, rhs_cur[c_l][lane]);
        }
        if (act_mask & 2) {
          rhs_cur[c_r][lane] = colless1_fma(pf_l0, fv0, rhs_cur[c_r][lane]);
        }
        if (lane < 16) {
          const int mode1 = lane + 32;
          const int s1 = __ldg(&ro_pm_s_1x[vdir][mode1]);
          const int m1 = __ldg(&ro_pm_m_1x[vdir][mode1]);
          const double pf_r1 = (m1 == 0) ? COLLESS1_C0 : ((m1 == 1) ? COLLESS1_C1 : COLLESS1_C2);
          const double pf_l1 = (m1 == 1) ? -COLLESS1_C1 : pf_r1;
          const double fv1 = dv_dir * wbuf[40 + s1];
          if (act_mask & 1) {
            rhs_cur[c_l][mode1] = colless1_fma(-pf_r1, fv1, rhs_cur[c_l][mode1]);
          }
          if (act_mask & 2) {
            rhs_cur[c_r][mode1] = colless1_fma(pf_l1, fv1, rhs_cur[c_r][mode1]);
          }
        }
      }

      if ((act_mask & 4) && lane == 0) {
        const int c_r = pmeta[2] + p * c_stride;
        const double jmin = cfl_jmin_tbl[p];
        cfl_cur[c_r] += colless1_safe_cfl(dv_dir, alpha_max, jmin);
      }
    }
    // Unconditional warp sync before updating wbuf[0..19] / wbuf[156..157] or
    // returning to Stage D (which shares column ownership with Stage C).
    fast_syncwarp();

    if (p < pmeta[1]) {
      if (lane < 20) {
        wbuf[lane] = wbuf[136 + lane];
      }
      if (lane == 0) {
        wbuf[156] = wbuf[157];
        wbuf[157] = wbuf[158];
      }
      fast_syncwarp();
    }
  }
}

__global__ void
__launch_bounds__(COLLESS1_FUSED_THREADS, COLLESS1_FUSED_MIN_CTAS)
  dg_vlasov_colless_1x3v_p2_fused_cu_kernel(
    const struct colless_1x3v_geom geo, int ntiles_x, int ntiles_v,
    const double *__restrict__ jacob_pos, int jpos_nc, const double *__restrict__ jacob_vel,
    int jvel_nc, const double *__restrict__ jacob_vel_surf, int jvs_nc,
    const double *__restrict__ hamil, int hamil_nc, const double *__restrict__ qmem, int qmem_nc,
    const double *__restrict__ fin, int fin_nc, double *__restrict__ cflrate, int cfl_nc,
    double *__restrict__ rhs, int rhs_nc, double *__restrict__ m1i_out, int m1i_nc
  )
{
  // CTA shared state (~27.9 KiB/CTA for double-buffered 4x4 (ivx, ivy) slab):
  //   fin_slab[2][16][48] : 12,288 B   rhs_cur[16][48]  : 6,144 B
  //   vz_flux[16][20]     :  2,560 B   warp_buf[4][200] : 6,400 B
  //   m1i_warp[4][9]      :    288 B   jxy_tbl[32]      :   256 B
  //   em_nodal[24]        :    192 B   cfl_cur[16]      :   128 B
  //   vz_cfl[16]          :    128 B   slice_j[2][4]    :    64 B
  //   jpos_inv[3]         :     24 B   tile_meta[8]     :    32 B
  //   vz_flags[16]        :     16 B   pmeta/fin_base   :    96 B
  __shared__ double fin_slab[2][COLLESS1_FUSED_NSLAB][48];
  __shared__ double rhs_cur[COLLESS1_FUSED_NSLAB][48];
  __shared__ double vz_flux[COLLESS1_FUSED_NSLAB][20];
  __shared__ double warp_buf[COLLESS1_FUSED_WARPS][200];
  __shared__ double m1i_warp[COLLESS1_FUSED_WARPS][9];
  // jxy_tbl[32]: [0..3]=1/jvel_x, [4..7]=1/jvel_y, [8..11]=jvs_x, [12..15]=1/jvs_x,
  //   [16..19]=jvs_y, [20..23]=1/jvs_y, [24..27]=fmin(jvs_x_l,r), [28..31]=fmin(jvs_y_l,r).
  __shared__ double jxy_tbl[32];
  __shared__ double em_nodal[24];
  __shared__ double cfl_cur[COLLESS1_FUSED_NSLAB];
  __shared__ double vz_cfl[COLLESS1_FUSED_NSLAB];
  // slice_j[buf][0..3]: [0]=1/jvel_z, [1]=jvs_z, [2]=1/jvs_z, [3]=fmin(jvs_z_prev, jvs_z_this).
  __shared__ double slice_j[2][4];
  __shared__ double jpos_inv[3];
  // tile_meta[0..7]: [0]=vxb, [1]=vyb, [2]=valid_x, [3]=valid_y, [4]=b_mask, [5]=nvz,
  //   [6]=x_zf_mask, [7]=i0.
  __shared__ int tile_meta[8];
  // vz_flags[c]: bit 0 = prev_skip (s(iz-1)), bit 1 = active_r (iz-1|iz), bit 2 = active_cfl.
  __shared__ uint8_t vz_flags[COLLESS1_FUSED_NSLAB];
  __shared__ int pmeta_buf[COLLESS1_FUSED_WARPS][4];
  __shared__ const double *p_fin_base_buf[COLLESS1_FUSED_WARPS];

  const int lane = threadIdx.x & (COLLESS1_WARP_SIZE - 1);
  // Make warp_id explicitly warp-uniform so ptxas does not emit sm70 warp-sync CALLs.
  const int warp_id = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  double *wbuf = warp_buf[warp_id];

  // ---------------------------------------------------------------------------
  // Phase 0 -> B0: Initialize CTA-invariant tables, zero streaming buffers,
  //                and preload iz = 0 into fin_slab[0].
  // ---------------------------------------------------------------------------
  {
    const unsigned u_ntiles_v = (unsigned)ntiles_v;
    const unsigned cta_x = blockIdx.x / u_ntiles_v;
    const int i0_p0 = geo.lo[0] + (int)cta_x;
    const bool is_x_lo_p0 = (geo.zero_flux[0] != 0) && (i0_p0 == geo.lo[0]);
    const bool is_x_hi_p0 = (geo.zero_flux[4] != 0) && (i0_p0 == geo.up[0]);
    const int tile_lin = (int)(blockIdx.x - cta_x * u_ntiles_v);
    const int tile_vx = tile_lin % ntiles_x;
    const int tile_vy = tile_lin / ntiles_x;
    const int vxb = geo.lo[1] + tile_vx * COLLESS1_FUSED_TX;
    const int vyb = geo.lo[2] + tile_vy * COLLESS1_FUSED_TY;
    const int valid_x = min(COLLESS1_FUSED_TX, geo.up[1] - vxb + 1);
    const int valid_y = min(COLLESS1_FUSED_TY, geo.up[2] - vyb + 1);
    const int nvz_p0 = geo.up[3] - geo.lo[3] + 1;

    if (warp_id == 0) {
      const long cidx_p0 = ridx_1d(geo.ca, i0_p0);
      const double *qmem_d = qmem ? (qmem + cidx_p0 * (long)qmem_nc) : nullptr;
      const int b_mask = load_conf_em_nodal(geo, lane, qmem_d, em_nodal);
      if (lane == 0) {
        tile_meta[0] = vxb;
        tile_meta[1] = vyb;
        tile_meta[2] = valid_x;
        tile_meta[3] = valid_y;
        tile_meta[4] = b_mask;
        tile_meta[5] = nvz_p0;
        tile_meta[6] = (is_x_lo_p0 ? 1 : 0) | (is_x_hi_p0 ? 2 : 0);
        tile_meta[7] = i0_p0;
      }
      if (lane < 3) {
        const bool skip_nb = (lane == 0 && is_x_lo_p0) || (lane == 2 && is_x_hi_p0);
        jpos_inv[lane] =
          skip_nb ? 1.0 : (1.0 / jacob_pos[ridx_1d(geo.ca, i0_p0 + lane - 1) * (long)jpos_nc]);
      }
      // All 32 lanes of warp 0 populate separable vx/vy Jacobian tables in 1 parallel shot
      // with a single shared FP64 reciprocal path across all lanes.
      {
        const int blk = lane >> 2;
        const int p = lane & 3;
        double raw = 0.0;
        double den = 1.0;
        bool do_rcp = false;
        if (blk == 0 && p < valid_x) {
          den = jacob_vel[ridx_3d(geo.va, vxb + p, vyb, geo.lo[3]) * (long)jvel_nc];
          do_rcp = true;
        } else if (blk == 1 && p < valid_y) {
          den = jacob_vel[ridx_3d(geo.va, vxb, vyb + p, geo.lo[3]) * (long)jvel_nc + 3];
          do_rcp = true;
        } else if (blk == 2 && p < valid_x) {
          raw = jacob_vel_surf[ridx_3d(geo.va, vxb + p, vyb, geo.lo[3]) * (long)jvs_nc];
        } else if (blk == 3 && p < valid_x) {
          den = jacob_vel_surf[ridx_3d(geo.va, vxb + p, vyb, geo.lo[3]) * (long)jvs_nc];
          do_rcp = true;
        } else if (blk == 4 && p < valid_y) {
          raw = jacob_vel_surf[ridx_3d(geo.va, vxb, vyb + p, geo.lo[3]) * (long)jvs_nc + 4];
        } else if (blk == 5 && p < valid_y) {
          den = jacob_vel_surf[ridx_3d(geo.va, vxb, vyb + p, geo.lo[3]) * (long)jvs_nc + 4];
          do_rcp = true;
        } else if (blk == 6 && p < valid_x && (vxb + p) > geo.lo[1]) {
          const long vr = ridx_3d(geo.va, vxb + p, vyb, geo.lo[3]);
          const double jl = jacob_vel_surf[(vr - geo.va[1]) * (long)jvs_nc];
          const double jr = jacob_vel_surf[vr * (long)jvs_nc];
          raw = fmin(jl, jr);
        } else if (blk == 7 && p < valid_y && (vyb + p) > geo.lo[2]) {
          const long vr = ridx_3d(geo.va, vxb, vyb + p, geo.lo[3]);
          const double jl = jacob_vel_surf[(vr - geo.va[2]) * (long)jvs_nc + 4];
          const double jr = jacob_vel_surf[vr * (long)jvs_nc + 4];
          raw = fmin(jl, jr);
        }
        jxy_tbl[lane] = do_rcp ? (1.0 / den) : raw;
      }
      // Precompute iz = 0 vz Jacobians in slice_j[0][0..3] with 1 shared FP64 reciprocal.
      if (lane < 4) {
        const long vidx_z0 = ridx_3d(geo.va, vxb, vyb, geo.lo[3]);
        double raw = 0.0;
        double den = 1.0;
        bool do_rcp = false;
        if (lane == 0) {
          den = jacob_vel[vidx_z0 * (long)jvel_nc + 6];
          do_rcp = true;
        } else if (lane == 1) {
          raw = jacob_vel_surf[vidx_z0 * (long)jvs_nc + 8];
        } else if (lane == 2) {
          den = jacob_vel_surf[vidx_z0 * (long)jvs_nc + 8];
          do_rcp = true;
        }
        slice_j[0][lane] = do_rcp ? (1.0 / den) : raw;
      }
    }

    if (lane < 9) {
      m1i_warp[warp_id][lane] = 0.0;
    }

    // Disjoint column ownership (px = warp_id, py = 0..3): zero vz streaming state
    // and preload iz = 0 valid cells into fin_slab[0].
    const int px = warp_id;
#pragma unroll 1
    for (int py = 0; py < COLLESS1_FUSED_TY; ++py) {
      const int c = px + (py << 2);
      if (lane < 20) {
        vz_flux[c][lane] = 0.0;
      }
      if (lane == 0) {
        vz_cfl[c] = 0.0;
        vz_flags[c] = 0u;
      }
      if (px < valid_x && py < valid_y) {
        const long pidx0 = ridx_4d(geo.pa, i0_p0, vxb + px, vyb + py, geo.lo[3]);
        const double *fin_c0 = fin + pidx0 * (long)fin_nc;
        fin_slab[0][c][lane] = fin_c0[lane];
        if (lane < 16) {
          fin_slab[0][c][lane + 32] = fin_c0[lane + 32];
        }
      }
    }
  }
  __syncthreads(); // B0.

  // ---------------------------------------------------------------------------
  // Main ivz streaming loop: 3 barriers per slice (B1, B2, B4).
  // ---------------------------------------------------------------------------
#pragma unroll 1
  for (int iz = 0; iz < tile_meta[5]; ++iz) {
    const int cur = iz & 1;
    const int nxt = cur ^ 1;
    const int i3 = geo.lo[3] + iz;

    // -------------------------------------------------------------------------
    // Stage A (col px = warp_id) -> B1:
    //   Prefetch slice_j[nxt] (warp 0) & fin_slab[nxt][c] (iz+1 < nvz);
    //   compute M1i, hamil_vol, surfx (coalesced upwind load), scatter lower
    //   vz face (iz > 0), and add conf-nodal E/B_vol into rhs_cur[c].
    // -------------------------------------------------------------------------
    if (warp_id == 0 && iz + 1 < tile_meta[5] && lane < 4) {
      const long vidx_zn = ridx_3d(geo.va, tile_meta[0], tile_meta[1], i3 + 1);
      double raw = 0.0;
      double den = 1.0;
      bool do_rcp = true;
      if (lane == 0) {
        den = jacob_vel[vidx_zn * (long)jvel_nc + 6];
      } else if (lane == 1) {
        raw = jacob_vel_surf[vidx_zn * (long)jvs_nc + 8];
        do_rcp = false;
      } else if (lane == 2) {
        den = jacob_vel_surf[vidx_zn * (long)jvs_nc + 8];
      } else {
        const double jvs_cur = slice_j[cur][1];
        const double jvs_nxt = jacob_vel_surf[vidx_zn * (long)jvs_nc + 8];
        raw = fmin(jvs_cur, jvs_nxt);
        do_rcp = false;
      }
      slice_j[nxt][lane] = do_rcp ? (1.0 / den) : raw;
    }

    if (warp_id < tile_meta[2]) {
      const int px = warp_id;

#pragma unroll 1
      for (int py = 0; py < tile_meta[3]; ++py) {
        const int c = px + (py << 2);
        const int i1 = tile_meta[0] + px;
        const int i2 = tile_meta[1] + py;
        const long pidx = ridx_4d(geo.pa, tile_meta[7], i1, i2, i3);

        // Prefetch iz + 1 cell into fin_slab[nxt][c] (published by B1).
        if (iz + 1 < tile_meta[5]) {
          const double *fin_n = fin + (pidx + geo.pa[4]) * (long)fin_nc;
          fin_slab[nxt][c][lane] = fin_n[lane];
          if (lane < 16) {
            fin_slab[nxt][c][lane + 32] = fin_n[lane + 32];
          }
        }

        const double *fc = fin_slab[cur][c];
        const double *hamil_d = hamil + ridx_3d(geo.ha, i1, i2, i3) * (long)hamil_nc;

        // Optional fused M1i (dH/dv) moment accumulation (unconditional, never skipped).
        if (m1i_out && lane < 9) {
          const int mdir = lane / 3;
          const int cm = lane - mdir * 3;
          const int u_vd = (mdir == 0) ? 4 : ((mdir == 1) ? 1 : 2);
          const double f_u0 = fc[__ldg(&ro_phase_idx_1x[0][cm])];
          const double f_vd = fc[__ldg(&ro_phase_idx_1x[u_vd][cm])];
          const double vol_fact = 0.125 * geo.dx[1] * geo.dx[2] * geo.dx[3];
          const double jv_inv_m = (mdir == 0) ? jxy_tbl[px] :
                                                ((mdir == 1) ? jxy_tbl[4 + py] : slice_j[cur][0]);
          const double sv = vol_fact * geo.rdx[1 + mdir] * jv_inv_m;
          m1i_warp[warp_id][lane] +=
            colless1_fma(
              COLLESS1_SQRT15 * f_vd, hamil_d[7 + mdir], COLLESS1_SQRT3 * f_u0 * hamil_d[1 + mdir]
            ) *
            sv;
        }

        const double fc0_abs = fabs(fc[0]);
        {
          // Initialize rhs_cur[c] and cfl_cur[c] across all 32 lanes (also guarantees
          // zeroed rhs for skipped cells when overwrite_rhs is true).
          rhs_cur[c][lane] = 0.0;
          if (lane < 16) {
            rhs_cur[c][lane + 32] = 0.0;
          }
          if (lane == 0) {
            cfl_cur[c] = 0.0;
          }
          fast_syncwarp();

          // A1. Streaming volume term (hamil_vol): scatter directly from the 20
          // velocity lanes u=0..19 into disjoint phase modes a1(u) and a2(u).
          if (!(fc0_abs < geo.skip_thresh_scaled)) {
            const double h1 = hamil_d[1];
            const double h7 = hamil_d[7];
            const double sc_hv = (geo.rdx[0] * geo.rdx[1]) * jpos_inv[1] * jxy_tbl[px];
            if (lane < 20) {
              wbuf[lane] = fc[a0_mode_fast(lane)];
              wbuf[20 + lane] = fc[a1_mode_fast(lane)];
            }
            fast_syncwarp();
            if (lane < 20) {
              const double g0 = eval_ghat_row_from_20(lane, wbuf, h1, h7);
              rhs_cur[c][a1_mode_fast(lane)] = (COLLESS1_SQRT3 * sc_hv) * g0;
              const int m2 = a2_mode_fast(lane);
              if (m2 >= 0) {
                const double g1 = eval_ghat_row_from_20(lane, wbuf + 20, h1, h7);
                rhs_cur[c][m2] = (COLLESS1_SQRT15 * sc_hv) * g1;
              }
            }
            fast_syncwarp();
          }

          // A2. Configuration-space x-streaming surface (surfx / boundary_surfx).
          // Loads ONLY the single upwind x-neighbor coalesced into wbuf[0..47],
          // then scatters directly from lanes u=0..19 into disjoint a0/a1/a2 modes.
          {
            const bool is_x_lo = (tile_meta[6] & 1) != 0;
            const bool is_x_hi = (tile_meta[6] & 2) != 0;
            const bool wv_pos = (geo.glo1 + ((double)i1 - 0.5) * geo.dx[1]) > 0.0;
            const double jvx_inv = jxy_tbl[px];
            const double jpos_c_inv = jpos_inv[1];
            const double dv10_dx10 = geo.rdx[0] * geo.rdx[1];
            const double h1 = hamil_d[1];
            const double h7 = hamil_d[7];
            double *xtmp = wbuf + 48;

            if (is_x_lo && is_x_hi) {
              // 1-cell conf axis with both x-walls zero-flux: zero surface flux & cfl_x.
            } else if (is_x_lo || is_x_hi) {
              const int edge = is_x_lo ? -1 : 1;
              const double *f_edge = fin + (pidx - (long)edge * geo.pa[1]) * (long)fin_nc;
              if (!(fabs(f_edge[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled)) {
                const double jpos_edge_inv = (edge == -1) ? jpos_inv[2] : jpos_inv[0];
                const bool use_skin = (edge == -1) ? wv_pos : !wv_pos;
                const double *f_src = fc;
                if (!use_skin) {
                  wbuf[lane] = f_edge[lane];
                  if (lane < 16) {
                    wbuf[lane + 32] = f_edge[lane + 32];
                  }
                  fast_syncwarp();
                  f_src = wbuf;
                }
                const double sc_up = (use_skin ? jpos_c_inv : jpos_edge_inv) * jvx_inv;

                if (lane < 20) {
                  xtmp[lane] = eval_x_trace_mode(lane, f_src, wv_pos, sc_up);
                }
                fast_syncwarp();
                if (lane < 20) {
                  const double g = eval_ghat_row_from_20(lane, xtmp, h1, h7) * dv10_dx10;
                  const double s_ev = (edge == -1) ? -1.0 : 1.0;
                  const int m0 = a0_mode_fast(lane);
                  const int m1 = a1_mode_fast(lane);
                  rhs_cur[c][m0] = colless1_fma(s_ev * COLLESS1_C0, g, rhs_cur[c][m0]);
                  rhs_cur[c][m1] = colless1_fma(-COLLESS1_C1, g, rhs_cur[c][m1]);
                  const int m2 = a2_mode_fast(lane);
                  if (m2 >= 0) {
                    rhs_cur[c][m2] = colless1_fma(s_ev * COLLESS1_C2, g, rhs_cur[c][m2]);
                  }
                }
                fast_syncwarp();
              }
            } else {
              const double *f_l = fin + (pidx - geo.pa[1]) * (long)fin_nc;
              const double *f_r = fin + (pidx + geo.pa[1]) * (long)fin_nc;
              const double *f_up = wv_pos ? f_l : f_r;
              bool skip_x = false;
              if (geo.skip_thresh_scaled > 0.0) {
                const double *f_dn = wv_pos ? f_r : f_l;
                skip_x =
                  (fabs(f_up[0]) < geo.skip_thresh_scaled && fc0_abs < geo.skip_thresh_scaled &&
                   fabs(f_dn[0]) < geo.skip_thresh_scaled);
              }
              if (!skip_x) {
                wbuf[lane] = f_up[lane];
                if (lane < 16) {
                  wbuf[lane + 32] = f_up[lane + 32];
                }
                fast_syncwarp();

                const double *src_l = wv_pos ? wbuf : fc;
                const double *src_r = wv_pos ? fc : wbuf;
                const double sc_l = (wv_pos ? jpos_inv[0] : jpos_c_inv) * jvx_inv;
                const double sc_r = (wv_pos ? jpos_c_inv : jpos_inv[2]) * jvx_inv;

                if (lane < 20) {
                  xtmp[lane] = eval_x_trace_mode(lane, src_l, wv_pos, sc_l);
                  xtmp[20 + lane] = eval_x_trace_mode(lane, src_r, wv_pos, sc_r);
                }
                fast_syncwarp();
                if (lane < 20) {
                  const double gl = eval_ghat_row_from_20(lane, xtmp, h1, h7);
                  const double gr = eval_ghat_row_from_20(lane, xtmp + 20, h1, h7);
                  const double d_ev = gl - gr;
                  const int m0 = a0_mode_fast(lane);
                  const int m1 = a1_mode_fast(lane);
                  rhs_cur[c][m0] = colless1_fma(COLLESS1_C0 * dv10_dx10, d_ev, rhs_cur[c][m0]);
                  rhs_cur[c][m1] = colless1_fma(-COLLESS1_C1 * dv10_dx10, gr + gl, rhs_cur[c][m1]);
                  const int m2 = a2_mode_fast(lane);
                  if (m2 >= 0) {
                    rhs_cur[c][m2] = colless1_fma(COLLESS1_C2 * dv10_dx10, d_ev, rhs_cur[c][m2]);
                  }
                }
                if (lane == 0) {
                  cfl_cur[c] = fabs(
                    COLLESS1_SURFX_CFL * dv10_dx10 * jpos_c_inv * (COLLESS1_SQRT3 * h1 * jvx_inv)
                  );
                }
                fast_syncwarp();
              }
            }
          }

          // A3. Scatter lower vz face (iz - 1 | iz) carried in vz_flux[c] / vz_cfl[c].
          if (iz > 0) {
            const uint8_t vzf = vz_flags[c];
            if (vzf & 2u) {
              const double dvz = geo.rdx[3];
              const int s0 = __ldg(&ro_pm_s_1x[2][lane]);
              const int m0 = __ldg(&ro_pm_m_1x[2][lane]);
              const double pf_l0 = (m0 == 0) ? COLLESS1_C0 :
                                               ((m0 == 1) ? -COLLESS1_C1 : COLLESS1_C2);
              rhs_cur[c][lane] = colless1_fma(pf_l0, dvz * vz_flux[c][s0], rhs_cur[c][lane]);
              if (lane < 16) {
                const int s1 = __ldg(&ro_pm_s_1x[2][lane + 32]);
                const int m1 = __ldg(&ro_pm_m_1x[2][lane + 32]);
                const double pf_l1 = (m1 == 0) ? COLLESS1_C0 :
                                                 ((m1 == 1) ? -COLLESS1_C1 : COLLESS1_C2);
                rhs_cur[c][lane + 32] =
                  colless1_fma(pf_l1, dvz * vz_flux[c][s1], rhs_cur[c][lane + 32]);
              }
            }
            if ((vzf & 4u) && lane == 0) {
              cfl_cur[c] += vz_cfl[c];
            }
            fast_syncwarp();
          }
        }

        // A4. Pure-modal 1D 3x3 E_vol + B_vol (reads fc directly from fin_slab[cur][c]).
        // For identity C0-linear velocity maps, jacob_vel[d*3] == jacob_vel_surf[d*4].
        if (!(fc0_abs < geo.skip_thresh_scaled)) {
          const double *qmem_c = qmem ? (qmem + ridx_1d(geo.ca, tile_meta[7]) * (long)qmem_nc) :
                                        nullptr;
          add_conf_nodal_eb_vol_fast(
            geo, lane, tile_meta[4] != 0, em_nodal, qmem_c, hamil_d, jxy_tbl[8 + px],
            jxy_tbl[16 + py], slice_j[cur][1], jxy_tbl[px], jxy_tbl[4 + py], slice_j[cur][0], fc,
            wbuf, rhs_cur[c]
          );
        }
      }
    }
    __syncthreads(); // B1: publishes rhs_cur, cfl_cur, fin_slab[nxt], slice_j[nxt].

    // -------------------------------------------------------------------------
    // Stage B (row py = warp_id) -> B2: Disjoint vx pencils on fin_slab[cur].
    // -------------------------------------------------------------------------
    if (warp_id < tile_meta[3]) {
      const int py = warp_id;
      const bool has_B_vx = ((tile_meta[4] & 6) != 0);
      fused_slab_pencil_xy(
        0, geo, lane, has_B_vx, tile_meta[7], tile_meta[0], tile_meta[1] + py, i3, tile_meta[0],
        tile_meta[2], py << 2, 1, jxy_tbl[16 + py], jxy_tbl[20 + py], slice_j[cur][1],
        slice_j[cur][2], jxy_tbl + 24, em_nodal, hamil, hamil_nc, fin, fin_nc, fin_slab[cur], wbuf,
        pmeta_buf[warp_id], &p_fin_base_buf[warp_id], rhs_cur, cfl_cur
      );
    }
    __syncthreads(); // B2: publishes vx-pencil updates to rhs_cur & cfl_cur.

    // -------------------------------------------------------------------------
    // Stage C (col px = warp_id): Disjoint vy pencils on fin_slab[cur].
    // Shares identical col px = warp_id ownership with Stage D (no B3 needed).
    // -------------------------------------------------------------------------
    if (warp_id < tile_meta[2]) {
      const int px = warp_id;
      const bool has_B_vy = ((tile_meta[4] & 5) != 0);
      fused_slab_pencil_xy(
        1, geo, lane, has_B_vy, tile_meta[7], tile_meta[0] + px, tile_meta[1], i3, tile_meta[1],
        tile_meta[3], px, COLLESS1_FUSED_TX, jxy_tbl[8 + px], jxy_tbl[12 + px], slice_j[cur][1],
        slice_j[cur][2], jxy_tbl + 28, em_nodal, hamil, hamil_nc, fin, fin_nc, fin_slab[cur], wbuf,
        pmeta_buf[warp_id], &p_fin_base_buf[warp_id], rhs_cur, cfl_cur
      );
    }

    // -------------------------------------------------------------------------
    // Stage D (col px = warp_id) -> B4:
    //   Upper vz face (iz | iz+1) purely from fin_slab[cur] & fin_slab[nxt],
    //   saving vz_flux/vz_cfl/vz_flags for iz+1, then coalesced writeback of
    //   rhs_cur[c] -> rhs and cfl_cur[c] -> cflrate.
    // -------------------------------------------------------------------------
    if (warp_id < tile_meta[2]) {
      const int px = warp_id;
      const int i1 = tile_meta[0] + px;
      const bool has_B_vz = ((tile_meta[4] & 3) != 0);
      const double dvz = geo.rdx[3];

#pragma unroll 1
      for (int py = 0; py < tile_meta[3]; ++py) {
        const int c = px + (py << 2);
        const int i2 = tile_meta[1] + py;
        const long pidx = ridx_4d(geo.pa, tile_meta[7], i1, i2, i3);

        if (iz + 1 < tile_meta[5]) {
          const double *fc_l = fin_slab[cur][c];
          const double *fc_r = fin_slab[nxt][c];
          const bool s_cur = (fabs(fc_l[0]) < geo.skip_thresh_scaled);
          const bool s_nxt = (fabs(fc_r[0]) < geo.skip_thresh_scaled);
          const bool s_prev = (iz > 0) && ((vz_flags[c] & 1u) != 0u);

          bool active_l = true;
          bool active_r = true;
          bool active_cfl = true;
          if (geo.skip_thresh_scaled > 0.0) {
            active_l = (iz == 0) ? !(s_cur && s_nxt) : !(s_prev && s_cur && s_nxt);
            active_cfl = !(s_cur && s_nxt);
            if (iz + 1 == tile_meta[5] - 1) {
              active_r = !(s_cur && s_nxt);
            } else if (s_cur && s_nxt) {
              const double f_n2 = fabs(fin[(pidx + 2 * geo.pa[4]) * (long)fin_nc]);
              active_r = !(f_n2 < geo.skip_thresh_scaled);
            }
          }

          if (active_l || active_r || active_cfl) {
            trace_cell_from_smem(2, lane, fc_l, nullptr, wbuf);
            trace_cell_from_smem(2, lane, fc_r, wbuf + 20, nullptr);
            if (lane == 0) {
              wbuf[128] = 0.5 * jxy_tbl[8 + px] * jxy_tbl[16 + py];
              if (has_B_vz) {
                const double *hamil_p = hamil + ridx_3d(geo.ha, i1, i2, i3) * (long)hamil_nc;
                const double jvs_x = jxy_tbl[8 + px];
                const double jvs_x_inv = jxy_tbl[12 + px];
                const double jvs_y = jxy_tbl[16 + py];
                const double jvs_y_inv = jxy_tbl[20 + py];
                wbuf[129] =
                  colless1_safe_dh_term(geo.rdx[1], jvs_x, jvs_x_inv, hamil_p[1], COLLESS1_DH_LIN);
                wbuf[130] = colless1_safe_dh_term(
                  geo.rdx[1], jvs_x, jvs_x_inv, hamil_p[7], COLLESS1_D1_GL4_0
                );
                wbuf[131] = colless1_safe_dh_term(
                  geo.rdx[1], jvs_x, jvs_x_inv, hamil_p[7], COLLESS1_D1_GL4_1
                );
                wbuf[132] =
                  colless1_safe_dh_term(-geo.rdx[2], jvs_y, jvs_y_inv, hamil_p[2], COLLESS1_DH_LIN);
                wbuf[133] = colless1_safe_dh_term(
                  -geo.rdx[2], jvs_y, jvs_y_inv, hamil_p[8], COLLESS1_D1_GL4_0
                );
                wbuf[134] = colless1_safe_dh_term(
                  -geo.rdx[2], jvs_y, jvs_y_inv, hamil_p[8], COLLESS1_D1_GL4_1
                );
              } else {
                wbuf[129] = 0.0;
                wbuf[130] = 0.0;
                wbuf[131] = 0.0;
                wbuf[132] = 0.0;
                wbuf[133] = 0.0;
                wbuf[134] = 0.0;
              }
            }
            fast_syncwarp();

            const double alpha_max =
              eval_ho_lax_face_ortho(2, lane, has_B_vz, (active_l || active_r), em_nodal, wbuf);

            if (active_l) {
              const int s0 = __ldg(&ro_pm_s_1x[2][lane]);
              const int m0 = __ldg(&ro_pm_m_1x[2][lane]);
              const double pf_r0 = (m0 == 0) ? COLLESS1_C0 :
                                               ((m0 == 1) ? COLLESS1_C1 : COLLESS1_C2);
              rhs_cur[c][lane] = colless1_fma(-pf_r0, dvz * wbuf[40 + s0], rhs_cur[c][lane]);
              if (lane < 16) {
                const int mode1 = lane + 32;
                const int s1 = __ldg(&ro_pm_s_1x[2][mode1]);
                const int m1 = __ldg(&ro_pm_m_1x[2][mode1]);
                const double pf_r1 = (m1 == 0) ? COLLESS1_C0 :
                                                 ((m1 == 1) ? COLLESS1_C1 : COLLESS1_C2);
                rhs_cur[c][mode1] = colless1_fma(-pf_r1, dvz * wbuf[40 + s1], rhs_cur[c][mode1]);
              }
            }
            if (active_r && lane < 20) {
              vz_flux[c][lane] = wbuf[40 + lane];
            }
            if (lane == 0) {
              double cfl_vz = 0.0;
              if (active_cfl) {
                const double jmin = slice_j[nxt][3];
                cfl_vz = colless1_safe_cfl(dvz, alpha_max, jmin);
              }
              vz_cfl[c] = cfl_vz;
              vz_flags[c] =
                (uint8_t)((s_cur ? 1u : 0u) | (active_r ? 2u : 0u) | (active_cfl ? 4u : 0u));
            }
            fast_syncwarp();
          } else {
            // Sync before lane 0 overwrites vz_flags[c] (read above for s_prev).
            fast_syncwarp();
            if (lane == 0) {
              vz_cfl[c] = 0.0;
              vz_flags[c] = (uint8_t)(s_cur ? 1u : 0u);
            }
            fast_syncwarp();
          }
        }

        // Coalesced writeback of completed slice iz cell c to global rhs & cflrate.
        const long ridx = ridx_4d(geo.ra, tile_meta[7], i1, i2, i3);
        double *rhs_d = rhs + ridx * (long)rhs_nc;
        if (geo.overwrite_rhs) {
          rhs_d[lane] = rhs_cur[c][lane];
          if (lane < 16) {
            rhs_d[lane + 32] = rhs_cur[c][lane + 32];
          }
        } else {
          rhs_d[lane] += rhs_cur[c][lane];
          if (lane < 16) {
            rhs_d[lane + 32] += rhs_cur[c][lane + 32];
          }
        }
        if (lane == 0) {
          double *cfl_d = cflrate + pidx * (long)cfl_nc;
          if (geo.overwrite_cflrate) {
            cfl_d[0] = cfl_cur[c];
          } else {
            cfl_d[0] += cfl_cur[c];
          }
        }
      }
    }
    __syncthreads(); // B4: protects fin_slab[cur] & slice_j[cur] before iz+1 Stage A.
  }

  // ---------------------------------------------------------------------------
  // Phase E: CTA-level M1i reduction & atomicAdd.
  // ---------------------------------------------------------------------------
  if (m1i_out && warp_id == 0 && lane < 9) {
    const long cidx_pe = ridx_1d(geo.ca, tile_meta[7]);
    const double sum =
      m1i_warp[0][lane] + m1i_warp[1][lane] + m1i_warp[2][lane] + m1i_warp[3][lane];
    atomicAdd(&m1i_out[cidx_pe * (long)m1i_nc + lane], sum);
  }
}

} // namespace

extern "C" {

bool
gkyl_dg_vlasov_colless_1x3v_p2_supported(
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
  // Velocity directions must have zero-flux boundary conditions on both ends.
  for (int d = 1; d < 4; ++d) {
    if (!zero_flux_flags[d] || !zero_flux_flags[d + 4]) {
      return false;
    }
  }
  return true;
}

void
gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *vel_flux_surf
)
{
  assert(
    inp && inp->phase_grid && inp->conf_range && inp->vel_range && inp->hamil_range &&
    inp->phase_range
  );
  assert(inp->jacob_vel_surf && inp->hamil && fin && cflrate && vel_flux_surf);
  assert(!(inp->has_E || inp->has_B) || inp->qmem);
  if (inp->phase_range->volume <= 0) {
    return;
  }

  const struct colless_1x3v_geom geo = build_colless_1x3v_geom(inp);
  assert(geo.volume <= UINT32_MAX);
  const long blocks_needed = (geo.volume - 1) / COLLESS1_WARPS_PER_BLOCK + 1;
  assert(blocks_needed <= INT_MAX);

  dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu_kernel<<<
    (unsigned)blocks_needed, COLLESS1_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)inp->jacob_vel_surf->data,
    (int)(inp->jacob_vel_surf->esznc / sizeof(double)), (const double *)inp->hamil->data,
    (int)(inp->hamil->esznc / sizeof(double)),
    inp->qmem ? (const double *)inp->qmem->data : nullptr,
    inp->qmem ? (int)(inp->qmem->esznc / sizeof(double)) : 0, (const double *)fin->data,
    (int)(fin->esznc / sizeof(double)), (double *)cflrate->data,
    (int)(cflrate->esznc / sizeof(double)), (double *)vel_flux_surf->data,
    (int)(vel_flux_surf->esznc / sizeof(double))
  );
}

void
gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
  const struct gkyl_array *vel_flux_surf, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(
    inp && inp->phase_grid && inp->conf_range && inp->vel_range && inp->hamil_range &&
    inp->phase_range
  );
  assert(inp->jacob_pos && inp->jacob_vel && inp->hamil && vel_flux_surf && fin && cflrate && rhs);
  assert(!(inp->has_E || inp->has_B) || inp->qmem);
  if (inp->phase_range->volume <= 0) {
    return;
  }

  const struct colless_1x3v_geom geo = build_colless_1x3v_geom(inp);
  assert(geo.volume <= UINT32_MAX);
  const long blocks_needed = (geo.volume - 1) / COLLESS1_WARPS_PER_BLOCK + 1;
  assert(blocks_needed <= INT_MAX);

  dg_vlasov_colless_1x3v_p2_hyper_dg_cu_kernel<<<
    (unsigned)blocks_needed, COLLESS1_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)inp->jacob_pos->data, (int)(inp->jacob_pos->esznc / sizeof(double)),
    (const double *)inp->jacob_vel->data, (int)(inp->jacob_vel->esznc / sizeof(double)),
    (const double *)inp->hamil->data, (int)(inp->hamil->esznc / sizeof(double)),
    inp->qmem ? (const double *)inp->qmem->data : nullptr,
    inp->qmem ? (int)(inp->qmem->esznc / sizeof(double)) : 0, (const double *)vel_flux_surf->data,
    (int)(vel_flux_surf->esznc / sizeof(double)), (const double *)fin->data,
    (int)(fin->esznc / sizeof(double)), (double *)cflrate->data,
    (int)(cflrate->esznc / sizeof(double)), (double *)rhs->data, (int)(rhs->esznc / sizeof(double))
  );
}

void
gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(
  const struct gkyl_dg_vlasov_colless_1x3v_p2_inp *inp, const struct gkyl_array *fin,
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
    assert(m1i_out->ncomp >= 9);
    gkyl_array_clear_range(m1i_out, 0.0, inp->conf_range);
  }

  const struct colless_1x3v_geom geo = build_colless_1x3v_geom(inp);
  const int nx = geo.up[0] - geo.lo[0] + 1;
  const int nvx = geo.up[1] - geo.lo[1] + 1;
  const int nvy = geo.up[2] - geo.lo[2] + 1;
  const int ntiles_x = (nvx + COLLESS1_FUSED_TX - 1) / COLLESS1_FUSED_TX;
  const int ntiles_y = (nvy + COLLESS1_FUSED_TY - 1) / COLLESS1_FUSED_TY;
  const long ntiles_v = (long)ntiles_x * (long)ntiles_y;
  const long total_blocks = (long)nx * ntiles_v;
  assert(nx > 0 && ntiles_v > 0 && ntiles_v <= INT_MAX && total_blocks <= INT_MAX);

  dg_vlasov_colless_1x3v_p2_fused_cu_kernel<<<
    (unsigned)total_blocks, COLLESS1_FUSED_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, ntiles_x, (int)ntiles_v, (const double *)inp->jacob_pos->data,
    (int)(inp->jacob_pos->esznc / sizeof(double)), (const double *)inp->jacob_vel->data,
    (int)(inp->jacob_vel->esznc / sizeof(double)), (const double *)inp->jacob_vel_surf->data,
    (int)(inp->jacob_vel_surf->esznc / sizeof(double)), (const double *)inp->hamil->data,
    (int)(inp->hamil->esznc / sizeof(double)),
    inp->qmem ? (const double *)inp->qmem->data : nullptr,
    inp->qmem ? (int)(inp->qmem->esznc / sizeof(double)) : 0, (const double *)fin->data,
    (int)(fin->esznc / sizeof(double)), (double *)cflrate->data,
    (int)(cflrate->esznc / sizeof(double)), (double *)rhs->data, (int)(rhs->esznc / sizeof(double)),
    m1i_out ? (double *)m1i_out->data : nullptr,
    m1i_out ? (int)(m1i_out->esznc / sizeof(double)) : 0
  );
}

} // extern "C"
