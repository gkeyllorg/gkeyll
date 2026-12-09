/* -*- c++ -*- */

// Fused 3x2v p1 (serendipity conf, gkhybrid phase) electrostatic gyrokinetic collisionless
// RHS + CFL + on-the-fly boundary-flux GPU kernels (-rdc=false, STACK:0, zero flux_surf).
//
// Design overview:
//   - Conf-nodal 8-lane cooperation: 1 warp (32 threads) processes 4 adjacent stride-1 mu cells
//     simultaneously (8 lanes per cell, bit-order q = (ix<<2)|(iy<<1)|iz matching GL2 conf nodes).
//   - Multiply-free 3-stage Walsh-Hadamard transform (WHT) in registers converts 48 phase modes
//     into 6 velocity modes per conf node q, eliminating 48-component per-thread register arrays.
//   - One CTA (128 threads = 4 warps) owns 1 conf cell (ix,iy,iz) and a (Tvpar=8, Tmu=4) velocity
//     tile. Phase 0 precomputes all conf volume, conf surface (6 faces), and vpar surface tables
//     into SMEM (hoisting all FP64 divisions out of velocity loops). Phase 1 loads the (Tvpar+2,Tmu)
//     center distribution slab into bank-conflict-free SMEM f_center[10][6][4][8] via coalesced
//     double2 loads. After a single __syncthreads(), Phase 2 computes volume, x/y/z surface (with
//     side=0 lower and side=1 upper executing in lockstep, 1-shuffle scatter), and vpar surface
//     (zero global reads, zero shuffles), accumulates exact interleaved CFL, runs one final
//     inverse WHT, and writes rhs via coalesced double2 stores.
//   - Companion on-the-fly bflux kernel shares the exact conf-face evaluator, loads fin_skin and
//     fin_ghost into registers before any write (100% alias-safe for fin == rhs), and writes both
//     rhs_out[ghost_r] and optional flux_copy_out[ghost_nosub_r] in a single pass.

#include <atomic>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_gk_collisionless_fused_3x2v_priv.h>
}

namespace
{

// Strict-FP FMA guard: honors USE_STRICT_FP=1 (-DGKYL_FP_CONTRACT_OFF --fmad=false).
__device__ __forceinline__ double
gk_cless_fma(double a, double b, double c)
{
#ifdef GKYL_FP_CONTRACT_OFF
  return (a * b) + c;
#else
  return fma(a, b, c);
#endif
}

// Compile-time geometry / quadrature constants (full IEEE-754 FP64 precision).
static constexpr double K_INV_SQRT2 = 0.70710678118654752440084436210485;
static constexpr double K_SQRT3 = 1.7320508075688772935274463415059;
static constexpr double K_INV_SQRT3 = 0.57735026918962576450914878050196;
static constexpr double K_HALF_SQRT3 = 0.86602540378443864676372317075294;
static constexpr double K_INV_SQRT5 = 0.44721359549995793928183473374626;
static constexpr double K_HALF_SQRT5 = 1.1180339887498948482045868343656;
static constexpr double K_SQRT8 = 2.8284271247461900976033774484194;
static constexpr double K_INV_SQRT8 = 0.35355339059327376220042218105242;
static constexpr double K_SQRT15 = 3.8729833462074168851792653997824;
static constexpr double K_HALF_SQRT15 = 1.9364916731037084425896326998912;
static constexpr double K_2_OVER_SQRT15 = 0.51639777949432225135723538663765;
static constexpr double K_SQRT_2_OVER_3 = 0.81649658092772603273242802490196;
static constexpr double K_SQRT_3_OVER_2 = 1.2247448713915890490986420373529;

// Face extrapolation / 1-shuffle scatter weights: (1 +- sqrt(3)) / 2 and direct face collapse sqrt(3/8).
static constexpr double K_C_NEAR = 1.3660254037844386467637231707529;
static constexpr double K_C_FAR = -0.36602540378443864676372317075294;
static constexpr double K_SQRT_3_OVER_8 = 0.61237243569579452454932101867647;

// Velocity GL3 x GL2 evaluation & projection constants (factor of 0.5 folded into N2M_H constants).
static constexpr double K_VP_S1_X2 = 1.3416407864998738178455042012388; // 3 / sqrt(5)
static constexpr double K_VP_S2_OUT_X2 = 0.89442719099991587856366946749251; // 2 / sqrt(5)
static constexpr double K_VP_S2_MID_X2 = -1.1180339887498948482045868343656; // -sqrt(5) / 2
static constexpr double K_N2M_0_OUT_H = 5.0 / 36.0;
static constexpr double K_N2M_0_MID_H = 2.0 / 9.0;
static constexpr double K_N2M_1_H = 0.18633899812498247470076447239427; // sqrt(5) / 12
static constexpr double K_N2M_2_H = 0.12422599874998831646717631492951; // sqrt(5) / 18

static constexpr int K_TVPAR = 8;
static constexpr int K_TMU = 4;
static constexpr int K_BLOCK_THREADS = 128; // 4 warps = 16 8-lane groups (4 mu cells/warp)
static constexpr int K_IO_STRIDE = 48; // 48 doubles/cell with XOR pair swizzle => 0 bank conflicts
static constexpr int K_IO_STRIDE_D2 = K_IO_STRIDE / 2;

// Bit-order conf index b = (ex<<2)|(ey<<1)|ez -> Gkeyll 3D serendipity p1 mode index.
__constant__ static const int C_M_OF_B[8] = {0, 3, 2, 6, 1, 5, 4, 7};

// Packed 6-byte phase mode LUT per conf bit-order q (byte v = C_P_LANE[v][q], v=0..5).
// Loaded once into a register to avoid LDC/LDG table traffic inside WHT & face-collapse loops.
__constant__ static const uint64_t C_P_PACKED[8] = {
  0x000024200f050400ull, // q=0: {0, 4, 5, 15, 32, 36}
  0x00002a23190e0b03ull, // q=1: {3, 11, 14, 25, 35, 42}
  0x00002922180d0a02ull, // q=2: {2, 10, 13, 24, 34, 41}
  0x00002e271e161308ull, // q=3: {8, 19, 22, 30, 39, 46}
  0x00002821170c0901ull, // q=4: {1, 9, 12, 23, 33, 40}
  0x00002d261d151207ull, // q=5: {7, 18, 21, 29, 38, 45}
  0x00002c251c141106ull, // q=6: {6, 17, 20, 28, 37, 44}
  0x00002f2b1f1b1a10ull // q=7: {16, 26, 27, 31, 43, 47}
};

__device__ __forceinline__ int
unpack_p_lane(uint64_t packed, int v)
{
  return (int)((packed >> (8 * v)) & 0xffu);
}

// Flat 3D and 5D linear-index descriptors copied by value in kernel arguments.
struct gk_ridx3_desc {
  long ac[4];
};

struct gk_ridx5_desc {
  long ac[6];
};

struct gk_ridx2_desc {
  long ac[3];
};

__device__ __forceinline__ long
eval_ridx3(const gk_ridx3_desc &r, int ix, int iy, int iz)
{
  return (r.ac[0] + ix * r.ac[1]) + (iy * r.ac[2] + iz * r.ac[3]);
}

__device__ __forceinline__ long
eval_ridx5(const gk_ridx5_desc &r, int ix, int iy, int iz, int ivp, int imu)
{
  return (r.ac[0] + ix * r.ac[1]) + (iy * r.ac[2] + iz * r.ac[3]) + (ivp * r.ac[4] + imu * r.ac[5]);
}

__device__ __forceinline__ long
eval_ridx2(const gk_ridx2_desc &r, int ivp, int imu)
{
  return r.ac[0] + (ivp * r.ac[1] + imu * r.ac[2]);
}

// Warp-uniform predicate barrier: tells sm_70..89 ptxas all 32 lanes take the branch identically,
// eliminating CALL $__cuda_sm70_shflsync_bfly_p and warpsync stubs on A100 (sm_80).
__device__ __forceinline__ bool
warp_uniform(bool cond)
{
  return __all_sync(0xffffffffu, cond) != 0;
}

// Split-int64 shuffle helpers: native 1-cycle SHFL.BFLY/IDX across sm_75..120.
__device__ __forceinline__ double
shfl_xor_f64(unsigned mask, double v, int lane_mask)
{
  int lo = __shfl_xor_sync(mask, __double2loint(v), lane_mask);
  int hi = __shfl_xor_sync(mask, __double2hiint(v), lane_mask);
  return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double
shfl_f64(unsigned mask, double v, int src_lane)
{
  int lo = __shfl_sync(mask, __double2loint(v), src_lane);
  int hi = __shfl_sync(mask, __double2hiint(v), src_lane);
  return __hiloint2double(hi, lo);
}

// Forward 3-stage Walsh-Hadamard transform (modal in bit-order b -> scaled nodal U[q] = sqrt(8)*u(xi_q)).
// Uses sign-bit XOR on the subtract side (1 DADD per stage, 0 FSEL, full-warp 0xffffffffu convergent).
__device__ __forceinline__ double
wht_fwd_8(double v, int q)
{
#pragma unroll
  for (int bit = 1; bit <= 4; bit <<= 1) {
    int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), bit);
    int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), bit);
    if ((q & bit) == 0) {
      hi ^= (int)0x80000000u;
    }
    v += __hiloint2double(hi, lo);
  }
  return v;
}

// Forward 2-stage tangential 2D Walsh-Hadamard transform (face modes -> pointwise GL2 face nodes).
// Runs in parallel across both sides (lo face on side==0, hi face on side==1) with mask=0xffffffffu.
__device__ __forceinline__ double
wht_fwd_2d(double v, int q, int t_bit0, int t_bit1)
{
  {
    int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), t_bit0);
    int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), t_bit0);
    if ((q & t_bit0) == 0) {
      hi ^= (int)0x80000000u;
    }
    v += __hiloint2double(hi, lo);
  }
  {
    int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), t_bit1);
    int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), t_bit1);
    if ((q & t_bit1) == 0) {
      hi ^= (int)0x80000000u;
    }
    v += __hiloint2double(hi, lo);
  }
  return v;
}

// Inverse 3-stage Walsh-Hadamard transform (R[q] -> 8 * modal in bit-order b; caller scales by 0.125).
__device__ __forceinline__ double
wht_inv_8_unscaled(double v, int b)
{
#pragma unroll
  for (int bit = 1; bit <= 4; bit <<= 1) {
    int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), bit);
    int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), bit);
    if ((b & bit) != 0) {
      hi ^= (int)0x80000000u;
    }
    v += __hiloint2double(hi, lo);
  }
  return v;
}

// Load full 8-mode conf array and return true pointwise value at GL2 node q (all 32 lanes active).
__device__ __forceinline__ double
load_conf_full_nodal(const double *ptr, int q)
{
  double u_b = ptr[C_M_OF_B[q]];
  return wht_fwd_8(u_b, q) * K_INV_SQRT8;
}

// Load axisymmetric conf array (modes {0,1,3,5} => bit indices {0,1,4,5}, y-modes zeroed to match Maxima).
// All 32 lanes active so 0xffffffffu shuffle never outlines on sm_80.
__device__ __forceinline__ double
load_conf_axisym_nodal(const double *ptr, int q)
{
  double u_b = (q & 2) ? 0.0 : ptr[C_M_OF_B[q]];
  return wht_fwd_8(u_b, q) * K_INV_SQRT8;
}

// Conf derivatives d/dx_d at GL2 node q for a pointwise conf-nodal field u_q (all 32 lanes active).
__device__ __forceinline__ double
conf_deriv_d(double u_q, int q, int bit_d, double s_rd2)
{
  double other = shfl_xor_f64(0xffffffffu, u_q, bit_d);
  double diff = (q & bit_d) ? (u_q - other) : (other - u_q);
  return s_rd2 * diff;
}

// Warp-collective coalesced raw modal load of n_valid (1..4) contiguous stride-1 mu cells from
// `base_ptr` (pointing at cell g=0) into warp-private SMEM s_io_warp[4][48] with XOR pair swizzle
// (ck ^ (cg & 3)) so all 4 groups access distinct SMEM banks (0 bank conflicts, 48 doubles/cell).
__device__ __forceinline__ void
warp_load_4cells_raw_to_smem(const double *base_ptr, int n_valid, int lane, double *s_io_warp)
{
  const double2 *src_d2 = reinterpret_cast<const double2 *>(base_ptr);
  double2 *dst_d2 = reinterpret_cast<double2 *>(s_io_warp);
  const int n_d2 = n_valid * 24;
  if (n_valid == 4) {
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
      int t = lane + 32 * iter;
      double2 val = src_d2[t];
      int cg = (t >= 48) ? ((t >= 72) ? 3 : 2) : ((t >= 24) ? 1 : 0);
      int ck = t - cg * 24;
      dst_d2[cg * K_IO_STRIDE_D2 + (ck ^ (cg & 3))] = val;
    }
  } else {
    for (int t = lane; t < n_d2; t += 32) {
      double2 val = src_d2[t];
      int cg = t / 24;
      int ck = t - cg * 24;
      dst_d2[cg * K_IO_STRIDE_D2 + (ck ^ (cg & 3))] = val;
    }
  }
  __syncwarp();
}

// Warp-collective coalesced load + forward WHT into per-lane f_out[6]
// (true nodal value = scaled / sqrt(8) when SCALE_TRUE=true, else scaled by sqrt(8)).
// All 32 lanes execute the WHT unconditionally (inactive g >= n_valid lanes feed 0.0) so full-warp
// __shfl_xor_sync(0xffffffffu, ...) is 100% warp-convergent on partial mu tiles.
template <bool SCALE_TRUE>
__device__ __forceinline__ void
warp_load_4cells_nodal(
  const double *base_ptr, int n_valid, int lane, int g, int q, double *s_io_warp, double f_out[6]
)
{
  warp_load_4cells_raw_to_smem(base_ptr, n_valid, lane, s_io_warp);

  const double *cell_s = s_io_warp + g * K_IO_STRIDE;
  const int swz = (g & 3) << 1;
  const uint64_t p_idx = C_P_PACKED[q];
#pragma unroll
  for (int v = 0; v < 6; ++v) {
    double raw = (g < n_valid) ? cell_s[unpack_p_lane(p_idx, v) ^ swz] : 0.0;
    double u = wht_fwd_8(raw, q);
    f_out[v] = SCALE_TRUE ? (u * K_INV_SQRT8) : u;
  }
  __syncwarp();
}

// Warp-collective load + direct modal-to-face collapse into `face_out[6]` (caller runs 2D WHT
// once across both faces simultaneously; cuts neighbor FP64 3x and SHFL 4x!).
//   sigma = +K_SQRT_3_OVER_8 for xi_d = +1 face; -K_SQRT_3_OVER_8 for xi_d = -1 face.
__device__ __forceinline__ void
warp_load_4cells_collapse_face(
  const double *base_ptr, int n_valid, int lane, int g, uint64_t p_b0, uint64_t p_b1, double sigma,
  double *s_io_warp, bool write_lane, double face_out[6]
)
{
  warp_load_4cells_raw_to_smem(base_ptr, n_valid, lane, s_io_warp);

  if (write_lane && g < n_valid) {
    const double *cell_s = s_io_warp + g * K_IO_STRIDE;
    const int swz = (g & 3) << 1;
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      double m0 = cell_s[unpack_p_lane(p_b0, v) ^ swz];
      double m1 = cell_s[unpack_p_lane(p_b1, v) ^ swz];
      face_out[v] = gk_cless_fma(sigma, m1, K_INV_SQRT8 * m0);
    }
  }
  __syncwarp();
}

// Warp-collective inverse WHT + coalesced double2 store (overwrite or accumulate) of n_valid cells.
__device__ __forceinline__ void
warp_store_4cells_modal(
  double *base_ptr, double *copy_ptr, int n_valid, int lane, int g, int q, double scale,
  bool overwrite, double *s_io_warp, const double R[6]
)
{
  double *cell_s = s_io_warp + g * K_IO_STRIDE;
  const int swz = (g & 3) << 1;
  const uint64_t p_idx = C_P_PACKED[q];
#pragma unroll
  for (int v = 0; v < 6; ++v) {
    double m_b = wht_inv_8_unscaled(R[v], q) * scale;
    if (g < n_valid) {
      cell_s[unpack_p_lane(p_idx, v) ^ swz] = m_b;
    }
  }
  __syncwarp();

  double2 *dst_d2 = reinterpret_cast<double2 *>(base_ptr);
  double2 *cpy_d2 = reinterpret_cast<double2 *>(copy_ptr);
  const double2 *src_d2 = reinterpret_cast<const double2 *>(s_io_warp);
  const int n_d2 = n_valid * 24;
  if (n_valid == 4) {
#pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
      int t = lane + 32 * iter;
      int cg = (t >= 48) ? ((t >= 72) ? 3 : 2) : ((t >= 24) ? 1 : 0);
      int ck = t - cg * 24;
      double2 val = src_d2[cg * K_IO_STRIDE_D2 + (ck ^ (cg & 3))];
      if (!overwrite) {
        double2 cur = dst_d2[t];
        val.x += cur.x;
        val.y += cur.y;
      }
      dst_d2[t] = val;
      if (cpy_d2 != nullptr) {
        cpy_d2[t] = val;
      }
    }
  } else {
    for (int t = lane; t < n_d2; t += 32) {
      int cg = t / 24;
      int ck = t - cg * 24;
      double2 val = src_d2[cg * K_IO_STRIDE_D2 + (ck ^ (cg & 3))];
      if (!overwrite) {
        double2 cur = dst_d2[t];
        val.x += cur.x;
        val.y += cur.y;
      }
      dst_d2[t] = val;
      if (cpy_d2 != nullptr) {
        cpy_d2[t] = val;
      }
    }
  }
  __syncwarp();
}

// Compute conf-face precomputed scalars (c_par, c_curv, exb0, exbm) at the 4 tangential nodes s=0..3
// using all 32 lanes (4 independent 8-lane groups g=0..3, mask=0xffffffffu). Only lanes with
// `do_store && (q & bit_d) == 0` write the 4 entries (enabling simultaneous lo+hi faces in g=0,1!).
template <bool NO_BY, int DIR>
__device__ __forceinline__ void
precompute_conf_face_scalars(
  const double *phi_cell, const double *bmag_cell, bool edge_up,
  const struct gkyl_dg_surf_geom *dgs, const struct gkyl_gk_dg_surf_geom *gkdgs, double inv_q,
  double m_over_q, double rdx2, double rdy2, double rdz2, int q, bool do_store, double *out_c_par,
  double *out_c_curv, double *out_exb0, double *out_exbm
)
{
  constexpr int bit_d = (DIR == 0) ? 4 : ((DIR == 1) ? 2 : 1);
  constexpr int bit_t0 = (DIR == 0) ? 2 : 4;
  constexpr int bit_t1 = (DIR == 2) ? 2 : 1;
  const double rd2_t0 = (DIR == 0) ? rdy2 : rdx2;
  const double rd2_t1 = (DIR == 2) ? rdy2 : rdz2;

  const int side = (q & bit_d) ? 1 : 0;
  const int s = (DIR == 0) ? (q & 3) : ((DIR == 1) ? (((q >> 1) & 2) | (q & 1)) : (q >> 1));

  double dphi_t0 = 0.0, dphi_t1 = 0.0, db_t0 = 0.0, db_t1 = 0.0;
  if constexpr (!NO_BY) {
    double phi_q = load_conf_full_nodal(phi_cell, q);
    double bmag_q = load_conf_axisym_nodal(bmag_cell, q);
    double phi_o = shfl_xor_f64(0xffffffffu, phi_q, bit_d);
    double bmag_o = shfl_xor_f64(0xffffffffu, bmag_q, bit_d);
    // Face value: side==0 gets xi_d=-1 (edge_up=false) or xi_d=+1 (edge_up=true).
    double phi_f = edge_up ? gk_cless_fma(K_C_NEAR, phi_o, K_C_FAR * phi_q) :
                             gk_cless_fma(K_C_NEAR, phi_q, K_C_FAR * phi_o);
    double bmag_f = edge_up ? gk_cless_fma(K_C_NEAR, bmag_o, K_C_FAR * bmag_q) :
                              gk_cless_fma(K_C_NEAR, bmag_q, K_C_FAR * bmag_o);
    dphi_t0 = conf_deriv_d(phi_f, q, bit_t0, K_HALF_SQRT3 * rd2_t0);
    dphi_t1 = conf_deriv_d(phi_f, q, bit_t1, K_HALF_SQRT3 * rd2_t1);
    db_t0 = conf_deriv_d(bmag_f, q, bit_t0, K_HALF_SQRT3 * rd2_t0);
    db_t1 = conf_deriv_d(bmag_f, q, bit_t1, K_HALF_SQRT3 * rd2_t1);
  }

  if (do_store && side == 0) {
    double bmag_s = gkdgs[s].bmag;
    double jc_s = gkdgs[s].Jc;
    double inv_b_jc = 1.0 / (bmag_s * jc_s);
    double ae_over_b_jc = dgs[s].area_elem * inv_b_jc;

    if constexpr (DIR == 2) {
      out_c_par[s] = gkdgs[s].B3 * ae_over_b_jc;
    }
    if constexpr (!NO_BY) {
      out_c_curv[s] = m_over_q * gkdgs[s].normcurlbhat * ae_over_b_jc;
      double b0 = gkdgs[s].bhat.x[0];
      double b1 = gkdgs[s].bhat.x[1];
      double b2 = gkdgs[s].bhat.x[2];
      double e0, em;
      if constexpr (DIR == 0) {
        // bhat[1]*dH/dz - bhat[2]*dH/dy (t0=y, t1=z)
        e0 = gk_cless_fma(b1, dphi_t1, -b2 * dphi_t0);
        em = gk_cless_fma(b1, db_t1, -b2 * db_t0);
      } else if constexpr (DIR == 1) {
        // bhat[2]*dH/dx - bhat[0]*dH/dz (t0=x, t1=z)
        e0 = gk_cless_fma(b2, dphi_t0, -b0 * dphi_t1);
        em = gk_cless_fma(b2, db_t0, -b0 * db_t1);
      } else {
        // bhat[0]*dH/dy - bhat[1]*dH/dx (t0=x, t1=y)
        e0 = gk_cless_fma(b0, dphi_t1, -b1 * dphi_t0);
        em = gk_cless_fma(b0, db_t1, -b1 * db_t0);
      }
      out_exb0[s] = e0 * inv_b_jc;
      out_exbm[s] = em * (inv_q * inv_b_jc);
    }
  }
}

// Multiply 6-mode (vpar, mu) vector read from SMEM (`sm_fc[v][g][q]`) by
// (p0 + p1*xi_v + p2*P2(xi_v) + pm*xi_mu), accumulating straight into R[0..5] with 1-shuffle
// volume derivative scatter (bit_d, sign_scale). Eliminates both `f_sc[6]` and `g[6]` arrays!
template <bool HAS_P2, bool HAS_PM, int BIT_D>
__device__ __forceinline__ void
vol_contract_scatter_v6(
  bool valid_cell, double p0, double p1, double p2, double pm, double sign_sc,
  const double (&fc_row)[6][K_TMU][8], int g, int q, double R[6]
)
{
  double f0 = valid_cell ? fc_row[0][g][q] : 0.0;
  double f1 = valid_cell ? fc_row[1][g][q] : 0.0;
  double f2 = valid_cell ? fc_row[2][g][q] : 0.0;
  double f3 = valid_cell ? fc_row[3][g][q] : 0.0;
  double f4 = valid_cell ? fc_row[4][g][q] : 0.0;
  double f5 = valid_cell ? fc_row[5][g][q] : 0.0;

  double p1_s3 = p1 * K_INV_SQRT3;
  double p1_2s15 = p1 * K_2_OVER_SQRT15;
  double t0 = gk_cless_fma(p0, f0, p1_s3 * f1);
  double t1 = gk_cless_fma(p0, f1, gk_cless_fma(p1_s3, f0, p1_2s15 * f4));
  double t2 = gk_cless_fma(p0, f2, p1_s3 * f3);
  double t3 = gk_cless_fma(p0, f3, gk_cless_fma(p1_s3, f2, p1_2s15 * f5));
  double t4 = gk_cless_fma(p0, f4, p1_2s15 * f1);
  double t5 = gk_cless_fma(p0, f5, p1_2s15 * f3);

  if constexpr (HAS_P2) {
    double p2_s5 = p2 * K_INV_SQRT5;
    double p2_04 = p2 * 0.4;
    double p2_27 = p2 * (2.0 / 7.0);
    t0 = gk_cless_fma(p2_s5, f4, t0);
    t1 = gk_cless_fma(p2_04, f1, t1);
    t2 = gk_cless_fma(p2_s5, f5, t2);
    t3 = gk_cless_fma(p2_04, f3, t3);
    t4 = gk_cless_fma(p2_s5, f0, gk_cless_fma(p2_27, f4, t4));
    t5 = gk_cless_fma(p2_s5, f2, gk_cless_fma(p2_27, f5, t5));
  }
  if constexpr (HAS_PM) {
    double pm_s3 = pm * K_INV_SQRT3;
    t0 = gk_cless_fma(pm_s3, f2, t0);
    t1 = gk_cless_fma(pm_s3, f3, t1);
    t2 = gk_cless_fma(pm_s3, f0, t2);
    t3 = gk_cless_fma(pm_s3, f1, t3);
    t4 = gk_cless_fma(pm_s3, f5, t4);
    t5 = gk_cless_fma(pm_s3, f4, t5);
  }

  R[0] = gk_cless_fma(sign_sc, t0 + shfl_xor_f64(0xffffffffu, t0, BIT_D), R[0]);
  R[1] = gk_cless_fma(sign_sc, t1 + shfl_xor_f64(0xffffffffu, t1, BIT_D), R[1]);
  R[2] = gk_cless_fma(sign_sc, t2 + shfl_xor_f64(0xffffffffu, t2, BIT_D), R[2]);
  R[3] = gk_cless_fma(sign_sc, t3 + shfl_xor_f64(0xffffffffu, t3, BIT_D), R[3]);
  R[4] = gk_cless_fma(sign_sc, t4 + shfl_xor_f64(0xffffffffu, t4, BIT_D), R[4]);
  R[5] = gk_cless_fma(sign_sc, t5 + shfl_xor_f64(0xffffffffu, t5, BIT_D), R[5]);
}

// Evaluate upwind conf-face flux on 6 velocity quadrature nodes (2 mu x 3 vpar), project onto
// 6 velocity modes, and immediately perform 1-shuffle scatter into R[0..5].
// Uses exact 1-branch upwind selection (`flx = alpha * j_upw`, eliminating half of jl/jr evaluation
// plus javg/jjump/abs-jump ops) and hoists mu-independent alpha_vp[0..2] above the j_mu loop.
template <bool NO_BY>
__device__ __forceinline__ double
eval_and_scatter_conf_face_vel6(
  int dir, int bit_d, bool compute_flux, bool valid_mu, bool cf_is_left, double c_par,
  double c_curv, double exb0, double exbm, double a0_v, double dvp_v, double mu0_v, double dmu_v,
  double sc, const double *cf_smem, const double nb[6], double R[6]
)
{
  // Hoist mu-independent vpar part of alpha across both j_mu=0,1 nodes.
  double avp0 = 0.0, avp1 = 0.0, avp2 = 0.0;
  if constexpr (NO_BY) {
    if (dir == 2) {
      double mid = a0_v * c_par;
      double dlin = dvp_v * c_par;
      avp0 = mid - dlin;
      avp1 = mid;
      avp2 = mid + dlin;
    }
  } else {
    double vp0 = a0_v - dvp_v;
    double vp2 = a0_v + dvp_v;
    avp0 = (vp0 * vp0) * c_curv;
    avp1 = (a0_v * a0_v) * c_curv;
    avp2 = (vp2 * vp2) * c_curv;
    if (dir == 2) {
      avp0 = gk_cless_fma(vp0, c_par, avp0);
      avp1 = gk_cless_fma(a0_v, c_par, avp1);
      avp2 = gk_cless_fma(vp2, c_par, avp2);
    }
  }

  double cfl = 0.0;
  double m0_0 = 0.0, m1_0 = 0.0, m2_0 = 0.0;
  double m0_1 = 0.0, m1_1 = 0.0, m2_1 = 0.0;

#pragma unroll
  for (int j_mu = 0; j_mu < 2; ++j_mu) {
    double alpha_mu = 0.0;
    if constexpr (!NO_BY) {
      double mu_q = valid_mu ? ((j_mu == 0) ? (mu0_v - dmu_v) : (mu0_v + dmu_v)) : 0.0;
      alpha_mu = gk_cless_fma(mu_q, exbm, exb0);
    }

    double l_m0 = 0.0, l_m1 = 0.0, l_45 = 0.0;
    double r_m0 = 0.0, r_m1 = 0.0, r_45 = 0.0;
    if (compute_flux) {
      double sm_s = (j_mu == 0) ? -1.0 : 1.0;
      double c02 = gk_cless_fma(sm_s, cf_smem[2 * 32], cf_smem[0 * 32]);
      double c13 = gk_cless_fma(sm_s, cf_smem[3 * 32], cf_smem[1 * 32]);
      double c45 = gk_cless_fma(sm_s, cf_smem[5 * 32], cf_smem[4 * 32]);
      double n02 = gk_cless_fma(sm_s, nb[2], nb[0]);
      double n13 = gk_cless_fma(sm_s, nb[3], nb[1]);
      double n45 = gk_cless_fma(sm_s, nb[5], nb[4]);
      l_m0 = cf_is_left ? c02 : n02;
      l_m1 = K_VP_S1_X2 * (cf_is_left ? c13 : n13);
      l_45 = cf_is_left ? c45 : n45;
      r_m0 = cf_is_left ? n02 : c02;
      r_m1 = K_VP_S1_X2 * (cf_is_left ? n13 : c13);
      r_45 = cf_is_left ? n45 : c45;
    }

    double a0 = alpha_mu + avp0;
    double a1 = alpha_mu + avp1;
    double a2 = alpha_mu + avp2;
    cfl = fmax(fmax(fabs(a0), fabs(a1)), fmax(fabs(a2), cfl));

    if (compute_flux) {
      bool p0 = (a0 >= 0.0);
      double j0 =
        gk_cless_fma(K_VP_S2_OUT_X2, p0 ? l_45 : r_45, (p0 ? l_m0 : r_m0) - (p0 ? l_m1 : r_m1));
      double fn0 = a0 * j0;

      bool p1 = (a1 >= 0.0);
      double j1 = gk_cless_fma(K_VP_S2_MID_X2, p1 ? l_45 : r_45, p1 ? l_m0 : r_m0);
      double fn1 = a1 * j1;

      bool p2 = (a2 >= 0.0);
      double j2 =
        gk_cless_fma(K_VP_S2_OUT_X2, p2 ? l_45 : r_45, (p2 ? l_m0 : r_m0) + (p2 ? l_m1 : r_m1));
      double fn2 = a2 * j2;

      double s02 = fn0 + fn2;
      double tm0 = gk_cless_fma(K_N2M_0_OUT_H, s02, K_N2M_0_MID_H * fn1);
      double tm1 = K_N2M_1_H * (fn2 - fn0);
      double tm2 = K_N2M_2_H * gk_cless_fma(-2.0, fn1, s02);
      if (j_mu == 0) {
        m0_0 = tm0;
        m1_0 = tm1;
        m2_0 = tm2;
      } else {
        m0_1 = tm0;
        m1_1 = tm1;
        m2_1 = tm2;
      }
    }
  }

  // 1-shuffle scatter of all 6 velocity modes directly into R[0..5].
  auto scatter_one = [&](int v, double g_val) {
    double val = sc * g_val;
    double oth = shfl_xor_f64(0xffffffffu, val, bit_d);
    R[v] = gk_cless_fma(K_C_NEAR, val, gk_cless_fma(K_C_FAR, oth, R[v]));
  };
  scatter_one(0, m0_0 + m0_1);
  scatter_one(2, m0_1 - m0_0);
  scatter_one(1, m1_0 + m1_1);
  scatter_one(3, m1_1 - m1_0);
  scatter_one(4, m2_0 + m2_1);
  scatter_one(5, m2_1 - m2_0);
  return cfl;
}

// Flat kernel argument bundle for the fused collisionless advance kernel.
struct gk_cless_fused_3x2v_args {
  const double *phi;
  const double *bmag;
  const double *dcbB;
  const double *B3B;
  const double *biJB;
  const struct gkyl_dg_surf_geom *dgs[3];
  const struct gkyl_gk_dg_surf_geom *gkdgs[3];
  const struct gkyl_gk_dg_vol_geom *gkdgv;
  int dgs_ncomp[3];
  int gkdgs_ncomp[3];
  int gkdgv_ncomp;

  const double *vmap;
  const double *vmap_sq;
  const double *vmap_prime;
  int vmap_ncomp;
  int vmap_sq_ncomp;
  int vmap_prime_ncomp;

  const double *fin;
  double *cflrate;
  double *rhs;

  gk_ridx3_desc conf_r;
  gk_ridx3_desc dgg_r;
  gk_ridx3_desc gkdgg_r;
  gk_ridx2_desc vel_r;
  gk_ridx5_desc phase_r;

  int lower[5];
  int upper[5];
  int ncells[5];
  int ntiles_vpar;
  int ntiles_mu;

  double rdx2[4]; // 2/dx[0..3]
  double q;
  double m;
  double inv_q;
  double inv_m;
  double m_over_q;
  double scale_fac;

  uint8_t zero_flux_lo; // bit d => dir d lower edge is zero-flux
  uint8_t zero_flux_up; // bit d => dir d upper edge is zero-flux
  uint8_t phys_upper_cfl; // bit d => dir d local upper is physical global upper domain boundary
  uint8_t overwrite_rhs;
  uint8_t overwrite_cflrate;
};

// Shared-memory workspace for one CTA (1 conf cell x (K_TVPAR=8, K_TMU=4) vel tile).
template <bool NO_BY> struct gk_cless_fused_3x2v_smem {
  // Center distribution in true conf-nodal form: [iv_s=0..K_TVPAR+1][v=0..5][imu_l=0..3][q=0..7].
  // Stride on last 2 dims is 4*8 = 32 doubles -> 0 bank conflicts on LDS.64/STS.64.
  double f_center[K_TVPAR + 2][6][K_TMU][8];
  // Warp-private I/O staging buffers for coalesced double2 loads/stores (0 bank conflicts).
  double s_io[4][K_TMU * K_IO_STRIDE];

  // Conf volume tables (8 conf GL2 nodes):
  //   ES_NO_BY uses only vol_c_par_z, vol_p0, vol_pm.
  //   ES uses all 14 tables.
  double vol_c_par_z[8];
  double vol_p0[8];
  double vol_pm[8];
  double vol_c_curv[NO_BY ? 1 : 3][8];
  double vol_exb0[NO_BY ? 1 : 3][8];
  double vol_exbm[NO_BY ? 1 : 3][8];
  double vol_c0[NO_BY ? 1 : 8];
  double vol_cm[NO_BY ? 1 : 8];

  // Conf surface tables (side 0 = lo face, side 1 = hi face; 4 tangential nodes each):
  double surf_c_par_z[2][4];
  double surf_c_curv[NO_BY ? 1 : 3][2][4];
  double surf_exb0[NO_BY ? 1 : 3][2][4];
  double surf_exbm[NO_BY ? 1 : 3][2][4];

  // Vpar surface tables (8 conf GL2 nodes):
  double vp_p0[8];
  double vp_pm[8];
  double vp_c0[NO_BY ? 1 : 8];
  double vp_cm[NO_BY ? 1 : 8];

  // Compact 1D velocity-map tile cache (keeps total SMEM < 24.75 KiB -> 4 CTAs/SM on sm_120!).
  double a0[K_TVPAR];
  double a1[K_TVPAR];
  double dvp_gl3[K_TVPAR];
  double inv_dv[K_TVPAR];
  double inv_vmp_min_lo[K_TVPAR];
  double vp_lo[K_TVPAR + 1]; // [0..K_TVPAR] covers interior rows 0..K_TVPAR-1 plus upper neighbor
  double inv_vmp[K_TVPAR + 2]; // [0..K_TVPAR+1] covers lower halo, interior, upper halo
  double mu0[K_TMU];
  double mu1[K_TMU];
  double dmu[K_TMU];

  // CTA-uniform metadata staged in SMEM during Phase 0 so Phase 2 keeps zero Phase-0 ints/64b live.
  long loc_p0_base;
  int ivp_base;
  int n_mu_valid;
  uint32_t edge_flags;
};

// Decode 2D Morton-tiled (ix, iy) + iz from blockIdx.x for L2 locality on x/y neighbors.
__device__ __forceinline__ void
decode_conf_cell(int bid, int nx, int ny, int nz, int &ix_off, int &iy_off, int &iz_off)
{
  int xy_idx = bid / nz;
  iz_off = bid - xy_idx * nz;
  // Tile (ix, iy) in 4x4 blocks so x+-1 and y+-1 neighbors stay hot in L2, handling arbitrary nx, ny.
  constexpr int TX = 4;
  constexpr int TY = 4;
  int strip_y = xy_idx / (nx * TY);
  int rem_y = xy_idx - strip_y * (nx * TY);
  int y_base = strip_y * TY;
  int y_h = (y_base + TY <= ny) ? TY : (ny - y_base);
  int tx_id = rem_y / (TX * y_h);
  int rem_x = rem_y - tx_id * (TX * y_h);
  int x_base = tx_id * TX;
  int lx = rem_x / y_h;
  int ly = rem_x - lx * y_h;
  ix_off = x_base + lx;
  iy_off = y_base + ly;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define GK_CLESS_FUSED_BOUNDS __launch_bounds__(128, 4)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define GK_CLESS_FUSED_BOUNDS __launch_bounds__(128, 4)
#else
#define GK_CLESS_FUSED_BOUNDS __launch_bounds__(128, 4)
#endif

template <bool NO_BY>
__global__ static void GK_CLESS_FUSED_BOUNDS
gk_cless_fused_3x2v_ker(const gk_cless_fused_3x2v_args A)
{
  __shared__ gk_cless_fused_3x2v_smem<NO_BY> sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 3; // mu cell index within warp (0..3)
  const int q = lane & 7; // conf GL2 node index (0..7)

  int ix_off, iy_off, iz_off;
  decode_conf_cell((int)blockIdx.x, A.ncells[0], A.ncells[1], A.ncells[2], ix_off, iy_off, iz_off);
  const int ix = A.lower[0] + ix_off;
  const int iy = A.lower[1] + iy_off;
  const int iz = A.lower[2] + iz_off;

  const int vel_tile = (int)blockIdx.y;
  const int tvp_idx = vel_tile / A.ntiles_mu;
  const int tmu_idx = vel_tile - tvp_idx * A.ntiles_mu;
  const int ivp_base = A.lower[3] + tvp_idx * K_TVPAR;
  const int imu_base = A.lower[4] + tmu_idx * K_TMU;
  const int n_mu_valid = (imu_base + K_TMU <= A.upper[4] + 1) ? K_TMU : (A.upper[4] + 1 - imu_base);

  const long loc_conf = eval_ridx3(A.conf_r, ix, iy, iz);
  const double *phi_c = A.phi + loc_conf * 8;
  const double *bmag_c = A.bmag + loc_conf * 8;

  const bool at_lo_x = (ix == A.lower[0]);
  const bool at_up_x = (ix == A.upper[0]);
  const bool at_lo_y = (iy == A.lower[1]);
  const bool at_up_y = (iy == A.upper[1]);
  const bool at_lo_z = (iz == A.lower[2]);
  const bool at_up_z = (iz == A.upper[2]);

  // ---------------------------------------------------------------------------
  // Phase 0: Precompute conf volume, conf surface (6 faces, lo & hi in parallel
  //          via groups g=0,1), vpar surface, and 1D velocity-map tables using
  //          warp-uniform branches + full-warp 0xffffffffu shuffles (0 sm_80 CALLs).
  // ---------------------------------------------------------------------------
  if (warp_uniform(warp == 0)) {
    // Volume & vpar-surface tables (all 32 lanes run WHT; g == 0 writes SMEM).
    double phi_q = load_conf_full_nodal(phi_c, q);
    double bmag_q = load_conf_axisym_nodal(bmag_c, q);
    double dphi_z = conf_deriv_d(phi_q, q, 1, K_HALF_SQRT3 * A.rdx2[2]);
    double db_z = conf_deriv_d(bmag_q, q, 1, K_HALF_SQRT3 * A.rdx2[2]);
    double B3B_q = load_conf_axisym_nodal(A.B3B + loc_conf * 8, q);

    double dphi_x = 0.0, dphi_y = 0.0, db_x = 0.0;
    double dcb_x = 0.0, dcb_y = 0.0, dcb_z = 0.0;
    double bi_x = 0.0, bi_y = 0.0, bi_z = 0.0;
    if constexpr (!NO_BY) {
      dphi_x = conf_deriv_d(phi_q, q, 4, K_HALF_SQRT3 * A.rdx2[0]);
      dphi_y = conf_deriv_d(phi_q, q, 2, K_HALF_SQRT3 * A.rdx2[1]);
      db_x = conf_deriv_d(bmag_q, q, 4, K_HALF_SQRT3 * A.rdx2[0]);

      const double *dcbB_c = A.dcbB + loc_conf * 24;
      const double *biJB_c = A.biJB + loc_conf * 24;
      dcb_x = load_conf_axisym_nodal(dcbB_c + 0, q);
      dcb_y = load_conf_axisym_nodal(dcbB_c + 8, q);
      dcb_z = load_conf_axisym_nodal(dcbB_c + 16, q);
      bi_x = load_conf_axisym_nodal(biJB_c + 0, q);
      bi_y = load_conf_axisym_nodal(biJB_c + 8, q);
      bi_z = load_conf_axisym_nodal(biJB_c + 16, q);
    }

    if (g == 0) {
      sm.vol_c_par_z[q] = A.rdx2[2] * B3B_q;
      double neg_B3B_over_m = -(B3B_q * A.inv_m);
      sm.vol_p0[q] = neg_B3B_over_m * (A.q * dphi_z);
      sm.vol_pm[q] = neg_B3B_over_m * db_z;

      const long loc_gkv = eval_ridx3(A.gkdgg_r, ix, iy, iz);
      const struct gkyl_gk_dg_vol_geom *gkdgv = A.gkdgv + loc_gkv * A.gkdgv_ncomp;
      double inv_vbmag = 1.0 / gkdgv[q].bmag;
      double neg_vB3_over_mb = -(gkdgv[q].B3 * (A.inv_m * inv_vbmag));
      sm.vp_p0[q] = neg_vB3_over_mb * (A.q * dphi_z);
      sm.vp_pm[q] = neg_vB3_over_mb * db_z;

      if constexpr (!NO_BY) {
        sm.vol_c_curv[0][q] = A.rdx2[0] * (A.m_over_q * dcb_x);
        sm.vol_c_curv[1][q] = A.rdx2[1] * (A.m_over_q * dcb_y);
        sm.vol_c_curv[2][q] = A.rdx2[2] * (A.m_over_q * dcb_z);

        sm.vol_exb0[0][q] = A.rdx2[0] * gk_cless_fma(bi_y, dphi_z, -bi_z * dphi_y);
        sm.vol_exb0[1][q] = A.rdx2[1] * gk_cless_fma(bi_z, dphi_x, -bi_x * dphi_z);
        sm.vol_exb0[2][q] = A.rdx2[2] * gk_cless_fma(bi_x, dphi_y, -bi_y * dphi_x);

        sm.vol_exbm[0][q] = (A.rdx2[0] * A.inv_q) * (bi_y * db_z);
        sm.vol_exbm[1][q] = (A.rdx2[1] * A.inv_q) * gk_cless_fma(bi_z, db_x, -bi_x * db_z);
        sm.vol_exbm[2][q] = (A.rdx2[2] * A.inv_q) * (-bi_y * db_x);

        sm.vol_c0[q] = -gk_cless_fma(dcb_x, dphi_x, gk_cless_fma(dcb_y, dphi_y, dcb_z * dphi_z));
        sm.vol_cm[q] = -A.inv_q * gk_cless_fma(dcb_x, db_x, dcb_z * db_z);

        double vd0 = gkdgv[q].dualcurlbhat.x[0];
        double vd1 = gkdgv[q].dualcurlbhat.x[1];
        double vd2 = gkdgv[q].dualcurlbhat.x[2];
        sm.vp_c0[q] =
          -inv_vbmag * gk_cless_fma(vd0, dphi_x, gk_cless_fma(vd1, dphi_y, vd2 * dphi_z));
        sm.vp_cm[q] = -(A.inv_q * inv_vbmag) * gk_cless_fma(vd0, db_x, vd2 * db_z);
      }
    }

    if (lane < K_TVPAR + 2) {
      // 1D vpar velocity-map rows: iv_s = 0..K_TVPAR+1 -> ivp = ivp_base - 1 + iv_s.
      int iv_s = lane;
      int ivp = ivp_base - 1 + iv_s;
      if (ivp >= A.lower[3] && ivp <= A.upper[3]) {
        long loc_v = eval_ridx2(A.vel_r, ivp, imu_base);
        const double *vmp = A.vmap_prime + loc_v * A.vmap_prime_ncomp;
        sm.inv_vmp[iv_s] = 1.0 / vmp[0];
        if (iv_s >= 1) {
          const double *vm = A.vmap + loc_v * A.vmap_ncomp;
          const double *vmsq = A.vmap_sq + loc_v * A.vmap_sq_ncomp;
          double inv_vm1 = 1.0 / vm[1];
          double a0_v = 0.5 * vmsq[1] * inv_vm1;
          double a1_v = K_HALF_SQRT15 * vmsq[2] * inv_vm1;
          int iv_i = iv_s - 1;
          sm.vp_lo[iv_i] = a0_v - a1_v;
          if (iv_i < K_TVPAR) {
            sm.a0[iv_i] = a0_v;
            sm.a1[iv_i] = a1_v;
            sm.dvp_gl3[iv_i] = 1.5 * vmsq[2] * inv_vm1;
            sm.inv_dv[iv_i] = K_SQRT_2_OVER_3 * inv_vm1;
            if (ivp > A.lower[3]) {
              long loc_vl = eval_ridx2(A.vel_r, ivp - 1, imu_base);
              double vmp_l0 = A.vmap_prime[loc_vl * A.vmap_prime_ncomp];
              double vmp_min = fmin(fabs(vmp_l0), fabs(vmp[0]));
              sm.inv_vmp_min_lo[iv_i] = 1.0 / vmp_min;
            } else {
              sm.inv_vmp_min_lo[iv_i] = 0.0;
            }
          }
        }
      }
    }
  } else if (warp_uniform(warp == 1)) {
    // x_lo (g==0) and x_hi (g==1) conf face tables in parallel, plus 1D mu velocity-map columns.
    if constexpr (!NO_BY) {
      const bool is_hi = (g == 1);
      const int f_side = is_hi ? 1 : 0;
      const long d_idx = eval_ridx3(A.dgg_r, ix + f_side, iy, iz);
      const long g_idx = eval_ridx3(A.gkdgg_r, ix + f_side, iy, iz);
      const double *phi_f =
        (is_hi && !at_up_x) ? (A.phi + eval_ridx3(A.conf_r, ix + 1, iy, iz) * 8) : phi_c;
      const double *bmag_f =
        (is_hi && !at_up_x) ? (A.bmag + eval_ridx3(A.conf_r, ix + 1, iy, iz) * 8) : bmag_c;
      precompute_conf_face_scalars<false, 0>(
        phi_f, bmag_f, is_hi && at_up_x, A.dgs[0] + d_idx * A.dgs_ncomp[0],
        A.gkdgs[0] + g_idx * A.gkdgs_ncomp[0], A.inv_q, A.m_over_q, A.rdx2[0], A.rdx2[1], A.rdx2[2],
        q, g < 2, nullptr, sm.surf_c_curv[0][f_side], sm.surf_exb0[0][f_side],
        sm.surf_exbm[0][f_side]
      );
    }
    if (lane < K_TMU) {
      int imu_l = lane;
      int imu = imu_base + imu_l;
      if (imu <= A.upper[4]) {
        long loc_v = eval_ridx2(A.vel_r, ivp_base, imu);
        const double *vm = A.vmap + loc_v * A.vmap_ncomp;
        double m0 = vm[2] * K_INV_SQRT2;
        double m1 = vm[3] * K_SQRT_3_OVER_2;
        double dm = m1 * K_INV_SQRT3;
        sm.mu0[imu_l] = m0;
        sm.mu1[imu_l] = m1;
        sm.dmu[imu_l] = dm;
      }
    }
  } else if (warp_uniform(warp == 2)) {
    // y_lo (g==0) and y_hi (g==1) conf face tables in parallel.
    if constexpr (!NO_BY) {
      const bool is_hi = (g == 1);
      const int f_side = is_hi ? 1 : 0;
      const long d_idx = eval_ridx3(A.dgg_r, ix, iy + f_side, iz);
      const long g_idx = eval_ridx3(A.gkdgg_r, ix, iy + f_side, iz);
      const double *phi_f =
        (is_hi && !at_up_y) ? (A.phi + eval_ridx3(A.conf_r, ix, iy + 1, iz) * 8) : phi_c;
      const double *bmag_f =
        (is_hi && !at_up_y) ? (A.bmag + eval_ridx3(A.conf_r, ix, iy + 1, iz) * 8) : bmag_c;
      precompute_conf_face_scalars<false, 1>(
        phi_f, bmag_f, is_hi && at_up_y, A.dgs[1] + d_idx * A.dgs_ncomp[1],
        A.gkdgs[1] + g_idx * A.gkdgs_ncomp[1], A.inv_q, A.m_over_q, A.rdx2[0], A.rdx2[1], A.rdx2[2],
        q, g < 2, nullptr, sm.surf_c_curv[1][f_side], sm.surf_exb0[1][f_side],
        sm.surf_exbm[1][f_side]
      );
    }
  } else if (warp_uniform(warp == 3)) {
    // z_lo (g==0) and z_hi (g==1) conf face tables in parallel.
    const bool is_hi = (g == 1);
    const int f_side = is_hi ? 1 : 0;
    const long d_idx = eval_ridx3(A.dgg_r, ix, iy, iz + f_side);
    const long g_idx = eval_ridx3(A.gkdgg_r, ix, iy, iz + f_side);
    const double *phi_f = (is_hi && !at_up_z) ? (A.phi + eval_ridx3(A.conf_r, ix, iy, iz + 1) * 8) :
                                                phi_c;
    const double *bmag_f =
      (is_hi && !at_up_z) ? (A.bmag + eval_ridx3(A.conf_r, ix, iy, iz + 1) * 8) : bmag_c;
    precompute_conf_face_scalars<NO_BY, 2>(
      phi_f, bmag_f, is_hi && at_up_z, A.dgs[2] + d_idx * A.dgs_ncomp[2],
      A.gkdgs[2] + g_idx * A.gkdgs_ncomp[2], A.inv_q, A.m_over_q, A.rdx2[0], A.rdx2[1], A.rdx2[2],
      q, g < 2, sm.surf_c_par_z[f_side], NO_BY ? nullptr : sm.surf_c_curv[2][f_side],
      NO_BY ? nullptr : sm.surf_exb0[2][f_side], NO_BY ? nullptr : sm.surf_exbm[2][f_side]
    );
  }

  // ---------------------------------------------------------------------------
  // Phase 1: Load center distribution slab f_center[0..K_TVPAR+1][6][K_TMU][8]
  //          (with nghost=0 velocity halo bounds guard).
  // ---------------------------------------------------------------------------
  const long loc_p0_base_p0 = eval_ridx5(A.phase_r, ix, iy, iz, ivp_base, imu_base);
  if (tid == 0) {
    uint32_t ef = 0u;
    if (at_lo_x && ((A.zero_flux_lo & 1u) != 0)) {
      ef |= 1u;
    }
    if (at_lo_y && ((A.zero_flux_lo & 2u) != 0)) {
      ef |= 2u;
    }
    if (at_lo_z && ((A.zero_flux_lo & 4u) != 0)) {
      ef |= 4u;
    }
    if (at_up_x && ((A.zero_flux_up & 1u) != 0)) {
      ef |= 8u;
    }
    if (at_up_y && ((A.zero_flux_up & 2u) != 0)) {
      ef |= 16u;
    }
    if (at_up_z && ((A.zero_flux_up & 4u) != 0)) {
      ef |= 32u;
    }
    if (at_up_x && ((A.phys_upper_cfl & 1u) != 0)) {
      ef |= 64u;
    }
    if (at_up_y && ((A.phys_upper_cfl & 2u) != 0)) {
      ef |= 128u;
    }
    if (at_up_z && ((A.phys_upper_cfl & 4u) != 0)) {
      ef |= 256u;
    }
    sm.loc_p0_base = loc_p0_base_p0;
    sm.ivp_base = ivp_base;
    sm.n_mu_valid = n_mu_valid;
    sm.edge_flags = ef;
  }

#pragma unroll 1
  for (int iv_it = 0; iv_it < (K_TVPAR + 2 + 3) / 4; ++iv_it) {
    int iv_s = iv_it * 4 + warp;
    int ivp = ivp_base - 1 + iv_s;
    if (warp_uniform(iv_s < K_TVPAR + 2 && ivp >= A.lower[3] && ivp <= A.upper[3])) {
      long loc_p0 = loc_p0_base_p0 + (long)(iv_s - 1) * A.phase_r.ac[4];
      double fc[6];
      warp_load_4cells_nodal<true>(A.fin + loc_p0 * 48, n_mu_valid, lane, g, q, sm.s_io[warp], fc);
      if (g < n_mu_valid) {
#pragma unroll
        for (int v = 0; v < 6; ++v) {
          sm.f_center[iv_s][v][g][q] = fc[v];
        }
      }
    }
  }

  // Single CTA-wide barrier: all conf tables, vel-map tables, metadata, and f_center slab are ready.
  __syncthreads();

  // ---------------------------------------------------------------------------
  // Phase 2: Process velocity tile rows (2 passes of 4 warps = 8 vpar rows).
  // ---------------------------------------------------------------------------
#pragma unroll 1
  for (int pass = 0; pass < K_TVPAR / 4; ++pass) {
    const int iv_l = pass * 4 + warp;
    const int ivp = sm.ivp_base + iv_l;
    if (!warp_uniform(ivp <= A.upper[3])) {
      continue;
    }
    const int iv_s = iv_l + 1;
    const int n_mu_v = sm.n_mu_valid;
    const bool valid_cell = (g < n_mu_v);

    double R[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // ---- Step 2A: Volume term (exact conf-nodal 6-mode polynomial contraction) ----
    {
      // K_HALF_SQRT3 * K_SQRT8 = sqrt(6) folds the sqrt(8) nodal factor straight into the scatter.
      constexpr double K_VOL_CONF_SC = K_HALF_SQRT3 * K_SQRT8;
      double a0_v = sm.a0[iv_l];
      double a1_v = sm.a1[iv_l];
      double mu0_v = valid_cell ? sm.mu0[g] : 0.0;
      double mu1_v = valid_cell ? sm.mu1[g] : 0.0;

      if constexpr (!NO_BY) {
        double a1_sq = a1_v * a1_v;
        double v2_0 = gk_cless_fma(a0_v, a0_v, a1_sq * (1.0 / 3.0));
        double v2_1 = 2.0 * a0_v * a1_v;
        double v2_2 = (2.0 / 3.0) * a1_sq;

        // X volume
        {
          double cc = sm.vol_c_curv[0][q];
          double c0 =
            gk_cless_fma(cc, v2_0, gk_cless_fma(mu0_v, sm.vol_exbm[0][q], sm.vol_exb0[0][q]));
          double c1 = cc * v2_1;
          double c2 = cc * v2_2;
          double cm = mu1_v * sm.vol_exbm[0][q];
          double sx = (q & 4) ? K_VOL_CONF_SC : -K_VOL_CONF_SC;
          vol_contract_scatter_v6<true, true, 4>(
            valid_cell, c0, c1, c2, cm, sx, sm.f_center[iv_s], g, q, R
          );
        }
        // Y volume
        {
          double cc = sm.vol_c_curv[1][q];
          double c0 =
            gk_cless_fma(cc, v2_0, gk_cless_fma(mu0_v, sm.vol_exbm[1][q], sm.vol_exb0[1][q]));
          double c1 = cc * v2_1;
          double c2 = cc * v2_2;
          double cm = mu1_v * sm.vol_exbm[1][q];
          double sy = (q & 2) ? K_VOL_CONF_SC : -K_VOL_CONF_SC;
          vol_contract_scatter_v6<true, true, 2>(
            valid_cell, c0, c1, c2, cm, sy, sm.f_center[iv_s], g, q, R
          );
        }
        // Z volume
        {
          double cp = sm.vol_c_par_z[q];
          double cc = sm.vol_c_curv[2][q];
          double c0 = gk_cless_fma(
            cp, a0_v,
            gk_cless_fma(cc, v2_0, gk_cless_fma(mu0_v, sm.vol_exbm[2][q], sm.vol_exb0[2][q]))
          );
          double c1 = gk_cless_fma(cp, a1_v, cc * v2_1);
          double c2 = cc * v2_2;
          double cm = mu1_v * sm.vol_exbm[2][q];
          double sz = (q & 1) ? K_VOL_CONF_SC : -K_VOL_CONF_SC;
          vol_contract_scatter_v6<true, true, 1>(
            valid_cell, c0, c1, c2, cm, sz, sm.f_center[iv_s], g, q, R
          );
        }
        // Vpar volume
        if (valid_cell) {
          double s_inv_dv = K_SQRT8 * sm.inv_dv[iv_l];
          double p0 = sm.vol_p0[q];
          double pm = sm.vol_pm[q];
          double vc0 = sm.vol_c0[q];
          double vcm = sm.vol_cm[q];
          double b0 =
            s_inv_dv *
            gk_cless_fma(a0_v, gk_cless_fma(mu0_v, vcm, vc0), gk_cless_fma(mu0_v, pm, p0));
          double b1 = s_inv_dv * (a1_v * gk_cless_fma(mu0_v, vcm, vc0));
          double bm = s_inv_dv * (mu1_v * gk_cless_fma(a0_v, vcm, pm));
          double b1m = s_inv_dv * (mu1_v * (a1_v * vcm));

          double f0 = sm.f_center[iv_s][0][g][q];
          double f1 = sm.f_center[iv_s][1][g][q];
          double f2 = sm.f_center[iv_s][2][g][q];
          double f3 = sm.f_center[iv_s][3][g][q];
          double f4 = sm.f_center[iv_s][4][g][q];
          double f5 = sm.f_center[iv_s][5][g][q];

          double af0 = gk_cless_fma(
            b0, f0,
            gk_cless_fma(
              b1, K_INV_SQRT3 * f1, K_INV_SQRT3 * gk_cless_fma(bm, f2, b1m * (K_INV_SQRT3 * f3))
            )
          );
          double af1 = gk_cless_fma(
            b0, f1,
            gk_cless_fma(
              b1, gk_cless_fma(K_INV_SQRT3, f0, K_2_OVER_SQRT15 * f4),
              K_INV_SQRT3 *
                gk_cless_fma(bm, f3, b1m * gk_cless_fma(K_INV_SQRT3, f2, K_2_OVER_SQRT15 * f5))
            )
          );
          double af2 = gk_cless_fma(
            b0, f2,
            gk_cless_fma(
              b1, K_INV_SQRT3 * f3, K_INV_SQRT3 * gk_cless_fma(bm, f0, b1m * (K_INV_SQRT3 * f1))
            )
          );
          double af3 = gk_cless_fma(
            b0, f3,
            gk_cless_fma(
              b1, gk_cless_fma(K_INV_SQRT3, f2, K_2_OVER_SQRT15 * f5),
              K_INV_SQRT3 *
                gk_cless_fma(bm, f1, b1m * gk_cless_fma(K_INV_SQRT3, f0, K_2_OVER_SQRT15 * f4))
            )
          );
          R[1] = gk_cless_fma(K_SQRT3, af0, R[1]);
          R[3] = gk_cless_fma(K_SQRT3, af2, R[3]);
          R[4] = gk_cless_fma(K_SQRT15, af1, R[4]);
          R[5] = gk_cless_fma(K_SQRT15, af3, R[5]);
        }
      } else {
        // ES_NO_BY: only Z streaming and Vpar mirror force.
        double cp = sm.vol_c_par_z[q];
        double sz = (q & 1) ? K_VOL_CONF_SC : -K_VOL_CONF_SC;
        vol_contract_scatter_v6<false, false, 1>(
          valid_cell, cp * a0_v, cp * a1_v, 0.0, 0.0, sz, sm.f_center[iv_s], g, q, R
        );
        if (valid_cell) {
          double s_inv_dv = K_SQRT8 * sm.inv_dv[iv_l];
          double b0 = s_inv_dv * gk_cless_fma(mu0_v, sm.vol_pm[q], sm.vol_p0[q]);
          double bm = s_inv_dv * (mu1_v * sm.vol_pm[q]);
          double f0 = sm.f_center[iv_s][0][g][q];
          double f1 = sm.f_center[iv_s][1][g][q];
          double f2 = sm.f_center[iv_s][2][g][q];
          double f3 = sm.f_center[iv_s][3][g][q];
          double af0 = gk_cless_fma(b0, f0, bm * (K_INV_SQRT3 * f2));
          double af1 = gk_cless_fma(b0, f1, bm * (K_INV_SQRT3 * f3));
          double af2 = gk_cless_fma(b0, f2, bm * (K_INV_SQRT3 * f0));
          double af3 = gk_cless_fma(b0, f3, bm * (K_INV_SQRT3 * f1));
          R[1] = gk_cless_fma(K_SQRT3, af0, R[1]);
          R[3] = gk_cless_fma(K_SQRT3, af2, R[3]);
          R[4] = gk_cless_fma(K_SQRT15, af1, R[4]);
          R[5] = gk_cless_fma(K_SQRT15, af3, R[5]);
        }
      }
    }

    asm volatile("" ::: "memory");

    // ---- Step 2B: Interleaved CFL + Conf surfaces (x, y, z) ----
    double cfl_in = 0.0;
    if (!A.overwrite_cflrate && valid_cell && q == 0) {
      long loc_p_cfl = sm.loc_p0_base + (long)iv_l * A.phase_r.ac[4] + g;
      cfl_in = A.cflrate[loc_p_cfl];
    }
    double cfl_acc = (!A.overwrite_cflrate && A.scale_fac == 1.0) ? cfl_in : 0.0;

    // Conf-space surface loop (x, y, z for ES; z-only for ES_NO_BY). Rolled across dir and lo/hi
    // neighbor loads to fit L1 I-cache and avoid sm_80 shflsync CALL outlining (~3x smaller SASS).
#pragma unroll 1
    for (int dir = NO_BY ? 2 : 0; dir < 3; ++dir) {
      const int bit_d = 4 >> dir;
      const int t_bit0 = (dir == 0) ? 2 : 4;
      const int t_bit1 = (dir == 2) ? 2 : 1;
      const int side = (q & bit_d) ? 1 : 0;
      const int s = (dir == 0) ? (q & 3) : ((dir == 1) ? (((q >> 1) & 2) | (q & 1)) : (q >> 1));
      const uint32_t ef = sm.edge_flags;
      const bool skip_lo = ((ef & (1u << dir)) != 0);
      const bool skip_up = ((ef & (8u << dir)) != 0);
      const bool at_up = ((ef & (64u << dir)) != 0);
      const long loc_p0_cur = sm.loc_p0_base + (long)iv_l * A.phase_r.ac[4];
      const long stride_d = A.phase_r.ac[dir + 1];

      // Direct modal-to-face collapse of lo (side==0, +1 face) and hi (side==1, -1 face) neighbors,
      // followed by ONE simultaneous 2D WHT across both sides (3x less FP64, 4x fewer SHFLs!).
      double nb[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      const uint64_t p_b0 = C_P_PACKED[q & ~bit_d];
      const uint64_t p_b1 = C_P_PACKED[q | bit_d];
#pragma unroll 1
      for (int nb_s = 0; nb_s < 2; ++nb_s) {
        if (warp_uniform(nb_s == 0 ? (!skip_lo) : (!skip_up))) {
          long nb_loc = (nb_s == 0) ? (loc_p0_cur - stride_d) : (loc_p0_cur + stride_d);
          double sigma = (nb_s == 0) ? K_SQRT_3_OVER_8 : -K_SQRT_3_OVER_8;
          warp_load_4cells_collapse_face(
            A.fin + nb_loc * 48, n_mu_v, lane, g, p_b0, p_b1, sigma, sm.s_io[warp], side == nb_s, nb
          );
        }
      }
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        nb[v] = wht_fwd_2d(nb[v], q, t_bit0, t_bit1);
      }

      // Stage center face into warp-private s_io[warp][v*32 + lane] (0 bank conflicts, 192 == 4*48).
#pragma unroll
      for (int v = 0; v < 6; ++v) {
        double fc = valid_cell ? sm.f_center[iv_s][v][g][q] : 0.0;
        double oth = shfl_xor_f64(0xffffffffu, fc, bit_d);
        sm.s_io[warp][v * 32 + lane] = gk_cless_fma(K_C_NEAR, fc, K_C_FAR * oth);
      }

      bool compute_flux = valid_cell && ((side == 0) ? (!skip_lo) : (!skip_up));
      double c_par = (dir == 2) ? sm.surf_c_par_z[side][s] : 0.0;
      double c_curv = NO_BY ? 0.0 : sm.surf_c_curv[NO_BY ? 0 : dir][side][s];
      double exb0 = NO_BY ? 0.0 : sm.surf_exb0[NO_BY ? 0 : dir][side][s];
      double exbm = NO_BY ? 0.0 : sm.surf_exbm[NO_BY ? 0 : dir][side][s];
      double sc = compute_flux ? (((side == 0) ? K_SQRT8 : -K_SQRT8) * A.rdx2[dir]) : 0.0;

      double cfl_lane = eval_and_scatter_conf_face_vel6<NO_BY>(
        dir, bit_d, compute_flux, valid_cell, side == 1, c_par, c_curv, exb0, exbm, sm.a0[iv_l],
        sm.dvp_gl3[iv_l], valid_cell ? sm.mu0[g] : 0.0, valid_cell ? sm.dmu[g] : 0.0, sc,
        sm.s_io[warp] + lane, nb, R
      );
      __syncwarp();

      // Reduce max |alpha| over the 4 tangential nodes on each side (side=0 -> q=0; side=1 -> q=7).
      cfl_lane = fmax(cfl_lane, shfl_xor_f64(0xffffffffu, cfl_lane, t_bit0));
      cfl_lane = fmax(cfl_lane, shfl_xor_f64(0xffffffffu, cfl_lane, t_bit1));
      double cfl_lo = shfl_f64(0xffffffffu, cfl_lane, (lane & ~7));
      double cfl_hi = shfl_f64(0xffffffffu, cfl_lane, (lane & ~7) | 7);
      if (q == 0) {
        cfl_acc += cfl_lo * (1.5 * A.rdx2[dir]);
        if (at_up) {
          cfl_acc = fmax(cfl_acc, cfl_hi * (1.5 * A.rdx2[dir]));
        }
      }
      asm volatile("" ::: "memory");
    }

    // ---- Step 2C: Vpar surfaces (1-branch upwind -> halves SMEM loads & FP64 ops!) ----
    {
      const double sc_vp = K_SQRT8 * A.rdx2[3];
      const double mu0_v = valid_cell ? sm.mu0[g] : 0.0;
      const double dmu_v = valid_cell ? sm.dmu[g] : 0.0;

      // Lower vpar face (ivp > lower[3]): owned by cell ivp, contributes to cflrate.
      if (warp_uniform(ivp > A.lower[3])) {
        double a_const = sm.vp_p0[q];
        double a_mu = sm.vp_pm[q];
        if constexpr (!NO_BY) {
          double vplo = sm.vp_lo[iv_l];
          a_const = gk_cless_fma(vplo, sm.vp_c0[q], a_const);
          a_mu = gk_cless_fma(vplo, sm.vp_cm[q], a_mu);
        }
        double cfl_vp_lane = 0.0;
        double fm0 = 0.0, fm1 = 0.0;
#pragma unroll
        for (int j_mu = 0; j_mu < 2; ++j_mu) {
          double mu_q = (j_mu == 0) ? (mu0_v - dmu_v) : (mu0_v + dmu_v);
          double alpha = gk_cless_fma(mu_q, a_mu, a_const);
          cfl_vp_lane = fmax(fabs(alpha), cfl_vp_lane);
          if (valid_cell) {
            bool pos = (alpha >= 0.0);
            int src_iv = pos ? (iv_s - 1) : iv_s;
            double s_vp1 = pos ? K_HALF_SQRT3 : -K_HALF_SQRT3;
            double sm_s = (j_mu == 0) ? -1.0 : 1.0;
            double j_upw =
              gk_cless_fma(
                0.5, gk_cless_fma(sm_s, sm.f_center[src_iv][2][g][q], sm.f_center[src_iv][0][g][q]),
                gk_cless_fma(
                  s_vp1,
                  gk_cless_fma(sm_s, sm.f_center[src_iv][3][g][q], sm.f_center[src_iv][1][g][q]),
                  K_HALF_SQRT5 *
                    gk_cless_fma(sm_s, sm.f_center[src_iv][5][g][q], sm.f_center[src_iv][4][g][q])
                )
              ) *
              sm.inv_vmp[src_iv];
            double flx = alpha * j_upw;
            if (j_mu == 0) {
              fm0 = flx;
            } else {
              fm1 = flx;
            }
          }
        }
        if (valid_cell) {
          double g0 = fm0 + fm1;
          double g1 = fm1 - fm0;
          double c_vp0 = sc_vp * 0.5;
          double c_vp1 = sc_vp * K_HALF_SQRT3;
          double c_vp2 = sc_vp * K_HALF_SQRT5;
          R[0] = gk_cless_fma(c_vp0, g0, R[0]);
          R[2] = gk_cless_fma(c_vp0, g1, R[2]);
          R[1] = gk_cless_fma(-c_vp1, g0, R[1]);
          R[3] = gk_cless_fma(-c_vp1, g1, R[3]);
          R[4] = gk_cless_fma(c_vp2, g0, R[4]);
          R[5] = gk_cless_fma(c_vp2, g1, R[5]);
        }

        // Reduce max |alpha| across all 8 conf lanes.
        cfl_vp_lane = fmax(cfl_vp_lane, shfl_xor_f64(0xffffffffu, cfl_vp_lane, 1));
        cfl_vp_lane = fmax(cfl_vp_lane, shfl_xor_f64(0xffffffffu, cfl_vp_lane, 2));
        cfl_vp_lane = fmax(cfl_vp_lane, shfl_xor_f64(0xffffffffu, cfl_vp_lane, 4));
        if (q == 0) {
          cfl_acc += (cfl_vp_lane * sm.inv_vmp_min_lo[iv_l]) * (2.5 * A.rdx2[3]);
        }
      }

      // Upper vpar face (ivp < upper[3]): uses ivp+1's vp_lo for exact discrete conservation.
      if (ivp < A.upper[3] && valid_cell) {
        double a_const = sm.vp_p0[q];
        double a_mu = sm.vp_pm[q];
        if constexpr (!NO_BY) {
          double vplo_hi = sm.vp_lo[iv_l + 1];
          a_const = gk_cless_fma(vplo_hi, sm.vp_c0[q], a_const);
          a_mu = gk_cless_fma(vplo_hi, sm.vp_cm[q], a_mu);
        }
        double fm0 = 0.0, fm1 = 0.0;
#pragma unroll
        for (int j_mu = 0; j_mu < 2; ++j_mu) {
          double mu_q = (j_mu == 0) ? (mu0_v - dmu_v) : (mu0_v + dmu_v);
          double alpha = gk_cless_fma(mu_q, a_mu, a_const);
          bool pos = (alpha >= 0.0);
          int src_iv = pos ? iv_s : (iv_s + 1);
          double s_vp1 = pos ? K_HALF_SQRT3 : -K_HALF_SQRT3;
          double sm_s = (j_mu == 0) ? -1.0 : 1.0;
          double j_upw =
            gk_cless_fma(
              0.5, gk_cless_fma(sm_s, sm.f_center[src_iv][2][g][q], sm.f_center[src_iv][0][g][q]),
              gk_cless_fma(
                s_vp1,
                gk_cless_fma(sm_s, sm.f_center[src_iv][3][g][q], sm.f_center[src_iv][1][g][q]),
                K_HALF_SQRT5 *
                  gk_cless_fma(sm_s, sm.f_center[src_iv][5][g][q], sm.f_center[src_iv][4][g][q])
              )
            ) *
            sm.inv_vmp[src_iv];
          double flx = alpha * j_upw;
          if (j_mu == 0) {
            fm0 = flx;
          } else {
            fm1 = flx;
          }
        }
        double g0 = fm0 + fm1;
        double g1 = fm1 - fm0;
        double c_vp0 = sc_vp * 0.5;
        double c_vp1 = sc_vp * K_HALF_SQRT3;
        double c_vp2 = sc_vp * K_HALF_SQRT5;
        R[0] = gk_cless_fma(-c_vp0, g0, R[0]);
        R[2] = gk_cless_fma(-c_vp0, g1, R[2]);
        R[1] = gk_cless_fma(-c_vp1, g0, R[1]);
        R[3] = gk_cless_fma(-c_vp1, g1, R[3]);
        R[4] = gk_cless_fma(-c_vp2, g0, R[4]);
        R[5] = gk_cless_fma(-c_vp2, g1, R[5]);
      }
    }

    // ---- Step 2D: Final inverse WHT + coalesced rhs & cflrate store ----
    const long loc_p0_out = sm.loc_p0_base + (long)iv_l * A.phase_r.ac[4];
    const long loc_p = loc_p0_out + g;
    const double out_scale = 0.125 * A.scale_fac;
    warp_store_4cells_modal(
      A.rhs + loc_p0_out * 48, nullptr, n_mu_v, lane, g, q, out_scale, A.overwrite_rhs != 0,
      sm.s_io[warp], R
    );
    if (valid_cell && q == 0) {
      if (A.overwrite_cflrate) {
        A.cflrate[loc_p] = A.scale_fac * cfl_acc;
      } else if (A.scale_fac == 1.0) {
        A.cflrate[loc_p] = cfl_acc;
      } else {
        A.cflrate[loc_p] = gk_cless_fma(A.scale_fac, cfl_acc, cfl_in);
      }
    }
  }
}

// =============================================================================
// On-the-fly alias-safe boundary-flux kernel (-rdc=false, STACK:0).
// =============================================================================
struct gk_cless_fused_3x2v_bflux_args {
  const double *phi;
  const double *bmag;
  const struct gkyl_dg_surf_geom *dgs;
  const struct gkyl_gk_dg_surf_geom *gkdgs;
  int dgs_ncomp;
  int gkdgs_ncomp;

  const double *vmap;
  const double *vmap_sq;
  int vmap_ncomp;
  int vmap_sq_ncomp;

  const double *fin_skin;
  const double *fin_ghost;
  double *rhs_out;
  double *flux_copy_out;

  gk_ridx3_desc conf_r;
  gk_ridx3_desc dgg_r;
  gk_ridx3_desc gkdgg_r;
  gk_ridx2_desc vel_r;
  gk_ridx5_desc phase_ext_r;
  gk_ridx5_desc ghost_nosub_r;

  int skin_lower[5];
  int skin_ncells[5];
  int ghost_lower[5];
  int ntiles_vpar;
  int ntiles_mu;

  double rdx2[3];
  double inv_q;
  double m_over_q;

  uint8_t overwrite_rhs;
  uint8_t fin_ghost_uses_nosub;
};

struct gk_cless_bflux_3x2v_smem {
  double s_io[4][K_TMU * K_IO_STRIDE];
  double c_par[4];
  double c_curv[4];
  double exb0[4];
  double exbm[4];
  double a0[K_TVPAR];
  double dvp[K_TVPAR];
  double mu0[K_TMU];
  double dmu[K_TMU];
};

template <bool NO_BY, int DIR, bool UPPER_EDGE>
__global__ static void __launch_bounds__(128, 4)
  gk_cless_fused_3x2v_bflux_ker(const gk_cless_fused_3x2v_bflux_args B)
{
  __shared__ gk_cless_bflux_3x2v_smem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 3;
  const int q = lane & 7;

  // Decode 3D skin conf cell (one dimension has ncells == 1).
  int c_bid = (int)blockIdx.x;
  int nyz = B.skin_ncells[1] * B.skin_ncells[2];
  int ix_off = c_bid / nyz;
  int rem = c_bid - ix_off * nyz;
  int iy_off = rem / B.skin_ncells[2];
  int iz_off = rem - iy_off * B.skin_ncells[2];

  const int ix_s = B.skin_lower[0] + ix_off;
  const int iy_s = B.skin_lower[1] + iy_off;
  const int iz_s = B.skin_lower[2] + iz_off;

  const int ix_g = B.ghost_lower[0] + ix_off;
  const int iy_g = B.ghost_lower[1] + iy_off;
  const int iz_g = B.ghost_lower[2] + iz_off;

  const int vel_tile = (int)blockIdx.y;
  const int tvp_idx = vel_tile / B.ntiles_mu;
  const int tmu_idx = vel_tile - tvp_idx * B.ntiles_mu;
  const int ivp_base = B.skin_lower[3] + tvp_idx * K_TVPAR;
  const int imu_base = B.skin_lower[4] + tmu_idx * K_TMU;
  const int n_mu_valid = (imu_base + K_TMU <= B.skin_lower[4] + B.skin_ncells[4]) ?
                           K_TMU :
                           (B.skin_lower[4] + B.skin_ncells[4] - imu_base);
  const int ivp_end = B.skin_lower[3] + B.skin_ncells[3];

  // Fast path when NO_BY && DIR != 2: collisionless flux is identically zero.
  if constexpr (NO_BY && DIR != 2) {
#pragma unroll 1
    for (int pass = 0; pass < K_TVPAR / 4; ++pass) {
      const int ivp = ivp_base + pass * 4 + warp;
      if (ivp >= ivp_end) {
        continue;
      }
      const long loc_g = eval_ridx5(B.phase_ext_r, ix_g, iy_g, iz_g, ivp, imu_base);
      const long loc_ns = eval_ridx5(B.ghost_nosub_r, ix_g, iy_g, iz_g, ivp, imu_base);
      double2 *rhs_d2 = reinterpret_cast<double2 *>(B.rhs_out + loc_g * 48);
      double2 *cpy_d2 = (B.flux_copy_out != nullptr) ?
                          reinterpret_cast<double2 *>(B.flux_copy_out + loc_ns * 48) :
                          nullptr;
      const int n_d2 = n_mu_valid * 24;
      for (int t = lane; t < n_d2; t += 32) {
        double2 val = B.overwrite_rhs ? make_double2(0.0, 0.0) : rhs_d2[t];
        if (B.overwrite_rhs) {
          rhs_d2[t] = val;
        }
        if (cpy_d2 != nullptr) {
          cpy_d2[t] = val;
        }
      }
    }
    return;
  }

  // Phase 0: Precompute face conf scalars and vel-map tile (warp-uniform + 0xffffffffu shuffles).
  if (warp_uniform(warp == 0)) {
    const long loc_cs = eval_ridx3(B.conf_r, ix_s, iy_s, iz_s);
    const long loc_d = UPPER_EDGE ? eval_ridx3(B.dgg_r, ix_g, iy_g, iz_g) :
                                    eval_ridx3(B.dgg_r, ix_s, iy_s, iz_s);
    const long loc_gk = UPPER_EDGE ? eval_ridx3(B.gkdgg_r, ix_g, iy_g, iz_g) :
                                     eval_ridx3(B.gkdgg_r, ix_s, iy_s, iz_s);
    precompute_conf_face_scalars<NO_BY, DIR>(
      B.phi + loc_cs * 8, B.bmag + loc_cs * 8, UPPER_EDGE, B.dgs + loc_d * B.dgs_ncomp,
      B.gkdgs + loc_gk * B.gkdgs_ncomp, B.inv_q, B.m_over_q, B.rdx2[0], B.rdx2[1], B.rdx2[2], q,
      g == 0, sm.c_par, sm.c_curv, sm.exb0, sm.exbm
    );
  } else if (warp == 1 && lane < K_TVPAR) {
    int ivp = ivp_base + lane;
    if (ivp < ivp_end) {
      long loc_v = eval_ridx2(B.vel_r, ivp, imu_base);
      const double *vm = B.vmap + loc_v * B.vmap_ncomp;
      const double *vmsq = B.vmap_sq + loc_v * B.vmap_sq_ncomp;
      double inv_vm1 = 1.0 / vm[1];
      sm.a0[lane] = 0.5 * vmsq[1] * inv_vm1;
      sm.dvp[lane] = 1.5 * vmsq[2] * inv_vm1;
    }
  } else if (warp == 2 && lane < K_TMU) {
    int imu = imu_base + lane;
    if (lane < n_mu_valid) {
      long loc_v = eval_ridx2(B.vel_r, ivp_base, imu);
      const double *vm = B.vmap + loc_v * B.vmap_ncomp;
      sm.mu0[lane] = vm[2] * K_INV_SQRT2;
      sm.dmu[lane] = vm[3] * K_SQRT_3_OVER_2 * K_INV_SQRT3;
    }
  }

  __syncthreads();

  constexpr int bit_d = (DIR == 0) ? 4 : ((DIR == 1) ? 2 : 1);
  constexpr int t_bit0 = (DIR == 0) ? 2 : 4;
  constexpr int t_bit1 = (DIR == 2) ? 2 : 1;
  const int side = (q & bit_d) ? 1 : 0;
  const int s = (DIR == 0) ? (q & 3) : ((DIR == 1) ? (((q >> 1) & 2) | (q & 1)) : (q >> 1));
  const bool active_side = UPPER_EDGE ? (side == 0) : (side == 1);
  const uint64_t p_b0 = C_P_PACKED[q & ~bit_d];
  const uint64_t p_b1 = C_P_PACKED[q | bit_d];

  const double c_par_s = (DIR == 2) ? sm.c_par[s] : 0.0;
  const double c_curv_s = NO_BY ? 0.0 : sm.c_curv[s];
  const double exb0_s = NO_BY ? 0.0 : sm.exb0[s];
  const double exbm_s = NO_BY ? 0.0 : sm.exbm[s];

#pragma unroll 1
  for (int pass = 0; pass < K_TVPAR / 4; ++pass) {
    const int iv_l = pass * 4 + warp;
    const int ivp = ivp_base + iv_l;
    if (!warp_uniform(ivp < ivp_end)) {
      continue;
    }

    const long loc_s = eval_ridx5(B.phase_ext_r, ix_s, iy_s, iz_s, ivp, imu_base);
    const long loc_g = eval_ridx5(B.phase_ext_r, ix_g, iy_g, iz_g, ivp, imu_base);
    const long loc_ns = eval_ridx5(B.ghost_nosub_r, ix_g, iy_g, iz_g, ivp, imu_base);
    const double *fg_ptr = B.fin_ghost + (B.fin_ghost_uses_nosub ? loc_ns : loc_g) * 48;

    // Load BOTH fin_skin and fin_ghost BEFORE any write (100% alias-safe for fin == rhs):
    //   LOWER_EDGE (edge=-1, active side=1): fL = ghost(+1), fR = skin(-1)
    //   UPPER_EDGE (edge=+1, active side=0): fL = skin(+1),  fR = ghost(-1)
    double skin_f[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double ghost_f[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    constexpr double sigma_skin = UPPER_EDGE ? K_SQRT_3_OVER_8 : -K_SQRT_3_OVER_8;
    constexpr double sigma_ghost = UPPER_EDGE ? -K_SQRT_3_OVER_8 : K_SQRT_3_OVER_8;
    warp_load_4cells_collapse_face(
      B.fin_skin + loc_s * 48, n_mu_valid, lane, g, p_b0, p_b1, sigma_skin, sm.s_io[warp], true,
      skin_f
    );
    warp_load_4cells_collapse_face(
      fg_ptr, n_mu_valid, lane, g, p_b0, p_b1, sigma_ghost, sm.s_io[warp], true, ghost_f
    );
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 6; ++v) {
      sm.s_io[warp][v * 32 + lane] = wht_fwd_2d(skin_f[v], q, t_bit0, t_bit1);
      ghost_f[v] = wht_fwd_2d(ghost_f[v], q, t_bit0, t_bit1);
    }

    double R[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const bool valid_mu = (g < n_mu_valid);
    double sc = (active_side && valid_mu) ? ((UPPER_EDGE ? K_SQRT8 : -K_SQRT8) * B.rdx2[DIR]) : 0.0;
    eval_and_scatter_conf_face_vel6<NO_BY>(
      DIR, bit_d, active_side && valid_mu, valid_mu, UPPER_EDGE, c_par_s, c_curv_s, exb0_s, exbm_s,
      sm.a0[iv_l], sm.dvp[iv_l], valid_mu ? sm.mu0[g] : 0.0, valid_mu ? sm.dmu[g] : 0.0, sc,
      sm.s_io[warp] + lane, ghost_f, R
    );
    __syncwarp();

    double *cpy_ptr = (B.flux_copy_out != nullptr) ? (B.flux_copy_out + loc_ns * 48) : nullptr;
    warp_store_4cells_modal(
      B.rhs_out + loc_g * 48, cpy_ptr, n_mu_valid, lane, g, q, 0.125, B.overwrite_rhs != 0,
      sm.s_io[warp], R
    );
  }
}

static gk_ridx3_desc
pack_ridx3(const struct gkyl_range &r)
{
  gk_ridx3_desc d;
  for (int i = 0; i < 4; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

static gk_ridx5_desc
pack_ridx5(const struct gkyl_range &r)
{
  gk_ridx5_desc d;
  for (int i = 0; i < 6; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

static gk_ridx2_desc
pack_ridx2(const struct gkyl_range &r)
{
  gk_ridx2_desc d;
  for (int i = 0; i < 3; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

} // namespace

extern "C" void
gkyl_gk_collisionless_fused_3x2v_advance_cu(
  const struct gkyl_gk_collisionless_fused_3x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (inp->phase_range.volume <= 0) {
    return;
  }

  gk_cless_fused_3x2v_args A = {};
  A.phi = (const double *)phi->data;
  A.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  A.dcbB = (const double *)inp->gk_geom->geo_int.dualcurlbhatoverB->data;
  A.B3B = (const double *)inp->gk_geom->geo_int.B3overB->data;
  A.biJB = (const double *)inp->gk_geom->geo_int.bioverJB->data;
  for (int d = 0; d < 3; ++d) {
    A.dgs[d] = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[d]->data;
    A.gkdgs[d] = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[d]->data;
    // GKYL_USER arrays store byte size in esznc/ncomp; convert to struct element stride per cell.
    A.dgs_ncomp[d] = (int)(inp->dg_geom->surf_geom[d]->esznc / sizeof(struct gkyl_dg_surf_geom));
    A.gkdgs_ncomp[d] =
      (int)(inp->gk_dg_geom->surf_geom[d]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));
  }
  A.gkdgv = (const struct gkyl_gk_dg_vol_geom *)inp->gk_dg_geom->vol_geom->data;
  A.gkdgv_ncomp = (int)(inp->gk_dg_geom->vol_geom->esznc / sizeof(struct gkyl_gk_dg_vol_geom));

  A.vmap = (const double *)inp->vel_map->vmap->data;
  A.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  A.vmap_prime = (const double *)inp->vel_map->vmap_prime->data;
  A.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  A.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;
  A.vmap_prime_ncomp = (int)inp->vel_map->vmap_prime->ncomp;

  A.fin = (const double *)fin->data;
  A.cflrate = (double *)cflrate->data;
  A.rhs = (double *)rhs->data;

  A.conf_r = pack_ridx3(inp->conf_range);
  A.dgg_r = pack_ridx3(inp->dg_geom->range);
  A.gkdgg_r = pack_ridx3(inp->gk_dg_geom->range);
  A.vel_r = pack_ridx2(inp->vel_map->local_vel);
  A.phase_r = pack_ridx5(inp->phase_range);

  for (int d = 0; d < 5; ++d) {
    A.lower[d] = inp->phase_range.lower[d];
    A.upper[d] = inp->phase_range.upper[d];
    A.ncells[d] = A.upper[d] - A.lower[d] + 1;
  }
  A.ntiles_vpar = (A.ncells[3] + K_TVPAR - 1) / K_TVPAR;
  A.ntiles_mu = (A.ncells[4] + K_TMU - 1) / K_TMU;

  for (int d = 0; d < 4; ++d) {
    A.rdx2[d] = 2.0 / inp->phase_grid.dx[d];
  }
  A.q = inp->charge;
  A.m = inp->mass;
  A.inv_q = 1.0 / inp->charge;
  A.inv_m = 1.0 / inp->mass;
  A.m_over_q = inp->mass / inp->charge;
  A.scale_fac = inp->scale_fac;

  A.zero_flux_lo = 0;
  A.zero_flux_up = 0;
  A.phys_upper_cfl = 0;
  for (int d = 0; d < 3; ++d) {
    if (inp->zero_flux_lo[d]) {
      A.zero_flux_lo |= (uint8_t)(1u << d);
    }
    if (inp->zero_flux_up[d]) {
      A.zero_flux_up |= (uint8_t)(1u << d);
    }
    if (inp->phase_range.upper[d] == inp->phase_grid.cells[d]) {
      A.phys_upper_cfl |= (uint8_t)(1u << d);
    }
  }
  A.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  A.overwrite_cflrate = inp->overwrite_cflrate ? 1u : 0u;

  dim3 grid(
    (unsigned)(A.ncells[0] * A.ncells[1] * A.ncells[2]), (unsigned)(A.ntiles_vpar * A.ntiles_mu)
  );
  dim3 block(K_BLOCK_THREADS);

  // Maximize SMEM carveout once per active device and variant so 4 CTAs/SM (~98 KiB total SMEM)
  // stay resident on sm_80/90/120 without repeating cudaFuncSetAttribute on every RHS advance.
  static std::atomic<uint64_t> carveout_set_mask[2];
  const int variant = (inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY) ? 1 : 0;
  int dev = 0;
  const bool have_dev = (cudaGetDevice(&dev) == cudaSuccess) && dev >= 0 && dev < 64;
  const uint64_t dev_bit = have_dev ? (uint64_t(1) << dev) : 0;
  const bool need_set = !have_dev ||
                        !(carveout_set_mask[variant].load(std::memory_order_relaxed) & dev_bit);
  if (inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY) {
    if (need_set) {
      cudaError_t attr_err = cudaFuncSetAttribute(
        gk_cless_fused_3x2v_ker<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
      );
      gkyl_cu_check_capture(attr_err);
      if (have_dev && attr_err == cudaSuccess) {
        carveout_set_mask[1].fetch_or(dev_bit, std::memory_order_relaxed);
      }
    }
    gk_cless_fused_3x2v_ker<true><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
  } else {
    if (need_set) {
      cudaError_t attr_err = cudaFuncSetAttribute(
        gk_cless_fused_3x2v_ker<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
      );
      gkyl_cu_check_capture(attr_err);
      if (have_dev && attr_err == cudaSuccess) {
        carveout_set_mask[0].fetch_or(dev_bit, std::memory_order_relaxed);
      }
    }
    gk_cless_fused_3x2v_ker<false><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
  }
}

extern "C" void
gkyl_gk_collisionless_fused_3x2v_bflux_cu(
  const struct gkyl_gk_collisionless_fused_3x2v_bflux_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin_skin, const struct gkyl_array *fin_ghost, struct gkyl_array *rhs_out,
  struct gkyl_array *flux_copy_out
)
{
  if (inp->ghost_r.volume <= 0 || inp->skin_r.volume <= 0) {
    return;
  }

  const int dir = inp->dir;
  const bool upper_edge = (inp->edge == GKYL_UPPER_EDGE);
  const bool no_by = (inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY);

  gk_cless_fused_3x2v_bflux_args B = {};
  B.phi = (const double *)phi->data;
  B.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  B.dgs = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[dir]->data;
  B.gkdgs = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[dir]->data;
  // GKYL_USER arrays store byte size in esznc/ncomp; convert to struct element stride per cell.
  B.dgs_ncomp = (int)(inp->dg_geom->surf_geom[dir]->esznc / sizeof(struct gkyl_dg_surf_geom));
  B.gkdgs_ncomp =
    (int)(inp->gk_dg_geom->surf_geom[dir]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));

  B.vmap = (const double *)inp->vel_map->vmap->data;
  B.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  B.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  B.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;

  B.fin_skin = (const double *)fin_skin->data;
  B.fin_ghost = (const double *)fin_ghost->data;
  B.rhs_out = (double *)rhs_out->data;
  B.flux_copy_out = flux_copy_out ? (double *)flux_copy_out->data : nullptr;

  B.conf_r = pack_ridx3(inp->conf_range);
  B.dgg_r = pack_ridx3(inp->dg_geom->range);
  B.gkdgg_r = pack_ridx3(inp->gk_dg_geom->range);
  B.vel_r = pack_ridx2(inp->vel_map->local_vel);
  B.phase_ext_r = pack_ridx5(inp->phase_ext_range);
  B.ghost_nosub_r = pack_ridx5(inp->ghost_nosub_r);

  for (int d = 0; d < 5; ++d) {
    B.skin_lower[d] = inp->skin_r.lower[d];
    B.skin_ncells[d] = inp->skin_r.upper[d] - inp->skin_r.lower[d] + 1;
    B.ghost_lower[d] = inp->ghost_r.lower[d];
  }
  B.ntiles_vpar = (B.skin_ncells[3] + K_TVPAR - 1) / K_TVPAR;
  B.ntiles_mu = (B.skin_ncells[4] + K_TMU - 1) / K_TMU;

  for (int d = 0; d < 3; ++d) {
    B.rdx2[d] = 2.0 / inp->phase_grid.dx[d];
  }
  B.inv_q = 1.0 / inp->charge;
  B.m_over_q = inp->mass / inp->charge;
  B.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  B.fin_ghost_uses_nosub = inp->fin_ghost_uses_nosub ? 1u : 0u;

  dim3 grid(
    (unsigned)(B.skin_ncells[0] * B.skin_ncells[1] * B.skin_ncells[2]),
    (unsigned)(B.ntiles_vpar * B.ntiles_mu)
  );
  dim3 block(K_BLOCK_THREADS);

#define LAUNCH_BFLUX(NB, D, UE) \
  gk_cless_fused_3x2v_bflux_ker<NB, D, UE><<<grid, block, 0, gkyl_cu_active_stream()>>>(B)

  if (!no_by) {
    if (dir == 0) {
      if (upper_edge) {
        LAUNCH_BFLUX(false, 0, true);
      } else {
        LAUNCH_BFLUX(false, 0, false);
      }
    } else if (dir == 1) {
      if (upper_edge) {
        LAUNCH_BFLUX(false, 1, true);
      } else {
        LAUNCH_BFLUX(false, 1, false);
      }
    } else {
      if (upper_edge) {
        LAUNCH_BFLUX(false, 2, true);
      } else {
        LAUNCH_BFLUX(false, 2, false);
      }
    }
  } else {
    if (dir == 0) {
      if (upper_edge) {
        LAUNCH_BFLUX(true, 0, true);
      } else {
        LAUNCH_BFLUX(true, 0, false);
      }
    } else if (dir == 1) {
      if (upper_edge) {
        LAUNCH_BFLUX(true, 1, true);
      } else {
        LAUNCH_BFLUX(true, 1, false);
      }
    } else {
      if (upper_edge) {
        LAUNCH_BFLUX(true, 2, true);
      } else {
        LAUNCH_BFLUX(true, 2, false);
      }
    }
  }
#undef LAUNCH_BFLUX
}
