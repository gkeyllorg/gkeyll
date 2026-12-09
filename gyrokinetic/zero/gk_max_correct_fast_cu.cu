/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) fused GPU Maxwellian and bi-Maxwellian moment correction
// for 1x2v, 2x2v, and 3x2v p=1 GK hybrid basis.
//
// Each CTA (128 threads) owns one configuration cell c (grid-stride over nconf):
//   - Optional fuse_init=true projects moms_target into f_max (with density correction) and
//     computes its moments (n, u_par, T/m) or (n, u_par, T_par/m, T_perp/m) inside the same pass.
//   - Runs the entire Picard moment-correction loop inside the CTA with zero host synchronization:
//       * When vel_volume <= 128 (npass == 1), f_max stays in shared memory across all Picard
//         iterations (0 intermediate global reads/writes of f_max, 1 store at exit).
//       * When vel_volume > 128 (npass > 1), Pass 2 rescales f_max and accumulates M0/M1/M2
//         (or M0/M1/M2par/M2perp) in the same pass (0 separate moment passes).
//   - Merges per-cell (max_iter, failed, max_err[0..3]) into a 40-byte device status struct via
//     atomicMax on IEEE-754 non-negative ordered unsigned long long (NaN -> 0x7ff8000000000000ULL),
//     enabling zero-sync deferred diagnostic collection and CUDA Graph capture.

// Include before extern "C" because headers below pull in cublas/cuda_fp16 C++ overloads.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis_ser_kernels.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_binop_div_ser.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_const.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_maxwellian_correct.h>
#include <gkyl_gk_maxwellian_correct_priv.h>
#include <gkyl_gk_maxwellian_proj_on_basis_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
}

#include <gkyl_gpu_arch_priv.h>
#include <gkyl_mat_warp_lu_priv.h>
#include <gkyl_warp_reduce_priv.h>

#pragma nv_diag_suppress 177
namespace gk_max_corr_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/basis/basis_eval_ser.c"
#include "../../core/ker/bin_op/binop_cross_mul_1x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_cross_mul_2x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_cross_mul_3x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_div_set_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_div_set_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_div_set_3d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_1x2v_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_2x2v_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_max_corr_inl

static constexpr int GK_MC_NTHREADS = 128;
static constexpr int GK_MC_NQ_VPAR = 3;
static constexpr int GK_MC_NQ_MU = 2;
static constexpr double GK_MC_F_FLOOR = 1.0e-40;
static constexpr unsigned long long GK_MC_NAN_BITS = 0x7ff8000000000000ULL;

template <int CDIM> struct gk_mc_traits;

template <> struct gk_mc_traits<1> {
  static constexpr int PDIM = 3;
  static constexpr int NCB = 2;
  static constexpr int NCQ = 2;
  static constexpr int NB = 12;
  static constexpr int NQ = 12;
  static constexpr int ROW = 13;
};

template <> struct gk_mc_traits<2> {
  static constexpr int PDIM = 4;
  static constexpr int NCB = 4;
  static constexpr int NCQ = 4;
  static constexpr int NB = 24;
  static constexpr int NQ = 24;
  static constexpr int ROW = 25;
};

template <> struct gk_mc_traits<3> {
  static constexpr int PDIM = 5;
  static constexpr int NCB = 8;
  static constexpr int NCQ = 8;
  static constexpr int NB = 48;
  static constexpr int NQ = 48;
  static constexpr int ROW = 49;
};

// Device-resident constant tables and array pointers (passed as a single 8-byte pointer to kernels).
struct gk_max_correct_fast_dev {
  double nodal_to_modal[48 * 48]; // active prefix is [NB * NQ]
  double conf_basis_at_ords[8 * 8]; // active prefix is [NCQ * NCB]
  double ord_vpar[GK_MC_NQ_VPAR];
  double ord_mu[GK_MC_NQ_MU];
  double dx[GKYL_MAX_DIM];
  double mass;
  const struct gkyl_array *vmap;
  const struct gkyl_array *jacobvel;
  const struct gkyl_array *bmag_corn;
  const struct gkyl_array *jacobgeo;
  const struct gkyl_array *bmag_quad;
  struct gkyl_range vel_range;
};

struct gk_max_correct_fast_cu {
  int cdim;
  bool bimaxwellian;
  bool divide_jacobgeo;
  size_t dyn_smem_bytes;
  struct gk_max_correct_fast_dev *dev;
  struct gk_max_correct_dev_status *sync_status_dev;
  struct gkyl_velocity_map *vel_map;
  struct gk_geometry *gk_geom;
};

__device__ __forceinline__ static bool
gk_mc_is_nan(double v)
{
  const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
         (bits & 0x000fffffffffffffULL) != 0ULL;
}

__device__ __forceinline__ static unsigned long long
gk_mc_err_to_ull(double v)
{
  if (gk_mc_is_nan(v)) {
    return GK_MC_NAN_BITS;
  }
  const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
  if (bits >> 63) {
    return 0ULL;
  }
  return bits;
}

template <int CDIM>
__device__ __forceinline__ static void
gk_mc_binop_div_set(struct gkyl_mat *lhs, struct gkyl_mat *rhs, const double *f, const double *g)
{
  namespace inl = gk_max_corr_inl;
  if constexpr (CDIM == 1) {
    inl::binop_div_set_1d_ser_p1(lhs, rhs, f, g);
  } else if constexpr (CDIM == 2) {
    inl::binop_div_set_2d_ser_p1(lhs, rhs, f, g);
  } else {
    inl::binop_div_set_3d_ser_p1(lhs, rhs, f, g);
  }
}

template <int CDIM>
__device__ __forceinline__ static void
gk_mc_binop_mul(const double *f, const double *g, double *fg)
{
  namespace inl = gk_max_corr_inl;
  if constexpr (CDIM == 1) {
    inl::binop_mul_1d_ser_p1(f, g, fg);
  } else if constexpr (CDIM == 2) {
    inl::binop_mul_2d_ser_p1(f, g, fg);
  } else {
    inl::binop_mul_3d_ser_p1(f, g, fg);
  }
}

template <int CDIM>
__device__ __forceinline__ static void
gk_mc_binop_cross_mul(const double *f, const double *g, double *fg)
{
  namespace inl = gk_max_corr_inl;
  if constexpr (CDIM == 1) {
    inl::binop_cross_mul_1x2v_gkhyb_p1(f, g, fg);
  } else if constexpr (CDIM == 2) {
    inl::binop_cross_mul_2x2v_gkhyb_p1(f, g, fg);
  } else {
    inl::binop_cross_mul_3x2v_gkhyb_p1(f, g, fg);
  }
}

template <int CDIM>
__device__ __forceinline__ static void
gk_mc_mom_m0(
  const double *dx, const double *vmap, double mass, const double *bmag_corn, const double *f,
  double *out
)
{
  namespace inl = gk_max_corr_inl;
  if constexpr (CDIM == 1) {
    inl::mom_gyrokinetic_M0_1x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
  } else if constexpr (CDIM == 2) {
    inl::mom_gyrokinetic_M0_2x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
  } else {
    inl::mom_gyrokinetic_M0_3x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
  }
}

template <int CDIM, bool BiMaxwellian>
__device__ __forceinline__ static void
gk_mc_mom_all(
  const double *dx, const double *vmap, double mass, const double *bmag_corn, const double *f,
  double *out
)
{
  namespace inl = gk_max_corr_inl;
  if constexpr (!BiMaxwellian) {
    if constexpr (CDIM == 1) {
      inl::mom_gyrokinetic_M0M1M2_1x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    } else if constexpr (CDIM == 2) {
      inl::mom_gyrokinetic_M0M1M2_2x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    } else {
      inl::mom_gyrokinetic_M0M1M2_3x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    }
  } else {
    if constexpr (CDIM == 1) {
      inl::mom_gyrokinetic_M0M1M2PARM2PERP_1x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    } else if constexpr (CDIM == 2) {
      inl::mom_gyrokinetic_M0M1M2PARM2PERP_2x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    } else {
      inl::mom_gyrokinetic_M0M1M2PARM2PERP_3x2v_ser_p1(dx, vmap, mass, 0.0, bmag_corn, 0, f, out);
    }
  }
}

// Single-warp weak division out = f / g on CDIM serendipity p=1.
// Must be called convergently by all 32 lanes of warp 0.
template <int CDIM>
__device__ __forceinline__ static void
gk_mc_div(const double *f, const double *g, double *out, double *tile)
{
  constexpr int N = gk_mc_traits<CDIM>::NCB;
  constexpr int ld = mat_warp_lu_ld(N);
  constexpr int tile_size = mat_warp_lu_tile_size(N);
  const int lane = mat_warp_lu_lane();
  for (int t = lane; t < tile_size; t += 32) {
    tile[t] = 0.0;
  }
  __syncwarp();
  if (lane == 0) {
    struct gkyl_mat lhs = {ld, N, tile}, rhs = {N, 1, tile + ld * N};
    gk_mc_binop_div_set<CDIM>(&lhs, &rhs, f, g);
  }
  __syncwarp();
  double sol;
  const int info = mat_warp_lu_solve<N, ld>(tile, tile + ld * N, &sol);
  if (lane < N) {
    out[lane] = (info == 0) ? sol : NAN;
  }
  __syncwarp();
}

template <int PDIM>
__device__ __forceinline__ static void
gk_mc_inv_idx(const struct gkyl_range *range, long loc, int *idx)
{
  long n = loc;
#pragma unroll
  for (int d = 0; d < PDIM; ++d) {
    const long stride = range->iac[d + 1];
    const long q = n / stride;
    n -= q * stride;
    idx[d] = (int)(q + range->lower[d]);
  }
}

template <int CDIM, int PDIM>
__device__ __forceinline__ static void
gk_mc_inv_idx_trailing(const struct gkyl_range *range, long loc, int *idx)
{
  long n = loc;
#pragma unroll
  for (int d = CDIM; d < PDIM; ++d) {
    const long stride = range->iac[d + 1];
    const long q = n / stride;
    n -= q * stride;
    idx[d] = (int)(q + range->lower[d]);
  }
}

template <int CDIM, bool TO_GLOBAL>
__device__ __forceinline__ static void
gk_mc_copy_rows(double *rows, const long *loc, int nrows, struct gkyl_array *f)
{
  constexpr int NB = gk_mc_traits<CDIM>::NB;
  constexpr int ROW = gk_mc_traits<CDIM>::ROW;
  for (int i = threadIdx.x; i < nrows * NB; i += GK_MC_NTHREADS) {
    const int r = i / NB;
    const int k = i - r * NB;
    double *fk = (double *)gkyl_array_fetch(f, loc[r]) + k;
    if constexpr (TO_GLOBAL) {
      *fk = rows[r * ROW + k];
    } else {
      rows[r * ROW + k] = *fk;
    }
  }
}

// Project one velocity cell from configuration quadrature moments into SMEM row[0..NB-1].
// For 3x2v (NB=NQ=48), accumulates per configuration quadrature node (6-double register tile)
// directly into SMEM row to keep local memory at zero (LOCAL=0) with minimal stack spill.
template <int CDIM, bool BiMaxwellian>
__device__ __forceinline__ static void
gk_mc_eval_cell(
  const struct gk_max_correct_fast_dev *inp, const double *nodal_to_modal, const double *node_upar,
  const double *node_tpar, const double *node_tperp, const double *node_bmag,
  const double *node_expamp, const double *vmap, double jacobvel, double *row
)
{
  namespace inl = gk_max_corr_inl;
  constexpr int NCQ = gk_mc_traits<CDIM>::NCQ;
  constexpr int NB = gk_mc_traits<CDIM>::NB;
  constexpr int NQ = gk_mc_traits<CDIM>::NQ;

  double vpar[GK_MC_NQ_VPAR], mu[GK_MC_NQ_MU];
#pragma unroll
  for (int i = 0; i < GK_MC_NQ_VPAR; ++i) {
    vpar[i] = inl::eval_expand_1d_ser_p1(&inp->ord_vpar[i], vmap);
  }
#pragma unroll
  for (int i = 0; i < GK_MC_NQ_MU; ++i) {
    mu[i] = inl::eval_expand_1d_ser_p1(&inp->ord_mu[i], vmap + 2);
  }

  if constexpr (CDIM <= 2) {
    double fq[NQ];
#pragma unroll
    for (int cq = 0; cq < NCQ; ++cq) {
      const double tpar = node_tpar[cq];
      const double tperp = BiMaxwellian ? node_tperp[cq] : tpar;
#pragma unroll
      for (int iv = 0; iv < GK_MC_NQ_VPAR; ++iv) {
        const double efact_vpar = pow(vpar[iv] - node_upar[cq], 2) / (2.0 * tpar);
#pragma unroll
        for (int im = 0; im < GK_MC_NQ_MU; ++im) {
          double efact = efact_vpar + mu[im] * node_bmag[cq] / (inp->mass * tperp);
          fq[(cq * GK_MC_NQ_VPAR + iv) * GK_MC_NQ_MU + im] =
            tpar > 0.0 ? GK_MC_F_FLOOR + jacobvel * node_expamp[cq] * exp(-efact) : GK_MC_F_FLOOR;
        }
      }
    }
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      double fk = 0.0;
#pragma unroll
      for (int n = 0; n < NQ; ++n) {
        fk += nodal_to_modal[k * NQ + n] * fq[n];
      }
      row[k] = fk;
    }
  } else {
    for (int k = 0; k < NB; ++k) {
      row[k] = 0.0;
    }
    for (int cq = 0; cq < NCQ; ++cq) {
      const double tpar = node_tpar[cq];
      const double tperp = BiMaxwellian ? node_tperp[cq] : tpar;
      double fq6[6];
#pragma unroll
      for (int iv = 0; iv < GK_MC_NQ_VPAR; ++iv) {
        const double efact_vpar = pow(vpar[iv] - node_upar[cq], 2) / (2.0 * tpar);
#pragma unroll
        for (int im = 0; im < GK_MC_NQ_MU; ++im) {
          double efact = efact_vpar + mu[im] * node_bmag[cq] / (inp->mass * tperp);
          fq6[iv * GK_MC_NQ_MU + im] =
            tpar > 0.0 ? GK_MC_F_FLOOR + jacobvel * node_expamp[cq] * exp(-efact) : GK_MC_F_FLOOR;
        }
      }
      const int n0 = cq * 6;
      for (int k = 0; k < NB; ++k) {
        const double *ntm = &nodal_to_modal[k * NQ + n0];
        double acc = row[k];
#pragma unroll
        for (int s = 0; s < 6; ++s) {
          acc += ntm[s] * fq6[s];
        }
        row[k] = acc;
      }
    }
  }
}

// Convert CTA-summed raw moments s_raw_moms into primitive moments s_moms_iter.
// Executed by warp 0 only; caller follows with __syncthreads().
template <int CDIM, bool BiMaxwellian>
__device__ __forceinline__ static void
gk_mc_raw_to_prim_warp0(
  const double *s_raw_moms, const double *s_jgeo, bool divide_jacobgeo, double *s_moms_iter,
  double *s_tmp1, double *s_tmp2, double *s_div_tile
)
{
  constexpr int NCB = gk_mc_traits<CDIM>::NCB;
  const int lane = mat_warp_lu_lane();
  const double *jm0 = s_raw_moms;
  const double *jm1 = s_raw_moms + NCB;

  // u_par = JM1 / JM0
  gk_mc_div<CDIM>(jm1, jm0, s_moms_iter + NCB, s_div_tile);

  // s_tmp1 = u_par * JM1 (weak product)
  if (lane == 0) {
    gk_mc_binop_mul<CDIM>(s_moms_iter + NCB, jm1, s_tmp1);
  }
  __syncwarp();

  if constexpr (!BiMaxwellian) {
    const double *jm2 = s_raw_moms + 2 * NCB;
    if (lane < NCB) {
      s_tmp2[lane] = (jm2[lane] - s_tmp1[lane]) * (1.0 / 3.0);
    }
    __syncwarp();
    gk_mc_div<CDIM>(s_tmp2, jm0, s_moms_iter + 2 * NCB, s_div_tile);
  } else {
    const double *jm2par = s_raw_moms + 2 * NCB;
    const double *jm2perp = s_raw_moms + 3 * NCB;
    if (lane < NCB) {
      s_tmp2[lane] = jm2par[lane] - s_tmp1[lane];
    }
    __syncwarp();
    gk_mc_div<CDIM>(s_tmp2, jm0, s_moms_iter + 2 * NCB, s_div_tile);
    if (lane < NCB) {
      s_tmp2[lane] = 0.5 * jm2perp[lane];
    }
    __syncwarp();
    gk_mc_div<CDIM>(s_tmp2, jm0, s_moms_iter + 3 * NCB, s_div_tile);
  }

  if (divide_jacobgeo) {
    gk_mc_div<CDIM>(jm0, s_jgeo, s_moms_iter, s_div_tile);
  } else {
    if (lane < NCB) {
      s_moms_iter[lane] = jm0[lane];
    }
    __syncwarp();
  }
}

// Compute cell-average relative/thermal-normalized errors matching gk_maxwellian_correct_cu.cu
// and CPU positivity checks in gk_maxwellian_correct.c.
template <int CDIM, bool BiMaxwellian>
__device__ __forceinline__ static void
gk_mc_eval_errors(
  const double *s_moms_target, const double *s_moms_iter, double *err_out, bool *is_pos_out,
  bool *any_nan_out, double *max_err_out
)
{
  constexpr int NCB = gk_mc_traits<CDIM>::NCB;
  constexpr int NCOMP = BiMaxwellian ? 4 : 3;

  const double t0 = s_moms_target[0 * NCB];
  const double t1 = s_moms_target[1 * NCB];
  const double t2 = s_moms_target[2 * NCB];
  const double m0 = s_moms_iter[0 * NCB];
  const double m1 = s_moms_iter[1 * NCB];
  const double m2 = s_moms_iter[2 * NCB];

  err_out[0] = fabs(m0 - t0) / fabs(t0);
  const double vth = sqrt(t2);
  if (fabs(t1) < vth) {
    err_out[1] = fabs(m1 - t1) / vth;
  } else {
    err_out[1] = fabs(m1 - t1) / fabs(t1);
  }
  err_out[2] = fabs(m2 - t2) / fabs(t2);

  bool pos = !gk_mc_is_nan(m0) && !gk_mc_is_nan(m2) && (m0 > 0.0) && (m2 > 0.0);
  if constexpr (BiMaxwellian) {
    const double t3 = s_moms_target[3 * NCB];
    const double m3 = s_moms_iter[3 * NCB];
    err_out[3] = fabs(m3 - t3) / fabs(t3);
    pos = pos && !gk_mc_is_nan(m3) && (m3 > 0.0);
  }

  bool any_nan = false;
  double max_e = 0.0;
#pragma unroll
  for (int c = 0; c < NCOMP; ++c) {
    if (gk_mc_is_nan(err_out[c])) {
      any_nan = true;
    } else if (err_out[c] > max_e) {
      max_e = err_out[c];
    }
  }
  *is_pos_out = pos;
  *any_nan_out = any_nan;
  *max_err_out = max_e;
}

template <int CDIM, bool BiMaxwellian>
__global__ static void
__launch_bounds__(GK_MC_NTHREADS) gk_max_correct_fast_cu_ker(
  const struct gk_max_correct_fast_dev *GKYL_RESTRICT inp, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, long nconf,
  const struct gkyl_array *GKYL_RESTRICT moms_target, struct gkyl_array *GKYL_RESTRICT f_max,
  bool fuse_init, bool divide_jacobgeo, bool use_last_converged, double eps, int max_iter,
  struct gk_max_correct_dev_status *GKYL_RESTRICT status_out
)
{
  constexpr int PDIM = gk_mc_traits<CDIM>::PDIM;
  constexpr int NCB = gk_mc_traits<CDIM>::NCB;
  constexpr int NCQ = gk_mc_traits<CDIM>::NCQ;
  constexpr int NB = gk_mc_traits<CDIM>::NB;
  constexpr int NQ = gk_mc_traits<CDIM>::NQ;
  constexpr int ROW = gk_mc_traits<CDIM>::ROW;
  constexpr int NCOMP = BiMaxwellian ? 4 : 3;
  constexpr int RAW_N = NCOMP * NCB;
  constexpr int DIV_TILE_SZ = mat_warp_lu_tile_size(NCB);
  static_assert(NCQ == NCB, "Serendipity p=1 conf quadrature count must match conf basis count");

  extern __shared__ double dyn_smem[];
  double *rows = dyn_smem;
  double *nodal_to_modal = dyn_smem + GK_MC_NTHREADS * ROW;

  __shared__ double node_upar[NCQ], node_tpar[NCQ], node_tperp[NCQ];
  __shared__ double node_bmag[NCQ], node_expamp[NCQ];
  __shared__ double s_moms_target[NCOMP * NCB];
  __shared__ double s_d_moms[NCOMP * NCB];
  __shared__ double s_moms_cur[NCOMP * NCB];
  __shared__ double s_moms_iter[NCOMP * NCB];
  __shared__ double s_jgeo[NCB];
  __shared__ double s_density[NCB], s_den_eff[NCB], s_num_ratio[NCB];
  __shared__ double s_partial[(GK_MC_NTHREADS / 32) * RAW_N];
  __shared__ double s_raw_moms[RAW_N];
  __shared__ double s_div_tile[DIV_TILE_SZ];
  __shared__ double s_tmp1[NCB], s_tmp2[NCB];
  __shared__ const double *s_bmag_corn;
  __shared__ long row_loc[GK_MC_NTHREADS];
  __shared__ int s_stop, s_failed, s_reproject, s_cell_niter;
  __shared__ double s_err[4];

  // Load nodal_to_modal into dynamic shared memory once per CTA.
  for (int i = threadIdx.x; i < NB * NQ; i += GK_MC_NTHREADS) {
    nodal_to_modal[i] = inp->nodal_to_modal[i];
  }
  __syncthreads();

  const long vel_volume = phase_range.iac[CDIM];
  const long npass = (vel_volume + GK_MC_NTHREADS - 1) / GK_MC_NTHREADS;

  int blk_max_niter = 0;
  int blk_failed = 0;
  unsigned long long blk_err_bits[4] = {0ULL, 0ULL, 0ULL, 0ULL};

  double *row = &rows[threadIdx.x * ROW];
  int pidx[PDIM];

  for (long conf_idx = (long)blockIdx.x; conf_idx < nconf; conf_idx += (long)gridDim.x) {
    gk_mc_inv_idx<PDIM>(&phase_range, conf_idx * vel_volume, pidx);
    const long cloc = gkyl_range_idx(&conf_range, pidx);

    // Load target moments, geometry, and clear d_moms.
    if (threadIdx.x < NCOMP * NCB) {
      const double *mt = (const double *)gkyl_array_cfetch(moms_target, cloc);
      s_moms_target[threadIdx.x] = mt[threadIdx.x];
      s_d_moms[threadIdx.x] = 0.0;
    }
    if (threadIdx.x < NCQ) {
      node_bmag[threadIdx.x] =
        ((const double *)gkyl_array_cfetch(inp->bmag_quad, cloc))[threadIdx.x];
      if (divide_jacobgeo) {
        s_jgeo[threadIdx.x] = ((const double *)gkyl_array_cfetch(inp->jacobgeo, cloc))[threadIdx.x];
      }
      if (threadIdx.x == 0) {
        s_bmag_corn = (const double *)gkyl_array_cfetch(inp->bmag_corn, cloc);
        s_stop = 0;
        s_failed = 0;
        s_reproject = 0;
        s_cell_niter = 0;
        for (int c = 0; c < 4; ++c) {
          s_err[c] = 1.0;
        }
      }
    }
    __syncthreads();

    const double *bmag_corn = s_bmag_corn;
    bool did_project = false;
    int nrows_cached = (vel_volume < GK_MC_NTHREADS) ? (int)vel_volume : GK_MC_NTHREADS;

    // Projection + density correction + optional moment calculation; all 128 threads participate.
    auto run_project = [&](bool compute_moms) {
      if (threadIdx.x < NCQ) {
        const int n = threadIdx.x;
        const double *b_ord = &inp->conf_basis_at_ords[n * NCB];
        double n_quad = 0.0, upar_quad = 0.0, tpar_quad = 0.0, tperp_quad = 0.0;
#pragma unroll
        for (int k = 0; k < NCB; ++k) {
          n_quad += s_moms_cur[k] * b_ord[k];
          upar_quad += s_moms_cur[NCB + k] * b_ord[k];
          tpar_quad += s_moms_cur[2 * NCB + k] * b_ord[k];
          if constexpr (BiMaxwellian) {
            tperp_quad += s_moms_cur[3 * NCB + k] * b_ord[k];
          }
        }
        double expamp = 0.0;
        if ((n_quad > 0.0) && (tpar_quad > 0.0)) {
          if constexpr (BiMaxwellian) {
            expamp = n_quad / (sqrt(pow(2.0 * GKYL_PI, 3.0) * tpar_quad) * tperp_quad);
          } else {
            expamp = n_quad / (sqrt(pow(2.0 * GKYL_PI * tpar_quad, 3)));
          }
        }
        expamp *= node_bmag[n];
        node_upar[n] = upar_quad;
        node_tpar[n] = tpar_quad;
        node_tperp[n] = BiMaxwellian ? tperp_quad : tpar_quad;
        node_expamp[n] = expamp;
      }
      __syncthreads();

      double m0[NCB];
#pragma unroll
      for (int k = 0; k < NCB; ++k) {
        m0[k] = 0.0;
      }
      int nrows = 0;
      for (long pass = 0; pass < npass; ++pass) {
        const long vlin = pass * (long)GK_MC_NTHREADS + (long)threadIdx.x;
        const long rem = vel_volume - pass * (long)GK_MC_NTHREADS;
        nrows = (rem < GK_MC_NTHREADS) ? (int)rem : GK_MC_NTHREADS;
        if (vlin < vel_volume) {
          gk_mc_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
          const long ploc = gkyl_range_idx(&phase_range, pidx);
          const double *vmap = (const double *)gkyl_array_cfetch(
            inp->vmap, gkyl_range_idx(&inp->vel_range, pidx + CDIM)
          );
          const double jacobvel = *(const double *)gkyl_array_cfetch(inp->jacobvel, ploc);
          gk_mc_eval_cell<CDIM, BiMaxwellian>(
            inp, nodal_to_modal, node_upar, node_tpar, node_tperp, node_bmag, node_expamp, vmap,
            jacobvel, row
          );
          gk_mc_mom_m0<CDIM>(inp->dx, vmap, inp->mass, bmag_corn, row, m0);
          row_loc[threadIdx.x] = ploc;
        }
        if (pass < npass - 1) {
          __syncthreads();
          gk_mc_copy_rows<CDIM, true>(rows, row_loc, nrows, f_max);
          __syncthreads();
        }
      }
      warp_reduce_cta_sum<GK_MC_NTHREADS, NCB, false>(m0, s_partial, s_density);

      if (threadIdx.x < 32) {
        if (divide_jacobgeo) {
          gk_mc_div<CDIM>(s_density, s_jgeo, s_den_eff, s_div_tile);
          gk_mc_div<CDIM>(s_moms_cur, s_den_eff, s_num_ratio, s_div_tile);
        } else {
          gk_mc_div<CDIM>(s_moms_cur, s_density, s_num_ratio, s_div_tile);
        }
      }
      __syncthreads();

      double raw[RAW_N];
      if (compute_moms) {
#pragma unroll
        for (int k = 0; k < RAW_N; ++k) {
          raw[k] = 0.0;
        }
      }

      for (long pass = npass - 1; pass >= 0; --pass) {
        const long vlin = pass * (long)GK_MC_NTHREADS + (long)threadIdx.x;
        if (pass < npass - 1) {
          nrows = GK_MC_NTHREADS;
          gk_mc_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
          row_loc[threadIdx.x] = gkyl_range_idx(&phase_range, pidx);
          __syncthreads();
          gk_mc_copy_rows<CDIM, false>(rows, row_loc, nrows, f_max);
          __syncthreads();
        }
        if (threadIdx.x < nrows) {
          gk_mc_binop_cross_mul<CDIM>(s_num_ratio, row, row);
          if (compute_moms) {
            gk_mc_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
            const double *vmap = (const double *)gkyl_array_cfetch(
              inp->vmap, gkyl_range_idx(&inp->vel_range, pidx + CDIM)
            );
            gk_mc_mom_all<CDIM, BiMaxwellian>(inp->dx, vmap, inp->mass, bmag_corn, row, raw);
          }
        }
        if (npass > 1) {
          __syncthreads();
          gk_mc_copy_rows<CDIM, true>(rows, row_loc, nrows, f_max);
          __syncthreads();
        }
      }
      did_project = true;

      if (compute_moms) {
        warp_reduce_cta_sum<GK_MC_NTHREADS, RAW_N, false>(raw, s_partial, s_raw_moms);
        if (threadIdx.x < 32) {
          gk_mc_raw_to_prim_warp0<CDIM, BiMaxwellian>(
            s_raw_moms, s_jgeo, divide_jacobgeo, s_moms_iter, s_tmp1, s_tmp2, s_div_tile
          );
        }
        __syncthreads();
      } else {
        __syncthreads();
      }
    };

    // Step 0: obtain initial moments of f_max (or fused initial projection + moments).
    if (fuse_init) {
      if (threadIdx.x < NCOMP * NCB) {
        s_moms_cur[threadIdx.x] = s_moms_target[threadIdx.x];
      }
      __syncthreads();
      run_project(max_iter > 0);
    } else if (max_iter > 0) {
      double raw[RAW_N];
#pragma unroll
      for (int k = 0; k < RAW_N; ++k) {
        raw[k] = 0.0;
      }
      for (long pass = 0; pass < npass; ++pass) {
        const long vlin = pass * (long)GK_MC_NTHREADS + (long)threadIdx.x;
        const long rem = vel_volume - pass * (long)GK_MC_NTHREADS;
        const int nrows = (rem < GK_MC_NTHREADS) ? (int)rem : GK_MC_NTHREADS;
        if (vlin < vel_volume) {
          gk_mc_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
          row_loc[threadIdx.x] = gkyl_range_idx(&phase_range, pidx);
        }
        __syncthreads();
        gk_mc_copy_rows<CDIM, false>(rows, row_loc, nrows, f_max);
        __syncthreads();
        if (vlin < vel_volume) {
          gk_mc_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
          const double *vmap = (const double *)gkyl_array_cfetch(
            inp->vmap, gkyl_range_idx(&inp->vel_range, pidx + CDIM)
          );
          gk_mc_mom_all<CDIM, BiMaxwellian>(inp->dx, vmap, inp->mass, bmag_corn, row, raw);
        }
        __syncthreads();
      }
      warp_reduce_cta_sum<GK_MC_NTHREADS, RAW_N, false>(raw, s_partial, s_raw_moms);
      if (threadIdx.x < 32) {
        gk_mc_raw_to_prim_warp0<CDIM, BiMaxwellian>(
          s_raw_moms, s_jgeo, divide_jacobgeo, s_moms_iter, s_tmp1, s_tmp2, s_div_tile
        );
      }
      __syncthreads();
    }

    // Step 1: Picard fixed-point iteration loop (CTA-uniform exit via s_stop).
    if (max_iter <= 0) {
      if (threadIdx.x == 0) {
        s_cell_niter = 0;
        s_failed = 1;
        s_reproject = (!use_last_converged) ? 1 : 0;
      }
      __syncthreads();
    } else {
      for (int iter = 0; iter < max_iter; ++iter) {
        if (threadIdx.x == 0) {
          double err[4] = {0.0, 0.0, 0.0, 0.0};
          bool pos = true, any_nan = false;
          double max_e = 0.0;
          gk_mc_eval_errors<CDIM, BiMaxwellian>(
            s_moms_target, s_moms_iter, err, &pos, &any_nan, &max_e
          );

          for (int k = 0; k < NCOMP * NCB; ++k) {
            const double dd = s_moms_target[k] - s_moms_iter[k];
            s_d_moms[k] += dd;
            s_moms_cur[k] = s_moms_target[k] + s_d_moms[k];
          }

          const int next_niter = iter + 1;
          const bool converged_now = pos && !any_nan && (max_e <= eps);
          const bool will_stop = (!pos) || any_nan || converged_now || (next_niter >= max_iter);
          s_stop = will_stop ? 1 : 0;
          s_cell_niter = next_niter;
          for (int c = 0; c < NCOMP; ++c) {
            s_err[c] = err[c];
          }
          if (will_stop) {
            const bool ok = (next_niter < max_iter) && pos && !any_nan && (max_e < eps);
            s_failed = ok ? 0 : 1;
            s_reproject = (!ok && !use_last_converged) ? 1 : 0;
          }
        }
        __syncthreads();
        const bool do_proj = (s_reproject == 0);
        const bool stop_now = (s_stop != 0);
        __syncthreads();

        if (do_proj) {
          run_project(!stop_now);
        }
        if (stop_now) {
          break;
        }
      }
    }

    // Step 2: Fallback reprojection onto target moments if failed && !use_last_converged.
    if (s_reproject != 0) {
      if (threadIdx.x < NCOMP * NCB) {
        s_moms_cur[threadIdx.x] = s_moms_target[threadIdx.x];
      }
      __syncthreads();
      run_project(true);
      if (threadIdx.x == 0) {
        double err[4] = {0.0, 0.0, 0.0, 0.0};
        bool pos = true, any_nan = false;
        double max_e = 0.0;
        gk_mc_eval_errors<CDIM, BiMaxwellian>(
          s_moms_target, s_moms_iter, err, &pos, &any_nan, &max_e
        );
        for (int c = 0; c < NCOMP; ++c) {
          s_err[c] = err[c];
        }
      }
      __syncthreads();
    }

    // Step 3: For npass == 1, flush final SMEM rows[] to global f_max once.
    if (npass == 1 && did_project) {
      __syncthreads();
      gk_mc_copy_rows<CDIM, true>(rows, row_loc, nrows_cached, f_max);
    }

    // Accumulate CTA-local summary across grid-stride configuration cells.
    if (threadIdx.x == 0) {
      if (s_cell_niter > blk_max_niter) {
        blk_max_niter = s_cell_niter;
      }
      blk_failed |= s_failed;
#pragma unroll
      for (int c = 0; c < NCOMP; ++c) {
        const unsigned long long b = gk_mc_err_to_ull(s_err[c]);
        if (b > blk_err_bits[c]) {
          blk_err_bits[c] = b;
        }
      }
    }
    __syncthreads();
  }

  // Merge CTA summary into global status slot once per CTA.
  // Integer atomicMax/atomicOr on exact ordered bit patterns is order-independent and deterministic.
  if (threadIdx.x == 0 && status_out != 0) {
    atomicMax(&status_out->max_iter, blk_max_niter);
    if (blk_failed) {
      atomicOr(&status_out->failed, blk_failed);
    }
#pragma unroll
    for (int c = 0; c < NCOMP; ++c) {
      atomicMax(&status_out->err_bits[c], blk_err_bits[c]);
    }
  }
}

static size_t
gk_mc_dyn_smem_bytes(int cdim)
{
  if (cdim == 1) {
    return (size_t)(GK_MC_NTHREADS * gk_mc_traits<1>::ROW +
                    gk_mc_traits<1>::NB * gk_mc_traits<1>::NQ) *
           sizeof(double);
  }
  if (cdim == 2) {
    return (size_t)(GK_MC_NTHREADS * gk_mc_traits<2>::ROW +
                    gk_mc_traits<2>::NB * gk_mc_traits<2>::NQ) *
           sizeof(double);
  }
  return (size_t)(GK_MC_NTHREADS * gk_mc_traits<3>::ROW + gk_mc_traits<3>::NB * gk_mc_traits<3>::NQ
         ) *
         sizeof(double);
}

static cudaError_t
gk_mc_admit_kernel(int cdim, bool bimaxwellian, size_t dyn_bytes)
{
  if (cdim == 1) {
    return bimaxwellian ?
             gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<1, true>, dyn_bytes) :
             gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<1, false>, dyn_bytes);
  }
  if (cdim == 2) {
    return bimaxwellian ?
             gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<2, true>, dyn_bytes) :
             gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<2, false>, dyn_bytes);
  }
  return bimaxwellian ?
           gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<3, true>, dyn_bytes) :
           gpu_arch_admit_dynamic_smem(gk_max_correct_fast_cu_ker<3, false>, dyn_bytes);
}

extern "C" struct gk_max_correct_fast_cu *
gk_max_correct_fast_cu_new(
  const struct gkyl_gk_maxwellian_correct_inp *inp,
  const struct gkyl_gk_maxwellian_proj_on_basis *proj_max
)
{
  if (!inp || !proj_max || !inp->use_gpu || !inp->conf_basis || !inp->phase_basis ||
      !inp->phase_grid || !inp->gk_geom || !inp->vel_map || !proj_max->bmag_quad ||
      !inp->vel_map->vmap || !inp->vel_map->jacobvel || !inp->gk_geom->geo_corn.bmag ||
      !inp->gk_geom->geo_int.jacobgeo) {
    return 0;
  }
  const struct gkyl_basis *cb = inp->conf_basis;
  const struct gkyl_basis *pb = inp->phase_basis;
  const int cdim = cb->ndim;
  const int pdim = pb->ndim;
  const int vdim = pdim - cdim;

  if ((cdim != 1 && cdim != 2 && cdim != 3) || vdim != 2 ||
      cb->b_type != GKYL_BASIS_MODAL_SERENDIPITY || cb->poly_order != 1 ||
      pb->b_type != GKYL_BASIS_MODAL_GKHYBRID || pb->poly_order != 1 ||
      inp->vel_map->vmap_basis_ho.b_type != GKYL_BASIS_MODAL_SERENDIPITY ||
      inp->vel_map->vmap_basis_ho.poly_order != 1 || inp->vel_map->vmap_basis_ho.num_basis != 2) {
    return 0;
  }

  const int ncb = 1 << cdim;
  const int ncq = 1 << cdim;
  const int nb = ncb * 6;
  const int nq = ncq * 6;
  if (cb->num_basis != ncb || pb->num_basis != nb || proj_max->tot_conf_quad != ncq ||
      proj_max->tot_quad != nq) {
    return 0;
  }

  const size_t dyn_bytes = gk_mc_dyn_smem_bytes(cdim);
  if (gk_mc_admit_kernel(cdim, inp->bimaxwellian, dyn_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }

  // Build quadrature tables identically to gk_maxwellian_proj_on_basis.c (GKYL_GAUSS_QUAD).
  struct gk_max_correct_fast_dev host_dev;
  memset(&host_dev, 0, sizeof(host_dev));

  const double *ord2 = gkyl_gauss_ordinates[2];
  const double *wgt2 = gkyl_gauss_weights[2];
  const double *ord3 = gkyl_gauss_ordinates[3];
  const double *wgt3 = gkyl_gauss_weights[3];

  for (int iv = 0; iv < GK_MC_NQ_VPAR; ++iv) {
    host_dev.ord_vpar[iv] = ord3[iv];
  }
  for (int im = 0; im < GK_MC_NQ_MU; ++im) {
    host_dev.ord_mu[im] = ord2[im];
  }

  double conf_ord[8][3] = {{0.0}};
  double conf_wgt[8] = {0.0};
  for (int cq = 0; cq < ncq; ++cq) {
    double w = 1.0;
    double eval_c[8] = {0.0};
    for (int d = 0; d < cdim; ++d) {
      // Row-major order matches gkyl_range_init_from_shape: last axis varies fastest.
      int bit = (cq >> (cdim - 1 - d)) & 1;
      conf_ord[cq][d] = ord2[bit];
      w *= wgt2[bit];
    }
    conf_wgt[cq] = w;
    cb->eval(conf_ord[cq], eval_c);
    for (int k = 0; k < ncb; ++k) {
      host_dev.conf_basis_at_ords[cq * ncb + k] = eval_c[k];
    }
  }

  for (int cq = 0; cq < ncq; ++cq) {
    for (int iv = 0; iv < GK_MC_NQ_VPAR; ++iv) {
      for (int im = 0; im < GK_MC_NQ_MU; ++im) {
        const int n = (cq * GK_MC_NQ_VPAR + iv) * GK_MC_NQ_MU + im;
        double pord[5] = {0.0};
        for (int d = 0; d < cdim; ++d) {
          pord[d] = conf_ord[cq][d];
        }
        pord[cdim] = ord3[iv];
        pord[cdim + 1] = ord2[im];
        const double wn = conf_wgt[cq] * wgt3[iv] * wgt2[im];
        double eval_p[48] = {0.0};
        pb->eval(pord, eval_p);
        for (int k = 0; k < nb; ++k) {
          host_dev.nodal_to_modal[k * nq + n] = wn * eval_p[k];
        }
      }
    }
  }

  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    host_dev.dx[d] = inp->phase_grid->dx[d];
  }
  host_dev.mass = inp->mass;

  struct gk_max_correct_fast_cu *fast = (struct gk_max_correct_fast_cu *)gkyl_malloc(sizeof(*fast));
  fast->cdim = cdim;
  fast->bimaxwellian = inp->bimaxwellian;
  fast->divide_jacobgeo = inp->divide_jacobgeo;
  fast->dyn_smem_bytes = dyn_bytes;
  fast->vel_map = gkyl_velocity_map_acquire(inp->vel_map);
  fast->gk_geom = gkyl_gk_geometry_acquire(inp->gk_geom);

  host_dev.vmap = fast->vel_map->vmap->on_dev;
  host_dev.jacobvel = fast->vel_map->jacobvel->on_dev;
  host_dev.vel_range = fast->vel_map->local_ext_vel;
  host_dev.bmag_corn = fast->gk_geom->geo_corn.bmag->on_dev;
  host_dev.jacobgeo = fast->gk_geom->geo_int.jacobgeo->on_dev;
  host_dev.bmag_quad = proj_max->bmag_quad->on_dev;

  fast->dev = (struct gk_max_correct_fast_dev *)gkyl_cu_malloc(sizeof(host_dev));
  gkyl_cu_memcpy(fast->dev, &host_dev, sizeof(host_dev), GKYL_CU_MEMCPY_H2D);
  fast->sync_status_dev =
    (struct gk_max_correct_dev_status *)gkyl_cu_malloc(sizeof(struct gk_max_correct_dev_status));

  return fast;
}

extern "C" void
gk_max_correct_fast_cu_decode_status(
  const struct gk_max_correct_dev_status *dev_st, int num_comp,
  struct gkyl_gk_maxwellian_correct_status *out
)
{
  if (!dev_st || !out) {
    return;
  }
  out->iter_converged = (dev_st->failed != 0);
  out->num_iter = dev_st->max_iter;
  for (int i = 0; i < 4; ++i) {
    out->error[i] = 0.0;
  }
  int ncomp = num_comp;
  if (ncomp < 0) {
    ncomp = 0;
  } else if (ncomp > 4) {
    ncomp = 4;
  }
  for (int i = 0; i < ncomp; ++i) {
    double v = 0.0;
    memcpy(&v, &dev_st->err_bits[i], sizeof(double));
    out->error[i] = v;
  }
}

extern "C" void
gk_max_correct_fast_cu_advance_async(
  struct gk_max_correct_fast_cu *fast, struct gkyl_array *f_max,
  const struct gkyl_array *moms_target, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, bool fuse_init, double eps, int max_iter,
  bool use_last_converged, struct gk_max_correct_dev_status *status_slot_dev
)
{
  if (status_slot_dev) {
    gkyl_cu_check_capture(
      cudaMemsetAsync(status_slot_dev, 0, sizeof(*status_slot_dev), gkyl_cu_active_stream())
    );
  }
  if (!fast || !f_max || !moms_target || !phase_range || !conf_range ||
      phase_range->ndim != fast->cdim + 2 || conf_range->ndim != fast->cdim ||
      phase_range->volume <= 0 || conf_range->volume <= 0) {
    return;
  }
  const long vel_vol = phase_range->iac[fast->cdim];
  if (vel_vol <= 0) {
    return;
  }
  const long nconf = phase_range->volume / vel_vol;
  if (nconf <= 0) {
    return;
  }
  const unsigned int nblocks = (unsigned int)(nconf > 65535L ? 65535L : nconf);

  if (fast->cdim == 1) {
    if (fast->bimaxwellian) {
      gk_max_correct_fast_cu_ker<1, true>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    } else {
      gk_max_correct_fast_cu_ker<1, false>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    }
  } else if (fast->cdim == 2) {
    if (fast->bimaxwellian) {
      gk_max_correct_fast_cu_ker<2, true>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    } else {
      gk_max_correct_fast_cu_ker<2, false>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    }
  } else {
    if (fast->bimaxwellian) {
      gk_max_correct_fast_cu_ker<3, true>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    } else {
      gk_max_correct_fast_cu_ker<3, false>
        <<<nblocks, GK_MC_NTHREADS, fast->dyn_smem_bytes, gkyl_cu_active_stream()>>>(
          fast->dev, *phase_range, *conf_range, nconf, moms_target->on_dev, f_max->on_dev,
          fuse_init, fast->divide_jacobgeo, use_last_converged, eps, max_iter, status_slot_dev
        );
    }
  }
}

extern "C" struct gkyl_gk_maxwellian_correct_status
gk_max_correct_fast_cu_advance(
  struct gk_max_correct_fast_cu *fast, struct gkyl_array *f_max,
  const struct gkyl_array *moms_target, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, bool fuse_init, double eps, int max_iter,
  bool use_last_converged
)
{
  struct gkyl_gk_maxwellian_correct_status status;
  memset(&status, 0, sizeof(status));
  if (!fast || !f_max || !moms_target || !phase_range || !conf_range ||
      phase_range->ndim != fast->cdim + 2 || conf_range->ndim != fast->cdim ||
      phase_range->volume <= 0 || conf_range->volume <= 0) {
    status.iter_converged = (max_iter <= 0);
    status.num_iter = 0;
    return status;
  }

  gk_max_correct_fast_cu_advance_async(
    fast, f_max, moms_target, phase_range, conf_range, fuse_init, eps, max_iter, use_last_converged,
    fast->sync_status_dev
  );

  struct gk_max_correct_dev_status host_st;
  gkyl_cu_memcpy(&host_st, fast->sync_status_dev, sizeof(host_st), GKYL_CU_MEMCPY_D2H);
  gk_max_correct_fast_cu_decode_status(&host_st, fast->bimaxwellian ? 4 : 3, &status);
  return status;
}

extern "C" void
gk_max_correct_fast_cu_release(struct gk_max_correct_fast_cu *fast)
{
  if (!fast) {
    return;
  }
  gkyl_cu_free(fast->dev);
  gkyl_cu_free(fast->sync_status_dev);
  gkyl_velocity_map_release(fast->vel_map);
  gkyl_gk_geometry_release(fast->gk_geom);
  gkyl_free(fast);
}
