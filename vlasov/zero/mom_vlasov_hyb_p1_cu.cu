/* -*- c++ -*- */

#include <assert.h>
#include <atomic>
#include <cuda_runtime.h>
#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_vlasov_hyb_p1_priv.h>
#include <gkyl_util.h>
}

// Direct non-RDC CUDA M0 kernels for the Vlasov hybrid p=1 phase basis
// (p=1 tensor configuration space, p=2 tensor velocity space). Compiled with
// -rdc=false so there is no indirect momf_t call and no local-memory stack
// inflation (STACK:0, LOCAL:0): all state lives in scalar registers and the
// CTA reduction uses warp shuffles plus a small static shared array.
//
// The velocity weights of M0 are constant (only the zero velocity mode
// survives the velocity integral), so the algebra is straight-line:
//
//   modal:      out[i] = 2^(vdim/2)   * f[idx_c0(i)] * vol_fact
//   integrated: out[0] = 2^(ndim/2)   * f[0]          * vol_fact
//
// with vol_fact = prod_d dv_d / 2^vdim, matching the generated
// mom_vlasov_*_hyb_p1 algebra.

static constexpr int HYB_BLOCK_THREADS = 128; // 4 warps per CTA
static constexpr int HYB_NUM_WARPS = HYB_BLOCK_THREADS / 32;

struct gkyl_mom_hyb_p1_params {
  double vol_fact;
  double c0; // 2^(vdim/2) for modal M0, 2^(ndim/2) for integrated M0
  long base_m;
  long stride_m0;
  long stride_m1;
  long base_f;
  long stride_fc0;
  long stride_fc1;
  long stride_fv0;
  long stride_fv1;
  long stride_fv2;
  int idx0;
  int idx1;
  int idx2;
  int idx3;
  unsigned int ncx;
  unsigned int ncy;
  unsigned int nv0;
  unsigned int nv1;
  unsigned int nv2;
  unsigned long nconf;
  unsigned long nvel;
};

static int
mom_hyb_p1_cu_max_blocks(void)
{
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    return 1024;
  }
  static std::atomic<int> cached[64];
  int val = cached[dev].load(std::memory_order_relaxed);
  if (val == 0) {
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
      val = 8 * sm_count;
    } else {
      val = 1024;
    }
    cached[dev].store(val, std::memory_order_relaxed);
  }
  return val;
}

__device__ __forceinline__ static double
mom_hyb_warp_reduce_all(double val)
{
  val += __shfl_down_sync(0xffffffffu, val, 16);
  val += __shfl_down_sync(0xffffffffu, val, 8);
  val += __shfl_down_sync(0xffffffffu, val, 4);
  val += __shfl_down_sync(0xffffffffu, val, 2);
  val += __shfl_down_sync(0xffffffffu, val, 1);
  return val;
}

// Decode a flattened velocity-cell index into (v0,v1,v2).
__device__ __forceinline__ static void
mom_hyb_decode_vel(
  const gkyl_mom_hyb_p1_params &p, unsigned long v, unsigned int &v0, unsigned int &v1,
  unsigned int &v2
)
{
  unsigned long nv2 = (unsigned long)p.nv2;
  unsigned long nv1 = (unsigned long)p.nv1;
  v2 = (unsigned int)(v % nv2);
  v0 = (unsigned int)(v / nv2);
  v1 = (unsigned int)(v0 % nv1);
  v0 = (unsigned int)(v0 / nv1);
}

template <int CDIM>
__device__ __forceinline__ static void
mom_hyb_decode_conf(const gkyl_mom_hyb_p1_params &p, unsigned long c, long &off_f_c, long &off_m_c)
{
  if constexpr (CDIM == 1) {
    off_f_c = p.base_f + (long)c * p.stride_fc0;
    off_m_c = p.base_m + (long)c * p.stride_m0;
  } else {
    unsigned long ncy = (unsigned long)p.ncy;
    unsigned long c1 = c % ncy;
    unsigned long c0 = c / ncy;
    off_f_c = p.base_f + (long)c0 * p.stride_fc0 + (long)c1 * p.stride_fc1;
    off_m_c = p.base_m + (long)c0 * p.stride_m0 + (long)c1 * p.stride_m1;
  }
}

// Modal M0: NC configuration modes per cell (NC = 2^CDIM, <= 4).
template <int CDIM, int NC>
__global__ static void
mom_vlasov_hyb_p1_m0_cu_ker(
  gkyl_mom_hyb_p1_params p, const double *__restrict__ fin_d, double *__restrict__ mout_d
)
{
  __shared__ double smem[HYB_NUM_WARPS][4];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_hyb_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    for (unsigned long v = (unsigned long)tid; v < p.nvel; v += (unsigned long)HYB_BLOCK_THREADS) {
      unsigned int v0, v1, v2;
      mom_hyb_decode_vel(p, v, v0, v1, v2);
      const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                        (long)v2 * p.stride_fv2;
      if constexpr (NC >= 1) {
        a0 += p.c0 * f[p.idx0] * p.vol_fact;
      }
      if constexpr (NC >= 2) {
        a1 += p.c0 * f[p.idx1] * p.vol_fact;
      }
      if constexpr (NC >= 3) {
        a2 += p.c0 * f[p.idx2] * p.vol_fact;
      }
      if constexpr (NC >= 4) {
        a3 += p.c0 * f[p.idx3] * p.vol_fact;
      }
    }

    a0 = mom_hyb_warp_reduce_all(a0);
    a1 = mom_hyb_warp_reduce_all(a1);
    a2 = mom_hyb_warp_reduce_all(a2);
    a3 = mom_hyb_warp_reduce_all(a3);
    if (lane == 0) {
      smem[warp_id][0] = a0;
      smem[warp_id][1] = a1;
      smem[warp_id][2] = a2;
      smem[warp_id][3] = a3;
    }
    __syncthreads();

    if (tid < NC) {
      double s = 0.0;
      for (int w = 0; w < HYB_NUM_WARPS; ++w) {
        s += smem[w][tid];
      }
      mout_d[off_m_c + tid] = s;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Host-side index table: phase-basis coefficient index of (conf mode i,
// zero velocity mode). The hybrid basis is a tensor product, so the function
// equals conf_basis[i](z_conf) * (1/sqrt(2))^vdim at every point; matching the
// evaluated basis vectors at one generic point identifies it uniquely.
// ---------------------------------------------------------------------------
bool
gkyl_mom_vlasov_hyb_p1_idx_table(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis, int idx_c0[4]
)
{
  if (!conf_basis || !phase_basis || !idx_c0) {
    return false;
  }
  int cdim = conf_basis->ndim;
  int vdim = phase_basis->ndim - cdim;
  int ncb = conf_basis->num_basis;
  int npb = phase_basis->num_basis;
  if (cdim < 1 || cdim > 2 || vdim < 1 || vdim > 3 || ncb > 4 || npb > 128) {
    return false;
  }

  double z[6] = {0.3123, -0.4177, 0.5231, -0.2719, 0.1341, -0.3617};
  double bc[8] = {0.0};
  double bp[128] = {0.0};
  conf_basis->eval(z, bc);
  phase_basis->eval(z, bp);

  double vel0 = pow(1.0 / sqrt(2.0), (double)vdim);
  for (int i = 0; i < ncb; ++i) {
    double want = bc[i] * vel0;
    int found = -1;
    for (int j = 0; j < npb; ++j) {
      if (fabs(bp[j] - want) <= 1.0e-12 * (1.0 + fabs(want))) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      return false;
    }
    idx_c0[i] = found;
  }
  return true;
}

bool
gkyl_mom_vlasov_hyb_p1_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id,
  const struct gkyl_vlasov_velocity_map *vel_map, enum gkyl_distribution_moments mom_type,
  bool is_integrated, double v_thresh, double f_thresh, bool use_gpu
)
{
  if (!use_gpu || !conf_basis || !phase_basis) {
    return false;
  }
  if (phase_basis->b_type != GKYL_BASIS_MODAL_HYBRID || conf_basis->poly_order != 1 ||
      phase_basis->poly_order != 1) {
    return false;
  }
  if (model_id != GKYL_MODEL_DEFAULT) {
    return false;
  }
  // The fast path only claims modal M0; integrated moments and all other
  // moment types fall through to the stock gkyl_mom_calc_advance kernels.
  if (is_integrated || mom_type != GKYL_F_MOMENT_M0) {
    return false;
  }
  if (v_thresh > 0.0 || f_thresh > 0.0) {
    return false;
  }
  // Only an identity (uniform) velocity map is in scope.
  if (vel_map && !vel_map->is_identity) {
    return false;
  }
  int cdim = conf_basis->ndim;
  int vdim = phase_basis->ndim - cdim;
  if (!((cdim == 1 && vdim >= 1 && vdim <= 3) || (cdim == 2 && vdim >= 2 && vdim <= 3))) {
    return false;
  }
  if (phase_basis->num_basis != (1 << cdim) * (vdim == 1 ? 3 : (vdim == 2 ? 9 : 27))) {
    return false;
  }

  int idx_c0[4] = {0, 0, 0, 0};
  if (!gkyl_mom_vlasov_hyb_p1_idx_table(conf_basis, phase_basis, idx_c0)) {
    return false;
  }
  // idx_c0[0] must be the phase-basis constant mode, on which the integrated
  // moment formula also relies.
  return idx_c0[0] == 0;
}

void
gkyl_mom_vlasov_hyb_p1_advance_cu(
  const struct gkyl_mom_vlasov_hyb_p1_cfg *cfg, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *fin, struct gkyl_array *mout
)
{
  assert(cfg && phase_range && conf_range && fin && mout);

  int cdim = cfg->cdim;
  int vdim = cfg->vdim;
  assert(conf_range->ndim == cdim && phase_range->ndim == cdim + vdim);
  assert(fin->ncomp == (size_t)cfg->num_conf_basis * (vdim == 1 ? 3 : (vdim == 2 ? 9 : 27)));
  int nc = 1 << cdim;
  assert(!cfg->is_integrated && mout->ncomp == (size_t)nc);

  if (conf_range->volume <= 0) {
    return;
  }
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (phase_range->volume <= 0) {
    return;
  }

  gkyl_mom_hyb_p1_params p = {};
  p.vol_fact = cfg->vol_fact;
  p.c0 = pow(2.0, 0.5 * vdim);
  p.idx0 = cfg->idx_c0[0];
  p.idx1 = cfg->idx_c0[1];
  p.idx2 = cfg->idx_c0[2];
  p.idx3 = cfg->idx_c0[3];

  long nf = (long)fin->ncomp;
  p.base_f = gkyl_range_idx(phase_range, phase_range->lower) * nf;
  p.stride_fc0 = (long)phase_range->ac[1] * nf;
  p.stride_fc1 = (cdim == 2) ? (long)phase_range->ac[2] * nf : 0;
  p.stride_fv0 = (long)phase_range->ac[cdim + 1] * nf;
  p.stride_fv1 = (vdim >= 2) ? (long)phase_range->ac[cdim + 2] * nf : 0;
  p.stride_fv2 = (vdim >= 3) ? (long)phase_range->ac[cdim + 3] * nf : 0;

  // Anchor output at the configuration coordinates of phase_range->lower so a
  // shifted configuration subrange writes into its matching cells in conf_range.
  for (int d = 0; d < cdim; ++d) {
    assert(
      phase_range->lower[d] >= conf_range->lower[d] && phase_range->upper[d] <= conf_range->upper[d]
    );
  }
  long nm = (long)mout->ncomp;
  p.base_m = gkyl_range_idx(conf_range, phase_range->lower) * nm;
  p.stride_m0 = (long)conf_range->ac[1] * nm;
  p.stride_m1 = (cdim == 2) ? (long)conf_range->ac[2] * nm : 0;

  p.ncx = (unsigned int)gkyl_range_shape(phase_range, 0);
  p.ncy = (cdim == 2) ? (unsigned int)gkyl_range_shape(phase_range, 1) : 1u;
  p.nv0 = (unsigned int)gkyl_range_shape(phase_range, cdim + 0);
  p.nv1 = (vdim >= 2) ? (unsigned int)gkyl_range_shape(phase_range, cdim + 1) : 1u;
  p.nv2 = (vdim >= 3) ? (unsigned int)gkyl_range_shape(phase_range, cdim + 2) : 1u;
  p.nconf = (unsigned long)p.ncx * (unsigned long)p.ncy;
  p.nvel = (unsigned long)p.nv0 * (unsigned long)p.nv1 * (unsigned long)p.nv2;

  int max_blocks = mom_hyb_p1_cu_max_blocks();
  int nblocks = (p.nconf < (unsigned long)max_blocks) ? (int)p.nconf : max_blocks;
  if (nblocks < 1) {
    nblocks = 1;
  }

  const double *fin_d = (const double *)fin->data;
  double *mout_d = (double *)mout->data;

  switch (cdim) {
    case 1:
      mom_vlasov_hyb_p1_m0_cu_ker<1, 2>
        <<<nblocks, HYB_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, mout_d);
      break;
    case 2:
      mom_vlasov_hyb_p1_m0_cu_ker<2, 4>
        <<<nblocks, HYB_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, mout_d);
      break;
    default:
      assert(false);
      break;
  }
}
