/* -*- c++ -*- */

#include <assert.h>
#include <atomic>
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_vlasov_ser_p2_priv.h>
#include <gkyl_util.h>
}

// Direct non-RDC CUDA moment kernels for 1x3v and 2x3v modal serendipity p=2
// (GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, identity C^0 linear velocity map).
// Compiled with -rdc=false so no indirect momf_t call or local-memory stack
// inflation occurs (STACK:0, LOCAL:0), replacing per-phase-cell global atomicAdd
// with CTA-local warp-shuffle + shared-memory reductions.

static constexpr int MOM_BLOCK_THREADS = 128; // 4 warps per CTA
static constexpr int MOM_NUM_WARPS = MOM_BLOCK_THREADS / 32;

// Mathematical constants matching generated mom_vlasov_{1x3v,2x3v}_ser_p2.c.
static constexpr double MOM_2SQRT2 = 2.8284271247461907;
static constexpr double MOM_SQRT2 = 1.4142135623730951;
static constexpr double MOM_SQRT3 = 1.7320508075688772;
static constexpr double MOM_SQRT15 = 3.872983346207417;
static constexpr double MOM_2SQRT2_5 = 1.264911064067352;

// Integrated five-moment constants (1x3v and 2x3v).
static constexpr double MOM_INT1_C0 = 4.0;
static constexpr double MOM_INT1_C1 = 2.4494897427831783; // sqrt(6)
static constexpr double MOM_INT1_C2 = 5.477225575051662; // sqrt(30)
static constexpr double MOM_INT1_M2 = 1.4142135623730951; // sqrt(2)

static constexpr double MOM_INT2_C0 = 5.656854249492382; // 4*sqrt(2)
static constexpr double MOM_INT2_C1 = 3.4641016151377544; // 2*sqrt(3)
static constexpr double MOM_INT2_C2 = 7.745966692414834; // 2*sqrt(15)
static constexpr double MOM_INT2_M2 = 2.0;

// Phase-space basis index tables for 1x3v serendipity p=2 (NC=3, NC_V2=2, NF=48).
__device__ static constexpr uint8_t IDX1_C0[4] = {0, 1, 11, 0};
__device__ static constexpr uint8_t IDX1_VX1[4] = {2, 5, 19, 0};
__device__ static constexpr uint8_t IDX1_VY1[4] = {3, 6, 21, 0};
__device__ static constexpr uint8_t IDX1_VZ1[4] = {4, 8, 25, 0};
__device__ static constexpr uint8_t IDX1_VX2[4] = {12, 20, 0, 0};
__device__ static constexpr uint8_t IDX1_VY2[4] = {13, 23, 0, 0};
__device__ static constexpr uint8_t IDX1_VZ2[4] = {14, 28, 0, 0};
__device__ static constexpr uint8_t IDX1_VXVY[4] = {7, 15, 32, 0};
__device__ static constexpr uint8_t IDX1_VXVZ[4] = {9, 16, 35, 0};
__device__ static constexpr uint8_t IDX1_VYVZ[4] = {10, 17, 37, 0};

// Phase-space basis index tables for 2x3v serendipity p=2 (NC=8, NC_V2=4, NF=112).
__device__ static constexpr uint8_t IDX2_C0[8] = {0, 1, 2, 6, 16, 17, 31, 32};
__device__ static constexpr uint8_t IDX2_VX1[8] = {3, 7, 8, 21, 33, 34, 56, 57};
__device__ static constexpr uint8_t IDX2_VY1[8] = {4, 9, 10, 22, 37, 38, 59, 60};
__device__ static constexpr uint8_t IDX2_VZ1[8] = {5, 12, 13, 25, 43, 44, 68, 69};
__device__ static constexpr uint8_t IDX2_VX2[8] = {18, 35, 36, 58, 0, 0, 0, 0};
__device__ static constexpr uint8_t IDX2_VY2[8] = {19, 40, 41, 65, 0, 0, 0, 0};
__device__ static constexpr uint8_t IDX2_VZ2[8] = {20, 47, 48, 80, 0, 0, 0, 0};
__device__ static constexpr uint8_t IDX2_VXVY[8] = {11, 23, 24, 51, 61, 62, 87, 88};
__device__ static constexpr uint8_t IDX2_VXVZ[8] = {14, 26, 27, 52, 70, 71, 91, 92};
__device__ static constexpr uint8_t IDX2_VYVZ[8] = {15, 28, 29, 53, 74, 75, 94, 95};

template <int CDIM> struct mom_ser_p2_traits;

template <> struct mom_ser_p2_traits<1> {
  static constexpr int NC = 3;
  static constexpr int NC_V2 = 2;
  static constexpr int GROUP = 4; // power-of-2 lanes per vel cell (lanes 0..2 active)
  static constexpr int V_PER_WARP = 8;
  static constexpr double INT_C0 = MOM_INT1_C0;
  static constexpr double INT_C1 = MOM_INT1_C1;
  static constexpr double INT_C2 = MOM_INT1_C2;
  static constexpr double INT_M2 = MOM_INT1_M2;
  static constexpr int F_VX1_0 = 2;
  static constexpr int F_VY1_0 = 3;
  static constexpr int F_VZ1_0 = 4;
  static constexpr int F_VX2_0 = 12;
  static constexpr int F_VY2_0 = 13;
  static constexpr int F_VZ2_0 = 14;

  __device__ __forceinline__ static int c0(int k)
  {
    return IDX1_C0[k];
  }
  __device__ __forceinline__ static int vx1(int k)
  {
    return IDX1_VX1[k];
  }
  __device__ __forceinline__ static int vy1(int k)
  {
    return IDX1_VY1[k];
  }
  __device__ __forceinline__ static int vz1(int k)
  {
    return IDX1_VZ1[k];
  }
  __device__ __forceinline__ static int vx2(int k)
  {
    return IDX1_VX2[k];
  }
  __device__ __forceinline__ static int vy2(int k)
  {
    return IDX1_VY2[k];
  }
  __device__ __forceinline__ static int vz2(int k)
  {
    return IDX1_VZ2[k];
  }
  __device__ __forceinline__ static int vxvy(int k)
  {
    return IDX1_VXVY[k];
  }
  __device__ __forceinline__ static int vxvz(int k)
  {
    return IDX1_VXVZ[k];
  }
  __device__ __forceinline__ static int vyvz(int k)
  {
    return IDX1_VYVZ[k];
  }
};

template <> struct mom_ser_p2_traits<2> {
  static constexpr int NC = 8;
  static constexpr int NC_V2 = 4;
  static constexpr int GROUP = 8; // 8 lanes per vel cell (100% active)
  static constexpr int V_PER_WARP = 4;
  static constexpr double INT_C0 = MOM_INT2_C0;
  static constexpr double INT_C1 = MOM_INT2_C1;
  static constexpr double INT_C2 = MOM_INT2_C2;
  static constexpr double INT_M2 = MOM_INT2_M2;
  static constexpr int F_VX1_0 = 3;
  static constexpr int F_VY1_0 = 4;
  static constexpr int F_VZ1_0 = 5;
  static constexpr int F_VX2_0 = 18;
  static constexpr int F_VY2_0 = 19;
  static constexpr int F_VZ2_0 = 20;

  __device__ __forceinline__ static int c0(int k)
  {
    return IDX2_C0[k];
  }
  __device__ __forceinline__ static int vx1(int k)
  {
    return IDX2_VX1[k];
  }
  __device__ __forceinline__ static int vy1(int k)
  {
    return IDX2_VY1[k];
  }
  __device__ __forceinline__ static int vz1(int k)
  {
    return IDX2_VZ1[k];
  }
  __device__ __forceinline__ static int vx2(int k)
  {
    return IDX2_VX2[k];
  }
  __device__ __forceinline__ static int vy2(int k)
  {
    return IDX2_VY2[k];
  }
  __device__ __forceinline__ static int vz2(int k)
  {
    return IDX2_VZ2[k];
  }
  __device__ __forceinline__ static int vxvy(int k)
  {
    return IDX2_VXVY[k];
  }
  __device__ __forceinline__ static int vxvz(int k)
  {
    return IDX2_VXVZ[k];
  }
  __device__ __forceinline__ static int vyvz(int k)
  {
    return IDX2_VYVZ[k];
  }
};

struct gkyl_mom_ser_p2_params {
  double vol_fact;
  double dv10;
  double dv11;
  double dv12;
  long base_m;
  long stride_m0;
  long stride_m1;
  long base_f;
  long stride_fc0;
  long stride_fc1;
  long stride_fv0;
  long stride_fv1;
  long stride_fv2;
  long base_h;
  long stride_hv0;
  long stride_hv1;
  long stride_hv2;
  long base_jvel;
  long stride_jvel0;
  long stride_jvel1;
  long stride_jvel2;
  long base_vmap;
  long stride_vmap0;
  long stride_vmap1;
  long stride_vmap2;
  unsigned int ncx;
  unsigned int ncy;
  unsigned int nv0;
  unsigned int nv1;
  unsigned int nv2;
  unsigned long nconf;
  unsigned long nvel;
};

static int
mom_ser_p2_cu_max_blocks(void)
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
mom_warp_reduce_all(double val)
{
  val += __shfl_down_sync(0xffffffffu, val, 16);
  val += __shfl_down_sync(0xffffffffu, val, 8);
  val += __shfl_down_sync(0xffffffffu, val, 4);
  val += __shfl_down_sync(0xffffffffu, val, 2);
  val += __shfl_down_sync(0xffffffffu, val, 1);
  return val;
}

template <int GROUP>
__device__ __forceinline__ static double
mom_warp_reduce_grouped(double val)
{
  val += __shfl_down_sync(0xffffffffu, val, 16);
  val += __shfl_down_sync(0xffffffffu, val, 8);
  if constexpr (GROUP <= 4) {
    val += __shfl_down_sync(0xffffffffu, val, 4);
  }
  return val;
}

__device__ __forceinline__ static void
mom_decode_vel(
  const gkyl_mom_ser_p2_params &p, unsigned long v, unsigned int &v0, unsigned int &v1,
  unsigned int &v2
)
{
  unsigned long nv2 = (unsigned long)p.nv2;
  unsigned long nv1 = (unsigned long)p.nv1;
  v2 = (unsigned int)(v % nv2);
  unsigned long tmp = v / nv2;
  v1 = (unsigned int)(tmp % nv1);
  v0 = (unsigned int)(tmp / nv1);
}

template <int CDIM>
__device__ __forceinline__ static void
mom_decode_conf(const gkyl_mom_ser_p2_params &p, unsigned long c, long &off_f_c, long &off_m_c)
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

// --- Integrated five moments (M0, M1x, M1y, M1z, M2) -------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_int_five_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, const double *__restrict__ hamil_d,
  const double *__restrict__ jvel_d, double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][5];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
    for (unsigned long v = (unsigned long)tid; v < p.nvel; v += (unsigned long)MOM_BLOCK_THREADS) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                        (long)v2 * p.stride_fv2;
      const double *h = hamil_d + p.base_h + (long)v0 * p.stride_hv0 + (long)v1 * p.stride_hv1 +
                        (long)v2 * p.stride_hv2;
      const double *jv = jvel_d + p.base_jvel + (long)v0 * p.stride_jvel0 +
                         (long)v1 * p.stride_jvel1 + (long)v2 * p.stride_jvel2;

      double f0 = f[0];
      double fx1 = f[T::F_VX1_0];
      double fy1 = f[T::F_VY1_0];
      double fz1 = f[T::F_VZ1_0];
      double fx2 = f[T::F_VX2_0];
      double fy2 = f[T::F_VY2_0];
      double fz2 = f[T::F_VZ2_0];

      double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
      double h7 = h[7], h8 = h[8], h9 = h[9];

      double jvx_inv = 1.0 / jv[0];
      double jvy_inv = 1.0 / jv[3];
      double jvz_inv = 1.0 / jv[6];

      a0 += T::INT_C0 * f0 * p.vol_fact;
      a1 += (T::INT_C2 * fx1 * h7 + T::INT_C1 * f0 * h1) * p.dv10 * jvx_inv * p.vol_fact;
      a2 += (T::INT_C2 * fy1 * h8 + T::INT_C1 * f0 * h2) * p.dv11 * jvy_inv * p.vol_fact;
      a3 += (T::INT_C2 * fz1 * h9 + T::INT_C1 * f0 * h3) * p.dv12 * jvz_inv * p.vol_fact;
      a4 +=
        (T::INT_M2 * h9 * fz2 + T::INT_M2 * h8 * fy2 + T::INT_M2 * h7 * fx2 + T::INT_M2 * h3 * fz1 +
         T::INT_M2 * h2 * fy1 + T::INT_M2 * h1 * fx1 + T::INT_M2 * f0 * h0) *
        p.vol_fact;
    }

    a0 = mom_warp_reduce_all(a0);
    a1 = mom_warp_reduce_all(a1);
    a2 = mom_warp_reduce_all(a2);
    a3 = mom_warp_reduce_all(a3);
    a4 = mom_warp_reduce_all(a4);

    if (lane == 0) {
      smem[warp_id][0] = a0;
      smem[warp_id][1] = a1;
      smem[warp_id][2] = a2;
      smem[warp_id][3] = a3;
      smem[warp_id][4] = a4;
    }
    __syncthreads();

    if (tid < 5) {
      double s = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
      mout_d[off_m_c + tid] = s;
    }
    __syncthreads();
  }
}

// --- Modal M0 ----------------------------------------------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_m0_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][T::NC];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int lane_k = lane & (T::GROUP - 1);
  int v_in_warp = lane / T::GROUP;
  int v_tid = warp_id * T::V_PER_WARP + v_in_warp;
  int v_stride = MOM_NUM_WARPS * T::V_PER_WARP;
  bool active = (lane_k < T::NC);
  int idx_c0 = active ? T::c0(lane_k) : 0;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double a0 = 0.0;
    for (unsigned long v = (unsigned long)v_tid; v < p.nvel; v += (unsigned long)v_stride) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      if (active) {
        const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                          (long)v2 * p.stride_fv2;
        a0 += MOM_2SQRT2 * f[idx_c0] * p.vol_fact;
      }
    }

    a0 = mom_warp_reduce_grouped<T::GROUP>(a0);
    if (v_in_warp == 0 && active) {
      smem[warp_id][lane_k] = a0;
    }
    __syncthreads();

    if (tid < T::NC) {
      mout_d[off_m_c + tid] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
    __syncthreads();
  }
}

// --- Modal M1i (dH/dv) -------------------------------------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_m1_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, const double *__restrict__ hamil_d,
  const double *__restrict__ jvel_d, double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][3 * T::NC];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int lane_k = lane & (T::GROUP - 1);
  int v_in_warp = lane / T::GROUP;
  int v_tid = warp_id * T::V_PER_WARP + v_in_warp;
  int v_stride = MOM_NUM_WARPS * T::V_PER_WARP;
  bool active = (lane_k < T::NC);
  int idx_c0 = active ? T::c0(lane_k) : 0;
  int idx_vx1 = active ? T::vx1(lane_k) : 0;
  int idx_vy1 = active ? T::vy1(lane_k) : 0;
  int idx_vz1 = active ? T::vz1(lane_k) : 0;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double ax = 0.0, ay = 0.0, az = 0.0;
    for (unsigned long v = (unsigned long)v_tid; v < p.nvel; v += (unsigned long)v_stride) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      if (active) {
        const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                          (long)v2 * p.stride_fv2;
        const double *h = hamil_d + p.base_h + (long)v0 * p.stride_hv0 + (long)v1 * p.stride_hv1 +
                          (long)v2 * p.stride_hv2;
        const double *jv = jvel_d + p.base_jvel + (long)v0 * p.stride_jvel0 +
                           (long)v1 * p.stride_jvel1 + (long)v2 * p.stride_jvel2;

        double fc0 = f[idx_c0];
        double jvx_inv = 1.0 / jv[0];
        double jvy_inv = 1.0 / jv[3];
        double jvz_inv = 1.0 / jv[6];

        ax +=
          (MOM_SQRT15 * f[idx_vx1] * h[7] + MOM_SQRT3 * fc0 * h[1]) * p.dv10 * jvx_inv * p.vol_fact;
        ay +=
          (MOM_SQRT15 * f[idx_vy1] * h[8] + MOM_SQRT3 * fc0 * h[2]) * p.dv11 * jvy_inv * p.vol_fact;
        az +=
          (MOM_SQRT15 * f[idx_vz1] * h[9] + MOM_SQRT3 * fc0 * h[3]) * p.dv12 * jvz_inv * p.vol_fact;
      }
    }

    ax = mom_warp_reduce_grouped<T::GROUP>(ax);
    ay = mom_warp_reduce_grouped<T::GROUP>(ay);
    az = mom_warp_reduce_grouped<T::GROUP>(az);
    if (v_in_warp == 0 && active) {
      smem[warp_id][0 * T::NC + lane_k] = ax;
      smem[warp_id][1 * T::NC + lane_k] = ay;
      smem[warp_id][2 * T::NC + lane_k] = az;
    }
    __syncthreads();

    if (tid < 3 * T::NC) {
      mout_d[off_m_c + tid] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
    __syncthreads();
  }
}

// --- Modal M2 (H) ------------------------------------------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_m2_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, const double *__restrict__ hamil_d,
  double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][T::NC];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int lane_k = lane & (T::GROUP - 1);
  int v_in_warp = lane / T::GROUP;
  int v_tid = warp_id * T::V_PER_WARP + v_in_warp;
  int v_stride = MOM_NUM_WARPS * T::V_PER_WARP;
  bool active = (lane_k < T::NC);
  bool has_v2 = (lane_k < T::NC_V2);
  int idx_c0 = active ? T::c0(lane_k) : 0;
  int idx_vx1 = active ? T::vx1(lane_k) : 0;
  int idx_vy1 = active ? T::vy1(lane_k) : 0;
  int idx_vz1 = active ? T::vz1(lane_k) : 0;
  int idx_vx2 = has_v2 ? T::vx2(lane_k) : 0;
  int idx_vy2 = has_v2 ? T::vy2(lane_k) : 0;
  int idx_vz2 = has_v2 ? T::vz2(lane_k) : 0;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double a2 = 0.0;
    for (unsigned long v = (unsigned long)v_tid; v < p.nvel; v += (unsigned long)v_stride) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      if (active) {
        const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                          (long)v2 * p.stride_fv2;
        const double *h = hamil_d + p.base_h + (long)v0 * p.stride_hv0 + (long)v1 * p.stride_hv1 +
                          (long)v2 * p.stride_hv2;

        double sum = h[3] * f[idx_vz1] + h[2] * f[idx_vy1] + h[1] * f[idx_vx1] + h[0] * f[idx_c0];
        if (has_v2) {
          sum += h[9] * f[idx_vz2] + h[8] * f[idx_vy2] + h[7] * f[idx_vx2];
        }
        a2 += sum * p.vol_fact;
      }
    }

    a2 = mom_warp_reduce_grouped<T::GROUP>(a2);
    if (v_in_warp == 0 && active) {
      smem[warp_id][lane_k] = a2;
    }
    __syncthreads();

    if (tid < T::NC) {
      mout_d[off_m_c + tid] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
    __syncthreads();
  }
}

// --- Modal five moments (M0, M1x, M1y, M1z, M2) ------------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_five_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, const double *__restrict__ hamil_d,
  const double *__restrict__ jvel_d, double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][5 * T::NC];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int lane_k = lane & (T::GROUP - 1);
  int v_in_warp = lane / T::GROUP;
  int v_tid = warp_id * T::V_PER_WARP + v_in_warp;
  int v_stride = MOM_NUM_WARPS * T::V_PER_WARP;
  bool active = (lane_k < T::NC);
  bool has_v2 = (lane_k < T::NC_V2);
  int idx_c0 = active ? T::c0(lane_k) : 0;
  int idx_vx1 = active ? T::vx1(lane_k) : 0;
  int idx_vy1 = active ? T::vy1(lane_k) : 0;
  int idx_vz1 = active ? T::vz1(lane_k) : 0;
  int idx_vx2 = has_v2 ? T::vx2(lane_k) : 0;
  int idx_vy2 = has_v2 ? T::vy2(lane_k) : 0;
  int idx_vz2 = has_v2 ? T::vz2(lane_k) : 0;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double a0 = 0.0, ax = 0.0, ay = 0.0, az = 0.0, a2 = 0.0;
    for (unsigned long v = (unsigned long)v_tid; v < p.nvel; v += (unsigned long)v_stride) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      if (active) {
        const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                          (long)v2 * p.stride_fv2;
        const double *h = hamil_d + p.base_h + (long)v0 * p.stride_hv0 + (long)v1 * p.stride_hv1 +
                          (long)v2 * p.stride_hv2;
        const double *jv = jvel_d + p.base_jvel + (long)v0 * p.stride_jvel0 +
                           (long)v1 * p.stride_jvel1 + (long)v2 * p.stride_jvel2;

        double fc0 = f[idx_c0];
        double fvx1 = f[idx_vx1];
        double fvy1 = f[idx_vy1];
        double fvz1 = f[idx_vz1];

        double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
        double h7 = h[7], h8 = h[8], h9 = h[9];

        double jvx_inv = 1.0 / jv[0];
        double jvy_inv = 1.0 / jv[3];
        double jvz_inv = 1.0 / jv[6];

        a0 += MOM_2SQRT2 * fc0 * p.vol_fact;
        ax += (MOM_SQRT15 * fvx1 * h7 + MOM_SQRT3 * fc0 * h1) * p.dv10 * jvx_inv * p.vol_fact;
        ay += (MOM_SQRT15 * fvy1 * h8 + MOM_SQRT3 * fc0 * h2) * p.dv11 * jvy_inv * p.vol_fact;
        az += (MOM_SQRT15 * fvz1 * h9 + MOM_SQRT3 * fc0 * h3) * p.dv12 * jvz_inv * p.vol_fact;

        double sum2 = h3 * fvz1 + h2 * fvy1 + h1 * fvx1 + h0 * fc0;
        if (has_v2) {
          sum2 += h9 * f[idx_vz2] + h8 * f[idx_vy2] + h7 * f[idx_vx2];
        }
        a2 += sum2 * p.vol_fact;
      }
    }

    a0 = mom_warp_reduce_grouped<T::GROUP>(a0);
    ax = mom_warp_reduce_grouped<T::GROUP>(ax);
    ay = mom_warp_reduce_grouped<T::GROUP>(ay);
    az = mom_warp_reduce_grouped<T::GROUP>(az);
    a2 = mom_warp_reduce_grouped<T::GROUP>(a2);

    if (v_in_warp == 0 && active) {
      smem[warp_id][0 * T::NC + lane_k] = a0;
      smem[warp_id][1 * T::NC + lane_k] = ax;
      smem[warp_id][2 * T::NC + lane_k] = ay;
      smem[warp_id][3 * T::NC + lane_k] = az;
      smem[warp_id][4 * T::NC + lane_k] = a2;
    }
    __syncthreads();

    if (tid < 5 * T::NC) {
      mout_d[off_m_c + tid] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
    __syncthreads();
  }
}

// --- Modal M2ij (xx, xy, xz, yy, yz, zz) -------------------------------------

template <int CDIM>
__global__ static void
mom_vlasov_ser_p2_m2ij_cu_ker(
  gkyl_mom_ser_p2_params p, const double *__restrict__ fin_d, const double *__restrict__ vmap_d,
  double *__restrict__ mout_d
)
{
  using T = mom_ser_p2_traits<CDIM>;
  __shared__ double smem[MOM_NUM_WARPS][6 * T::NC];

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int lane_k = lane & (T::GROUP - 1);
  int v_in_warp = lane / T::GROUP;
  int v_tid = warp_id * T::V_PER_WARP + v_in_warp;
  int v_stride = MOM_NUM_WARPS * T::V_PER_WARP;
  bool active = (lane_k < T::NC);
  bool has_v2 = (lane_k < T::NC_V2);
  int idx_c0 = active ? T::c0(lane_k) : 0;
  int idx_vx1 = active ? T::vx1(lane_k) : 0;
  int idx_vy1 = active ? T::vy1(lane_k) : 0;
  int idx_vz1 = active ? T::vz1(lane_k) : 0;
  int idx_vx2 = has_v2 ? T::vx2(lane_k) : 0;
  int idx_vy2 = has_v2 ? T::vy2(lane_k) : 0;
  int idx_vz2 = has_v2 ? T::vz2(lane_k) : 0;
  int idx_vxvy = active ? T::vxvy(lane_k) : 0;
  int idx_vxvz = active ? T::vxvz(lane_k) : 0;
  int idx_vyvz = active ? T::vyvz(lane_k) : 0;

  for (unsigned long c = (unsigned long)blockIdx.x; c < p.nconf; c += (unsigned long)gridDim.x) {
    long off_f_c, off_m_c;
    mom_decode_conf<CDIM>(p, c, off_f_c, off_m_c);

    double axx = 0.0, axy = 0.0, axz = 0.0, ayy = 0.0, ayz = 0.0, azz = 0.0;
    for (unsigned long v = (unsigned long)v_tid; v < p.nvel; v += (unsigned long)v_stride) {
      unsigned int v0, v1, v2;
      mom_decode_vel(p, v, v0, v1, v2);
      if (active) {
        const double *f = fin_d + off_f_c + (long)v0 * p.stride_fv0 + (long)v1 * p.stride_fv1 +
                          (long)v2 * p.stride_fv2;
        const double *vm = vmap_d + p.base_vmap + (long)v0 * p.stride_vmap0 +
                           (long)v1 * p.stride_vmap1 + (long)v2 * p.stride_vmap2;

        double vx0 = vm[0], vx1 = vm[1];
        double vy0 = vm[4], vy1 = vm[5];
        double vz0 = vm[8], vz1 = vm[9];
        double vx0_sq = vx0 * vx0, vx1_sq = vx1 * vx1;
        double vy0_sq = vy0 * vy0, vy1_sq = vy1 * vy1;
        double vz0_sq = vz0 * vz0, vz1_sq = vz1 * vz1;

        double fc0 = f[idx_c0];
        double fvx1 = f[idx_vx1];
        double fvy1 = f[idx_vy1];
        double fvz1 = f[idx_vz1];

        double txx =
          MOM_SQRT2 * fc0 * vx1_sq + MOM_SQRT2 * fc0 * vx0_sq + MOM_2SQRT2 * vx0 * vx1 * fvx1;
        double tyy =
          MOM_SQRT2 * fc0 * vy1_sq + MOM_SQRT2 * fc0 * vy0_sq + MOM_2SQRT2 * vy0 * vy1 * fvy1;
        double tzz =
          MOM_SQRT2 * fc0 * vz1_sq + MOM_SQRT2 * fc0 * vz0_sq + MOM_2SQRT2 * vz0 * vz1 * fvz1;
        if (has_v2) {
          txx += MOM_2SQRT2_5 * f[idx_vx2] * vx1_sq;
          tyy += MOM_2SQRT2_5 * f[idx_vy2] * vy1_sq;
          tzz += MOM_2SQRT2_5 * f[idx_vz2] * vz1_sq;
        }
        axx += txx * p.vol_fact;
        ayy += tyy * p.vol_fact;
        azz += tzz * p.vol_fact;

        axy += (MOM_SQRT2 * vx1 * vy1 * f[idx_vxvy] + MOM_SQRT2 * vx0 * vy1 * fvy1 +
                MOM_SQRT2 * vy0 * vx1 * fvx1 + MOM_SQRT2 * fc0 * vx0 * vy0) *
               p.vol_fact;
        axz += (MOM_SQRT2 * vx1 * vz1 * f[idx_vxvz] + MOM_SQRT2 * vx0 * vz1 * fvz1 +
                MOM_SQRT2 * vz0 * vx1 * fvx1 + MOM_SQRT2 * fc0 * vx0 * vz0) *
               p.vol_fact;
        ayz += (MOM_SQRT2 * vy1 * vz1 * f[idx_vyvz] + MOM_SQRT2 * vy0 * vz1 * fvz1 +
                MOM_SQRT2 * vz0 * vy1 * fvy1 + MOM_SQRT2 * fc0 * vy0 * vz0) *
               p.vol_fact;
      }
    }

    axx = mom_warp_reduce_grouped<T::GROUP>(axx);
    axy = mom_warp_reduce_grouped<T::GROUP>(axy);
    axz = mom_warp_reduce_grouped<T::GROUP>(axz);
    ayy = mom_warp_reduce_grouped<T::GROUP>(ayy);
    ayz = mom_warp_reduce_grouped<T::GROUP>(ayz);
    azz = mom_warp_reduce_grouped<T::GROUP>(azz);

    if (v_in_warp == 0 && active) {
      smem[warp_id][0 * T::NC + lane_k] = axx;
      smem[warp_id][1 * T::NC + lane_k] = axy;
      smem[warp_id][2 * T::NC + lane_k] = axz;
      smem[warp_id][3 * T::NC + lane_k] = ayy;
      smem[warp_id][4 * T::NC + lane_k] = ayz;
      smem[warp_id][5 * T::NC + lane_k] = azz;
    }
    __syncthreads();

    if (tid < 6 * T::NC) {
      mout_d[off_m_c + tid] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
    __syncthreads();
  }
}

extern "C" {

bool
gkyl_mom_vlasov_ser_p2_supported(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis,
  enum gkyl_model_id model_id, enum gkyl_hamil_id hamil_id,
  const struct gkyl_vlasov_velocity_map *vel_map, enum gkyl_distribution_moments mom_type,
  bool is_integrated, double v_thresh, double f_thresh, bool use_gpu
)
{
  if (!use_gpu || !conf_basis || !phase_basis || !vel_map) {
    return false;
  }
  if (conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY ||
      phase_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return false;
  }
  int cdim = conf_basis->ndim;
  int pdim = phase_basis->ndim;
  if ((cdim != 1 && cdim != 2) || pdim != cdim + 3) {
    return false;
  }
  if (conf_basis->poly_order != 2 || phase_basis->poly_order != 2) {
    return false;
  }
  if (model_id != GKYL_MODEL_DEFAULT || hamil_id != GKYL_HAMIL_VEL_SPARSE) {
    return false;
  }
  if (!vel_map->is_identity || vel_map->rep != GKYL_VLASOV_VMAP_C0_LINEAR || !vel_map->is_mapped ||
      !vel_map->vmap || !vel_map->jacob_vel) {
    return false;
  }
  if (v_thresh > 0.0 || f_thresh > 0.0) {
    return false;
  }
  return gkyl_mom_vlasov_ser_p2_num_mom(mom_type, is_integrated) > 0;
}

void
gkyl_mom_vlasov_ser_p2_advance_cu(
  const struct gkyl_mom_vlasov_ser_p2_cfg *cfg, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *fin, struct gkyl_array *mout
)
{
  assert(cfg && phase_range && conf_range && fin && mout);
  int cdim = cfg->cdim;
  assert(cdim == 1 || cdim == 2);
  assert(conf_range->ndim == cdim && phase_range->ndim == cdim + 3);
  assert(gkyl_array_is_cu_dev(fin) && gkyl_array_is_cu_dev(mout));
  assert(fin->ncomp == (cdim == 1 ? 48u : 112u));

  if (conf_range->volume <= 0) {
    return;
  }
  if (phase_range->volume <= 0) {
    gkyl_array_clear_range(mout, 0.0, conf_range);
    return;
  }

  // If phase_range covers only a subset of conf_range in configuration space,
  // clear mout on conf_range first so uncovered conf cells are zeroed just like
  // stock gkyl_mom_calc_advance_cu while preserving ghosts.
  bool conf_matches = true;
  for (int d = 0; d < cdim; ++d) {
    if (phase_range->lower[d] != conf_range->lower[d] ||
        phase_range->upper[d] != conf_range->upper[d]) {
      conf_matches = false;
      break;
    }
  }
  if (!conf_matches) {
    gkyl_array_clear_range(mout, 0.0, conf_range);
  }

  int phase_lo_c[GKYL_MAX_CDIM] = {0};
  int phase_lo_v[3] = {0, 0, 0};
  for (int d = 0; d < cdim; ++d) {
    phase_lo_c[d] = phase_range->lower[d];
  }
  for (int d = 0; d < 3; ++d) {
    phase_lo_v[d] = phase_range->lower[cdim + d];
  }

  struct gkyl_mom_ser_p2_params p = {};
  const double *dx = cfg->phase_grid.dx;
  if (cfg->is_integrated) {
    p.vol_fact = (cdim == 1) ? (dx[0] * dx[1] * dx[2] * dx[3] * 0.0625) :
                               (dx[0] * dx[1] * dx[2] * dx[3] * dx[4] * 0.03125);
  } else {
    p.vol_fact = dx[cdim + 0] * dx[cdim + 1] * dx[cdim + 2] / 8.0;
  }
  p.dv10 = 2.0 / dx[cdim + 0];
  p.dv11 = 2.0 / dx[cdim + 1];
  p.dv12 = 2.0 / dx[cdim + 2];

  long m_nc = (long)mout->ncomp;
  long f_nc = (long)fin->ncomp;
  p.base_m = gkyl_range_idx(conf_range, phase_lo_c) * m_nc;
  p.stride_m0 = conf_range->ac[1] * m_nc;
  p.stride_m1 = (cdim == 2 ? conf_range->ac[2] : 0L) * m_nc;

  p.base_f = gkyl_range_idx(phase_range, phase_range->lower) * f_nc;
  p.stride_fc0 = phase_range->ac[1] * f_nc;
  p.stride_fc1 = (cdim == 2 ? phase_range->ac[2] : 0L) * f_nc;
  p.stride_fv0 = phase_range->ac[cdim + 1] * f_nc;
  p.stride_fv1 = phase_range->ac[cdim + 2] * f_nc;
  p.stride_fv2 = phase_range->ac[cdim + 3] * f_nc;

  if (cfg->hamil) {
    long h_nc = (long)cfg->hamil->ncomp;
    p.base_h = gkyl_range_idx(&cfg->hamil_range, phase_lo_v) * h_nc;
    p.stride_hv0 = cfg->hamil_range.ac[1] * h_nc;
    p.stride_hv1 = cfg->hamil_range.ac[2] * h_nc;
    p.stride_hv2 = cfg->hamil_range.ac[3] * h_nc;
  }
  if (cfg->vel_map && cfg->vel_map->jacob_vel) {
    long j_nc = (long)cfg->vel_map->jacob_vel->ncomp;
    p.base_jvel = gkyl_range_idx(&cfg->vel_range, phase_lo_v) * j_nc;
    p.stride_jvel0 = cfg->vel_range.ac[1] * j_nc;
    p.stride_jvel1 = cfg->vel_range.ac[2] * j_nc;
    p.stride_jvel2 = cfg->vel_range.ac[3] * j_nc;
  }
  if (cfg->vel_map && cfg->vel_map->vmap) {
    long vm_nc = (long)cfg->vel_map->vmap->ncomp;
    p.base_vmap = gkyl_range_idx(&cfg->vel_range, phase_lo_v) * vm_nc;
    p.stride_vmap0 = cfg->vel_range.ac[1] * vm_nc;
    p.stride_vmap1 = cfg->vel_range.ac[2] * vm_nc;
    p.stride_vmap2 = cfg->vel_range.ac[3] * vm_nc;
  }

  p.ncx = (unsigned int)gkyl_range_shape(phase_range, 0);
  p.ncy = (cdim == 2) ? (unsigned int)gkyl_range_shape(phase_range, 1) : 1u;
  p.nv0 = (unsigned int)gkyl_range_shape(phase_range, cdim + 0);
  p.nv1 = (unsigned int)gkyl_range_shape(phase_range, cdim + 1);
  p.nv2 = (unsigned int)gkyl_range_shape(phase_range, cdim + 2);
  p.nconf = (unsigned long)p.ncx * (unsigned long)p.ncy;
  p.nvel = (unsigned long)p.nv0 * (unsigned long)p.nv1 * (unsigned long)p.nv2;

  int max_blocks = mom_ser_p2_cu_max_blocks();
  int nblocks = (p.nconf < (unsigned long)max_blocks) ? (int)p.nconf : max_blocks;
  if (nblocks < 1) {
    nblocks = 1;
  }

  const double *fin_d = (const double *)fin->data;
  double *mout_d = (double *)mout->data;
  const double *hamil_d = cfg->hamil ? (const double *)cfg->hamil->data : 0;
  const double *jvel_d =
    (cfg->vel_map && cfg->vel_map->jacob_vel) ? (const double *)cfg->vel_map->jacob_vel->data : 0;
  const double *vmap_d =
    (cfg->vel_map && cfg->vel_map->vmap) ? (const double *)cfg->vel_map->vmap->data : 0;

  if (cfg->is_integrated) {
    assert(cfg->mom_type == GKYL_F_MOMENT_M0M1M2 && mout->ncomp == 5);
    assert(hamil_d && jvel_d);
    if (cdim == 1) {
      mom_vlasov_ser_p2_int_five_cu_ker<1>
        <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
          p, fin_d, hamil_d, jvel_d, mout_d
        );
    } else {
      mom_vlasov_ser_p2_int_five_cu_ker<2>
        <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
          p, fin_d, hamil_d, jvel_d, mout_d
        );
    }
    return;
  }

  int nc = (cdim == 1) ? 3 : 8;
  switch (cfg->mom_type) {
    case GKYL_F_MOMENT_M0:
      assert(mout->ncomp == (size_t)nc);
      if (cdim == 1) {
        mom_vlasov_ser_p2_m0_cu_ker<1>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, mout_d);
      } else {
        mom_vlasov_ser_p2_m0_cu_ker<2>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, mout_d);
      }
      break;

    case GKYL_F_MOMENT_M1:
    case GKYL_F_MOMENT_M1_FROM_H:
      assert(mout->ncomp == (size_t)(3 * nc));
      assert(hamil_d && jvel_d);
      if (cdim == 1) {
        mom_vlasov_ser_p2_m1_cu_ker<1><<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
          p, fin_d, hamil_d, jvel_d, mout_d
        );
      } else {
        mom_vlasov_ser_p2_m1_cu_ker<2><<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
          p, fin_d, hamil_d, jvel_d, mout_d
        );
      }
      break;

    case GKYL_F_MOMENT_M2:
    case GKYL_F_MOMENT_ENERGY:
      assert(mout->ncomp == (size_t)nc);
      assert(hamil_d);
      if (cdim == 1) {
        mom_vlasov_ser_p2_m2_cu_ker<1>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, hamil_d, mout_d);
      } else {
        mom_vlasov_ser_p2_m2_cu_ker<2>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, hamil_d, mout_d);
      }
      break;

    case GKYL_F_MOMENT_M0M1M2:
      assert(mout->ncomp == (size_t)(5 * nc));
      assert(hamil_d && jvel_d);
      if (cdim == 1) {
        mom_vlasov_ser_p2_five_cu_ker<1>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
            p, fin_d, hamil_d, jvel_d, mout_d
          );
      } else {
        mom_vlasov_ser_p2_five_cu_ker<2>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(
            p, fin_d, hamil_d, jvel_d, mout_d
          );
      }
      break;

    case GKYL_F_MOMENT_M2IJ:
      assert(mout->ncomp == (size_t)(6 * nc));
      assert(vmap_d);
      if (cdim == 1) {
        mom_vlasov_ser_p2_m2ij_cu_ker<1>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, vmap_d, mout_d);
      } else {
        mom_vlasov_ser_p2_m2ij_cu_ker<2>
          <<<nblocks, MOM_BLOCK_THREADS, 0, gkyl_cu_active_stream()>>>(p, fin_d, vmap_d, mout_d);
      }
      break;

    default:
      assert(false);
      break;
  }
}

} // extern "C"
