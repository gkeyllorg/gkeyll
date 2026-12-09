/* -*- c++ -*- */

#include <assert.h>
#include <atomic>
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_maxwell_ser_p2_priv.h>
}

// Mathematical constants matching the stock modal serendipity p=2 Maxwell kernels.
static constexpr double GKYL_MX_SQRT3 = 1.732050807568877293527446341505872367;
static constexpr double GKYL_MX_SQRT5 = 2.236067977499789696409173668731276235;
static constexpr double GKYL_MX_SQRT15 = 3.872983346207416885179265399782399611;
static constexpr double GKYL_MX_SQRT3_4 = 0.433012701892219323381861585376468092;
static constexpr double GKYL_MX_SQRT5_4 = 0.559016994374947424102293417182819059;

struct gkyl_mx_ser_p2_params {
  double c2;
  double chi;
  double gamma;
  double c2chi;
  double c2gamma;
  double dx_inv[3];
  double c_over_dx[3];
  long base_idx;
  long stride[3];
  unsigned int shape[3];
  unsigned int ncells;
  size_t cfl_stride;
  size_t jp_stride;
};

static int
dg_maxwell_cu_max_blocks(void)
{
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess || dev < 0 || dev >= 64) {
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

__device__ __forceinline__ void
maxwell_coupling_x(int f, const gkyl_mx_ser_p2_params &p, int &src_f, double &coeff)
{
  switch (f) {
    case 0:
      src_f = 6;
      coeff = p.c2chi;
      break;
    case 1:
      src_f = 5;
      coeff = p.c2;
      break;
    case 2:
      src_f = 4;
      coeff = -p.c2;
      break;
    case 3:
      src_f = 7;
      coeff = p.gamma;
      break;
    case 4:
      src_f = 2;
      coeff = -1.0;
      break;
    case 5:
      src_f = 1;
      coeff = 1.0;
      break;
    case 6:
      src_f = 0;
      coeff = p.chi;
      break;
    default:
      src_f = 3;
      coeff = p.c2gamma;
      break;
  }
}

__device__ __forceinline__ void
maxwell_coupling_y(int f, const gkyl_mx_ser_p2_params &p, int &src_f, double &coeff)
{
  switch (f) {
    case 0:
      src_f = 5;
      coeff = -p.c2;
      break;
    case 1:
      src_f = 6;
      coeff = p.c2chi;
      break;
    case 2:
      src_f = 3;
      coeff = p.c2;
      break;
    case 3:
      src_f = 2;
      coeff = 1.0;
      break;
    case 4:
      src_f = 7;
      coeff = p.gamma;
      break;
    case 5:
      src_f = 0;
      coeff = -1.0;
      break;
    case 6:
      src_f = 1;
      coeff = p.chi;
      break;
    default:
      src_f = 4;
      coeff = p.c2gamma;
      break;
  }
}

__device__ __forceinline__ void
maxwell_coupling_z(int f, const gkyl_mx_ser_p2_params &p, int &src_f, double &coeff)
{
  switch (f) {
    case 0:
      src_f = 4;
      coeff = p.c2;
      break;
    case 1:
      src_f = 3;
      coeff = -p.c2;
      break;
    case 2:
      src_f = 6;
      coeff = p.c2chi;
      break;
    case 3:
      src_f = 1;
      coeff = -1.0;
      break;
    case 4:
      src_f = 0;
      coeff = 1.0;
      break;
    case 5:
      src_f = 7;
      coeff = p.gamma;
      break;
    case 6:
      src_f = 2;
      coeff = p.chi;
      break;
    default:
      src_f = 5;
      coeff = p.c2gamma;
      break;
  }
}

// Combined volume + central surface DG update along a 3-mode (p=2) Legendre line.
template <bool IS_IDENTITY_JACOB>
__device__ __forceinline__ void
maxwell_line3_accum(
  const double *__restrict__ ql, const double *__restrict__ qc, const double *__restrict__ qr,
  double jl, double jc, double jr, double scale, int m0, int m1, int m2, double &o0, double &o1,
  double &o2
)
{
  double fl, fr, qcm0_j, qcm1_j;
  if constexpr (IS_IDENTITY_JACOB) {
    fl = (0.25 * ql[m0] + GKYL_MX_SQRT3_4 * ql[m1] + GKYL_MX_SQRT5_4 * ql[m2]) +
         (0.25 * qc[m0] - GKYL_MX_SQRT3_4 * qc[m1] + GKYL_MX_SQRT5_4 * qc[m2]);
    fr = (0.25 * qr[m0] - GKYL_MX_SQRT3_4 * qr[m1] + GKYL_MX_SQRT5_4 * qr[m2]) +
         (0.25 * qc[m0] + GKYL_MX_SQRT3_4 * qc[m1] + GKYL_MX_SQRT5_4 * qc[m2]);
    qcm0_j = qc[m0];
    qcm1_j = qc[m1];
  } else {
    fl = (0.25 * ql[m0] + GKYL_MX_SQRT3_4 * ql[m1] + GKYL_MX_SQRT5_4 * ql[m2]) * jl +
         (0.25 * qc[m0] - GKYL_MX_SQRT3_4 * qc[m1] + GKYL_MX_SQRT5_4 * qc[m2]) * jc;
    fr = (0.25 * qr[m0] - GKYL_MX_SQRT3_4 * qr[m1] + GKYL_MX_SQRT5_4 * qr[m2]) * jr +
         (0.25 * qc[m0] + GKYL_MX_SQRT3_4 * qc[m1] + GKYL_MX_SQRT5_4 * qc[m2]) * jc;
    qcm0_j = qc[m0] * jc;
    qcm1_j = qc[m1] * jc;
  }
  double diff = fl - fr;
  o0 += scale * diff;
  o1 += scale * (GKYL_MX_SQRT3 * (qcm0_j - (fl + fr)));
  o2 += scale * (GKYL_MX_SQRT15 * qcm1_j + GKYL_MX_SQRT5 * diff);
}

// Combined volume + central surface DG update along a 2-mode (p=1) serendipity line.
template <bool IS_IDENTITY_JACOB>
__device__ __forceinline__ void
maxwell_line2_accum(
  const double *__restrict__ ql, const double *__restrict__ qc, const double *__restrict__ qr,
  double jl, double jc, double jr, double scale, int m0, int m1, double &o0, double &o1
)
{
  double fl, fr, qcm0_j;
  if constexpr (IS_IDENTITY_JACOB) {
    fl = (0.25 * ql[m0] + GKYL_MX_SQRT3_4 * ql[m1]) + (0.25 * qc[m0] - GKYL_MX_SQRT3_4 * qc[m1]);
    fr = (0.25 * qr[m0] - GKYL_MX_SQRT3_4 * qr[m1]) + (0.25 * qc[m0] + GKYL_MX_SQRT3_4 * qc[m1]);
    qcm0_j = qc[m0];
  } else {
    fl = (0.25 * ql[m0] + GKYL_MX_SQRT3_4 * ql[m1]) * jl +
         (0.25 * qc[m0] - GKYL_MX_SQRT3_4 * qc[m1]) * jc;
    fr = (0.25 * qr[m0] - GKYL_MX_SQRT3_4 * qr[m1]) * jr +
         (0.25 * qc[m0] + GKYL_MX_SQRT3_4 * qc[m1]) * jc;
    qcm0_j = qc[m0] * jc;
  }
  o0 += scale * (fl - fr);
  o1 += scale * (GKYL_MX_SQRT3 * (qcm0_j - (fl + fr)));
}

template <bool IS_IDENTITY_JACOB>
__global__ void
dg_maxwell_ser_p2_1x_cu_kernel(
  gkyl_mx_ser_p2_params p, const double *__restrict__ em_d, const double *__restrict__ jp_d,
  double *__restrict__ cfl_d, double *__restrict__ rhs_d
)
{
  constexpr long NB = 3;
  constexpr long NCOMP = 8 * NB;
  const long n_work = (long)p.ncells * 8;

  for (long tid = (long)blockIdx.x * blockDim.x + threadIdx.x; tid < n_work;
       tid += (long)gridDim.x * blockDim.x) {
    const unsigned int cell = (unsigned int)(tid >> 3);
    const int f = (int)(tid & 7);

    const long cidx = p.base_idx + (long)cell * p.stride[0];
    const long lidx = cidx - p.stride[0];
    const long ridx = cidx + p.stride[0];

    const double jlx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)lidx * p.jp_stride]);
    const double jcx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride]);
    const double jrx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)ridx * p.jp_stride]);

    int src_x = 0;
    double coeff_x = 0.0;
    maxwell_coupling_x(f, p, src_x, coeff_x);

    const double *ql = em_d + lidx * NCOMP + src_x * NB;
    const double *qc = em_d + cidx * NCOMP + src_x * NB;
    const double *qr = em_d + ridx * NCOMP + src_x * NB;

    double o0 = 0.0, o1 = 0.0, o2 = 0.0;
    maxwell_line3_accum<IS_IDENTITY_JACOB>(
      ql, qc, qr, jlx, jcx, jrx, coeff_x * p.dx_inv[0], 0, 1, 2, o0, o1, o2
    );

    double *out = rhs_d + cidx * NCOMP + f * NB;
    out[0] += o0;
    out[1] += o1;
    out[2] += o2;

    if (f == 0) {
      double cfl_freq = IS_IDENTITY_JACOB ? p.c_over_dx[0] : (p.c_over_dx[0] * jcx);
      cfl_d[(size_t)cidx * p.cfl_stride] += 5.0 * cfl_freq;
    }
  }
}

template <bool IS_IDENTITY_JACOB>
__global__ void
dg_maxwell_ser_p2_2x_cu_kernel(
  gkyl_mx_ser_p2_params p, const double *__restrict__ em_d, const double *__restrict__ jp_d,
  double *__restrict__ cfl_d, double *__restrict__ rhs_d
)
{
  constexpr long NB = 8;
  constexpr long NCOMP = 8 * NB;
  const long n_work = (long)p.ncells * 8;

  for (long tid = (long)blockIdx.x * blockDim.x + threadIdx.x; tid < n_work;
       tid += (long)gridDim.x * blockDim.x) {
    const unsigned int cell = (unsigned int)(tid >> 3);
    const int f = (int)(tid & 7);

    const unsigned int i0 = cell / p.shape[1];
    const unsigned int i1 = cell - i0 * p.shape[1];
    const long cidx = p.base_idx + (long)i0 * p.stride[0] + (long)i1 * p.stride[1];

    double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
    double o4 = 0.0, o5 = 0.0, o6 = 0.0, o7 = 0.0;

    // Direction 0 (x).
    const long lx = cidx - p.stride[0];
    const long rx = cidx + p.stride[0];
    const double jlx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)lx * p.jp_stride]);
    const double jcx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride]);
    const double jrx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)rx * p.jp_stride]);
    {
      int src_x = 0;
      double coeff_x = 0.0;
      maxwell_coupling_x(f, p, src_x, coeff_x);
      const double scale_x = coeff_x * p.dx_inv[0];
      const double *ql = em_d + lx * NCOMP + src_x * NB;
      const double *qc = em_d + cidx * NCOMP + src_x * NB;
      const double *qr = em_d + rx * NCOMP + src_x * NB;

      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 0, 1, 4, o0, o1, o4
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 2, 3, 6, o2, o3, o6
      );
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlx, jcx, jrx, scale_x, 5, 7, o5, o7);
    }

    // Direction 1 (y).
    const long ly = cidx - p.stride[1];
    const long ry = cidx + p.stride[1];
    const double jly = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)ly * p.jp_stride + 3]);
    const double jcy = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride + 3]);
    const double jry = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)ry * p.jp_stride + 3]);
    {
      int src_y = 0;
      double coeff_y = 0.0;
      maxwell_coupling_y(f, p, src_y, coeff_y);
      const double scale_y = coeff_y * p.dx_inv[1];
      const double *ql = em_d + ly * NCOMP + src_y * NB;
      const double *qc = em_d + cidx * NCOMP + src_y * NB;
      const double *qr = em_d + ry * NCOMP + src_y * NB;

      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 0, 2, 5, o0, o2, o5
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 1, 3, 7, o1, o3, o7
      );
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jly, jcy, jry, scale_y, 4, 6, o4, o6);
    }

    double *out = rhs_d + cidx * NCOMP + f * NB;
    out[0] += o0;
    out[1] += o1;
    out[2] += o2;
    out[3] += o3;
    out[4] += o4;
    out[5] += o5;
    out[6] += o6;
    out[7] += o7;

    if (f == 0) {
      double cfl_freq = IS_IDENTITY_JACOB ? (p.c_over_dx[0] + p.c_over_dx[1]) :
                                            (p.c_over_dx[0] * jcx + p.c_over_dx[1] * jcy);
      cfl_d[(size_t)cidx * p.cfl_stride] += 5.0 * cfl_freq;
    }
  }
}

template <bool IS_IDENTITY_JACOB>
__global__ void
dg_maxwell_ser_p2_3x_cu_kernel(
  gkyl_mx_ser_p2_params p, const double *__restrict__ em_d, const double *__restrict__ jp_d,
  double *__restrict__ cfl_d, double *__restrict__ rhs_d
)
{
  constexpr long NB = 20;
  constexpr long NCOMP = 8 * NB;
  const long n_work = (long)p.ncells * 8;

  for (long tid = (long)blockIdx.x * blockDim.x + threadIdx.x; tid < n_work;
       tid += (long)gridDim.x * blockDim.x) {
    const unsigned int cell = (unsigned int)(tid >> 3);
    const int f = (int)(tid & 7);

    const unsigned int tmp = cell / p.shape[2];
    const unsigned int i2 = cell - tmp * p.shape[2];
    const unsigned int i0 = tmp / p.shape[1];
    const unsigned int i1 = tmp - i0 * p.shape[1];
    const long cidx =
      p.base_idx + (long)i0 * p.stride[0] + (long)i1 * p.stride[1] + (long)i2 * p.stride[2];

    double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0, o4 = 0.0;
    double o5 = 0.0, o6 = 0.0, o7 = 0.0, o8 = 0.0, o9 = 0.0;
    double o10 = 0.0, o11 = 0.0, o12 = 0.0, o13 = 0.0, o14 = 0.0;
    double o15 = 0.0, o16 = 0.0, o17 = 0.0, o18 = 0.0, o19 = 0.0;

    // Direction 0 (x).
    const long lx = cidx - p.stride[0];
    const long rx = cidx + p.stride[0];
    const double jlx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)lx * p.jp_stride]);
    const double jcx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride]);
    const double jrx = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)rx * p.jp_stride]);
    {
      int src_x = 0;
      double coeff_x = 0.0;
      maxwell_coupling_x(f, p, src_x, coeff_x);
      const double scale_x = coeff_x * p.dx_inv[0];
      const double *ql = em_d + lx * NCOMP + src_x * NB;
      const double *qc = em_d + cidx * NCOMP + src_x * NB;
      const double *qr = em_d + rx * NCOMP + src_x * NB;

      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 0, 1, 7, o0, o1, o7
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 2, 4, 11, o2, o4, o11
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 3, 5, 13, o3, o5, o13
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlx, jcx, jrx, scale_x, 6, 10, 17, o6, o10, o17
      );
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlx, jcx, jrx, scale_x, 8, 12, o8, o12);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlx, jcx, jrx, scale_x, 9, 15, o9, o15);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlx, jcx, jrx, scale_x, 14, 18, o14, o18);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlx, jcx, jrx, scale_x, 16, 19, o16, o19);
    }

    // Direction 1 (y).
    const long ly = cidx - p.stride[1];
    const long ry = cidx + p.stride[1];
    const double jly = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)ly * p.jp_stride + 3]);
    const double jcy = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride + 3]);
    const double jry = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)ry * p.jp_stride + 3]);
    {
      int src_y = 0;
      double coeff_y = 0.0;
      maxwell_coupling_y(f, p, src_y, coeff_y);
      const double scale_y = coeff_y * p.dx_inv[1];
      const double *ql = em_d + ly * NCOMP + src_y * NB;
      const double *qc = em_d + cidx * NCOMP + src_y * NB;
      const double *qr = em_d + ry * NCOMP + src_y * NB;

      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 0, 2, 8, o0, o2, o8
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 1, 4, 12, o1, o4, o12
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 3, 6, 14, o3, o6, o14
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jly, jcy, jry, scale_y, 5, 10, 18, o5, o10, o18
      );
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jly, jcy, jry, scale_y, 7, 11, o7, o11);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jly, jcy, jry, scale_y, 9, 16, o9, o16);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jly, jcy, jry, scale_y, 13, 17, o13, o17);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jly, jcy, jry, scale_y, 15, 19, o15, o19);
    }

    // Direction 2 (z).
    const long lz = cidx - p.stride[2];
    const long rz = cidx + p.stride[2];
    const double jlz = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)lz * p.jp_stride + 6]);
    const double jcz = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)cidx * p.jp_stride + 6]);
    const double jrz = IS_IDENTITY_JACOB ? 1.0 : (1.0 / jp_d[(size_t)rz * p.jp_stride + 6]);
    {
      int src_z = 0;
      double coeff_z = 0.0;
      maxwell_coupling_z(f, p, src_z, coeff_z);
      const double scale_z = coeff_z * p.dx_inv[2];
      const double *ql = em_d + lz * NCOMP + src_z * NB;
      const double *qc = em_d + cidx * NCOMP + src_z * NB;
      const double *qr = em_d + rz * NCOMP + src_z * NB;

      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlz, jcz, jrz, scale_z, 0, 3, 9, o0, o3, o9
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlz, jcz, jrz, scale_z, 1, 5, 15, o1, o5, o15
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlz, jcz, jrz, scale_z, 2, 6, 16, o2, o6, o16
      );
      maxwell_line3_accum<IS_IDENTITY_JACOB>(
        ql, qc, qr, jlz, jcz, jrz, scale_z, 4, 10, 19, o4, o10, o19
      );
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlz, jcz, jrz, scale_z, 7, 13, o7, o13);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlz, jcz, jrz, scale_z, 8, 14, o8, o14);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlz, jcz, jrz, scale_z, 11, 17, o11, o17);
      maxwell_line2_accum<IS_IDENTITY_JACOB>(ql, qc, qr, jlz, jcz, jrz, scale_z, 12, 18, o12, o18);
    }

    double *out = rhs_d + cidx * NCOMP + f * NB;
    out[0] += o0;
    out[1] += o1;
    out[2] += o2;
    out[3] += o3;
    out[4] += o4;
    out[5] += o5;
    out[6] += o6;
    out[7] += o7;
    out[8] += o8;
    out[9] += o9;
    out[10] += o10;
    out[11] += o11;
    out[12] += o12;
    out[13] += o13;
    out[14] += o14;
    out[15] += o15;
    out[16] += o16;
    out[17] += o17;
    out[18] += o18;
    out[19] += o19;

    if (f == 0) {
      double cfl_freq = IS_IDENTITY_JACOB ?
                          (p.c_over_dx[0] + p.c_over_dx[1] + p.c_over_dx[2]) :
                          (p.c_over_dx[0] * jcx + p.c_over_dx[1] * jcy + p.c_over_dx[2] * jcz);
      cfl_d[(size_t)cidx * p.cfl_stride] += 5.0 * cfl_freq;
    }
  }
}

extern "C" bool
gkyl_dg_maxwell_ser_p2_supported(
  const struct gkyl_basis *cbasis, enum gkyl_field_id field_id, bool use_gpu
)
{
  if (!use_gpu || !cbasis) {
    return false;
  }
  if (field_id != GKYL_FIELD_E_B) {
    return false;
  }
  if (cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || cbasis->poly_order != 2) {
    return false;
  }
  return cbasis->ndim >= 1 && cbasis->ndim <= 3;
}

extern "C" void
gkyl_dg_maxwell_ser_p2_advance_cu(
  const struct gkyl_dg_maxwell_ser_p2_inp *inp, const struct gkyl_array *em,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(inp && inp->grid && inp->conf_range);
  assert(inp->is_identity_jacob || inp->jacob_pos);
  assert(em && cflrate && rhs);
  assert(em != rhs);
  assert(gkyl_array_is_cu_dev(em) && gkyl_array_is_cu_dev(rhs));
  assert(gkyl_array_is_cu_dev(cflrate));
  assert(inp->is_identity_jacob || gkyl_array_is_cu_dev(inp->jacob_pos));

  const struct gkyl_range *r = inp->conf_range;
  const int cdim = inp->grid->ndim;
  assert(cdim >= 1 && cdim <= 3);
  assert(r->ndim == cdim);
  assert(r->volume >= 0 && r->volume <= 0x7fffffffL);

  static const size_t nb_by_dim[4] = {0, 3, 8, 20};
  const size_t ncomp = 8 * nb_by_dim[cdim];
  assert(em->ncomp == ncomp && rhs->ncomp == ncomp);
  assert(cflrate->ncomp >= 1);
  assert(inp->is_identity_jacob || inp->jacob_pos->ncomp >= (size_t)(3 * cdim - 2));

  if (r->volume == 0) {
    return;
  }

  gkyl_mx_ser_p2_params p = {};
  const double c = inp->light_speed;
  p.c2 = c * c;
  p.chi = c * inp->elc_error_speed_factor;
  p.gamma = c * inp->mgn_error_speed_factor;
  p.c2chi = p.c2 * p.chi;
  p.c2gamma = p.c2 * p.gamma;

  int idx0[GKYL_MAX_CDIM] = {0, 0, 0};
  for (int d = 0; d < cdim; ++d) {
    idx0[d] = r->lower[d];
  }
  p.base_idx = gkyl_range_idx(r, idx0);
  p.ncells = (unsigned int)r->volume;
  p.cfl_stride = cflrate->ncomp;
  p.jp_stride = inp->jacob_pos ? inp->jacob_pos->ncomp : 0;

  for (int d = 0; d < cdim; ++d) {
    p.dx_inv[d] = 2.0 / inp->grid->dx[d];
    p.c_over_dx[d] = c / inp->grid->dx[d];
    p.shape[d] = (unsigned int)gkyl_range_shape(r, d);
    int idx1[GKYL_MAX_CDIM] = {idx0[0], idx0[1], idx0[2]};
    idx1[d] += 1;
    p.stride[d] = gkyl_range_idx(r, idx1) - p.base_idx;
  }

  const double *em_d = (const double *)em->data;
  const double *jp_d = inp->jacob_pos ? (const double *)inp->jacob_pos->data : 0;
  double *cfl_d = (double *)cflrate->data;
  double *rhs_d = (double *)rhs->data;

  const long n_work = (long)p.ncells * 8;
  const int nthreads = 128;
  const long raw_blocks = (n_work + nthreads - 1) / nthreads;
  const int max_blocks = dg_maxwell_cu_max_blocks();
  const int nblocks = raw_blocks < (long)max_blocks ? (int)raw_blocks : max_blocks;

  if (inp->is_identity_jacob) {
    if (cdim == 1) {
      dg_maxwell_ser_p2_1x_cu_kernel<true>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    } else if (cdim == 2) {
      dg_maxwell_ser_p2_2x_cu_kernel<true>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    } else {
      dg_maxwell_ser_p2_3x_cu_kernel<true>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    }
  } else {
    if (cdim == 1) {
      dg_maxwell_ser_p2_1x_cu_kernel<false>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    } else if (cdim == 2) {
      dg_maxwell_ser_p2_2x_cu_kernel<false>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    } else {
      dg_maxwell_ser_p2_3x_cu_kernel<false>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(p, em_d, jp_d, cfl_d, rhs_d);
    }
  }
}
