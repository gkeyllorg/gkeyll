/* -*- c++ -*- */

#include <atomic>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array_combine.h>
#include <gkyl_array_combine_priv.h>
#include <gkyl_util.h>
}

// Host-precomputed strip layout for range-aware combines. Outer dimensions (outside the largest
// common contiguous trailing strip) are stored innermost-first so device kernels decode strip
// offsets without calling gkyl_sub_range_inv_idx or allocating per-thread index arrays on stack.
struct combine_strip_desc {
  int n_outer;
  unsigned long off_a0;
  unsigned long off_b0;
  unsigned long shape[GKYL_MAX_DIM];
  unsigned long stride_a[GKYL_MAX_DIM];
  unsigned long stride_b[GKYL_MAX_DIM];
};

struct combine_strip_plan {
  struct combine_strip_desc desc;
  unsigned long nstrips;
  unsigned long strip_nelm;
  unsigned long total_nelm;
};

static struct combine_strip_plan
combine_build_strip_plan(
  const struct gkyl_range *range_a, const struct gkyl_range *range_b, size_t ncomp
)
{
  struct combine_strip_plan plan = {};
  long delta = 1;
  int outer_end = range_a->ndim;
  for (int d = range_a->ndim - 1; d >= 0; --d) {
    long shape_d = gkyl_range_shape(range_a, d);
    if (shape_d == 1 || (range_a->ac[d + 1] == delta && range_b->ac[d + 1] == delta)) {
      delta *= shape_d;
      outer_end = d;
    } else {
      break;
    }
  }

  unsigned long nc = (unsigned long)ncomp;
  plan.desc.off_a0 = (unsigned long)gkyl_range_idx(range_a, range_a->lower) * nc;
  plan.desc.off_b0 = (unsigned long)gkyl_range_idx(range_b, range_b->lower) * nc;
  plan.strip_nelm = (unsigned long)delta * nc;
  plan.total_nelm = (unsigned long)range_a->volume * nc;
  plan.nstrips = (unsigned long)(range_a->volume / delta);

  int n_outer = 0;
  for (int d = outer_end - 1; d >= 0; --d) {
    unsigned long sd = (unsigned long)gkyl_range_shape(range_a, d);
    if (sd == 1UL) {
      continue;
    }
    unsigned long sa = (unsigned long)range_a->ac[d + 1] * nc;
    unsigned long sb = (unsigned long)range_b->ac[d + 1] * nc;
    if (n_outer > 0 && sa == plan.desc.shape[n_outer - 1] * plan.desc.stride_a[n_outer - 1] &&
        sb == plan.desc.shape[n_outer - 1] * plan.desc.stride_b[n_outer - 1]) {
      plan.desc.shape[n_outer - 1] *= sd;
    } else {
      plan.desc.shape[n_outer] = sd;
      plan.desc.stride_a[n_outer] = sa;
      plan.desc.stride_b[n_outer] = sb;
      n_outer += 1;
    }
  }
  plan.desc.n_outer = n_outer;
  return plan;
}

static int
combine_cu_max_blocks(void)
{
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return 1024;
  }
  static std::atomic<int> cached_sm[64];
  if (dev >= 0 && dev < 64) {
    int sm = cached_sm[dev].load(std::memory_order_relaxed);
    if (sm > 0) {
      return sm * 8;
    }
  }
  int num_sms = 0;
  if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      num_sms <= 0) {
    return 1024;
  }
  if (dev >= 0 && dev < 64) {
    cached_sm[dev].store(num_sms, std::memory_order_relaxed);
  }
  return num_sms * 8;
}

static int
combine_cu_nblocks_1d(unsigned long nwork, int nthreads)
{
  unsigned long needed = (nwork + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  unsigned long cap = (unsigned long)combine_cu_max_blocks();
  if (needed > cap) {
    needed = cap;
  }
  return needed > 0UL ? (int)needed : 1;
}

static dim3
combine_cu_grid_2d(unsigned long nstrips, unsigned long strip_work, int nthreads)
{
  unsigned long cap = (unsigned long)combine_cu_max_blocks();
  unsigned long gy = nstrips < cap ? nstrips : cap;
  if (gy > 65535UL) {
    gy = 65535UL;
  }
  unsigned long needed_gx = (strip_work + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  unsigned long max_gx = cap / gy;
  if (max_gx < 1UL) {
    max_gx = 1UL;
  }
  unsigned long gx = needed_gx < max_gx ? needed_gx : max_gx;
  if (gx > 65535UL) {
    gx = 65535UL;
  }
  if (gx < 1UL) {
    gx = 1UL;
  }
  return dim3((unsigned int)gx, (unsigned int)gy, 1u);
}

static inline bool
ptr_is_double2_aligned(const void *p)
{
  return (((uintptr_t)p) & 15u) == 0u;
}

static bool
desc_strides_even(const struct combine_strip_desc *desc)
{
  for (int d = 0; d < desc->n_outer; ++d) {
    if ((desc->stride_a[d] & 1UL) != 0UL || (desc->stride_b[d] & 1UL) != 0UL) {
      return false;
    }
  }
  return true;
}

// Round the set kernel's product before the accumulate expressions. The build's contraction
// setting then applies to the same multiply-adds as in gkyl_array_accumulate_cu_kernel.
__device__ __forceinline__ double
combine2_op(double c1, double a1, double c2, double a2)
{
  double value = __dmul_rn(c1, a1);
  value += c2 * a2;
  return value;
}

__device__ __forceinline__ double
combine3_op(double c1, double a1, double c2, double a2, double c3, double a3)
{
  double value = __dmul_rn(c1, a1);
  value += c2 * a2;
  value += c3 * a3;
  return value;
}

__device__ __forceinline__ double2
combine2_op2(double c1, double2 a1, double c2, double2 a2)
{
  double2 r;
  r.x = combine2_op(c1, a1.x, c2, a2.x);
  r.y = combine2_op(c1, a1.y, c2, a2.y);
  return r;
}

__device__ __forceinline__ double2
combine3_op2(double c1, double2 a1, double c2, double2 a2, double c3, double2 a3)
{
  double2 r;
  r.x = combine3_op(c1, a1.x, c2, a2.x, c3, a3.x);
  r.y = combine3_op(c1, a1.y, c2, a2.y, c3, a3.y);
  return r;
}

__device__ __forceinline__ void
combine_strip_offsets(
  const struct combine_strip_desc &desc, unsigned long strip, unsigned long *off_a_out,
  unsigned long *off_b_out
)
{
  unsigned long rem = strip;
  unsigned long off_a = desc.off_a0;
  unsigned long off_b = desc.off_b0;
#pragma unroll
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    if (d + 1 < desc.n_outer) {
      unsigned long sd = desc.shape[d];
      unsigned long q = rem % sd;
      rem /= sd;
      off_a += q * desc.stride_a[d];
      off_b += q * desc.stride_b[d];
    } else if (d + 1 == desc.n_outer) {
      off_a += rem * desc.stride_a[d];
      off_b += rem * desc.stride_b[d];
    }
  }
  *off_a_out = off_a;
  *off_b_out = off_b;
}

// --- 2-input flat kernels (full array and single-strip range) ----------------

__global__ void
gkyl_array_combine_flat_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < nelm; linc += stride) {
    out_d[linc] = combine2_op(c1, arr1_d[linc], c2, arr2_d[linc]);
  }
}

__global__ void
gkyl_array_combine_flat_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long nelm
)
{
  unsigned long nvec = nelm >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long k = tid; k < nvec; k += stride) {
    out_v[k] = combine2_op2(c1, arr1_v[k], c2, arr2_v[k]);
  }
  if ((nelm & 1UL) && tid == 0UL) {
    unsigned long tail = nelm - 1UL;
    out_d[tail] = combine2_op(c1, arr1_d[tail], c2, arr2_d[tail]);
  }
}

// --- 3-input flat kernels (full array and single-strip range) ----------------

__global__ void
gkyl_array_combine3_flat_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < nelm; linc += stride) {
    out_d[linc] = combine3_op(c1, arr1_d[linc], c2, arr2_d[linc], c3, arr3_d[linc]);
  }
}

__global__ void
gkyl_array_combine3_flat_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long nelm
)
{
  unsigned long nvec = nelm >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  const double2 *arr3_v = (const double2 *)arr3_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long k = tid; k < nvec; k += stride) {
    out_v[k] = combine3_op2(c1, arr1_v[k], c2, arr2_v[k], c3, arr3_v[k]);
  }
  if ((nelm & 1UL) && tid == 0UL) {
    unsigned long tail = nelm - 1UL;
    out_d[tail] = combine3_op(c1, arr1_d[tail], c2, arr2_d[tail], c3, arr3_d[tail]);
  }
}

// --- 2-input affine strip kernels (n_outer == 1, e.g. 2x3v) ------------------

__global__ void
gkyl_array_combine_affine2d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long stride_a, unsigned long stride_b, unsigned long nstrips, unsigned long strip_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    double *o = out_d + strip * stride_a;
    const double *p1 = arr1_d + strip * stride_a;
    const double *p2 = arr2_d + strip * stride_b;
    for (unsigned long k = tid; k < strip_nelm; k += xstride) {
      o[k] = combine2_op(c1, p1[k], c2, p2[k]);
    }
  }
}

__global__ void
gkyl_array_combine_affine2d_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long stride_a, unsigned long stride_b, unsigned long nstrips, unsigned long strip_nelm
)
{
  unsigned long nvec = strip_nelm >> 1;
  unsigned long s_a2 = stride_a >> 1;
  unsigned long s_b2 = stride_b >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long base_a = strip * s_a2;
    unsigned long base_b = strip * s_b2;
    double2 *o = out_v + base_a;
    const double2 *p1 = arr1_v + base_a;
    const double2 *p2 = arr2_v + base_b;
    for (unsigned long k = tid; k < nvec; k += xstride) {
      o[k] = combine2_op2(c1, p1[k], c2, p2[k]);
    }
    if ((strip_nelm & 1UL) && tid == 0UL) {
      unsigned long tail = strip_nelm - 1UL;
      unsigned long ta = strip * stride_a + tail;
      unsigned long tb = strip * stride_b + tail;
      out_d[ta] = combine2_op(c1, arr1_d[ta], c2, arr2_d[tb]);
    }
  }
}

__global__ void
gkyl_array_combine_affine1d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long stride_a, unsigned long stride_b, unsigned long strip_nelm, unsigned long total_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < total_nelm; linc += stride) {
    unsigned long strip = linc / strip_nelm;
    unsigned long k = linc - strip * strip_nelm;
    unsigned long idx_a = strip * stride_a + k;
    unsigned long idx_b = strip * stride_b + k;
    out_d[idx_a] = combine2_op(c1, arr1_d[idx_a], c2, arr2_d[idx_b]);
  }
}

// --- 3-input affine strip kernels (n_outer == 1, e.g. 2x3v) ------------------

__global__ void
gkyl_array_combine3_affine2d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long stride_a, unsigned long stride_b, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    double *o = out_d + strip * stride_a;
    const double *p1 = arr1_d + strip * stride_a;
    const double *p2 = arr2_d + strip * stride_a;
    const double *p3 = arr3_d + strip * stride_b;
    for (unsigned long k = tid; k < strip_nelm; k += xstride) {
      o[k] = combine3_op(c1, p1[k], c2, p2[k], c3, p3[k]);
    }
  }
}

__global__ void
gkyl_array_combine3_affine2d_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long stride_a, unsigned long stride_b, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long nvec = strip_nelm >> 1;
  unsigned long s_a2 = stride_a >> 1;
  unsigned long s_b2 = stride_b >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  const double2 *arr3_v = (const double2 *)arr3_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long base_a = strip * s_a2;
    unsigned long base_b = strip * s_b2;
    double2 *o = out_v + base_a;
    const double2 *p1 = arr1_v + base_a;
    const double2 *p2 = arr2_v + base_a;
    const double2 *p3 = arr3_v + base_b;
    for (unsigned long k = tid; k < nvec; k += xstride) {
      o[k] = combine3_op2(c1, p1[k], c2, p2[k], c3, p3[k]);
    }
    if ((strip_nelm & 1UL) && tid == 0UL) {
      unsigned long tail = strip_nelm - 1UL;
      unsigned long ta = strip * stride_a + tail;
      unsigned long tb = strip * stride_b + tail;
      out_d[ta] = combine3_op(c1, arr1_d[ta], c2, arr2_d[ta], c3, arr3_d[tb]);
    }
  }
}

__global__ void
gkyl_array_combine3_affine1d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long stride_a, unsigned long stride_b, unsigned long strip_nelm,
  unsigned long total_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < total_nelm; linc += stride) {
    unsigned long strip = linc / strip_nelm;
    unsigned long k = linc - strip * strip_nelm;
    unsigned long idx_a = strip * stride_a + k;
    unsigned long idx_b = strip * stride_b + k;
    out_d[idx_a] = combine3_op(c1, arr1_d[idx_a], c2, arr2_d[idx_a], c3, arr3_d[idx_b]);
  }
}

// --- 2-input general multi-outer-dim strip kernels (n_outer >= 2) ------------

__global__ void
gkyl_array_combine_strips2d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  struct combine_strip_desc desc, unsigned long nstrips, unsigned long strip_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    double *o = out_d + off_a;
    const double *p1 = arr1_d + off_a;
    const double *p2 = arr2_d + off_b;
    for (unsigned long k = tid; k < strip_nelm; k += xstride) {
      o[k] = combine2_op(c1, p1[k], c2, p2[k]);
    }
  }
}

__global__ void
gkyl_array_combine_strips2d_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  struct combine_strip_desc desc, unsigned long nstrips, unsigned long strip_nelm
)
{
  unsigned long nvec = strip_nelm >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    double2 *o = out_v + (off_a >> 1);
    const double2 *p1 = arr1_v + (off_a >> 1);
    const double2 *p2 = arr2_v + (off_b >> 1);
    for (unsigned long k = tid; k < nvec; k += xstride) {
      o[k] = combine2_op2(c1, p1[k], c2, p2[k]);
    }
    if ((strip_nelm & 1UL) && tid == 0UL) {
      unsigned long tail = strip_nelm - 1UL;
      out_d[off_a + tail] = combine2_op(c1, arr1_d[off_a + tail], c2, arr2_d[off_b + tail]);
    }
  }
}

__global__ void
gkyl_array_combine_strips1d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  struct combine_strip_desc desc, unsigned long strip_nelm, unsigned long total_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < total_nelm; linc += stride) {
    unsigned long strip = linc / strip_nelm;
    unsigned long k = linc - strip * strip_nelm;
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    out_d[off_a + k] = combine2_op(c1, arr1_d[off_a + k], c2, arr2_d[off_b + k]);
  }
}

// --- 3-input general multi-outer-dim strip kernels (n_outer >= 2) ------------

__global__ void
gkyl_array_combine3_strips2d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, struct combine_strip_desc desc, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    double *o = out_d + off_a;
    const double *p1 = arr1_d + off_a;
    const double *p2 = arr2_d + off_a;
    const double *p3 = arr3_d + off_b;
    for (unsigned long k = tid; k < strip_nelm; k += xstride) {
      o[k] = combine3_op(c1, p1[k], c2, p2[k], c3, p3[k]);
    }
  }
}

__global__ void
gkyl_array_combine3_strips2d_vec2_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, struct combine_strip_desc desc, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long nvec = strip_nelm >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *arr1_v = (const double2 *)arr1_d;
  const double2 *arr2_v = (const double2 *)arr2_d;
  const double2 *arr3_v = (const double2 *)arr3_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long xstride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    double2 *o = out_v + (off_a >> 1);
    const double2 *p1 = arr1_v + (off_a >> 1);
    const double2 *p2 = arr2_v + (off_a >> 1);
    const double2 *p3 = arr3_v + (off_b >> 1);
    for (unsigned long k = tid; k < nvec; k += xstride) {
      o[k] = combine3_op2(c1, p1[k], c2, p2[k], c3, p3[k]);
    }
    if ((strip_nelm & 1UL) && tid == 0UL) {
      unsigned long tail = strip_nelm - 1UL;
      out_d[off_a + tail] =
        combine3_op(c1, arr1_d[off_a + tail], c2, arr2_d[off_a + tail], c3, arr3_d[off_b + tail]);
    }
  }
}

__global__ void
gkyl_array_combine3_strips1d_cu_kernel(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, struct combine_strip_desc desc, unsigned long strip_nelm,
  unsigned long total_nelm
)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < total_nelm; linc += stride) {
    unsigned long strip = linc / strip_nelm;
    unsigned long k = linc - strip * strip_nelm;
    unsigned long off_a, off_b;
    combine_strip_offsets(desc, strip, &off_a, &off_b);
    out_d[off_a + k] =
      combine3_op(c1, arr1_d[off_a + k], c2, arr2_d[off_a + k], c3, arr3_d[off_b + k]);
  }
}

// --- Host launch dispatchers -------------------------------------------------

static void
combine_launch_flat(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d,
  unsigned long nelm
)
{
  if (nelm == 0UL) {
    return;
  }
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  bool use_vec2 = nelm >= 2UL && ptr_is_double2_aligned(out_d) && ptr_is_double2_aligned(arr1_d) &&
                  ptr_is_double2_aligned(arr2_d);
  if (use_vec2) {
    int nblocks = combine_cu_nblocks_1d(nelm >> 1, nthreads);
    gkyl_array_combine_flat_vec2_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_d, c1, arr1_d, c2, arr2_d, nelm
    );
  } else {
    int nblocks = combine_cu_nblocks_1d(nelm, nthreads);
    gkyl_array_combine_flat_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_d, c1, arr1_d, c2, arr2_d, nelm
    );
  }
}

static void
combine3_launch_flat(
  double *out_d, double c1, const double *arr1_d, double c2, const double *arr2_d, double c3,
  const double *arr3_d, unsigned long nelm
)
{
  if (nelm == 0UL) {
    return;
  }
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  bool use_vec2 = nelm >= 2UL && ptr_is_double2_aligned(out_d) && ptr_is_double2_aligned(arr1_d) &&
                  ptr_is_double2_aligned(arr2_d) && ptr_is_double2_aligned(arr3_d);
  if (use_vec2) {
    int nblocks = combine_cu_nblocks_1d(nelm >> 1, nthreads);
    gkyl_array_combine3_flat_vec2_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_d, c1, arr1_d, c2, arr2_d, c3, arr3_d, nelm
    );
  } else {
    int nblocks = combine_cu_nblocks_1d(nelm, nthreads);
    gkyl_array_combine3_flat_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_d, c1, arr1_d, c2, arr2_d, c3, arr3_d, nelm
    );
  }
}

void
gkyl_array_combine_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2
)
{
  unsigned long nelm = (unsigned long)out->size * (unsigned long)out->ncomp;
  combine_launch_flat(
    (double *)out->data, c1, (const double *)arr1->data, c2, (const double *)arr2->data, nelm
  );
}

void
gkyl_array_combine3_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3
)
{
  unsigned long nelm = (unsigned long)out->size * (unsigned long)out->ncomp;
  combine3_launch_flat(
    (double *)out->data, c1, (const double *)arr1->data, c2, (const double *)arr2->data, c3,
    (const double *)arr3->data, nelm
  );
}

void
gkyl_array_combine_range_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *range, const struct gkyl_range *range2
)
{
  struct combine_strip_plan plan = combine_build_strip_plan(range, range2, out->ncomp);
  if (plan.total_nelm == 0UL) {
    return;
  }

  double *out_base = (double *)out->data;
  const double *arr1_base = (const double *)arr1->data;
  const double *arr2_base = (const double *)arr2->data;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;

  if (plan.nstrips == 1UL) {
    combine_launch_flat(
      out_base + plan.desc.off_a0, c1, arr1_base + plan.desc.off_a0, c2,
      arr2_base + plan.desc.off_b0, plan.total_nelm
    );
  } else if (plan.desc.n_outer == 1) {
    double *out_d = out_base + plan.desc.off_a0;
    const double *arr1_d = arr1_base + plan.desc.off_a0;
    const double *arr2_d = arr2_base + plan.desc.off_b0;
    unsigned long sa = plan.desc.stride_a[0];
    unsigned long sb = plan.desc.stride_b[0];
    if (plan.strip_nelm >= (unsigned long)nthreads) {
      bool use_vec2 = ptr_is_double2_aligned(out_d) && ptr_is_double2_aligned(arr1_d) &&
                      ptr_is_double2_aligned(arr2_d) && ((sa & 1UL) == 0UL) && ((sb & 1UL) == 0UL);
      dim3 dimBlock((unsigned int)nthreads, 1u, 1u);
      if (use_vec2) {
        dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm >> 1, nthreads);
        gkyl_array_combine_affine2d_vec2_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
          out_d, c1, arr1_d, c2, arr2_d, sa, sb, plan.nstrips, plan.strip_nelm
        );
      } else {
        dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm, nthreads);
        gkyl_array_combine_affine2d_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
          out_d, c1, arr1_d, c2, arr2_d, sa, sb, plan.nstrips, plan.strip_nelm
        );
      }
    } else {
      int nblocks = combine_cu_nblocks_1d(plan.total_nelm, nthreads);
      gkyl_array_combine_affine1d_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        out_d, c1, arr1_d, c2, arr2_d, sa, sb, plan.strip_nelm, plan.total_nelm
      );
    }
  } else if (plan.strip_nelm >= (unsigned long)nthreads) {
    bool use_vec2 = ptr_is_double2_aligned(out_base + plan.desc.off_a0) &&
                    ptr_is_double2_aligned(arr1_base + plan.desc.off_a0) &&
                    ptr_is_double2_aligned(arr2_base + plan.desc.off_b0) &&
                    ptr_is_double2_aligned(out_base) && ptr_is_double2_aligned(arr1_base) &&
                    ptr_is_double2_aligned(arr2_base) && desc_strides_even(&plan.desc);
    dim3 dimBlock((unsigned int)nthreads, 1u, 1u);
    if (use_vec2) {
      dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm >> 1, nthreads);
      gkyl_array_combine_strips2d_vec2_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out_base, c1, arr1_base, c2, arr2_base, plan.desc, plan.nstrips, plan.strip_nelm
      );
    } else {
      dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm, nthreads);
      gkyl_array_combine_strips2d_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out_base, c1, arr1_base, c2, arr2_base, plan.desc, plan.nstrips, plan.strip_nelm
      );
    }
  } else {
    int nblocks = combine_cu_nblocks_1d(plan.total_nelm, nthreads);
    gkyl_array_combine_strips1d_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_base, c1, arr1_base, c2, arr2_base, plan.desc, plan.strip_nelm, plan.total_nelm
    );
  }
}

void
gkyl_array_combine3_range_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3,
  const struct gkyl_range *range, const struct gkyl_range *range3
)
{
  struct combine_strip_plan plan = combine_build_strip_plan(range, range3, out->ncomp);
  if (plan.total_nelm == 0UL) {
    return;
  }

  double *out_base = (double *)out->data;
  const double *arr1_base = (const double *)arr1->data;
  const double *arr2_base = (const double *)arr2->data;
  const double *arr3_base = (const double *)arr3->data;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;

  if (plan.nstrips == 1UL) {
    combine3_launch_flat(
      out_base + plan.desc.off_a0, c1, arr1_base + plan.desc.off_a0, c2,
      arr2_base + plan.desc.off_a0, c3, arr3_base + plan.desc.off_b0, plan.total_nelm
    );
  } else if (plan.desc.n_outer == 1) {
    double *out_d = out_base + plan.desc.off_a0;
    const double *arr1_d = arr1_base + plan.desc.off_a0;
    const double *arr2_d = arr2_base + plan.desc.off_a0;
    const double *arr3_d = arr3_base + plan.desc.off_b0;
    unsigned long sa = plan.desc.stride_a[0];
    unsigned long sb = plan.desc.stride_b[0];
    if (plan.strip_nelm >= (unsigned long)nthreads) {
      bool use_vec2 = ptr_is_double2_aligned(out_d) && ptr_is_double2_aligned(arr1_d) &&
                      ptr_is_double2_aligned(arr2_d) && ptr_is_double2_aligned(arr3_d) &&
                      ((sa & 1UL) == 0UL) && ((sb & 1UL) == 0UL);
      dim3 dimBlock((unsigned int)nthreads, 1u, 1u);
      if (use_vec2) {
        dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm >> 1, nthreads);
        gkyl_array_combine3_affine2d_vec2_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
          out_d, c1, arr1_d, c2, arr2_d, c3, arr3_d, sa, sb, plan.nstrips, plan.strip_nelm
        );
      } else {
        dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm, nthreads);
        gkyl_array_combine3_affine2d_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
          out_d, c1, arr1_d, c2, arr2_d, c3, arr3_d, sa, sb, plan.nstrips, plan.strip_nelm
        );
      }
    } else {
      int nblocks = combine_cu_nblocks_1d(plan.total_nelm, nthreads);
      gkyl_array_combine3_affine1d_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        out_d, c1, arr1_d, c2, arr2_d, c3, arr3_d, sa, sb, plan.strip_nelm, plan.total_nelm
      );
    }
  } else if (plan.strip_nelm >= (unsigned long)nthreads) {
    bool use_vec2 = ptr_is_double2_aligned(out_base + plan.desc.off_a0) &&
                    ptr_is_double2_aligned(arr1_base + plan.desc.off_a0) &&
                    ptr_is_double2_aligned(arr2_base + plan.desc.off_a0) &&
                    ptr_is_double2_aligned(arr3_base + plan.desc.off_b0) &&
                    ptr_is_double2_aligned(out_base) && ptr_is_double2_aligned(arr1_base) &&
                    ptr_is_double2_aligned(arr2_base) && ptr_is_double2_aligned(arr3_base) &&
                    desc_strides_even(&plan.desc);
    dim3 dimBlock((unsigned int)nthreads, 1u, 1u);
    if (use_vec2) {
      dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm >> 1, nthreads);
      gkyl_array_combine3_strips2d_vec2_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out_base, c1, arr1_base, c2, arr2_base, c3, arr3_base, plan.desc, plan.nstrips,
        plan.strip_nelm
      );
    } else {
      dim3 dimGrid = combine_cu_grid_2d(plan.nstrips, plan.strip_nelm, nthreads);
      gkyl_array_combine3_strips2d_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out_base, c1, arr1_base, c2, arr2_base, c3, arr3_base, plan.desc, plan.nstrips,
        plan.strip_nelm
      );
    }
  } else {
    int nblocks = combine_cu_nblocks_1d(plan.total_nelm, nthreads);
    gkyl_array_combine3_strips1d_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      out_base, c1, arr1_base, c2, arr2_base, c3, arr3_base, plan.desc, plan.strip_nelm,
      plan.total_nelm
    );
  }
}
