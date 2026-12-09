/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) charge-exchange reaction-rate kernels.
// The five serendipity kernels are inlined into this TU and dispatched on the
// host by (cdim, poly_order) to five direct __global__ kernels. No device
// function pointers are taken or called, so the TU compiles with STACK:0,
// LOCAL:0 without relocatable device code.
//
// The generated kernel bodies are renamed with private macros so that their
// internal linkage symbols can never clash with the serendipity kernels
// compiled from gkyl_dg_cx_kernels.h into the host/device passes of dg_cx.c.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_cx.h>
#include <gkyl_util.h>
}

// Inline the generated sigma_cx_* kernels with private names so a future
// non-static definition cannot collide with the kernel objects. The generated
// header already marks them static inline; nvcc inlines them directly into the
// fixed-dimension dispatch kernels below.
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__
#define sigma_cx_1x_ser_p1 dg_cx_direct_sigma_cx_1x_ser_p1
#define sigma_cx_1x_ser_p2 dg_cx_direct_sigma_cx_1x_ser_p2
#define sigma_cx_2x_ser_p1 dg_cx_direct_sigma_cx_2x_ser_p1
#define sigma_cx_2x_ser_p2 dg_cx_direct_sigma_cx_2x_ser_p2
#define sigma_cx_3x_ser_p1 dg_cx_direct_sigma_cx_3x_ser_p1

extern "C" {
#include <gkyl_dg_cx_kernels.h>

// The reaction-rate table/choose_kern in the private header is only used by
// the CPU updater. Force them to be host objects here (an unused device
// function-pointer table would defeat -rdc=false).
#undef GKYL_CU_D
#define GKYL_CU_D
#include <gkyl_dg_cx_priv.h>
#undef GKYL_CU_D
#define GKYL_CU_D __device__
}

#undef sigma_cx_1x_ser_p1
#undef sigma_cx_1x_ser_p2
#undef sigma_cx_2x_ser_p1
#undef sigma_cx_2x_ser_p2
#undef sigma_cx_3x_ser_p1
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__

// Compile-time dispatch from (CDIM, POLY_ORDER) to the direct kernel body.
template <int CDIM, int POLY_ORDER> struct dg_cx_sigma_eval;

#define DG_CX_SIGMA_SPEC(CDIM, POLY_ORDER, FN)                                                    \
  template <> struct dg_cx_sigma_eval<CDIM, POLY_ORDER> {                                         \
    static __device__ __forceinline__ double eval(                                                \
      const double a, const double b, double vt_sq_ion_min, double vt_sq_neut_min,                \
      const double *maxwellian_moms_ion, const double *maxwellian_moms_neut, const double *u_ion, \
      double *v_sigma_cx                                                                          \
    )                                                                                             \
    {                                                                                             \
      return FN(                                                                                  \
        a, b, vt_sq_ion_min, vt_sq_neut_min, maxwellian_moms_ion, maxwellian_moms_neut, u_ion,    \
        v_sigma_cx                                                                                \
      );                                                                                          \
    }                                                                                             \
  };

DG_CX_SIGMA_SPEC(1, 1, dg_cx_direct_sigma_cx_1x_ser_p1)
DG_CX_SIGMA_SPEC(1, 2, dg_cx_direct_sigma_cx_1x_ser_p2)
DG_CX_SIGMA_SPEC(2, 1, dg_cx_direct_sigma_cx_2x_ser_p1)
DG_CX_SIGMA_SPEC(2, 2, dg_cx_direct_sigma_cx_2x_ser_p2)
DG_CX_SIGMA_SPEC(3, 1, dg_cx_direct_sigma_cx_3x_ser_p1)

#undef DG_CX_SIGMA_SPEC

// Fixed-dimension sub-range inverse index + linear index. Written with scalar
// indices (no int[] array and no runtime-ndim loops) so the kernel keeps
// LOCAL:0 as well as STACK:0.
template <int CDIM>
__device__ __forceinline__ void
dg_cx_sub_range_inv_idx(const struct gkyl_range &rng, long linc, int &i0, int &i1, int &i2)
{
  long n = linc;
  i0 = i1 = i2 = 0;
  if (CDIM >= 1) {
    long q = n / rng.iac[1];
    n -= q * rng.iac[1];
    i0 = (int)q + rng.lower[0];
  }
  if (CDIM >= 2) {
    long q = n / rng.iac[2];
    n -= q * rng.iac[2];
    i1 = (int)q + rng.lower[1];
  }
  if (CDIM >= 3) {
    long q = n / rng.iac[3];
    n -= q * rng.iac[3];
    i2 = (int)q + rng.lower[2];
  }
}

template <int CDIM>
__device__ __forceinline__ long
dg_cx_range_loc(const struct gkyl_range &rng, int i0, int i1, int i2)
{
  long loc = rng.ac[0];
  if (CDIM >= 1) {
    loc += (long)i0 * rng.ac[1];
  }
  if (CDIM >= 2) {
    loc += (long)i1 * rng.ac[2];
  }
  if (CDIM >= 3) {
    loc += (long)i2 * rng.ac[3];
  }
  return loc;
}

template <int CDIM, int POLY_ORDER>
__global__ static void
gkyl_cx_react_rate_cu_ker(
  const struct gkyl_range conf_rng, const struct gkyl_array *maxwellian_moms_ion,
  const struct gkyl_array *maxwellian_moms_neut, const struct gkyl_array *upar_b_i,
  double vt_sq_ion_min, double vt_sq_neut_min, struct gkyl_array *coef_cx, double a, double b
)
{
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < conf_rng.volume;
       tid += blockDim.x * gridDim.x) {
    int i0, i1, i2;
    dg_cx_sub_range_inv_idx<CDIM>(conf_rng, tid, i0, i1, i2);
    long linidx = dg_cx_range_loc<CDIM>(conf_rng, i0, i1, i2);

    const double *maxwellian_moms_ion_d =
      (const double *)gkyl_array_cfetch(maxwellian_moms_ion, linidx);
    const double *maxwellian_moms_neut_d =
      (const double *)gkyl_array_cfetch(maxwellian_moms_neut, linidx);
    const double *upar_b_i_d = (const double *)gkyl_array_cfetch(upar_b_i, linidx);
    double *coef_cx_d = (double *)gkyl_array_fetch(coef_cx, linidx);

    // Direct, statically dispatched CX kernel.
    double cflr = dg_cx_sigma_eval<CDIM, POLY_ORDER>::eval(
      a, b, vt_sq_ion_min, vt_sq_neut_min, maxwellian_moms_ion_d, maxwellian_moms_neut_d,
      upar_b_i_d, coef_cx_d
    );
    (void)cflr;
  }
}

void
gkyl_dg_cx_coll_cu(
  const struct gkyl_dg_cx *up, struct gkyl_array *maxwellian_moms_ion,
  struct gkyl_array *maxwellian_moms_neut, struct gkyl_array *upar_b_i, struct gkyl_array *coef_cx,
  struct gkyl_array *cflrate
)
{
  assert(up->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY);
  if (up->conf_rng->volume <= 0 || up->conf_rng->nblocks <= 0 || up->conf_rng->nthreads <= 0) {
    return; // empty sub-range (e.g. inactive MPI rank): strict no-op
  }
  int cdim = up->cbasis->ndim;
  int poly_order = up->cbasis->poly_order;
  int nblocks = up->conf_rng->nblocks;
  int nthreads = up->conf_rng->nthreads;

  switch (cdim) {
    case 1:
      if (poly_order == 1) {
        gkyl_cx_react_rate_cu_ker<1, 1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *up->conf_rng, maxwellian_moms_ion->on_dev, maxwellian_moms_neut->on_dev,
          upar_b_i->on_dev, up->vt_sq_ion_min, up->vt_sq_neut_min, coef_cx->on_dev, up->a, up->b
        );
      } else if (poly_order == 2) {
        gkyl_cx_react_rate_cu_ker<1, 2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *up->conf_rng, maxwellian_moms_ion->on_dev, maxwellian_moms_neut->on_dev,
          upar_b_i->on_dev, up->vt_sq_ion_min, up->vt_sq_neut_min, coef_cx->on_dev, up->a, up->b
        );
      } else {
        assert(false);
      }
      break;
    case 2:
      if (poly_order == 1) {
        gkyl_cx_react_rate_cu_ker<2, 1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *up->conf_rng, maxwellian_moms_ion->on_dev, maxwellian_moms_neut->on_dev,
          upar_b_i->on_dev, up->vt_sq_ion_min, up->vt_sq_neut_min, coef_cx->on_dev, up->a, up->b
        );
      } else if (poly_order == 2) {
        gkyl_cx_react_rate_cu_ker<2, 2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *up->conf_rng, maxwellian_moms_ion->on_dev, maxwellian_moms_neut->on_dev,
          upar_b_i->on_dev, up->vt_sq_ion_min, up->vt_sq_neut_min, coef_cx->on_dev, up->a, up->b
        );
      } else {
        assert(false);
      }
      break;
    case 3:
      if (poly_order == 1) {
        gkyl_cx_react_rate_cu_ker<3, 1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          *up->conf_rng, maxwellian_moms_ion->on_dev, maxwellian_moms_neut->on_dev,
          upar_b_i->on_dev, up->vt_sq_ion_min, up->vt_sq_neut_min, coef_cx->on_dev, up->a, up->b
        );
      } else {
        assert(false);
      }
      break;
    default:
      assert(false);
      break;
  }
}

gkyl_dg_cx *
gkyl_dg_cx_cu_dev_new(struct gkyl_dg_cx_inp *inp)
{
  gkyl_dg_cx *up = (struct gkyl_dg_cx *)gkyl_malloc(sizeof(*up));

  up->cbasis = inp->cbasis;
  up->conf_rng = inp->conf_rng;
  up->type_ion = inp->type_ion;
  up->vt_sq_ion_min = inp->vt_sq_ion_min;
  up->vt_sq_neut_min = inp->vt_sq_neut_min;

  fit_param(up->type_ion, &up->a, &up->b);

  // Validate supported basis/order (mirrors ser_cx_react_rate_kernels in gkyl_dg_cx_priv.h).
  bool supported =
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
    ((inp->cbasis->ndim == 1 && (inp->cbasis->poly_order == 1 || inp->cbasis->poly_order == 2)) ||
     (inp->cbasis->ndim == 2 && (inp->cbasis->poly_order == 1 || inp->cbasis->poly_order == 2)) ||
     (inp->cbasis->ndim == 3 && inp->cbasis->poly_order == 1));
  assert(supported);

  up->react_rate = 0; // Host kernel pointer is unused on the GPU fast path.
  up->use_direct_cu = supported;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // Kept allocated so gkyl_dg_cx_release frees it; device code never reads it
  // (all dispatch happens on the host with scalar arguments).
  struct gkyl_dg_cx *up_cu = (struct gkyl_dg_cx *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_cx), GKYL_CU_MEMCPY_H2D);

  // Set parent on_dev pointer.
  up->on_dev = up_cu;

  return up;
}
