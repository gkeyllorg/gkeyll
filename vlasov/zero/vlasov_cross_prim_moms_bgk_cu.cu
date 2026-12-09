/* -*- c++ -*- */

// Self-contained non-RDC CUDA implementation of the Vlasov cross-BGK primitive moments updater.
//
// The generic implementation called up->cross_prim_moms_calc(...) through a device function
// pointer, which makes nvcc reserve a stack frame for every kernel reachable through the pointer
// table: gkyl_vlasov_cross_prim_moms_bgk_advance_cu_kernel used STACK=7,752 B per thread.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in vlasov/Makefile-vlasov).
// The generated cross-moment kernels are embedded below in an internal namespace, so every call is
// a direct, inlinable __device__ call and no relocatable device code or device function pointer is
// involved. Each supported (basis type, cdim, vdim, poly_order) configuration has its own small
// __global__ entry point, launched from the host wrapper below by a direct switch. The kernels take
// the configuration-space range and plain device data pointers, and compute the super-range cell
// offset with a compile-time-unrolled loop, so no index array needs local memory
// (STACK:0 LOCAL:0 on sm_80 and sm_120).
//
// The host-side CPU path (vlasov_cross_prim_moms_bgk.c) still selects kernels from the function
// pointer tables in gkyl_vlasov_cross_prim_moms_bgk_priv.h; that header is included here with
// GKYL_VLASOV_CROSS_PRIM_MOMS_BGK_NO_KERN_TABLES so the tables are not instantiated in this TU.

#include <assert.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>
}

#define GKYL_VLASOV_CROSS_PRIM_MOMS_BGK_NO_KERN_TABLES
extern "C" {
#include <gkyl_vlasov_cross_prim_moms_bgk_priv.h>
}

namespace vlasov_bgk_cross_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

// Weak products used by the generated cross-moment kernels, inlined directly
// from core/ker/bin_op/binop_mul_*.c inside this namespace so this -rdc=false
// TU has zero cross-TU device calls and zero duplicate-code drift.
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p3.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p3.c"
#include "../../core/ker/bin_op/binop_mul_2d_tensor_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_tensor_p3.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
// Generated cross primitive moment kernels, inlined below (one per supported basis). Their calls
// to the weak products above resolve inside this namespace, so no device symbol is emitted.
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x1v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x1v_ser_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x1v_ser_p3.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x1v_tensor_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x1v_tensor_p3.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x2v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x2v_ser_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x2v_tensor_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x3v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x3v_ser_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_1x3v_tensor_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x1v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x1v_ser_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x1v_ser_p3.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x1v_tensor_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x1v_tensor_p3.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x2v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x2v_ser_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x2v_tensor_p2.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x3v_ser_p1.c"
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x3v_ser_p2.c"
#ifdef GKYL_BUILD_VLASOV_TEN_2X3V_P2
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_2x3v_tensor_p2.c"
#endif
#include "../ker/bgk_vlasov/vlasov_cross_prim_moms_bgk_3x3v_ser_p1.c"

#undef GKYL_CU_DH

} // namespace vlasov_bgk_cross_fast

namespace
{

// Decode the linear sub-range index of a configuration cell and return the matching super-range
// cell offset (with ghost cells). NDIM is a compile-time constant, so the loop unrolls into scalar
// arithmetic: no index array and no local memory.
template <int NDIM>
__device__ __forceinline__ long
cross_bgk_loc(const struct gkyl_range &conf_range, unsigned long linc)
{
  long n = (long)linc;
  long loc = conf_range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / conf_range.iac[i + 1];
    n -= quot * conf_range.iac[i + 1];
    loc += (quot + conf_range.lower[i]) * conf_range.ac[i + 1];
  }
  return loc;
}

} // namespace

// One __global__ entry point per (basis type, cdim, vdim, poly_order). Each one carries the
// footprint of exactly one inlined cross-moment kernel.
#define CROSS_BGK_FAST_KERNEL(TAG, NDIM)                                                         \
  __global__ void cross_bgk_fast_##TAG(                                                          \
    struct gkyl_range conf_range, double delta_sr, double betap1, double m_self,                 \
    const struct gkyl_array *prim_moms_self, double m_other,                                     \
    const struct gkyl_array *prim_moms_other, struct gkyl_array *prim_moms_cross                 \
  )                                                                                              \
  {                                                                                              \
    for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x;                            \
         linc1 < (unsigned long)conf_range.volume;                                               \
         linc1 += (unsigned long)gridDim.x * blockDim.x) {                                       \
      const long loc = cross_bgk_loc<NDIM>(conf_range, linc1);                                   \
      const double *prim_moms_self_d = (const double *)gkyl_array_cfetch(prim_moms_self, loc);   \
      const double *prim_moms_other_d = (const double *)gkyl_array_cfetch(prim_moms_other, loc); \
      double *out_d = (double *)gkyl_array_fetch(prim_moms_cross, loc);                          \
      vlasov_bgk_cross_fast::vlasov_cross_prim_moms_bgk_##TAG(                                   \
        delta_sr, betap1, m_self, prim_moms_self_d, m_other, prim_moms_other_d, out_d            \
      );                                                                                         \
    }                                                                                            \
  }

CROSS_BGK_FAST_KERNEL(1x1v_ser_p1, 1)
CROSS_BGK_FAST_KERNEL(1x1v_ser_p2, 1)
CROSS_BGK_FAST_KERNEL(1x1v_ser_p3, 1)
CROSS_BGK_FAST_KERNEL(1x1v_tensor_p2, 1)
CROSS_BGK_FAST_KERNEL(1x1v_tensor_p3, 1)
CROSS_BGK_FAST_KERNEL(1x2v_ser_p1, 1)
CROSS_BGK_FAST_KERNEL(1x2v_ser_p2, 1)
CROSS_BGK_FAST_KERNEL(1x2v_tensor_p2, 1)
CROSS_BGK_FAST_KERNEL(1x3v_ser_p1, 1)
CROSS_BGK_FAST_KERNEL(1x3v_ser_p2, 1)
CROSS_BGK_FAST_KERNEL(1x3v_tensor_p2, 1)
CROSS_BGK_FAST_KERNEL(2x1v_ser_p1, 2)
CROSS_BGK_FAST_KERNEL(2x1v_ser_p2, 2)
CROSS_BGK_FAST_KERNEL(2x1v_ser_p3, 2)
CROSS_BGK_FAST_KERNEL(2x1v_tensor_p2, 2)
CROSS_BGK_FAST_KERNEL(2x1v_tensor_p3, 2)
CROSS_BGK_FAST_KERNEL(2x2v_ser_p1, 2)
CROSS_BGK_FAST_KERNEL(2x2v_ser_p2, 2)
CROSS_BGK_FAST_KERNEL(2x2v_tensor_p2, 2)
CROSS_BGK_FAST_KERNEL(2x3v_ser_p1, 2)
CROSS_BGK_FAST_KERNEL(2x3v_ser_p2, 2)
#ifdef GKYL_BUILD_VLASOV_TEN_2X3V_P2
CROSS_BGK_FAST_KERNEL(2x3v_tensor_p2, 2)
#endif
CROSS_BGK_FAST_KERNEL(3x3v_ser_p1, 3)

#undef CROSS_BGK_FAST_KERNEL

namespace
{

// Selected direct-dispatch kernel. CROSS_BGK_NONE means the configuration is not in either kernel
// table of gkyl_vlasov_cross_prim_moms_bgk_priv.h (the constructor asserts against that).
enum cross_bgk_sel {
  CROSS_BGK_NONE = 0,
  CROSS_BGK_1X1V_SER_P1,
  CROSS_BGK_1X1V_SER_P2,
  CROSS_BGK_1X1V_SER_P3,
  CROSS_BGK_1X1V_TENSOR_P2,
  CROSS_BGK_1X1V_TENSOR_P3,
  CROSS_BGK_1X2V_SER_P1,
  CROSS_BGK_1X2V_SER_P2,
  CROSS_BGK_1X2V_TENSOR_P2,
  CROSS_BGK_1X3V_SER_P1,
  CROSS_BGK_1X3V_SER_P2,
  CROSS_BGK_1X3V_TENSOR_P2,
  CROSS_BGK_2X1V_SER_P1,
  CROSS_BGK_2X1V_SER_P2,
  CROSS_BGK_2X1V_SER_P3,
  CROSS_BGK_2X1V_TENSOR_P2,
  CROSS_BGK_2X1V_TENSOR_P3,
  CROSS_BGK_2X2V_SER_P1,
  CROSS_BGK_2X2V_SER_P2,
  CROSS_BGK_2X2V_TENSOR_P2,
  CROSS_BGK_2X3V_SER_P1,
  CROSS_BGK_2X3V_SER_P2,
  CROSS_BGK_2X3V_TENSOR_P2,
  CROSS_BGK_3X3V_SER_P1
};

struct cross_bgk_desc {
  int cdim, vdim, poly_order;
  enum gkyl_basis_type b_type;
  enum cross_bgk_sel sel;
};

// Mirrors the serendipity and tensor kernel tables of gkyl_vlasov_cross_prim_moms_bgk_priv.h.
// A tensor p=1 basis uses the serendipity p=1 kernels, exactly as in those tables.
const struct cross_bgk_desc cross_bgk_descs[] = {
  // Serendipity
  {1, 1, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X1V_SER_P1},
  {1, 1, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X1V_SER_P2},
  {1, 1, 3, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X1V_SER_P3},
  {1, 2, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X2V_SER_P1},
  {1, 2, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X2V_SER_P2},
  {1, 3, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X3V_SER_P1},
  {1, 3, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_1X3V_SER_P2},
  {2, 1, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X1V_SER_P1},
  {2, 1, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X1V_SER_P2},
  {2, 1, 3, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X1V_SER_P3},
  {2, 2, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X2V_SER_P1},
  {2, 2, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X2V_SER_P2},
  {2, 3, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X3V_SER_P1},
  {2, 3, 2, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_2X3V_SER_P2},
  {3, 3, 1, GKYL_BASIS_MODAL_SERENDIPITY, CROSS_BGK_3X3V_SER_P1},
  // Tensor (p=1 rows use the serendipity p=1 kernels)
  {1, 1, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X1V_SER_P1},
  {1, 1, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X1V_TENSOR_P2},
  {1, 1, 3, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X1V_TENSOR_P3},
  {1, 2, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X2V_SER_P1},
  {1, 2, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X2V_TENSOR_P2},
  {1, 3, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X3V_SER_P1},
  {1, 3, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_1X3V_TENSOR_P2},
  {2, 1, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X1V_SER_P1},
  {2, 1, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X1V_TENSOR_P2},
  {2, 1, 3, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X1V_TENSOR_P3},
  {2, 2, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X2V_SER_P1},
  {2, 2, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X2V_TENSOR_P2},
  {2, 3, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X3V_SER_P1},
#ifdef GKYL_BUILD_VLASOV_TEN_2X3V_P2
  {2, 3, 2, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_2X3V_TENSOR_P2},
#endif
  {3, 3, 1, GKYL_BASIS_MODAL_TENSOR, CROSS_BGK_3X3V_SER_P1}
};

enum cross_bgk_sel
cross_bgk_select(int cdim, int vdim, int poly_order, enum gkyl_basis_type b_type)
{
  const int ndesc = (int)(sizeof(cross_bgk_descs) / sizeof(cross_bgk_descs[0]));
  for (int i = 0; i < ndesc; ++i) {
    const struct cross_bgk_desc *d = &cross_bgk_descs[i];
    if (d->cdim == cdim && d->vdim == vdim && d->poly_order == poly_order && d->b_type == b_type) {
      return d->sel;
    }
  }
  return CROSS_BGK_NONE;
}

} // namespace

extern "C" {

bool
gkyl_vlasov_cross_prim_moms_bgk_fast_supported(
  int cdim, int vdim, int poly_order, enum gkyl_basis_type b_type
)
{
  return cross_bgk_select(cdim, vdim, poly_order, b_type) != CROSS_BGK_NONE;
}

void
gkyl_vlasov_cross_prim_moms_bgk_advance_cu(
  gkyl_vlasov_cross_prim_moms_bgk *up, const struct gkyl_range *conf_range, double delta_sr,
  double betap1, double m_self, const struct gkyl_array *prim_moms_self, double m_other,
  const struct gkyl_array *prim_moms_other, struct gkyl_array *prim_moms_cross
)
{
  if (conf_range->volume <= 0 || conf_range->nblocks <= 0 || conf_range->nthreads <= 0) {
    return; // empty sub-range: nothing to compute
  }

  const int nblocks = conf_range->nblocks;
  const int nthreads = conf_range->nthreads;

  switch (cross_bgk_select(up->cu_cdim, up->cu_vdim, up->cu_poly_order, up->cu_b_type)) {
#define CROSS_BGK_LAUNCH(TAG)                                               \
  cross_bgk_fast_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(  \
    *conf_range, delta_sr, betap1, m_self, prim_moms_self->on_dev, m_other, \
    prim_moms_other->on_dev, prim_moms_cross->on_dev                        \
  );                                                                        \
  break
    case CROSS_BGK_1X1V_SER_P1:
      CROSS_BGK_LAUNCH(1x1v_ser_p1);
    case CROSS_BGK_1X1V_SER_P2:
      CROSS_BGK_LAUNCH(1x1v_ser_p2);
    case CROSS_BGK_1X1V_SER_P3:
      CROSS_BGK_LAUNCH(1x1v_ser_p3);
    case CROSS_BGK_1X1V_TENSOR_P2:
      CROSS_BGK_LAUNCH(1x1v_tensor_p2);
    case CROSS_BGK_1X1V_TENSOR_P3:
      CROSS_BGK_LAUNCH(1x1v_tensor_p3);
    case CROSS_BGK_1X2V_SER_P1:
      CROSS_BGK_LAUNCH(1x2v_ser_p1);
    case CROSS_BGK_1X2V_SER_P2:
      CROSS_BGK_LAUNCH(1x2v_ser_p2);
    case CROSS_BGK_1X2V_TENSOR_P2:
      CROSS_BGK_LAUNCH(1x2v_tensor_p2);
    case CROSS_BGK_1X3V_SER_P1:
      CROSS_BGK_LAUNCH(1x3v_ser_p1);
    case CROSS_BGK_1X3V_SER_P2:
      CROSS_BGK_LAUNCH(1x3v_ser_p2);
    case CROSS_BGK_1X3V_TENSOR_P2:
      CROSS_BGK_LAUNCH(1x3v_tensor_p2);
    case CROSS_BGK_2X1V_SER_P1:
      CROSS_BGK_LAUNCH(2x1v_ser_p1);
    case CROSS_BGK_2X1V_SER_P2:
      CROSS_BGK_LAUNCH(2x1v_ser_p2);
    case CROSS_BGK_2X1V_SER_P3:
      CROSS_BGK_LAUNCH(2x1v_ser_p3);
    case CROSS_BGK_2X1V_TENSOR_P2:
      CROSS_BGK_LAUNCH(2x1v_tensor_p2);
    case CROSS_BGK_2X1V_TENSOR_P3:
      CROSS_BGK_LAUNCH(2x1v_tensor_p3);
    case CROSS_BGK_2X2V_SER_P1:
      CROSS_BGK_LAUNCH(2x2v_ser_p1);
    case CROSS_BGK_2X2V_SER_P2:
      CROSS_BGK_LAUNCH(2x2v_ser_p2);
    case CROSS_BGK_2X2V_TENSOR_P2:
      CROSS_BGK_LAUNCH(2x2v_tensor_p2);
    case CROSS_BGK_2X3V_SER_P1:
      CROSS_BGK_LAUNCH(2x3v_ser_p1);
    case CROSS_BGK_2X3V_SER_P2:
      CROSS_BGK_LAUNCH(2x3v_ser_p2);
#ifdef GKYL_BUILD_VLASOV_TEN_2X3V_P2
    case CROSS_BGK_2X3V_TENSOR_P2:
      CROSS_BGK_LAUNCH(2x3v_tensor_p2);
#endif
    case CROSS_BGK_3X3V_SER_P1:
      CROSS_BGK_LAUNCH(3x3v_ser_p1);
#undef CROSS_BGK_LAUNCH
    case CROSS_BGK_NONE:
    default:
      assert(false); // the constructor asserts against unsupported bases
      break;
  }
}

gkyl_vlasov_cross_prim_moms_bgk *
gkyl_vlasov_cross_prim_moms_bgk_cu_dev_new(
  const struct gkyl_basis *pbasis, const struct gkyl_basis *cbasis
)
{
  struct gkyl_vlasov_cross_prim_moms_bgk *up =
    (struct gkyl_vlasov_cross_prim_moms_bgk *)gkyl_malloc(sizeof(*up));
  up->use_gpu = true;

  int cdim = cbasis->ndim;
  int pdim = pbasis->ndim;
  int vdim = pdim - cdim;
  int poly_order = cbasis->poly_order;
  enum gkyl_basis_type b_type = gkyl_basis_phase_kernel_type(cbasis, pbasis);

  // The GPU path dispatches directly to a __global__ kernel for this configuration; the CPU
  // function pointer is not used on the device and is left null for the GPU updater.
  up->cross_prim_moms_calc = 0;
  up->cu_cdim = cdim;
  up->cu_vdim = vdim;
  up->cu_poly_order = poly_order;
  up->cu_b_type = b_type;
  assert(gkyl_vlasov_cross_prim_moms_bgk_fast_supported(cdim, vdim, poly_order, b_type));

  // Device copy of the updater: not read by the direct-dispatch kernels, but kept so the
  // on_dev/release lifecycle is unchanged (release frees it once, and only for GPU updaters).
  struct gkyl_vlasov_cross_prim_moms_bgk *up_cu =
    (struct gkyl_vlasov_cross_prim_moms_bgk *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up_cu), GKYL_CU_MEMCPY_H2D);

  up->on_dev = up_cu;
  return up;
}

} // extern "C"
