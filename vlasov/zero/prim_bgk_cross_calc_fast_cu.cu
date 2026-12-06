/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for gkyl_prim_bgk_cross_calc.
//
// The stock kernel obtains the weak-multiplication operator through
// choose_ser_mul_kern(ndim, poly_order) and then calls it through a device
// function pointer for every product, which reserves an indirect-call stack
// frame (STACK=4216 B on sm_80).
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in
// vlasov/Makefile-vlasov). The canonical weak-multiplication kernels are
// inlined from core/ker/bin_op/, the basis size is a template constant, and
// every product is a direct __device__ call (STACK:0 LOCAL:0 on sm_80 and
// sm_120). Supported: 1x/2x/3x serendipity p1 and p2. Everything else falls
// back to the generic kernel.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_basis.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

namespace bgk_cross_prim_fast
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__

#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p2.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

template <int DIM, int P> struct MulOp;

template <> struct MulOp<1, 1> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_1d_ser_p1(f, g, fg);
  }
};
template <> struct MulOp<1, 2> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_1d_ser_p2(f, g, fg);
  }
};
template <> struct MulOp<2, 1> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_2d_ser_p1(f, g, fg);
  }
};
template <> struct MulOp<2, 2> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_2d_ser_p2(f, g, fg);
  }
};
template <> struct MulOp<3, 1> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_3d_ser_p1(f, g, fg);
  }
};
template <> struct MulOp<3, 2> {
  static __device__ __forceinline__ void mul(const double *f, const double *g, double *fg)
  {
    binop_mul_3d_ser_p2(f, g, fg);
  }
};

} // namespace bgk_cross_prim_fast

namespace
{

template <int DIM>
__device__ __forceinline__ void
cross_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long n = loc;
#pragma unroll
  for (int i = 1; i <= DIM; ++i) {
    unsigned long stride = (unsigned long)range->iac[i];
    unsigned long quot = n / stride;
    unsigned long rem = n - quot * stride;
    idx[i - 1] = (int)quot + range->lower[i - 1];
    n = rem;
  }
}

template <int DIM>
__device__ __forceinline__ long
cross_range_idx(const struct gkyl_range *range, const int *idx)
{
  if (DIM == 1) {
    return gkyl_ridx1(*range, idx[0]);
  } else if (DIM == 2) {
    return gkyl_ridx2(*range, idx[0], idx[1]);
  } else {
    return gkyl_ridx3(*range, idx[0], idx[1], idx[2]);
  }
}

} // namespace

// Exact body of gkyl_prim_bgk_cross_calc_advance_cu_kernel with the basis size
// and the weak-multiplication operator fixed at compile time.
template <int DIM, int NB, int P, int UDIM>
__global__ static void
prim_bgk_cross_advance_kernel(
  int vdim_phys, const struct gkyl_array *m0sdeltas, double massself,
  const struct gkyl_array *primsself, double massother, const struct gkyl_array *primsother,
  struct gkyl_range range, struct gkyl_array *crossprims
)
{
  typedef bgk_cross_prim_fast::MulOp<DIM, P> MUL;
  const unsigned num_basis = NB;
  const unsigned udim = UDIM;
  const unsigned u_num_basis = udim * num_basis;
  double massDiff = 0.5 * (massself - massother) / vdim_phys;
  double massSum = massself + massother;

  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // linc1=0 maps to idx={1,1,...}: range is a sub-range.
    cross_inv_idx<DIM>(&range, linc1, idx);
    // loc jumps over ghost cells and maps back to the super-range.
    long start = cross_range_idx<DIM>(&range, idx);

    const double *m0sdeltas_d = (const double *)gkyl_array_cfetch(m0sdeltas, start);
    const double *primsself_d = (const double *)gkyl_array_cfetch(primsself, start);
    const double *primsother_d = (const double *)gkyl_array_cfetch(primsother, start);

    double *crossprims_d = (double *)gkyl_array_fetch(crossprims, start);

    // Pointers to each primitive moment (for simplicity).
    const double *uself = primsself_d;
    const double *vtsqself = &primsself_d[u_num_basis];
    const double *uother = primsother_d;
    const double *vtsqother = &primsother_d[u_num_basis];
    double *ucross = crossprims_d;
    double *vtsqcross = &crossprims_d[u_num_basis];

    // u_sr = u_si - u_ri:
    array_set1(u_num_basis, ucross, 1., uself);
    array_acc1(u_num_basis, ucross, -1., uother);

    // v_tsr^2 = (u_si-u_ri)^2 = (u_si-u_ri) . (u_si-u_ri)
    double vbuf[NB * 3];
#pragma unroll
    for (int k = 0; k < NB; k++) {
      vtsqcross[k] = 0.;
    }
    for (int d = 0; d < (int)udim; d++) {
      MUL::mul(ucross + d * NB, ucross + d * NB, vbuf);
#pragma unroll
      for (int k = 0; k < NB; k++) {
        vtsqcross[k] += vbuf[k];
      }
    }

    // v_tsr^2 = m_s*v_ts^2-m_r*v_tr^2+((m_s-m_r)/(2*vdim_phys))*(u_si-u_ri)^2
#pragma unroll
    for (int k = 0; k < NB; k++) {
      vtsqcross[k] = massDiff * vtsqcross[k] + massself * vtsqself[k] - massother * vtsqother[k];
    }

    // vbuf = -0.5*delta_s*(beta+1)*(u_si - u_ri) = u_sri - u_si:
    for (int d = 0; d < (int)udim; d++) {
      MUL::mul(m0sdeltas_d, ucross + d * NB, vbuf + d * NB);
#pragma unroll
      for (int k = d * NB; k < (d + 1) * NB; k++) {
        vbuf[k] *= -0.5;
      }
    }
    // v_tsr^2 = -(delta_s*(beta+1)/(m_s+m_r))*(...)
    MUL::mul(m0sdeltas_d, vtsqcross, vtsqcross);
#pragma unroll
    for (int k = 0; k < NB; k++) {
      vtsqcross[k] = -vtsqcross[k] / massSum;
    }

    // u_sr = u_si-0.5*delta_s*(beta+1)*(u_si - u_ri) = u_si + vbuf:
    for (int k = 0; k < (int)u_num_basis; k++) {
      ucross[k] = uself[k] + vbuf[k];
    }

    // v_tsr^2 = -(u_sri-u_ri).(u_sri-u_si)/vdim_phys - ...
    for (int d = 0; d < (int)udim; d++) {
      double compbuf[NB];
#pragma unroll
      for (int k = 0; k < NB; k++) {
        compbuf[k] = ucross[d * NB + k] - uother[d * NB + k];
      }
      MUL::mul(compbuf, vbuf + d * NB, compbuf);
#pragma unroll
      for (int k = 0; k < NB; k++) {
        vtsqcross[k] += -compbuf[k] / vdim_phys;
      }
    }

#pragma unroll
    for (int k = 0; k < NB; k++) {
      vtsqcross[k] += vtsqself[k];
    }
  }
}

#define PRIM_BGK_FAST_LAUNCH(DIM, NB, P, UD)                                                    \
  prim_bgk_cross_advance_kernel<DIM, NB, P, UD>                                                 \
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                        \
      vdim_phys, m0sdeltas->on_dev, massself, primsself->on_dev, massother, primsother->on_dev, \
      *range, crossprims->on_dev                                                                \
    )

extern "C" bool
gkyl_prim_bgk_cross_calc_has_fast_cu(int ndim, int poly_order, enum gkyl_basis_type b_type)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY) {
    return false;
  }
  if (poly_order != 1 && poly_order != 2) {
    return false;
  }
  // The 3x p2 body spills registers; it stays on the generic device path.
  if (ndim == 3 && poly_order == 2) {
    return false;
  }
  return ndim >= 1 && ndim <= 3;
}

extern "C" bool
gkyl_prim_bgk_cross_calc_advance_fast_cu(
  struct gkyl_basis basis, int vdim_phys, const struct gkyl_array *m0sdeltas, double massself,
  const struct gkyl_array *primsself, double massother, const struct gkyl_array *primsother,
  const struct gkyl_range *range, struct gkyl_array *crossprims
)
{
  if (range->volume <= 0) {
    return true;
  }
  if (!gkyl_prim_bgk_cross_calc_has_fast_cu(basis.ndim, basis.poly_order, basis.b_type)) {
    return false;
  }
  if (range->volume >= (1L << 31)) {
    return false;
  }
  int nblocks = range->nblocks;
  int nthreads = range->nthreads;
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  int ndim = basis.ndim;
  int poly_order = basis.poly_order;
  int num_basis = poly_order == 1 ? (1 << ndim) : (ndim == 1 ? 3 : (ndim == 2 ? 8 : 20));
  int udim = primsself->ncomp / num_basis - 1;
  if (udim < 1 || udim > 3) {
    return false;
  }
#define PRIM_BGK_FAST_DISPATCH(DIM, NB, P) \
  if (udim == 1) {                         \
    PRIM_BGK_FAST_LAUNCH(DIM, NB, P, 1);   \
  } else if (udim == 2) {                  \
    PRIM_BGK_FAST_LAUNCH(DIM, NB, P, 2);   \
  } else {                                 \
    PRIM_BGK_FAST_LAUNCH(DIM, NB, P, 3);   \
  }
  if (ndim == 1 && poly_order == 1) {
    PRIM_BGK_FAST_DISPATCH(1, 2, 1);
  } else if (ndim == 1 && poly_order == 2) {
    PRIM_BGK_FAST_DISPATCH(1, 3, 2);
  } else if (ndim == 2 && poly_order == 1) {
    PRIM_BGK_FAST_DISPATCH(2, 4, 1);
  } else if (ndim == 2 && poly_order == 2) {
    PRIM_BGK_FAST_DISPATCH(2, 8, 2);
  } else if (ndim == 3 && poly_order == 1) {
    PRIM_BGK_FAST_DISPATCH(3, 8, 1);
  } else {
    return false;
  }
#undef PRIM_BGK_FAST_DISPATCH
  return true;
}
