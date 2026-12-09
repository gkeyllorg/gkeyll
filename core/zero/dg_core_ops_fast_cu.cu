/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) fast paths for the remaining core/zero stack-floor
// operations:
//   - dg_interpolate (1x/2x/3x serendipity p=2; p=1 stays on dg_interpolate_p1_cu.cu)
//   - nodal_ops n2m / m2n / m2n_deflated (1x/2x/3x serendipity p=1,2)
//   - dg_basis_ops eval_array_at_coord_comp (1x/2x/3x serendipity p=0,1,2 and gkhyb p=1)
//   - dg_differentiate (1x/2x serendipity p=1,2 and 3x p=1; canonical kernels only exist for
//     these orders)
//   - dg_eval_at_coord_proj (1x/2x/3x serendipity p=1,2 and 1x1v/1x2v/2x2v/3x2v gkhyb p=1)
//
// The stock kernels reach the basis operation through a device function pointer
// (basis->eval_expand, basis->nodal_to_modal, kernels->interp, the differentiate kernel table,
// kers->ev_ker). nvlink bounds the stack of those indirect calls by every address-taken function
// of the library with a compatible parameter list, which is what inflates the launched stack.
// Here the canonical generated kernels are included in private namespaces and called directly, so
// a kernel's stack is bounded only by the code it actually runs.
//
// The generated files are the single source of truth: no math is copied here.

#include <float.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_basis_gkhyb_kernels.h>
#include <gkyl_basis_hyb_kernels.h>
#include <gkyl_basis_ser_kernels.h>
#include <gkyl_dg_differentiate_kernels.h>
#include <gkyl_dg_eval_at_coord_proj_kernels.h>
#include <gkyl_dg_interpolate_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

// The canonical basis kernels. The public kernel header is included above at global scope, so the
// #pragma once guard keeps its extern "C" declarations out of these namespaces.
#pragma nv_diag_suppress 177
namespace core_basis_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/basis/basis_eval_ser.c"
#include "../ker/basis/basis_nodal_to_modal_ser.c"
#include "../ker/basis/basis_eval_gkhyb.c"
#include "../ker/basis/basis_nodal_to_modal_gkhyb.c"
#include "../ker/basis/basis_eval_hyb.c"
#include "../ker/basis/basis_nodal_to_modal_hyb.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace core_basis_inl
#pragma nv_diag_default 177

namespace core_interp_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/dg_interpolate/dg_interpolate_1x_ser_p2.c"
#include "../ker/dg_interpolate/dg_interpolate_2x_ser_p2.c"
#include "../ker/dg_interpolate/dg_interpolate_3x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace core_interp_inl

namespace core_diff_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/dg_differentiate/dg_differentiate_local_ser_1x_p1.c"
#include "../ker/dg_differentiate/dg_differentiate_local_ser_1x_p2.c"
#include "../ker/dg_differentiate/dg_differentiate_local_ser_2x_p1.c"
#include "../ker/dg_differentiate/dg_differentiate_local_ser_2x_p2.c"
#include "../ker/dg_differentiate/dg_differentiate_local_ser_3x_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace core_diff_inl

namespace core_evproj_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_1x_ser_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_1x_ser_p2.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_2x_ser_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_2x_ser_p2.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_3x_ser_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_3x_ser_p2.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_1x1v_gkhyb_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_1x2v_gkhyb_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_2x2v_gkhyb_p1.c"
#include "../ker/dg_eval_at_coord_proj/dg_eval_at_coord_proj_3x2v_gkhyb_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace core_evproj_inl

namespace
{

// Basis-operation identifiers shared by the nodal, basis-ops and evproj dispatchers. They encode
// exactly the basis families and orders this translation unit has canonical kernels for.
enum core_basis_op {
  CBO_NONE = -1,
  CBO_SER_1D_P0 = 0,
  CBO_SER_1D_P1,
  CBO_SER_1D_P2,
  CBO_SER_2D_P0,
  CBO_SER_2D_P1,
  CBO_SER_2D_P2,
  CBO_SER_3D_P0,
  CBO_SER_3D_P1,
  CBO_SER_3D_P2,
  CBO_GKHYB_1X1V_P1,
  CBO_GKHYB_1X2V_P1,
  CBO_GKHYB_2X2V_P1,
  CBO_GKHYB_3X2V_P1,
  CBO_HYB_1X1V_P1,
  CBO_HYB_1X2V_P1,
  CBO_HYB_2X1V_P1,
  CBO_HYB_2X2V_P1,
  CBO_HYB_2X3V_P1,
  CBO_HYB_3X2V_P1,
  CBO_HYB_3X3V_P1
};

// Number of serendipity nodal-to-modal/eval_expand functions per dimension and order. Returns
// CBO_NONE for an unsupported combination.
__host__ __device__ inline int
core_ser_op(int ndim, int poly_order, int num_basis)
{
  int expected = 0;
  if (poly_order == 0) {
    expected = 1;
  } else if (poly_order == 1) {
    expected = 1 << ndim;
  } else if (poly_order == 2) {
    expected = ndim == 1 ? 3 : (ndim == 2 ? 8 : 20);
  }
  if (num_basis != expected) {
    return CBO_NONE;
  }
  if (poly_order == 0 && ndim >= 1 && ndim <= 3) {
    return CBO_SER_1D_P0 + 3 * (ndim - 1);
  }
  if (poly_order == 1 && ndim >= 1 && ndim <= 3) {
    return CBO_SER_1D_P1 + 3 * (ndim - 1);
  }
  if (poly_order == 2 && ndim >= 1 && ndim <= 3) {
    return CBO_SER_1D_P2 + 3 * (ndim - 1);
  }
  return CBO_NONE;
}

// Map a gkhyb/hyb basis to its operation. The (ndim, num_basis) pair identifies the configuration
// and velocity split unambiguously for every combination listed in the valid-input contract.
__host__ __device__ inline int
core_hybrid_op(enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis)
{
  if (poly_order != 1) {
    return CBO_NONE;
  }
  if (b_type == GKYL_BASIS_MODAL_GKHYBRID) {
    if (ndim == 2 && num_basis == 6) {
      return CBO_GKHYB_1X1V_P1;
    }
    if (ndim == 3 && num_basis == 12) {
      return CBO_GKHYB_1X2V_P1;
    }
    if (ndim == 4 && num_basis == 24) {
      return CBO_GKHYB_2X2V_P1;
    }
    if (ndim == 5 && num_basis == 48) {
      return CBO_GKHYB_3X2V_P1;
    }
  } else if (b_type == GKYL_BASIS_MODAL_HYBRID) {
    if (ndim == 2 && num_basis == 8) {
      return CBO_HYB_1X1V_P1;
    }
    if (ndim == 3 && num_basis == 18) {
      return CBO_HYB_1X2V_P1;
    }
    if (ndim == 3 && num_basis == 16) {
      return CBO_HYB_2X1V_P1;
    }
    if (ndim == 4 && num_basis == 36) {
      return CBO_HYB_2X2V_P1;
    }
    // 1x3v and 3x1v both have ndim 4/num_basis 32 and are not distinguishable from the
    // configuration-space grid alone; they fall back to the stock path.
    if (ndim == 5 && num_basis == 72) {
      return CBO_HYB_3X2V_P1;
    }
  }
  return CBO_NONE;
}

__host__ __device__ inline int
core_basis_op_of(enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis)
{
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    return core_ser_op(ndim, poly_order, num_basis);
  }
  return core_hybrid_op(b_type, ndim, poly_order, num_basis);
}

// The nodal fast kernels use 2 nodes/axis (p=1) or 3 nodes/axis (p=2) serendipity layouts;
// hybrid/gkhyb bases have quadratic velocity axes and stay on the stock path.
__host__ __device__ inline bool
core_op_has_nodal_m2n(int op)
{
  return op == CBO_SER_1D_P1 || op == CBO_SER_1D_P2 || op == CBO_SER_2D_P1 || op == CBO_SER_2D_P2 ||
         op == CBO_SER_3D_P1 || op == CBO_SER_3D_P2;
}

__host__ __device__ inline bool
core_op_has_nodal_n2m(int op)
{
  return core_op_has_nodal_m2n(op);
}

// Basis polynomial order of an operation that has nodal transforms (p1 or p2 only).
template <int OP>
__host__ __device__ constexpr int
core_op_nodal_order()
{
  return (OP == CBO_SER_1D_P2 || OP == CBO_SER_2D_P2 || OP == CBO_SER_3D_P2) ? 2 : 1;
}

// Total dimension of an operation (configuration + velocity for the hybrid bases).
template <int OP>
__host__ __device__ constexpr int
core_op_dim()
{
  if (OP == CBO_SER_1D_P0 || OP == CBO_SER_1D_P1 || OP == CBO_SER_1D_P2) {
    return 1;
  }
  if (OP == CBO_SER_2D_P0 || OP == CBO_SER_2D_P1 || OP == CBO_SER_2D_P2) {
    return 2;
  }
  if (OP == CBO_SER_3D_P0 || OP == CBO_SER_3D_P1 || OP == CBO_SER_3D_P2) {
    return 3;
  }
  if (OP == CBO_GKHYB_1X1V_P1 || OP == CBO_HYB_1X1V_P1) {
    return 2;
  }
  if (OP == CBO_GKHYB_1X2V_P1 || OP == CBO_HYB_1X2V_P1 || OP == CBO_HYB_2X1V_P1) {
    return 3;
  }
  if (OP == CBO_GKHYB_2X2V_P1 || OP == CBO_HYB_2X2V_P1) {
    return 4;
  }
  if (OP == CBO_GKHYB_3X2V_P1 || OP == CBO_HYB_3X2V_P1) {
    return 5;
  }
  return 6;
}

// ---------------------------------------------------------------------------------------------
// Direct eval_expand / nodal_to_modal calls (no basis->eval_expand / basis->nodal_to_modal).
// ---------------------------------------------------------------------------------------------

template <int OP>
__device__ __forceinline__ double
core_eval_expand(const double *z, const double *f)
{
  if constexpr (OP == CBO_SER_1D_P0) {
    return core_basis_inl::eval_expand_1d_ser_p0(z, f);
  } else if constexpr (OP == CBO_SER_1D_P1) {
    return core_basis_inl::eval_expand_1d_ser_p1(z, f);
  } else if constexpr (OP == CBO_SER_1D_P2) {
    return core_basis_inl::eval_expand_1d_ser_p2(z, f);
  } else if constexpr (OP == CBO_SER_2D_P0) {
    return core_basis_inl::eval_expand_2d_ser_p0(z, f);
  } else if constexpr (OP == CBO_SER_2D_P1) {
    return core_basis_inl::eval_expand_2d_ser_p1(z, f);
  } else if constexpr (OP == CBO_SER_2D_P2) {
    return core_basis_inl::eval_expand_2d_ser_p2(z, f);
  } else if constexpr (OP == CBO_SER_3D_P0) {
    return core_basis_inl::eval_expand_3d_ser_p0(z, f);
  } else if constexpr (OP == CBO_SER_3D_P1) {
    return core_basis_inl::eval_expand_3d_ser_p1(z, f);
  } else if constexpr (OP == CBO_SER_3D_P2) {
    return core_basis_inl::eval_expand_3d_ser_p2(z, f);
  } else if constexpr (OP == CBO_GKHYB_1X1V_P1) {
    return core_basis_inl::eval_expand_1x1v_gkhyb_p1(z, f);
  } else if constexpr (OP == CBO_GKHYB_1X2V_P1) {
    return core_basis_inl::eval_expand_1x2v_gkhyb_p1(z, f);
  } else if constexpr (OP == CBO_GKHYB_2X2V_P1) {
    return core_basis_inl::eval_expand_2x2v_gkhyb_p1(z, f);
  } else if constexpr (OP == CBO_GKHYB_3X2V_P1) {
    return core_basis_inl::eval_expand_3x2v_gkhyb_p1(z, f);
  } else if constexpr (OP == CBO_HYB_1X1V_P1) {
    return core_basis_inl::eval_expand_1x1v_hyb_p1(z, f);
  } else if constexpr (OP == CBO_HYB_1X2V_P1) {
    return core_basis_inl::eval_expand_1x2v_hyb_p1(z, f);
  } else if constexpr (OP == CBO_HYB_2X1V_P1) {
    return core_basis_inl::eval_expand_2x1v_hyb_p1(z, f);
  } else if constexpr (OP == CBO_HYB_2X2V_P1) {
    return core_basis_inl::eval_expand_2x2v_hyb_p1(z, f);
  } else if constexpr (OP == CBO_HYB_3X2V_P1) {
    return core_basis_inl::eval_expand_3x2v_hyb_p1(z, f);
  } else {
    return 0.0;
  }
}

template <int OP>
__device__ __forceinline__ void
core_nodal_to_modal(const double *fnodal, double *fmodal)
{
  if constexpr (OP == CBO_SER_1D_P1) {
    core_basis_inl::nodal_to_modal_1d_ser_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_SER_1D_P2) {
    core_basis_inl::nodal_to_modal_1d_ser_p2(fnodal, fmodal);
  } else if constexpr (OP == CBO_SER_2D_P1) {
    core_basis_inl::nodal_to_modal_2d_ser_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_SER_2D_P2) {
    core_basis_inl::nodal_to_modal_2d_ser_p2(fnodal, fmodal);
  } else if constexpr (OP == CBO_SER_3D_P1) {
    core_basis_inl::nodal_to_modal_3d_ser_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_SER_3D_P2) {
    core_basis_inl::nodal_to_modal_3d_ser_p2(fnodal, fmodal);
  } else if constexpr (OP == CBO_GKHYB_1X1V_P1) {
    core_basis_inl::nodal_to_modal_1x1v_gkhyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_GKHYB_1X2V_P1) {
    core_basis_inl::nodal_to_modal_1x2v_gkhyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_GKHYB_2X2V_P1) {
    core_basis_inl::nodal_to_modal_2x2v_gkhyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_GKHYB_3X2V_P1) {
    core_basis_inl::nodal_to_modal_3x2v_gkhyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_HYB_1X1V_P1) {
    core_basis_inl::nodal_to_modal_1x1v_hyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_HYB_1X2V_P1) {
    core_basis_inl::nodal_to_modal_1x2v_hyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_HYB_2X1V_P1) {
    core_basis_inl::nodal_to_modal_2x1v_hyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_HYB_2X2V_P1) {
    core_basis_inl::nodal_to_modal_2x2v_hyb_p1(fnodal, fmodal);
  } else if constexpr (OP == CBO_HYB_3X2V_P1) {
    core_basis_inl::nodal_to_modal_3x2v_hyb_p1(fnodal, fmodal);
  }
}

// ---------------------------------------------------------------------------------------------
// 64-bit/constant-dimension range helpers. Fully unrolled loops over a compile-time dimension keep
// the index arrays in registers and never narrow volumes or strides.
// ---------------------------------------------------------------------------------------------

template <int ND>
__device__ __forceinline__ void
core_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long n = loc;
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    const unsigned long iac = (unsigned long)range->iac[d + 1];
    const unsigned long quot = n / iac;
    n -= quot * iac;
    idx[d] = (int)quot + range->lower[d];
  }
}

template <int ND>
__device__ __forceinline__ long
core_range_idx(const struct gkyl_range *range, const int *idx)
{
  long lin = range->ac[0];
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    lin += (long)range->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

__host__ __device__ inline bool
core_range_empty(const struct gkyl_range *range)
{
  if (!range || range->volume <= 0) {
    return true;
  }
  for (int d = 0; d < range->ndim; ++d) {
    if (range->upper[d] < range->lower[d]) {
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// dg_interpolate p=2 (serendipity 1x/2x/3x). The canonical target-gather kernels accumulate into
// the target cell, so the host entry clears the target range first, exactly as the stock path does.
// ---------------------------------------------------------------------------------------------

template <int ND, int DIR>
__device__ __forceinline__ void
core_interp_p2_call(
  const double *w_do, const double *w_tar, const double *dx_do, const double *dx_tar,
  const double *fdo, double *ftar
)
{
  if constexpr (ND == 1) {
    core_interp_inl::dg_interpolate_1x_ser_p2_x(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  } else if constexpr (ND == 2 && DIR == 0) {
    core_interp_inl::dg_interpolate_2x_ser_p2_x(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  } else if constexpr (ND == 2 && DIR == 1) {
    core_interp_inl::dg_interpolate_2x_ser_p2_y(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  } else if constexpr (ND == 3 && DIR == 0) {
    core_interp_inl::dg_interpolate_3x_ser_p2_x(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  } else if constexpr (ND == 3 && DIR == 1) {
    core_interp_inl::dg_interpolate_3x_ser_p2_y(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  } else if constexpr (ND == 3 && DIR == 2) {
    core_interp_inl::dg_interpolate_3x_ser_p2_z(w_do, w_tar, dx_do, dx_tar, fdo, ftar);
  }
}

template <int ND, int DIR>
__global__ static void
core_interp_p2_ker(
  struct gkyl_rect_grid grid_do, struct gkyl_rect_grid grid_tar, struct gkyl_range range_do,
  struct gkyl_range range_tar, int n_do, int n_tar, const struct gkyl_array *GKYL_RESTRICT fdo,
  struct gkyl_array *GKYL_RESTRICT ftar
)
{
  int idx_do[GKYL_MAX_DIM];
  int idx_tar[GKYL_MAX_DIM];
  double xc_do[GKYL_MAX_DIM];
  double xc_tar[GKYL_MAX_DIM];
  const int tar_lo_bound = range_tar.lower[DIR];
  const int tar_up_bound = range_tar.upper[DIR];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range_do.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    core_inv_idx<ND>(&range_do, linc1, idx_do);
    long linidx_do = core_range_idx<ND>(&range_do, idx_do);
    const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, linidx_do);

#pragma unroll
    for (int d = 0; d < ND; ++d) {
      xc_do[d] = grid_do.lower[d] + ((double)idx_do[d] - 0.5) * grid_do.dx[d];
      idx_tar[d] = idx_do[d];
    }

    // Exact integer overlap bounds for the donor cell onto target cells (the same construction as
    // dg_interpolate.c), avoiding floor/ceil drift on non-dyadic refinement/coarsening ratios.
    const int i_do = idx_do[DIR];
    const long num_lo = (long)(i_do - 1) * (long)n_tar;
    const long q_lo = num_lo >= 0 ? (num_lo / (long)n_do) :
                                    -((-num_lo + (long)n_do - 1L) / (long)n_do);
    const long num_up = (long)i_do * (long)n_tar;
    const long q_up = num_up >= 0 ? ((num_up + (long)n_do - 1L) / (long)n_do) :
                                    -((-num_up) / (long)n_do);
    int i_tar_lo = (int)(1L + q_lo);
    int i_tar_up = (int)q_up;
    if (i_tar_lo < tar_lo_bound) {
      i_tar_lo = tar_lo_bound;
    }
    if (i_tar_up > tar_up_bound) {
      i_tar_up = tar_up_bound;
    }

    for (int it = i_tar_lo; it <= i_tar_up; ++it) {
      idx_tar[DIR] = it;
#pragma unroll
      for (int d = 0; d < ND; ++d) {
        xc_tar[d] = grid_tar.lower[d] + ((double)idx_tar[d] - 0.5) * grid_tar.dx[d];
      }
      long linidx_tar = core_range_idx<ND>(&range_tar, idx_tar);
      double *ftar_c = (double *)gkyl_array_fetch(ftar, linidx_tar);
      core_interp_p2_call<ND, DIR>(xc_do, xc_tar, grid_do.dx, grid_tar.dx, fdo_c, ftar_c);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// nodal_ops n2m (nodal -> modal). Each thread gathers the nodal values of one cell component into
// a per-thread shared-memory slot (so no local array is needed) and calls the canonical transform
// directly.
// ---------------------------------------------------------------------------------------------

constexpr int CORE_NODAL_THREADS = 32;

template <int OP>
__global__ static void
core_nodal_n2m_ker(
  int num_basis, int num_comp, struct gkyl_range nrange, struct gkyl_range update_range,
  const struct gkyl_array *nodes, const struct gkyl_array *nodal_fld, struct gkyl_array *modal_fld
)
{
  extern __shared__ double core_nodal_buf[];
  double *fnodal = core_nodal_buf + (size_t)threadIdx.x * (size_t)num_basis;
  constexpr int ND = core_op_dim<OP>();
  constexpr int P = core_op_nodal_order<OP>();

  int idx[GKYL_MAX_DIM];
  int nidx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    core_inv_idx<ND>(&update_range, linc1, idx);
    long linc = core_range_idx<ND>(&update_range, idx);
    double *arr_p = (double *)gkyl_array_fetch(modal_fld, linc);

    for (int i = 0; i < num_comp; ++i) {
      for (int k = 0; k < num_basis; ++k) {
        const double *temp = (const double *)gkyl_array_cfetch(nodes, k);
#pragma unroll
        for (int j = 0; j < ND; ++j) {
          if constexpr (P == 1) {
            nidx[j] = (idx[j] - update_range.lower[j]) + (int)((temp[j] + 1.0) * 0.5);
          } else {
            nidx[j] = 2 * (idx[j] - update_range.lower[j]) + (int)(temp[j] + 1.0);
          }
        }
        long lin_nidx = core_range_idx<ND>(&nrange, nidx);
        const double *temp_n = (const double *)gkyl_array_cfetch(nodal_fld, lin_nidx);
        fnodal[k] = temp_n[i];
      }
      core_nodal_to_modal<OP>(fnodal, &arr_p[(size_t)num_basis * (size_t)i]);
    }
  }
}

// nodal_ops m2n (modal -> nodal) and m2n_deflated: one direct eval_expand per component.
// For p=2 serendipity (2*cells + 1 nodes per axis), each valid serendipity node (at most one odd
// axis index) maps deterministically to the last cell covering it in row-major order, matching
// CPU gkyl_nodal_ops_m2n_corners_p2 with zero data races.
template <int OP>
__global__ static void
core_nodal_m2n_ker(
  int num_basis, int num_comp, struct gkyl_rect_grid grid, struct gkyl_range nrange,
  struct gkyl_range update_range, const struct gkyl_array *nodes, struct gkyl_array *nodal_fld,
  const struct gkyl_array *modal_fld
)
{
  constexpr int ND = core_op_dim<OP>();
  constexpr int P = core_op_nodal_order<OP>();
  int idx[GKYL_MAX_DIM];
  int midx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)nrange.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    core_inv_idx<ND>(&nrange, linc1, idx);
    long linc = core_range_idx<ND>(&nrange, idx);

    if constexpr (P == 2) {
      int odd_count = 0;
      double xi[ND];
      bool valid = true;
#pragma unroll
      for (int j = 0; j < ND; ++j) {
        const int rel = idx[j] - nrange.lower[j];
        const int upper_rel = nrange.upper[j] - nrange.lower[j];
        const int ncells = upper_rel / 2;
        if (ncells <= 0) {
          valid = false;
        }
        odd_count += (rel & 1);
        const int c = (rel >= upper_rel) ? (ncells - 1) : (rel / 2);
        midx[j] = update_range.lower[j] + c;
        xi[j] = (double)(rel - 2 * c) - 1.0;
      }
      if (!valid || odd_count > 1) {
        continue;
      }
      long lidx = core_range_idx<ND>(&update_range, midx);
      const double *arr_p = (const double *)gkyl_array_cfetch(modal_fld, lidx);
      double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
      for (int j = 0; j < num_comp; ++j) {
        temp[j] = core_eval_expand<OP>(xi, &arr_p[(size_t)j * (size_t)num_basis]);
      }
    } else {
      int node_idx = 0;
#pragma unroll
      for (int j = 0; j < ND; ++j) {
        const int mod = (j == 0) ? 1 : 0;
        if (idx[j] == nrange.upper[j]) {
          midx[j] = idx[j] + update_range.lower[j] - 1;
          node_idx += 2 * j + mod;
        } else {
          midx[j] = idx[j] + update_range.lower[j];
        }
      }
      long lidx = core_range_idx<ND>(&update_range, midx);
      const double *arr_p = (const double *)gkyl_array_cfetch(modal_fld, lidx);
      double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
      const double *node_i = (const double *)gkyl_array_cfetch(nodes, node_idx);
      for (int j = 0; j < num_comp; ++j) {
        temp[j] = core_eval_expand<OP>(node_i, &arr_p[(size_t)j * (size_t)num_basis]);
      }
    }
  }
}

template <int OP>
__global__ static void
core_nodal_m2n_deflated_ker(
  int num_basis, int num_comp, struct gkyl_rect_grid deflated_grid, struct gkyl_range nrange,
  struct gkyl_range deflated_nrange, struct gkyl_range deflated_update_range,
  const struct gkyl_array *nodes, struct gkyl_array *nodal_fld,
  const struct gkyl_array *deflated_modal_fld, int extra_idx
)
{
  constexpr int ND = core_op_dim<OP>();
  constexpr int NDT = ND + 1;
  constexpr int P = core_op_nodal_order<OP>();
  int idx[GKYL_MAX_DIM];
  int midx[GKYL_MAX_DIM];
  idx[ND] = extra_idx;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)deflated_nrange.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // The last (deflated) dimension is fixed to extra_idx; only the leading ND indices vary.
    core_inv_idx<ND>(&deflated_nrange, linc1, idx);
    long linc = core_range_idx<NDT>(&nrange, idx);

    if constexpr (P == 2) {
      int odd_count = 0;
      double xi[ND];
      bool valid = true;
#pragma unroll
      for (int j = 0; j < ND; ++j) {
        const int rel = idx[j] - deflated_nrange.lower[j];
        const int upper_rel = deflated_nrange.upper[j] - deflated_nrange.lower[j];
        const int ncells = upper_rel / 2;
        if (ncells <= 0) {
          valid = false;
        }
        odd_count += (rel & 1);
        const int c = (rel >= upper_rel) ? (ncells - 1) : (rel / 2);
        midx[j] = deflated_update_range.lower[j] + c;
        xi[j] = (double)(rel - 2 * c) - 1.0;
      }
      if (!valid || odd_count > 1) {
        continue;
      }
      long lidx = core_range_idx<ND>(&deflated_update_range, midx);
      const double *arr_p = (const double *)gkyl_array_cfetch(deflated_modal_fld, lidx);
      double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
      for (int j = 0; j < num_comp; ++j) {
        temp[j] = core_eval_expand<OP>(xi, &arr_p[(size_t)j * (size_t)num_basis]);
      }
    } else {
      int node_idx = 0;
#pragma unroll
      for (int j = 0; j < ND; ++j) {
        const int mod = (j == 0) ? 1 : 0;
        if (idx[j] == deflated_nrange.upper[j]) {
          midx[j] = idx[j] + deflated_update_range.lower[j] - 1;
          node_idx += 2 * j + mod;
        } else {
          midx[j] = idx[j] + deflated_update_range.lower[j];
        }
      }
      long lidx = core_range_idx<ND>(&deflated_update_range, midx);
      const double *arr_p = (const double *)gkyl_array_cfetch(deflated_modal_fld, lidx);
      double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
      const double *node_i = (const double *)gkyl_array_cfetch(nodes, node_idx);
      for (int j = 0; j < num_comp; ++j) {
        temp[j] = core_eval_expand<OP>(node_i, &arr_p[(size_t)j * (size_t)num_basis]);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// dg_basis_ops eval_array_at_coord_comp. The coordinate and output pointers are device pointers;
// the basis metadata is copied to the host by the entry point so the dispatch is a direct call.
// ---------------------------------------------------------------------------------------------

template <int OP>
__global__ static void
core_basis_eval_at_coord_ker(
  const struct gkyl_array *arr, const double *coord, struct gkyl_rect_grid grid,
  struct gkyl_range rng, double *out
)
{
  constexpr int ND = core_op_dim<OP>();
  // One thread per launch: keep the index/coordinate buffer in shared memory so the kernel has
  // no local frame (STACK:0).
  __shared__ int coord_idx_s[GKYL_MAX_DIM];
  __shared__ double xc_s[GKYL_MAX_DIM];
  __shared__ double coord_log_s[GKYL_MAX_DIM];
  int *coord_idx = coord_idx_s;
  gkyl_rect_grid_coord_idx(&grid, coord, coord_idx);

  if (gkyl_range_contains_idx(&rng, coord_idx)) {
    gkyl_rect_grid_cell_center(&grid, coord_idx, xc_s);
#pragma unroll
    for (int d = 0; d < ND; ++d) {
      coord_log_s[d] = (2.0 / grid.dx[d]) * (coord[d] - xc_s[d]);
    }
    long linidx = core_range_idx<ND>(&rng, coord_idx);
    const double *arr_c = (const double *)gkyl_array_cfetch(arr, linidx);
    out[0] = core_eval_expand<OP>(coord_log_s, arr_c);
  } else {
    out[0] = -DBL_MAX;
  }
}

// ---------------------------------------------------------------------------------------------
// dg_differentiate. Canonical kernels exist for serendipity 1x p1/p2, 2x p1/p2 and 3x p1 only.
// ---------------------------------------------------------------------------------------------

template <int ND, int DIR, int ORDER, int P>
__device__ __forceinline__ void
core_diff_call(double dx, const double *fin, double *out)
{
  if constexpr (ND == 1 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_1x_p1_dir0_order1(dx, fin, out);
  } else if constexpr (ND == 1 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_1x_p1_dir0_order2(dx, fin, out);
  } else if constexpr (ND == 1 && P == 2 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_1x_p2_dir0_order1(dx, fin, out);
  } else if constexpr (ND == 1 && P == 2 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_1x_p2_dir0_order2(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 0 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_2x_p1_dir0_order1(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 0 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_2x_p1_dir0_order2(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 1 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_2x_p1_dir1_order1(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 1 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_2x_p1_dir1_order2(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 0 && P == 2 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_2x_p2_dir0_order1(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 0 && P == 2 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_2x_p2_dir0_order2(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 1 && P == 2 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_2x_p2_dir1_order1(dx, fin, out);
  } else if constexpr (ND == 2 && DIR == 1 && P == 2 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_2x_p2_dir1_order2(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 0 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir0_order1(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 0 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir0_order2(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 1 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir1_order1(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 1 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir1_order2(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 2 && P == 1 && ORDER == 1) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir2_order1(dx, fin, out);
  } else if constexpr (ND == 3 && DIR == 2 && P == 1 && ORDER == 2) {
    core_diff_inl::dg_differentiate_local_ser_3x_p1_dir2_order2(dx, fin, out);
  }
}

template <int ND, int DIR, int ORDER, int P>
__global__ static void
core_diff_ker(
  int num_basis, double dx, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *inp
)
{
  for (unsigned long linc =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc < (unsigned long)out->size;
       linc += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, linc);
    double *out_d = (double *)gkyl_array_fetch(out, linc);
    core_diff_call<ND, DIR, ORDER, P>(
      dx, inp_d + (size_t)c_iop * (size_t)num_basis, out_d + (size_t)c_oop * (size_t)num_basis
    );
  }
}

template <int ND, int DIR, int ORDER, int P>
__global__ static void
core_diff_range_ker(
  int num_basis, double dx, int c_oop, struct gkyl_array *out, int c_iop,
  const struct gkyl_array *inp, struct gkyl_range range
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    core_inv_idx<ND>(&range, linc1, idx);
    long start = core_range_idx<ND>(&range, idx);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);
    double *out_d = (double *)gkyl_array_fetch(out, start);
    core_diff_call<ND, DIR, ORDER, P>(
      dx, inp_d + (size_t)c_iop * (size_t)num_basis, out_d + (size_t)c_oop * (size_t)num_basis
    );
  }
}

// ---------------------------------------------------------------------------------------------
// dg_eval_at_coord_proj. One direct canonical evaluation kernel per (family, ndim, order, dir mask).
// ---------------------------------------------------------------------------------------------

// Macros listing the canonical evaluation functions by direction bitmask. The first argument is
// the mask, the second the canonical function suffix.
#define CORE_EVPROJ_SER_1D(F) \
  if constexpr (MASK == 1)    \
  core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x_ser_##F##_eval_dirs_0(coords, fdo, ftar)
#define CORE_EVPROJ_SER_2D(F)                                                                \
  if constexpr (MASK == 1)                                                                   \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x_ser_##F##_eval_dirs_0(coords, fdo, ftar); \
  else if constexpr (MASK == 2)                                                              \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x_ser_##F##_eval_dirs_1(coords, fdo, ftar); \
  else if constexpr (MASK == 3)                                                              \
  core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x_ser_##F##_eval_dirs_01(coords, fdo, ftar)
#define CORE_EVPROJ_SER_3D(F)                                                                 \
  if constexpr (MASK == 1)                                                                    \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_0(coords, fdo, ftar);  \
  else if constexpr (MASK == 2)                                                               \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_1(coords, fdo, ftar);  \
  else if constexpr (MASK == 3)                                                               \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_01(coords, fdo, ftar); \
  else if constexpr (MASK == 4)                                                               \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_2(coords, fdo, ftar);  \
  else if constexpr (MASK == 5)                                                               \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_02(coords, fdo, ftar); \
  else if constexpr (MASK == 6)                                                               \
    core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_12(coords, fdo, ftar); \
  else if constexpr (MASK == 7)                                                               \
  core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x_ser_##F##_eval_dirs_012(coords, fdo, ftar)

template <int FAMILY, int ND, int P, int MASK>
__device__ __forceinline__ void
core_evproj_call(const double *coords, const double *fdo, double *ftar)
{
  if constexpr (FAMILY == 0 && ND == 1 && P == 1) {
    CORE_EVPROJ_SER_1D(p1);
  } else if constexpr (FAMILY == 0 && ND == 1 && P == 2) {
    CORE_EVPROJ_SER_1D(p2);
  } else if constexpr (FAMILY == 0 && ND == 2 && P == 1) {
    CORE_EVPROJ_SER_2D(p1);
  } else if constexpr (FAMILY == 0 && ND == 2 && P == 2) {
    CORE_EVPROJ_SER_2D(p2);
  } else if constexpr (FAMILY == 0 && ND == 3 && P == 1) {
    CORE_EVPROJ_SER_3D(p1);
  } else if constexpr (FAMILY == 0 && ND == 3 && P == 2) {
    // The 3x p2 canonical files exist for every direction mask.
    CORE_EVPROJ_SER_3D(p2);
  } else if constexpr (FAMILY == 1 && ND == 2) {
    if constexpr (MASK == 1) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x1v_gkhyb_p1_eval_dirs_0(coords, fdo, ftar);
    } else if constexpr (MASK == 2) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x1v_gkhyb_p1_eval_dirs_1(coords, fdo, ftar);
    } else if constexpr (MASK == 3) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x1v_gkhyb_p1_eval_dirs_01(coords, fdo, ftar);
    }
  } else if constexpr (FAMILY == 1 && ND == 3) {
    if constexpr (MASK == 1) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_0(coords, fdo, ftar);
    } else if constexpr (MASK == 2) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_1(coords, fdo, ftar);
    } else if constexpr (MASK == 3) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_01(coords, fdo, ftar);
    } else if constexpr (MASK == 4) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_2(coords, fdo, ftar);
    } else if constexpr (MASK == 5) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_02(coords, fdo, ftar);
    } else if constexpr (MASK == 6) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_12(coords, fdo, ftar);
    } else if constexpr (MASK == 7) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_1x2v_gkhyb_p1_eval_dirs_012(coords, fdo, ftar);
    }
  } else if constexpr (FAMILY == 1 && ND == 4) {
    if constexpr (MASK == 1) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_0(coords, fdo, ftar);
    } else if constexpr (MASK == 2) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_1(coords, fdo, ftar);
    } else if constexpr (MASK == 3) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_01(coords, fdo, ftar);
    } else if constexpr (MASK == 4) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_2(coords, fdo, ftar);
    } else if constexpr (MASK == 5) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_02(coords, fdo, ftar);
    } else if constexpr (MASK == 6) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_12(coords, fdo, ftar);
    } else if constexpr (MASK == 7) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_012(coords, fdo, ftar);
    } else if constexpr (MASK == 8) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_3(coords, fdo, ftar);
    } else if constexpr (MASK == 9) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_03(coords, fdo, ftar);
    } else if constexpr (MASK == 10) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_13(coords, fdo, ftar);
    } else if constexpr (MASK == 11) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_013(coords, fdo, ftar);
    } else if constexpr (MASK == 12) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_23(coords, fdo, ftar);
    } else if constexpr (MASK == 13) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_023(coords, fdo, ftar);
    } else if constexpr (MASK == 14) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_123(coords, fdo, ftar);
    } else if constexpr (MASK == 15) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_2x2v_gkhyb_p1_eval_dirs_0123(coords, fdo, ftar);
    }
  } else if constexpr (FAMILY == 1 && ND == 5) {
    if constexpr (MASK == 1) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_0(coords, fdo, ftar);
    } else if constexpr (MASK == 2) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_1(coords, fdo, ftar);
    } else if constexpr (MASK == 3) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_01(coords, fdo, ftar);
    } else if constexpr (MASK == 4) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_2(coords, fdo, ftar);
    } else if constexpr (MASK == 5) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_02(coords, fdo, ftar);
    } else if constexpr (MASK == 6) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_12(coords, fdo, ftar);
    } else if constexpr (MASK == 7) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_012(coords, fdo, ftar);
    } else if constexpr (MASK == 8) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_3(coords, fdo, ftar);
    } else if constexpr (MASK == 9) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_03(coords, fdo, ftar);
    } else if constexpr (MASK == 10) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_13(coords, fdo, ftar);
    } else if constexpr (MASK == 11) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_013(coords, fdo, ftar);
    } else if constexpr (MASK == 12) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_23(coords, fdo, ftar);
    } else if constexpr (MASK == 13) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_023(coords, fdo, ftar);
    } else if constexpr (MASK == 14) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_123(coords, fdo, ftar);
    } else if constexpr (MASK == 15) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_0123(coords, fdo, ftar);
    } else if constexpr (MASK == 16) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_4(coords, fdo, ftar);
    } else if constexpr (MASK == 17) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_04(coords, fdo, ftar);
    } else if constexpr (MASK == 18) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_14(coords, fdo, ftar);
    } else if constexpr (MASK == 19) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_014(coords, fdo, ftar);
    } else if constexpr (MASK == 20) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_24(coords, fdo, ftar);
    } else if constexpr (MASK == 21) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_024(coords, fdo, ftar);
    } else if constexpr (MASK == 22) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_124(coords, fdo, ftar);
    } else if constexpr (MASK == 23) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_0124(coords, fdo, ftar);
    } else if constexpr (MASK == 24) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_34(coords, fdo, ftar);
    } else if constexpr (MASK == 25) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_034(coords, fdo, ftar);
    } else if constexpr (MASK == 26) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_134(coords, fdo, ftar);
    } else if constexpr (MASK == 27) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_0134(coords, fdo, ftar);
    } else if constexpr (MASK == 28) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_234(coords, fdo, ftar);
    } else if constexpr (MASK == 29) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_0234(coords, fdo, ftar);
    } else if constexpr (MASK == 30) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_1234(coords, fdo, ftar);
    } else if constexpr (MASK == 31) {
      core_evproj_inl::gkyl_dg_eval_at_coord_proj_3x2v_gkhyb_p1_eval_dirs_01234(coords, fdo, ftar);
    }
  }
}

#undef CORE_EVPROJ_SER_1D
#undef CORE_EVPROJ_SER_2D
#undef CORE_EVPROJ_SER_3D

struct core_evproj_bool {
  bool c[GKYL_MAX_DIM];
};

struct core_evproj_idx {
  int c[GKYL_MAX_DIM];
};

struct core_evproj_coord {
  double c[GKYL_MAX_DIM];
};

__host__ __device__ constexpr int
core_popcount_mask(int mask)
{
  int cnt = 0;
  for (int b = 0; b < GKYL_MAX_DIM; ++b) {
    if (mask & (1 << b)) {
      cnt++;
    }
  }
  return cnt;
}

template <int FAMILY, int ND, int P, int MASK>
__global__ static void
core_evproj_ker(
  int num_basis_do, int num_basis_tar, int ncomp, struct core_evproj_bool is_eval,
  struct core_evproj_coord eval_coords_log, struct core_evproj_idx cell_idx,
  struct gkyl_range rng_do, struct gkyl_range rng_tar, const struct gkyl_array *fdo,
  struct gkyl_array *ftar
)
{
  constexpr int ND_TAR = ND - core_popcount_mask(MASK);
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)rng_tar.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // Walk the donor dimensions in order. Evaluated donor directions take the fixed cell index;
    // the remaining ones consume the target range's leading dimensions, whose linear index is
    // decoded in the same loop. When all donor dimensions are evaluated (ND_TAR == 0), rng_tar is
    // a 1D scalar range (e.g. [1..1]) and its single axis must be decoded explicitly.
    long start_do = rng_do.ac[0];
    long start_tar = rng_tar.ac[0];
    if constexpr (ND_TAR == 0) {
      start_tar += (long)rng_tar.ac[1] * ((long)linc1 + (long)rng_tar.lower[0]);
#pragma unroll
      for (int d = 0; d < ND; ++d) {
        start_do += (long)rng_do.ac[d + 1] * (long)cell_idx.c[d];
      }
    } else {
      unsigned long rem = linc1;
      int c = 0;
#pragma unroll
      for (int d = 0; d < ND; ++d) {
        int idx_d;
        if (MASK & (1 << d)) {
          idx_d = cell_idx.c[d];
        } else {
          const unsigned long iac = (unsigned long)rng_tar.iac[c + 1];
          const unsigned long quot = rem / iac;
          rem -= quot * iac;
          idx_d = (int)quot + rng_tar.lower[c];
          start_tar += (long)rng_tar.ac[c + 1] * (long)idx_d;
          c++;
        }
        start_do += (long)rng_do.ac[d + 1] * (long)idx_d;
      }
    }

    const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, start_do);
    double *ftar_c = (double *)gkyl_array_fetch(ftar, start_tar);
    for (int n = 0; n < ncomp; n++) {
      core_evproj_call<FAMILY, ND, P, MASK>(
        eval_coords_log.c, fdo_c + (size_t)n * (size_t)num_basis_do,
        ftar_c + (size_t)n * (size_t)num_basis_tar
      );
    }
  }
}

// Launch one (family, ndim, order) evaluation with a runtime direction mask. Returns false for a
// mask outside the canonical tables.
template <int FAMILY, int ND, int P>
bool
core_evproj_launch(
  int mask, int num_basis_do, int num_basis_tar, int ncomp, const bool *is_eval,
  const double *eval_coords_log, const int *cell_idx, const struct gkyl_range *rng_do,
  const struct gkyl_range *rng_tar, const struct gkyl_array *fdo, struct gkyl_array *ftar,
  int nthreads
)
{
  struct core_evproj_bool is_eval_d = {};
  struct core_evproj_coord coords_d = {};
  struct core_evproj_idx cell_d = {};
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    is_eval_d.c[d] = is_eval[d];
  }
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    coords_d.c[d] = eval_coords_log[d];
  }
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    cell_d.c[d] = cell_idx[d];
  }
  const int nblocks = gkyl_cu_nblocks_capped(rng_tar->volume, nthreads, 65535);

#define CORE_EVPROJ_LAUNCH_CASE(M)                                                        \
  case M:                                                                                 \
    core_evproj_ker<FAMILY, ND, P, M><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
      num_basis_do, num_basis_tar, ncomp, is_eval_d, coords_d, cell_d, *rng_do, *rng_tar, \
      fdo->on_dev, ftar->on_dev                                                           \
    );                                                                                    \
    return true

  switch (mask) {
    CORE_EVPROJ_LAUNCH_CASE(1);
    CORE_EVPROJ_LAUNCH_CASE(2);
    CORE_EVPROJ_LAUNCH_CASE(3);
    CORE_EVPROJ_LAUNCH_CASE(4);
    CORE_EVPROJ_LAUNCH_CASE(5);
    CORE_EVPROJ_LAUNCH_CASE(6);
    CORE_EVPROJ_LAUNCH_CASE(7);
    CORE_EVPROJ_LAUNCH_CASE(8);
    CORE_EVPROJ_LAUNCH_CASE(9);
    CORE_EVPROJ_LAUNCH_CASE(10);
    CORE_EVPROJ_LAUNCH_CASE(11);
    CORE_EVPROJ_LAUNCH_CASE(12);
    CORE_EVPROJ_LAUNCH_CASE(13);
    CORE_EVPROJ_LAUNCH_CASE(14);
    CORE_EVPROJ_LAUNCH_CASE(15);
    CORE_EVPROJ_LAUNCH_CASE(16);
    CORE_EVPROJ_LAUNCH_CASE(17);
    CORE_EVPROJ_LAUNCH_CASE(18);
    CORE_EVPROJ_LAUNCH_CASE(19);
    CORE_EVPROJ_LAUNCH_CASE(20);
    CORE_EVPROJ_LAUNCH_CASE(21);
    CORE_EVPROJ_LAUNCH_CASE(22);
    CORE_EVPROJ_LAUNCH_CASE(23);
    CORE_EVPROJ_LAUNCH_CASE(24);
    CORE_EVPROJ_LAUNCH_CASE(25);
    CORE_EVPROJ_LAUNCH_CASE(26);
    CORE_EVPROJ_LAUNCH_CASE(27);
    CORE_EVPROJ_LAUNCH_CASE(28);
    CORE_EVPROJ_LAUNCH_CASE(29);
    CORE_EVPROJ_LAUNCH_CASE(30);
    CORE_EVPROJ_LAUNCH_CASE(31);
    default:
      return false;
  }
#undef CORE_EVPROJ_LAUNCH_CASE
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Host entry points (C linkage). Every entry returns false for an unsupported configuration so
// the caller can run the stock path.
// ---------------------------------------------------------------------------------------------

extern "C" {

void gkyl_dg_interpolate_advance_1x_p1_cu(
  int cdim, int ndim, int dir, double lo_dir, double dx_do, double dx_tar, int n_do, int n_tar,
  const struct gkyl_range *phase_rng_do, const struct gkyl_range *phase_rng_tar,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
);

bool
gkyl_dg_interpolate_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int ndim, int poly_order, int dir
)
{
  if (dir < 0 || dir >= ndim) {
    return false;
  }
  const int vdim = ndim - cdim;
  if (poly_order == 1) {
    if (vdim == 0) {
      return b_type == GKYL_BASIS_MODAL_SERENDIPITY && ndim >= 1 && ndim <= 3;
    }
    if (b_type == GKYL_BASIS_MODAL_GKHYBRID) {
      return (cdim == 1 && (ndim == 2 || ndim == 3)) || (cdim == 2 && ndim == 4) ||
             (cdim == 3 && ndim == 5);
    }
    return false;
  }
  if (poly_order == 2) {
    return b_type == GKYL_BASIS_MODAL_SERENDIPITY && vdim == 0 && ndim >= 1 && ndim <= 3;
  }
  return false;
}

bool
gkyl_dg_interpolate_advance_1x_fast_cu(
  int cdim, int ndim, int dir, enum gkyl_basis_type b_type, int poly_order, double lo_dir,
  double dx_do, double dx_tar, int n_do, int n_tar, const struct gkyl_rect_grid *grid_do,
  const struct gkyl_rect_grid *grid_tar, const struct gkyl_range *range_do,
  const struct gkyl_range *range_tar, const struct gkyl_array *GKYL_RESTRICT fdo,
  struct gkyl_array *GKYL_RESTRICT ftar
)
{
  if (core_range_empty(range_do) || core_range_empty(range_tar)) {
    return true;
  }
  if (!grid_do || !grid_tar || !fdo || !ftar) {
    return false;
  }
  if (!gkyl_dg_interpolate_has_fast_cu(b_type, cdim, ndim, poly_order, dir)) {
    return false;
  }
  if (poly_order == 1) {
    // The p=1 target-gather implementation is the existing self-contained non-RDC TU.
    gkyl_dg_interpolate_advance_1x_p1_cu(
      cdim, ndim, dir, lo_dir, dx_do, dx_tar, n_do, n_tar, range_do, range_tar, fdo, ftar
    );
    return true;
  }

  gkyl_array_clear_range(ftar, 0.0, range_tar);

  const int nthreads = (range_do->nthreads > 0 && range_do->nthreads <= 1024) ?
                         range_do->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(range_do->volume, nthreads, 65535);

  if (ndim == 1) {
    if (dir == 0) {
      core_interp_p2_ker<1, 0><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
  } else if (ndim == 2) {
    if (dir == 0) {
      core_interp_p2_ker<2, 0><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
    if (dir == 1) {
      core_interp_p2_ker<2, 1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
  } else if (ndim == 3) {
    if (dir == 0) {
      core_interp_p2_ker<3, 0><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
    if (dir == 1) {
      core_interp_p2_ker<3, 1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
    if (dir == 2) {
      core_interp_p2_ker<3, 2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *grid_do, *grid_tar, *range_do, *range_tar, n_do, n_tar, fdo->on_dev, ftar->on_dev
      );
      return true;
    }
  }
  return false;
}

bool
gkyl_nodal_ops_n2m_has_fast_cu(enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis)
{
  return core_op_has_nodal_n2m(core_basis_op_of(b_type, ndim, poly_order, num_basis));
}

bool
gkyl_nodal_ops_m2n_has_fast_cu(enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis)
{
  return core_op_has_nodal_m2n(core_basis_op_of(b_type, ndim, poly_order, num_basis));
}

bool
gkyl_nodal_ops_m2n_deflated_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
)
{
  return core_op_has_nodal_m2n(core_basis_op_of(b_type, ndim, poly_order, num_basis)) &&
         ndim <= GKYL_MAX_DIM - 1;
}

bool
gkyl_nodal_ops_n2m_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_array *nodes, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, const struct gkyl_array *nodal_fld,
  struct gkyl_array *modal_fld
)
{
  if (core_range_empty(nrange) || core_range_empty(update_range)) {
    return true;
  }
  if (!nodes || !nodal_fld || !modal_fld) {
    return false;
  }
  const int op = core_basis_op_of(b_type, ndim, poly_order, num_basis);
  if (!core_op_has_nodal_n2m(op) || num_basis > 20 || nrange->ndim != ndim ||
      update_range->ndim != ndim) {
    return false;
  }
  const int nthreads = CORE_NODAL_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(update_range->volume, nthreads, 65535);
  const size_t smem = (size_t)nthreads * (size_t)num_basis * sizeof(double);

#define CORE_NODAL_N2M_CASE(OP)                                                      \
  case OP:                                                                           \
    core_nodal_n2m_ker<OP><<<nblocks, nthreads, smem, gkyl_cu_active_stream()>>>(    \
      num_basis, num_comp, *nrange, *update_range, nodes->on_dev, nodal_fld->on_dev, \
      modal_fld->on_dev                                                              \
    );                                                                               \
    return true

  switch (op) {
    CORE_NODAL_N2M_CASE(CBO_SER_1D_P1);
    CORE_NODAL_N2M_CASE(CBO_SER_1D_P2);
    CORE_NODAL_N2M_CASE(CBO_SER_2D_P1);
    CORE_NODAL_N2M_CASE(CBO_SER_2D_P2);
    CORE_NODAL_N2M_CASE(CBO_SER_3D_P1);
    CORE_NODAL_N2M_CASE(CBO_SER_3D_P2);
    default:
      return false;
  }
#undef CORE_NODAL_N2M_CASE
}

bool
gkyl_nodal_ops_m2n_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, const struct gkyl_array *nodes,
  struct gkyl_array *nodal_fld, const struct gkyl_array *modal_fld
)
{
  if (core_range_empty(nrange) || core_range_empty(update_range)) {
    return true;
  }
  if (!grid || !nodes || !nodal_fld || !modal_fld) {
    return false;
  }
  const int op = core_basis_op_of(b_type, ndim, poly_order, num_basis);
  if (!core_op_has_nodal_m2n(op) || num_basis > 20 || nrange->ndim != ndim ||
      update_range->ndim != ndim) {
    return false;
  }
  const int nthreads = CORE_NODAL_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(nrange->volume, nthreads, 65535);

#define CORE_NODAL_M2N_CASE(OP)                                                             \
  case OP:                                                                                  \
    core_nodal_m2n_ker<OP><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(              \
      num_basis, num_comp, *grid, *nrange, *update_range, nodes->on_dev, nodal_fld->on_dev, \
      modal_fld->on_dev                                                                     \
    );                                                                                      \
    return true

  switch (op) {
    CORE_NODAL_M2N_CASE(CBO_SER_1D_P1);
    CORE_NODAL_M2N_CASE(CBO_SER_1D_P2);
    CORE_NODAL_M2N_CASE(CBO_SER_2D_P1);
    CORE_NODAL_M2N_CASE(CBO_SER_2D_P2);
    CORE_NODAL_M2N_CASE(CBO_SER_3D_P1);
    CORE_NODAL_M2N_CASE(CBO_SER_3D_P2);
    default:
      return false;
  }
#undef CORE_NODAL_M2N_CASE
}

bool
gkyl_nodal_ops_m2n_deflated_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_rect_grid *deflated_grid, const struct gkyl_range *nrange,
  const struct gkyl_range *deflated_nrange, const struct gkyl_range *deflated_update_range,
  const struct gkyl_array *nodes, struct gkyl_array *nodal_fld,
  const struct gkyl_array *deflated_modal_fld, int extra_idx
)
{
  if (core_range_empty(nrange) || core_range_empty(deflated_nrange) ||
      core_range_empty(deflated_update_range)) {
    return true;
  }
  if (!deflated_grid || !nodes || !nodal_fld || !deflated_modal_fld) {
    return false;
  }
  const int op = core_basis_op_of(b_type, ndim, poly_order, num_basis);
  if (!core_op_has_nodal_m2n(op) || num_basis > 20 || ndim > GKYL_MAX_DIM - 1 ||
      nrange->ndim != ndim + 1 || deflated_nrange->ndim != ndim ||
      deflated_update_range->ndim != ndim) {
    return false;
  }
  const int nthreads = CORE_NODAL_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(deflated_nrange->volume, nthreads, 65535);

#define CORE_NODAL_M2ND_CASE(OP)                                                              \
  case OP:                                                                                    \
    core_nodal_m2n_deflated_ker<OP><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(       \
      num_basis, num_comp, *deflated_grid, *nrange, *deflated_nrange, *deflated_update_range, \
      nodes->on_dev, nodal_fld->on_dev, deflated_modal_fld->on_dev, extra_idx                 \
    );                                                                                        \
    return true

  switch (op) {
    CORE_NODAL_M2ND_CASE(CBO_SER_1D_P1);
    CORE_NODAL_M2ND_CASE(CBO_SER_1D_P2);
    CORE_NODAL_M2ND_CASE(CBO_SER_2D_P1);
    CORE_NODAL_M2ND_CASE(CBO_SER_2D_P2);
    CORE_NODAL_M2ND_CASE(CBO_SER_3D_P1);
    CORE_NODAL_M2ND_CASE(CBO_SER_3D_P2);
    default:
      return false;
  }
#undef CORE_NODAL_M2ND_CASE
}

bool
gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
)
{
  const int op = core_basis_op_of(b_type, ndim, poly_order, num_basis);
  const bool ser_ok = op >= CBO_SER_1D_P0 && op <= CBO_SER_3D_P2;
  const bool gkhyb_ok = op >= CBO_GKHYB_1X1V_P1 && op <= CBO_GKHYB_3X2V_P1;
  return ser_ok || gkhyb_ok;
}

bool
gkyl_dg_basis_ops_eval_array_at_coord_comp_fast_cu(
  const struct gkyl_array *arr, const double *coord, const struct gkyl_basis *basis,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *rng, double *out
)
{
  if (core_range_empty(rng)) {
    return true;
  }
  if (!arr || !coord || !basis || !grid || !out) {
    return false;
  }
  // basis is the device copy when arr is on the device (see gkyl_dg_basis_ops.h). The dispatch
  // needs its metadata on the host; abort capture before issuing a synchronous D2H copy.
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return true;
  }
  struct gkyl_basis basis_ho = {};
  gkyl_cu_memcpy(&basis_ho, basis, sizeof(basis_ho), GKYL_CU_MEMCPY_D2H);
  const int op =
    core_basis_op_of(basis_ho.b_type, basis_ho.ndim, basis_ho.poly_order, basis_ho.num_basis);
  if (op == CBO_NONE || op > CBO_GKHYB_3X2V_P1 || rng->ndim != basis_ho.ndim ||
      grid->ndim != basis_ho.ndim) {
    return false;
  }

#define CORE_BASIS_EVAL_CASE(OP)                                                    \
  case OP:                                                                          \
    core_basis_eval_at_coord_ker<OP>                                                \
      <<<1, 1, 0, gkyl_cu_active_stream()>>>(arr->on_dev, coord, *grid, *rng, out); \
    return true

  switch (op) {
    CORE_BASIS_EVAL_CASE(CBO_SER_1D_P0);
    CORE_BASIS_EVAL_CASE(CBO_SER_1D_P1);
    CORE_BASIS_EVAL_CASE(CBO_SER_1D_P2);
    CORE_BASIS_EVAL_CASE(CBO_SER_2D_P0);
    CORE_BASIS_EVAL_CASE(CBO_SER_2D_P1);
    CORE_BASIS_EVAL_CASE(CBO_SER_2D_P2);
    CORE_BASIS_EVAL_CASE(CBO_SER_3D_P0);
    CORE_BASIS_EVAL_CASE(CBO_SER_3D_P1);
    CORE_BASIS_EVAL_CASE(CBO_SER_3D_P2);
    CORE_BASIS_EVAL_CASE(CBO_GKHYB_1X1V_P1);
    CORE_BASIS_EVAL_CASE(CBO_GKHYB_1X2V_P1);
    CORE_BASIS_EVAL_CASE(CBO_GKHYB_2X2V_P1);
    CORE_BASIS_EVAL_CASE(CBO_GKHYB_3X2V_P1);
    default:
      return false;
  }
#undef CORE_BASIS_EVAL_CASE
}

bool
gkyl_dg_differentiate_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int dir, int diff_order
)
{
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY || dir < 0 || dir >= ndim ||
      (diff_order != 1 && diff_order != 2)) {
    return false;
  }
  if (ndim == 1 && (poly_order == 1 || poly_order == 2) && dir == 0) {
    return true;
  }
  if (ndim == 2 && (poly_order == 1 || poly_order == 2)) {
    return true;
  }
  if (ndim == 3 && poly_order == 1) {
    return true;
  }
  return false;
}

bool
gkyl_dg_differentiate_op_local_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int dir, int diff_order, int num_basis,
  double dx, int c_oop, struct gkyl_array *out, int c_iop, const struct gkyl_array *inp
)
{
  if (!out || out->size == 0) {
    return true;
  }
  if (!inp) {
    return false;
  }
  if (!gkyl_dg_differentiate_has_fast_cu(b_type, ndim, poly_order, dir, diff_order)) {
    return false;
  }

#define CORE_DIFF_CASE(ND, DIR, ORDER, P)                                                         \
  if (ndim == (ND) && dir == (DIR) && diff_order == (ORDER) && poly_order == (P)) {               \
    const int nthreads = (out->nthreads > 0 && out->nthreads <= 1024) ? out->nthreads :           \
                                                                        GKYL_DEFAULT_NUM_THREADS; \
    const int nblocks = gkyl_cu_nblocks_capped_sz(out->size, nthreads, 65535);                    \
    core_diff_ker<ND, DIR, ORDER, P><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(          \
      num_basis, dx, c_oop, out->on_dev, c_iop, inp->on_dev                                       \
    );                                                                                            \
    return true;                                                                                  \
  }

  CORE_DIFF_CASE(1, 0, 1, 1);
  CORE_DIFF_CASE(1, 0, 2, 1);
  CORE_DIFF_CASE(1, 0, 1, 2);
  CORE_DIFF_CASE(1, 0, 2, 2);
  CORE_DIFF_CASE(2, 0, 1, 1);
  CORE_DIFF_CASE(2, 0, 2, 1);
  CORE_DIFF_CASE(2, 1, 1, 1);
  CORE_DIFF_CASE(2, 1, 2, 1);
  CORE_DIFF_CASE(2, 0, 1, 2);
  CORE_DIFF_CASE(2, 0, 2, 2);
  CORE_DIFF_CASE(2, 1, 1, 2);
  CORE_DIFF_CASE(2, 1, 2, 2);
  CORE_DIFF_CASE(3, 0, 1, 1);
  CORE_DIFF_CASE(3, 0, 2, 1);
  CORE_DIFF_CASE(3, 1, 1, 1);
  CORE_DIFF_CASE(3, 1, 2, 1);
  CORE_DIFF_CASE(3, 2, 1, 1);
  CORE_DIFF_CASE(3, 2, 2, 1);
#undef CORE_DIFF_CASE
  return false;
}

bool
gkyl_dg_differentiate_op_local_range_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int dir, int diff_order, int num_basis,
  double dx, int c_oop, struct gkyl_array *out, int c_iop, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  if (core_range_empty(range)) {
    return true;
  }
  if (!out || !inp || range->ndim != ndim) {
    return false;
  }
  if (!gkyl_dg_differentiate_has_fast_cu(b_type, ndim, poly_order, dir, diff_order)) {
    return false;
  }

#define CORE_DIFF_RANGE_CASE(ND, DIR, ORDER, P)                                                \
  if (ndim == (ND) && dir == (DIR) && diff_order == (ORDER) && poly_order == (P)) {            \
    const int nthreads = (range->nthreads > 0 && range->nthreads <= 1024) ?                    \
                           range->nthreads :                                                   \
                           GKYL_DEFAULT_NUM_THREADS;                                           \
    const int nblocks = gkyl_cu_nblocks_capped(range->volume, nthreads, 65535);                \
    core_diff_range_ker<ND, DIR, ORDER, P><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
      num_basis, dx, c_oop, out->on_dev, c_iop, inp->on_dev, *range                            \
    );                                                                                         \
    return true;                                                                               \
  }

  CORE_DIFF_RANGE_CASE(1, 0, 1, 1);
  CORE_DIFF_RANGE_CASE(1, 0, 2, 1);
  CORE_DIFF_RANGE_CASE(1, 0, 1, 2);
  CORE_DIFF_RANGE_CASE(1, 0, 2, 2);
  CORE_DIFF_RANGE_CASE(2, 0, 1, 1);
  CORE_DIFF_RANGE_CASE(2, 0, 2, 1);
  CORE_DIFF_RANGE_CASE(2, 1, 1, 1);
  CORE_DIFF_RANGE_CASE(2, 1, 2, 1);
  CORE_DIFF_RANGE_CASE(2, 0, 1, 2);
  CORE_DIFF_RANGE_CASE(2, 0, 2, 2);
  CORE_DIFF_RANGE_CASE(2, 1, 1, 2);
  CORE_DIFF_RANGE_CASE(2, 1, 2, 2);
  CORE_DIFF_RANGE_CASE(3, 0, 1, 1);
  CORE_DIFF_RANGE_CASE(3, 0, 2, 1);
  CORE_DIFF_RANGE_CASE(3, 1, 1, 1);
  CORE_DIFF_RANGE_CASE(3, 1, 2, 1);
  CORE_DIFF_RANGE_CASE(3, 2, 1, 1);
  CORE_DIFF_RANGE_CASE(3, 2, 2, 1);
#undef CORE_DIFF_RANGE_CASE
  return false;
}

bool
gkyl_dg_eval_at_coord_proj_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_eval_dirs,
  const int *eval_dirs
)
{
  if (num_eval_dirs <= 0 || num_eval_dirs > ndim || !eval_dirs) {
    return false;
  }
  const int op = core_basis_op_of(b_type, ndim, poly_order, num_basis);
  if (op == CBO_NONE) {
    return false;
  }
  int mask = 0;
  for (int i = 0; i < num_eval_dirs; ++i) {
    if (eval_dirs[i] < 0 || eval_dirs[i] >= ndim) {
      return false;
    }
    const int bit = 1 << eval_dirs[i];
    if (mask & bit) {
      return false;
    }
    mask |= bit;
  }
  const bool ser_ok = b_type == GKYL_BASIS_MODAL_SERENDIPITY && ndim >= 1 && ndim <= 3 &&
                      (poly_order == 1 || poly_order == 2);
  const bool gkhyb_ok = b_type == GKYL_BASIS_MODAL_GKHYBRID && poly_order == 1 && ndim >= 2 &&
                        ndim <= 5;
  return (ser_ok || gkhyb_ok) && mask > 0 && mask < (1 << ndim);
}

bool
gkyl_dg_eval_at_coord_proj_advance_fast_cu(
  enum gkyl_basis_type b_type, int poly_order, int ndim_do, int num_basis_do, int num_basis_tar,
  int ncomp, int num_eval_dirs, const int *eval_dirs, const bool *is_eval,
  const double *eval_coords_log, const int *cell_idx, const struct gkyl_range *rng_do,
  const struct gkyl_range *rng_tar, const struct gkyl_array *fdo, struct gkyl_array *ftar
)
{
  if (core_range_empty(rng_do) || core_range_empty(rng_tar)) {
    return true;
  }
  if (!eval_dirs || !is_eval || !eval_coords_log || !cell_idx || !fdo || !ftar ||
      !gkyl_dg_eval_at_coord_proj_has_fast_cu(
        b_type, ndim_do, poly_order, num_basis_do, num_eval_dirs, eval_dirs
      )) {
    return false;
  }

  const int family = (b_type == GKYL_BASIS_MODAL_SERENDIPITY) ? 0 : 1;
  const int poly = poly_order;

  int mask = 0;
  for (int i = 0; i < num_eval_dirs; ++i) {
    mask |= (1 << eval_dirs[i]);
  }

  const int nthreads = (rng_tar->nthreads > 0 && rng_tar->nthreads <= 1024) ?
                         rng_tar->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;

  if (family == 0 && ndim_do == 1 && poly == 1) {
    return core_evproj_launch<0, 1, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 0 && ndim_do == 1 && poly == 2) {
    return core_evproj_launch<0, 1, 2>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 0 && ndim_do == 2 && poly == 1) {
    return core_evproj_launch<0, 2, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 0 && ndim_do == 2 && poly == 2) {
    return core_evproj_launch<0, 2, 2>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 0 && ndim_do == 3 && poly == 1) {
    return core_evproj_launch<0, 3, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 0 && ndim_do == 3 && poly == 2) {
    return core_evproj_launch<0, 3, 2>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 1 && ndim_do == 2) {
    return core_evproj_launch<1, 2, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 1 && ndim_do == 3) {
    return core_evproj_launch<1, 3, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 1 && ndim_do == 4) {
    return core_evproj_launch<1, 4, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  if (family == 1 && ndim_do == 5) {
    return core_evproj_launch<1, 5, 1>(
      mask, num_basis_do, num_basis_tar, ncomp, is_eval, eval_coords_log, cell_idx, rng_do, rng_tar,
      fdo, ftar, nthreads
    );
  }
  return false;
}

} // extern "C"
