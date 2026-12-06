/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) fast paths for fem_proj: the 1x/2x serendipity p1
// load (set_rhs), bias_src and solution (copy_sol) stencils.  The canonical generated kernels
// are embedded in a private namespace, so this translation unit has no cross-translation-unit
// device calls.  Unsupported dimensions/orders keep the stock fem_proj_cu.cu paths.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_fem_proj_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// Layout-compatible with struct fem_proj_bias_face in gkyl_fem_proj_priv.h; kept local so this
// TU does not pull in the device function-pointer tables of that header.
struct fem_proj_bias_face {
  struct gkyl_range range;
  int face;
  double value;
};

namespace fem_proj_fast_inl
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

#include "../ker/fem_proj/fem_proj_1x_ser_p1.c"
#include "../ker/fem_proj/fem_proj_2x_ser_p1.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__

} // namespace fem_proj_fast_inl

namespace
{

#define FEM_PROJ_FAST_SRC_1X_CASES(wt)                                                    \
  case 0:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_inx(                                 \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 1:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx(                      \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 2:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx(                   \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 3:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_upx_dirichletx(                      \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 4:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletx(       \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 5:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletx(    \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 6:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_upx_dirichletvarx(                   \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 7:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletvarx(    \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;                                                                               \
  case 8:                                                                                 \
    fem_proj_fast_inl::fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletvarx( \
      weight, input, bc_values, boundary_values, global_idx, out                          \
    );                                                                                    \
    return;

struct fem_proj_fast_1x {
  int periodic_mask;
  int c0, c1, c2, c3;
  int c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15;

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    if (periodic_mask) {
      if (upper_mask == 0) {
        fem_proj_fast_inl::fem_proj_1x_ser_p1_local_to_global_inx_periodicx(
          num_cells, relative, global_idx
        );
      } else {
        fem_proj_fast_inl::fem_proj_1x_ser_p1_local_to_global_upx_periodicx(
          num_cells, relative, global_idx
        );
      }
    } else {
      if (upper_mask == 0) {
        fem_proj_fast_inl::fem_proj_1x_ser_p1_local_to_global_inx_nonperiodicx(
          num_cells, relative, global_idx
        );
      } else {
        fem_proj_fast_inl::fem_proj_1x_ser_p1_local_to_global_upx_nonperiodicx(
          num_cells, relative, global_idx
        );
      }
    }
  }

  template <bool WEIGHTED>
  __device__ void src(
    int code, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *out
  ) const
  {
    if (WEIGHTED) {
      switch (code) {
        FEM_PROJ_FAST_SRC_1X_CASES(weighted)
      }
    } else {
      switch (code) {
        FEM_PROJ_FAST_SRC_1X_CASES(noweight)
      }
    }
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    if (face == 0) {
      fem_proj_fast_inl::fem_proj_1x_ser_p1_bias_src_lox_dirichletx(value, global_idx, rhs);
    } else {
      fem_proj_fast_inl::fem_proj_1x_ser_p1_bias_src_upx_dirichletx(value, global_idx, rhs);
    }
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    fem_proj_fast_inl::fem_proj_1x_ser_p1_sol(nodal, out);
  }
};

#define FEM_PROJ_FAST_L2G_2X_CASES(pmask, xbc, ybc)                                  \
  case 4 * (pmask) + 0:                                                              \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_local_to_global_inx_##xbc##x_iny_##ybc##y( \
      num_cells, relative, global_idx                                                \
    );                                                                               \
    return;                                                                          \
  case 4 * (pmask) + 1:                                                              \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_local_to_global_upx_##xbc##x_iny_##ybc##y( \
      num_cells, relative, global_idx                                                \
    );                                                                               \
    return;                                                                          \
  case 4 * (pmask) + 2:                                                              \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_local_to_global_inx_##xbc##x_upy_##ybc##y( \
      num_cells, relative, global_idx                                                \
    );                                                                               \
    return;                                                                          \
  case 4 * (pmask) + 3:                                                              \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_local_to_global_upx_##xbc##x_upy_##ybc##y( \
      num_cells, relative, global_idx                                                \
    );                                                                               \
    return;

#define FEM_PROJ_FAST_SRC_2X_ROW(wt, yid, ytag)                                                  \
  case 9 * (yid) + 0:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_inx_##ytag(                                 \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 1:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_##ytag(                      \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 2:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_##ytag(                   \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 3:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_upx_dirichletx_##ytag(                      \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 4:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletx_##ytag(       \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 5:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletx_##ytag(    \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 6:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_upx_dirichletvarx_##ytag(                   \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 7:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletvarx_##ytag(    \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;                                                                                      \
  case 9 * (yid) + 8:                                                                            \
    fem_proj_fast_inl::fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletvarx_##ytag( \
      weight, input, bc_values, boundary_values, global_idx, out                                 \
    );                                                                                           \
    return;

#define FEM_PROJ_FAST_SRC_2X_ALL(wt)                                \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 0, iny)                              \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 1, loy_dirichlety)                   \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 2, loy_dirichletvary)                \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 3, upy_dirichlety)                   \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 4, loy_dirichlety_upy_dirichlety)    \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 5, loy_dirichletvary_upy_dirichlety) \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 6, upy_dirichletvary)                \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 7, loy_dirichlety_upy_dirichletvary) \
  FEM_PROJ_FAST_SRC_2X_ROW(wt, 8, loy_dirichletvary_upy_dirichletvary)

struct fem_proj_fast_2x {
  int periodic_mask;
  int c0, c1, c2, c3, c4, c5, c6, c7;
  int c8, c9, c10, c11, c12, c13, c14, c15;

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    switch (4 * periodic_mask + upper_mask) {
      FEM_PROJ_FAST_L2G_2X_CASES(0, nonperiodic, nonperiodic)
      FEM_PROJ_FAST_L2G_2X_CASES(1, periodic, nonperiodic)
      FEM_PROJ_FAST_L2G_2X_CASES(2, nonperiodic, periodic)
      FEM_PROJ_FAST_L2G_2X_CASES(3, periodic, periodic)
    }
  }

  template <bool WEIGHTED>
  __device__ void src(
    int code, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *out
  ) const
  {
    if (WEIGHTED) {
      switch (code) {
        FEM_PROJ_FAST_SRC_2X_ALL(weighted)
      }
    } else {
      switch (code) {
        FEM_PROJ_FAST_SRC_2X_ALL(noweight)
      }
    }
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    switch (face) {
      case 0:
        fem_proj_fast_inl::fem_proj_2x_ser_p1_bias_src_lox_dirichletx_iny(value, global_idx, rhs);
        return;
      case 1:
        fem_proj_fast_inl::fem_proj_2x_ser_p1_bias_src_upx_dirichletx_iny(value, global_idx, rhs);
        return;
      case 2:
        fem_proj_fast_inl::fem_proj_2x_ser_p1_bias_src_inx_loy_dirichlety(value, global_idx, rhs);
        return;
      case 3:
        fem_proj_fast_inl::fem_proj_2x_ser_p1_bias_src_inx_upy_dirichlety(value, global_idx, rhs);
        return;
    }
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    fem_proj_fast_inl::fem_proj_2x_ser_p1_sol(nodal, out);
  }
};

#undef FEM_PROJ_FAST_SRC_2X_ALL
#undef FEM_PROJ_FAST_SRC_2X_ROW
#undef FEM_PROJ_FAST_L2G_2X_CASES
#undef FEM_PROJ_FAST_SRC_1X_CASES

template <int NDIM, int NODES, class STENCILS>
__global__ static void
fem_proj_load_fast_ker(
  struct gkyl_range range, const STENCILS stencils, const struct gkyl_array *weight,
  const struct gkyl_array *input, const double *bc_values, const struct gkyl_array *boundary_values,
  double *rhs
)
{
  int num_cells[NDIM];
  for (int d = 0; d < NDIM; ++d) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }
  for (unsigned long cell =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       cell < (unsigned long)range.volume; cell += (unsigned long)blockDim.x * gridDim.x) {
    long n = (long)cell;
    int relative[NDIM], idx[NDIM], upper_mask = 0;
    long loc = range.ac[0];
#pragma unroll
    for (int d = 0; d < NDIM; ++d) {
      const long stride = range.iac[d + 1];
      const long quot = n / stride;
      n -= quot * stride;
      relative[d] = (int)quot;
      idx[d] = (int)quot + range.lower[d];
      loc += idx[d] * range.ac[d + 1];
      upper_mask |= (relative[d] == num_cells[d] - 1) << d;
    }
    long global_idx[NODES];
    stencils.l2g(upper_mask, num_cells, relative, global_idx);
    int location = 0;
#pragma unroll
    for (int d = 0; d < NDIM; ++d) {
      const int position = (idx[d] == range.lower[d]) | ((idx[d] == range.upper[d]) << 1);
      location |= position << (2 * d);
    }
    const double *wgt_p = weight ? (const double *)gkyl_array_cfetch(weight, loc) : NULL;
    const double *bc_p = bc_values;
    const double *bnd_p =
      boundary_values ? (const double *)gkyl_array_cfetch(boundary_values, loc) : NULL;
    int code;
    if (NDIM == 1) {
      code = location == 0 ? stencils.c0 :
             location == 1 ? stencils.c1 :
             location == 2 ? stencils.c2 :
                             stencils.c3;
    } else {
      switch (location) {
        case 0:
          code = stencils.c0;
          break;
        case 1:
          code = stencils.c1;
          break;
        case 2:
          code = stencils.c2;
          break;
        case 3:
          code = stencils.c3;
          break;
        case 4:
          code = stencils.c4;
          break;
        case 5:
          code = stencils.c5;
          break;
        case 6:
          code = stencils.c6;
          break;
        case 7:
          code = stencils.c7;
          break;
        case 8:
          code = stencils.c8;
          break;
        case 9:
          code = stencils.c9;
          break;
        case 10:
          code = stencils.c10;
          break;
        case 11:
          code = stencils.c11;
          break;
        case 12:
          code = stencils.c12;
          break;
        case 13:
          code = stencils.c13;
          break;
        case 14:
          code = stencils.c14;
          break;
        default:
          code = stencils.c15;
          break;
      }
    }
    if (weight) {
      stencils.template src<true>(
        code, wgt_p, (const double *)gkyl_array_cfetch(input, loc), bc_p, bnd_p, global_idx, rhs
      );
    } else {
      stencils.template src<false>(
        code, wgt_p, (const double *)gkyl_array_cfetch(input, loc), bc_p, bnd_p, global_idx, rhs
      );
    }
  }
}

template <int NDIM, int NODES, class STENCILS>
__global__ static void
fem_proj_bias_fast_ker(
  struct gkyl_range range, const STENCILS stencils, int num_bias_face,
  const struct fem_proj_bias_face *bias_faces, double *rhs
)
{
  int num_cells[NDIM];
  for (int d = 0; d < NDIM; ++d) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }
  for (int b = 0; b < num_bias_face; ++b) {
    const struct fem_proj_bias_face *bias = &bias_faces[b];
    for (unsigned long cell =
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
         cell < (unsigned long)bias->range.volume; cell += (unsigned long)blockDim.x * gridDim.x) {
      long n = (long)cell;
      int relative[NDIM], upper_mask = 0;
#pragma unroll
      for (int d = 0; d < NDIM; ++d) {
        const long stride = bias->range.iac[d + 1];
        const long quot = n / stride;
        n -= quot * stride;
        relative[d] = (int)(quot + bias->range.lower[d] - range.lower[d]);
        upper_mask |= (relative[d] == num_cells[d] - 1) << d;
      }
      long global_idx[NODES];
      stencils.l2g(upper_mask, num_cells, relative, global_idx);
      stencils.bias_src(bias->face, bias->value, global_idx, rhs);
    }
  }
}

template <int NDIM, int NODES, class STENCILS>
__global__ static void
fem_proj_solution_fast_ker(
  struct gkyl_range range, const STENCILS stencils, const double *solution, struct gkyl_array *out
)
{
  int num_cells[NDIM];
  for (int d = 0; d < NDIM; ++d) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }
  for (unsigned long cell =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       cell < (unsigned long)range.volume; cell += (unsigned long)blockDim.x * gridDim.x) {
    long n = (long)cell;
    int relative[NDIM], upper_mask = 0;
    long loc = range.ac[0];
#pragma unroll
    for (int d = 0; d < NDIM; ++d) {
      const long stride = range.iac[d + 1];
      const long quot = n / stride;
      n -= quot * stride;
      relative[d] = (int)quot;
      loc += (int)(quot + range.lower[d]) * range.ac[d + 1];
      upper_mask |= (relative[d] == num_cells[d] - 1) << d;
    }
    long global_idx[NODES];
    stencils.l2g(upper_mask, num_cells, relative, global_idx);
    double nodal[NODES];
#pragma unroll
    for (int k = 0; k < NODES; ++k) {
      nodal[k] = solution[global_idx[k]];
    }
    stencils.sol(nodal, (double *)gkyl_array_fetch(out, loc));
  }
}

} // namespace

extern "C" {

void
fem_proj_load_fast_cu(
  const struct gkyl_range *range, int dim, int periodic_mask, const int *src_code,
  const struct gkyl_array *weight, const struct gkyl_array *input, const double *bc_values,
  const struct gkyl_array *boundary_values, double *rhs
)
{
  if (range->volume <= 0) {
    return;
  }
  if (dim == 1) {
    fem_proj_fast_1x s = {periodic_mask, src_code[0], src_code[1], src_code[2], src_code[3]};
    fem_proj_load_fast_ker<1, 2><<<range->nblocks, range->nthreads, 0, gkyl_cu_active_stream()>>>(
      *range, s, weight, input, bc_values, boundary_values, rhs
    );
  } else if (dim == 2) {
    fem_proj_fast_2x s = {periodic_mask, src_code[0],  src_code[1],  src_code[2],  src_code[3],
                          src_code[4],   src_code[5],  src_code[6],  src_code[7],  src_code[8],
                          src_code[9],   src_code[10], src_code[11], src_code[12], src_code[13],
                          src_code[14],  src_code[15]};
    fem_proj_load_fast_ker<2, 4><<<range->nblocks, range->nthreads, 0, gkyl_cu_active_stream()>>>(
      *range, s, weight, input, bc_values, boundary_values, rhs
    );
  }
}

void
fem_proj_bias_fast_cu(
  const struct gkyl_range *range, int dim, int periodic_mask, const int *src_code,
  const struct fem_proj_bias_face *bias_faces, int num_bias_face, double *rhs, int num_bias_blocks,
  int nthreads
)
{
  if (num_bias_face <= 0 || num_bias_blocks <= 0 || nthreads <= 0) {
    return;
  }
  if (dim == 1) {
    fem_proj_fast_1x s = {periodic_mask, src_code[0], src_code[1], src_code[2], src_code[3]};
    fem_proj_bias_fast_ker<1, 2><<<num_bias_blocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *range, s, num_bias_face, bias_faces, rhs
    );
  } else if (dim == 2) {
    fem_proj_fast_2x s = {periodic_mask, src_code[0],  src_code[1],  src_code[2],  src_code[3],
                          src_code[4],   src_code[5],  src_code[6],  src_code[7],  src_code[8],
                          src_code[9],   src_code[10], src_code[11], src_code[12], src_code[13],
                          src_code[14],  src_code[15]};
    fem_proj_bias_fast_ker<2, 4><<<num_bias_blocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *range, s, num_bias_face, bias_faces, rhs
    );
  }
}

void
fem_proj_solution_fast_cu(
  const struct gkyl_range *range, int dim, int periodic_mask, const int *src_code,
  const double *solution, struct gkyl_array *out
)
{
  if (range->volume <= 0) {
    return;
  }
  if (dim == 1) {
    fem_proj_fast_1x s = {periodic_mask, src_code[0], src_code[1], src_code[2], src_code[3]};
    fem_proj_solution_fast_ker<1, 2>
      <<<range->nblocks, range->nthreads, 0, gkyl_cu_active_stream()>>>(
        *range, s, solution, out->on_dev
      );
  } else if (dim == 2) {
    fem_proj_fast_2x s = {periodic_mask, src_code[0],  src_code[1],  src_code[2],  src_code[3],
                          src_code[4],   src_code[5],  src_code[6],  src_code[7],  src_code[8],
                          src_code[9],   src_code[10], src_code[11], src_code[12], src_code[13],
                          src_code[14],  src_code[15]};
    fem_proj_solution_fast_ker<2, 4>
      <<<range->nblocks, range->nthreads, 0, gkyl_cu_active_stream()>>>(
        *range, s, solution, out->on_dev
      );
  }
}

} // extern "C"
