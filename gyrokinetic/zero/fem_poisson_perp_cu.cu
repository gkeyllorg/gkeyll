/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_fem_assembly_priv.h>
#endif
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fem_poisson_perp.h>
#include <gkyl_fem_poisson_perp_priv.h>
}

// CUDA kernel to set device pointers to l2g kernel function.
// Doing function pointer stuff in here avoids troublesome
// cudaMemcpyFromSymbol.
__global__ static void
fem_poisson_perp_set_cu_l2gker_ptrs(
  struct gkyl_fem_poisson_perp_kernels *kers, int ndim, enum gkyl_basis_type b_type, int poly_order,
  const int *bckey
)
{
  int ndim_perp = ndim - 1;

  // Set l2g kernels.
  const local2global_kern_bcx_list_2x *local2global_2x_kernels;
  const local2global_kern_bcx_list_3x *local2global_3x_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      local2global_2x_kernels = ser_loc2glob_list_2x;
      local2global_3x_kernels = ser_loc2glob_list_3x;
      break;
    default:
      assert(false);
      break;
  }

  for (int k = 0; k < GKYL_IPOW(2, ndim_perp); k++) {
    kers->l2g[k] = ndim == 2 ? CK2x(local2global_2x_kernels, poly_order, k, bckey[0]) :
                               CK3x(local2global_3x_kernels, poly_order, k, bckey[0], bckey[1]);
  }
}

// CUDA kernel to set device pointers to RHS src and solution kernels.
__global__ static void
fem_poisson_perp_set_cu_ker_ptrs(
  struct gkyl_fem_poisson_perp_kernels *kers, enum gkyl_basis_type b_type, int ndim, int poly_order,
  const int *bckey
)
{
  int ndim_perp = ndim - 1;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      for (int k = 0; k < GKYL_IPOW(3, ndim_perp); k++) {
        kers->lhsker[k] = ndim == 2 ?
                            CK2x(ser_lhsstencil_list_2x, poly_order, k, bckey[0]) :
                            CK3x(ser_lhsstencil_list_3x, poly_order, k, bckey[0], bckey[1]);
      }
      break;
      //    case GKYL_BASIS_MODAL_TENSOR:
      //      break;
    default:
      assert(false);
      break;
  }

  // Set RHS stencil kernels.
  const srcstencil_kern_bcx_list_2x *srcstencil_2x_kernels;
  const srcstencil_kern_bcx_list_3x *srcstencil_3x_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      srcstencil_2x_kernels = ser_srcstencil_list_2x;
      srcstencil_3x_kernels = ser_srcstencil_list_3x;
      break;
      //    case GKYL_BASIS_MODAL_TENSOR:
      //      break;
    default:
      assert(false);
  }

  for (int k = 0; k < GKYL_IPOW(3, ndim_perp); k++) {
    kers->srcker[k] = ndim == 2 ? CK2x(srcstencil_2x_kernels, poly_order, k, bckey[0]) :
                                  CK3x(srcstencil_3x_kernels, poly_order, k, bckey[0], bckey[1]);
  }

  // Set the get solution stencil kernel.
  const solstencil_kern_list *solstencil_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      solstencil_kernels = ser_solstencil_list;
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      break;
    default:
      assert(false);
  }

  kers->solker = solstencil_kernels[ndim].kernels[poly_order];
}

__global__ static void
fem_poisson_perp_set_cu_biasker_ptrs(
  struct gkyl_fem_poisson_perp_kernels *kers, int ndim, enum gkyl_basis_type b_type, int poly_order,
  const int *bckey
)
{
  // Set biasing kernels.
  int ndim_perp = ndim - 1;
  const bias_src_kern_bcx_list_2x *bias_plane_2x_kernels;
  const bias_src_kern_bcx_list_3x *bias_plane_3x_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      bias_plane_2x_kernels = ser_bias_src_list_2x;
      bias_plane_3x_kernels = ser_bias_src_list_3x;
      break;
    default:
      assert(false);
      break;
  }

  for (int k = 0; k < (int)(pow(2, ndim_perp) + 0.5); k++) {
    if (ndim == 2) {
      kers->bias_src_ker[k] = CK2x(bias_plane_2x_kernels, poly_order, k, bckey[0]);
    } else if (ndim == 3) {
      kers->bias_src_ker[k] = CK3x(bias_plane_3x_kernels, poly_order, k, bckey[0], bckey[1]);
    }
  }
}

// Generic table-based stencil dispatch (any dimensionality and polynomial order).
struct fem_poisson_perp_cu_tables {
  const struct gkyl_fem_poisson_perp_kernels *kers;

  __device__ void l2g(int keri, const int *num_cells, const int *idx0, long *globalidx) const
  {
    kers->l2g[keri](num_cells, idx0, globalidx);
  }

  __device__ void src(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *dx,
    const double *rho, const double *bcvals, long par_off, const long *globalidx, double *bsrc
  ) const
  {
    kers->srcker[keri](epsilon, dx, rho, bcvals, par_off, globalidx, bsrc);
  }

  __device__ void lhs(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *kSq,
    const double *dx, const double *bcvals, const long *csr_val_idx, double *csr_values
  ) const
  {
    kers->lhsker[keri](epsilon, kSq, dx, bcvals, csr_val_idx, csr_values);
  }

  __device__ void bias_src(
    int keri, const int *edge, const int *perp_dirs, double val, long par_off,
    const long *globalidx, double *bsrc
  ) const
  {
    kers->bias_src_ker[keri](edge, perp_dirs, val, par_off, globalidx, bsrc);
  }

  __device__ void sol(const double *x_global, long par_off, const long *globalidx, double *x_local)
    const
  {
    kers->solker(x_global, par_off, globalidx, x_local);
  }
};

// Direct 3x p1 serendipity stencils to avoid nvlink indirect-call stack inflation.
#define FEM_POISSON_PERP_L2G_3X(xloc, xbc, yloc, ybc) \
  fem_poisson_perp_local_to_global_3x_ser_p1_##xloc##_##xbc##x_##yloc##_##ybc##y
#define FEM_POISSON_PERP_L2G_3X_CASES(key, xbc, ybc)                         \
  case 4 * (key) + 0:                                                        \
    FEM_POISSON_PERP_L2G_3X(inx, xbc, iny, ybc)(num_cells, idx0, globalidx); \
    return;                                                                  \
  case 4 * (key) + 1:                                                        \
    FEM_POISSON_PERP_L2G_3X(upx, xbc, iny, ybc)(num_cells, idx0, globalidx); \
    return;                                                                  \
  case 4 * (key) + 2:                                                        \
    FEM_POISSON_PERP_L2G_3X(inx, xbc, upy, ybc)(num_cells, idx0, globalidx); \
    return;                                                                  \
  case 4 * (key) + 3:                                                        \
    FEM_POISSON_PERP_L2G_3X(upx, xbc, upy, ybc)(num_cells, idx0, globalidx); \
    return;

#define FEM_POISSON_PERP_BIAS_3X_CASES(key, xbc, ybc)                   \
  case 4 * (key) + 0:                                                   \
    fem_poisson_perp_bias_line_src_3x_ser_p1_inx_iny(                   \
      edge, perp_dirs, val, par_off, globalidx, bsrc                    \
    );                                                                  \
    return;                                                             \
  case 4 * (key) + 1:                                                   \
    fem_poisson_perp_bias_line_src_3x_ser_p1_upx_##xbc##x_iny(          \
      edge, perp_dirs, val, par_off, globalidx, bsrc                    \
    );                                                                  \
    return;                                                             \
  case 4 * (key) + 2:                                                   \
    fem_poisson_perp_bias_line_src_3x_ser_p1_inx_upy_##ybc##y(          \
      edge, perp_dirs, val, par_off, globalidx, bsrc                    \
    );                                                                  \
    return;                                                             \
  case 4 * (key) + 3:                                                   \
    fem_poisson_perp_bias_line_src_3x_ser_p1_upx_##xbc##x_upy_##ybc##y( \
      edge, perp_dirs, val, par_off, globalidx, bsrc                    \
    );                                                                  \
    return;

#define FEM_POISSON_PERP_SRC_3X_ROW(xid, xtag)                      \
  case 7 * (xid) + 0:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_iny_periodicy(  \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 1:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_loy_periodicy(  \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 2:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_loy_dirichlety( \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 3:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_loy_neumanny(   \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 4:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_upy_periodicy(  \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 5:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_upy_dirichlety( \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 6:                                               \
    fem_poisson_perp_src_stencil_3x_ser_p1_##xtag##_upy_neumanny(   \
      epsilon, dx, rho, bcvals, par_off, globalidx, bsrc            \
    );                                                              \
    return;

#define FEM_POISSON_PERP_LHS_3X_ROW(xid, xtag)                      \
  case 7 * (xid) + 0:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_iny_periodicy(  \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 1:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_loy_periodicy(  \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 2:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_loy_dirichlety( \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 3:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_loy_neumanny(   \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 4:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_upy_periodicy(  \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 5:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_upy_dirichlety( \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;                                                         \
  case 7 * (xid) + 6:                                               \
    fem_poisson_perp_lhs_stencil_3x_ser_p1_##xtag##_upy_neumanny(   \
      epsilon, kSq, dx, bcvals, csr_val_idx, csr_values             \
    );                                                              \
    return;

struct fem_poisson_perp_cu_3x_ser_p1 {
  int per_key;
  int lo_state[PERP_DIM_MAX];
  int up_state[PERP_DIM_MAX];

  __device__ void l2g(int keri, const int *num_cells, const int *idx0, long *globalidx) const
  {
    switch (4 * per_key + keri) {
      FEM_POISSON_PERP_L2G_3X_CASES(0, periodic, periodic)
      FEM_POISSON_PERP_L2G_3X_CASES(1, periodic, nonperiodic)
      FEM_POISSON_PERP_L2G_3X_CASES(2, nonperiodic, periodic)
      FEM_POISSON_PERP_L2G_3X_CASES(3, nonperiodic, nonperiodic)
    }
  }

  __device__ void src(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *dx,
    const double *rho, const double *bcvals, long par_off, const long *globalidx, double *bsrc
  ) const
  {
    int sx = idx[0] == 1 ? lo_state[0] : (idx[0] == num_cells[0] ? up_state[0] : 0);
    int sy = idx[1] == 1 ? lo_state[1] : (idx[1] == num_cells[1] ? up_state[1] : 0);
    switch (7 * sx + sy) {
      FEM_POISSON_PERP_SRC_3X_ROW(0, inx_periodicx)
      FEM_POISSON_PERP_SRC_3X_ROW(1, lox_periodicx)
      FEM_POISSON_PERP_SRC_3X_ROW(2, lox_dirichletx)
      FEM_POISSON_PERP_SRC_3X_ROW(3, lox_neumannx)
      FEM_POISSON_PERP_SRC_3X_ROW(4, upx_periodicx)
      FEM_POISSON_PERP_SRC_3X_ROW(5, upx_dirichletx)
      FEM_POISSON_PERP_SRC_3X_ROW(6, upx_neumannx)
    }
  }

  __device__ void lhs(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *kSq,
    const double *dx, const double *bcvals, const long *csr_val_idx, double *csr_values
  ) const
  {
    int sx = idx[0] == 1 ? lo_state[0] : (idx[0] == num_cells[0] ? up_state[0] : 0);
    int sy = idx[1] == 1 ? lo_state[1] : (idx[1] == num_cells[1] ? up_state[1] : 0);
    switch (7 * sx + sy) {
      FEM_POISSON_PERP_LHS_3X_ROW(0, inx_periodicx)
      FEM_POISSON_PERP_LHS_3X_ROW(1, lox_periodicx)
      FEM_POISSON_PERP_LHS_3X_ROW(2, lox_dirichletx)
      FEM_POISSON_PERP_LHS_3X_ROW(3, lox_neumannx)
      FEM_POISSON_PERP_LHS_3X_ROW(4, upx_periodicx)
      FEM_POISSON_PERP_LHS_3X_ROW(5, upx_dirichletx)
      FEM_POISSON_PERP_LHS_3X_ROW(6, upx_neumannx)
    }
  }

  __device__ void bias_src(
    int keri, const int *edge, const int *perp_dirs, double val, long par_off,
    const long *globalidx, double *bsrc
  ) const
  {
    switch (4 * per_key + keri) {
      FEM_POISSON_PERP_BIAS_3X_CASES(0, periodic, periodic)
      FEM_POISSON_PERP_BIAS_3X_CASES(1, periodic, nonperiodic)
      FEM_POISSON_PERP_BIAS_3X_CASES(2, nonperiodic, periodic)
      FEM_POISSON_PERP_BIAS_3X_CASES(3, nonperiodic, nonperiodic)
    }
  }

  __device__ void sol(const double *x_global, long par_off, const long *globalidx, double *x_local)
    const
  {
    fem_poisson_perp_sol_stencil_3x_ser_p1(x_global, par_off, globalidx, x_local);
  }
};

#undef FEM_POISSON_PERP_LHS_3X_ROW
#undef FEM_POISSON_PERP_SRC_3X_ROW
#undef FEM_POISSON_PERP_BIAS_3X_CASES
#undef FEM_POISSON_PERP_L2G_3X_CASES
#undef FEM_POISSON_PERP_L2G_3X

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_perp_set_rhs_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  struct gkyl_array *epsilon, const double *dx, double *rhs_global, struct gkyl_array *rhs_local,
  const struct gkyl_range range, struct gkyl_range par_range1d, const double *bcvals,
  const STENCILS stencils, long numnodes_global
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];

  int ndim = range.ndim;
  int ndim_perp = ndim - 1;

  for (int d = 0; d < ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim - 1, idx, color)) {
      continue;
    }
#endif

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *local_d = (const double *)gkyl_array_cfetch(rhs_local, start);
    const double *epsilon_d = (const double *)gkyl_array_cfetch(epsilon, start);

    int keri = idx_to_inup_ker(ndim_perp, num_cells, idx);
    for (size_t d = 0; d < ndim; d++) {
      idx0[d] = idx[d] - 1;
    }
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    keri = idx_to_inloup_ker(ndim_perp, num_cells, idx);
    int idx1d[] = {idx[ndim - 1]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    long parProbOff = paridx * numnodes_global;
    stencils.src(
      keri, num_cells, idx, epsilon_d, dx, local_d, bcvals, parProbOff, globalidx, rhs_global
    );
  }
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_perp_bias_src_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  double *rhs_global, struct gkyl_rect_grid grid, const struct gkyl_range range,
  struct gkyl_range par_range1d, const STENCILS stencils, long numnodes_global, int num_bias_line,
  struct gkyl_poisson_bias_line *bias_lines
)
{
  const int bl_ndim_perp = 2;

  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];

  int ndim = range.ndim;
  int ndim_perp = ndim - 1;

  for (int d = 0; d < ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // Inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim - 1, idx, color)) {
      continue;
    }
#endif

    int keri = idx_to_inup_ker(ndim_perp, num_cells, idx);
    for (size_t d = 0; d < ndim; d++) {
      idx0[d] = idx[d] - 1;
    }
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Modify the RHS source to enforce biasing of the solution.
    int idx1d[] = {idx[ndim - 1]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    long parProbOff = paridx * numnodes_global;

    for (int i = 0; i < num_bias_line; i++) {
      // Index of the cell that abuts the line from below.
      struct gkyl_poisson_bias_line *bl = &bias_lines[i];
      int bl_idx_m[bl_ndim_perp];
      for (int d = 0; d < bl_ndim_perp; d++) {
        int perp_dir = bl->perp_dirs[d];
        double dx = grid.dx[perp_dir];
        bl_idx_m[d] = (bl->perp_coords[d] - 1e-3 * dx - grid.lower[perp_dir]) / dx + 1;
      }

      if ((idx[bl->perp_dirs[0]] == bl_idx_m[0] && idx[bl->perp_dirs[1]] == bl_idx_m[1]) ||
          (idx[bl->perp_dirs[0]] == bl_idx_m[0] + 1 && idx[bl->perp_dirs[1]] == bl_idx_m[1]) ||
          (idx[bl->perp_dirs[0]] == bl_idx_m[0] && idx[bl->perp_dirs[1]] == bl_idx_m[1] + 1) ||
          (idx[bl->perp_dirs[0]] == bl_idx_m[0] + 1 && idx[bl->perp_dirs[1]] == bl_idx_m[1] + 1)) {
        int edge[2] = {
          -1 + 2 * ((bl_idx_m[0] + 1) - idx[bl->perp_dirs[0]]),
          -1 + 2 * ((bl_idx_m[1] + 1) - idx[bl->perp_dirs[1]])
        };
        stencils.bias_src(keri, edge, bl->perp_dirs, bl->val, parProbOff, globalidx, rhs_global);
      }
    }
  }
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_perp_get_sol_kernel(
  struct gkyl_array *x_local, const double *x_global, struct gkyl_range range,
  struct gkyl_range par_range1d, const STENCILS stencils, long numnodes_global
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];

  int ndim = range.ndim;
  int ndim_perp = ndim - 1;

  for (int d = 0; d < ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    double *local_d = (double *)gkyl_array_cfetch(x_local, start);

    int keri = idx_to_inup_ker(ndim_perp, num_cells, idx);
    for (size_t d = 0; d < ndim; d++) {
      idx0[d] = idx[d] - 1;
    }
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    int idx1d[] = {idx[ndim - 1]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    long parProbOff = paridx * numnodes_global;
    stencils.sol(x_global, parProbOff, globalidx, local_d);
  }
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_perp_update_lhs_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  bool is_helmholtz, const double *dx, const double *bcvals, const struct gkyl_range range,
  struct gkyl_range par_range1d, const STENCILS stencils, long numnodes_global,
  struct gkyl_array *csr_val_idx, struct gkyl_array *epsilon, struct gkyl_array *kSq,
  double *csr_values
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];

  int ndim = range.ndim;
  int ndim_perp = ndim - 1;

  for (int d = 0; d < ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim - 1, idx, color)) {
      continue;
    }
#endif

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const long *csr_val_idx_c = (const long *)gkyl_array_cfetch(csr_val_idx, start);
    const double *epsilon_c = (const double *)gkyl_array_cfetch(epsilon, start);
    const double *kSq_c = is_helmholtz ? (const double *)gkyl_array_cfetch(kSq, start) :
                                         (const double *)gkyl_array_cfetch(kSq, 0);

    int keri = idx_to_inup_ker(ndim_perp, num_cells, idx);
    for (size_t d = 0; d < ndim; d++) {
      idx0[d] = idx[d] - 1;
    }
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Apply the -nabla . (epsilon*nabla_perp)-kSq stencil.
    keri = idx_to_inloup_ker(ndim_perp, num_cells, idx);
    stencils.lhs(keri, num_cells, idx, epsilon_c, kSq_c, dx, bcvals, csr_val_idx_c, csr_values);
  }
}

static void
fem_poisson_perp_set_rhs_cu_tables(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin, double *rhs_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_set_rhs_kernel<<<
      rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->epsilon->on_dev, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range, up->par_range1d,
      up->bcvals_cu, fem_poisson_perp_cu_tables{up->kernels_cu}, up->numnodes_global
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_perp_bias_src_cu_tables(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin, double *rhs_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_bias_src_kernel<<<
      rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      rhs_cu, up->grid, *up->solve_range, up->par_range1d,
      fem_poisson_perp_cu_tables{up->kernels_cu}, up->numnodes_global, up->num_bias_line,
      up->bias_lines
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_perp_get_sol_cu_tables(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *phiout, double *x_cu
)
{
  gkyl_fem_poisson_perp_get_sol_kernel<<<
    phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
    phiout->on_dev, x_cu, *up->solve_range, up->par_range1d,
    fem_poisson_perp_cu_tables{up->kernels_cu}, up->numnodes_global
  );
}

static void
fem_poisson_perp_update_lhs_cu_tables(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *epsilon, struct gkyl_array *kSq_on_dev,
  double *csr_val_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_update_lhs_kernel<<<
      epsilon->nblocks, epsilon->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->ishelmholtz, up->dx_cu, up->bcvals_cu, *up->solve_range, up->par_range1d,
      fem_poisson_perp_cu_tables{up->kernels_cu}, up->numnodes_global, up->csr_val_idx->on_dev,
      epsilon->on_dev, kSq_on_dev, csr_val_cu
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static fem_poisson_perp_cu_3x_ser_p1
fem_poisson_perp_make_3x_ser_p1(const struct gkyl_fem_poisson_perp *up)
{
  int per_key = 2 * (!up->isdirperiodic[0]) + (!up->isdirperiodic[1]);
  return fem_poisson_perp_cu_3x_ser_p1{
    per_key, {up->lo_state_cu[0], up->lo_state_cu[1]}, {up->up_state_cu[0], up->up_state_cu[1]}
  };
}

static void
fem_poisson_perp_set_rhs_cu_3x_ser_p1(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin, double *rhs_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_set_rhs_kernel<<<
      rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->epsilon->on_dev, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range, up->par_range1d,
      up->bcvals_cu, fem_poisson_perp_make_3x_ser_p1(up), up->numnodes_global
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_perp_bias_src_cu_3x_ser_p1(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin, double *rhs_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_bias_src_kernel<<<
      rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      rhs_cu, up->grid, *up->solve_range, up->par_range1d, fem_poisson_perp_make_3x_ser_p1(up),
      up->numnodes_global, up->num_bias_line, up->bias_lines
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_perp_get_sol_cu_3x_ser_p1(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *phiout, double *x_cu
)
{
  gkyl_fem_poisson_perp_get_sol_kernel<<<
    phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
    phiout->on_dev, x_cu, *up->solve_range, up->par_range1d, fem_poisson_perp_make_3x_ser_p1(up),
    up->numnodes_global
  );
}

static void
fem_poisson_perp_update_lhs_cu_3x_ser_p1(
  struct gkyl_fem_poisson_perp *up, struct gkyl_array *epsilon, struct gkyl_array *kSq_on_dev,
  double *csr_val_cu
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->ndim_perp); color++) {
#endif
    gkyl_fem_poisson_perp_update_lhs_kernel<<<
      epsilon->nblocks, epsilon->nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->ishelmholtz, up->dx_cu, up->bcvals_cu, *up->solve_range, up->par_range1d,
      fem_poisson_perp_make_3x_ser_p1(up), up->numnodes_global, up->csr_val_idx->on_dev,
      epsilon->on_dev, kSq_on_dev, csr_val_cu
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static int
fem_poisson_perp_bc_side_state(enum gkyl_poisson_bc_type type, bool is_upper)
{
  int off = is_upper ? 3 : 0;
  switch (type) {
    case GKYL_POISSON_PERIODIC:
      return off + 1;
    case GKYL_POISSON_DIRICHLET:
      return off + 2;
    case GKYL_POISSON_NEUMANN:
      return off + 3;
    default:
      return 0;
  }
}

void
fem_poisson_perp_choose_kernels_cu(struct gkyl_fem_poisson_perp *up)
{
  const struct gkyl_basis *basis = &up->basis;
  const struct gkyl_poisson_bc *bcs = &up->bcs;
  struct gkyl_fem_poisson_perp_kernels *kers = up->kernels_cu;
  int poly_order = basis->poly_order;
  int ndim = basis->ndim;
  int ndim_perp = ndim - 1;

  int bckey[GKYL_MAX_CDIM] = {-1, -1, -1};
  for (int d = 0; d < ndim_perp; d++) {
    bckey[d] = up->isdirperiodic[d] ? 0 : 1;
  }
  int *bckey_d = (int *)gkyl_cu_malloc(GKYL_MAX_CDIM * sizeof(int));
  gkyl_cu_memcpy(bckey_d, bckey, GKYL_MAX_CDIM * sizeof(int), GKYL_CU_MEMCPY_H2D);

  fem_poisson_perp_set_cu_l2gker_ptrs<<<1, 1>>>(kers, ndim, basis->b_type, poly_order, bckey_d);

  // Biasing kernels (set this before redefining bckey_d below).
  fem_poisson_perp_set_cu_biasker_ptrs<<<1, 1>>>(kers, ndim, basis->b_type, poly_order, bckey_d);

  for (int d = 0; d < ndim_perp; d++) {
    if (bcs->lo_type[d] == GKYL_POISSON_PERIODIC && bcs->up_type[d] == GKYL_POISSON_PERIODIC) {
      bckey[d] = 0;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET) {
      bckey[d] = 1;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET &&
               bcs->up_type[d] == GKYL_POISSON_NEUMANN) {
      bckey[d] = 2;
    } else if (bcs->lo_type[d] == GKYL_POISSON_NEUMANN &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET) {
      bckey[d] = 3;
    } else {
      assert(false);
    }
  };
  gkyl_cu_memcpy(bckey_d, bckey, GKYL_MAX_CDIM * sizeof(int), GKYL_CU_MEMCPY_H2D);

  fem_poisson_perp_set_cu_ker_ptrs<<<1, 1>>>(kers, basis->b_type, ndim, poly_order, bckey_d);

  gkyl_cu_free(bckey_d);

  bool direct_3x_p1 = ndim == 3 && poly_order == 1 && basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  for (int d = 0; d < PERP_DIM_MAX; d++) {
    up->lo_state_cu[d] = d < ndim_perp ? fem_poisson_perp_bc_side_state(bcs->lo_type[d], false) : 0;
    up->up_state_cu[d] = d < ndim_perp ? fem_poisson_perp_bc_side_state(bcs->up_type[d], true) : 0;
    if (d < ndim_perp && (up->lo_state_cu[d] == 0 || up->up_state_cu[d] == 0)) {
      direct_3x_p1 = false;
    }
  }
  if (direct_3x_p1) {
    up->set_rhs_cu = fem_poisson_perp_set_rhs_cu_3x_ser_p1;
    up->bias_src_cu = fem_poisson_perp_bias_src_cu_3x_ser_p1;
    up->get_sol_cu = fem_poisson_perp_get_sol_cu_3x_ser_p1;
    up->update_lhs_cu = fem_poisson_perp_update_lhs_cu_3x_ser_p1;
  } else {
    up->set_rhs_cu = fem_poisson_perp_set_rhs_cu_tables;
    up->bias_src_cu = fem_poisson_perp_bias_src_cu_tables;
    up->get_sol_cu = fem_poisson_perp_get_sol_cu_tables;
    up->update_lhs_cu = fem_poisson_perp_update_lhs_cu_tables;
  }
}

void
gkyl_fem_poisson_perp_set_rhs_cu(gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin)
{
  gkyl_culinsolver_clear_rhs(up->prob_cu, 0);
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);

  up->set_rhs_cu(up, rhsin, rhs_cu);

  // Set the corresponding entries to the biasing potential.
  up->bias_line_src(up, rhsin);
}

void
gkyl_fem_poisson_perp_bias_src_enabled_cu(gkyl_fem_poisson_perp *up, struct gkyl_array *rhsin)
{
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  up->bias_src_cu(up, rhsin, rhs_cu);
}

void
gkyl_fem_poisson_perp_solve_cu(struct gkyl_fem_poisson_perp *up, struct gkyl_array *phiout)
{
  gkyl_culinsolver_solve(up->prob_cu);
  double *x_cu = gkyl_culinsolver_get_sol_ptr(up->prob_cu, 0);

  up->get_sol_cu(up, phiout, x_cu);
}

void
gkyl_fem_poisson_perp_update_lhs_cu(
  gkyl_fem_poisson_perp *up, struct gkyl_array *epsilon, struct gkyl_array *kSq
)
{
  gkyl_culinsolver_clear_csr_values(up->prob_cu, 0);
  double *csr_val_cu = gkyl_culinsolver_get_csr_values_ptr(up->prob_cu, 0);

  struct gkyl_array *kSq_on_dev;
  if (up->ishelmholtz) {
    kSq_on_dev = kSq->on_dev;
  } else {
    kSq_on_dev = up->kSq_null->on_dev;
  }

  up->update_lhs_cu(up, epsilon, kSq_on_dev, csr_val_cu);

  gkyl_culinsolver_amat_update(up->prob_cu, csr_val_cu);
}
