/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_fem_assembly_priv.h>
#endif
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fem_poisson.h>
#include <gkyl_fem_poisson_priv.h>
}

// CUDA kernel to set device pointers to l2g kernel function.
// Doing function pointer stuff in here avoids troublesome
// cudaMemcpyFromSymbol.
__global__ static void
fem_poisson_set_cu_l2gker_ptrs(
  struct gkyl_fem_poisson_kernels *kers, enum gkyl_basis_type b_type, int dim, int poly_order,
  const int *bckey
)
{
  // Set l2g kernels.
  const local2global_kern_bcx_list_1x *local2global_1x_kernels;
  const local2global_kern_bcx_list_2x *local2global_2x_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      local2global_1x_kernels = ser_loc2glob_list_1x;
      local2global_2x_kernels = ser_loc2glob_list_2x;
      break;
    default:
      assert(false);
      break;
  }

  for (int k = 0; k < (int)(pow(2, dim) + 0.5); k++) {
    if (dim == 1) {
      kers->l2g[k] = CK1(local2global_1x_kernels, poly_order, k, bckey[0]);
    } else if (dim == 2) {
      kers->l2g[k] = CK2(local2global_2x_kernels, poly_order, k, bckey[0], bckey[1]);
      //    } else if (dim == 3) {
      //      kers->l2g[k] = CK3(ser_loc2glob_list_3x, poly_order, k, bckey[0], bckey[1], bckey[2]);
    }
  }
}

// CUDA kernel to set device pointers to RHS src and solution kernels.
__global__ static void
fem_poisson_set_cu_ker_ptrs(
  struct gkyl_fem_poisson_kernels *kers, enum gkyl_basis_type b_type, int dim, int poly_order,
  const int *bckey, bool isvareps
)
{
  // Set RHS stencil kernels.
  const srcstencil_kern_bcx_list_1x *srcstencil_1x_kernels;
  const srcstencil_kern_bcx_list_2x *srcstencil_2x_kernels;

  if (isvareps) {
    switch (b_type) {
      case GKYL_BASIS_MODAL_SERENDIPITY:
        srcstencil_1x_kernels = ser_srcstencil_vareps_list_1x;
        srcstencil_2x_kernels = ser_srcstencil_vareps_list_2x;
        break;
        //      case GKYL_BASIS_MODAL_TENSOR:
        //        break;
      default:
        assert(false);
    }
  } else {
    switch (b_type) {
      case GKYL_BASIS_MODAL_SERENDIPITY:
        srcstencil_1x_kernels = ser_srcstencil_consteps_list_1x;
        srcstencil_2x_kernels = ser_srcstencil_consteps_list_2x;
        break;
        //      case GKYL_BASIS_MODAL_TENSOR:
        //        break;
      default:
        assert(false);
    }
  }

  for (int k = 0; k < (int)(pow(3, dim) + 0.5); k++) {
    if (dim == 1) {
      kers->srcker[k] = CK1(srcstencil_1x_kernels, poly_order, k, bckey[0]);
    } else if (dim == 2) {
      kers->srcker[k] = CK2(srcstencil_2x_kernels, poly_order, k, bckey[0], bckey[1]);
      //  } else if (dim == 3) {
      //    kers->srcker[k] = CK3(srcstencil_3x_kernels, poly_order, k, bckey[0], bckey[1], bckey[2]);
    }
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

  kers->solker = solstencil_kernels[dim].kernels[poly_order];
}

// CUDA kernel to set device pointers to biasing kernel functions.
// Doing function pointer stuff in here avoids troublesome
// cudaMemcpyFromSymbol.
__global__ static void
fem_poisson_set_cu_biasker_ptrs(
  struct gkyl_fem_poisson_kernels *kers, enum gkyl_basis_type b_type, int dim, int poly_order,
  const int *bckey
)
{
  // Set l2g kernels.
  const bias_src_kern_bcx_list_1x *bias_plane_1x_kernels;
  const bias_src_kern_bcx_list_2x *bias_plane_2x_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      bias_plane_1x_kernels = ser_bias_src_list_1x;
      bias_plane_2x_kernels = ser_bias_src_list_2x;
      break;
    default:
      assert(false);
      break;
  }

  for (int k = 0; k < (int)(pow(2, dim) + 0.5); k++) {
    if (dim == 1) {
      kers->bias_src_ker[k] = CK1(bias_plane_1x_kernels, poly_order, k, bckey[0]);
    } else if (dim == 2) {
      kers->bias_src_ker[k] = CK2(bias_plane_2x_kernels, poly_order, k, bckey[0], bckey[1]);
      //    } else if (dim == 3) {
      //      kers->bias_src_ker[k] = CK3(bias_plane_3x_kernels, poly_order, k, bckey[0], bckey[1], bckey[2]);
    }
  }
}

// Generic table-based stencil dispatch (any dimensionality and polynomial order).
struct fem_poisson_cu_tables {
  const struct gkyl_fem_poisson_kernels *kers;

  __device__ void l2g(int keri, const int *num_cells, const int *idx0, long *globalidx) const
  {
    kers->l2g[keri](num_cells, idx0, globalidx);
  }

  __device__ void src(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *dx,
    const double *rho, const double *bcvals, const double *phibc, const long *globalidx,
    double *bsrc
  ) const
  {
    kers->srcker[keri](epsilon, dx, rho, bcvals, phibc, globalidx, bsrc);
  }

  __device__ void bias_src(
    int keri, int edge, int dir, double val, const long *globalidx, double *bsrc
  ) const
  {
    kers->bias_src_ker[keri](edge, dir, val, globalidx, bsrc);
  }

  __device__ void sol(const double *x_global, const long *globalidx, double *x_local) const
  {
    kers->solker(x_global, globalidx, x_local);
  }
};

// Direct 2x p1 serendipity stencil dispatch (used by FLR deflated_fem_poisson).
// Eliminates indirect-call stack inflation across address-taken device functions.
#define FEM_POISSON_L2G_2X(xloc, xbc, yloc, ybc) \
  fem_poisson_local_to_global_2x_ser_p1_##xloc##_##xbc##x_##yloc##_##ybc##y
#define FEM_POISSON_L2G_2X_CASES(key, xbc, ybc)                         \
  case 4 * (key) + 0:                                                   \
    FEM_POISSON_L2G_2X(inx, xbc, iny, ybc)(num_cells, idx0, globalidx); \
    return;                                                             \
  case 4 * (key) + 1:                                                   \
    FEM_POISSON_L2G_2X(upx, xbc, iny, ybc)(num_cells, idx0, globalidx); \
    return;                                                             \
  case 4 * (key) + 2:                                                   \
    FEM_POISSON_L2G_2X(inx, xbc, upy, ybc)(num_cells, idx0, globalidx); \
    return;                                                             \
  case 4 * (key) + 3:                                                   \
    FEM_POISSON_L2G_2X(upx, xbc, upy, ybc)(num_cells, idx0, globalidx); \
    return;

#define FEM_POISSON_BIAS_2X_CASES(key, xbc, ybc)                                            \
  case 4 * (key) + 0:                                                                       \
    fem_poisson_bias_plane_src_2x_ser_p1_inx_iny(edge, dir, val, globalidx, bsrc);          \
    return;                                                                                 \
  case 4 * (key) + 1:                                                                       \
    fem_poisson_bias_plane_src_2x_ser_p1_upx_##xbc##x_iny(edge, dir, val, globalidx, bsrc); \
    return;                                                                                 \
  case 4 * (key) + 2:                                                                       \
    fem_poisson_bias_plane_src_2x_ser_p1_inx_upy_##ybc##y(edge, dir, val, globalidx, bsrc); \
    return;                                                                                 \
  case 4 * (key) + 3:                                                                       \
    fem_poisson_bias_plane_src_2x_ser_p1_upx_##xbc##x_upy_##ybc##y(                         \
      edge, dir, val, globalidx, bsrc                                                       \
    );                                                                                      \
    return;

#define FEM_POISSON_SRC_2X_ROW(epskind, xid, xtag)                            \
  case 11 * (xid) + 0:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_iny_periodicy(     \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 1:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_loy_periodicy(     \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 2:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_loy_dirichlety(    \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 3:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_loy_neumanny(      \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 4:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_loy_robiny(        \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 5:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_loy_dirichletvary( \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 6:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_upy_periodicy(     \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 7:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_upy_dirichlety(    \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 8:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_upy_neumanny(      \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 9:                                                        \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_upy_robiny(        \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;                                                                   \
  case 11 * (xid) + 10:                                                       \
    fem_poisson_src_stencil_##epskind##_2x_ser_p1_##xtag##_upy_dirichletvary( \
      epsilon, dx, rho, bcvals, phibc, globalidx, bsrc                        \
    );                                                                        \
    return;

#define FEM_POISSON_SRC_2X_ALL(epskind)                 \
  FEM_POISSON_SRC_2X_ROW(epskind, 0, inx_periodicx)     \
  FEM_POISSON_SRC_2X_ROW(epskind, 1, lox_periodicx)     \
  FEM_POISSON_SRC_2X_ROW(epskind, 2, lox_dirichletx)    \
  FEM_POISSON_SRC_2X_ROW(epskind, 3, lox_neumannx)      \
  FEM_POISSON_SRC_2X_ROW(epskind, 4, lox_robinx)        \
  FEM_POISSON_SRC_2X_ROW(epskind, 5, lox_dirichletvarx) \
  FEM_POISSON_SRC_2X_ROW(epskind, 6, upx_periodicx)     \
  FEM_POISSON_SRC_2X_ROW(epskind, 7, upx_dirichletx)    \
  FEM_POISSON_SRC_2X_ROW(epskind, 8, upx_neumannx)      \
  FEM_POISSON_SRC_2X_ROW(epskind, 9, upx_robinx)        \
  FEM_POISSON_SRC_2X_ROW(epskind, 10, upx_dirichletvarx)

template <bool VAREPS> struct fem_poisson_cu_2x_ser_p1 {
  int per_key; // 2*(nonperiodic_x) + (nonperiodic_y)
  int lo_state[2];
  int up_state[2];

  __device__ void l2g(int keri, const int *num_cells, const int *idx0, long *globalidx) const
  {
    switch (4 * per_key + keri) {
      FEM_POISSON_L2G_2X_CASES(0, periodic, periodic)
      FEM_POISSON_L2G_2X_CASES(1, periodic, nonperiodic)
      FEM_POISSON_L2G_2X_CASES(2, nonperiodic, periodic)
      FEM_POISSON_L2G_2X_CASES(3, nonperiodic, nonperiodic)
    }
  }

  __device__ void src(
    int keri, const int *num_cells, const int *idx, const double *epsilon, const double *dx,
    const double *rho, const double *bcvals, const double *phibc, const long *globalidx,
    double *bsrc
  ) const
  {
    (void)num_cells;
    (void)idx;
    static constexpr int x_loc_tbl[9] = {0, 1, 2, 0, 0, 1, 1, 2, 2};
    static constexpr int y_loc_tbl[9] = {0, 0, 0, 1, 2, 1, 2, 1, 2};
    int lx = x_loc_tbl[keri];
    int ly = y_loc_tbl[keri];
    int sx = (lx == 1) ? lo_state[0] : ((lx == 2) ? up_state[0] : 0);
    int sy = (ly == 1) ? lo_state[1] : ((ly == 2) ? up_state[1] : 0);
    if (VAREPS) {
      switch (11 * sx + sy) {
        FEM_POISSON_SRC_2X_ALL(vareps)
      }
    } else {
      switch (11 * sx + sy) {
        FEM_POISSON_SRC_2X_ALL(consteps)
      }
    }
  }

  __device__ void bias_src(
    int keri, int edge, int dir, double val, const long *globalidx, double *bsrc
  ) const
  {
    switch (4 * per_key + keri) {
      FEM_POISSON_BIAS_2X_CASES(0, periodic, periodic)
      FEM_POISSON_BIAS_2X_CASES(1, periodic, nonperiodic)
      FEM_POISSON_BIAS_2X_CASES(2, nonperiodic, periodic)
      FEM_POISSON_BIAS_2X_CASES(3, nonperiodic, nonperiodic)
    }
  }

  __device__ void sol(const double *x_global, const long *globalidx, double *x_local) const
  {
    fem_poisson_sol_stencil_2x_ser_p1(x_global, globalidx, x_local);
  }
};

#undef FEM_POISSON_SRC_2X_ALL
#undef FEM_POISSON_SRC_2X_ROW
#undef FEM_POISSON_BIAS_2X_CASES
#undef FEM_POISSON_L2G_2X_CASES
#undef FEM_POISSON_L2G_2X

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_set_rhs_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  struct gkyl_array *epsilon, bool isvareps, const double *dx, double *rhs_global,
  struct gkyl_array *rhs_local, struct gkyl_range range, const double *bcvals,
  const struct gkyl_array *phibc, const STENCILS stencils
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int idx1[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={lower[0],lower[1],...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim, idx, color)) {
      continue;
    }
#endif

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    const double *local_d = (const double *)gkyl_array_cfetch(rhs_local, start);
    const double *epsilon_d = isvareps ? (const double *)gkyl_array_cfetch(epsilon, start) :
                                         (const double *)gkyl_array_cfetch(epsilon, 0);
    const double *phibc_d = phibc ? (const double *)gkyl_array_cfetch(phibc, start) : NULL;

    for (size_t d = 0; d < range.ndim; d++) {
      idx0[d] = idx[d] - range.lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(range.ndim, num_cells, idx1);
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    keri = idx_to_inloup_ker(range.ndim, num_cells, idx1);
    stencils.src(
      keri, num_cells, idx1, epsilon_d, dx, local_d, bcvals, phibc_d, globalidx, rhs_global
    );
  }
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_get_sol_kernel(
  struct gkyl_array *x_local, const double *x_global, struct gkyl_range range,
  const STENCILS stencils
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int idx1[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={lower[0],lower[1],...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long start = gkyl_range_idx(&range, idx);

    double *local_d = (double *)gkyl_array_cfetch(x_local, start);

    for (size_t d = 0; d < range.ndim; d++) {
      idx0[d] = idx[d] - range.lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(range.ndim, num_cells, idx1);
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    stencils.sol(x_global, globalidx, local_d);
  }
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_bias_src_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  double *rhs_global, struct gkyl_rect_grid grid, struct gkyl_range range, const STENCILS stencils,
  int num_bias_plane, struct gkyl_poisson_bias_plane *bias_planes
)
{
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int idx1[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={lower[0],lower[1],...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim, idx, color)) {
      continue;
    }
#endif

    for (size_t d = 0; d < range.ndim; d++) {
      idx0[d] = idx[d] - range.lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(range.ndim, num_cells, idx1);
    stencils.l2g(keri, num_cells, idx0, globalidx);

    // Modify the RHS source to enforce biasing of the solution.
    for (int i = 0; i < num_bias_plane; i++) {
      // Index of the cell that abuts the plane from below.
      struct gkyl_poisson_bias_plane *bp = &bias_planes[i];
      double dx = grid.dx[bp->dir];
      int bp_idx_m = (bp->loc - 1e-3 * dx - grid.lower[bp->dir]) / dx + 1;

      if (idx[bp->dir] == bp_idx_m || idx[bp->dir] == bp_idx_m + 1) {
        stencils.bias_src(
          keri, -1 + 2 * ((bp_idx_m + 1) - idx[bp->dir]), bp->dir, bp->val, globalidx, rhs_global
        );
      }
    }
  }
}

struct fem_poisson_cu_bc_info {
  int poly_order;
  int num_basis;
  bool isdirperiodic[GKYL_MAX_CDIM];
  enum gkyl_poisson_bc_type bc_lo[GKYL_MAX_CDIM];
  enum gkyl_poisson_bc_type bc_up[GKYL_MAX_CDIM];
};

static struct fem_poisson_cu_bc_info
fem_poisson_make_bc_info(const struct gkyl_fem_poisson *up)
{
  struct fem_poisson_cu_bc_info info;
  info.poly_order = up->poly_order;
  info.num_basis = up->num_basis;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    info.isdirperiodic[d] = up->isdirperiodic[d];
    info.bc_lo[d] = up->bc_lo[d];
    info.bc_up[d] = up->bc_up[d];
  }
  return info;
}

template <class STENCILS>
__global__ static void
gkyl_fem_poisson_set_rhs_singleton_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  struct gkyl_array *epsilon, bool isvareps, const double *dx, double *rhs_global,
  struct gkyl_array *rhs_local, struct gkyl_range range, const double *bcvals,
  const struct gkyl_array *phibc, const STENCILS stencils, struct fem_poisson_cu_bc_info bc_info
)
{
  // Per-thread shared-memory buffer (64 threads * 16 doubles = 8 KiB) so
  // canonical srcker kernels can safely execute atomicAdd/atomicExch into
  // disjoint per-thread buffers before writing to rhs_global.
  __shared__ double s_bsrc[64 * 16];
  double *b_in = s_bsrc + threadIdx.x * 16;
  double *b_f = b_in + 8;

  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int idx1[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[32];
  long loc_idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const int nb = bc_info.num_basis;
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim, idx, color)) {
      continue;
    }
#endif
    long start = gkyl_range_idx(&range, idx);

    const double *local_d = (const double *)gkyl_array_cfetch(rhs_local, start);
    const double *epsilon_d = isvareps ? (const double *)gkyl_array_cfetch(epsilon, start) :
                                         (const double *)gkyl_array_cfetch(epsilon, 0);
    const double *phibc_d = phibc ? (const double *)gkyl_array_cfetch(phibc, start) : NULL;

    for (size_t d = 0; d < range.ndim; d++) {
      idx0[d] = idx[d] - range.lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri_l2g = idx_to_inup_ker(range.ndim, num_cells, idx1);
    stencils.l2g(keri_l2g, num_cells, idx0, globalidx);

    double b_tot[8];
    bool pinned[8];
    for (int i = 0; i < nb; ++i) {
      b_in[i] = 0.0;
      pinned[i] = false;
    }
    stencils.src(0, num_cells, idx1, epsilon_d, dx, local_d, bcvals, phibc_d, loc_idx, b_in);
    for (int i = 0; i < nb; ++i) {
      b_tot[i] = b_in[i];
    }

    // Pass 1: additive Neumann/Robin face deltas.
    for (int d = 0; d < range.ndim; ++d) {
      if (bc_info.isdirperiodic[d]) {
        continue;
      }
      for (int side = 0; side < 2; ++side) {
        bool active = (side == 0) ? (idx1[d] == 1) : (idx1[d] == num_cells[d]);
        if (!active) {
          continue;
        }
        enum gkyl_poisson_bc_type bc = (side == 0) ? bc_info.bc_lo[d] : bc_info.bc_up[d];
        if (!fem_poisson_bc_is_dirichlet(bc)) {
          for (int i = 0; i < nb; ++i) {
            b_f[i] = 0.0;
          }
          int kf = fem_poisson_single_face_keri(d, side);
          stencils.src(kf, num_cells, idx1, epsilon_d, dx, local_d, bcvals, phibc_d, loc_idx, b_f);
          for (int i = 0; i < nb; ++i) {
            b_tot[i] += (b_f[i] - b_in[i]);
          }
        }
      }
    }

    // Pass 2: Dirichlet / Dirichlet-varying overwrites in stock precedence.
    for (int d = 0; d < range.ndim; ++d) {
      if (bc_info.isdirperiodic[d]) {
        continue;
      }
      for (int side = 0; side < 2; ++side) {
        bool active = (side == 0) ? (idx1[d] == 1) : (idx1[d] == num_cells[d]);
        if (!active) {
          continue;
        }
        enum gkyl_poisson_bc_type bc = (side == 0) ? bc_info.bc_lo[d] : bc_info.bc_up[d];
        if (fem_poisson_bc_is_dirichlet(bc)) {
          for (int i = 0; i < nb; ++i) {
            b_f[i] = 0.0;
          }
          int kf = fem_poisson_single_face_keri(d, side);
          stencils.src(kf, num_cells, idx1, epsilon_d, dx, local_d, bcvals, phibc_d, loc_idx, b_f);
          for (int i = 0; i < nb; ++i) {
            if (fem_poisson_node_on_face(range.ndim, bc_info.poly_order, i, d, side)) {
              b_tot[i] = b_f[i];
              pinned[i] = true;
            }
          }
        }
      }
    }

    for (int i = 0; i < nb; ++i) {
      if (pinned[i]) {
        atomicExch(
          (unsigned long long int *)&rhs_global[globalidx[i]], __double_as_longlong(b_tot[i])
        );
      } else {
        atomicAdd(&rhs_global[globalidx[i]], b_tot[i]);
      }
    }
  }
}

static void
fem_poisson_set_rhs_cu_tables(
  struct gkyl_fem_poisson *up, struct gkyl_array *rhsin, const struct gkyl_array *phibc_cu,
  double *rhs_cu
)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  if (up->has_singleton_nonper) {
    int nblocks_s = gkyl_cu_nblocks_capped(up->solve_range->volume, 64, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
         color++) {
#endif
      gkyl_fem_poisson_set_rhs_singleton_kernel<<<nblocks_s, 64, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
        color,
#endif
        up->epsilon->on_dev, up->isvareps, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range,
        up->bcvals_cu, phibc_cu, fem_poisson_cu_tables{up->kernels_cu}, fem_poisson_make_bc_info(up)
      );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    }
#endif
    return;
  }
  int nthreads = (rhsin->nthreads > 0 && rhsin->nthreads <= 1024) ? rhsin->nthreads :
                                                                    GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
       color++) {
#endif
    gkyl_fem_poisson_set_rhs_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->epsilon->on_dev, up->isvareps, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range,
      up->bcvals_cu, phibc_cu, fem_poisson_cu_tables{up->kernels_cu}
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_bias_src_cu_tables(struct gkyl_fem_poisson *up, struct gkyl_array *rhsin, double *rhs_cu)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  int nthreads = (rhsin->nthreads > 0 && rhsin->nthreads <= 1024) ? rhsin->nthreads :
                                                                    GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
       color++) {
#endif
    gkyl_fem_poisson_bias_src_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      rhs_cu, up->grid, *up->solve_range, fem_poisson_cu_tables{up->kernels_cu}, up->num_bias_plane,
      up->bias_planes
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_get_sol_cu_tables(struct gkyl_fem_poisson *up, struct gkyl_array *phiout, double *x_cu)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  // Direct non-RDC fast path when the basis is supported.
  if (gkyl_fem_poisson_get_sol_fast_cu(up, phiout, x_cu)) {
    return;
  }
  int nthreads = (phiout->nthreads > 0 && phiout->nthreads <= 1024) ? phiout->nthreads :
                                                                      GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
  gkyl_fem_poisson_get_sol_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    phiout->on_dev, x_cu, *up->solve_range, fem_poisson_cu_tables{up->kernels_cu}
  );
}

template <bool VAREPS>
static fem_poisson_cu_2x_ser_p1<VAREPS>
fem_poisson_make_2x_ser_p1(const struct gkyl_fem_poisson *up)
{
  int per_key = 2 * (!up->isdirperiodic[0]) + (!up->isdirperiodic[1]);
  return fem_poisson_cu_2x_ser_p1<VAREPS>{
    per_key, {up->lo_state_cu[0], up->lo_state_cu[1]}, {up->up_state_cu[0], up->up_state_cu[1]}
  };
}

template <bool VAREPS>
static void
fem_poisson_set_rhs_cu_2x_ser_p1(
  struct gkyl_fem_poisson *up, struct gkyl_array *rhsin, const struct gkyl_array *phibc_cu,
  double *rhs_cu
)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  if (up->has_singleton_nonper) {
    int nblocks_s = gkyl_cu_nblocks_capped(up->solve_range->volume, 64, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
         color++) {
#endif
      gkyl_fem_poisson_set_rhs_singleton_kernel<<<nblocks_s, 64, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
        color,
#endif
        up->epsilon->on_dev, up->isvareps, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range,
        up->bcvals_cu, phibc_cu, fem_poisson_make_2x_ser_p1<VAREPS>(up),
        fem_poisson_make_bc_info(up)
      );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    }
#endif
    return;
  }
  int nthreads = (rhsin->nthreads > 0 && rhsin->nthreads <= 1024) ? rhsin->nthreads :
                                                                    GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
       color++) {
#endif
    gkyl_fem_poisson_set_rhs_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->epsilon->on_dev, up->isvareps, up->dx_cu, rhs_cu, rhsin->on_dev, *up->solve_range,
      up->bcvals_cu, phibc_cu, fem_poisson_make_2x_ser_p1<VAREPS>(up)
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_bias_src_cu_2x_ser_p1(
  struct gkyl_fem_poisson *up, struct gkyl_array *rhsin, double *rhs_cu
)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  int nthreads = (rhsin->nthreads > 0 && rhsin->nthreads <= 1024) ? rhsin->nthreads :
                                                                    GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  for (int color = 0; color < fem_assembly_num_colors(up->solve_range, up->solve_range->ndim);
       color++) {
#endif
    gkyl_fem_poisson_bias_src_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      rhs_cu, up->grid, *up->solve_range, fem_poisson_make_2x_ser_p1<false>(up), up->num_bias_plane,
      up->bias_planes
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_poisson_get_sol_cu_2x_ser_p1(
  struct gkyl_fem_poisson *up, struct gkyl_array *phiout, double *x_cu
)
{
  if (up->solve_range->volume <= 0) {
    return;
  }
  if (gkyl_fem_poisson_get_sol_fast_cu(up, phiout, x_cu)) {
    return;
  }
  int nthreads = (phiout->nthreads > 0 && phiout->nthreads <= 1024) ? phiout->nthreads :
                                                                      GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
  gkyl_fem_poisson_get_sol_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    phiout->on_dev, x_cu, *up->solve_range, fem_poisson_make_2x_ser_p1<false>(up)
  );
}

static int
fem_poisson_bc_side_state(enum gkyl_poisson_bc_type type, bool is_upper)
{
  int off = is_upper ? 5 : 0;
  switch (type) {
    case GKYL_POISSON_PERIODIC:
      return off + 1;
    case GKYL_POISSON_DIRICHLET:
      return off + 2;
    case GKYL_POISSON_NEUMANN:
      return off + 3;
    case GKYL_POISSON_ROBIN:
      return off + 4;
    case GKYL_POISSON_DIRICHLET_VARYING:
      return off + 5;
    default:
      return 0;
  }
}

void
fem_poisson_choose_kernels_cu(struct gkyl_fem_poisson *up, const struct gkyl_poisson_bc *bcs)
{
  const struct gkyl_basis *basis = &up->basis;
  struct gkyl_fem_poisson_kernels *kers = up->kernels_cu;
  int dim = basis->ndim;
  int poly_order = basis->poly_order;

  int bckey[GKYL_MAX_CDIM] = {-1};
  for (int d = 0; d < basis->ndim; d++) {
    bckey[d] = up->isdirperiodic[d] ? 0 : 1;
  }
  int *bckey_d = (int *)gkyl_cu_malloc(sizeof(int[GKYL_MAX_CDIM]));
  gkyl_cu_memcpy(bckey_d, bckey, sizeof(int[GKYL_MAX_CDIM]), GKYL_CU_MEMCPY_H2D);

  fem_poisson_set_cu_l2gker_ptrs<<<1, 1>>>(kers, basis->b_type, dim, poly_order, bckey_d);

  // Biasing kernels (set this before redefining bckey_d below).
  fem_poisson_set_cu_biasker_ptrs<<<1, 1>>>(kers, basis->b_type, dim, poly_order, bckey_d);

  for (int d = 0; d < basis->ndim; d++) {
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
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET && bcs->up_type[d] == GKYL_POISSON_ROBIN) {
      bckey[d] = 4;
    } else if (bcs->lo_type[d] == GKYL_POISSON_ROBIN && bcs->up_type[d] == GKYL_POISSON_DIRICHLET) {
      bckey[d] = 5;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET_VARYING) {
      bckey[d] = 6;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET_VARYING &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET) {
      bckey[d] = 7;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET_VARYING &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET_VARYING) {
      bckey[d] = 8;
    } else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET_VARYING &&
               bcs->up_type[d] == GKYL_POISSON_NEUMANN) {
      bckey[d] = 9;
    } else if (bcs->lo_type[d] == GKYL_POISSON_NEUMANN &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET_VARYING) {
      bckey[d] = 10;
    }
    // MF 2024/10/01: kernels for these two are not yet plugged into the big lists above.
    else if (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET_VARYING &&
             bcs->up_type[d] == GKYL_POISSON_ROBIN) {
      bckey[d] = 11;
    } else if (bcs->lo_type[d] == GKYL_POISSON_ROBIN &&
               bcs->up_type[d] == GKYL_POISSON_DIRICHLET_VARYING) {
      bckey[d] = 12;
    } else {
      assert(false);
    }
  };
  gkyl_cu_memcpy(bckey_d, bckey, sizeof(int[GKYL_MAX_CDIM]), GKYL_CU_MEMCPY_H2D);

  fem_poisson_set_cu_ker_ptrs<<<1, 1>>>(kers, basis->b_type, dim, poly_order, bckey_d, up->isvareps);

  gkyl_cu_free(bckey_d);

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  bool direct_2x_p1 = false;
#else
  bool direct_2x_p1 = dim == 2 && poly_order == 1 && basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY;
#endif
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    up->lo_state_cu[d] = d < dim ? fem_poisson_bc_side_state(bcs->lo_type[d], false) : 0;
    up->up_state_cu[d] = d < dim ? fem_poisson_bc_side_state(bcs->up_type[d], true) : 0;
    if (d < dim && (up->lo_state_cu[d] == 0 || up->up_state_cu[d] == 0)) {
      direct_2x_p1 = false;
    }
  }
  if (direct_2x_p1) {
    up->set_rhs_cu = up->isvareps ? fem_poisson_set_rhs_cu_2x_ser_p1<true> :
                                    fem_poisson_set_rhs_cu_2x_ser_p1<false>;
    up->bias_src_cu = fem_poisson_bias_src_cu_2x_ser_p1;
    up->get_sol_cu = fem_poisson_get_sol_cu_2x_ser_p1;
  } else {
    up->set_rhs_cu = fem_poisson_set_rhs_cu_tables;
    up->bias_src_cu = fem_poisson_bias_src_cu_tables;
    up->get_sol_cu = fem_poisson_get_sol_cu_tables;
  }
}

void
gkyl_fem_poisson_bias_src_enabled_cu(gkyl_fem_poisson *up, struct gkyl_array *rhsin)
{
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  up->bias_src_cu(up, rhsin, rhs_cu);
}

void
gkyl_fem_poisson_set_rhs_cu(
  gkyl_fem_poisson *up, struct gkyl_array *rhsin, const struct gkyl_array *phibc
)
{
  gkyl_culinsolver_clear_rhs(up->prob_cu, 0);
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  const struct gkyl_array *phibc_cu = phibc ? phibc->on_dev : NULL;
  up->set_rhs_cu(up, rhsin, phibc_cu, rhs_cu);

  // Set the corresponding entries to the biasing potential.
  up->bias_plane_src(up, rhsin);

  if (up->pin_gauge) {
    gkyl_cu_memset(rhs_cu, 0, sizeof(double)); // gauge equation phi_0 = 0 (see the matrix assembly).
  }
}

void
gkyl_fem_poisson_solve_cu(gkyl_fem_poisson *up, struct gkyl_array *phiout)
{
  // Do linear solve with cusolver.
  gkyl_culinsolver_solve(up->prob_cu);
  double *x_cu = gkyl_culinsolver_get_sol_ptr(up->prob_cu, 0);

  up->get_sol_cu(up, phiout, x_cu);
}
