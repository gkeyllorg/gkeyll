/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fem_parproj.h>
#include <gkyl_fem_parproj_priv.h>
}

// CUDA kernel to set device pointers to l2g, RHS src and solution
// kernels. Doing function pointer stuff in here avoids troublesome
// cudaMemcpyFromSymbol.
__global__ static void
fem_parproj_set_cu_ker_ptrs(
  struct gkyl_fem_parproj_kernels *kers, enum gkyl_basis_type b_type, int dim, int poly_order,
  bool has_weight_lhs, bool has_weight_rhs, enum gkyl_fem_parproj_bc_type bctype
)
{
  // Set l2g kernels.
  int bckey_periodic = bctype == GKYL_FEM_PARPROJ_PERIODIC ? 0 : 1;
  const local2global_kern_list *local2global_kernels;
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      local2global_kernels = ser_loc2glob_list;
      break;
    default:
      assert(false);
      break;
  }
  for (int k = 0; k < 2; k++) {
    kers->l2g[k] = CK(local2global_kernels, dim, bckey_periodic, poly_order, k);
  }

  // Set RHS stencil kernels.
  int bckey_dirichlet;
  if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
    bckey_dirichlet = 1;
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
    bckey_dirichlet = 2;
  } else {
    bckey_dirichlet = 0;
  }

  const srcstencil_kern_list *srcstencil_kernels;
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      srcstencil_kernels = has_weight_rhs ? ser_srcstencil_list_weighted :
                                            ser_srcstencil_list_noweight;
      break;
    default:
      assert(false);
  }
  for (int k = 0; k < 3; k++) {
    kers->srcker[k] = CK(srcstencil_kernels, dim, bckey_dirichlet, poly_order, k);
  }

  // Set the get solution stencil kernel.
  const solstencil_kern_list *solstencil_kernels;
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      solstencil_kernels = ser_solstencil_list;
      break;
    default:
      assert(false);
  }
  kers->solker = solstencil_kernels[dim - 1].kernels[poly_order - 1];

  if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
    kers->get_dirichlet_value = get_dirichlet_value_enabled_ghost;
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
    kers->get_dirichlet_value = get_dirichlet_value_enabled_skin;
  } else {
    kers->get_dirichlet_value = get_dirichlet_value_disabled;
  }

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      for (int k = 0; k < 2; k++) {
        kers->bias_src_ker[k] = CK(ser_bias_src_list, dim, bckey_periodic, poly_order, k);
      }

      break;
      //    case GKYL_BASIS_MODAL_TENSOR:
      //      break;
    default:
      assert(false);
      break;
  }
}

void
fem_parproj_choose_kernels_cu(
  const struct gkyl_basis *basis, bool has_weight_lhs, bool has_weight_rhs,
  enum gkyl_fem_parproj_bc_type bctype, struct gkyl_fem_parproj_kernels *kers
)
{
  fem_parproj_set_cu_ker_ptrs<<<1, 1>>>(
    kers, basis->b_type, basis->ndim, basis->poly_order, has_weight_lhs, has_weight_rhs, bctype
  );
}

__global__ void
gkyl_fem_parproj_set_rhs_kernel(
  double *rhs_global, const struct gkyl_array *rhsin, const struct gkyl_array *weight,
  const struct gkyl_array *phibc, struct gkyl_range range, struct gkyl_range perp_range2d,
  struct gkyl_range par_range1d, struct gkyl_fem_parproj_kernels *kers, long numnodes_global,
  int num_basis, int n_face, enum gkyl_fem_parproj_bc_type bctype
)
{
  int idx[GKYL_MAX_CDIM];
  long globalidx[32];
  const int pardir = range.ndim - 1;
  int parnum_cells = range.upper[pardir] - range.lower[pardir] + 1;
  const bool isdirichlet =
    (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST || bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN);

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linidx = gkyl_range_idx(&range, idx);

    const double *wgt_p = weight ? (const double *)gkyl_array_cfetch(weight, linidx) : NULL;
    const double *rhsin_p = (const double *)gkyl_array_cfetch(rhsin, linidx);

    int idx1d[] = {idx[pardir]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    kers->l2g[keri](parnum_cells, paridx, globalidx);

    int idx2d[] = {perp_range2d.lower[0], perp_range2d.lower[0]};
    for (int d = 0; d < pardir; d++) {
      idx2d[d] = idx[d];
    }
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

    if (parnum_cells == 1 && isdirichlet) {
      const double *phibc_lo =
        bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST ?
          get_dirichlet_value_enabled_ghost_edge(pardir, -1, idx, &range, phibc) :
          get_dirichlet_value_enabled_skin(pardir, parnum_cells, idx, &range, phibc);
      const double *phibc_up =
        bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST ?
          get_dirichlet_value_enabled_ghost_edge(pardir, 1, idx, &range, phibc) :
          get_dirichlet_value_enabled_skin(pardir, parnum_cells, idx, &range, phibc);
      kers->srcker[1](wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global);
      double lo_saved[8], mid_saved[12];
      for (int r = 0; r < n_face; ++r) {
        lo_saved[r] = rhs_global[perpProbOff + globalidx[r]];
      }
      int n_mid = num_basis - 2 * n_face;
      for (int r = 0; r < n_mid; ++r) {
        mid_saved[r] = rhs_global[perpProbOff + globalidx[n_face + r]];
      }
      kers->srcker[2](wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global);
      for (int r = 0; r < n_face; ++r) {
        rhs_global[perpProbOff + globalidx[r]] = lo_saved[r];
      }
      for (int r = 0; r < n_mid; ++r) {
        rhs_global[perpProbOff + globalidx[n_face + r]] = mid_saved[r];
      }
    } else {
      const double *phibc_p = kers->get_dirichlet_value(pardir, parnum_cells, idx, &range, phibc);
      // Apply the RHS source stencil. It's mostly the mass matrix times a
      // modal-to-nodal operator times the source, modified by BCs in skin cells.
      keri = idx_to_inloup_ker(parnum_cells, (int)(paridx + 1));
      kers->srcker[keri](wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global);
    }
  }
}

template <bool IsPeriodic>
__device__ static inline void
fem_parproj_l2g_3x_ser_p1_direct(int parnum_cells, long paridx, int keri, long *globalidx)
{
  if (IsPeriodic) {
    if (keri == 0) {
      fem_parproj_local_to_global_3x_ser_p1_inz_periodicz(parnum_cells, paridx, globalidx);
    } else {
      fem_parproj_local_to_global_3x_ser_p1_upz_periodicz(parnum_cells, paridx, globalidx);
    }
  } else {
    if (keri == 0) {
      fem_parproj_local_to_global_3x_ser_p1_inz_nonperiodicz(parnum_cells, paridx, globalidx);
    } else {
      fem_parproj_local_to_global_3x_ser_p1_upz_nonperiodicz(parnum_cells, paridx, globalidx);
    }
  }
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
__global__ static void
gkyl_fem_parproj_set_rhs_3x_ser_p1_kernel(
  double *rhs_global, const struct gkyl_array *rhsin, const struct gkyl_array *weight,
  const struct gkyl_array *phibc, struct gkyl_range range, struct gkyl_range perp_range2d,
  struct gkyl_range par_range1d, long numnodes_global
)
{
  int idx[3];
  long globalidx[8];
  int parnum_cells = range.upper[2] - range.lower[2] + 1;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);
    long linidx = gkyl_range_idx(&range, idx);

    const double *wgt_p = HasWeightRhs ? (const double *)gkyl_array_cfetch(weight, linidx) : NULL;
    const double *rhsin_p = (const double *)gkyl_array_cfetch(rhsin, linidx);

    int idx1d[] = {idx[2]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    fem_parproj_l2g_3x_ser_p1_direct<IsPeriodic>(parnum_cells, paridx, keri, globalidx);

    int idx2d[] = {idx[0], idx[1]};
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

    if (parnum_cells == 1 && BcDiri != 0) {
      const double *phibc_lo =
        BcDiri == 1 ? get_dirichlet_value_enabled_ghost_edge(2, -1, idx, &range, phibc) :
                      get_dirichlet_value_enabled_skin(2, parnum_cells, idx, &range, phibc);
      const double *phibc_up =
        BcDiri == 1 ? get_dirichlet_value_enabled_ghost_edge(2, 1, idx, &range, phibc) :
                      get_dirichlet_value_enabled_skin(2, parnum_cells, idx, &range, phibc);
      double lo_saved[4];
      if (HasWeightRhs) {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_weighted_3x_ser_p1_loz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          for (int r = 0; r < 4; ++r) {
            lo_saved[r] = rhs_global[perpProbOff + globalidx[r]];
          }
          fem_parproj_src_stencil_weighted_3x_ser_p1_upz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_weighted_3x_ser_p1_loz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          for (int r = 0; r < 4; ++r) {
            lo_saved[r] = rhs_global[perpProbOff + globalidx[r]];
          }
          fem_parproj_src_stencil_weighted_3x_ser_p1_upz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
        }
      } else {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_noweight_3x_ser_p1_loz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          for (int r = 0; r < 4; ++r) {
            lo_saved[r] = rhs_global[perpProbOff + globalidx[r]];
          }
          fem_parproj_src_stencil_noweight_3x_ser_p1_upz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_noweight_3x_ser_p1_loz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          for (int r = 0; r < 4; ++r) {
            lo_saved[r] = rhs_global[perpProbOff + globalidx[r]];
          }
          fem_parproj_src_stencil_noweight_3x_ser_p1_upz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
        }
      }
      for (int r = 0; r < 4; ++r) {
        rhs_global[perpProbOff + globalidx[r]] = lo_saved[r];
      }
      continue;
    }

    const double *phibc_p =
      BcDiri == 1 ? get_dirichlet_value_enabled_ghost(2, parnum_cells, idx, &range, phibc) :
      BcDiri == 2 ? get_dirichlet_value_enabled_skin(2, parnum_cells, idx, &range, phibc) :
                    get_dirichlet_value_disabled(2, parnum_cells, idx, &range, phibc);

    keri = idx_to_inloup_ker(parnum_cells, (int)(paridx + 1));
    if (HasWeightRhs) {
      if (keri == 0) {
        fem_parproj_src_stencil_weighted_3x_ser_p1_inz_nondirichletz(
          wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
        );
      } else if (keri == 1) {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_weighted_3x_ser_p1_loz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          fem_parproj_src_stencil_weighted_3x_ser_p1_loz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_weighted_3x_ser_p1_loz_nondirichletz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      } else {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_weighted_3x_ser_p1_upz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          fem_parproj_src_stencil_weighted_3x_ser_p1_upz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_weighted_3x_ser_p1_upz_nondirichletz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      }
    } else {
      if (keri == 0) {
        fem_parproj_src_stencil_noweight_3x_ser_p1_inz_nondirichletz(
          wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
        );
      } else if (keri == 1) {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_noweight_3x_ser_p1_loz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          fem_parproj_src_stencil_noweight_3x_ser_p1_loz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_noweight_3x_ser_p1_loz_nondirichletz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      } else {
        if (BcDiri == 1) {
          fem_parproj_src_stencil_noweight_3x_ser_p1_upz_dirichlet_ghostz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          fem_parproj_src_stencil_noweight_3x_ser_p1_upz_dirichlet_skinz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_src_stencil_noweight_3x_ser_p1_upz_nondirichletz(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      }
    }
  }
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
static void
fem_parproj_launch_set_rhs_3x_ser_p1(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *wgt_cu,
  const struct gkyl_array *phibc_cu, double *rhs_cu
)
{
  gkyl_fem_parproj_set_rhs_3x_ser_p1_kernel<IsPeriodic, BcDiri, HasWeightRhs>
    <<<rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
      rhs_cu, rhsin->on_dev, wgt_cu, phibc_cu, *up->solve_range, up->perp_range2d, up->par_range1d,
      up->numnodes_global
    );
}

// 1x_ser_p1 nodal RHS kernel supports all parnum_cells >= 1 (including singleton Dirichlet).
static bool
fem_parproj_use_set_rhs_1x_ser_p1(const struct gkyl_fem_parproj *up)
{
  return up->ndim == 1 && up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->poly_order == 1;
}

// 2x_ser_p1 non-RDC fast kernels support all parnum_cells >= 1 (including singleton Dirichlet).
static bool
fem_parproj_use_fast_2x_ser_p1(const struct gkyl_fem_parproj *up)
{
  return up->ndim == 2 && up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->poly_order == 1;
}

static void
fem_parproj_launch_set_rhs_2x_ser_p1(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *wgt_cu,
  const struct gkyl_array *phibc_cu, double *rhs_cu
)
{
  (void)wgt_cu;
  gkyl_fem_parproj_set_rhs_2x_ser_p1_cu(
    rhs_cu, rhsin, up->has_weight_rhs ? up->weight_rhs : NULL, phibc_cu, up->solve_range,
    &up->perp_range2d, &up->par_range1d, up->numnodes_global, up->bctype, up->has_weight_rhs
  );
}

static void
fem_parproj_launch_bias_src_2x_ser_p1(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, double *rhs_cu
)
{
  (void)rhsin;
  gkyl_fem_parproj_bias_src_2x_ser_p1_cu(
    rhs_cu, up->grid, up->solve_range, &up->perp_range2d, &up->par_range1d, up->numnodes_global,
    up->num_bias_line, up->bias_lines, up->isperiodic
  );
}

static void
fem_parproj_launch_get_sol_2x_ser_p1(
  struct gkyl_fem_parproj *up, struct gkyl_array *phiout, const double *x_cu
)
{
  gkyl_fem_parproj_get_sol_2x_ser_p1_cu(
    phiout, x_cu, up->solve_range, &up->perp_range2d, &up->par_range1d, up->numnodes_global,
    up->isperiodic
  );
}

static void
fem_parproj_launch_set_rhs_generic(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *wgt_cu,
  const struct gkyl_array *phibc_cu, double *rhs_cu
)
{
  gkyl_fem_parproj_set_rhs_kernel<<<rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
    rhs_cu, rhsin->on_dev, wgt_cu, phibc_cu, *up->solve_range, up->perp_range2d, up->par_range1d,
    up->kernels, up->numnodes_global, up->num_basis,
    fem_parproj_num_face_nodes(up->ndim, up->poly_order), up->bctype
  );
}

void
gkyl_fem_parproj_set_rhs_cu(
  gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *phibc
)
{
  if (up->thomas_1x.active) {
    gkyl_fem_parproj_set_rhs_1x_ser_p1_cu(
      up->thomas_1x.rhs_cu, rhsin, up->has_weight_rhs ? up->weight_rhs : NULL, phibc,
      up->solve_range, up->bctype, up->has_weight_rhs
    );
    return;
  }

  gkyl_culinsolver_clear_rhs(up->prob_cu, 0);
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);

  if (fem_parproj_use_set_rhs_1x_ser_p1(up)) {
    gkyl_fem_parproj_set_rhs_1x_ser_p1_cu(
      rhs_cu, rhsin, up->has_weight_rhs ? up->weight_rhs : NULL, phibc, up->solve_range, up->bctype,
      up->has_weight_rhs
    );
    up->bias_line_src(up, rhsin);
    return;
  }

  const struct gkyl_array *phibc_cu = phibc ? phibc->on_dev : NULL;
  const struct gkyl_array *wgt_cu = up->has_weight_rhs ? up->weight_rhs->on_dev : NULL;

  up->set_rhs_cu(up, rhsin, wgt_cu, phibc_cu, rhs_cu);

  // Set the corresponding entries to the biasing potential.
  up->bias_line_src(up, rhsin);
}

__global__ void
gkyl_fem_parproj_bias_src_kernel(
  double *rhs_global, struct gkyl_rect_grid grid, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d,
  struct gkyl_fem_parproj_kernels *kers, long numnodes_global, int num_bias_line,
  struct gkyl_poisson_bias_line *bias_lines
)
{
  const int bl_ndim_perp = 2;

  int ndim_perp = range.ndim - 1;
  int parnum_cells = range.upper[ndim_perp] - range.lower[ndim_perp] + 1;

  int idx[GKYL_MAX_CDIM];
  long globalidx[32];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // Inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    int idx1d[] = {idx[ndim_perp]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    kers->l2g[keri](parnum_cells, paridx, globalidx);

    // Modify the RHS source to enforce biasing of the solution.
    int idx2d[] = {perp_range2d.lower[0], perp_range2d.lower[0]};
    for (int d = 0; d < ndim_perp; d++) {
      idx2d[d] = idx[d];
    }
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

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
        kers->bias_src_ker[keri](edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global);
      }
    }
  }
}

template <bool IsPeriodic>
__global__ static void
gkyl_fem_parproj_bias_src_3x_ser_p1_kernel(
  double *rhs_global, struct gkyl_rect_grid grid, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d, long numnodes_global,
  int num_bias_line, struct gkyl_poisson_bias_line *bias_lines
)
{
  const int bl_ndim_perp = 2;
  int parnum_cells = range.upper[2] - range.lower[2] + 1;

  int idx[3];
  long globalidx[8];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    int idx1d[] = {idx[2]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    fem_parproj_l2g_3x_ser_p1_direct<IsPeriodic>(parnum_cells, paridx, keri, globalidx);

    int idx2d[] = {idx[0], idx[1]};
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

    for (int i = 0; i < num_bias_line; i++) {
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
        if (keri == 0) {
          fem_parproj_bias_line_src_3x_ser_p1_inz_periodicz(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        } else if (IsPeriodic) {
          fem_parproj_bias_line_src_3x_ser_p1_upz_periodicz(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        } else {
          fem_parproj_bias_line_src_3x_ser_p1_upz_nonperiodicz(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        }
      }
    }
  }
}

template <bool IsPeriodic>
static void
fem_parproj_launch_bias_src_3x_ser_p1(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, double *rhs_cu
)
{
  gkyl_fem_parproj_bias_src_3x_ser_p1_kernel<IsPeriodic>
    <<<rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
      rhs_cu, up->grid, *up->solve_range, up->perp_range2d, up->par_range1d, up->numnodes_global,
      up->num_bias_line, up->bias_lines
    );
}

static void
fem_parproj_launch_bias_src_generic(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, double *rhs_cu
)
{
  gkyl_fem_parproj_bias_src_kernel<<<rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
    rhs_cu, up->grid, *up->solve_range, up->perp_range2d, up->par_range1d, up->kernels,
    up->numnodes_global, up->num_bias_line, up->bias_lines
  );
}

void
gkyl_fem_parproj_bias_src_enabled_cu(gkyl_fem_parproj *up, const struct gkyl_array *rhsin)
{
  double *rhs_cu = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  up->bias_src_cu(up, rhsin, rhs_cu);
}

__global__ void
gkyl_fem_parproj_get_sol_kernel(
  struct gkyl_array *phiout, const double *x_global, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d,
  struct gkyl_fem_parproj_kernels *kers, long numnodes_global
)
{
  int idx[GKYL_MAX_DIM];
  long globalidx[32];
  int parnum_cells = range.upper[range.ndim - 1] - range.lower[range.ndim - 1] + 1;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linidx = gkyl_range_idx(&range, idx);
    double *phiout_p = (double *)gkyl_array_cfetch(phiout, linidx);

    int idx1d[] = {idx[range.ndim - 1]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    kers->l2g[keri](parnum_cells, paridx, globalidx);

    int idx2d[] = {perp_range2d.lower[0], perp_range2d.lower[0]};
    for (int d = 0; d < range.ndim - 1; d++) {
      idx2d[d] = idx[d];
    }
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    kers->solker(x_global, perpProbOff, globalidx, phiout_p);
  }
}

template <bool IsPeriodic>
__global__ static void
gkyl_fem_parproj_get_sol_3x_ser_p1_kernel(
  struct gkyl_array *phiout, const double *x_global, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d, long numnodes_global
)
{
  int idx[3];
  long globalidx[8];
  int parnum_cells = range.upper[2] - range.lower[2] + 1;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    long linidx = gkyl_range_idx(&range, idx);
    double *phiout_p = (double *)gkyl_array_cfetch(phiout, linidx);

    int idx1d[] = {idx[2]};
    long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_range1d.upper[0] ? 1 : 0;
    fem_parproj_l2g_3x_ser_p1_direct<IsPeriodic>(parnum_cells, paridx, keri, globalidx);

    int idx2d[] = {idx[0], idx[1]};
    long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    long perpProbOff = perpidx2d * numnodes_global;

    fem_parproj_sol_stencil_3x_ser_p1(x_global, perpProbOff, globalidx, phiout_p);
  }
}

template <bool IsPeriodic>
static void
fem_parproj_launch_get_sol_3x_ser_p1(
  struct gkyl_fem_parproj *up, struct gkyl_array *phiout, const double *x_cu
)
{
  gkyl_fem_parproj_get_sol_3x_ser_p1_kernel<IsPeriodic>
    <<<phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
      phiout->on_dev, x_cu, *up->solve_range, up->perp_range2d, up->par_range1d, up->numnodes_global
    );
}

static void
fem_parproj_launch_get_sol_1x_ser_p1(
  struct gkyl_fem_parproj *up, struct gkyl_array *phiout, const double *x_cu
)
{
  gkyl_fem_parproj_get_sol_1x_ser_p1_cu(phiout, x_cu, up->solve_range, up->isperiodic);
}

static void
fem_parproj_launch_get_sol_generic(
  struct gkyl_fem_parproj *up, struct gkyl_array *phiout, const double *x_cu
)
{
  gkyl_fem_parproj_get_sol_kernel<<<phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
    phiout->on_dev, x_cu, *up->solve_range, up->perp_range2d, up->par_range1d, up->kernels,
    up->numnodes_global
  );
}

void
fem_parproj_choose_launchers_cu(struct gkyl_fem_parproj *up)
{
  up->set_rhs_cu = fem_parproj_launch_set_rhs_generic;
  up->bias_src_cu = fem_parproj_launch_bias_src_generic;
  up->get_sol_cu = fem_parproj_launch_get_sol_generic;

  if (up->ndim == 1 && up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->poly_order == 1) {
    up->get_sol_cu = fem_parproj_launch_get_sol_1x_ser_p1;
  } else if (fem_parproj_use_fast_2x_ser_p1(up)) {
    up->set_rhs_cu = fem_parproj_launch_set_rhs_2x_ser_p1;
    up->bias_src_cu = fem_parproj_launch_bias_src_2x_ser_p1;
    up->get_sol_cu = fem_parproj_launch_get_sol_2x_ser_p1;
  } else if (up->ndim == 3 && up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY &&
             up->poly_order == 1) {
    if (up->bctype == GKYL_FEM_PARPROJ_PERIODIC) {
      up->set_rhs_cu = up->has_weight_rhs ? fem_parproj_launch_set_rhs_3x_ser_p1<true, 0, true> :
                                            fem_parproj_launch_set_rhs_3x_ser_p1<true, 0, false>;
      up->bias_src_cu = fem_parproj_launch_bias_src_3x_ser_p1<true>;
      up->get_sol_cu = fem_parproj_launch_get_sol_3x_ser_p1<true>;
    } else {
      if (up->bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
        up->set_rhs_cu = up->has_weight_rhs ? fem_parproj_launch_set_rhs_3x_ser_p1<false, 1, true> :
                                              fem_parproj_launch_set_rhs_3x_ser_p1<false, 1, false>;
      } else if (up->bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
        up->set_rhs_cu = up->has_weight_rhs ? fem_parproj_launch_set_rhs_3x_ser_p1<false, 2, true> :
                                              fem_parproj_launch_set_rhs_3x_ser_p1<false, 2, false>;
      } else {
        up->set_rhs_cu = up->has_weight_rhs ? fem_parproj_launch_set_rhs_3x_ser_p1<false, 0, true> :
                                              fem_parproj_launch_set_rhs_3x_ser_p1<false, 0, false>;
      }
      up->bias_src_cu = fem_parproj_launch_bias_src_3x_ser_p1<false>;
      up->get_sol_cu = fem_parproj_launch_get_sol_3x_ser_p1<false>;
    }
  }
}

void
gkyl_fem_parproj_solve_cu(gkyl_fem_parproj *up, struct gkyl_array *phiout)
{
  if (up->thomas_1x.active) {
    gkyl_fem_parproj_thomas_1x_solve_cu(&up->thomas_1x, up->solve_range, up->isperiodic, phiout);
    return;
  }

  gkyl_culinsolver_solve(up->prob_cu);
  double *x_cu = gkyl_culinsolver_get_sol_ptr(up->prob_cu, 0);

  up->get_sol_cu(up, phiout, x_cu);
}

bool
gkyl_fem_parproj_advance_1x_p1_cu(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *phibc,
  struct gkyl_array *phiout
)
{
  if (!up->use_gpu || !up->thomas_1x.active) {
    return false;
  }
  gkyl_fem_parproj_thomas_1x_advance_cu(
    &up->thomas_1x, rhsin, up->has_weight_rhs ? up->weight_rhs : NULL, phibc, up->solve_range,
    up->bctype, up->has_weight_rhs, phiout
  );
  return true;
}
