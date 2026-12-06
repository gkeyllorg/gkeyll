/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 2x_ser_p1 parallel FEM projection kernels.
// Mirrors fem_parproj_1x_cu.cu and the 3x_ser_p1 paths of fem_parproj_cu.cu using the canonical
// gyrokinetic/ker/fem_parproj generated kernels, embedded in a private namespace so this
// translation unit has no cross-translation-unit device calls.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_fem_parproj.h>
#include <gkyl_fem_parproj_kernels.h>
#include <gkyl_mat.h>
#include <gkyl_mat_triples.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

namespace fem_parproj_2x_inl
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

#include "../ker/fem_parproj/fem_parproj_local_to_global.c"
#include "../ker/fem_parproj/fem_parproj_src_stencil.c"
#include "../ker/fem_parproj/fem_parproj_sol_stencil.c"
#include "../ker/fem_parproj/fem_parproj_bias_line_src.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__

} // namespace fem_parproj_2x_inl

namespace
{

__device__ __forceinline__ int
fem_parproj_2x_idx_to_inloup_ker(int par_lo, int par_hi, int idx)
{
  return idx == par_lo ? 1 : (idx == par_hi ? 2 : 0);
}

template <bool IsPeriodic>
__device__ __forceinline__ void
fem_parproj_2x_l2g_direct(long paridx, int keri, long *globalidx)
{
  const long base = 2L * paridx;
  globalidx[0] = base;
  globalidx[1] = base + 1L;
  if (IsPeriodic && keri == 1) {
    globalidx[2] = 0L;
    globalidx[3] = 1L;
  } else {
    globalidx[2] = base + 2L;
    globalidx[3] = base + 3L;
  }
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
__global__ static void
gkyl_fem_parproj_set_rhs_2x_ser_p1_ker(
  double *rhs_global, const struct gkyl_array *rhsin, const struct gkyl_array *weight,
  const struct gkyl_array *phibc, struct gkyl_range range, struct gkyl_range perp_range2d,
  struct gkyl_range par_range1d, long numnodes_global
)
{
  long globalidx[4];
  const int par_lo = range.lower[1];
  const int par_hi = range.upper[1];
  const int parnum_cells = par_hi - par_lo + 1;
  const long ystride = range.iac[1];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    const long q0 = (long)linc1 / ystride;
    const int idx0 = (int)q0 + range.lower[0];
    const int idx1 = (int)((long)linc1 - q0 * ystride) + range.lower[1];
    const long linidx = range.ac[0] + (long)idx0 * range.ac[1] + (long)idx1 * range.ac[2];

    const double *wgt_p = HasWeightRhs ? (const double *)gkyl_array_cfetch(weight, linidx) : NULL;
    const double *rhsin_p = (const double *)gkyl_array_cfetch(rhsin, linidx);

    const long paridx = par_range1d.ac[0] + (long)idx1 * par_range1d.ac[1];
    int keri = idx1 == par_hi ? 1 : 0;
    fem_parproj_2x_l2g_direct<IsPeriodic>(paridx, keri, globalidx);

    const long perpidx2d = perp_range2d.ac[0] + (long)idx0 * perp_range2d.ac[1];
    const long perpProbOff = perpidx2d * numnodes_global;

    namespace inl = fem_parproj_2x_inl;
    if (parnum_cells == 1 && BcDiri != 0) {
      const int diri_lo = (BcDiri == 1) ? (idx1 - 1) : idx1;
      const int diri_up = (BcDiri == 1) ? (idx1 + 1) : idx1;
      const double *phibc_lo = (const double *)gkyl_array_cfetch(
        phibc, range.ac[0] + (long)idx0 * range.ac[1] + (long)diri_lo * range.ac[2]
      );
      const double *phibc_up = (const double *)gkyl_array_cfetch(
        phibc, range.ac[0] + (long)idx0 * range.ac[1] + (long)diri_up * range.ac[2]
      );
      if (HasWeightRhs) {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_loy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          const double s0 = rhs_global[perpProbOff + globalidx[0]];
          const double s1 = rhs_global[perpProbOff + globalidx[1]];
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_upy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
          rhs_global[perpProbOff + globalidx[0]] = s0;
          rhs_global[perpProbOff + globalidx[1]] = s1;
        } else {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_loy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          const double s0 = rhs_global[perpProbOff + globalidx[0]];
          const double s1 = rhs_global[perpProbOff + globalidx[1]];
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_upy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
          rhs_global[perpProbOff + globalidx[0]] = s0;
          rhs_global[perpProbOff + globalidx[1]] = s1;
        }
      } else {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_loy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          const double s0 = rhs_global[perpProbOff + globalidx[0]];
          const double s1 = rhs_global[perpProbOff + globalidx[1]];
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_upy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
          rhs_global[perpProbOff + globalidx[0]] = s0;
          rhs_global[perpProbOff + globalidx[1]] = s1;
        } else {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_loy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_lo, perpProbOff, globalidx, rhs_global
          );
          const double s0 = rhs_global[perpProbOff + globalidx[0]];
          const double s1 = rhs_global[perpProbOff + globalidx[1]];
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_upy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_up, perpProbOff, globalidx, rhs_global
          );
          rhs_global[perpProbOff + globalidx[0]] = s0;
          rhs_global[perpProbOff + globalidx[1]] = s1;
        }
      }
      continue;
    }

    const double *phibc_p = NULL;
    if (BcDiri != 0) {
      const int diri1 = BcDiri == 1 ? (idx1 == par_hi ? idx1 + 1 : idx1 - 1) : idx1;
      const long diridx = range.ac[0] + (long)idx0 * range.ac[1] + (long)diri1 * range.ac[2];
      phibc_p = (const double *)gkyl_array_cfetch(phibc, diridx);
    }

    keri = fem_parproj_2x_idx_to_inloup_ker(par_lo, par_hi, idx1);
    if (HasWeightRhs) {
      if (keri == 0) {
        inl::fem_parproj_src_stencil_weighted_2x_ser_p1_iny_nondirichlety(
          wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
        );
      } else if (keri == 1) {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_loy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_loy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_loy_nondirichlety(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      } else {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_upy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_upy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          inl::fem_parproj_src_stencil_weighted_2x_ser_p1_upy_nondirichlety(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      }
    } else {
      if (keri == 0) {
        inl::fem_parproj_src_stencil_noweight_2x_ser_p1_iny_nondirichlety(
          wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
        );
      } else if (keri == 1) {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_loy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_loy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_loy_nondirichlety(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      } else {
        if (BcDiri == 1) {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_upy_dirichlet_ghosty(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else if (BcDiri == 2) {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_upy_dirichlet_skiny(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        } else {
          inl::fem_parproj_src_stencil_noweight_2x_ser_p1_upy_nondirichlety(
            wgt_p, rhsin_p, phibc_p, perpProbOff, globalidx, rhs_global
          );
        }
      }
    }
  }
}

template <bool IsPeriodic>
__global__ static void
gkyl_fem_parproj_bias_src_2x_ser_p1_ker(
  double *rhs_global, struct gkyl_rect_grid grid, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d, long numnodes_global,
  int num_bias_line, struct gkyl_poisson_bias_line *bias_lines
)
{
  const int bl_ndim_perp = 2;
  const int par_hi = range.upper[1];
  int idx[2];
  long globalidx[4];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    int idx1d[] = {idx[1]};
    const long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_hi ? 1 : 0;
    fem_parproj_2x_l2g_direct<IsPeriodic>(paridx, keri, globalidx);

    int idx2d[] = {idx[0]};
    const long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    const long perpProbOff = perpidx2d * numnodes_global;

    for (int i = 0; i < num_bias_line; ++i) {
      struct gkyl_poisson_bias_line *bl = &bias_lines[i];
      int bl_idx_m[2];
      for (int d = 0; d < bl_ndim_perp; ++d) {
        const int perp_dir = bl->perp_dirs[d];
        const double dx = grid.dx[perp_dir];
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
        namespace inl = fem_parproj_2x_inl;
        if (keri == 0) {
          inl::fem_parproj_bias_line_src_2x_ser_p1_iny_periodicy(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        } else if (IsPeriodic) {
          inl::fem_parproj_bias_line_src_2x_ser_p1_upy_periodicy(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        } else {
          inl::fem_parproj_bias_line_src_2x_ser_p1_upy_nonperiodicy(
            edge, bl->perp_dirs, bl->val, perpProbOff, globalidx, rhs_global
          );
        }
      }
    }
  }
}

template <bool IsPeriodic>
__global__ static void
gkyl_fem_parproj_get_sol_2x_ser_p1_ker(
  struct gkyl_array *phiout, const double *x_global, struct gkyl_range range,
  struct gkyl_range perp_range2d, struct gkyl_range par_range1d, long numnodes_global
)
{
  int idx[2];
  long globalidx[4];
  const int par_hi = range.upper[1];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc1, idx);
    const long linidx = gkyl_range_idx(&range, idx);
    double *phiout_p = (double *)gkyl_array_fetch(phiout, linidx);

    int idx1d[] = {idx[1]};
    const long paridx = gkyl_range_idx(&par_range1d, idx1d);
    int keri = idx1d[0] == par_hi ? 1 : 0;
    fem_parproj_2x_l2g_direct<IsPeriodic>(paridx, keri, globalidx);

    int idx2d[] = {idx[0]};
    const long perpidx2d = gkyl_range_idx(&perp_range2d, idx2d);
    const long perpProbOff = perpidx2d * numnodes_global;

    fem_parproj_2x_inl::fem_parproj_sol_stencil_2x_ser_p1(
      x_global, perpProbOff, globalidx, phiout_p
    );
  }
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
static void
launch_set_rhs_2x_ser_p1(
  double *rhs_cu, const struct gkyl_array *rhsin, const struct gkyl_array *weight_rhs,
  const struct gkyl_array *phibc, const struct gkyl_range *solve_range,
  const struct gkyl_range *perp_range2d, const struct gkyl_range *par_range1d, long numnodes_global
)
{
  if (solve_range->volume <= 0) {
    return;
  }
  gkyl_fem_parproj_set_rhs_2x_ser_p1_ker<IsPeriodic, BcDiri, HasWeightRhs>
    <<<rhsin->nblocks, rhsin->nthreads, 0, gkyl_cu_active_stream()>>>(
      rhs_cu, rhsin->on_dev, HasWeightRhs ? weight_rhs->on_dev : NULL, phibc, *solve_range,
      *perp_range2d, *par_range1d, numnodes_global
    );
}

} // namespace

extern "C" {

void
gkyl_fem_parproj_set_rhs_2x_ser_p1_cu(
  double *rhs_cu, const struct gkyl_array *rhsin, const struct gkyl_array *weight_rhs,
  const struct gkyl_array *phibc, const struct gkyl_range *solve_range,
  const struct gkyl_range *perp_range2d, const struct gkyl_range *par_range1d, long numnodes_global,
  enum gkyl_fem_parproj_bc_type bctype, bool has_weight_rhs
)
{
  if (bctype == GKYL_FEM_PARPROJ_PERIODIC) {
    if (has_weight_rhs) {
      launch_set_rhs_2x_ser_p1<true, 0, true>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    } else {
      launch_set_rhs_2x_ser_p1<true, 0, false>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
    if (has_weight_rhs) {
      launch_set_rhs_2x_ser_p1<false, 1, true>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    } else {
      launch_set_rhs_2x_ser_p1<false, 1, false>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
    if (has_weight_rhs) {
      launch_set_rhs_2x_ser_p1<false, 2, true>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    } else {
      launch_set_rhs_2x_ser_p1<false, 2, false>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    }
  } else {
    if (has_weight_rhs) {
      launch_set_rhs_2x_ser_p1<false, 0, true>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    } else {
      launch_set_rhs_2x_ser_p1<false, 0, false>(
        rhs_cu, rhsin, weight_rhs, phibc, solve_range, perp_range2d, par_range1d, numnodes_global
      );
    }
  }
}

void
gkyl_fem_parproj_bias_src_2x_ser_p1_cu(
  double *rhs_cu, struct gkyl_rect_grid grid, const struct gkyl_range *solve_range,
  const struct gkyl_range *perp_range2d, const struct gkyl_range *par_range1d, long numnodes_global,
  int num_bias_line, struct gkyl_poisson_bias_line *bias_lines, bool isperiodic
)
{
  if (solve_range->volume <= 0 || num_bias_line <= 0) {
    return;
  }
  if (isperiodic) {
    gkyl_fem_parproj_bias_src_2x_ser_p1_ker<true>
      <<<solve_range->nblocks, solve_range->nthreads, 0, gkyl_cu_active_stream()>>>(
        rhs_cu, grid, *solve_range, *perp_range2d, *par_range1d, numnodes_global, num_bias_line,
        bias_lines
      );
  } else {
    gkyl_fem_parproj_bias_src_2x_ser_p1_ker<false>
      <<<solve_range->nblocks, solve_range->nthreads, 0, gkyl_cu_active_stream()>>>(
        rhs_cu, grid, *solve_range, *perp_range2d, *par_range1d, numnodes_global, num_bias_line,
        bias_lines
      );
  }
}

void
gkyl_fem_parproj_get_sol_2x_ser_p1_cu(
  struct gkyl_array *phiout, const double *x_cu, const struct gkyl_range *solve_range,
  const struct gkyl_range *perp_range2d, const struct gkyl_range *par_range1d, long numnodes_global,
  bool isperiodic
)
{
  if (solve_range->volume <= 0) {
    return;
  }
  if (isperiodic) {
    gkyl_fem_parproj_get_sol_2x_ser_p1_ker<true>
      <<<phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
        phiout->on_dev, x_cu, *solve_range, *perp_range2d, *par_range1d, numnodes_global
      );
  } else {
    gkyl_fem_parproj_get_sol_2x_ser_p1_ker<false>
      <<<phiout->nblocks, phiout->nthreads, 0, gkyl_cu_active_stream()>>>(
        phiout->on_dev, x_cu, *solve_range, *perp_range2d, *par_range1d, numnodes_global
      );
  }
}

} // extern "C"
