/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_interpolate.h>
#include <gkyl_dg_interpolate_priv.h>
#include <gkyl_util.h>
}

// CUDA kernel to set device pointer to interpolating kernel.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_interp_choose_kernel_ptrs_cu(
  struct gkyl_dg_interpolate_kernels *kernels, int cdim, struct gkyl_basis basis, int dir,
  double dxRat
)
{
  kernels->interp = dg_interp_choose_gk_interp_kernel(cdim, basis, dir);

  // Map from grid to stencil index in each direction.
  if (dxRat > 1) {
    kernels->grid2stencil = dg_interp_index_stencil_map_refine;
  } else {
    kernels->grid2stencil = dg_interp_index_stencil_map_coarsen;
  }
}

void
dg_interp_choose_kernel_cu(
  struct gkyl_dg_interpolate_kernels *kernels, int cdim, struct gkyl_basis basis, int dir,
  double dxRat
)
{
  dg_interp_choose_kernel_ptrs_cu<<<1, 1>>>(kernels, cdim, basis, dir, dxRat);
}

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
__global__ static void
gkyl_dg_interpolate_advance_1x_cu_ker(
  struct gkyl_dg_interpolate_kernels *kernels, int dir, double dxRat, int *offset_upper,
  struct gkyl_rect_grid grid_do, struct gkyl_rect_grid grid_tar, struct gkyl_range range_do,
  struct gkyl_range range_tar, const struct gkyl_array *GKYL_RESTRICT fdo,
  struct gkyl_array *GKYL_RESTRICT ftar
)
{
  int idx_do[GKYL_MAX_DIM] = {-1};
  int idx_tar[GKYL_MAX_DIM] = {-1};
  int idx_tar_lo;
  double xc_do[GKYL_MAX_DIM];
  double xc_tar[GKYL_MAX_DIM];

  int ndim = range_do.ndim;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)range_do.volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    gkyl_sub_range_inv_idx(&range_do, tid, idx_do);

    gkyl_rect_grid_cell_center(&grid_do, idx_do, xc_do);

    long linidx_do = gkyl_range_idx(&range_do, idx_do);
    const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, linidx_do);

    // Compute the index of the lower cell this cell contributes to.
    double eveOI = dxRat * (idx_do[dir] - 1);
    idx_tar_lo = ceil(eveOI) + ((int)ceil(eveOI - floor(eveOI)) + 1) % 2;

    // Get the index to the stencil for this donor cell.
    int idx_sten = kernels->grid2stencil(idx_do[dir], grid_do.cells[dir], dxRat);

    for (int d = 0; d < ndim; d++) {
      idx_tar[d] = idx_do[d];
    }

    // Loop over the target-grid cells this donor cell contributes to.
    for (int off = 0; off < offset_upper[idx_sten]; off++) {
      idx_tar[dir] = idx_tar_lo + off;

      gkyl_rect_grid_cell_center(&grid_tar, idx_tar, xc_tar);

      long linidx_tar = gkyl_range_idx(&range_tar, idx_tar);
      double *ftar_c = (double *)gkyl_array_fetch(ftar, linidx_tar);

      kernels->interp(xc_do, xc_tar, grid_do.dx, grid_tar.dx, fdo_c, ftar_c);
    }
  }
}

#else
__global__ static void
gkyl_dg_interpolate_advance_1x_ordered_cu_ker(
  struct gkyl_dg_interpolate_kernels *kernels, int dir, double dxRat, int *offset_upper,
  struct gkyl_rect_grid grid_do, struct gkyl_rect_grid grid_tar, struct gkyl_range range_do,
  struct gkyl_range range_tar, const struct gkyl_array *GKYL_RESTRICT fdo,
  struct gkyl_array *GKYL_RESTRICT ftar
)
{
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < range_tar.volume;
       tid += blockDim.x * gridDim.x) {
    int idx_tar[GKYL_MAX_DIM], idx_do[GKYL_MAX_DIM];
    double xc_do[GKYL_MAX_DIM], xc_tar[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&range_tar, tid, idx_tar);
    gkyl_rect_grid_cell_center(&grid_tar, idx_tar, xc_tar);
    double *ftar_c = (double *)gkyl_array_fetch(ftar, gkyl_range_idx(&range_tar, idx_tar));

    bool in_donor_range = true;
    for (int d = 0; d < range_do.ndim; d++) {
      idx_do[d] = idx_tar[d];
      if (d != dir && (idx_do[d] < range_do.lower[d] || idx_do[d] > range_do.upper[d])) {
        in_donor_range = false;
      }
    }
    if (!in_donor_range) {
      continue;
    }
    // Bound the donors by geometric overlap; check their exact stencils below.
    int first = GKYL_MAX2(range_do.lower[dir], (int)floor((idx_tar[dir] - 1) / dxRat) - 1);
    int last = GKYL_MIN2(range_do.upper[dir], (int)ceil(idx_tar[dir] / dxRat) + 1);
    for (int i = first; i <= last; i++) {
      idx_do[dir] = i;
      double eveOI = dxRat * (i - 1);
      int idx_tar_lo = ceil(eveOI) + ((int)ceil(eveOI - floor(eveOI)) + 1) % 2;
      int idx_sten = kernels->grid2stencil(i, grid_do.cells[dir], dxRat);
      if (idx_tar[dir] < idx_tar_lo || idx_tar[dir] >= idx_tar_lo + offset_upper[idx_sten]) {
        continue;
      }
      gkyl_rect_grid_cell_center(&grid_do, idx_do, xc_do);
      const double *fdo_c =
        (const double *)gkyl_array_cfetch(fdo, gkyl_range_idx(&range_do, idx_do));
      kernels->interp(xc_do, xc_tar, grid_do.dx, grid_tar.dx, fdo_c, ftar_c);
    }
  }
}
#endif

void
gkyl_dg_interpolate_advance_1x_cu(
  gkyl_dg_interpolate *up, const struct gkyl_range *range_do, const struct gkyl_range *range_tar,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
)
{
  // Empty ranges are clean no-ops and must never launch a 0-dimension grid.
  if (!range_do || !range_tar || range_do->volume <= 0 || range_tar->volume <= 0) {
    return;
  }

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int dir = up->dir;
  if (gkyl_dg_interpolate_advance_1x_fast_cu(
        up->cdim, up->basis.ndim, dir, up->basis.b_type, up->basis.poly_order,
        up->grid_do.lower[dir], up->grid_do.dx[dir], up->grid_tar.dx[dir], up->grid_do.cells[dir],
        up->grid_tar.cells[dir], &up->grid_do, &up->grid_tar, range_do, range_tar, fdo, ftar
      )) {
    return;
  }

  // Fallback for any basis the fast path declines (the p1 direct path is also covered by the fast
  // entry, but keep this branch so a future dispatch change cannot regress it).
  if (dg_interp_is_direct_p1(up->cdim, up->basis, dir)) {
    gkyl_dg_interpolate_advance_1x_p1_cu(
      up->cdim, up->basis.ndim, dir, up->grid_do.lower[dir], up->grid_do.dx[dir],
      up->grid_tar.dx[dir], up->grid_do.cells[dir], up->grid_tar.cells[dir], range_do, range_tar,
      fdo, ftar
    );
    return;
  }
#endif

  gkyl_array_clear_range(ftar, 0.0, range_tar);

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int nthreads = range_tar->nthreads;
  int nblocks = range_tar->nblocks;
  gkyl_dg_interpolate_advance_1x_ordered_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->kernels, up->dir, up->dxRat, up->offset_upper, up->grid_do, up->grid_tar, *range_do,
    *range_tar, fdo->on_dev, ftar->on_dev
  );
#else
  int nthreads = (range_do->nthreads > 0 && range_do->nthreads <= 1024) ? range_do->nthreads :
                                                                          GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(range_do->volume, nthreads, 65535);

  gkyl_dg_interpolate_advance_1x_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->kernels, up->dir, up->dxRat, up->offset_upper, up->grid_do, up->grid_tar, *range_do,
    *range_tar, fdo->on_dev, ftar->on_dev
  );
#endif
}
