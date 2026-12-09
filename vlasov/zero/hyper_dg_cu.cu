/* -*- c++ -*- */

#include "gkyl_alloc_flags_priv.h"
#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_hyper_dg_set_update_vol_cu_kernel(gkyl_hyper_dg *up, int update_vol_term)
{
  up->update_vol_term = update_vol_term;
}

__global__ static void
gkyl_hyper_dg_advance_cu_kernel(
  gkyl_hyper_dg *up, struct gkyl_range update_range, const struct gkyl_array *GKYL_RESTRICT fIn,
  struct gkyl_array *GKYL_RESTRICT cflrate, struct gkyl_array *GKYL_RESTRICT rhs
)
{
  int ndim = up->ndim;
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  double xcl[GKYL_MAX_DIM], xcc[GKYL_MAX_DIM], xcr[GKYL_MAX_DIM];
  // integer used for selecting between left-edge zero-flux BCs and right-edge zero-flux BCs
  int edge;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&update_range, linc1, idxc);
    gkyl_rect_grid_cell_center(&up->grid, idxc, xcc);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&update_range, idxc);

    if (up->update_vol_term) {
      double cflr = up->equation->vol_term(
        up->equation, xcc, up->grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += cflr; // frequencies are additive
    }

    for (int d = 0; d < up->num_up_dirs; ++d) {
      int dir = up->update_dirs[d];
      double cfls = 0.0;
      gkyl_copy_int_arr(ndim, idxc, idxl);
      gkyl_copy_int_arr(ndim, idxc, idxr);
      // TODO: fix for arbitrary subrange
      bool is_lo = up->zero_flux_flags[dir] && idxc[dir] == update_range.lower[dir];
      bool is_up = up->zero_flux_flags[dir + ndim] && idxc[dir] == update_range.upper[dir];
      if (is_lo && is_up) {
        // Singleton dimension with both boundary flags set: evaluate canonical
        // inclusion-exclusion B(-1, skin, skin) + B(+1, skin, skin) - S(skin, skin, skin)
        // using only the in-bounds skin cell (no ghost read). Precondition: the equation
        // implements zero-flux/boundary_surf_term (no-op stubs do not support zero_flux_flags).
        double *rhs_d = (double *)gkyl_array_fetch(rhs, linc);
        const double *fIn_c = (const double *)gkyl_array_cfetch(fIn, linc);
        size_t ncomp = rhs->ncomp;
        for (size_t k = 0; k < ncomp; ++k) {
          rhs_d[k] = -rhs_d[k];
        }
        up->equation->surf_term(
          up->equation, dir, xcc, xcc, xcc, up->grid.dx, up->grid.dx, up->grid.dx, idxc, idxc, idxc,
          fIn_c, fIn_c, fIn_c, rhs_d
        );
        for (size_t k = 0; k < ncomp; ++k) {
          rhs_d[k] = -rhs_d[k];
        }
        up->equation->boundary_surf_term(
          up->equation, dir, xcc, xcc, up->grid.dx, up->grid.dx, idxc, idxc, -1, fIn_c, fIn_c, rhs_d
        );
        up->equation->boundary_surf_term(
          up->equation, dir, xcc, xcc, up->grid.dx, up->grid.dx, idxc, idxc, 1, fIn_c, fIn_c, rhs_d
        );
        cfls = 0.0;
      } else if (is_lo || is_up) {
        edge = is_lo ? -1 : 1;
        // use idxl to store interior edge index (first index away from skin cell)
        idxl[dir] = idxl[dir] - edge;

        gkyl_rect_grid_cell_center(&up->grid, idxl, xcl);
        long linl = gkyl_range_idx(&update_range, idxl);

        cfls = up->equation->boundary_surf_term(
          up->equation, dir, xcl, xcc, up->grid.dx, up->grid.dx, idxl, idxc, edge,
          (const double *)gkyl_array_cfetch(fIn, linl),
          (const double *)gkyl_array_cfetch(fIn, linc), (double *)gkyl_array_fetch(rhs, linc)
        );
      } else {
        idxl[dir] = idxl[dir] - 1;
        idxr[dir] = idxr[dir] + 1;
        gkyl_rect_grid_cell_center(&up->grid, idxl, xcl);
        gkyl_rect_grid_cell_center(&up->grid, idxr, xcr);
        long linl = gkyl_range_idx(&update_range, idxl);
        long linr = gkyl_range_idx(&update_range, idxr);

        cfls = up->equation->surf_term(
          up->equation, dir, xcl, xcc, xcr, up->grid.dx, up->grid.dx, up->grid.dx, idxl, idxc, idxr,
          (const double *)gkyl_array_cfetch(fIn, linl),
          (const double *)gkyl_array_cfetch(fIn, linc),
          (const double *)gkyl_array_cfetch(fIn, linr), (double *)gkyl_array_fetch(rhs, linc)
        );
      }
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += cfls; // frequencies are additive
    }
  }
}

// wrapper to call advance kernel on device
void
gkyl_hyper_dg_advance_cu(
  gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  if (!up || !update_range || update_range->volume <= 0) {
    return;
  }
  if (up->advance_fast_cu && up->advance_fast_cu(up, update_range, fIn, cflrate, rhs)) {
    return;
  }
  if (gkyl_hyper_dg_try_fast_cu(up, update_range, fIn, cflrate, rhs)) {
    return;
  }

  int nthreads = (update_range->nthreads > 0 && update_range->nthreads <= 1024) ?
                   update_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(update_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }

  gkyl_hyper_dg_advance_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
  );
}

void
gkyl_hyper_dg_set_update_vol_cu(gkyl_hyper_dg *up, int update_vol_term)
{
  // Keep the host mirror in sync: the non-RDC fast path reads it on the host, while the stock
  // device kernel reads the copy on the device object.
  up->update_vol_term = update_vol_term;
  gkyl_hyper_dg_set_update_vol_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, update_vol_term
  );
}

gkyl_hyper_dg *
gkyl_hyper_dg_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis,
  const struct gkyl_dg_eqn *equation, int num_up_dirs, int update_dirs[GKYL_MAX_DIM],
  int zero_flux_flags[2 * GKYL_MAX_DIM], int update_vol_term
)
{
  gkyl_hyper_dg *up = (gkyl_hyper_dg *)gkyl_malloc(sizeof(gkyl_hyper_dg));

  up->ndim = basis->ndim;
  up->num_basis = basis->num_basis;
  up->num_up_dirs = num_up_dirs;
  up->grid = *grid;

  for (int i = 0; i < num_up_dirs; ++i) {
    up->update_dirs[i] = update_dirs[i];
  }

  for (int i = 0; i < 2 * GKYL_MAX_DIM; ++i) {
    up->zero_flux_flags[i] = zero_flux_flags[i];
  }

  up->update_vol_term = update_vol_term;

  // aquire pointer to equation object
  struct gkyl_dg_eqn *eqn = gkyl_dg_eqn_acquire(equation);
  up->equation = eqn->on_dev; // this is so the memcpy below has eqn on_dev

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  up->advance_fast_cu = NULL;

  // copy host struct to device struct
  gkyl_hyper_dg *up_cu = (gkyl_hyper_dg *)gkyl_cu_malloc(sizeof(gkyl_hyper_dg));
  gkyl_cu_memcpy(up_cu, up, sizeof(struct gkyl_hyper_dg), GKYL_CU_MEMCPY_H2D);
  up->on_dev = up_cu; // set parent pointer

  up->equation = eqn; // updater should store host pointer

  up->use_gpu = true;

  return up;
}
