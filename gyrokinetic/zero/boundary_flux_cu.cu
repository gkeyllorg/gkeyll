/* -*- c++ -*- */
#include <float.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
}

// Kernel for any list of equation objects, each called through its boundary_diag_term pointer.
__global__ static void
gkyl_boundary_flux_advance_cu_ker(
  const struct gkyl_boundary_flux *up, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
)
{
  struct boundary_flux_cell cell;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < up->ghost_r.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    boundary_flux_cell_set(up, tid, fIn, fluxOut, &cell);

    for (int i = 0; i < up->num_eqns; i++) {
      up->eqns[i]->boundary_diag_term(
        up->eqns[i], up->dir, cell.xc_s, cell.xc_g, up->grid.dx, up->grid.dx, cell.idx_s,
        cell.idx_g, up->edge == GKYL_LOWER_EDGE ? -1 : 1, cell.fs_c, cell.fg_c, cell.fluxOut_g
      );
    }
  }
}

static void
boundary_flux_advance_cu_eqns(
  const struct gkyl_boundary_flux *up, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
)
{
  int nblocks = up->ghost_r.nblocks, nthreads = up->ghost_r.nthreads;

  gkyl_boundary_flux_advance_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, fIn->on_dev, fluxOut->on_dev
  );
}

struct gkyl_boundary_flux *
gkyl_boundary_flux_cu_dev_new(
  int dir, enum gkyl_edge_loc edge, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *skin_r, const struct gkyl_range *ghost_r, int num_eqns,
  const struct gkyl_dg_eqn **eqns
)
{
  struct gkyl_boundary_flux *up =
    (struct gkyl_boundary_flux *)gkyl_malloc(sizeof(struct gkyl_boundary_flux));

  up->dir = dir;
  up->edge = edge;
  up->grid = *grid;
  up->skin_r = *skin_r;
  up->ghost_r = *ghost_r;
  up->use_gpu = true;

  // The gyrokinetic equation's own launcher where one applies (see gkyl_boundary_flux_priv.h).
  boundary_flux_advance_t gk_advance = gkyl_dg_gyrokinetic_select_boundary_flux_cu(num_eqns, eqns);
  up->advance_cu = gk_advance ? gk_advance : boundary_flux_advance_cu_eqns;

  // Acquire pointers to on_dev objects so memcpy below copies those too.
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  up->num_eqns = num_eqns;

  up->eqns_ho = (struct gkyl_dg_eqn **)gkyl_malloc(up->num_eqns * sizeof(struct gkyl_dg_eqn *));
  struct gkyl_dg_eqn **eqns_ho_dev =
    (struct gkyl_dg_eqn **)gkyl_malloc(up->num_eqns * sizeof(struct gkyl_dg_eqn *));
  for (int i = 0; i < up->num_eqns; i++) {
    up->eqns_ho[i] = gkyl_dg_eqn_acquire(eqns[i]);
    eqns_ho_dev[i] = up->eqns_ho[i]->on_dev;
  }

  up->eqns = (struct gkyl_dg_eqn **)gkyl_cu_malloc(up->num_eqns * sizeof(struct gkyl_dg_eqn *));
  gkyl_cu_memcpy(
    up->eqns, eqns_ho_dev, up->num_eqns * sizeof(struct gkyl_dg_eqn *), GKYL_CU_MEMCPY_H2D
  );

  struct gkyl_boundary_flux *up_cu =
    (struct gkyl_boundary_flux *)gkyl_cu_malloc(sizeof(struct gkyl_boundary_flux));
  gkyl_cu_memcpy(up_cu, up, sizeof(struct gkyl_boundary_flux), GKYL_CU_MEMCPY_H2D);
  up->on_dev = up_cu;

  gkyl_free(eqns_ho_dev);

  return up;
}

void
gkyl_boundary_flux_advance_cu(
  struct gkyl_boundary_flux *up, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
)
{
  // Fast path: every equation is a supported gyrokinetic object, so run all of them through the
  // direct non-RDC kernels and never touch the RDC launcher (which bounds the stack by every
  // address-taken boundary_diag_term of the library).
  if (gkyl_boundary_flux_is_fast_cu(up)) {
    for (int i = 0; i < up->num_eqns; i++) {
      gkyl_boundary_flux_try_eqn_fast_cu(up, i, fIn, fluxOut);
    }
    return;
  }

  up->advance_cu(up, fIn, fluxOut);
}
