/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_apply_bc.h>
#include <gkyl_wv_apply_bc_priv.h>
#include <gkyl_wv_eqn.h>
}

#include <cassert>

/**
 * Set the ghost cells of an edge from its skin cells. The kernel applies the scheme of the host
 * update (wv_apply_bc.c) to all the skin cells at once.
 *
 * @param eqn Equation object on the device.
 * @param geom Geometry on the device.
 * @param bc_type Boundary condition to apply.
 * @param ndim Number of dimensions.
 * @param dir Direction of the boundary.
 * @param edge Edge of the boundary.
 * @param edge_idx Index along dir of the cells at the edge.
 * @param tm Time at which the boundary condition is applied.
 * @param update_rng Range that indexes the array.
 * @param skin_rng Range of the skin cells to use.
 * @param out Array to update.
 */
__global__ static void
gkyl_wv_apply_bc_advance_cu_ker(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_geom *geom,
  enum gkyl_wv_apply_bc_type bc_type, int ndim, int dir, enum gkyl_edge_loc edge, int edge_idx,
  double tm, struct gkyl_range update_rng, struct gkyl_range skin_rng, struct gkyl_array *out
)
{
  int meqn = eqn->num_equations, ncomp = out->ncomp;
  int fact = (edge == GKYL_LOWER_EDGE) ? -1 : 1;
  int sidx[GKYL_MAX_DIM], gidx[GKYL_MAX_DIM], eidx[GKYL_MAX_DIM];
  double skin_local[GKYL_WV_APPLY_BC_MAX_EQN], ghost_local[GKYL_WV_APPLY_BC_MAX_EQN];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < skin_rng.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_rng, tid, sidx);
    long sloc = gkyl_range_idx(&update_rng, sidx);

    // The ghost cell is the mirror image of the skin cell in the edge.
    gkyl_copy_int_arr(ndim, sidx, gidx);
    gidx[dir] = 2 * edge_idx - gidx[dir] + fact;
    long gloc = gkyl_range_idx(&update_rng, gidx);

    // The geometry is that of the face on the boundary.
    gkyl_copy_int_arr(ndim, sidx, eidx);
    eidx[dir] = (edge == GKYL_LOWER_EDGE) ? edge_idx : edge_idx + 1;
    const struct gkyl_wave_dir_geom *wg = gkyl_wave_geom_dir_get(geom, dir, eidx);

    gkyl_wv_eqn_rotate_to_local(
      eqn, wg->tau1, wg->tau2, wg->norm, (const double *)gkyl_array_cfetch(out, sloc), skin_local
    );

    switch (bc_type) {
      case GKYL_WV_APPLY_BC_COPY:
        for (int c = 0; c < meqn; ++c) {
          ghost_local[c] = skin_local[c];
        }
        break;

      case GKYL_WV_APPLY_BC_ABSORB:
        for (int c = 0; c < meqn; ++c) {
          ghost_local[c] = 0.0;
        }
        break;

      case GKYL_WV_APPLY_BC_WALL:
        eqn->wall_bc_func(eqn, tm, ncomp, skin_local, ghost_local, 0);
        break;

      case GKYL_WV_APPLY_BC_NO_SLIP:
        eqn->no_slip_bc_func(eqn, tm, ncomp, skin_local, ghost_local, 0);
        break;
    }

    gkyl_wv_eqn_rotate_to_global(
      eqn, wg->tau1, wg->tau2, wg->norm, ghost_local, (double *)gkyl_array_fetch(out, gloc)
    );
  }
}

gkyl_wv_apply_bc *
gkyl_wv_apply_bc_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_wv_eqn *eqn,
  const struct gkyl_wave_geom *geom, int dir, enum gkyl_edge_loc edge, const int *nghost,
  enum gkyl_wv_apply_bc_type bc_type
)
{
  assert(gkyl_wv_eqn_is_cu_dev(eqn));
  assert(eqn->num_equations <= GKYL_WV_APPLY_BC_MAX_EQN);
  // The kernel reads the geometry by direction (gkyl_wave_geom_dir_new).
  assert(geom->dir_geom[dir]);

  gkyl_wv_apply_bc *up = (gkyl_wv_apply_bc *)gkyl_malloc(sizeof(gkyl_wv_apply_bc));

  up->grid = *grid;
  up->dir = dir;
  up->edge = edge;
  gkyl_copy_int_arr(grid->ndim, nghost, up->nghost);

  up->eqn = gkyl_wv_eqn_acquire(eqn);
  up->geom = gkyl_wave_geom_acquire(geom);

  up->bcfunc = 0;
  up->ctx = 0;
  up->use_gpu = true;
  up->bc_type = bc_type;

  gkyl_create_grid_ranges(grid, nghost, &up->ext_range, &up->range);
  gkyl_skin_ghost_ranges(&up->skin, &up->ghost, dir, edge, &up->ext_range, nghost);

  return up;
}

void
gkyl_wv_apply_bc_advance_cu(
  const gkyl_wv_apply_bc *bc, double tm, const struct gkyl_range *update_rng, struct gkyl_array *out
)
{
  enum gkyl_edge_loc edge = bc->edge;
  int dir = bc->dir, ndim = bc->grid.ndim;

  if ((edge == GKYL_LOWER_EDGE) && (update_rng->lower[dir] > bc->range.lower[dir])) {
    return;
  }
  if ((edge == GKYL_UPPER_EDGE) && (update_rng->upper[dir] < bc->range.upper[dir])) {
    return;
  }

  struct gkyl_range skin_rng;
  gkyl_range_intersect(&skin_rng, update_rng, &bc->skin);
  if (skin_rng.volume == 0) {
    return;
  }

  int edge_idx = (edge == GKYL_LOWER_EDGE) ? bc->range.lower[dir] : bc->range.upper[dir];
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks = skin_rng.volume / nthreads + 1;
  gkyl_wv_apply_bc_advance_cu_ker<<<nblocks, nthreads>>>(
    bc->eqn->on_dev, bc->geom->on_dev, bc->bc_type, ndim, dir, edge, edge_idx, tm, *update_rng,
    skin_rng, out->on_dev
  );
}
