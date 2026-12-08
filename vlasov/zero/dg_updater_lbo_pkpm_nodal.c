#include <assert.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal_priv.h>

// The nodal form of the blocks of a cell from their expansions.
static inline void
lbo_pkpm_nodal_cell_to_nodal(
  const struct dg_lbo_pkpm_nodal *lbo, const double *fin, double *GKYL_RESTRICT fnodal
)
{
  for (int b = 0; b < PKPM_DIST_NUM_BLOCKS; ++b) {
    lbo->phase_to_nodal(&fin[b * lbo->stride], &fnodal[b * lbo->stride]);
  }
}

// The operator on one phase-space cell of the expansions fin, accumulated onto the expansion of
// the right-hand side of the cell, rhs_c. The terms of the equation object act on the nodal forms
// of the cell and of its velocity neighbors, converted here, in the order of gkyl_hyper_dg (the
// volume term, then the surface term in the velocity, or the zero-flux boundary term at an end of
// the velocity range), into a nodal increment, which is converted and added to rhs_c. Returns the
// rate of the cell.
static double
lbo_pkpm_nodal_cell_advance(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *update_range, const int *idxc, const struct gkyl_array *fin,
  double *GKYL_RESTRICT rhs_c
)
{
  const struct dg_lbo_pkpm_nodal *lbo = container_of(eqn, struct dg_lbo_pkpm_nodal, eqn);
  int ndim = grid->ndim, stride = lbo->stride, dir = lbo->cdim;
  int num_comp = PKPM_DIST_NUM_BLOCKS * stride;

  double fnodal_c[PKPM_DIST_NUM_BLOCKS * PKPM_MAX_PHASE_BASIS];
  double fnodal_l[PKPM_DIST_NUM_BLOCKS * PKPM_MAX_PHASE_BASIS];
  double fnodal_r[PKPM_DIST_NUM_BLOCKS * PKPM_MAX_PHASE_BASIS];
  double rhs_nodal[PKPM_DIST_NUM_BLOCKS * PKPM_MAX_PHASE_BASIS];
  for (int k = 0; k < num_comp; ++k) {
    rhs_nodal[k] = 0.0;
  }

  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  double xcl[GKYL_MAX_DIM], xcc[GKYL_MAX_DIM], xcr[GKYL_MAX_DIM];
  gkyl_rect_grid_cell_center(grid, idxc, xcc);
  long linc = gkyl_range_idx(update_range, idxc);
  lbo_pkpm_nodal_cell_to_nodal(lbo, gkyl_array_cfetch(fin, linc), fnodal_c);

  double rate = eqn->vol_term(eqn, xcc, grid->dx, idxc, fnodal_c, rhs_nodal);

  gkyl_copy_int_arr(ndim, idxc, idxl);
  gkyl_copy_int_arr(ndim, idxc, idxr);
  if (idxc[dir] == update_range->lower[dir] || idxc[dir] == update_range->upper[dir]) {
    int edge = (idxc[dir] == update_range->lower[dir]) ? -1 : 1;
    // idxl: the interior neighbor of the edge cell
    idxl[dir] = idxl[dir] - edge;
    gkyl_rect_grid_cell_center(grid, idxl, xcl);
    long linl = gkyl_range_idx(update_range, idxl);
    lbo_pkpm_nodal_cell_to_nodal(lbo, gkyl_array_cfetch(fin, linl), fnodal_l);
    eqn->boundary_surf_term(
      eqn, dir, xcl, xcc, grid->dx, grid->dx, idxl, idxc, edge, fnodal_l, fnodal_c, rhs_nodal
    );
  } else {
    idxl[dir] = idxl[dir] - 1;
    idxr[dir] = idxr[dir] + 1;
    gkyl_rect_grid_cell_center(grid, idxl, xcl);
    gkyl_rect_grid_cell_center(grid, idxr, xcr);
    long linl = gkyl_range_idx(update_range, idxl);
    long linr = gkyl_range_idx(update_range, idxr);
    lbo_pkpm_nodal_cell_to_nodal(lbo, gkyl_array_cfetch(fin, linl), fnodal_l);
    lbo_pkpm_nodal_cell_to_nodal(lbo, gkyl_array_cfetch(fin, linr), fnodal_r);
    eqn->surf_term(
      eqn, dir, xcl, xcc, xcr, grid->dx, grid->dx, grid->dx, idxl, idxc, idxr, fnodal_l, fnodal_c,
      fnodal_r, rhs_nodal
    );
  }

  for (int b = 0; b < PKPM_DIST_NUM_BLOCKS; ++b) {
    lbo->phase_to_modal(&rhs_nodal[b * stride], &rhs_c[b * stride]);
  }
  return rate;
}

struct gkyl_dg_updater_lbo_pkpm_nodal *
gkyl_dg_updater_lbo_pkpm_nodal_inew(const struct gkyl_dg_updater_lbo_pkpm_nodal_inp *inp)
{
  struct gkyl_dg_updater_lbo_pkpm_nodal *up = gkyl_malloc(sizeof(*up));

  struct gkyl_dg_lbo_pkpm_nodal_inp eqn_inp = {
    .conf_basis = inp->conf_basis,
    .phase_basis = inp->phase_basis,
    .conf_range = inp->conf_range,
    .vel_range = inp->vel_range,
    .vel_map = inp->vel_map,
    .nu = inp->nu,
    .prim_moms = inp->prim_moms,
    .use_gpu = inp->use_gpu,
  };
  up->eqn = gkyl_dg_lbo_pkpm_nodal_inew(&eqn_inp);
  up->grid = *inp->phase_grid;
  up->use_gpu = inp->use_gpu;
  return up;
}

void
gkyl_dg_updater_lbo_pkpm_nodal_advance(
  struct gkyl_dg_updater_lbo_pkpm_nodal *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_dg_updater_lbo_pkpm_nodal_advance_cu(up, update_rng, fin, cflrate, rhs);
    return;
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(update_rng, iter.idx);
    double rate = lbo_pkpm_nodal_cell_advance(
      up->eqn, &up->grid, update_rng, iter.idx, fin, gkyl_array_fetch(rhs, linc)
    );
    double *cflrate_d = gkyl_array_fetch(cflrate, linc);
    cflrate_d[0] += rate; // frequencies are additive
  }
}

void
gkyl_dg_updater_lbo_pkpm_nodal_release(struct gkyl_dg_updater_lbo_pkpm_nodal *up)
{
  gkyl_dg_eqn_release(up->eqn);
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA
void
gkyl_dg_updater_lbo_pkpm_nodal_advance_cu(
  struct gkyl_dg_updater_lbo_pkpm_nodal *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  assert(false);
}
#endif
