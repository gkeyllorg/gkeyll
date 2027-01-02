#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_dg_calc_pkpm_bvar_priv.h>
#include <gkyl_util.h>

gkyl_dg_calc_pkpm_bvar *
gkyl_dg_calc_pkpm_bvar_inew(const struct gkyl_dg_calc_pkpm_bvar_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_pkpm_bvar_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_pkpm_bvar *up = gkyl_malloc(sizeof(gkyl_dg_calc_pkpm_bvar));

  up->cdim = inp->conf_basis->ndim;
  for (int d = 0; d < inp->conf_basis->ndim; ++d) {
    up->dx[d] = inp->conf_grid->dx[d];
  }
  dg_calc_pkpm_bvar_set_geom(up, inp);
  dg_calc_pkpm_bvar_set_edges(up, inp);
  up->faces.to_modal = dg_pkpm_map_grad_choose_face_to_modal(up->cdim);
  up->pkpm_bvar = choose_pkpm_bvar_kern(inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order);
  up->pkpm_dtB_over_magB = choose_pkpm_dtB_over_magB_kern(inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order);
  for (int d = 0; d < inp->conf_basis->ndim; ++d) {
    up->pkpm_grad[d] = choose_pkpm_in_cell_grad_kern(inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order, d);
  }
  // every kernel exists for the basis (p=1 serendipity)
  assert(up->pkpm_bvar && up->pkpm_dtB_over_magB);
  for (int d = 0; d < inp->conf_basis->ndim; ++d) {
    assert(up->pkpm_grad[d]);
  }
  up->num_null_b = 0;
  up->num_null_b_dev = 0;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_pkpm_bvar_advance(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(bvar)) {
    return gkyl_dg_calc_pkpm_bvar_advance_cu(up, conf_range, em, bvar);
  }
#endif
  int num_null_b = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    num_null_b += up->pkpm_bvar(gkyl_array_cfetch(em, loc), gkyl_array_fetch(bvar, loc));
  }
  up->num_null_b = num_null_b;
}

int
gkyl_dg_calc_pkpm_bvar_dtB_over_magB(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(dtB_over_magB)) {
    return gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu(up, conf_range, em, dt_em, dtB_over_magB);
  }
#endif
  int num_null = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    num_null += up->pkpm_dtB_over_magB(
      gkyl_array_cfetch(em, loc), gkyl_array_cfetch(dt_em, loc), gkyl_array_fetch(dtB_over_magB, loc)
    );
  }
  return num_null;
}

int
gkyl_dg_calc_pkpm_bvar_num_null_b(const struct gkyl_dg_calc_pkpm_bvar *up)
{
  return up->num_null_b;
}

void
gkyl_dg_calc_pkpm_bvar_grad(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(grad_b)) {
    return gkyl_dg_calc_pkpm_bvar_grad_cu(up, conf_range, bvar, bvar_edge, grad_b);
  }
#endif
  int cdim = up->cdim;
  int idx_side[2][GKYL_MAX_DIM];
  // Gradients along the directions of the grid: [direction][component][mode].
  double grad_grid[3 * 3 * PKPM_MAX_CONF_BASIS];
  // The side beyond an edge with an exterior field direction, [lower, upper].
  double b_ext[2][3 * PKPM_MAX_CONF_BASIS];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *b_c = gkyl_array_cfetch(bvar, loc);
    for (int d = 0; d < cdim; ++d) {
      const double *b_side[2];
      for (int s = 0; s < 2; ++s) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_side[s]);
        idx_side[s][d] = idx_side[s][d] + 2 * s - 1;
        long loc_side = gkyl_range_idx(conf_range, idx_side[s]);
        b_side[s] = gkyl_array_cfetch(bvar, loc_side);
        int idx_edge = s == 0 ? conf_range->lower[d] : conf_range->upper[d];
        if (iter.idx[d] == idx_edge && up->edge_type[d + s * cdim] != GKYL_DG_PKPM_BVAR_EDGE_NONE) {
          dg_pkpm_map_grad_ext_cell(
            up->num_nodes, up->faces.cell_mode[d], gkyl_array_cfetch(bvar_edge, loc_side), b_ext[s]
          );
          b_side[s] = b_ext[s];
        }
      }
      up->pkpm_grad[d](up->dx, 1.0, 1.0, b_side[0], b_c, b_side[1], grad_grid);
    }
    dg_pkpm_map_grad_cell(
      cdim, up->num_nodes, up->conf_to_nodal, up->conf_to_modal,
      gkyl_array_cfetch(up->vol_map, up->map_stride * loc), grad_grid,
      gkyl_array_fetch(grad_b, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_bvar_edge(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(bvar_edge)) {
    return gkyl_dg_calc_pkpm_bvar_edge_cu(up, conf_range, em, tot_em, bvar, bvar_edge);
  }
#endif
  int cdim = up->cdim;
  int idx_ghost[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    for (int d = 0; d < cdim; ++d) {
      for (int edge = -1; edge <= 1; edge += 2) {
        int e = edge < 0 ? d : d + cdim;
        int idx_edge = edge < 0 ? conf_range->lower[d] : conf_range->upper[d];
        if (iter.idx[d] != idx_edge || up->edge_type[e] == GKYL_DG_PKPM_BVAR_EDGE_NONE) {
          continue;
        }
        gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
        idx_ghost[d] = idx_ghost[d] + edge;
        long loc_ghost = gkyl_range_idx(conf_range, idx_ghost);
        // The face is the lower face of the upper one of the two cells.
        long loc_face = edge < 0 ? loc : loc_ghost;
        dg_calc_pkpm_bvar_edge_face(
          up, d, edge, gkyl_array_cfetch(em, loc), gkyl_array_cfetch(tot_em, loc),
          gkyl_array_cfetch(bvar, loc), gkyl_array_cfetch(bvar, loc_ghost),
          gkyl_dg_node_geom_face_frames(
            up->face_frames, up->frame_stride, up->faces.num_nodes, d, loc_face
          ),
          gkyl_array_fetch(bvar_edge, loc_ghost)
        );
      }
    }
  }
}

void
gkyl_dg_calc_pkpm_bvar_release(gkyl_dg_calc_pkpm_bvar *up)
{
  gkyl_dg_node_geom_release(up->node_geom);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->num_null_b_dev);
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

gkyl_dg_calc_pkpm_bvar *
gkyl_dg_calc_pkpm_bvar_cu_dev_inew(const struct gkyl_dg_calc_pkpm_bvar_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_pkpm_bvar_advance_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
)
{
  assert(false);
}

int
gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_pkpm_bvar_grad_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
)
{
  assert(false);
}

void
gkyl_dg_calc_pkpm_bvar_edge_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
)
{
  assert(false);
}

#endif
