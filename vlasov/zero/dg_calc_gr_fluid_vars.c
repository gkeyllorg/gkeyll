#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_gr_fluid_vars *
gkyl_dg_calc_gr_fluid_vars_inew(const struct gkyl_dg_calc_gr_fluid_vars_inp *inp)
{
  assert(inp->wv_eqn->type == GKYL_EQN_GR_EULER || inp->wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER);
  assert(inp->cbasis->poly_order == 1);
  assert(inp->node_geom && inp->face_frame);
  // The updater has no device implementation.
  assert(!inp->use_gpu);
  struct gkyl_dg_calc_gr_fluid_vars *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  bool is_ultra_rel = inp->wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER;
  up->cdim = cdim;
  up->num_equations = inp->wv_eqn->num_equations;
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= inp->cbasis->poly_order + 1;
  }
  up->num_face_nodes = 1;
  for (int d = 0; d < cdim - 1; ++d) {
    up->num_face_nodes *= inp->cbasis->poly_order + 1;
  }
  up->energy_comp = is_ultra_rel ? 0 : 4;
  up->rest_fac = is_ultra_rel ? 0.0 : 1.0;
  up->node_geom = gkyl_array_acquire(inp->node_geom);
  up->face_frame = gkyl_array_acquire(inp->face_frame);
  up->center_frame = inp->center_frame ? gkyl_array_acquire(inp->center_frame) : NULL;
  up->sqrt_det = 0;
  up->q = 0;
  if (inp->center_frame) {
    long size = inp->node_geom->size;
    up->sqrt_det = gkyl_array_new(GKYL_DOUBLE, up->num_nodes, size);
    up->q = gkyl_array_new(GKYL_DOUBLE, up->num_equations * up->num_nodes, size);
    for (long i = 0; i < size; ++i) {
      const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(inp->node_geom, i);
      double *sqrt_det = gkyl_array_fetch(up->sqrt_det, i), inv[3][3];
      for (int n = 0; n < up->num_nodes; ++n) {
        sqrt_det[n] = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv));
      }
    }
  }
  up->limiter_fac = inp->limiter_fac == 0.0 ? 1.0 / sqrt(3.0) : inp->limiter_fac;
  up->to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  up->eos = (struct sr_euler_eos){0};
  up->gas_gamma = 0.0;
  for (int d = 0; d < 3; ++d) {
    up->limiter_euler[d] = 0;
    up->limiter_ultra_rel[d] = 0;
  }
  if (is_ultra_rel) {
    up->gas_gamma = container_of(inp->wv_eqn, struct wv_gr_ultra_rel_euler, sr.eqn)->sr.gas_gamma;
    for (int d = 0; d < cdim; ++d) {
      up->limiter_ultra_rel[d] = gr_fluid_vars_limiter_ultra_rel_kernels[cdim - 1][d];
    }
    up->node_prim = gr_fluid_vars_node_prim_ultra_rel;
    up->node_prim_out = gr_fluid_vars_node_prim_out_ultra_rel;
    up->limit = gr_fluid_vars_limit_ultra_rel;
  } else {
    up->eos = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn)->sr.eos;
    for (int d = 0; d < cdim; ++d) {
      up->limiter_euler[d] = gr_fluid_vars_limiter_euler_kernels[cdim - 1][d];
    }
    up->node_prim = gr_fluid_vars_node_prim_euler;
    up->node_prim_out = gr_fluid_vars_node_prim_out_euler;
    up->limit = gr_fluid_vars_limit_euler;
  }
  up->positivity = gr_fluid_vars_positivity_kernels[is_ultra_rel ? 1 : 0][cdim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

int
gkyl_dg_calc_gr_fluid_vars_num_integrated(const struct gkyl_dg_calc_gr_fluid_vars *up)
{
  return up->num_equations + 1;
}

void
gkyl_dg_calc_gr_fluid_vars_advance(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gr_fluid_vars_advance_cell(
      up, gkyl_array_cfetch(up->node_geom, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gr_fluid_vars_prim_out_cell(
      up, gkyl_array_cfetch(up->node_geom, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_positivity(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
  int cdim = up->cdim, num_face_nodes = up->num_face_nodes;
  int idx_up[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    // The frames of the lower faces of the cell, and those of its upper faces: the lower faces
    // of its upper neighbours.
    const struct gkyl_gr_face_frame *frame_lo[GKYL_MAX_CDIM], *frame_up[GKYL_MAX_CDIM];
    const struct gkyl_gr_face_frame *frame_c = gkyl_array_cfetch(up->face_frame, loc);
    for (int d = 0; d < cdim; ++d) {
      gkyl_copy_int_arr(cdim, iter.idx, idx_up);
      idx_up[d] = idx_up[d] + 1;
      const struct gkyl_gr_face_frame *frame_n =
        gkyl_array_cfetch(up->face_frame, gkyl_range_idx(conf_range, idx_up));
      frame_lo[d] = &frame_c[d * num_face_nodes];
      frame_up[d] = &frame_n[d * num_face_nodes];
    }
    up->positivity(
      eps, gkyl_array_cfetch(up->node_geom, loc), frame_lo, frame_up, gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_limiter(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
)
{
  assert(up->center_frame);
  int nn = up->num_nodes, ne = up->num_equations, ext_lo[GKYL_MAX_DIM];
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    ext_lo[d] = 1;
  }
  // The state divided by sqrt(gamma), in the cells of the limiter and their neighbors.
  struct gkyl_range ext_range;
  gkyl_range_extend(&ext_range, conf_range, ext_lo, ext_lo);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ext_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *sqrt_det = gkyl_array_cfetch(up->sqrt_det, loc);
    const double *fluid_d = gkyl_array_cfetch(fluid, loc);
    double *q_d = gkyl_array_fetch(up->q, loc), nodal[DG_CALC_GR_FLUID_VARS_MAX_NODES];
    for (int m = 0; m < ne; ++m) {
      up->to_nodal(&fluid_d[m * nn], nodal);
      for (int n = 0; n < nn; ++n) {
        nodal[n] = nodal[n] / sqrt_det[n];
      }
      up->to_modal(nodal, &q_d[m * nn]);
    }
  }
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(ghost[i], up->q);
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    gr_fluid_vars_limiter_q_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_calc_gr_fluid_vars_integrated(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gr_fluid_vars_integrated_cell(
      up, gkyl_array_cfetch(up->node_geom, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(integ, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_release(struct gkyl_dg_calc_gr_fluid_vars *up)
{
  gkyl_array_release(up->node_geom);
  gkyl_array_release(up->face_frame);
  if (up->center_frame) {
    gkyl_array_release(up->center_frame);
    gkyl_array_release(up->sqrt_det);
    gkyl_array_release(up->q);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}
