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
  // The records of a relativistic fluid, an element per cell, at the nodes of the kernels.
  assert(inp->records->node_geom && inp->records->num_quad == inp->cbasis->poly_order + 1);
  assert(inp->records->stride == 1);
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
  const struct gkyl_dg_metric_records *rec = inp->records;
  up->node_geom = gkyl_array_acquire(rec->node_geom);
  up->face_frame = gkyl_array_acquire(rec->face);
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->axis[e] = inp->axis[e];
  }
  up->to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  up->eos = (struct sr_euler_eos){0};
  up->gas_gamma = 0.0;
  if (is_ultra_rel) {
    up->gas_gamma = container_of(inp->wv_eqn, struct wv_gr_ultra_rel_euler, sr.eqn)->sr.gas_gamma;
    up->node_prim = gr_fluid_vars_node_prim_ultra_rel;
    up->node_prim_out = gr_fluid_vars_node_prim_out_ultra_rel;
  } else {
    up->eos = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn)->sr.eos;
    up->node_prim = gr_fluid_vars_node_prim_euler;
    up->node_prim_out = gr_fluid_vars_node_prim_out_euler;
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
  // Frames of a face without area (lenr = 0), at most 4 surface nodes per face (p = 1 in 3x).
  const struct gkyl_gr_face_frame no_face[4] = {
    {.lenr = 0.0},
    {.lenr = 0.0},
    {.lenr = 0.0},
    {.lenr = 0.0},
  };
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    // The frames of the lower faces of the cell, and those of its upper faces: the lower faces
    // of its upper neighbours. A face on an edge of conf_range that is an axis of the chart takes
    // the frames without area, which the kernel leaves out.
    const struct gkyl_gr_face_frame *frame_lo[GKYL_MAX_CDIM], *frame_up[GKYL_MAX_CDIM];
    const struct gkyl_gr_face_frame *frame_c = gkyl_array_cfetch(up->face_frame, loc);
    for (int d = 0; d < cdim; ++d) {
      gkyl_copy_int_arr(cdim, iter.idx, idx_up);
      idx_up[d] = idx_up[d] + 1;
      const struct gkyl_gr_face_frame *frame_n =
        gkyl_array_cfetch(up->face_frame, gkyl_range_idx(conf_range, idx_up));
      bool is_axis_lo = up->axis[d] && iter.idx[d] == conf_range->lower[d];
      bool is_axis_up = up->axis[d + cdim] && iter.idx[d] == conf_range->upper[d];
      frame_lo[d] = is_axis_lo ? no_face : &frame_c[d * num_face_nodes];
      frame_up[d] = is_axis_up ? no_face : &frame_n[d * num_face_nodes];
    }
    up->positivity(
      eps, gkyl_array_cfetch(up->node_geom, loc), frame_lo, frame_up, gkyl_array_fetch(fluid, loc)
    );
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
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}
