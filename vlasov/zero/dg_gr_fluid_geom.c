#include <assert.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_dg_gr_fluid_geom.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_spacetime_eval.h>

struct gkyl_dg_gr_fluid_geom {
  int cdim; // Configuration-space dimensions.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_face_nodes; // Surface Gauss-Legendre nodes of a face (2^(cdim-1)).
  struct gkyl_gr_spacetime_eval_ctx eval_ctx; // Context of the metric function (the spacetime).
  // Sampler of the metric at the interior nodes and at the nodes of the lower faces.
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *nodes;
  const struct gkyl_wave_geom *geom; // Wave geometry in flat space (acquired).
  struct gkyl_rect_grid grid; // Grid, for the cell centers.
  gkyl_dg_gr_fluid_geom_c2p_t c2p_func; // Computational to physical coordinates (0: identity).
  void *c2p_func_ctx; // Context for c2p_func.
};

struct gkyl_dg_gr_fluid_geom *
gkyl_dg_gr_fluid_geom_inew(const struct gkyl_dg_gr_fluid_geom_inp *inp)
{
  assert(inp->cbasis->poly_order == 1);
  struct gkyl_dg_gr_fluid_geom *up = gkyl_malloc(sizeof(*up));
  up->cdim = inp->cbasis->ndim;
  up->num_nodes = 1 << up->cdim;
  up->num_face_nodes = 1 << (up->cdim - 1);
  up->eval_ctx = (struct gkyl_gr_spacetime_eval_ctx){.spacetime = inp->spacetime, .ndim = up->cdim};
  up->nodes =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .polyorder = 1,
      .grid = inp->grid,
      .basis = inp->cbasis,
      .num_ret_vals = GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM,
      .eval = gkyl_gr_spacetime_eval_metric_point,
      .ctx = &up->eval_ctx,
      .c2p_func = inp->c2p_func,
      .c2p_func_ctx = inp->c2p_func_ctx,
    });
  up->geom = gkyl_wave_geom_acquire(inp->geom);
  up->grid = *inp->grid;
  up->c2p_func = inp->c2p_func;
  up->c2p_func_ctx = inp->c2p_func_ctx;
  return up;
}

size_t
gkyl_dg_gr_fluid_geom_node_size(const struct gkyl_basis *cbasis)
{
  return (1 << cbasis->ndim) * sizeof(struct gkyl_gr_node_geom);
}

size_t
gkyl_dg_gr_fluid_geom_face_size(const struct gkyl_basis *cbasis)
{
  return cbasis->ndim * (1 << (cbasis->ndim - 1)) * sizeof(struct gkyl_gr_face_frame);
}

size_t
gkyl_dg_gr_fluid_geom_center_size(const struct gkyl_basis *cbasis)
{
  return cbasis->ndim * sizeof(struct gkyl_gr_face_frame);
}

// Metric of node k of a cell from the samples of the cell: value c of node k is sample
// k + num_nodes * c.
static void
dg_gr_fluid_geom_metric_point(
  const double *samples, int num_nodes, int k, struct gkyl_gr_metric_point *metric_point
)
{
  double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
  for (int c = 0; c < GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM; ++c) {
    vals[c] = samples[k + num_nodes * c];
  }
  memcpy(metric_point, vals, sizeof(*metric_point));
}

void
gkyl_dg_gr_fluid_geom_advance(
  const struct gkyl_dg_gr_fluid_geom *up, double tm, const struct gkyl_range *range,
  struct gkyl_array *node_geom, struct gkyl_array *face_frame, struct gkyl_array *center_frame
)
{
  int cdim = up->cdim, num_nodes = up->num_nodes, num_face_nodes = up->num_face_nodes;
  assert(node_geom->esznc == num_nodes * sizeof(struct gkyl_gr_node_geom));
  assert(face_frame->esznc == cdim * num_face_nodes * sizeof(struct gkyl_gr_face_frame));
  assert(!center_frame || center_frame->esznc == cdim * sizeof(struct gkyl_gr_face_frame));
  // The metric function takes the context as non-const.
  struct gkyl_gr_spacetime_eval_ctx eval_ctx = up->eval_ctx;

  struct gkyl_surf_and_vol_node_arrays *samples =
    gkyl_surf_and_vol_node_arrays_new(up->nodes, node_geom->size, false);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(up->nodes, tm, range, samples);
  const struct gkyl_array *samples_surf[3] = {
    samples->nodal_arr_surf_x, cdim > 1 ? samples->nodal_arr_surf_y : 0,
    cdim > 2 ? samples->nodal_arr_surf_z : 0
  };

  // Triple of the coordinate directions, for the frame of the interior nodes.
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    struct gkyl_gr_node_geom *node = gkyl_array_fetch(node_geom, loc);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_frame, loc);
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(up->geom, iter.idx);

    const double *samples_vol = gkyl_array_cfetch(samples->nodal_arr_vol, loc);
    for (int k = 0; k < num_nodes; ++k) {
      dg_gr_fluid_geom_metric_point(samples_vol, num_nodes, k, &node[k].metric);
      gkyl_gr_metric_point_slab(cdim, &node[k].metric);
      gkyl_gr_metric_point_face_frame(&node[k].metric, ex, ey, ez, &node[k].frame);
    }

    for (int d = 0; d < cdim; ++d) {
      const double *samples_d = gkyl_array_cfetch(samples_surf[d], loc);
      for (int k = 0; k < num_face_nodes; ++k) {
        struct gkyl_gr_metric_point metric_point;
        dg_gr_fluid_geom_metric_point(samples_d, num_face_nodes, k, &metric_point);
        gkyl_gr_metric_point_face_frame(
          &metric_point, flat->norm[d], flat->tau1[d], flat->tau2[d], &frame[d * num_face_nodes + k]
        );
      }
    }
    if (!center_frame) {
      continue;
    }
    // Frames of the cell center, with the triples of the lower faces in flat space.
    struct gkyl_gr_face_frame *frame_c = gkyl_array_fetch(center_frame, loc);
    double xc[GKYL_MAX_CDIM], xp[GKYL_MAX_CDIM];
    gkyl_rect_grid_cell_center(&up->grid, iter.idx, xc);
    if (up->c2p_func) {
      up->c2p_func(xc, xp, up->c2p_func_ctx);
    } else {
      gkyl_copy_double_arr(cdim, xc, xp);
    }
    double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
    gkyl_gr_spacetime_eval_metric_point(tm, xp, vals, &eval_ctx);
    struct gkyl_gr_metric_point metric_c;
    memcpy(&metric_c, vals, sizeof(metric_c));
    for (int d = 0; d < cdim; ++d) {
      gkyl_gr_metric_point_face_frame(
        &metric_c, flat->norm[d], flat->tau1[d], flat->tau2[d], &frame_c[d]
      );
    }
  }

  gkyl_surf_and_vol_node_arrays_release(samples);
}

void
gkyl_dg_gr_fluid_geom_release(struct gkyl_dg_gr_fluid_geom *up)
{
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(up->nodes);
  gkyl_wave_geom_release(up->geom);
  gkyl_free(up);
}
