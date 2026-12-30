#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_math.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_geom_priv.h>

static bool
wave_geom_is_cu_dev(const struct gkyl_wave_geom *wg)
{
  return GKYL_IS_CU_ALLOC(wg->flags);
}

void
gkyl_wave_geom_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wave_geom *wg = container_of(ref, struct gkyl_wave_geom, ref_count);
  gkyl_array_release(wg->geom);
  if (wave_geom_is_cu_dev(wg)) {
    gkyl_cu_free(wg->on_dev);
  }

  gkyl_free(wg);
}

// Mapping of a grid with mirror edges (see gkyl_wave_geom_inp).
struct wave_geom_mirror_map {
  int ndim; // Number of grid directions.
  evalf_t mapc2p; // Mapping of the grid.
  void *ctx; // Context of the mapping.
  bool is_mirror_edge[GKYL_MAX_CDIM][2]; // Mirror edges (lower, upper) of each direction.
  double edge[GKYL_MAX_CDIM][2]; // Computational coordinate of the edges of each direction.
  // Distance beyond an edge, in the computational coordinate, from which a point is beyond it: a
  // quarter of a cell. The nodes of the grid on an edge are within round-off of it, and the nodes
  // and the centres of the cells and faces beyond it are half a cell or more away.
  double margin[GKYL_MAX_CDIM];
  struct gkyl_vec3 point[GKYL_MAX_CDIM][2]; // A point of the plane of each mirror edge.
  struct gkyl_vec3 normal[GKYL_MAX_CDIM][2]; // Unit normal of the plane of each mirror edge.
};

// Position of a point of a grid with mirror edges (evalf_t; ctx is a wave_geom_mirror_map).
static void
wave_geom_mirror_mapc2p(double t, const double *xc, double *xp, void *ctx)
{
  const struct wave_geom_mirror_map *mm = ctx;
  int ndim = mm->ndim;
  double xin[GKYL_MAX_CDIM] = {0.0};
  bool is_beyond[GKYL_MAX_CDIM][2];
  for (int d = 0; d < ndim; ++d) {
    is_beyond[d][0] = mm->is_mirror_edge[d][0] && xc[d] < mm->edge[d][0] - mm->margin[d];
    is_beyond[d][1] = mm->is_mirror_edge[d][1] && xc[d] > mm->edge[d][1] + mm->margin[d];
    xin[d] = xc[d];
    for (int e = 0; e < 2; ++e) {
      if (is_beyond[d][e]) {
        xin[d] = 2.0 * mm->edge[d][e] - xc[d];
      }
    }
    // A point within round-off of a mirror edge is on it.
    if (mm->is_mirror_edge[d][0]) {
      xin[d] = fmax(xin[d], mm->edge[d][0]);
    }
    if (mm->is_mirror_edge[d][1]) {
      xin[d] = fmin(xin[d], mm->edge[d][1]);
    }
  }
  mm->mapc2p(t, xin, xp, mm->ctx);
  for (int d = 0; d < ndim; ++d) {
    for (int e = 0; e < 2; ++e) {
      if (is_beyond[d][e]) {
        const double *point = mm->point[d][e].x, *normal = mm->normal[d][e].x;
        double dist = 0.0;
        for (int i = 0; i < ndim; ++i) {
          dist += (xp[i] - point[i]) * normal[i];
        }
        for (int i = 0; i < ndim; ++i) {
          xp[i] -= 2.0 * dist * normal[i];
        }
      }
    }
  }
}

// Set the mapping of a grid with mirror edges: the plane of each mirror edge is the one through
// the images of the corners of the edge. Exits if the mapping takes a node of the edge off that
// plane by more than 1e-10 of the extent of the edge.
static void
wave_geom_mirror_map_init(struct wave_geom_mirror_map *mm, const struct gkyl_wave_geom_inp *inp)
{
  const struct gkyl_rect_grid *grid = inp->grid;
  int ndim = grid->ndim;
  mm->ndim = ndim;
  mm->mapc2p = inp->mapc2p;
  mm->ctx = inp->ctx;
  for (int d = 0; d < ndim; ++d) {
    mm->edge[d][0] = grid->lower[d];
    mm->edge[d][1] = grid->upper[d];
    mm->margin[d] = 0.25 * grid->dx[d];
    mm->is_mirror_edge[d][0] = inp->is_mirror_edge[d][0];
    mm->is_mirror_edge[d][1] = inp->is_mirror_edge[d][1];
  }

  for (int d = 0; d < ndim; ++d) {
    for (int e = 0; e < 2; ++e) {
      if (!mm->is_mirror_edge[d][e]) {
        continue;
      }
      // Nodes of the edge: one index in the direction of the edge, the nodes of the grid in the
      // other directions.
      int node_lower[GKYL_MAX_CDIM], node_upper[GKYL_MAX_CDIM];
      for (int i = 0; i < ndim; ++i) {
        node_lower[i] = 0;
        node_upper[i] = i == d ? 0 : grid->cells[i];
      }
      struct gkyl_range node_range;
      gkyl_range_init(&node_range, ndim, node_lower, node_upper);

      // Tangents of the plane: from the first corner of the edge to the corner at the other end
      // of each other direction; the directions the grid does not have complete the triad.
      double xc[GKYL_MAX_CDIM] = {0.0};
      for (int i = 0; i < ndim; ++i) {
        xc[i] = i == d ? mm->edge[d][e] : grid->lower[i];
      }
      struct gkyl_vec3 point = gkyl_vec3_zeros();
      inp->mapc2p(0.0, xc, point.x, inp->ctx);
      struct gkyl_vec3 tangents[2] = {gkyl_vec3_new(0.0, 1.0, 0.0), gkyl_vec3_new(0.0, 0.0, 1.0)};
      int num_tangents = 0;
      for (int i = 0; i < ndim; ++i) {
        if (i != d) {
          xc[i] = grid->upper[i];
          struct gkyl_vec3 corner = gkyl_vec3_zeros();
          inp->mapc2p(0.0, xc, corner.x, inp->ctx);
          tangents[num_tangents++] = gkyl_vec3_sub(corner, point);
          xc[i] = grid->lower[i];
        }
      }
      mm->normal[d][e] = gkyl_vec3_norm(gkyl_vec3_cross(tangents[0], tangents[1]));
      mm->point[d][e] = point;

      double max_dist = 0.0, max_extent = 0.0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &node_range);
      while (gkyl_range_iter_next(&iter)) {
        for (int i = 0; i < ndim; ++i) {
          xc[i] = i == d ? mm->edge[d][e] : grid->lower[i] + iter.idx[i] * grid->dx[i];
        }
        struct gkyl_vec3 node = gkyl_vec3_zeros();
        inp->mapc2p(0.0, xc, node.x, inp->ctx);
        struct gkyl_vec3 offset = gkyl_vec3_sub(node, point);
        max_dist = fmax(max_dist, fabs(gkyl_vec3_dot(offset, mm->normal[d][e])));
        max_extent = fmax(max_extent, gkyl_vec3_len(offset));
      }
      if (!(max_dist <= 1.0e-10 * max_extent)) {
        gkyl_exit("gkyl_wave_geom_inew: mapc2p does not map a mirror edge of the grid to a plane.");
      }
    }
  }
}

struct gkyl_wave_geom *
gkyl_wave_geom_new(
  const struct gkyl_rect_grid *grid, struct gkyl_range *range, evalf_t mapc2p, void *ctx,
  bool use_gpu
)
{
  return gkyl_wave_geom_inew(&(struct gkyl_wave_geom_inp){
    .grid = grid,
    .range = range,
    .mapc2p = mapc2p,
    .ctx = ctx,
    .use_gpu = use_gpu,
  });
}

struct gkyl_wave_geom *
gkyl_wave_geom_inew(const struct gkyl_wave_geom_inp *inp)
{
  const struct gkyl_rect_grid *grid = inp->grid;
  struct gkyl_range *range = inp->range;
  evalf_t mapc2p = inp->mapc2p;
  void *ctx = inp->ctx;

  // Without a mapping the positions beyond a mirror edge are already the mirror images.
  struct wave_geom_mirror_map mirror_map;
  bool has_mirror_edge = false;
  for (int d = 0; d < grid->ndim; ++d) {
    has_mirror_edge = has_mirror_edge || inp->is_mirror_edge[d][0] || inp->is_mirror_edge[d][1];
  }
  if (mapc2p && has_mirror_edge) {
    wave_geom_mirror_map_init(&mirror_map, inp);
    mapc2p = wave_geom_mirror_mapc2p;
    ctx = &mirror_map;
  }

  // The frames of a spacetime are set on the host only.
  assert(!(inp->use_gpu && inp->spacetime));
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_wave_geom_cu_dev_new(grid, range, mapc2p, ctx);
  }
#endif

  struct gkyl_wave_geom *wg = gkyl_malloc(sizeof(struct gkyl_wave_geom));

  wg->range = *range;
  wg->geom = gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_cell_geom), range->volume);

  double xc[GKYL_MAX_CDIM];

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    gkyl_rect_grid_cell_center(grid, iter.idx, xc);

    struct gkyl_wave_cell_geom *geo = gkyl_array_fetch(wg->geom, gkyl_range_idx(range, iter.idx));

    // compute geometry based on grid dimensions
    switch (grid->ndim) {
      case 1:
        calc_geom_1d(grid->dx, xc, mapc2p ? mapc2p : nomapc2p, ctx, geo);
        break;

      case 2:
        calc_geom_2d(grid->dx, xc, mapc2p ? mapc2p : nomapc2p, ctx, geo);
        break;

      case 3:
        calc_geom_3d(grid->dx, xc, mapc2p ? mapc2p : nomapc2p, ctx, geo);
        break;
    };

    if (inp->spacetime) {
      wave_geom_set_spacetime_frames(
        grid->ndim, grid->dx, xc, mapc2p ? mapc2p : nomapc2p, ctx, inp->spacetime,
        inp->use_excision, geo
      );
    }
  }

  wg->flags = 0;
  GKYL_CLEAR_CU_ALLOC(wg->flags);
  wg->ref_count = gkyl_ref_count_init(gkyl_wave_geom_free);
  wg->on_dev = wg; // CPU eqn obj points to itself

  return wg;
}

struct gkyl_wave_geom *
gkyl_wave_geom_acquire(const struct gkyl_wave_geom *wg)
{
  gkyl_ref_count_inc(&wg->ref_count);
  return (struct gkyl_wave_geom *)wg;
}

void
gkyl_wave_geom_release(const struct gkyl_wave_geom *wg)
{
  gkyl_ref_count_dec(&wg->ref_count);
}
