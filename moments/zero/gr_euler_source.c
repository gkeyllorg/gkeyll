#include <gkyl_alloc.h>
#include <gkyl_gr_euler_source.h>
#include <gkyl_gr_euler_source_priv.h>

struct gkyl_gr_euler_source {
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  struct sr_euler_eos eos; // Equation of state.
  struct gkyl_array *metric; // Metric and its gradient at the cell centres.
  struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

gkyl_gr_euler_source *
gkyl_gr_euler_source_inew(const struct gkyl_gr_euler_source_inp *inp)
{
  gkyl_gr_euler_source *up = gkyl_malloc(sizeof(*up));
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  up->eos = container_of(inp->equation, struct wv_sr_euler, eqn)->eos;
  up->mask = inp->mask ? gkyl_array_acquire(inp->mask) : 0;
  up->metric = gkyl_array_new(GKYL_USER, sizeof(struct gkyl_gr_metric_point), up->range_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    double xc[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    inp->spacetime->metric_point_func(
      inp->spacetime, 0.0, xc[0], xc[1], xc[2], gkyl_array_fetch(up->metric, loc)
    );
  }
  return up;
}

void
gkyl_gr_euler_source_advance(const gkyl_gr_euler_source *up, double dt, struct gkyl_array *fluid)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    gr_euler_source_step(
      &up->eos, gkyl_array_cfetch(up->metric, loc), dt, gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_gr_euler_source_release(gkyl_gr_euler_source *up)
{
  gkyl_array_release(up->metric);
  if (up->mask) {
    gkyl_array_release(up->mask);
  }
  gkyl_free(up);
}
