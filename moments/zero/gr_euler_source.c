#include <gkyl_alloc.h>
#include <gkyl_gr_euler_source.h>
#include <gkyl_gr_euler_source_priv.h>

// Step of the source in one cell.
typedef void (*gr_euler_source_step_t)(
  const gkyl_gr_euler_source *up, const struct gkyl_gr_metric_point *mp, double dt, double *q
);

struct gkyl_gr_euler_source {
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  struct sr_euler_eos eos; // Equation of state (GKYL_EQN_GR_EULER).
  double gas_gamma; // Adiabatic index (GKYL_EQN_GR_ULTRA_REL_EULER).
  gr_euler_source_step_t step; // Step of the source in one cell, for the state of the equation.
  struct gkyl_array *metric; // Metric and its gradient at the cell centres.
  struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

// State sqrt(gamma) [D, S_i, tau].
static void
gr_euler_source_step_gr_euler(
  const gkyl_gr_euler_source *up, const struct gkyl_gr_metric_point *mp, double dt, double *q
)
{
  gr_euler_source_step(&up->eos, mp, dt, q);
}

// State sqrt(gamma) [E, S_i].
static void
gr_euler_source_step_gr_ultra_rel_euler(
  const gkyl_gr_euler_source *up, const struct gkyl_gr_metric_point *mp, double dt, double *q
)
{
  gr_euler_source_ultra_rel_step(up->gas_gamma, mp, dt, q);
}

gkyl_gr_euler_source *
gkyl_gr_euler_source_inew(const struct gkyl_gr_euler_source_inp *inp)
{
  gkyl_gr_euler_source *up = gkyl_malloc(sizeof(*up));
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  // The base of each general relativistic object is its special relativistic object.
  if (inp->equation->type == GKYL_EQN_GR_EULER) {
    up->eos = container_of(inp->equation, struct wv_sr_euler, eqn)->eos;
    up->gas_gamma = 0.0;
    up->step = gr_euler_source_step_gr_euler;
  } else if (inp->equation->type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    up->eos = (struct sr_euler_eos){0};
    up->gas_gamma = container_of(inp->equation, struct wv_sr_ultra_rel_euler, eqn)->gas_gamma;
    up->step = gr_euler_source_step_gr_ultra_rel_euler;
  } else {
    gkyl_exit("gkyl_gr_euler_source_inew: the equation is neither gkyl_wv_gr_euler nor "
              "gkyl_wv_gr_ultra_rel_euler.");
  }
  up->mask = inp->mask ? gkyl_array_acquire(inp->mask) : 0;
  up->metric = gkyl_array_new(GKYL_USER, sizeof(struct gkyl_gr_metric_point), up->range_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    double xc[3] = {0.0, 0.0, 0.0}, xp[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    if (inp->mapc2p) {
      inp->mapc2p(0.0, xc, xp, inp->c2p_ctx);
    } else {
      gkyl_copy_double_arr(3, xc, xp);
    }
    struct gkyl_gr_metric_point *mp = gkyl_array_fetch(up->metric, loc);
    inp->spacetime->metric_point_func(inp->spacetime, 0.0, xp[0], xp[1], xp[2], mp);
    gkyl_gr_metric_point_slab(inp->grid->ndim, mp);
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
    up->step(up, gkyl_array_cfetch(up->metric, loc), dt, gkyl_array_fetch(fluid, loc));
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
