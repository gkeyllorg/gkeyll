#include <gkyl_alloc.h>
#include <gkyl_gr_mhd_source.h>
#include <gkyl_gr_mhd_source_priv.h>
#include <gkyl_wv_mhd.h>

struct gkyl_gr_mhd_source {
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  struct gkyl_wv_eqn *equation; // GR MHD equation object (host copy).
  struct gkyl_array *cells; // Metric, its gradient and its frame at the cell centres.
  struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

gkyl_gr_mhd_source *
gkyl_gr_mhd_source_inew(const struct gkyl_gr_mhd_source_inp *inp)
{
  if (inp->equation->type != GKYL_EQN_GR_MHD) {
    gkyl_exit("gkyl_gr_mhd_source_inew: the equation is not gkyl_wv_gr_mhd.");
  }
  gkyl_gr_mhd_source *up = gkyl_malloc(sizeof(*up));
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  up->equation = gkyl_wv_eqn_acquire(inp->equation);
  up->mask = inp->mask ? gkyl_array_acquire(inp->mask) : 0;
  up->cells = gkyl_array_new(GKYL_USER, sizeof(struct gr_mhd_source_cell), up->range_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    double xc[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    struct gr_mhd_source_cell *cell = gkyl_array_fetch(up->cells, loc);
    inp->spacetime->metric_point_func(inp->spacetime, 0.0, xc[0], xc[1], xc[2], &cell->mp);
    gkyl_gr_metric_point_slab(inp->grid->ndim, &cell->mp);
    gr_mhd_frame_from_metric(&cell->mp, &cell->frame);
    // Lapse and shift at the centres of the faces, where the wave geometry takes the metric.
    for (int d = 0; d < 3; ++d) {
      cell->dlapse_face[d] = 0.0;
      for (int i = 0; i < 3; ++i) {
        cell->dshift_face[d][i] = 0.0;
      }
      if (d < inp->grid->ndim) {
        double xl[3] = {xc[0], xc[1], xc[2]}, xu[3] = {xc[0], xc[1], xc[2]};
        xl[d] -= 0.5 * inp->grid->dx[d];
        xu[d] += 0.5 * inp->grid->dx[d];
        struct gkyl_gr_metric_point ml, mu;
        gkyl_gr_spacetime_metric_point(inp->spacetime, 0.0, xl[0], xl[1], xl[2], &ml);
        gkyl_gr_spacetime_metric_point(inp->spacetime, 0.0, xu[0], xu[1], xu[2], &mu);
        cell->dlapse_face[d] = (mu.lapse - ml.lapse) / inp->grid->dx[d];
        for (int i = 0; i < 3; ++i) {
          cell->dshift_face[d][i] = (mu.shift[i] - ml.shift[i]) / inp->grid->dx[d];
        }
      }
    }
    cell->has_source = false;
    for (int d = 0; d < 3; ++d) {
      bool nonzero = cell->dlapse_face[d] != 0.0 || cell->mp.dlapse[d] != 0.0;
      for (int i = 0; i < 3; ++i) {
        nonzero = nonzero || cell->dshift_face[d][i] != 0.0 || cell->mp.dshift[d][i] != 0.0;
        for (int j = 0; j < 3; ++j) {
          nonzero = nonzero || cell->mp.dmetric[d][i][j] != 0.0;
        }
      }
      cell->has_source = cell->has_source || nonzero;
    }
  }
  return up;
}

void
gkyl_gr_mhd_source_advance(const gkyl_gr_mhd_source *up, double dt, struct gkyl_array *fluid)
{
  const struct wv_gr_mhd *gr = container_of(up->equation, struct wv_gr_mhd, sr.eqn);
  const struct sr_euler_eos *eos = &gr->sr.eos;
  // The speed of the correction of this step (the app may set it each step).
  double ch = sr_mhd_flux_ch(&gr->sr);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    const struct gr_mhd_source_cell *cell = gkyl_array_cfetch(up->cells, loc);
    if (cell->has_source) {
      gr_mhd_source_step(eos, ch, cell, dt, gkyl_array_fetch(fluid, loc));
    }
  }
}

void
gkyl_gr_mhd_source_release(gkyl_gr_mhd_source *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_array_release(up->cells);
  if (up->mask) {
    gkyl_array_release(up->mask);
  }
  gkyl_free(up);
}
