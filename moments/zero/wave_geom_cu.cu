/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_math.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_geom_priv.h>
}

#include <cassert>

/**
 * Make the host object of a device geometry and its copy on the device.
 *
 * @param range Range of the geometry.
 * @param geom Geometry in each cell, on the device (NULL for none).
 * @param dir_geom Geometry in each cell along each direction, on the device (NULL for none).
 * @return Host object of the device geometry. It owns the arrays.
 */
static struct gkyl_wave_geom *
wave_geom_cu_dev_wrap(
  const struct gkyl_range *range, struct gkyl_array *geom, struct gkyl_array *const *dir_geom
)
{
  struct gkyl_wave_geom *wg = (struct gkyl_wave_geom *)gkyl_malloc(sizeof(struct gkyl_wave_geom));
  wg->range = *range;
  wg->flags = 0;
  GKYL_SET_CU_ALLOC(wg->flags);
  wg->ref_count = gkyl_ref_count_init(gkyl_wave_geom_free);

  // The copy on the device points to the arrays on the device.
  wg->geom = geom ? geom->on_dev : 0;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    wg->dir_geom[d] = dir_geom[d] ? dir_geom[d]->on_dev : 0;
  }
  struct gkyl_wave_geom *wg_cu =
    (struct gkyl_wave_geom *)gkyl_cu_malloc(sizeof(struct gkyl_wave_geom));
  gkyl_cu_memcpy(wg_cu, wg, sizeof(struct gkyl_wave_geom), GKYL_CU_MEMCPY_H2D);
  wg->on_dev = wg_cu;

  // The host object points to the host side of the arrays.
  wg->geom = geom;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    wg->dir_geom[d] = dir_geom[d];
  }
  return wg;
}

// CPU interface to create and track a GPU object
struct gkyl_wave_geom *
gkyl_wave_geom_cu_dev_new(
  const struct gkyl_rect_grid *grid, struct gkyl_range *range, evalf_t mapc2p, void *ctx
)
{
  // Copy the geometry of a host object to the device.
  struct gkyl_wave_geom *wg_ho = gkyl_wave_geom_new(grid, range, mapc2p, ctx, false);
  struct gkyl_array *geom_dev =
    gkyl_array_cu_dev_new(GKYL_USER, sizeof(struct gkyl_wave_cell_geom), range->volume);
  gkyl_array_copy(geom_dev, wg_ho->geom);
  gkyl_wave_geom_release(wg_ho);

  struct gkyl_array *no_dir_geom[GKYL_MAX_CDIM] = {};
  return wave_geom_cu_dev_wrap(range, geom_dev, no_dir_geom);
}

struct gkyl_wave_geom *
gkyl_wave_geom_dir_cu_dev_new(
  const struct gkyl_rect_grid *grid, struct gkyl_range *range, evalf_t mapc2p, void *ctx
)
{
  // Collect the geometry of a host object by direction and copy it to the device.
  struct gkyl_wave_geom *wg_ho = gkyl_wave_geom_new(grid, range, mapc2p, ctx, false);
  struct gkyl_array *dir_geom_dev[GKYL_MAX_CDIM] = {};
  for (int dir = 0; dir < grid->ndim; ++dir) {
    struct gkyl_array *dir_geom =
      gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_dir_geom), range->volume);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, range);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg_ho, iter.idx);
      struct gkyl_wave_dir_geom *dg =
        (struct gkyl_wave_dir_geom *)gkyl_array_fetch(dir_geom, gkyl_range_idx(range, iter.idx));
      dg->kappa = cg->kappa;
      dg->kappa_lo = cg->kappa;
      if (iter.idx[dir] > range->lower[dir]) {
        int idx_lo[GKYL_MAX_DIM];
        gkyl_copy_int_arr(range->ndim, iter.idx, idx_lo);
        idx_lo[dir] -= 1;
        dg->kappa_lo = gkyl_wave_geom_get(wg_ho, idx_lo)->kappa;
      }
      dg->lenr = cg->lenr[dir];
      for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
        dg->norm[d] = cg->norm[dir][d];
        dg->tau1[d] = cg->tau1[dir][d];
        dg->tau2[d] = cg->tau2[dir][d];
      }
    }
    dir_geom_dev[dir] =
      gkyl_array_cu_dev_new(GKYL_USER, sizeof(struct gkyl_wave_dir_geom), range->volume);
    gkyl_array_copy(dir_geom_dev[dir], dir_geom);
    gkyl_array_release(dir_geom);
  }
  gkyl_wave_geom_release(wg_ho);

  return wave_geom_cu_dev_wrap(range, 0, dir_geom_dev);
}
