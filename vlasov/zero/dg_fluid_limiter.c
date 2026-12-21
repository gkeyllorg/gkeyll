#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_fluid_limiter_priv.h>

struct gkyl_dg_fluid_limiter *
gkyl_dg_fluid_limiter_inew(const struct gkyl_dg_fluid_limiter_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_fluid_limiter_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_fluid_limiter *up = gkyl_malloc(sizeof(*up));
  dg_fluid_limiter_set(up, inp);
  dg_fluid_limiter_set_kernels(up);
  up->mask = inp->mask ? gkyl_dg_array_mask_acquire(inp->mask) :
                         gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
                           .type = GKYL_DG_ARRAY_MASK_NONE,
                           .default_value = true,
                         });
  up->phys = up->frame ?
               gkyl_array_new(GKYL_DOUBLE, up->num_equations * up->num_nodes, inp->range->volume) :
               0;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_fluid_limiter_slope(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
)
{
  assert(up->frame);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_fluid_limiter_slope_cu(up, conf_range, num_ghost, ghost, fluid);
  }
#endif
  // The physical state, in the cells of the limiter and their neighbors that hold a state.
  struct gkyl_range ext_range;
  dg_fluid_limiter_ext_range(conf_range, &ext_range);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ext_range);
  while (gkyl_range_iter_next(&iter)) {
    if (!up->excision_is_held && !gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(conf_range, iter.idx);
    dg_fluid_limiter_phys_cell(
      up, loc, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(up->phys, loc)
    );
  }
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(ghost[i], up->phys);
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    dg_fluid_limiter_slope_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_fluid_limiter_positivity(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid,
  struct gkyl_array *count
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_fluid_limiter_positivity_cu(up, conf_range, fluid, count);
  }
#endif
  double no_count[3] = {0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      continue;
    }
    double *count_c = count ? gkyl_array_fetch(count, gkyl_range_idx(conf_range, iter.idx)) :
                              no_count;
    up->positivity(up, conf_range, iter.idx, fluid, count_c);
  }
}

void
gkyl_dg_fluid_limiter_release(struct gkyl_dg_fluid_limiter *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_dg_array_mask_release(up->mask);
  gkyl_array_release(up->face);
  gkyl_array_release(up->geom);
  if (up->frame) {
    gkyl_array_release(up->frame);
    gkyl_array_release(up->phys);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_fluid_limiter *
gkyl_dg_fluid_limiter_cu_dev_inew(const struct gkyl_dg_fluid_limiter_inp *inp)
{
  assert(false);
  return 0;
}

#endif
