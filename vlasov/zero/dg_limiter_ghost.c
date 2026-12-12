#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_limiter_ghost_priv.h>

// Ghost averages of a host state, component by component.
static void
dg_limiter_ghost_advance_ho(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    dg_limiter_ghost_cell(up, iter.idx, state);
  }
}

// Ghost averages of a host state at a wall of a mapped grid.
static void
dg_limiter_ghost_advance_wall_ho(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    dg_limiter_ghost_wall_cell(up, iter.idx, state);
  }
}

struct gkyl_dg_limiter_ghost *
gkyl_dg_limiter_ghost_inew(const struct gkyl_dg_limiter_ghost_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_limiter_ghost_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_limiter_ghost *up = gkyl_malloc(sizeof(*up));
  dg_limiter_ghost_set(up, inp);
  up->advance = up->wall_geom ? dg_limiter_ghost_advance_wall_ho : dg_limiter_ghost_advance_ho;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_limiter_ghost_advance(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
  up->advance(up, state);
}

void
gkyl_dg_limiter_ghost_release(struct gkyl_dg_limiter_ghost *up)
{
  if (up->wall_geom) {
    gkyl_wave_geom_release(up->wall_geom);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_limiter_ghost *
gkyl_dg_limiter_ghost_cu_dev_inew(const struct gkyl_dg_limiter_ghost_inp *inp)
{
  assert(false);
  return 0;
}

#endif
