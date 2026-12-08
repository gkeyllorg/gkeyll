#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_limiter_ghost_priv.h>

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

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_limiter_ghost_advance(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(state)) {
    gkyl_dg_limiter_ghost_advance_cu(up, state);
    return;
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    dg_limiter_ghost_cell(up, iter.idx, state);
  }
}

void
gkyl_dg_limiter_ghost_release(struct gkyl_dg_limiter_ghost *up)
{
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

void
gkyl_dg_limiter_ghost_advance_cu(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
  assert(false);
}

#endif
