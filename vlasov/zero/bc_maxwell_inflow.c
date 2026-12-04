#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_bc_maxwell_inflow.h>
#include <gkyl_bc_maxwell_inflow_priv.h>

void
bc_maxwell_inflow_setup(
  struct gkyl_bc_maxwell_inflow *up, const struct gkyl_bc_maxwell_inflow_inp *inp
)
{
  assert(inp->ghost_range->lower[inp->dir] == inp->ghost_range->upper[inp->dir]);
  assert(inp->held->ncomp % 8 == 0);
  up->dir = inp->dir;
  up->sign = inp->edge == GKYL_UPPER_EDGE ? 1 : -1;
  up->light_speed = inp->light_speed;
  up->num_basis = inp->held->ncomp / 8;
  up->basis = inp->basis;
  up->ghost_range = *inp->ghost_range;
  up->held = gkyl_array_acquire(inp->held);
}

struct gkyl_bc_maxwell_inflow *
gkyl_bc_maxwell_inflow_inew(const struct gkyl_bc_maxwell_inflow_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_bc_maxwell_inflow_cu_dev_inew(inp);
  }
#endif
  struct gkyl_bc_maxwell_inflow *up = gkyl_malloc(sizeof(*up));
  bc_maxwell_inflow_setup(up, inp);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_bc_maxwell_inflow_advance(const struct gkyl_bc_maxwell_inflow *up, struct gkyl_array *em)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_bc_maxwell_inflow_advance_cu(up, em);
  }
#endif
  // the boundary cell next to a ghost cell
  int shift = -up->sign;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->ghost_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->ghost_range, iter.idx);
    int idx_skin[GKYL_MAX_DIM];
    for (int d = 0; d < up->ghost_range.ndim; ++d) {
      idx_skin[d] = iter.idx[d];
    }
    idx_skin[up->dir] += shift;
    long loc_skin = gkyl_range_idx(&up->ghost_range, idx_skin);
    bc_maxwell_inflow_cell(
      up, gkyl_array_cfetch(up->held, loc), gkyl_array_cfetch(em, loc_skin),
      gkyl_array_fetch(em, loc)
    );
  }
}

void
gkyl_bc_maxwell_inflow_release(struct gkyl_bc_maxwell_inflow *up)
{
  gkyl_array_release((struct gkyl_array *)up->held);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_bc_maxwell_inflow *
gkyl_bc_maxwell_inflow_cu_dev_inew(const struct gkyl_bc_maxwell_inflow_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_bc_maxwell_inflow_advance_cu(const struct gkyl_bc_maxwell_inflow *up, struct gkyl_array *em)
{
  assert(false);
}

#endif
