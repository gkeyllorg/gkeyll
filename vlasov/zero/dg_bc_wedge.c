#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_dg_bc_wedge_priv.h>

// Rotate the vectors in the ghost cells of a host state.
static void
dg_bc_wedge_advance_ho(const struct gkyl_dg_bc_wedge *up, struct gkyl_array *state)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    dg_bc_wedge_cell(up, iter.idx, state);
  }
}

struct gkyl_dg_bc_wedge *
gkyl_dg_bc_wedge_inew(const struct gkyl_dg_bc_wedge_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_bc_wedge_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_bc_wedge *up = gkyl_malloc(sizeof(*up));
  dg_bc_wedge_set(up, inp);
  up->advance = dg_bc_wedge_advance_ho;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_bc_wedge_advance(const struct gkyl_dg_bc_wedge *up, struct gkyl_array *state)
{
  up->advance(up, state);
}

void
gkyl_dg_bc_wedge_release(struct gkyl_dg_bc_wedge *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_bc_wedge *
gkyl_dg_bc_wedge_cu_dev_inew(const struct gkyl_dg_bc_wedge_inp *inp)
{
  assert(false);
  return 0;
}

#endif
