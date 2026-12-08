/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_limiter_ghost_priv.h>
}

// One thread per ghost cell of the edge.
__global__ static void
gkyl_dg_limiter_ghost_advance_cu_kernel(
  const struct gkyl_dg_limiter_ghost *up, struct gkyl_range ghost_r, struct gkyl_array *state
)
{
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ghost_r.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&ghost_r, linc, gidx);
    dg_limiter_ghost_cell(up, gidx, state);
  }
}

void
gkyl_dg_limiter_ghost_advance_cu(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state)
{
  int nblocks = up->ghost_r.nblocks, nthreads = up->ghost_r.nthreads;
  gkyl_dg_limiter_ghost_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, up->ghost_r, state->on_dev
  );
}

struct gkyl_dg_limiter_ghost *
gkyl_dg_limiter_ghost_cu_dev_inew(const struct gkyl_dg_limiter_ghost_inp *inp)
{
  struct gkyl_dg_limiter_ghost *up = (struct gkyl_dg_limiter_ghost *)gkyl_malloc(sizeof(*up));
  dg_limiter_ghost_set(up, inp);

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  struct gkyl_dg_limiter_ghost *up_cu =
    (struct gkyl_dg_limiter_ghost *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  up->on_dev = up_cu;
  return up;
}
