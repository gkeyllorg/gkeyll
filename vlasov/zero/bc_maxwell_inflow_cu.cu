/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_bc_maxwell_inflow.h>
#include <gkyl_bc_maxwell_inflow_priv.h>
#include <gkyl_util.h>
}

// One thread per ghost cell.
__global__ static void
gkyl_bc_maxwell_inflow_advance_cu_kernel(
  const struct gkyl_bc_maxwell_inflow *up, struct gkyl_array *em
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < up->ghost_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&up->ghost_range, linc, idx);
    long loc = gkyl_range_idx(&up->ghost_range, idx);
    // the boundary cell next to the ghost cell
    idx[up->dir] -= up->sign;
    long loc_skin = gkyl_range_idx(&up->ghost_range, idx);
    bc_maxwell_inflow_cell(
      up, (const double *)gkyl_array_cfetch(up->held, loc),
      (const double *)gkyl_array_cfetch(em, loc_skin), (double *)gkyl_array_fetch(em, loc)
    );
  }
}

void
gkyl_bc_maxwell_inflow_advance_cu(const struct gkyl_bc_maxwell_inflow *up, struct gkyl_array *em)
{
  gkyl_bc_maxwell_inflow_advance_cu_kernel<<<up->ghost_range.nblocks, up->ghost_range.nthreads>>>(
    up->on_dev, em->on_dev
  );
}

struct gkyl_bc_maxwell_inflow *
gkyl_bc_maxwell_inflow_cu_dev_inew(const struct gkyl_bc_maxwell_inflow_inp *inp)
{
  struct gkyl_bc_maxwell_inflow *up = (struct gkyl_bc_maxwell_inflow *)gkyl_malloc(sizeof(*up));
  bc_maxwell_inflow_setup(up, inp);
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointer of the held field; the basis given is already the
  // one on the device. The host object keeps the handle of the field it acquired.
  struct gkyl_bc_maxwell_inflow up_dev = *up;
  up_dev.held = up->held->on_dev;
  struct gkyl_bc_maxwell_inflow *up_cu =
    (struct gkyl_bc_maxwell_inflow *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);

  up->on_dev = up_cu;
  return up;
}
