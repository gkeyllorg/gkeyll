/* -*- c++ -*- */

extern "C" {
#include <gkyl_pkpm_coll_nu.h>
#include <gkyl_pkpm_coll_nu_priv.h>
#include <gkyl_util.h>
}

// One thread per configuration cell. The updater has no kernels, so its two constants are passed
// by value.
__global__ static void
pkpm_coll_nu_advance_spitzer_cu_kernel(
  int num_nodes, double vtsq_min, struct gkyl_range range, const struct gkyl_array *nu_ref,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc, idx);
    long loc = gkyl_range_idx(&range, idx);
    pkpm_coll_nu_spitzer_cell(
      num_nodes, vtsq_min, (const double *)gkyl_array_cfetch(nu_ref, loc),
      (const double *)gkyl_array_cfetch(prim_self, loc),
      (const double *)gkyl_array_cfetch(prim_other, loc), (double *)gkyl_array_fetch(nu, loc)
    );
  }
}

void
pkpm_coll_nu_advance_spitzer_cu(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  pkpm_coll_nu_advance_spitzer_cu_kernel<<<range->nblocks, range->nthreads>>>(
    up->num_nodes, up->vtsq_min, *range, nu_ref->on_dev, prim_self->on_dev, prim_other->on_dev,
    nu->on_dev
  );
}
