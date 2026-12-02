/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_pkpm_lbo_moms_priv.h>
#include <gkyl_util.h>
}

// One thread per configuration cell: it reads the lowest and the highest velocity cell of its
// column.
__global__ static void
gkyl_pkpm_lbo_moms_advance_cu_kernel(
  const struct gkyl_pkpm_lbo_moms *up, struct gkyl_range conf_range, struct gkyl_range phase_range,
  const struct gkyl_array *moms, const struct gkyl_array *fnodal, struct gkyl_array *prim_moms
)
{
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    idx[cdim] = phase_range.lower[cdim];
    long ploc_lower = gkyl_range_idx(&phase_range, idx);
    idx[cdim] = phase_range.upper[cdim];
    long ploc_upper = gkyl_range_idx(&phase_range, idx);
    pkpm_lbo_moms_cell(
      up, (const double *)gkyl_array_cfetch(moms, loc),
      (const double *)gkyl_array_cfetch(fnodal, ploc_lower),
      (const double *)gkyl_array_cfetch(fnodal, ploc_upper),
      (double *)gkyl_array_fetch(prim_moms, loc)
    );
  }
}

void
gkyl_pkpm_lbo_moms_advance_cu(
  const struct gkyl_pkpm_lbo_moms *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms,
  const struct gkyl_array *fnodal, struct gkyl_array *prim_moms
)
{
  gkyl_pkpm_lbo_moms_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, *phase_range, moms->on_dev, fnodal->on_dev, prim_moms->on_dev
  );
}

__global__ static void
pkpm_lbo_moms_set_cu_dev_ptrs(struct gkyl_pkpm_lbo_moms *up)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
}

struct gkyl_pkpm_lbo_moms *
gkyl_pkpm_lbo_moms_cu_dev_inew(const struct gkyl_pkpm_lbo_moms_inp *inp)
{
  struct gkyl_pkpm_lbo_moms *up = (struct gkyl_pkpm_lbo_moms *)gkyl_malloc(sizeof(*up));
  pkpm_lbo_moms_setup(up, inp);
  up->conf_to_nodal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_pkpm_lbo_moms *up_cu = (struct gkyl_pkpm_lbo_moms *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  pkpm_lbo_moms_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
