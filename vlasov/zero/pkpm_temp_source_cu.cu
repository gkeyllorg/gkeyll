/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_temp_source.h>
#include <gkyl_pkpm_temp_source_priv.h>
#include <gkyl_util.h>
}

// One thread per configuration cell.
__global__ static void
gkyl_pkpm_temp_source_advance_cu_kernel(
  const struct gkyl_pkpm_temp_source *up, struct gkyl_range conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, const struct gkyl_array *fluid,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array *shape_rate
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_temp_source_advance_cell(
      up, (const double *)gkyl_array_cfetch(rate, loc),
      (const double *)gkyl_array_cfetch(vtsq, loc), (const double *)gkyl_array_cfetch(fluid, loc),
      (double *)gkyl_array_fetch(rhs, loc), (double *)gkyl_array_fetch(cflrate, loc),
      (double *)gkyl_array_fetch(shape_rate, loc)
    );
  }
}

void
gkyl_pkpm_temp_source_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, const struct gkyl_array *fluid,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array *shape_rate
)
{
  gkyl_pkpm_temp_source_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, rate->on_dev, vtsq->on_dev, fluid->on_dev, rhs->on_dev,
    cflrate->on_dev, shape_rate->on_dev
  );
}

// One thread per configuration cell.
__global__ static void
gkyl_pkpm_temp_source_implicit_advance_cu_kernel(
  const struct gkyl_pkpm_temp_source *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, struct gkyl_array *fluid,
  struct gkyl_array *shape, struct gkyl_array *temp_ratio
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_temp_source_implicit_advance_cell(
      up, dt, (const double *)gkyl_array_cfetch(rate, loc),
      (const double *)gkyl_array_cfetch(vtsq, loc), (double *)gkyl_array_fetch(fluid, loc),
      (double *)gkyl_array_fetch(shape, loc), (double *)gkyl_array_fetch(temp_ratio, loc)
    );
  }
}

void
gkyl_pkpm_temp_source_implicit_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, struct gkyl_array *fluid,
  struct gkyl_array *shape, struct gkyl_array *temp_ratio
)
{
  gkyl_pkpm_temp_source_implicit_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, rate->on_dev, vtsq->on_dev, fluid->on_dev, shape->on_dev,
    temp_ratio->on_dev
  );
}

__global__ static void
pkpm_temp_source_set_cu_dev_ptrs(struct gkyl_pkpm_temp_source *up)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
}

struct gkyl_pkpm_temp_source *
gkyl_pkpm_temp_source_cu_dev_inew(const struct gkyl_pkpm_temp_source_inp *inp)
{
  struct gkyl_pkpm_temp_source *up = (struct gkyl_pkpm_temp_source *)gkyl_malloc(sizeof(*up));
  pkpm_temp_source_setup(up, inp);
  up->conf_to_nodal = 0;
  up->conf_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_pkpm_temp_source *up_cu =
    (struct gkyl_pkpm_temp_source *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  pkpm_temp_source_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
