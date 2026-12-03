/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_bgk_collisions.h>
#include <gkyl_pkpm_bgk_collisions_priv.h>
#include <gkyl_util.h>
}

// One thread per phase-space cell.
__global__ static void
gkyl_pkpm_bgk_collisions_advance_cu_kernel(
  const struct gkyl_pkpm_bgk_collisions *up, struct gkyl_range conf_range,
  struct gkyl_range vel_range, struct gkyl_range phase_range, const struct gkyl_array *rate,
  const struct gkyl_array *jacob, const struct gkyl_array *f_lte, const struct gkyl_array *f,
  struct gkyl_array *rhs, struct gkyl_array *cflrate
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < phase_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc, idx);
    long ploc = gkyl_range_idx(&phase_range, idx);
    long cloc = gkyl_range_idx(&conf_range, idx);
    long vloc = gkyl_range_idx(&vel_range, &idx[up->cdim]);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, cloc);
    pkpm_bgk_collisions_advance_cell(
      up, (const double *)gkyl_array_cfetch(rate, cloc), jacob_d[0],
      (const double *)gkyl_array_cfetch(f_lte, vloc), (const double *)gkyl_array_cfetch(f, ploc),
      (double *)gkyl_array_fetch(rhs, ploc), (double *)gkyl_array_fetch(cflrate, ploc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *rate, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  const struct gkyl_array *f, struct gkyl_array *rhs, struct gkyl_array *cflrate
)
{
  gkyl_pkpm_bgk_collisions_advance_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *vel_range, *phase_range, rate->on_dev, jacob->on_dev, f_lte->on_dev,
    f->on_dev, rhs->on_dev, cflrate->on_dev
  );
}

// One thread per phase-space cell.
__global__ static void
gkyl_pkpm_bgk_collisions_implicit_advance_cu_kernel(
  const struct gkyl_pkpm_bgk_collisions *up, struct gkyl_range conf_range,
  struct gkyl_range vel_range, struct gkyl_range phase_range, const struct gkyl_array *shape,
  const struct gkyl_array *jacob, const struct gkyl_array *f_lte, struct gkyl_array *f
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < phase_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc, idx);
    long ploc = gkyl_range_idx(&phase_range, idx);
    long cloc = gkyl_range_idx(&conf_range, idx);
    long vloc = gkyl_range_idx(&vel_range, &idx[up->cdim]);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, cloc);
    pkpm_bgk_collisions_implicit_advance_cell(
      up, (const double *)gkyl_array_cfetch(shape, cloc), jacob_d[0],
      (const double *)gkyl_array_cfetch(f_lte, vloc), (double *)gkyl_array_fetch(f, ploc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_implicit_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *shape, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  struct gkyl_array *f
)
{
  gkyl_pkpm_bgk_collisions_implicit_advance_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *vel_range, *phase_range, shape->on_dev, jacob->on_dev, f_lte->on_dev,
    f->on_dev
  );
}

// One thread per configuration cell; the optional arrays are NULL when absent.
__global__ static void
gkyl_pkpm_bgk_collisions_shape_cu_kernel(
  int num_nodes, struct gkyl_range conf_range, double dt, const struct gkyl_array *rate,
  const struct gkyl_array *rate_other, const struct gkyl_array *temp_ratio,
  const struct gkyl_array *temp_ratio_other, struct gkyl_array *shape
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_bgk_collisions_shape_cell(
      num_nodes, dt, (const double *)gkyl_array_cfetch(rate, loc),
      rate_other ? (const double *)gkyl_array_cfetch(rate_other, loc) : 0,
      temp_ratio ? (const double *)gkyl_array_cfetch(temp_ratio, loc) : 0,
      temp_ratio_other ? (const double *)gkyl_array_cfetch(temp_ratio_other, loc) : 0,
      (double *)gkyl_array_fetch(shape, loc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_shape_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *rate_other,
  const struct gkyl_array *temp_ratio, const struct gkyl_array *temp_ratio_other,
  struct gkyl_array *shape
)
{
  gkyl_pkpm_bgk_collisions_shape_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, *conf_range, dt, rate->on_dev, rate_other ? rate_other->on_dev : 0,
    temp_ratio ? temp_ratio->on_dev : 0, temp_ratio_other ? temp_ratio_other->on_dev : 0,
    shape->on_dev
  );
}

__global__ static void
pkpm_bgk_collisions_set_cu_dev_ptrs(struct gkyl_pkpm_bgk_collisions *up)
{
  int cdim = up->cdim, vdim = up->vdim;
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  up->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[cdim - 1].kernels[vdim - 1];
  up->conf_phase_mul = choose_mul_conf_phase_kern(GKYL_BASIS_MODAL_SER_HYBRID, cdim, vdim, 1);
  up->conf_phase_mul_accumulate =
    choose_mul_conf_phase_accumulate_kern(GKYL_BASIS_MODAL_SER_HYBRID, cdim, vdim, 1);
}

struct gkyl_pkpm_bgk_collisions *
gkyl_pkpm_bgk_collisions_cu_dev_inew(const struct gkyl_pkpm_bgk_collisions_inp *inp)
{
  struct gkyl_pkpm_bgk_collisions *up = (struct gkyl_pkpm_bgk_collisions *)gkyl_malloc(sizeof(*up));
  pkpm_bgk_collisions_setup(up, inp);
  up->conf_to_modal = 0;
  up->phase_to_modal = 0;
  up->conf_phase_mul = 0;
  up->conf_phase_mul_accumulate = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_pkpm_bgk_collisions *up_cu =
    (struct gkyl_pkpm_bgk_collisions *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  pkpm_bgk_collisions_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
