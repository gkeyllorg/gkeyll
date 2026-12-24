/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_ten_moment_vars.h>
#include <gkyl_dg_calc_ten_moment_vars_priv.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_dg_calc_ten_moment_vars_pressure_source_cu_kernel(
  const struct gkyl_dg_calc_ten_moment_vars *up, struct gkyl_range conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    ten_moment_vars_pressure_source_cell(
      up, false, qbym, k0, dt, em ? (const double *)gkyl_array_cfetch(em, loc) : 0,
      jacob_em ? (const double *)gkyl_array_cfetch(jacob_em, loc) : 0,
      ext_em ? (const double *)gkyl_array_cfetch(ext_em, loc) : 0,
      (const double *)gkyl_array_cfetch(fluid_old, loc), (double *)gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_pressure_source_cu(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
)
{
  gkyl_dg_calc_ten_moment_vars_pressure_source_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, qbym, k0, dt, em ? em->on_dev : 0, jacob_em ? jacob_em->on_dev : 0,
    ext_em ? ext_em->on_dev : 0, fluid_old->on_dev, fluid->on_dev
  );
}

__global__ static void
gkyl_dg_calc_ten_moment_vars_prim_out_cu_kernel(
  const struct gkyl_dg_calc_ten_moment_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    ten_moment_vars_prim_out_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_prim_out_cu(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  gkyl_dg_calc_ten_moment_vars_prim_out_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim_out->on_dev
  );
}

__global__ static void
dg_calc_ten_moment_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_ten_moment_vars *up, int cdim)
{
  up->to_nodal = ten_moment_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = ten_moment_vars_to_modal_kernels[cdim - 1];
}

struct gkyl_dg_calc_ten_moment_vars *
gkyl_dg_calc_ten_moment_vars_cu_dev_inew(const struct gkyl_dg_calc_ten_moment_vars_inp *inp)
{
  struct gkyl_dg_calc_ten_moment_vars *up =
    (struct gkyl_dg_calc_ten_moment_vars *)gkyl_malloc(sizeof(*up));
  dg_calc_ten_moment_vars_set(up, inp);
  up->to_nodal = 0;
  up->to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_ten_moment_vars *up_cu =
    (struct gkyl_dg_calc_ten_moment_vars *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  dg_calc_ten_moment_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->cbasis->ndim);

  up->on_dev = up_cu;
  return up;
}
