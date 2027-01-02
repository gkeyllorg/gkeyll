/* -*- c++ -*- */

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_fluid_coll_static_priv.h>
#include <gkyl_util.h>
}

// One thread per configuration cell.
__global__ static void
gkyl_fluid_coll_static_coefs_cu_kernel(
  const struct gkyl_fluid_coll_static *up, struct gkyl_range conf_range, struct gkyl_array *fric
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    fluid_coll_static_coefs_cell(up, (double *)gkyl_array_fetch(fric, loc), loc);
  }
}

void
gkyl_fluid_coll_static_coefs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fric
)
{
  gkyl_fluid_coll_static_coefs_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fric->on_dev
  );
}

// One thread per configuration cell.
__global__ static void
gkyl_fluid_coll_static_rhs_cu_kernel(
  const struct gkyl_fluid_coll_static *up, struct gkyl_range conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  // the Jacobian of a right-hand side that carries none: 1 at every node
  const double jacob_unit[FLUID_COLL_STATIC_MAX_NODES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = jacob ? (const double *)gkyl_array_cfetch(jacob, loc) : jacob_unit;
    fluid_coll_static_rhs_cell(
      up, jacob_d, (const double *)gkyl_array_cfetch(fric, loc),
      (double *)gkyl_array_fetch(state, loc), (double *)gkyl_array_fetch(cflrate, loc),
      (double *)gkyl_array_fetch(rhs, loc), loc
    );
  }
}

void
gkyl_fluid_coll_static_rhs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  gkyl_fluid_coll_static_rhs_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, jacob ? jacob->on_dev : 0, fric->on_dev, state->on_dev,
    cflrate->on_dev, rhs->on_dev
  );
}

// One thread per configuration cell.
__global__ static void
gkyl_fluid_coll_static_transfer_cu_kernel(
  const struct gkyl_fluid_coll_static *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    fluid_coll_static_transfer_cell(
      up, dt, jacob_d, (const double *)gkyl_array_cfetch(avg, loc),
      (double *)gkyl_array_fetch(transfer, loc), loc
    );
  }
}

void
gkyl_fluid_coll_static_transfer_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
)
{
  gkyl_fluid_coll_static_transfer_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, avg->on_dev, transfer->on_dev
  );
}

// The conversion kernel on the device.
__global__ static void
fluid_coll_static_set_cu_dev_ptrs(struct gkyl_fluid_coll_static *up, int cdim)
{
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
}

struct gkyl_fluid_coll_static *
gkyl_fluid_coll_static_cu_dev_inew(const struct gkyl_fluid_coll_static_inp *inp)
{
  struct gkyl_fluid_coll_static *up = (struct gkyl_fluid_coll_static *)gkyl_malloc(sizeof(*up));
  fluid_coll_static_setup(up, inp);
  up->conf_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays; the host object keeps the handles
  // it acquired.
  struct gkyl_fluid_coll_static up_dev = *up;
  up_dev.prim = up->prim->on_dev;
  for (int i = 0; i < up->num_partners; ++i) {
    up_dev.partner_prim[i] = up->partner_prim[i]->on_dev;
    up_dev.coef[i] = up->coef[i]->on_dev;
  }
  struct gkyl_fluid_coll_static *up_cu =
    (struct gkyl_fluid_coll_static *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  fluid_coll_static_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->conf_basis->ndim);

  up->on_dev = up_cu;
  return up;
}
