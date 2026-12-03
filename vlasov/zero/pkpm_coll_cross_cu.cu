/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_coll_cross.h>
#include <gkyl_pkpm_coll_cross_priv.h>
#include <gkyl_util.h>
}

// Every kernel has one thread per configuration cell.

__global__ static void
gkyl_pkpm_coll_cross_prim_cu_kernel(
  const struct gkyl_pkpm_coll_cross *up, struct gkyl_range conf_range, double mass,
  const struct gkyl_array *jacob, const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_prim_cell(
      up, mass, jacob_d[0], (const double *)gkyl_array_cfetch(fluid, loc),
      (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass,
  const struct gkyl_array *jacob, const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  gkyl_pkpm_coll_cross_prim_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, mass, jacob->on_dev, fluid->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_pkpm_coll_cross_kinetic_moms_cu_kernel(
  const struct gkyl_pkpm_coll_cross *up, struct gkyl_range conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *prim, struct gkyl_array *moms,
  struct gkyl_array *prim_moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_kinetic_moms_cell(
      up, jacob_d[0], (const double *)gkyl_array_cfetch(prim, loc),
      (double *)gkyl_array_fetch(moms, loc), (double *)gkyl_array_fetch(prim_moms, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_moms_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *prim, struct gkyl_array *moms,
  struct gkyl_array *prim_moms
)
{
  gkyl_pkpm_coll_cross_kinetic_moms_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, jacob->on_dev, prim->on_dev, moms->on_dev, prim_moms->on_dev
  );
}

__global__ static void
gkyl_pkpm_coll_cross_kinetic_prim_cu_kernel(
  const struct gkyl_pkpm_coll_cross *up, struct gkyl_range conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *moms, const struct gkyl_array *prim_moms,
  struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_kinetic_prim_cell(
      up, jacob_d[0], (const double *)gkyl_array_cfetch(moms, loc),
      (const double *)gkyl_array_cfetch(prim_moms, loc), (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *moms, const struct gkyl_array *prim_moms,
  struct gkyl_array *prim
)
{
  gkyl_pkpm_coll_cross_kinetic_prim_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, jacob->on_dev, moms->on_dev, prim_moms->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_pkpm_coll_cross_coef_cu_kernel(
  int num_nodes, struct gkyl_range conf_range, double mass_self, double mass_other,
  const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *coef
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_coll_cross_coef_cell(
      num_nodes, mass_self, mass_other, (const double *)gkyl_array_cfetch(nu_self, loc),
      (const double *)gkyl_array_cfetch(nu_other, loc),
      (const double *)gkyl_array_cfetch(prim_self, loc),
      (const double *)gkyl_array_cfetch(prim_other, loc), (double *)gkyl_array_fetch(coef, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_coef_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *coef
)
{
  gkyl_pkpm_coll_cross_coef_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, *conf_range, mass_self, mass_other, nu_self->on_dev, nu_other->on_dev,
    prim_self->on_dev, prim_other->on_dev, coef->on_dev
  );
}

__global__ static void
gkyl_pkpm_coll_cross_kinetic_rate_cu_kernel(
  int num_nodes, double heat_fac, struct gkyl_range conf_range, double mass_self, double mass_other,
  const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu_kin
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_coll_cross_kinetic_rate_cell(
      num_nodes, heat_fac, mass_self, mass_other, (const double *)gkyl_array_cfetch(nu_self, loc),
      (const double *)gkyl_array_cfetch(nu_other, loc),
      (const double *)gkyl_array_cfetch(prim_self, loc),
      (const double *)gkyl_array_cfetch(prim_other, loc), (double *)gkyl_array_fetch(nu_kin, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_rate_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu_kin
)
{
  gkyl_pkpm_coll_cross_kinetic_rate_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, up->heat_fac, *conf_range, mass_self, mass_other, nu_self->on_dev,
    nu_other->on_dev, prim_self->on_dev, prim_other->on_dev, nu_kin->on_dev
  );
}

__global__ static void
gkyl_pkpm_coll_cross_floor_cu_kernel(
  int num_nodes, struct gkyl_range conf_range, struct gkyl_array *nu_kin
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    double *nu_kin_d = (double *)gkyl_array_fetch(nu_kin, loc);
    for (int q = 0; q < num_nodes; ++q) {
      nu_kin_d[q] = fmax(nu_kin_d[q], 0.0);
    }
  }
}

void
gkyl_pkpm_coll_cross_floor_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  struct gkyl_array *nu_kin
)
{
  gkyl_pkpm_coll_cross_floor_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, *conf_range, nu_kin->on_dev
  );
}

// The fluid states of the species of an exchange step, as one kernel argument.
struct pkpm_coll_cross_fluid_list {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
};

__global__ static void
gkyl_pkpm_coll_cross_advance_cu_kernel(
  const struct gkyl_pkpm_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct pkpm_coll_cross_fluid_list list
)
{
  int idx[GKYL_MAX_DIM];
  double *fluid_d[GKYL_MAX_SPECIES];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = (double *)gkyl_array_fetch(list.fluid[s], loc);
    }
    pkpm_coll_cross_advance_cell(up, dt, jacob_d[0], fluid_d, loc);
  }
}

void
gkyl_pkpm_coll_cross_advance_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  struct pkpm_coll_cross_fluid_list list = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
  }
  gkyl_pkpm_coll_cross_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list
  );
}

__global__ static void
pkpm_coll_cross_set_cu_dev_ptrs(struct gkyl_pkpm_coll_cross *up, int cdim)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
}

struct gkyl_pkpm_coll_cross *
gkyl_pkpm_coll_cross_cu_dev_inew(const struct gkyl_pkpm_coll_cross_inp *inp)
{
  struct gkyl_pkpm_coll_cross *up = (struct gkyl_pkpm_coll_cross *)gkyl_malloc(sizeof(*up));
  pkpm_coll_cross_setup(up, inp);
  up->conf_to_nodal = 0;
  up->conf_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays of the species; the host object
  // keeps the handles it acquired.
  struct gkyl_pkpm_coll_cross up_dev = *up;
  for (int s = 0; s < up->num_species; ++s) {
    up_dev.species[s].prim = up->species[s].prim->on_dev;
    up_dev.species[s].temp_ratio = up->species[s].temp_ratio->on_dev;
    for (int i = 0; i < up->species[s].num_partners; ++i) {
      up_dev.species[s].coef[i] = up->species[s].coef[i]->on_dev;
    }
  }
  struct gkyl_pkpm_coll_cross *up_cu =
    (struct gkyl_pkpm_coll_cross *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  pkpm_coll_cross_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->conf_basis->ndim);

  up->on_dev = up_cu;
  return up;
}
