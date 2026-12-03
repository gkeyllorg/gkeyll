/* -*- c++ -*- */

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_sr_fluid_coll_cross.h>
#include <gkyl_sr_fluid_coll_cross_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
}

// The fluid states of the species of an exchange step, as one kernel argument.
struct sr_fluid_coll_cross_fluid_list {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
};

// One thread per configuration cell.
__global__ static void
gkyl_sr_fluid_coll_cross_advance_cu_kernel(
  const struct gkyl_sr_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct sr_fluid_coll_cross_fluid_list list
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
    sr_fluid_coll_cross_advance_cell(up, dt, jacob_d[0], fluid_d);
  }
}

void
gkyl_sr_fluid_coll_cross_advance_cu(
  const struct gkyl_sr_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  struct sr_fluid_coll_cross_fluid_list list = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
  }
  gkyl_sr_fluid_coll_cross_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list
  );
}

__global__ static void
sr_fluid_coll_cross_set_cu_dev_ptrs(struct gkyl_sr_fluid_coll_cross *up, int cdim)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
}

struct gkyl_sr_fluid_coll_cross *
gkyl_sr_fluid_coll_cross_cu_dev_inew(const struct gkyl_sr_fluid_coll_cross_inp *inp)
{
  struct gkyl_sr_fluid_coll_cross *up = (struct gkyl_sr_fluid_coll_cross *)gkyl_malloc(sizeof(*up));
  sr_fluid_coll_cross_setup(up, inp);
  up->conf_to_nodal = 0;
  up->conf_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the equations of state of the device objects of the species, whose
  // tables are in device memory; the host object keeps those of the host.
  struct gkyl_sr_fluid_coll_cross up_dev = *up;
  for (int s = 0; s < up->num_species; ++s) {
    const struct gkyl_wv_eqn *eqn = inp->species[s].eqn;
    assert(gkyl_wv_eqn_is_cu_dev(eqn));
    up_dev.eos[s] = container_of(eqn, struct wv_sr_euler, eqn)->eos_dev;
  }
  struct gkyl_sr_fluid_coll_cross *up_cu =
    (struct gkyl_sr_fluid_coll_cross *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  sr_fluid_coll_cross_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->conf_basis->ndim);

  up->on_dev = up_cu;
  return up;
}
