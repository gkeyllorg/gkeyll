/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_cross_priv.h>
#include <gkyl_util.h>
}

// The fluid states of the species, as one kernel argument.
struct fluid_coll_cross_fluid_list {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
};

// One thread per configuration cell.
__global__ static void
gkyl_fluid_coll_cross_advance_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list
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
    up->advance_cell(up, dt, jacob_d[0], fluid_d, loc);
  }
}

void
gkyl_fluid_coll_cross_advance_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  struct fluid_coll_cross_fluid_list list = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
  }
  gkyl_fluid_coll_cross_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list
  );
}

__global__ static void
gkyl_fluid_coll_cross_advance_at_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list_rate,
  struct fluid_coll_cross_fluid_list list
)
{
  int idx[GKYL_MAX_DIM];
  double *fluid_d[GKYL_MAX_SPECIES];
  const double *fluid_rate_d[GKYL_MAX_SPECIES];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = (double *)gkyl_array_fetch(list.fluid[s], loc);
      fluid_rate_d[s] = (const double *)gkyl_array_cfetch(list_rate.fluid[s], loc);
    }
    up->advance_cell_at(up, dt, jacob_d[0], fluid_rate_d, fluid_d, loc);
  }
}

void
gkyl_fluid_coll_cross_advance_at_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
)
{
  struct fluid_coll_cross_fluid_list list = {}, list_rate = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
    list_rate.fluid[s] = fluid_rate[s]->on_dev;
  }
  gkyl_fluid_coll_cross_advance_at_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list_rate, list
  );
}

// The methods of the species and of the pairs, on the device.
__global__ static void
fluid_coll_cross_set_cu_dev_ptrs(struct gkyl_fluid_coll_cross *up, int cdim)
{
  switch (cdim) {
    case 1:
      up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_1x_ser_p1;
      up->conf_to_modal = dg_conf_nodal_conf_to_modal_1x_ser_p1;
      break;
    case 2:
      up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_2x_ser_p1;
      up->conf_to_modal = dg_conf_nodal_conf_to_modal_2x_ser_p1;
      break;
    default:
      up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_3x_ser_p1;
      up->conf_to_modal = dg_conf_nodal_conf_to_modal_3x_ser_p1;
      break;
  }
  up->advance_cell = up->all_greene ? fluid_coll_cross_advance_cell_greene :
                                      fluid_coll_cross_advance_cell_newton;
  up->advance_cell_at = up->all_greene ? fluid_coll_cross_advance_cell_greene_at :
                                         fluid_coll_cross_advance_cell_newton_at;
  for (int s = 0; s < up->num_species; ++s) {
    up->prim[s] = up->is_sr[s] ? fluid_coll_cross_prim_sr : fluid_coll_cross_prim_newtonian;
    up->state[s] = up->is_sr[s] ? fluid_coll_cross_state_sr : fluid_coll_cross_state_newtonian;
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    up->matrix[p] = up->model[p] == GKYL_FLUID_COLL_CROSS_GREENE ? fluid_coll_cross_matrix_greene :
                                                                   fluid_coll_cross_matrix_coulomb;
  }
}

struct gkyl_fluid_coll_cross *
gkyl_fluid_coll_cross_cu_dev_inew(const struct gkyl_fluid_coll_cross_inp *inp)
{
  struct gkyl_fluid_coll_cross *up = (struct gkyl_fluid_coll_cross *)gkyl_malloc(sizeof(*up));
  fluid_coll_cross_setup(up, inp);
  up->conf_to_nodal = 0;
  up->conf_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The table of the Coulomb pair matrix in device memory.
  size_t table_sz = sizeof(double) * FLUID_COLL_CROSS_TABLE_SIZE;
  up->table_dev = (double *)gkyl_cu_malloc(table_sz);
  gkyl_cu_memcpy(up->table_dev, &fluid_coll_cross_tab[0][0][0][0], table_sz, GKYL_CU_MEMCPY_H2D);

  // The device copy holds the device pointers of the arrays, the equations of state that read the
  // device copies of their tables, and the device copy of the table; the host object keeps the
  // handles it acquired.
  struct gkyl_fluid_coll_cross up_dev = *up;
  up_dev.table = up->table_dev;
  for (int s = 0; s < up->num_species; ++s) {
    up_dev.temp_ratio[s] = up->temp_ratio[s]->on_dev;
    for (int i = 0; i < up->num_partners[s]; ++i) {
      up_dev.partner_coef[s][i] = up->partner_coef[s][i]->on_dev;
    }
    if (up->prim_nodal[s]) {
      up_dev.prim_nodal[s] = up->prim_nodal[s]->on_dev;
    }
    if (up->is_sr[s]) {
      up_dev.eos[s] = container_of(inp->species[s].sr_eqn, struct wv_sr_euler, eqn)->eos_dev;
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    up_dev.coef[p] = up->coef[p]->on_dev;
  }
  struct gkyl_fluid_coll_cross *up_cu =
    (struct gkyl_fluid_coll_cross *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  fluid_coll_cross_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->conf_basis->ndim);

  up->on_dev = up_cu;
  return up;
}
