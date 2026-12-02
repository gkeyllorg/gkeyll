/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_lbo_pkpm_nodal.h>
#include <gkyl_dg_lbo_pkpm_nodal_priv.h>
#include <gkyl_util.h>
}

// CUDA kernel to set device function pointers.
__global__ static void
dg_lbo_pkpm_nodal_set_cu_dev_ptrs(struct dg_lbo_pkpm_nodal *lbo)
{
  lbo->eqn.vol_term = vol;
  lbo->eqn.surf_term = surf;
  lbo->eqn.boundary_surf_term = boundary_surf;
  dg_lbo_pkpm_nodal_choose_kernels(lbo);
}

struct gkyl_dg_eqn *
gkyl_dg_lbo_pkpm_nodal_cu_dev_inew(const struct gkyl_dg_lbo_pkpm_nodal_inp *inp)
{
  struct dg_lbo_pkpm_nodal *lbo =
    (struct dg_lbo_pkpm_nodal *)gkyl_malloc(sizeof(struct dg_lbo_pkpm_nodal));
  dg_lbo_pkpm_nodal_setup(lbo, inp);

  // Acquire the host arrays and store their on_dev pointers for copying over to device.
  struct gkyl_array *nu_ho = gkyl_array_acquire(inp->nu);
  struct gkyl_array *prim_moms_ho = gkyl_array_acquire(inp->prim_moms);
  lbo->nu = nu_ho->on_dev;
  lbo->prim_moms = prim_moms_ho->on_dev;
  lbo->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);

  lbo->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(lbo->eqn.flags);
  lbo->eqn.ref_count = gkyl_ref_count_init(gkyl_lbo_pkpm_nodal_free);

  struct dg_lbo_pkpm_nodal *lbo_cu =
    (struct dg_lbo_pkpm_nodal *)gkyl_cu_malloc(sizeof(struct dg_lbo_pkpm_nodal));
  gkyl_cu_memcpy(lbo_cu, lbo, sizeof(struct dg_lbo_pkpm_nodal), GKYL_CU_MEMCPY_H2D);
  dg_lbo_pkpm_nodal_set_cu_dev_ptrs<<<1, 1>>>(lbo_cu);

  lbo->eqn.on_dev = &lbo_cu->eqn;

  // Host-side equation object should store host pointers.
  lbo->nu = nu_ho;
  lbo->prim_moms = prim_moms_ho;
  lbo->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  return &lbo->eqn;
}
