/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_lte_proj_on_basis.h>
#include <gkyl_pkpm_lte_proj_on_basis_priv.h>
#include <gkyl_util.h>
}

// One thread per phase-space cell.
__global__ static void
gkyl_pkpm_lte_proj_on_basis_advance_cu_kernel(
  const struct gkyl_pkpm_lte_proj_on_basis *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *moms_lte, const struct gkyl_array *rho,
  const struct gkyl_array *u, const struct gkyl_array *xi, const struct gkyl_array *bvar,
  struct gkyl_array *f_lte
)
{
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM];
  double norm[3][PKPM_MAX_CONF_BASIS];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < phase_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc, idx);
    long cloc = gkyl_range_idx(&conf_range, idx);
    pkpm_lte_proj_on_basis_norm_moms(
      up, (const double *)gkyl_array_cfetch(moms_lte, cloc),
      (const double *)gkyl_array_cfetch(rho, cloc), (const double *)gkyl_array_cfetch(u, cloc),
      (const double *)gkyl_array_cfetch(xi, cloc), (const double *)gkyl_array_cfetch(bvar, cloc),
      norm
    );
    int v = idx[cdim];
    pkpm_lte_proj_on_basis_cell(
      up, norm, pkpm_vel_map_vmap(&up->vel_map, v), pkpm_vel_map_jacob(&up->vel_map, v)[0],
      (double *)gkyl_array_fetch(f_lte, gkyl_range_idx(&phase_range, idx))
    );
  }
}

void
gkyl_pkpm_lte_proj_on_basis_advance_cu(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms_lte,
  const struct gkyl_array *rho, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *bvar, struct gkyl_array *f_lte
)
{
  gkyl_pkpm_lte_proj_on_basis_advance_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *phase_range, moms_lte->on_dev, rho->on_dev, u->on_dev, xi->on_dev,
    bvar->on_dev, f_lte->on_dev
  );
}

__global__ static void
pkpm_lte_proj_on_basis_set_cu_dev_ptrs(struct gkyl_pkpm_lte_proj_on_basis *up)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[up->cdim - 1].kernels[0];
}

struct gkyl_pkpm_lte_proj_on_basis *
gkyl_pkpm_lte_proj_on_basis_cu_dev_inew(const struct gkyl_pkpm_lte_proj_on_basis_inp *inp)
{
  struct gkyl_pkpm_lte_proj_on_basis *up =
    (struct gkyl_pkpm_lte_proj_on_basis *)gkyl_malloc(sizeof(*up));
  pkpm_lte_proj_on_basis_setup(up, inp);
  up->conf_to_nodal = 0;
  up->phase_to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device arrays of the velocity map; the host object keeps the
  // acquired map for its own lifetime management.
  up->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);
  struct gkyl_pkpm_lte_proj_on_basis *up_cu =
    (struct gkyl_pkpm_lte_proj_on_basis *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  pkpm_lte_proj_on_basis_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  return up;
}
