#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_lte_proj_on_basis.h>
#include <gkyl_pkpm_lte_proj_on_basis_priv.h>

void
pkpm_lte_proj_on_basis_setup(
  struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_pkpm_lte_proj_on_basis_inp *inp
)
{
  assert(inp->conf_basis->poly_order == 1);
  assert(inp->phase_basis->ndim == inp->conf_basis->ndim + 1);
  assert(inp->phase_basis->num_basis == PKPM_NUM_VEL_MODES * inp->conf_basis->num_basis);
  assert(inp->num_quad >= PKPM_NUM_VEL_MODES && inp->num_quad <= gkyl_gauss_max);
  up->cdim = inp->conf_basis->ndim;
  up->num_conf_basis = inp->conf_basis->num_basis;
  up->num_phase_basis = inp->phase_basis->num_basis;
  up->mass = inp->mass;
  pkpm_lte_quad_init(&up->quad, inp->num_quad);
}

struct gkyl_pkpm_lte_proj_on_basis *
gkyl_pkpm_lte_proj_on_basis_inew(const struct gkyl_pkpm_lte_proj_on_basis_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_lte_proj_on_basis_cu_dev_inew(inp);
  }
#endif
  struct gkyl_pkpm_lte_proj_on_basis *up = gkyl_malloc(sizeof(*up));
  pkpm_lte_proj_on_basis_setup(up, inp);
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[up->cdim - 1].kernels[0];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_lte_proj_on_basis_advance(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms_lte,
  const struct gkyl_array *rho, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *bvar, struct gkyl_array *f_lte
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(f_lte)) {
    return gkyl_pkpm_lte_proj_on_basis_advance_cu(
      up, conf_range, phase_range, moms_lte, rho, u, xi, bvar, f_lte
    );
  }
#endif
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM];
  double norm[3][PKPM_MAX_CONF_BASIS];
  struct gkyl_range_iter conf_iter;
  gkyl_range_iter_init(&conf_iter, conf_range);
  while (gkyl_range_iter_next(&conf_iter)) {
    long cloc = gkyl_range_idx(conf_range, conf_iter.idx);
    pkpm_lte_proj_on_basis_norm_moms(
      up, gkyl_array_cfetch(moms_lte, cloc), gkyl_array_cfetch(rho, cloc),
      gkyl_array_cfetch(u, cloc), gkyl_array_cfetch(xi, cloc), gkyl_array_cfetch(bvar, cloc), norm
    );
    for (int d = 0; d < cdim; ++d) {
      idx[d] = conf_iter.idx[d];
    }
    for (int v = phase_range->lower[cdim]; v <= phase_range->upper[cdim]; ++v) {
      idx[cdim] = v;
      pkpm_lte_proj_on_basis_cell(
        up, norm, pkpm_vel_map_vmap(&up->vel_map, v), pkpm_vel_map_jacob(&up->vel_map, v)[0],
        gkyl_array_fetch(f_lte, gkyl_range_idx(phase_range, idx))
      );
    }
  }
}

void
gkyl_pkpm_lte_proj_on_basis_release(struct gkyl_pkpm_lte_proj_on_basis *up)
{
  pkpm_vel_map_release(&up->vel_map);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_lte_proj_on_basis *
gkyl_pkpm_lte_proj_on_basis_cu_dev_inew(const struct gkyl_pkpm_lte_proj_on_basis_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_lte_proj_on_basis_advance_cu(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms_lte,
  const struct gkyl_array *rho, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *bvar, struct gkyl_array *f_lte
)
{
  assert(false);
}

#endif
