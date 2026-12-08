#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_lbo_pkpm_nodal.h>
#include <gkyl_dg_lbo_pkpm_nodal_priv.h>
#include <gkyl_util.h>

void
gkyl_lbo_pkpm_nodal_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    struct dg_lbo_pkpm_nodal *lbo_cu = container_of(base->on_dev, struct dg_lbo_pkpm_nodal, eqn);
    gkyl_cu_free(lbo_cu);
  }
  struct dg_lbo_pkpm_nodal *lbo = container_of(base, struct dg_lbo_pkpm_nodal, eqn);
  gkyl_array_release(lbo->nu);
  gkyl_array_release(lbo->prim_moms);
  pkpm_vel_map_release(&lbo->vel_map);
  gkyl_free(lbo);
}

void
dg_lbo_pkpm_nodal_setup(struct dg_lbo_pkpm_nodal *lbo, const struct gkyl_dg_lbo_pkpm_nodal_inp *inp)
{
  const struct gkyl_basis *cbasis = inp->conf_basis, *pbasis = inp->phase_basis;
  assert(
    (cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || cbasis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    cbasis->poly_order == 1
  );
  assert(pbasis->b_type == GKYL_BASIS_MODAL_SER_HYBRID);

  lbo->cdim = cbasis->ndim;
  lbo->vdim = pbasis->ndim - cbasis->ndim;
  lbo->num_nodes = cbasis->num_basis;
  lbo->num_vel_basis = pbasis->num_basis / cbasis->num_basis;
  lbo->stride = pbasis->num_basis;
  double w_lower, w_upper;
  pkpm_vel_map_bounds(inp->vel_map, &w_lower, &w_upper);
  lbo->vMaxSq = w_upper * w_upper;
  lbo->eqn.num_equations = PKPM_DIST_NUM_BLOCKS;
  lbo->conf_range = *inp->conf_range;
}

struct gkyl_dg_eqn *
gkyl_dg_lbo_pkpm_nodal_inew(const struct gkyl_dg_lbo_pkpm_nodal_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_lbo_pkpm_nodal_cu_dev_inew(inp);
  }
#endif
  struct dg_lbo_pkpm_nodal *lbo = gkyl_malloc(sizeof(struct dg_lbo_pkpm_nodal));
  dg_lbo_pkpm_nodal_setup(lbo, inp);
  lbo->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);

  lbo->eqn.vol_term = vol;
  lbo->eqn.surf_term = surf;
  lbo->eqn.boundary_surf_term = boundary_surf;
  dg_lbo_pkpm_nodal_choose_kernels(lbo);

  // ensure non-NULL pointers
  assert(lbo->vol);
  assert(lbo->surf);
  assert(lbo->boundary_surf);
  assert(lbo->phase_to_nodal && lbo->phase_to_modal);

  lbo->nu = gkyl_array_acquire(inp->nu);
  lbo->prim_moms = gkyl_array_acquire(inp->prim_moms);

  lbo->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(lbo->eqn.flags);
  lbo->eqn.ref_count = gkyl_ref_count_init(gkyl_lbo_pkpm_nodal_free);
  lbo->eqn.on_dev = &lbo->eqn;

  return &lbo->eqn;
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_lbo_pkpm_nodal_cu_dev_inew(const struct gkyl_dg_lbo_pkpm_nodal_inp *inp)
{
  assert(false);
  return 0;
}

#endif
