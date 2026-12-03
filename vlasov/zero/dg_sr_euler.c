#include <assert.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_dg_sr_euler_priv.h>
#include <gkyl_util.h>

void
gkyl_dg_sr_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_sr_euler *sr_euler = container_of(base, struct dg_sr_euler, eqn);
  gkyl_array_release(sr_euler->prim);
  gkyl_array_release(sr_euler->conf_flux_surf);
  gkyl_vlasov_position_map_release(sr_euler->pos_map);
  gkyl_free(sr_euler);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_euler_inew(const struct gkyl_dg_sr_euler_inp *inp)
{
  // The recovery reads the equation-of-state tables of the host, so there is no device version.
  assert(!inp->use_gpu);
  assert(inp->wv_eqn->type == GKYL_EQN_SR_EULER);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->prim && inp->conf_flux_surf);

  struct dg_sr_euler *sr_euler = gkyl_malloc(sizeof(struct dg_sr_euler));
  int cdim = inp->cbasis->ndim;

  sr_euler->eqn.num_equations = inp->wv_eqn->num_equations;
  sr_euler->conf_range = *inp->conf_range;
  sr_euler->prim = gkyl_array_acquire(inp->prim);
  sr_euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  sr_euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  sr_euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  sr_euler->jacob_pos = inp->pos_map->jacob_pos; // Borrowed; kept alive by the acquired pos_map.

  sr_euler->vol = dg_sr_euler_vol_kernels.kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    sr_euler->surf[d] = dg_sr_euler_surf_kernels[d].kernels[cdim - 1];
    assert(sr_euler->surf[d]);
  }

  sr_euler->eqn.vol_term = dg_sr_euler_vol;
  sr_euler->eqn.surf_term = dg_sr_euler_surf;
  sr_euler->eqn.boundary_surf_term = 0;

  sr_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(sr_euler->eqn.flags);
  sr_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_sr_euler_free);
  sr_euler->eqn.on_dev = &sr_euler->eqn; // CPU eqn obj points to itself

  return &sr_euler->eqn;
}
