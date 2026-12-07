#include <assert.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_gr_euler_priv.h>
#include <gkyl_util.h>

void
gkyl_dg_gr_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_gr_euler *gr_euler = container_of(base, struct dg_gr_euler, eqn);
  gkyl_wv_eqn_release(gr_euler->wv_eqn);
  gkyl_array_release(gr_euler->node_geom);
  gkyl_array_release(gr_euler->prim);
  gkyl_array_release(gr_euler->conf_flux_surf);
  gkyl_vlasov_position_map_release(gr_euler->pos_map);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_gr_euler, eqn));
  }
  gkyl_free(gr_euler);
}

void
dg_gr_euler_setup(struct dg_gr_euler *gr_euler, const struct gkyl_dg_gr_euler_inp *inp)
{
  assert(inp->wv_eqn->type == GKYL_EQN_GR_EULER || inp->wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->node_geom && inp->prim && inp->conf_flux_surf);
  int cdim = inp->cbasis->ndim;

  gr_euler->eqn.num_equations = inp->wv_eqn->num_equations;
  gr_euler->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  gr_euler->conf_range = *inp->conf_range;
  gr_euler->node_geom = gkyl_array_acquire(inp->node_geom);
  gr_euler->prim = gkyl_array_acquire(inp->prim);
  gr_euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  gr_euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  gr_euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  // Borrowed; kept alive by the acquired pos_map.
  gr_euler->jacob_pos = inp->pos_map->jacob_pos;
  gr_euler->eqn.boundary_surf_term = 0;
  gr_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_gr_euler_free);
}

struct gkyl_dg_eqn *
gkyl_dg_gr_euler_inew(const struct gkyl_dg_gr_euler_inp *inp)
{
  // The kernels call the wave equation object, which is host only.
  assert(!inp->use_gpu);
  struct dg_gr_euler *gr_euler = gkyl_malloc(sizeof(struct dg_gr_euler));
  dg_gr_euler_setup(gr_euler, inp);
  int cdim = inp->cbasis->ndim;
  int sys = inp->wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER ? 1 : 0;

  gr_euler->vol = dg_gr_euler_vol_kernels[sys].kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    gr_euler->surf[d] = dg_gr_euler_surf_kernels[sys][d].kernels[cdim - 1];
    assert(gr_euler->surf[d]);
  }

  gr_euler->eqn.vol_term = dg_gr_euler_vol;
  gr_euler->eqn.surf_term = dg_gr_euler_surf;

  gr_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_euler->eqn.flags);
  gr_euler->eqn.on_dev = &gr_euler->eqn; // CPU eqn obj points to itself

  return &gr_euler->eqn;
}
