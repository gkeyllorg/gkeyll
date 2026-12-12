#include <assert.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler_priv.h>
#include <gkyl_util.h>

void
gkyl_dg_sr_ultra_rel_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(base, struct dg_sr_ultra_rel_euler, eqn);
  gkyl_array_release(sr_ultra_rel_euler->prim);
  gkyl_array_release(sr_ultra_rel_euler->conf_flux_surf);
  gkyl_vlasov_position_map_release(sr_ultra_rel_euler->pos_map);
  gkyl_wave_geom_release(sr_ultra_rel_euler->geom);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_sr_ultra_rel_euler, eqn));
  }
  gkyl_free(sr_ultra_rel_euler);
}

void
dg_sr_ultra_rel_euler_setup(
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler, const struct gkyl_dg_sr_ultra_rel_euler_inp *inp
)
{
  assert(inp->wv_eqn->type == GKYL_EQN_SR_ULTRA_REL_EULER);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->prim && inp->conf_flux_surf && inp->geom);
  int cdim = inp->cbasis->ndim;

  sr_ultra_rel_euler->eqn.num_equations = inp->wv_eqn->num_equations;
  sr_ultra_rel_euler->conf_range = *inp->conf_range;
  sr_ultra_rel_euler->prim = gkyl_array_acquire(inp->prim);
  sr_ultra_rel_euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  sr_ultra_rel_euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  sr_ultra_rel_euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  // Borrowed; kept alive by the acquired pos_map.
  sr_ultra_rel_euler->jacob_pos = inp->pos_map->jacob_pos;
  sr_ultra_rel_euler->eqn.boundary_surf_term = 0;
  // The interface fluxes: the Riemann solver of the wave equation object in the wave geometry of
  // the faces.
  sr_ultra_rel_euler->eqn.num_face_flux =
    sr_ultra_rel_euler->eqn.num_equations * sr_ultra_rel_euler->num_surf;
  sr_ultra_rel_euler->par = (gkyl_sr_ultra_rel_euler_inp){
    .rp_type = gkyl_wv_sr_ultra_rel_euler_rp_type(inp->wv_eqn),
    .gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(inp->wv_eqn),
  };
  sr_ultra_rel_euler->geom = gkyl_wave_geom_acquire(inp->geom);
  sr_ultra_rel_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_sr_ultra_rel_euler_free);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_ultra_rel_euler_inew(const struct gkyl_dg_sr_ultra_rel_euler_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_sr_ultra_rel_euler_cu_dev_inew(inp);
  }
#endif

  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler =
    gkyl_malloc(sizeof(struct dg_sr_ultra_rel_euler));
  dg_sr_ultra_rel_euler_setup(sr_ultra_rel_euler, inp);
  int cdim = inp->cbasis->ndim;

  sr_ultra_rel_euler->vol = dg_sr_ultra_rel_euler_vol_kernels.kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    sr_ultra_rel_euler->surf[d] = dg_sr_ultra_rel_euler_surf_kernels[d].kernels[cdim - 1];
    assert(sr_ultra_rel_euler->surf[d]);
  }
  dg_sr_ultra_rel_euler_set_face_flux(sr_ultra_rel_euler, cdim);

  sr_ultra_rel_euler->eqn.vol_term = dg_sr_ultra_rel_euler_vol;
  sr_ultra_rel_euler->eqn.surf_term = dg_sr_ultra_rel_euler_surf;

  sr_ultra_rel_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(sr_ultra_rel_euler->eqn.flags);
  sr_ultra_rel_euler->eqn.on_dev = &sr_ultra_rel_euler->eqn; // CPU eqn obj points to itself

  return &sr_ultra_rel_euler->eqn;
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_sr_ultra_rel_euler_cu_dev_inew(const struct gkyl_dg_sr_ultra_rel_euler_inp *inp)
{
  assert(false);
  return 0;
}

#endif
