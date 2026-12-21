#include <assert.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_sr_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

void
gkyl_dg_sr_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_sr_mhd *sr_mhd = container_of(base, struct dg_sr_mhd, eqn);
  gkyl_array_release(sr_mhd->prim);
  gkyl_array_release(sr_mhd->conf_flux_surf);
  gkyl_vlasov_position_map_release(sr_mhd->pos_map);
  gkyl_wave_geom_release(sr_mhd->geom);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_sr_mhd, eqn));
  }
  gkyl_free(sr_mhd);
}

void
dg_sr_mhd_setup(struct dg_sr_mhd *sr_mhd, const struct gkyl_dg_sr_mhd_inp *inp)
{
  const struct gkyl_wv_eqn *wv = inp->wv_eqn;
  assert(wv->type == GKYL_EQN_SR_MHD);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->prim && inp->conf_flux_surf && inp->geom);
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(wv);
  // The eight-wave scheme is a finite-volume scheme (its source is that of the jumps of B_n).
  assert(divb == GKYL_MHD_DIVB_NONE || divb == GKYL_MHD_DIVB_GLM);
  int cdim = inp->cbasis->ndim;

  sr_mhd->eqn.num_equations = wv->num_equations;
  sr_mhd->conf_range = *inp->conf_range;
  sr_mhd->prim = gkyl_array_acquire(inp->prim);
  sr_mhd->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  sr_mhd->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  sr_mhd->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  sr_mhd->jacob_pos = inp->pos_map->jacob_pos; // Borrowed; kept alive by the acquired pos_map.
  sr_mhd->eqn.boundary_surf_term = 0;
  sr_mhd->eqn.num_face_flux = sr_mhd->eqn.num_equations * sr_mhd->num_surf;
  sr_mhd->par = (gkyl_sr_mhd_inp){
    .rp_type = gkyl_wv_sr_mhd_rp_type(wv),
    .divb = divb,
    .eos = container_of(wv, struct wv_sr_mhd, eqn)->eos,
    .ch = gkyl_wv_mhd_glm_ch(wv),
  };
  sr_mhd->geom = gkyl_wave_geom_acquire(inp->geom);
  sr_mhd->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_sr_mhd_free);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_mhd_inew(const struct gkyl_dg_sr_mhd_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_sr_mhd_cu_dev_inew(inp);
  }
#endif

  struct dg_sr_mhd *sr_mhd = gkyl_malloc(sizeof(struct dg_sr_mhd));
  dg_sr_mhd_setup(sr_mhd, inp);
  dg_sr_mhd_set_kernels(sr_mhd, inp->cbasis->ndim);
  assert(sr_mhd->vol);

  sr_mhd->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(sr_mhd->eqn.flags);
  sr_mhd->eqn.on_dev = &sr_mhd->eqn; // CPU eqn obj points to itself

  return &sr_mhd->eqn;
}

void
gkyl_dg_sr_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch)
{
  struct dg_sr_mhd *sr_mhd = container_of(eqn, struct dg_sr_mhd, eqn);
  sr_mhd->par.ch = glm_ch;
  if (gkyl_dg_eqn_is_cu_dev(eqn)) {
    struct dg_sr_mhd *sr_mhd_dev = container_of(eqn->on_dev, struct dg_sr_mhd, eqn);
    gkyl_cu_memcpy(&sr_mhd_dev->par.ch, &glm_ch, sizeof(double), GKYL_CU_MEMCPY_H2D);
  }
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_sr_mhd_cu_dev_inew(const struct gkyl_dg_sr_mhd_inp *inp)
{
  assert(false);
  return 0;
}

#endif
