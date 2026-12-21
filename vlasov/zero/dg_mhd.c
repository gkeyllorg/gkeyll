#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

void
gkyl_dg_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_mhd *mhd = container_of(base, struct dg_mhd, eqn);
  gkyl_array_release(mhd->conf_flux_surf);
  gkyl_vlasov_position_map_release(mhd->pos_map);
  gkyl_wave_geom_release(mhd->geom);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_mhd, eqn));
  }
  gkyl_free(mhd);
}

void
dg_mhd_setup(struct dg_mhd *mhd, const struct gkyl_dg_mhd_inp *inp)
{
  const struct gkyl_wv_eqn *wv = inp->wv_eqn;
  assert(wv->type == GKYL_EQN_MHD || wv->type == GKYL_EQN_SR_MHD);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->conf_flux_surf && inp->geom);
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(wv);
  // The eight-wave scheme is a finite-volume scheme (its source is that of the jumps of B_n).
  assert(divb == GKYL_MHD_DIVB_NONE || divb == GKYL_MHD_DIVB_GLM);
  int cdim = inp->cbasis->ndim;

  mhd->kind = wv->type == GKYL_EQN_MHD ? DG_MHD_NEWTONIAN : DG_MHD_SR;
  mhd->eqn.num_equations = wv->num_equations;
  mhd->conf_range = *inp->conf_range;
  mhd->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  mhd->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  mhd->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  mhd->jacob_pos = inp->pos_map->jacob_pos; // Borrowed; kept alive by the acquired pos_map.
  mhd->eqn.boundary_surf_term = 0;
  mhd->eqn.num_face_flux = mhd->eqn.num_equations * mhd->num_surf;
  memset(&mhd->par, 0, sizeof(mhd->par));
  mhd->par.divb = divb;
  mhd->par.ch = gkyl_wv_mhd_glm_ch(wv);
  if (mhd->kind == DG_MHD_NEWTONIAN) {
    mhd->par.rp_type = gkyl_wv_mhd_rp_type(wv);
    mhd->par.gas_gamma = gkyl_wv_mhd_gas_gamma(wv);
    mhd->par.sqrt_mu0 = sqrt(gkyl_wv_mhd_mu0(wv));
    mhd->par.rsqrt_mu0 = 1.0 / mhd->par.sqrt_mu0;
  } else {
    mhd->par.rp_type = gkyl_wv_sr_mhd_rp_type(wv);
    mhd->par.eos = container_of(wv, struct wv_sr_mhd, eqn)->eos;
  }
  mhd->geom = gkyl_wave_geom_acquire(inp->geom);
  mhd->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_mhd_free);
}

struct gkyl_dg_eqn *
gkyl_dg_mhd_inew(const struct gkyl_dg_mhd_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_mhd_cu_dev_inew(inp);
  }
#endif

  struct dg_mhd *mhd = gkyl_malloc(sizeof(struct dg_mhd));
  dg_mhd_setup(mhd, inp);
  dg_mhd_set_kernels(mhd, inp->cbasis->ndim);
  assert(mhd->vol);

  mhd->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(mhd->eqn.flags);
  mhd->eqn.on_dev = &mhd->eqn; // CPU eqn obj points to itself

  return &mhd->eqn;
}

void
gkyl_dg_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch)
{
  struct dg_mhd *mhd = container_of(eqn, struct dg_mhd, eqn);
  mhd->par.ch = glm_ch;
  if (gkyl_dg_eqn_is_cu_dev(eqn)) {
    struct dg_mhd *mhd_dev = container_of(eqn->on_dev, struct dg_mhd, eqn);
    gkyl_cu_memcpy(&mhd_dev->par.ch, &glm_ch, sizeof(double), GKYL_CU_MEMCPY_H2D);
  }
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_mhd_cu_dev_inew(const struct gkyl_dg_mhd_inp *inp)
{
  assert(false);
  return 0;
}

#endif
