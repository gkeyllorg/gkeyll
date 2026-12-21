#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_gr_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

void
gkyl_dg_gr_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_gr_mhd *gr_mhd = container_of(base, struct dg_gr_mhd, eqn);
  gkyl_array_release(gr_mhd->face_frame);
  gkyl_array_release(gr_mhd->face_map);
  gkyl_array_release(gr_mhd->node_geom);
  gkyl_array_release(gr_mhd->vol_map);
  gkyl_array_release(gr_mhd->press_fac);
  gkyl_array_release(gr_mhd->conf_flux_surf);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_gr_mhd, eqn));
  }
  gkyl_free(gr_mhd);
}

void
dg_gr_mhd_setup(struct dg_gr_mhd *gr_mhd, const struct gkyl_dg_gr_mhd_inp *inp)
{
  const struct gkyl_wv_eqn *wv = inp->wv_eqn;
  assert(wv->type == GKYL_EQN_GR_MHD);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->conf_flux_surf);
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(wv);
  // The eight-wave scheme is a finite-volume scheme (its source is that of the jumps of B_n).
  assert(divb == GKYL_MHD_DIVB_NONE || divb == GKYL_MHD_DIVB_GLM);
  // The records of a relativistic fluid (an element per cell) at the nodes of the kernels, 2 per
  // direction.
  const struct gkyl_dg_metric_records *rec = inp->records;
  assert(rec->node_geom && rec->press_fac && rec->num_quad == inp->cbasis->poly_order + 1);
  assert(rec->stride == 1 && rec->map_stride == 1);
  int cdim = inp->cbasis->ndim;
  gr_mhd->cdim = cdim;

  gr_mhd->eqn.num_equations = wv->num_equations;
  gr_mhd->conf_range = *inp->conf_range;
  gr_mhd->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  gr_mhd->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  gr_mhd->eqn.boundary_surf_term = 0;
  gr_mhd->eqn.num_face_flux = gr_mhd->eqn.num_equations * gr_mhd->num_surf;
  gr_mhd->face_frame = gkyl_array_acquire(rec->face);
  gr_mhd->face_map = gkyl_array_acquire(rec->face_map);
  gr_mhd->num_surf_nodes = rec->num_surf_nodes;
  assert(gr_mhd->num_surf_nodes <= DG_GR_MHD_MAX_SURF_NODES);
  gr_mhd->node_geom = gkyl_array_acquire(rec->node_geom);
  gr_mhd->vol_map = gkyl_array_acquire(rec->vol_map);
  gr_mhd->press_fac = gkyl_array_acquire(rec->press_fac);
  // Flux boundary conditions of the edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_mhd->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    gr_mhd->ext_side[e] = 1;
    gr_mhd->is_wall[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(bc != GKYL_DG_FLUID_FLUX_BC_ABSORB);
    gr_mhd->bc[e] = bc;
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    gr_mhd->is_wall[e] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
    gr_mhd->ext_side[e] = gr_mhd->is_wall[e] ? edge : -edge;
  }
  // The parameters of the SR MHD solver of the object (its base).
  const struct wv_gr_mhd *wv_gr_mhd = container_of(wv, struct wv_gr_mhd, sr.eqn);
  memset(&gr_mhd->par, 0, sizeof(gr_mhd->par));
  gr_mhd->par.rp_type = wv_gr_mhd->sr.rp_type;
  gr_mhd->par.divb = divb;
  gr_mhd->par.eos = wv_gr_mhd->sr.eos;
  gr_mhd->par.ch = gkyl_wv_mhd_glm_ch(wv);
  gr_mhd->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_gr_mhd_free);
}

struct gkyl_dg_eqn *
gkyl_dg_gr_mhd_inew(const struct gkyl_dg_gr_mhd_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_gr_mhd_cu_dev_inew(inp);
  }
#endif
  struct dg_gr_mhd *gr_mhd = gkyl_malloc(sizeof(struct dg_gr_mhd));
  dg_gr_mhd_setup(gr_mhd, inp);
  dg_gr_mhd_set_kernels(gr_mhd);
  for (int d = 0; d < gr_mhd->cdim; ++d) {
    assert(gr_mhd->surf[d]);
  }

  gr_mhd->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_mhd->eqn.flags);
  gr_mhd->eqn.on_dev = &gr_mhd->eqn; // CPU eqn obj points to itself

  return &gr_mhd->eqn;
}

void
gkyl_dg_gr_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch)
{
  struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  gr_mhd->par.ch = glm_ch;
  if (gkyl_dg_eqn_is_cu_dev(eqn)) {
    struct dg_gr_mhd *gr_mhd_dev = container_of(eqn->on_dev, struct dg_gr_mhd, eqn);
    gkyl_cu_memcpy(&gr_mhd_dev->par.ch, &glm_ch, sizeof(double), GKYL_CU_MEMCPY_H2D);
  }
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_gr_mhd_cu_dev_inew(const struct gkyl_dg_gr_mhd_inp *inp)
{
  assert(false);
  return 0;
}

#endif
