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
  gkyl_dg_node_geom_release(sr_mhd->node_geom);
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
  assert(inp->prim && inp->conf_flux_surf && inp->node_geom);
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(wv);
  // The eight-wave scheme is a finite-volume scheme (its source is that of the jumps of B_n).
  assert(divb == GKYL_MHD_DIVB_NONE || divb == GKYL_MHD_DIVB_GLM);
  int cdim = inp->cbasis->ndim;
  sr_mhd->cdim = cdim;

  sr_mhd->eqn.num_equations = wv->num_equations;
  sr_mhd->conf_range = *inp->conf_range;
  sr_mhd->prim = gkyl_array_acquire(inp->prim);
  sr_mhd->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  sr_mhd->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  sr_mhd->eqn.num_face_flux = sr_mhd->eqn.num_equations * sr_mhd->num_surf;
  sr_mhd->par = (gkyl_sr_mhd_inp){
    .rp_type = gkyl_wv_sr_mhd_rp_type(wv),
    .divb = divb,
    .eos = container_of(wv, struct wv_sr_mhd, eqn)->eos,
    .ch = gkyl_wv_mhd_glm_ch(wv),
  };

  // The geometry at the nodes of the kernels, 2 per direction, with the Cartesian
  // components of the momentum and of the field (no chart).
  const struct gkyl_dg_node_geom *node_geom = inp->node_geom;
  assert(node_geom->cdim == cdim && node_geom->num_quad == inp->cbasis->poly_order + 1);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(node_geom->num_surf_quad == node_geom->num_quad);
  assert(node_geom->chart_src == 0);
  sr_mhd->node_geom = gkyl_dg_node_geom_acquire(node_geom);
  sr_mhd->face_frame = node_geom->face;
  sr_mhd->face_map = node_geom->face_map;
  sr_mhd->vol_map = node_geom->vol_map;
  sr_mhd->stride = node_geom->stride;
  sr_mhd->map_stride = node_geom->map_stride;
  sr_mhd->num_surf_nodes = node_geom->num_surf_nodes;

  // Flux boundary conditions of the edges: copy and reflecting edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    sr_mhd->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    sr_mhd->ext_side[e] = 1;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(
      bc == GKYL_DG_FLUID_FLUX_BC_NONE || bc == GKYL_DG_FLUID_FLUX_BC_COPY ||
      bc == GKYL_DG_FLUID_FLUX_BC_REFLECT
    );
    sr_mhd->bc[e] = bc;
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    sr_mhd->ext_side[e] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? edge : -edge;
  }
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
  dg_sr_mhd_set_kernels(sr_mhd);
  for (int d = 0; d < sr_mhd->cdim; ++d) {
    assert(sr_mhd->surf[d]);
  }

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
