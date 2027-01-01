#include <assert.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

void
gkyl_dg_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_mhd *mhd = container_of(base, struct dg_mhd, eqn);
  gkyl_array_release(mhd->conf_flux_surf);
  gkyl_dg_node_geom_release(mhd->node_geom);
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
  assert(wv->type == GKYL_EQN_MHD);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->conf_flux_surf && inp->node_geom);
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(wv);
  // The eight-wave scheme is a finite-volume scheme (its source is that of the jumps of B_n).
  assert(divb == GKYL_MHD_DIVB_NONE || divb == GKYL_MHD_DIVB_GLM);
  int cdim = inp->cbasis->ndim;
  mhd->cdim = cdim;

  mhd->eqn.num_equations = wv->num_equations;
  mhd->conf_range = *inp->conf_range;
  mhd->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  mhd->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  mhd->eqn.num_face_flux = mhd->eqn.num_equations * mhd->num_surf;
  double sqrt_mu0 = sqrt(gkyl_wv_mhd_mu0(wv));
  mhd->par = (gkyl_mhd_inp){
    .rp_type = gkyl_wv_mhd_rp_type(wv),
    .divb = divb,
    .gas_gamma = gkyl_wv_mhd_gas_gamma(wv),
    .ch = gkyl_wv_mhd_glm_ch(wv),
    .sqrt_mu0 = sqrt_mu0,
    .rsqrt_mu0 = 1.0 / sqrt_mu0,
  };

  // The geometry at the nodes of the kernels, 2 per direction, with the Cartesian
  // components of the momentum and of the field (no chart).
  const struct gkyl_dg_node_geom *node_geom = inp->node_geom;
  assert(node_geom->cdim == cdim && node_geom->num_quad == inp->cbasis->poly_order + 1);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(node_geom->num_surf_quad == node_geom->num_quad);
  assert(node_geom->chart_src == 0);
  mhd->node_geom = gkyl_dg_node_geom_acquire(node_geom);
  mhd->face_frame = node_geom->face;
  mhd->face_map = node_geom->face_map;
  mhd->vol_map = node_geom->vol_map;
  mhd->stride = node_geom->stride;
  mhd->map_stride = node_geom->map_stride;
  mhd->num_surf_nodes = node_geom->num_surf_nodes;

  // Flux boundary conditions of the edges: copy and reflecting edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    mhd->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    mhd->ext_side[e] = 1;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(
      bc == GKYL_DG_FLUID_FLUX_BC_NONE || bc == GKYL_DG_FLUID_FLUX_BC_COPY ||
      bc == GKYL_DG_FLUID_FLUX_BC_REFLECT
    );
    mhd->bc[e] = bc;
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    mhd->ext_side[e] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? edge : -edge;
  }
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
  dg_mhd_set_kernels(mhd);
  for (int d = 0; d < mhd->cdim; ++d) {
    assert(mhd->surf[d]);
  }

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
