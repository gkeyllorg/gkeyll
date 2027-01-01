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
  gkyl_dg_node_geom_release(sr_ultra_rel_euler->node_geom);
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
  assert(inp->prim && inp->conf_flux_surf);
  int cdim = inp->cbasis->ndim;
  sr_ultra_rel_euler->cdim = cdim;

  sr_ultra_rel_euler->eqn.num_equations = inp->wv_eqn->num_equations;
  sr_ultra_rel_euler->conf_range = *inp->conf_range;
  sr_ultra_rel_euler->prim = gkyl_array_acquire(inp->prim);
  sr_ultra_rel_euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  sr_ultra_rel_euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  sr_ultra_rel_euler->eqn.num_face_flux =
    sr_ultra_rel_euler->eqn.num_equations * sr_ultra_rel_euler->num_surf;
  sr_ultra_rel_euler->par = (gkyl_sr_ultra_rel_euler_inp){
    .rp_type = gkyl_wv_sr_ultra_rel_euler_rp_type(inp->wv_eqn),
    .gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(inp->wv_eqn),
  };

  // The geometry at the nodes of the kernels, 2 per direction, with the Cartesian
  // components of the momentum (no chart).
  const struct gkyl_dg_node_geom *node_geom = inp->node_geom;
  assert(node_geom->cdim == cdim && node_geom->num_quad == inp->cbasis->poly_order + 1);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(node_geom->num_surf_quad == node_geom->num_quad);
  assert(node_geom->chart_src == 0);
  sr_ultra_rel_euler->node_geom = gkyl_dg_node_geom_acquire(node_geom);
  sr_ultra_rel_euler->face_frame = node_geom->face;
  sr_ultra_rel_euler->face_map = node_geom->face_map;
  sr_ultra_rel_euler->vol_map = node_geom->vol_map;
  sr_ultra_rel_euler->stride = node_geom->stride;
  sr_ultra_rel_euler->map_stride = node_geom->map_stride;
  sr_ultra_rel_euler->num_surf_nodes = node_geom->num_surf_nodes;
  assert(sr_ultra_rel_euler->num_surf_nodes <= DG_SR_ULTRA_REL_EULER_MAX_SURF_NODES);

  // Flux boundary conditions of the edges: copy and reflecting edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    sr_ultra_rel_euler->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    sr_ultra_rel_euler->ext_side[e] = 1;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(
      bc == GKYL_DG_FLUID_FLUX_BC_NONE || bc == GKYL_DG_FLUID_FLUX_BC_COPY ||
      bc == GKYL_DG_FLUID_FLUX_BC_REFLECT
    );
    sr_ultra_rel_euler->bc[e] = bc;
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    sr_ultra_rel_euler->ext_side[e] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? edge : -edge;
  }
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
  dg_sr_ultra_rel_euler_set_kernels(sr_ultra_rel_euler);
  for (int d = 0; d < sr_ultra_rel_euler->cdim; ++d) {
    assert(sr_ultra_rel_euler->surf[d]);
  }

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
