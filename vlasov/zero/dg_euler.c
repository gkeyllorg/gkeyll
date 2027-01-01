#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_euler_priv.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_util.h>

void
gkyl_dg_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_euler *euler = container_of(base, struct dg_euler, eqn);
  gkyl_array_release(euler->conf_flux_surf);
  gkyl_dg_node_geom_release(euler->node_geom);

  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    struct dg_euler *euler_cu = container_of(base->on_dev, struct dg_euler, eqn);
    gkyl_cu_free(euler_cu);
  }
  gkyl_free(euler);
}

void
dg_euler_setup(struct dg_euler *euler, const struct gkyl_dg_euler_inp *inp)
{
  const struct gkyl_basis *cbasis = inp->cbasis;
  const struct gkyl_wv_eqn *wv_eqn = inp->wv_eqn;
  int cdim = cbasis->ndim;
  assert(cbasis->poly_order == 1);
  assert(
    cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->conf_flux_surf);

  euler->eqn_type = wv_eqn->type;
  euler->cdim = cdim;
  euler->conf_range = *inp->conf_range;
  euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  euler->num_surf = cdim == 1 ? 1 : cbasis->num_basis / (cbasis->poly_order + 1);
  euler->eqn.num_equations = wv_eqn->num_equations;
  euler->eqn.num_face_flux = euler->eqn.num_equations * euler->num_surf;

  euler->euler_par = (gkyl_euler_inp){.rp_type = WV_EULER_RP_ROE, .gas_gamma = 0.0};
  euler->iso_euler_par = (gkyl_iso_euler_inp){.rp_type = WV_ISO_EULER_RP_LAX, .vt = 0.0};
  if (wv_eqn->type == GKYL_EQN_ISO_EULER) {
    euler->iso_euler_par = (gkyl_iso_euler_inp){
      .rp_type = gkyl_wv_iso_euler_rp_type(wv_eqn),
      .vt = gkyl_wv_iso_euler_vt(wv_eqn),
    };
    euler->param = euler->iso_euler_par.vt;
  } else {
    euler->euler_par = (gkyl_euler_inp){
      .rp_type = gkyl_wv_euler_rp_type(wv_eqn),
      .gas_gamma = gkyl_wv_euler_gas_gamma(wv_eqn),
    };
    euler->param = euler->euler_par.gas_gamma;
  }

  // The geometry at the nodes of the kernels, poly_order + 1 per direction.
  const struct gkyl_dg_node_geom *node_geom = inp->node_geom;
  assert(node_geom->cdim == cdim && node_geom->num_quad == cbasis->poly_order + 1);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(node_geom->num_surf_quad == node_geom->num_quad);
  euler->node_geom = gkyl_dg_node_geom_acquire(node_geom);
  euler->face_frame = node_geom->face;
  euler->face_map = node_geom->face_map;
  euler->metric_vol = node_geom->vol;
  euler->vol_map = node_geom->vol_map;
  euler->chart_src = node_geom->chart_src;
  euler->stride = node_geom->stride;
  euler->map_stride = node_geom->map_stride;
  euler->num_surf_nodes = node_geom->num_surf_nodes;
  assert(euler->num_surf_nodes <= DG_EULER_MAX_SURF_NODES);

  // Flux boundary conditions of the edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    euler->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    euler->edge_type[e] = GKYL_FLUID_EDGE_OPEN;
    euler->ext_side[e] = 1;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(euler->chart_src || bc != GKYL_DG_FLUID_FLUX_BC_AXIS);
    euler->bc[e] = bc;
    if (bc == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
      euler->edge_type[e] = GKYL_FLUID_EDGE_REFLECT;
    } else if (bc == GKYL_DG_FLUID_FLUX_BC_ABSORB) {
      euler->edge_type[e] = GKYL_FLUID_EDGE_ABSORB;
    }
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    euler->ext_side[e] = euler->edge_type[e] == GKYL_FLUID_EDGE_OPEN ? -edge : edge;
  }
  euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_euler_free);
}

struct gkyl_dg_eqn *
gkyl_dg_euler_inew(const struct gkyl_dg_euler_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_euler_cu_dev_inew(inp);
  }
#endif
  struct dg_euler *euler = gkyl_malloc(sizeof(struct dg_euler));
  dg_euler_setup(euler, inp);
  dg_euler_set_kernels(euler);
  for (int d = 0; d < euler->cdim; ++d) {
    assert(euler->surf[d]);
  }

  euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(euler->eqn.flags);
  euler->eqn.on_dev = &euler->eqn; // CPU eqn obj points to itself

  return &euler->eqn;
}

void
gkyl_dg_euler_wall_flux(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid, int dir, int edge,
  const struct gkyl_range *skin_range, struct gkyl_array *flux_int
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(flux_int)) {
    gkyl_dg_euler_wall_flux_cu(eqn, grid, dir, edge, skin_range, flux_int);
    return;
  }
#endif
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, skin_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(skin_range, iter.idx);
    dg_euler_wall_flux_cell(
      euler, dir, edge, iter.idx, grid->dx, (double *)gkyl_array_fetch(flux_int, loc)
    );
  }
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_euler_cu_dev_inew(const struct gkyl_dg_euler_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_euler_wall_flux_cu(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid, int dir, int edge,
  const struct gkyl_range *skin_range, struct gkyl_array *flux_int
)
{
  assert(false);
}

#endif
