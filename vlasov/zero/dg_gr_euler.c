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
  gkyl_array_release(gr_euler->node_geom);
  gkyl_array_release(gr_euler->face_frame);
  if (gr_euler->is_mapped) {
    gkyl_array_release(gr_euler->face_map);
    gkyl_array_release(gr_euler->vol_map);
  } else {
    gkyl_array_release(gr_euler->face_dens);
  }
  gkyl_array_release(gr_euler->press_fac);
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
  assert(inp->pos_map && inp->records->node_geom && inp->prim && inp->conf_flux_surf);
  assert(inp->records->press_fac);
  int cdim = inp->cbasis->ndim;
  gr_euler->cdim = cdim;
  // A grid mapped by mapc2p: the records of a gkyl_dg_geom with the nodes of the kernels (2 per
  // direction), and the position map is the identity.
  gr_euler->is_mapped = inp->records->is_mapped;
  assert(gr_euler->is_mapped ? inp->pos_map->is_identity : inp->records->face_dens != 0);
  int num_kernel_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    num_kernel_nodes *= inp->cbasis->poly_order + 1;
  }
  assert(!gr_euler->is_mapped || inp->records->num_vol_nodes == num_kernel_nodes);

  gr_euler->eqn.num_equations = inp->wv_eqn->num_equations;
  gr_euler->conf_range = *inp->conf_range;
  gr_euler->node_geom = gkyl_array_acquire(inp->records->node_geom);
  gr_euler->prim = gkyl_array_acquire(inp->prim);
  gr_euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  gr_euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  gr_euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  // Borrowed; kept alive by the acquired pos_map.
  gr_euler->jacob_pos = inp->pos_map->jacob_pos;
  gr_euler->eqn.boundary_surf_term = 0;
  // The interface fluxes: the Riemann solver of the wave equation object in the frames of the
  // nodes of the faces. The kernels take a frame per node: a record per node of every cell.
  gr_euler->eqn.num_face_flux = gr_euler->eqn.num_equations * gr_euler->num_surf;
  assert(inp->records->stride == 1);
  gr_euler->face_frame = gkyl_array_acquire(inp->records->face);
  gr_euler->face_stride = inp->records->stride;
  gr_euler->num_face_rec = inp->records->num_face_rec;
  gr_euler->face_dens = 0;
  gr_euler->face_map = gr_euler->vol_map = 0;
  gr_euler->num_face_map_rec = 0;
  if (gr_euler->is_mapped) {
    gr_euler->face_map = gkyl_array_acquire(inp->records->face_map);
    gr_euler->vol_map = gkyl_array_acquire(inp->records->vol_map);
    gr_euler->num_face_map_rec = inp->records->num_face_map_rec;
  } else {
    gr_euler->face_dens = gkyl_array_acquire(inp->records->face_dens);
  }
  gr_euler->press_fac = gkyl_array_acquire(inp->records->press_fac);
  // Flux boundary conditions of the edges: copy and reflecting edges on a mapped grid only (on the
  // grid without a map they are ghost-cell boundary conditions).
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_euler->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    gr_euler->ext_side[e] = 1;
    gr_euler->ext_sign[e] = 1.0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    bool is_ext = bc == GKYL_DG_FLUID_FLUX_BC_COPY || bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
    assert(bc != GKYL_DG_FLUID_FLUX_BC_ABSORB);
    assert(gr_euler->is_mapped || !is_ext);
    gr_euler->bc[e] = bc;
    // The reflection takes the trace on the edge, the copy that on the opposite face of the cell.
    int edge = e < cdim ? -1 : 1;
    bool is_reflect = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
    gr_euler->ext_side[e] = is_reflect ? edge : -edge;
    gr_euler->ext_sign[e] = is_reflect ? -1.0 : 1.0;
  }
  gr_euler->par = (gkyl_gr_euler_inp){.rp_type = WV_GR_EULER_RP_LAX};
  gr_euler->ultra_rel_par =
    (gkyl_gr_ultra_rel_euler_inp){.rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX, .gas_gamma = 0.0};
  if (inp->wv_eqn->type == GKYL_EQN_GR_EULER) {
    const struct wv_gr_euler *wv_gr_euler = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn);
    gr_euler->par = (gkyl_gr_euler_inp){
      .rp_type = gkyl_wv_gr_euler_rp_type(inp->wv_eqn),
      .eos = wv_gr_euler->sr.eos,
    };
  } else {
    const struct wv_gr_ultra_rel_euler *wv_gr_ultra_rel_euler =
      container_of(inp->wv_eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
    gr_euler->ultra_rel_par = (gkyl_gr_ultra_rel_euler_inp){
      .rp_type = gkyl_wv_gr_ultra_rel_euler_rp_type(inp->wv_eqn),
      .gas_gamma = wv_gr_ultra_rel_euler->sr.gas_gamma,
    };
  }
  gr_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_gr_euler_free);
}

struct gkyl_dg_eqn *
gkyl_dg_gr_euler_inew(const struct gkyl_dg_gr_euler_inp *inp)
{
  // The equation object has no device implementation.
  assert(!inp->use_gpu);
  struct dg_gr_euler *gr_euler = gkyl_malloc(sizeof(struct dg_gr_euler));
  dg_gr_euler_setup(gr_euler, inp);
  int cdim = inp->cbasis->ndim;
  int sys = inp->wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER ? 1 : 0;

  gr_euler->vol = dg_gr_euler_vol_kernels[sys].kernels[cdim - 1];
  gr_euler->mapped_vol = dg_gr_euler_mapped_vol_kernels[sys].kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    gr_euler->surf[d] = dg_gr_euler_surf_kernels[sys][d].kernels[cdim - 1];
    assert(gr_euler->surf[d]);
  }
  for (int d = 0; d < 3; ++d) {
    gr_euler->flux_surf[d] = 0;
    gr_euler->ultra_rel_flux_surf[d] = 0;
    gr_euler->mapped_flux_surf[d] = 0;
    gr_euler->ultra_rel_mapped_flux_surf[d] = 0;
    gr_euler->mapped_edge_flux_surf[d] = 0;
    gr_euler->ultra_rel_mapped_edge_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    if (sys == 1) {
      gr_euler->ultra_rel_flux_surf[d] =
        dg_gr_ultra_rel_euler_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->ultra_rel_mapped_flux_surf[d] =
        dg_gr_ultra_rel_euler_mapped_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->ultra_rel_mapped_edge_flux_surf[d] =
        dg_gr_ultra_rel_euler_mapped_edge_flux_surf_kernels[d].kernels[cdim - 1];
    } else {
      gr_euler->flux_surf[d] = dg_gr_euler_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->mapped_flux_surf[d] = dg_gr_euler_mapped_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->mapped_edge_flux_surf[d] =
        dg_gr_euler_mapped_edge_flux_surf_kernels[d].kernels[cdim - 1];
    }
  }
  bool is_mapped = gr_euler->is_mapped;
  if (sys == 1) {
    gr_euler->eqn.face_flux_term = is_mapped ? dg_gr_ultra_rel_euler_mapped_face_flux :
                                               dg_gr_ultra_rel_euler_face_flux;
  } else {
    gr_euler->eqn.face_flux_term = is_mapped ? dg_gr_euler_mapped_face_flux : dg_gr_euler_face_flux;
  }
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_euler->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = gr_euler->bc[e];
    if (bc == GKYL_DG_FLUID_FLUX_BC_AXIS) {
      gr_euler->eqn.boundary_face_flux_term[e] = dg_gr_euler_axis_face_flux;
    } else if (bc == GKYL_DG_FLUID_FLUX_BC_COPY || bc == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
      gr_euler->eqn.boundary_face_flux_term[e] =
        sys == 1 ? dg_gr_ultra_rel_euler_mapped_edge_face_flux : dg_gr_euler_mapped_edge_face_flux;
    }
  }

  gr_euler->eqn.vol_term = is_mapped ? dg_gr_euler_mapped_vol : dg_gr_euler_vol;
  gr_euler->eqn.surf_term = dg_gr_euler_surf;

  gr_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_euler->eqn.flags);
  gr_euler->eqn.on_dev = &gr_euler->eqn; // CPU eqn obj points to itself

  return &gr_euler->eqn;
}
