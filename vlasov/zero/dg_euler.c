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
  gkyl_vlasov_position_map_release(euler->pos_map);
  if (euler->is_mapped) {
    gkyl_dg_metric_records_release(euler->records);
  } else {
    gkyl_array_release(euler->u);
    gkyl_array_release(euler->p);
    gkyl_wave_geom_release(euler->geom);
  }

  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    struct dg_euler *euler_cu = container_of(base->on_dev, struct dg_euler, eqn);
    gkyl_cu_free(euler_cu);
  }
  gkyl_free(euler);
}

void
dg_euler_face_flux_setup(struct dg_euler *euler, const struct gkyl_dg_euler_inp *inp)
{
  const struct gkyl_wv_eqn *wv_eqn = inp->wv_eqn;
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
  // The grid mapped by mapc2p: its records have one element per cell, with the nodes of the
  // kernels (poly_order + 1 per direction), and the position map is the identity.
  euler->is_mapped = inp->records != 0;
  euler->records = 0;
  euler->geom = 0;
  euler->face_frame = euler->face_map = euler->metric_vol = euler->vol_map = 0;
  euler->chart_src = 0;
  euler->is_chart = false;
  euler->num_face_rec = euler->num_face_map_rec = 0;
  if (euler->is_mapped) {
    const struct gkyl_dg_metric_records *records = inp->records;
    int num_vol_nodes = 1;
    for (int d = 0; d < euler->cdim; ++d) {
      num_vol_nodes *= inp->cbasis->poly_order + 1;
    }
    assert(records->is_mapped && records->cdim == euler->cdim);
    assert(records->num_vol_nodes == num_vol_nodes);
    assert(inp->pos_map->is_identity);
    euler->records = gkyl_dg_metric_records_acquire(records);
    euler->face_frame = records->face;
    euler->face_map = records->face_map;
    euler->metric_vol = records->vol;
    euler->vol_map = records->vol_map;
    euler->chart_src = records->chart_src;
    euler->is_chart = records->chart_src != 0;
    euler->num_face_rec = records->num_face_rec;
    euler->num_face_map_rec = records->num_face_map_rec;
  } else {
    assert(inp->geom);
    euler->geom = gkyl_wave_geom_acquire(inp->geom);
  }
  // Copy and reflecting edges are flux boundary conditions on a mapped grid only (on a grid
  // without the map they are ghost-cell boundary conditions).
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    euler->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    euler->ext_side[e] = 1;
    euler->ext_sign[e] = 1.0;
  }
  for (int e = 0; e < 2 * euler->cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    bool is_ext = bc == GKYL_DG_FLUID_FLUX_BC_COPY || bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
    assert(euler->is_mapped || !is_ext);
    assert(euler->is_chart || bc != GKYL_DG_FLUID_FLUX_BC_AXIS);
    euler->bc[e] = bc;
    // The reflection takes the trace on the edge, the copy that on the opposite face of the cell.
    int edge = e < euler->cdim ? -1 : 1;
    bool is_reflect = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
    euler->ext_side[e] = is_reflect ? edge : -edge;
    euler->ext_sign[e] = is_reflect ? -1.0 : 1.0;
  }
  euler->eqn.num_face_flux = euler->eqn.num_equations * euler->num_surf;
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

  const struct gkyl_basis *cbasis = inp->cbasis;
  const struct gkyl_wv_eqn *wv_eqn = inp->wv_eqn;
  int cdim = cbasis->ndim;
  int poly_order = cbasis->poly_order;

  assert(poly_order == 1);
  assert(
    cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  bool is_iso = wv_eqn->type == GKYL_EQN_ISO_EULER;

  euler->eqn_type = wv_eqn->type;
  euler->eqn.num_equations = wv_eqn->num_equations;
  euler->cdim = cdim;
  euler->num_surf = cdim == 1 ? 1 : cbasis->num_basis / (poly_order + 1);

  // The position map: the kernels take the Jacobian of each cell (1 on an identity map).
  assert(inp->pos_map);
  euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  euler->jacob_pos = inp->pos_map->jacob_pos; // Borrowed; kept alive by the acquired pos_map.
  euler->jacob_stride = poly_order + 1;

  // The flow velocity and the pressure, read by the volume term of a grid without the map mapc2p.
  assert(inp->conf_flux_surf);
  euler->u = euler->p = 0;
  if (!inp->records) {
    assert(inp->u && inp->p);
    euler->u = gkyl_array_acquire(inp->u);
    euler->p = gkyl_array_acquire(inp->p);
  }
  euler->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  euler->conf_range = *inp->conf_range;

  dg_euler_face_flux_setup(euler, inp);
  dg_euler_set_kernels(euler);
  for (int d = 0; d < cdim; ++d) {
    assert(euler->surf[d]);
  }

  euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(euler->eqn.flags);
  euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_euler_free);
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
