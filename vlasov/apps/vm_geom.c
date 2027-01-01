#include <string.h>

#include <gkyl_app.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_vlasov_chart_geom.h>

void
vm_geom_check_chart_axis_edge(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int dir,
  int edge, bool is_axis
)
{
  bool holds_edge = edge == 0 ? app->local.lower[dir] == app->global.lower[dir] :
                                app->local.upper[dir] == app->global.upper[dir];
  if (!holds_edge) {
    return;
  }
  // The cells of the local range next to the edge.
  struct gkyl_range edge_range;
  if (edge == 0) {
    gkyl_range_shorten_from_above(&edge_range, &app->local, dir, 1);
  } else {
    gkyl_range_shorten_from_below(&edge_range, &app->local, dir, 1);
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &edge_range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xc_edge[3] = {0.0}, xp[3] = {0.0}, xp_edge[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    for (int k = 0; k < app->cdim; ++k) {
      xc_edge[k] = xc[k];
    }
    xc_edge[dir] = edge == 0 ? app->grid.lower[dir] : app->grid.upper[dir];
    vm_pos_c2p(xc, xp, app->pos_map);
    vm_pos_c2p(xc_edge, xp_edge, app->pos_map);
    double sqrt_det, sqrt_det_edge;
    gkyl_chart_eval_sqrt_det(0.0, xp, &sqrt_det, (void *)chart_ctx);
    gkyl_chart_eval_sqrt_det(0.0, xp_edge, &sqrt_det_edge, (void *)chart_ctx);
    bool vanishes = !(fabs(sqrt_det_edge) > 1.0e-10 * fabs(sqrt_det));
    if (vanishes != is_axis) {
      gkyl_exit("vm_geom: the axis edges of the topology (GKYL_TOPOLOGY_AXIS) are the edges on "
                "which the volume element of the chart vanishes (the poles of the spherical and "
                "spheroidal charts, r = 0 of the cylindrical chart), and no other edge.");
    }
  }
}

double
vm_geom_wall_mixing(
  const struct gkyl_vlasov_app *app, const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir,
  int edge
)
{
  bool holds_edge = edge == 0 ? app->local.lower[dir] == app->global.lower[dir] :
                                app->local.upper[dir] == app->global.upper[dir];
  if (!holds_edge) {
    return 0.0;
  }
  // The cells of the local range next to the edge.
  struct gkyl_range edge_range;
  if (edge == 0) {
    gkyl_range_shorten_from_above(&edge_range, &app->local, dir, 1);
  } else {
    gkyl_range_shorten_from_below(&edge_range, &app->local, dir, 1);
  }
  double mixing = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &edge_range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    xc[dir] = edge == 0 ? app->grid.lower[dir] : app->grid.upper[dir];
    vm_pos_c2p(xc, xp, app->pos_map);
    mixing = fmax(mixing, gkyl_vlasov_chart_geom_wall_mixing(geom_ctx, dir, 0.0, xp));
  }
  return mixing;
}

double
vm_geom_triad_wall_mixing(
  const struct gkyl_vlasov_app *app, const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir,
  int edge
)
{
  bool holds_edge = edge == 0 ? app->local.lower[dir] == app->global.lower[dir] :
                                app->local.upper[dir] == app->global.upper[dir];
  if (!holds_edge) {
    return 0.0;
  }
  // The cells of the local range next to the edge.
  struct gkyl_range edge_range;
  if (edge == 0) {
    gkyl_range_shorten_from_above(&edge_range, &app->local, dir, 1);
  } else {
    gkyl_range_shorten_from_below(&edge_range, &app->local, dir, 1);
  }
  double mixing = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &edge_range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    xc[dir] = edge == 0 ? app->grid.lower[dir] : app->grid.upper[dir];
    vm_pos_c2p(xc, xp, app->pos_map);
    mixing = fmax(mixing, gkyl_vlasov_chart_geom_triad_wall_mixing(geom_ctx, dir, 0.0, xp));
  }
  return mixing;
}

// Check the axis edges of the topology against the chart of the app, for the GR field
// (vm_geom_check_chart_axis_edge): they are the poles of the spherical and spheroidal charts,
// whose faces take the pole flux, with theta the second direction. Exits with a message otherwise.
static void
vm_geom_check_chart_axis_edges(const struct gkyl_vlasov_app *app, const struct vm_geom *vmg)
{
  bool has_poles = vmg->chart == GKYL_CHART_SPH || vmg->chart == GKYL_CHART_SPHEROIDAL;
  int dirs[3];
  gkyl_chart_dirs(vmg->chart_ctx.coords, dirs);
  for (int d = 0; d < app->cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      bool is_axis = app->field_bc[d][e] == GKYL_FIELD_THETA_POLE;
      // Deferred, not fundamental: the pole flux mirrors the field across a pole of the spherical
      // and spheroidal charts with theta the second direction (the components along it change
      // sign); the axis r = 0 of the cylindrical chart has no such flux for the field.
      if (is_axis && !(has_poles && d == 1 && dirs[1] == 1)) {
        gkyl_exit("vm_geom: the field takes an axis edge of the topology (GKYL_TOPOLOGY_AXIS) "
                  "only on the poles of the spherical and spheroidal charts (theta = 0, pi), with "
                  "theta the second direction of the grid.");
      }
      vm_geom_check_chart_axis_edge(app, &vmg->chart_ctx, d, e, is_axis);
    }
  }
}

// Create the dg-gr-maxwell geometry
static void
vm_dg_maxwell_geom_new(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  // Geometry functions and their context: those of the spacetime of the app in its chart (flat
  // space without a spacetime).
  void *ctx = &vmg->chart_ctx;
  evalf_t lapse_func = gkyl_chart_eval_lapse;
  evalf_t shift_func = gkyl_chart_eval_shift;
  evalf_t geom_factor_con_func = gkyl_chart_eval_div_metric_inv;
  evalf_t h_ij_func = gkyl_chart_eval_metric;
  evalf_t h_ij_inv_func = gkyl_chart_eval_metric_inv;
  evalf_t det_h_func = gkyl_chart_eval_sqrt_det;

  int is_np[3] = {1, 1, 1};
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  // Record which field boundaries of this rank's local range are theta poles:
  // the boundary must use the theta-pole BC and lie on the global domain edge
  // (a rank boundary inside a decomposed theta direction is not a pole).
  for (int i = 0; i < app->cdim; ++i) {
    const enum gkyl_field_bc_type *bc = app->field_bc[i];

    vmg->theta_pole_lo[i] = is_np[i] && bc[0] == GKYL_FIELD_THETA_POLE &&
                            app->local.lower[i] == app->global.lower[i];
    vmg->theta_pole_up[i] = is_np[i] && bc[1] == GKYL_FIELD_THETA_POLE &&
                            app->local.upper[i] == app->global.upper[i];
  }
  vm_geom_check_chart_axis_edges(app, vmg);

  // Evaluation of geometry at surface and volume nodal points.
  // Lapse - \alpha in the ADM split
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *lapse_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 1,
      .polyorder = vm_app_inp->poly_order,
      .eval = lapse_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->lapse_init =
    gkyl_surf_and_vol_node_arrays_new(lapse_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(lapse_proj, 0.0, &app->local_ext, vmg->lapse_init);
  if (app->use_gpu) {
    vmg->lapse = gkyl_surf_and_vol_node_copy_to_device(vmg->lapse_init, app->cdim);
  } else {
    vmg->lapse = gkyl_surf_and_vol_node_arrays_acquire(vmg->lapse_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(lapse_proj);

  // shift - \beta^i components in the ADM split (contravariant)
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *shift_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 3,
      .polyorder = vm_app_inp->poly_order,
      .eval = shift_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->shift_init =
    gkyl_surf_and_vol_node_arrays_new(shift_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(shift_proj, 0.0, &app->local_ext, vmg->shift_init);
  if (app->use_gpu) {
    vmg->shift = gkyl_surf_and_vol_node_copy_to_device(vmg->shift_init, app->cdim);
  } else {
    vmg->shift = gkyl_surf_and_vol_node_arrays_acquire(vmg->shift_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(shift_proj);

  // geom_factor_con - contravariant factors for geometric source terms
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *geom_factor_con_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 3,
      .polyorder = vm_app_inp->poly_order,
      .eval = geom_factor_con_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->geom_factor_con_init =
    gkyl_surf_and_vol_node_arrays_new(geom_factor_con_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(
    geom_factor_con_proj, 0.0, &app->local_ext, vmg->geom_factor_con_init
  );
  if (app->use_gpu) {
    vmg->geom_factor_con =
      gkyl_surf_and_vol_node_copy_to_device(vmg->geom_factor_con_init, app->cdim);
  } else {
    vmg->geom_factor_con = gkyl_surf_and_vol_node_arrays_acquire(vmg->geom_factor_con_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(geom_factor_con_proj);

  // h_ij - Covariant components of the spatial metric (assumed to allways be a upper
  // triangular matrix of 6 unique elements)
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *h_ij_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 6,
      .polyorder = vm_app_inp->poly_order,
      .eval = h_ij_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->h_ij_init =
    gkyl_surf_and_vol_node_arrays_new(h_ij_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(h_ij_proj, 0.0, &app->local_ext, vmg->h_ij_init);
  if (app->use_gpu) {
    vmg->h_ij = gkyl_surf_and_vol_node_copy_to_device(vmg->h_ij_init, app->cdim);
  } else {
    vmg->h_ij = gkyl_surf_and_vol_node_arrays_acquire(vmg->h_ij_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(h_ij_proj);

  // h_ij_inv - Contravariant components of the spatial metric (upper triangular
  // matrix of 6 unique elements).
  // Allocate arrays for specified metric inverse
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *h_ij_inv_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 6,
      .polyorder = vm_app_inp->poly_order,
      .eval = h_ij_inv_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->h_ij_inv_init =
    gkyl_surf_and_vol_node_arrays_new(h_ij_inv_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(
    h_ij_inv_proj, 0.0, &app->local_ext, vmg->h_ij_inv_init
  );
  if (app->use_gpu) {
    vmg->h_ij_inv = gkyl_surf_and_vol_node_copy_to_device(vmg->h_ij_inv_init, app->cdim);
  } else {
    vmg->h_ij_inv = gkyl_surf_and_vol_node_arrays_acquire(vmg->h_ij_inv_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(h_ij_inv_proj);

  // Allocate arrays for the metric determinant (computed from J = sqrt(det(h_ij)))
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *det_h_proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = 1,
      .polyorder = vm_app_inp->poly_order,
      .eval = det_h_func,
      .ctx = ctx,
      .mask = vmg->excision_geom_mask,
      .ctx_excised = &vmg->chart_ctx_excised,
      // Sample the GR geometry at physical conf coordinates on mapped meshes.
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->det_h_init =
    gkyl_surf_and_vol_node_arrays_new(det_h_proj, app->local_ext.volume, app->use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(det_h_proj, 0.0, &app->local_ext, vmg->det_h_init);
  if (app->use_gpu) {
    vmg->det_h = gkyl_surf_and_vol_node_copy_to_device(vmg->det_h_init, app->cdim);
  } else {
    vmg->det_h = gkyl_surf_and_vol_node_arrays_acquire(vmg->det_h_init);
  }
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(det_h_proj);

  // Vierbeins used to transform GR-Maxwell fields into local Lorentz-force fields.
  if (vmg->has_gr_em_triad_coupling) {
    // vdim needed for vierbein size
    int vdim = app->vdim;
    // Vierbein of the chart and the spacetime of the app.
    struct gkyl_vlasov_chart_geom_ctx chart_geom_ctx = {.chart_ctx = vmg->chart_ctx, .vdim = vdim};

    struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *vierb_cov_proj =
      gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp
      ){
        .grid = &app->grid,
        .basis = &app->basis,
        .num_ret_vals = vdim * vdim,
        .polyorder = vm_app_inp->poly_order,
        .eval = gkyl_vlasov_chart_geom_eval_vierbein,
        .ctx = &chart_geom_ctx,
        // Sample the GR geometry at physical conf coordinates on mapped meshes.
        .c2p_func = vm_pos_c2p,
        .c2p_func_ctx = app->pos_map,
      });
    vmg->vierb_cov_init =
      gkyl_surf_and_vol_node_arrays_new(vierb_cov_proj, app->local_ext.volume, app->use_gpu);
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(
      vierb_cov_proj, 0.0, &app->local_ext, vmg->vierb_cov_init
    );
    if (app->use_gpu) {
      vmg->vierb_cov = gkyl_surf_and_vol_node_copy_to_device(vmg->vierb_cov_init, app->cdim);
    } else {
      vmg->vierb_cov = gkyl_surf_and_vol_node_arrays_acquire(vmg->vierb_cov_init);
    }
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(vierb_cov_proj);

    struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *vierb_con_proj =
      gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp
      ){
        .grid = &app->grid,
        .basis = &app->basis,
        .num_ret_vals = vdim * vdim,
        .polyorder = vm_app_inp->poly_order,
        .eval = gkyl_vlasov_chart_geom_eval_vierbein_inv,
        .ctx = &chart_geom_ctx,
        // Sample the GR geometry at physical conf coordinates on mapped meshes.
        .c2p_func = vm_pos_c2p,
        .c2p_func_ctx = app->pos_map,
      });
    vmg->vierb_con_init =
      gkyl_surf_and_vol_node_arrays_new(vierb_con_proj, app->local_ext.volume, app->use_gpu);
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(
      vierb_con_proj, 0.0, &app->local_ext, vmg->vierb_con_init
    );
    if (app->use_gpu) {
      vmg->vierb_con = gkyl_surf_and_vol_node_copy_to_device(vmg->vierb_con_init, app->cdim);
    } else {
      vmg->vierb_con = gkyl_surf_and_vol_node_arrays_acquire(vmg->vierb_con_init);
    }
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(vierb_con_proj);
  }
}

void
vm_geom_chart_point(const struct gkyl_vlasov_app *app, const double *xc, double *xp)
{
  if (app->has_mapc2p) {
    app->mapc2p(0.0, xc, xp, app->c2p_ctx);
  } else {
    vm_pos_c2p(xc, xp, app->pos_map);
  }
}

void
vm_geom_check_chart_symmetry(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int num_dirs
)
{
  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    vm_geom_chart_point(app, xc, xp);
    err = fmax(err, gkyl_chart_symmetry_error_dirs(chart_ctx, num_dirs, 0.0, xp));
  }
  if (err > 1.0e-8) {
    gkyl_exit("vm_geom: the metric of the chart and the spacetime depends on a coordinate that the "
              "grid does not carry and that is not held, along a direction of the state (a "
              "velocity direction of a kinetic species, a component of the momentum of a fluid or "
              "of the field): those coordinates must be coordinates of a symmetry "
              "(geometry.coordinates names the coordinates of the directions, geometry.held the "
              "held ones).");
  }
}

// Initialize geom object.
void
vm_geom_init(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  *vmg = (struct vm_geom){0};
  vmg->spacetime = vm_app_inp->spacetime.metric;
  vmg->chart = vm_app_inp->geometry.chart;
  vmg->chart_param = vm_app_inp->geometry.spheroidal_parameter;

  // Determine if gr-maxwell are used
  vmg->has_gr_fields = false;
  if ((vm_app_inp->skip_field == false) && (vm_app_inp->field.field_id == GKYL_FIELD_GR_D_B)) {
    vmg->has_gr_fields = true;
  }
  // (GR only) All coupled kinetic species are required to be either triad /
  // triad_gr. The species list mixes kinetic and fluid entries; only the
  // kinetic block carries a model_id, so scan the kinetic species and require at
  // least one.
  int num_kinetic = 0;
  bool all_triad = true, has_triad_gr = false;
  for (int i = 0; i < vm_app_inp->num_species; ++i) {
    if (vm_app_inp->species[i].type == GKYL_SPECIES_FLUID) {
      continue;
    }
    enum gkyl_model_id model_id = vm_app_inp->species[i].kinetic.model_id;
    all_triad = all_triad && (model_id == GKYL_MODEL_TRIAD || model_id == GKYL_MODEL_TRIAD_GR);
    has_triad_gr = has_triad_gr || model_id == GKYL_MODEL_TRIAD_GR;
    num_kinetic += 1;
  }
  // GR fields couple only to triad species: any other kinetic species would neither
  // feel the GR Lorentz force nor deposit a consistent current, so refuse it.
  if (vmg->has_gr_fields && !all_triad) {
    gkyl_exit(
      "vm_geom: GR-Maxwell fields (GKYL_FIELD_GR_D_B) couple only to GKYL_MODEL_TRIAD or GKYL_MODEL_TRIAD_GR kinetic species."
    );
  }
  vmg->has_gr_em_triad_coupling = vmg->has_gr_fields && num_kinetic > 0;
  // The Lorentz force and the current of the coupling are evaluated at the interior
  // Gauss-Legendre nodes of polynomial order 1.
  if (vmg->has_gr_em_triad_coupling && app->poly_order != 1) {
    gkyl_exit("vm_geom: GR-Maxwell fields coupled to kinetic species need polyOrder = 1.");
  }
  // Deferred, not fundamental: the buffer of the force factors of the velocity-space fluxes is
  // sized for the coupling of the triad model of a spacetime in one and two dimensions.
  if (vmg->has_gr_em_triad_coupling && app->cdim == 3 && has_triad_gr) {
    gkyl_exit("vm_geom: GR-Maxwell fields couple to GKYL_MODEL_TRIAD_GR kinetic species in 1x "
              "and 2x.");
  }
  // Metric of the GR geometry at a physical position: that of the spacetime of the app in its
  // chart (flat space without a spacetime).
  vmg->spacetime_ctx =
    (struct gkyl_gr_spacetime_eval_ctx){.spacetime = vmg->spacetime, .ndim = app->cdim};
  vmg->chart_ctx = (struct gkyl_chart_metric_ctx){
    .chart = vmg->chart,
    .chart_param = vmg->chart_param,
    .ndim = app->cdim,
    .spacetime = vmg->spacetime,
    .frame_rotation = vm_app_inp->spacetime.frame_rotation,
  };
  for (int c = 0; c < 3; ++c) {
    vmg->chart_ctx.coords[c] = vm_app_inp->geometry.coordinates[c];
    vmg->chart_ctx.is_held[c] = vm_app_inp->geometry.is_held[c];
    vmg->chart_ctx.held[c] = vm_app_inp->geometry.held[c];
  }
  vmg->chart_ctx_flat = vmg->chart_ctx;
  vmg->chart_ctx_flat.spacetime = 0;
  vmg->chart_ctx_flat.frame_rotation = 0.0;
  vmg->metric_func = 0;
  vmg->metric_ctx = 0;
  if (vmg->spacetime || vmg->has_gr_fields) {
    // The fluids and the field have all three directions; a kinetic species checks its own. In
    // the Cartesian chart they solve the slab of the spacetime (gkyl_gr_metric_point_slab).
    if (vmg->chart != GKYL_CHART_CART &&
        (num_kinetic < vm_app_inp->num_species || vmg->has_gr_fields)) {
      vm_geom_check_chart_symmetry(app, &vmg->chart_ctx, 3);
    }
    vmg->metric_func = gkyl_chart_eval_metric_point;
    vmg->metric_ctx = &vmg->chart_ctx;
  }

  vm_excision_init(vm_app_inp, app, vmg);

  // If the fields are included, and are GR, then build the gr maxwell geometry
  if (vmg->has_gr_fields) {
    vm_dg_maxwell_geom_new(vm_app_inp, app, vmg);
  }
}

struct gkyl_dg_geom *
vm_geom_dg_geom_acquire(struct gkyl_vlasov_app *app, int nquad, int nquad_surf, int ncurl)
{
  struct vm_geom *vmg = app->vm_geom;
  int nodes[3] = {nquad, nquad_surf > 0 ? nquad_surf : nquad, ncurl};
  for (int i = 0; i < vmg->num_dg_geom; ++i) {
    const int *have = vmg->dg_geom_nodes[i];
    if (have[0] == nodes[0] && have[1] == nodes[1] && have[2] == nodes[2]) {
      return gkyl_dg_geom_acquire(vmg->dg_geom[i]);
    }
  }
  assert(vmg->num_dg_geom < VM_GEOM_MAX_DG_GEOM);
  int idx = vmg->num_dg_geom++;
  vmg->dg_geom[idx] = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &app->grid,
    .range = &app->local_ext,
    .nquad = nquad,
    .nquad_surf = nquad_surf,
    .ncurl = ncurl,
    .mapc2p = app->mapc2p,
    .ctx = app->c2p_ctx,
  });
  for (int k = 0; k < 3; ++k) {
    vmg->dg_geom_nodes[idx][k] = nodes[k];
  }
  return gkyl_dg_geom_acquire(vmg->dg_geom[idx]);
}

// Whether two inputs of the node geometry ask for the same one (inputs in the form of
// vm_geom_node_geom_acquire: nquad_surf set, and the members that their source of the map does
// not read cleared).
static bool
vm_geom_node_geom_inp_is_same(
  const struct vm_geom_node_geom_inp *inp_a, const struct vm_geom_node_geom_inp *inp_b
)
{
  return inp_a->nquad == inp_b->nquad && inp_a->nquad_surf == inp_b->nquad_surf &&
         inp_a->ncurl == inp_b->ncurl && inp_a->use_map_geom == inp_b->use_map_geom &&
         inp_a->with_pos_jacob == inp_b->with_pos_jacob &&
         inp_a->metric_func == inp_b->metric_func && inp_a->metric_ctx == inp_b->metric_ctx &&
         inp_a->mask == inp_b->mask && inp_a->with_center == inp_b->with_center &&
         inp_a->map_with_sqrt_det == inp_b->map_with_sqrt_det &&
         inp_a->with_fluid_terms == inp_b->with_fluid_terms;
}

struct gkyl_dg_node_geom *
vm_geom_node_geom_acquire(struct gkyl_vlasov_app *app, const struct vm_geom_node_geom_inp *inp)
{
  struct vm_geom *vmg = app->vm_geom;
  // What the input asks for: the Jacobian of the position map enters only without the geometry
  // of the map and on a map that is not the identity, the curl nodes only with that geometry.
  struct vm_geom_node_geom_inp ask = *inp;
  ask.nquad_surf = inp->nquad_surf > 0 ? inp->nquad_surf : inp->nquad;
  ask.ncurl = inp->use_map_geom ? inp->ncurl : 0;
  ask.with_pos_jacob = inp->with_pos_jacob && !inp->use_map_geom && !app->pos_map->is_identity;
  for (int i = 0; i < vmg->num_node_geom; ++i) {
    if (vm_geom_node_geom_inp_is_same(&vmg->node_geom_inp[i], &ask)) {
      return gkyl_dg_node_geom_acquire(vmg->node_geom[i]);
    }
  }
  assert(vmg->num_node_geom < VM_GEOM_MAX_NODE_GEOM);
  int idx = vmg->num_node_geom++;
  struct gkyl_dg_geom *dg_geom =
    inp->use_map_geom ? vm_geom_dg_geom_acquire(app, inp->nquad, inp->nquad_surf, inp->ncurl) : 0;
  bool with_pos_jacob = inp->with_pos_jacob && !app->pos_map->is_identity;
  vmg->node_geom[idx] = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &app->grid,
    .conf_basis = &app->basis,
    .range = &app->local_ext,
    .num_quad = inp->nquad,
    .num_surf_quad = inp->nquad_surf,
    .dg_geom = dg_geom,
    .jacob_pos = with_pos_jacob ? app->pos_map->jacob_pos_host : 0,
    .c2p_func = vm_pos_c2p,
    .c2p_func_ctx = app->pos_map,
    .metric_func = inp->metric_func,
    .metric_ctx = inp->metric_ctx,
    .mask = inp->mask,
    .with_center = inp->with_center,
    .map_with_sqrt_det = inp->map_with_sqrt_det,
    .with_fluid_terms = inp->with_fluid_terms,
    .use_gpu = app->use_gpu,
  });
  vmg->node_geom_inp[idx] = ask;
  if (dg_geom) {
    gkyl_dg_geom_release(dg_geom);
  }
  return gkyl_dg_node_geom_acquire(vmg->node_geom[idx]);
}

void
vm_geom_release(const gkyl_vlasov_app *app, const struct vm_geom *vmg)
{
  for (int i = 0; i < vmg->num_node_geom; ++i) {
    gkyl_dg_node_geom_release(vmg->node_geom[i]);
  }
  for (int i = 0; i < vmg->num_dg_geom; ++i) {
    gkyl_dg_geom_release(vmg->dg_geom[i]);
  }
  vm_excision_release(vmg);
  // Release all variables associated with vm geom for dg-gr-maxwells
  if (vmg->has_gr_fields) {
    gkyl_surf_and_vol_node_arrays_release(vmg->lapse);
    gkyl_surf_and_vol_node_arrays_release(vmg->shift);
    gkyl_surf_and_vol_node_arrays_release(vmg->geom_factor_con);
    gkyl_surf_and_vol_node_arrays_release(vmg->h_ij);
    gkyl_surf_and_vol_node_arrays_release(vmg->h_ij_inv);
    gkyl_surf_and_vol_node_arrays_release(vmg->det_h);
    if (vmg->has_gr_em_triad_coupling) {
      gkyl_surf_and_vol_node_arrays_release(vmg->vierb_cov);
      gkyl_surf_and_vol_node_arrays_release(vmg->vierb_con);
    }
    gkyl_surf_and_vol_node_arrays_release(vmg->lapse_init);
    gkyl_surf_and_vol_node_arrays_release(vmg->shift_init);
    gkyl_surf_and_vol_node_arrays_release(vmg->geom_factor_con_init);
    gkyl_surf_and_vol_node_arrays_release(vmg->h_ij_init);
    gkyl_surf_and_vol_node_arrays_release(vmg->h_ij_inv_init);
    gkyl_surf_and_vol_node_arrays_release(vmg->det_h_init);
    if (vmg->has_gr_em_triad_coupling) {
      gkyl_surf_and_vol_node_arrays_release(vmg->vierb_cov_init);
      gkyl_surf_and_vol_node_arrays_release(vmg->vierb_con_init);
    }
  }
}
