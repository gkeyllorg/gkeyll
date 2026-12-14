#include <string.h>

#include <gkyl_app.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_dg_gr_maxwell_geom.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_vlasov_chart_geom.h>
#include <gkyl_vlasov_triad_geom.h>

// Metric of the preset geometry of GR fields at a physical position, in the values of struct
// gkyl_gr_metric_point: the lapse, shift and spatial metric of the preset functions, and a zero
// gradient (the presets give none).
static void
vm_geom_preset_metric_point(double t, const double *xn, double *fout, void *ctx)
{
  struct vm_geom_preset_metric *preset = ctx;
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  struct gkyl_gr_metric_point mp = {0};
  double h_ij[6];
  preset->lapse_func(t, xn, &mp.lapse, &preset->ctx);
  preset->shift_func(t, xn, mp.shift, &preset->ctx);
  preset->h_ij_func(t, xn, h_ij, &preset->ctx);
  for (int c = 0; c < 6; ++c) {
    mp.metric[comp[c][0]][comp[c][1]] = mp.metric[comp[c][1]][comp[c][0]] = h_ij[c];
  }
  memcpy(fout, &mp, sizeof(mp));
}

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
                "spheroidal charts, r = 0 of the cylindrical and polar charts), and no other "
                "edge.");
    }
  }
}

// Check the axis edges of the topology against the chart of the app, for the GR field
// (vm_geom_check_chart_axis_edge): they are the poles of the spherical and spheroidal charts,
// whose faces take the pole flux. Exits with a message otherwise.
static void
vm_geom_check_chart_axis_edges(const struct gkyl_vlasov_app *app, const struct vm_geom *vmg)
{
  bool has_poles = vmg->chart == GKYL_CHART_SPH || vmg->chart == GKYL_CHART_SPHEROIDAL;
  for (int d = 0; d < app->cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      bool is_axis = app->field_bc[d][e] == GKYL_FIELD_THETA_POLE;
      // Deferred, not fundamental: the pole flux mirrors the field across a pole of the spherical
      // and spheroidal charts; the axis r = 0 of the cylindrical and polar charts has no such
      // flux for the field.
      if (is_axis && !(has_poles && d == 1)) {
        gkyl_exit("vm_geom: the field takes an axis edge of the topology (GKYL_TOPOLOGY_AXIS) "
                  "only on the poles of the spherical and spheroidal charts (theta = 0, pi).");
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
  // space without a spacetime), or the preset ones.
  bool use_chart = vmg->use_chart;
  void *ctx = use_chart ? (void *)&vmg->chart_ctx : (void *)&vmg->preset_metric.ctx;
  evalf_t lapse_func = use_chart ? gkyl_chart_eval_lapse : vmg->preset_metric.lapse_func;
  evalf_t shift_func = use_chart ? gkyl_chart_eval_shift : vmg->preset_metric.shift_func;
  evalf_t geom_factor_con_func =
    use_chart ? gkyl_chart_eval_div_metric_inv :
                gkyl_dg_gr_maxwell_preset_geom_factor_con(vmg->triad_preset_geom_type);
  evalf_t h_ij_func = use_chart ? gkyl_chart_eval_metric : vmg->preset_metric.h_ij_func;
  evalf_t h_ij_inv_func = use_chart ?
                            gkyl_chart_eval_metric_inv :
                            gkyl_dg_gr_maxwell_preset_h_ij_inv(vmg->triad_preset_geom_type);
  evalf_t det_h_func = use_chart ? gkyl_chart_eval_sqrt_det :
                                   gkyl_dg_gr_maxwell_preset_det_h(vmg->triad_preset_geom_type);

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
  if (use_chart) {
    vm_geom_check_chart_axis_edges(app, vmg);
  }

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
    struct gkyl_triad_geom_ctx triad_ctx = {.mass_bh = vmg->mass_bh, .spin_bh = vmg->spin_bh};
    // Without a preset geometry the vierbein is that of the chart and the spacetime of the app.
    struct gkyl_vlasov_chart_geom_ctx chart_geom_ctx = {.chart_ctx = vmg->chart_ctx, .vdim = vdim};

    struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *vierb_cov_proj =
      gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp
      ){
        .grid = &app->grid,
        .basis = &app->basis,
        .num_ret_vals = vdim * vdim,
        .polyorder = vm_app_inp->poly_order,
        .eval = vmg->use_preset_geom ?
                  gkyl_vlasov_triad_preset_vierbein(vdim, vmg->triad_preset_geom_type) :
                  gkyl_vlasov_chart_geom_eval_vierbein,
        .ctx = vmg->use_preset_geom ? (void *)&triad_ctx : (void *)&chart_geom_ctx,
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
        .eval = vmg->use_preset_geom ?
                  gkyl_vlasov_triad_preset_vierbein_inv(vdim, vmg->triad_preset_geom_type) :
                  gkyl_vlasov_chart_geom_eval_vierbein_inv,
        .ctx = vmg->use_preset_geom ? (void *)&triad_ctx : (void *)&chart_geom_ctx,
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

// Initialize geom object.
void
vm_geom_check_chart_symmetry(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx
)
{
  if (chart_ctx->chart == GKYL_CHART_CART) {
    return;
  }
  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    for (int k = 0; k < app->cdim; ++k) {
      xp[k] = xc[k];
    }
    if (app->has_mapc2p) {
      app->mapc2p(0.0, xc, xp, app->c2p_ctx);
    }
    err = fmax(err, gkyl_chart_symmetry_error(chart_ctx, 0.0, xp));
  }
  if (err > 1.0e-8) {
    gkyl_exit("vm_geom: the metric depends on a coordinate of the chart that the grid does not "
              "carry (a spacetime that is not symmetric about the axis of the chart): a grid of "
              "fewer than three directions needs the coordinates it leaves out to be those of a "
              "symmetry of the spacetime.");
  }
}

void
vm_geom_init(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  *vmg = (struct vm_geom){0};
  vmg->info = vm_app_inp->geom;
  vmg->spacetime = vm_app_inp->spacetime.metric;
  vmg->chart = vm_app_inp->geometry.chart;
  vmg->chart_param = vm_app_inp->geometry.spheroidal_parameter;

  // Set the black hole parameters
  vmg->mass_bh = vmg->info.mass_bh;
  vmg->spin_bh = vmg->info.spin_bh;

  // Set triad preset-geometry parameters (used by TRIAD/TRIAD_GR models).
  vmg->use_preset_geom = vmg->info.use_preset_geom;
  vmg->triad_preset_geom_type = vmg->info.triad_preset_geom_type;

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
  bool all_triad = true;
  for (int i = 0; i < vm_app_inp->num_species; ++i) {
    if (vm_app_inp->species[i].type == GKYL_SPECIES_FLUID) {
      continue;
    }
    enum gkyl_model_id model_id = vm_app_inp->species[i].kinetic.model_id;
    all_triad = all_triad && (model_id == GKYL_MODEL_TRIAD || model_id == GKYL_MODEL_TRIAD_GR);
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
  // A preset geometry is its own spacetime.
  if (vmg->spacetime && vmg->use_preset_geom) {
    gkyl_exit("vm_geom: a preset triad geometry (geom.use_preset_geom) takes no spacetime.");
  }

  // Metric of the GR geometry at a physical position: that of the spacetime of the app in its
  // chart (flat space without a spacetime), or the preset geometry of GR fields.
  vmg->spacetime_ctx =
    (struct gkyl_gr_spacetime_eval_ctx){.spacetime = vmg->spacetime, .ndim = app->cdim};
  vmg->preset_metric =
    (struct vm_geom_preset_metric){.ctx = {.mass_bh = vmg->mass_bh, .spin_bh = vmg->spin_bh}};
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
  vmg->use_chart = vmg->spacetime != 0 || !vmg->use_preset_geom;
  if (vmg->use_preset_geom && vmg->chart != GKYL_CHART_CART) {
    gkyl_exit("vm_geom: a preset triad geometry has its own coordinates; the chart of the "
              "geometry (geometry.chart) is then the Cartesian one.");
  }
  vmg->metric_func = 0;
  vmg->metric_ctx = 0;
  if (vmg->use_chart && (vmg->spacetime || vmg->has_gr_fields)) {
    // The fluids and the field have all three directions; a kinetic species checks its own.
    if (num_kinetic < vm_app_inp->num_species || vmg->has_gr_fields) {
      vm_geom_check_chart_symmetry(app, &vmg->chart_ctx);
    }
    vmg->metric_func = gkyl_chart_eval_metric_point;
    vmg->metric_ctx = &vmg->chart_ctx;
  } else if (vmg->has_gr_fields) {
    vmg->preset_metric.lapse_func = gkyl_dg_gr_maxwell_preset_lapse(vmg->triad_preset_geom_type);
    vmg->preset_metric.shift_func = gkyl_dg_gr_maxwell_preset_shift(vmg->triad_preset_geom_type);
    vmg->preset_metric.h_ij_func = gkyl_dg_gr_maxwell_preset_h_ij(vmg->triad_preset_geom_type);
    vmg->metric_func = vm_geom_preset_metric_point;
    vmg->metric_ctx = &vmg->preset_metric;
  }

  // If the fields are included, and are GR, then build the gr maxwell geometry
  if (vmg->has_gr_fields) {
    vm_dg_maxwell_geom_new(vm_app_inp, app, vmg);
  }
}

void
vm_geom_release(const gkyl_vlasov_app *app, const struct vm_geom *vmg)
{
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
