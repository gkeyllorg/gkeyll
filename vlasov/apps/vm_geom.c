#include <gkyl_app.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_dg_gr_fluid_geom.h>
#include <gkyl_dg_gr_maxwell_geom.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_vlasov_triad_geom.h>

// Create the dg-gr-maxwell geometry
static void
vm_dg_maxwell_geom_new(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  // populate the geometry context struct with mass and spin
  struct gkyl_dg_gr_maxwell_geom_ctx preset_ctx = {.mass_bh = vmg->mass_bh, .spin_bh = vmg->spin_bh};
  // Geometry functions and their context: those of the spacetime object when one is given, the
  // preset ones otherwise.
  struct gkyl_gr_spacetime_eval_ctx spacetime_ctx = {
    .spacetime = vmg->info.spacetime,
    .ndim = app->cdim,
  };
  bool use_spacetime = vmg->info.spacetime != 0;
  void *ctx = use_spacetime ? (void *)&spacetime_ctx : (void *)&preset_ctx;
  evalf_t lapse_func = use_spacetime ? gkyl_gr_spacetime_eval_lapse :
                                       gkyl_dg_gr_maxwell_preset_lapse(vmg->triad_preset_geom_type);
  evalf_t shift_func = use_spacetime ? gkyl_gr_spacetime_eval_shift :
                                       gkyl_dg_gr_maxwell_preset_shift(vmg->triad_preset_geom_type);
  evalf_t geom_factor_con_func =
    use_spacetime ? gkyl_gr_spacetime_eval_div_metric_inv :
                    gkyl_dg_gr_maxwell_preset_geom_factor_con(vmg->triad_preset_geom_type);
  evalf_t h_ij_func = use_spacetime ? gkyl_gr_spacetime_eval_metric :
                                      gkyl_dg_gr_maxwell_preset_h_ij(vmg->triad_preset_geom_type);
  evalf_t h_ij_inv_func = use_spacetime ?
                            gkyl_gr_spacetime_eval_metric_inv :
                            gkyl_dg_gr_maxwell_preset_h_ij_inv(vmg->triad_preset_geom_type);
  evalf_t det_h_func = use_spacetime ? gkyl_gr_spacetime_eval_sqrt_det :
                                       gkyl_dg_gr_maxwell_preset_det_h(vmg->triad_preset_geom_type);

  int is_np[3] = {1, 1, 1};
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  // Record which field boundaries of this rank's local range are theta poles:
  // the boundary must use the theta-pole BC and lie on the global domain edge
  // (a rank boundary inside a decomposed theta direction is not a pole).
  for (int i = 0; i < app->cdim; ++i) {
    const enum gkyl_field_bc_type *bc = i == 0 ? vm_app_inp->field.bcx :
                                        i == 1 ? vm_app_inp->field.bcy :
                                                 vm_app_inp->field.bcz;

    vmg->theta_pole_lo[i] = is_np[i] && bc[0] == GKYL_FIELD_THETA_POLE &&
                            app->local.lower[i] == app->global.lower[i];
    vmg->theta_pole_up[i] = is_np[i] && bc[1] == GKYL_FIELD_THETA_POLE &&
                            app->local.upper[i] == app->global.upper[i];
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

  // Orthonormal frames of the cell centers, one per direction, for the limiter of the field: the
  // frames of the spatial metric at the physical position of the center, built on the triples of
  // the faces in flat space (as the records of the faces are).
  vmg->gr_field_center_frame = 0;
  if (vm_app_inp->field.limit_em) {
    vmg->gr_field_center_frame = gkyl_array_new(
      GKYL_USER, app->cdim * sizeof(struct gkyl_gr_face_frame), app->local_ext.volume
    );
    const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &app->local);
    while (gkyl_range_iter_next(&iter)) {
      double xc[GKYL_MAX_CDIM] = {0.0}, xp[GKYL_MAX_CDIM] = {0.0}, h_ij[6];
      gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
      vm_pos_c2p(xc, xp, app->pos_map);
      struct gkyl_gr_metric_point mp = {0};
      lapse_func(0.0, xp, &mp.lapse, ctx);
      shift_func(0.0, xp, mp.shift, ctx);
      h_ij_func(0.0, xp, h_ij, ctx);
      for (int c = 0; c < 6; ++c) {
        mp.metric[comp[c][0]][comp[c][1]] = mp.metric[comp[c][1]][comp[c][0]] = h_ij[c];
      }
      const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(app->geom_ho, iter.idx);
      struct gkyl_gr_face_frame *frame =
        gkyl_array_fetch(vmg->gr_field_center_frame, gkyl_range_idx(&app->local_ext, iter.idx));
      for (int d = 0; d < app->cdim; ++d) {
        gkyl_gr_metric_point_face_frame(&mp, flat->norm[d], flat->tau1[d], flat->tau2[d], &frame[d]);
      }
    }
  }

  // Vierbeins used to transform GR-Maxwell fields into local Lorentz-force fields.
  if (vmg->has_gr_em_triad_coupling) {
    // vdim needed for vierbein size
    int vdim = app->vdim;
    struct gkyl_triad_geom_ctx triad_ctx = {.mass_bh = vmg->mass_bh, .spin_bh = vmg->spin_bh};

    struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *vierb_cov_proj =
      gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp
      ){
        .grid = &app->grid,
        .basis = &app->basis,
        .num_ret_vals = vdim * vdim,
        .polyorder = vm_app_inp->poly_order,
        .eval = gkyl_vlasov_triad_preset_vierbein(vdim, vmg->triad_preset_geom_type),
        .ctx = &triad_ctx,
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
        .eval = gkyl_vlasov_triad_preset_vierbein_inv(vdim, vmg->triad_preset_geom_type),
        .ctx = &triad_ctx,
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

// Create the geometry of the GR Euler fluid species from the spacetime: sampled once, at the
// physical positions of the nodes, on the host.
static void
vm_gr_fluid_geom_new(struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  struct gkyl_dg_gr_fluid_geom *sampler =
    gkyl_dg_gr_fluid_geom_inew(&(struct gkyl_dg_gr_fluid_geom_inp){
      .grid = &app->grid,
      .cbasis = &app->basis,
      .spacetime = vmg->info.spacetime,
      .geom = app->geom_ho,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  vmg->gr_node_geom =
    gkyl_array_new(GKYL_USER, gkyl_dg_gr_fluid_geom_node_size(&app->basis), app->local_ext.volume);
  vmg->gr_face_frame =
    gkyl_array_new(GKYL_USER, gkyl_dg_gr_fluid_geom_face_size(&app->basis), app->local_ext.volume);
  // The frames of the cell centers are read only by the characteristic limiter.
  vmg->gr_center_frame =
    vmg->has_gr_fluid_limiter ?
      gkyl_array_new(
        GKYL_USER, gkyl_dg_gr_fluid_geom_center_size(&app->basis), app->local_ext.volume
      ) :
      0;
  gkyl_dg_gr_fluid_geom_advance(
    sampler, 0.0, &app->local_ext, vmg->gr_node_geom, vmg->gr_face_frame, vmg->gr_center_frame
  );
  gkyl_dg_gr_fluid_geom_release(sampler);
}

// Initialize geom object.
void
vm_geom_init(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  *vmg = (struct vm_geom){0};
  vmg->info = vm_app_inp->geom;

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
  // The vierbeins and the Hamiltonian of kinetic species come from the preset geometry only.
  if (vmg->info.spacetime && num_kinetic > 0) {
    gkyl_exit(
      "vm_geom: a spacetime object sets the geometry of GR fields only; kinetic species need the preset geometry."
    );
  }

  // If the fields are included, and are GR, then build the gr maxwell geometry
  if (vmg->has_gr_fields) {
    vm_dg_maxwell_geom_new(vm_app_inp, app, vmg);
  }

  // GR Euler fluid species take their geometry from the spacetime.
  vmg->has_gr_fluids = false;
  vmg->has_gr_fluid_limiter = false;
  for (int i = 0; i < vm_app_inp->num_species; ++i) {
    if (vm_app_inp->species[i].type == GKYL_SPECIES_FLUID) {
      enum gkyl_eqn_type eqn_type = vm_app_inp->species[i].fluid.equation->type;
      bool is_gr_fluid = eqn_type == GKYL_EQN_GR_EULER || eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER;
      vmg->has_gr_fluids = vmg->has_gr_fluids || is_gr_fluid;
      vmg->has_gr_fluid_limiter = vmg->has_gr_fluid_limiter ||
                                  (is_gr_fluid && vm_app_inp->species[i].fluid.limit_fluid);
    }
  }
  if (vmg->has_gr_fluids && !vmg->info.spacetime) {
    gkyl_exit("vm_geom: GR Euler fluid species need a spacetime (geom.spacetime).");
  }
  if (vmg->has_gr_fluids) {
    vm_gr_fluid_geom_new(app, vmg);
  }
}

void
vm_geom_release(const gkyl_vlasov_app *app, const struct vm_geom *vmg)
{
  if (vmg->has_gr_fluids) {
    gkyl_array_release(vmg->gr_node_geom);
    gkyl_array_release(vmg->gr_face_frame);
    if (vmg->gr_center_frame) {
      gkyl_array_release(vmg->gr_center_frame);
    }
  }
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
    if (vmg->gr_field_center_frame) {
      gkyl_array_release(vmg->gr_field_center_frame);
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
