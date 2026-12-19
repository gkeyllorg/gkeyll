#include <assert.h>
#include <gkyl_vlasov_priv.h>

// Assemble the forces acting on the species: q/m*(E, B) in qmem (applied
// acceleration, external EM field, and the Maxwell or GR-Maxwell field) and the
// total potentials (q/m*(phi + phi_ext) + phi_g, q/m*A_ext) in pot_tot for
// Vlasov-Poisson.
static void
vm_species_collisionless_calc_force(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *em
)
{
  gkyl_array_clear(cls->qmem, 0.0);
  if (cls->has_app_accel) {
    gkyl_array_accumulate_range(cls->qmem, 1.0, cls->app_accel, &app->local);
  }

  if (app->field->has_ext_em) {
    gkyl_array_accumulate_range(cls->qmem, cls->qbym, app->field->ext_em, &app->local);
  }

  if (vms->field_id == GKYL_FIELD_E_B) {
    // The Lorentz force uses the physical E, B. On a mapped grid the field stores
    // J*E, J*B, so divide out the conf Jacobian first (identity map => no buffer).
    const struct gkyl_array *em_force = em;
    if (cls->em_no_J) {
      gkyl_vlasov_position_map_divide_jacobpos_conf(
        vms->pos_map, &app->local, cls->em_no_J->ncomp, em, cls->em_no_J
      );
      em_force = cls->em_no_J;
    }
    gkyl_array_accumulate_range(cls->qmem, cls->qbym, em_force, &app->local);
  } else if (cls->has_gr_em_triad_coupling) {
    gkyl_dg_gr_maxwell_lorentz_conf_advance(
      cls->calc_lorentz, &app->local, app->vm_geom->lapse, app->vm_geom->shift, app->vm_geom->h_ij,
      app->vm_geom->h_ij_inv, app->vm_geom->det_h, app->vm_geom->vierb_cov, app->vm_geom->vierb_con,
      em, cls->qmem
    );
  } else if (vms->field_id == GKYL_FIELD_PHI) {
    // Total potentials: q/m times the external (phi, A), plus each solved
    // potential weighted by its coupling to this species (q/m for the
    // electrostatic potential, 1 for the gravitational one).
    if (app->field->has_ext_pot) {
      gkyl_array_set_offset(cls->pot_tot, cls->qbym, app->field->ext_pot, 0);
    } else {
      gkyl_array_clear(cls->pot_tot, 0.0);
    }
    for (int p = 0; p < app->field->num_pots; ++p) {
      const struct vp_potential *pot = &app->field->pots[p];
      double weight = pot->force_weight(pot, vms->charge, vms->mass);
      gkyl_array_accumulate_offset(cls->pot_tot, weight, pot->phi, 0);
    }
  }
}

static void
vm_species_collisionless_rhs_enabled(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  // Divide out velocity-space Jacobian.
  gkyl_vlasov_velocity_map_divide_jacobvel(
    vms->vel_map, &app->basis, &vms->basis, &vms->local, fin, vms->f_no_J
  );

  // Compute the surface expansion of the phase space flux in configuration space.
  if (vms->model_id == GKYL_MODEL_TRIAD || vms->hamil_id == GKYL_HAMIL_PHASE) {
    gkyl_dg_vlasov_conf_flux_surf_advance(
      cls->calc_conf_flux, &app->local, &vms->local, &vms->local_ext, vms->conf_poisson_tensor_surf,
      vms->hamil, fin, cls->conf_rate_surf, vms->cflrate, cls->conf_flux_surf
    );
  }

  // Compute the surface expansion of the phase space flux in velocity space.
  gkyl_dg_vlasov_vel_flux_surf_advance(
    cls->calc_vel_flux, &app->local, &vms->local, vms->conf_poisson_tensor, vms->hamil, cls->qmem,
    cls->pot_tot, vms->rad, vms->f_no_J, cls->vel_rate_surf, vms->cflrate, cls->vel_flux_surf
  );

  gkyl_hyper_dg_advance(cls->slvr, &vms->local, fin, vms->cflrate, rhs);

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}

// Collisionless terms of a species with reflecting walls: the flux that left through the walls
// returns.
static void
vm_species_collisionless_rhs_walls(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  vm_species_collisionless_rhs_enabled(app, vms, cls, fin, em, rhs);

  struct timespec wst = gkyl_wall_clock();
  gkyl_dg_vlasov_wall_advance(cls->wall, fin, rhs);
  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}

static void
vm_species_collisionless_rhs_disabled(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  // Do nothing.
}

// Context of vm_species_wall_point.
struct vm_species_wall_ctx {
  const struct gkyl_vlasov_app *app; // Vlasov app.
  const struct vm_species *vms; // Species.
};

// Hamiltonian of a particle of a species with a triad or canonical Poisson-bracket model at a
// point of a wall (gkyl_dg_vlasov_wall_point_t).
static void
vm_species_wall_point(
  int dir, int edge, const double *xc, struct gkyl_dg_vlasov_wall_point *wall_point, void *ctx
)
{
  const struct vm_species_wall_ctx *wc = ctx;
  const struct vm_species *vms = wc->vms;
  double xcomp[3] = {0.0}, xphys[3] = {0.0};
  for (int d = 0; d < wc->app->cdim; ++d) {
    xcomp[d] = xc[d];
  }
  vm_pos_c2p(xcomp, xphys, wc->app->pos_map);
  bool is_triad = vms->model_id == GKYL_MODEL_TRIAD_GR;
  bool is_rel = vms->model_id != GKYL_MODEL_CANONICAL_PB;
  gkyl_vlasov_chart_geom_wall_point(
    &vms->chart_geom_ctx, is_triad, is_rel, 0.0, xphys, wall_point->mom_metric, wall_point->shift
  );
}

// Updater of the reflecting walls of a species on the edges this rank holds (NULL without one).
// The triad model of flat space and the models without a geometry have the identity Hamiltonian
// in their momenta; the others take theirs from the geometry of the chart.
static struct gkyl_dg_vlasov_wall *
vm_species_collisionless_wall_new(
  const struct gkyl_vlasov_app *app, const struct vm_species *vms,
  const struct vm_collisionless *cls
)
{
  bool has_geom = vms->model_id == GKYL_MODEL_TRIAD_GR ||
                  vms->model_id == GKYL_MODEL_CANONICAL_PB ||
                  vms->model_id == GKYL_MODEL_CANONICAL_PB_GR;
  struct vm_species_wall_ctx wall_ctx = {.app = app, .vms = vms};
  struct gkyl_dg_vlasov_wall_inp inp = {
    .phase_grid = &vms->grid,
    .phase_basis = &vms->basis,
    .cdim = app->cdim,
    .phase_range = &vms->local,
    .equation = cls->eqn,
    .vel_map = vms->vel_map,
    .is_rel = vms->model_id == GKYL_MODEL_SR || vms->model_id == GKYL_MODEL_TRIAD_GR ||
              vms->model_id == GKYL_MODEL_CANONICAL_PB_GR,
    .wall_point = has_geom ? vm_species_wall_point : 0,
    .wall_point_ctx = &wall_ctx,
    .use_gpu = app->use_gpu,
  };
  bool has_wall = false;
  for (int d = 0; d < app->cdim; ++d) {
    inp.is_wall[d][0] = vms->lower_bc[d].type == GKYL_SPECIES_REFLECT &&
                        app->local.lower[d] == app->global.lower[d];
    inp.is_wall[d][1] = vms->upper_bc[d].type == GKYL_SPECIES_REFLECT &&
                        app->local.upper[d] == app->global.upper[d];
    has_wall = has_wall || inp.is_wall[d][0] || inp.is_wall[d][1];
  }
  return has_wall ? gkyl_dg_vlasov_wall_inew(&inp) : 0;
}

bool
vm_species_has_gr_em_triad_coupling(
  const struct gkyl_vlasov_app *app, enum gkyl_field_id field_id, enum gkyl_model_id model_id
)
{
  return app->vm_geom->has_gr_em_triad_coupling && (field_id == GKYL_FIELD_GR_D_B) &&
         (model_id == GKYL_MODEL_TRIAD || model_id == GKYL_MODEL_TRIAD_GR);
}

void
vm_species_collisionless_init(
  struct gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls
)
{
  int cdim = app->cdim, vdim = app->vdim;
  int pdim = cdim + vdim;

  // Allocate array to store q/m*(E,B) or potentials (q/m*(phi + phi_ext) + phi_g, q/m*A_ext) depending
  // on equation system. Note: the potentials are the total potentials and thus can include both (or
  // either) gravitational or electrostatic interactions.
  cls->qbym = vms->charge / vms->mass;
  cls->has_gr_em_triad_coupling =
    vm_species_has_gr_em_triad_coupling(app, vms->field_id, vms->model_id);
  cls->qmem = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
  cls->calc_lorentz = 0;
  cls->calc_current_dep = 0;
  cls->pot_tot = mkarr(app->use_gpu, 4 * app->basis.num_basis, app->local_ext.volume);
  // Buffer for the physical E, B (field stores J*E, J*B on a mapped grid) used in
  // the Lorentz force; only allocated when the standard Maxwell field is on a
  // non-identity position map.
  cls->em_no_J = ((vms->field_id == GKYL_FIELD_E_B) && (!vms->pos_map->is_identity)) ?
                   mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume) :
                   0;

  // Initialize applied acceleration for use in force update: that of the input, plus the force of
  // a held background (vm_species_background.c; zero until the background is captured).
  cls->app_accel = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(cls->app_accel, 0.0);
  cls->has_app_accel = vms->bg.is_held;
  cls->app_accel_evolve = false;
  cls->app_accel_host = 0;
  cls->app_accel_proj = 0;
  cls->background_accel = vms->bg.is_held ? gkyl_array_acquire(vms->bg.accel) : 0;
  // setup applied acceleration
  if (vms->info.app_accel) {
    cls->has_app_accel = true;
    if (vms->info.app_accel_evolve) {
      cls->app_accel_evolve = vms->info.app_accel_evolve;
    }

    // Host-side distribution function for projection on GPUs.
    cls->app_accel_host = app->use_gpu ? mkarr(false, cls->app_accel->ncomp, cls->app_accel->size) :
                                         gkyl_array_acquire(cls->app_accel);
    // The acceleration enters the force as a physical quantity, sampled at physical coordinates
    // (on the mapping mapc2p: covariant components in the basis of the chart).
    struct gkyl_proj_on_basis_inp inp_accel = {
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = 3,
    };
    vm_species_proj_sampling(
      vms, VM_MAP_EVAL_COVECTOR, vms->info.app_accel, vms->info.app_accel_ctx, 0,
      &cls->app_accel_map, &inp_accel
    );
    cls->app_accel_proj = gkyl_proj_on_basis_inew(&inp_accel);
  }

  // Determine which forces we need based on combination of field ID and presence
  // of applied accelerations and external fields/potentials.
  // A field object always exists (a null field with field_id == GKYL_FIELD_NULL
  // when none is present), so dispatch on the field type. An applied acceleration
  // acts as an electric force with any field type.
  cls->has_E = false;
  cls->has_B = false;
  cls->has_phi = false;
  if (cls->has_gr_em_triad_coupling) {
    cls->has_E = true;
    cls->has_B = true;
  } else if (vms->field_id == GKYL_FIELD_E_B || app->field->has_ext_em) {
    cls->has_E = true;
    cls->has_B = true;
  }
  if (vms->field_id == GKYL_FIELD_PHI) {
    cls->has_phi = true;
  }
  // The applied acceleration is accumulated into the electric-force slot of qmem
  // (see vm_species_collisionless_calc_force), so it needs the E-force kernels
  // whatever the field type.
  if (cls->has_app_accel) {
    cls->has_E = true;
  }

  if (cls->has_gr_em_triad_coupling) {
    struct gkyl_dg_gr_maxwell_lorentz_conf_inp inp_lorentz = {
      .pos_map = vms->pos_map,
      .conf_grid = &app->grid,
      .conf_basis = &app->basis,
      .vdim = app->vdim,
      .qbym = cls->qbym,
      .chi = app->field->info.elcErrorSpeedFactor,
      .gamma = app->field->info.mgnErrorSpeedFactor,
      .K_phi = app->field->info.K_phi,
      .K_psi = app->field->info.K_psi,
      .use_gpu = app->use_gpu,
    };
    cls->calc_lorentz = gkyl_dg_gr_maxwell_lorentz_conf_inew(&inp_lorentz);
    struct gkyl_dg_gr_maxwell_current_deposition_inp inp_current_dep = {
      .conf_basis = &app->basis,
      .vdim = vdim,
      .use_gpu = app->use_gpu,
    };
    cls->calc_current_dep = gkyl_dg_gr_maxwell_current_deposition_inew(&inp_current_dep);
  }

  cls->use_lo = false;
  if (vms->info.use_lo == true) {
    cls->use_lo = true;
  }

  // Configuration-space surface fluxes (modal surface expansion per
  // configuration direction) and the updater that fills them.
  if (vms->model_id == GKYL_MODEL_TRIAD || vms->hamil_id == GKYL_HAMIL_PHASE) {
    struct gkyl_dg_vlasov_conf_flux_surf_inp inp_conf_flux = {
      .phase_grid = &vms->grid,
      .conf_basis = &app->basis,
      .phase_basis = &vms->basis,
      .vel_range = &vms->local_vel,
      .vel_map = vms->vel_map,
      .pos_map = vms->pos_map,
      .hamil_range = &vms->hamil_range,
      .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
      .model_id = vms->model_id,
      .hamil_id = vms->hamil_id,
      .use_lo = cls->use_lo,
      .use_gpu = app->use_gpu,
    };
    cls->calc_conf_flux = gkyl_dg_vlasov_conf_flux_surf_inew(&inp_conf_flux);
    cls->num_surf_conf_basis = gkyl_dg_vlasov_conf_flux_surf_num_surf_basis(cls->calc_conf_flux);
    cls->conf_flux_surf =
      mkarr(app->use_gpu, cdim * cls->num_surf_conf_basis, vms->local_ext.volume);
    cls->conf_rate_surf = mkarr(app->use_gpu, cdim, vms->local_ext.volume);
    gkyl_array_clear(cls->conf_rate_surf, 0.0);
  }

  // Velocity-space surface fluxes (modal surface expansion per velocity
  // direction) and the updater that fills them.
  struct gkyl_dg_vlasov_vel_flux_surf_inp inp_vel_flux = {
    .phase_grid = &vms->grid,
    .conf_basis = &app->basis,
    .phase_basis = &vms->basis,
    .vel_map = vms->vel_map,
    .pos_map = vms->pos_map,
    .hamil_range = &vms->hamil_range,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .model_id = vms->model_id,
    .hamil_id = vms->hamil_id,
    .has_E = cls->has_E,
    .has_phi = cls->has_phi,
    .has_B = cls->has_B,
    .has_rad = vms->has_rad,
    .use_lo = cls->use_lo,
    .use_gpu = app->use_gpu,
  };
  cls->calc_vel_flux = gkyl_dg_vlasov_vel_flux_surf_inew(&inp_vel_flux);
  cls->num_surf_vel_basis = gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(cls->calc_vel_flux);
  cls->vel_flux_surf = mkarr(app->use_gpu, vdim * cls->num_surf_vel_basis, vms->local_ext.volume);
  cls->vel_rate_surf = mkarr(app->use_gpu, vdim, vms->local_ext.volume);
  gkyl_array_clear(cls->vel_rate_surf, 0.0);

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &app->basis,
    .phase_basis = &vms->basis,
    .conf_range = &app->local,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .vel_map = vms->vel_map,
    .pos_map = vms->pos_map,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .model_id = vms->model_id,
    .hamil_id = vms->hamil_id,
    .has_E = cls->has_E,
    .has_phi = cls->has_phi,
    .has_B = cls->has_B,
    .has_rad = vms->has_rad,
    .poisson_tensor_conf = vms->conf_poisson_tensor,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .pot_tot = cls->pot_tot,
    .conf_flux_surf = cls->conf_flux_surf,
    .vel_flux_surf = cls->vel_flux_surf,
    .f_no_J = vms->f_no_J,
    .rad = vms->rad,
    .use_lo = cls->use_lo,
    .use_gpu = app->use_gpu,
  };
  // Construct Vlasov equation and Hyper DG object for updating equation.
  cls->eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  int up_dirs[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    up_dirs[d] = d;
  }
  int num_up_dirs = pdim;

  // Default: no zero-flux BCs in any configuration-space direction. hyper_dg drops
  // the flux on the faces at the edges of its (local) update range, so only a rank
  // whose local range reaches the physical boundary sets the flag; the other ranks
  // keep the flux across their inter-rank faces.
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {false};
  for (int dir = 0; dir < cdim; ++dir) {
    if (vms->lower_bc[dir].type == GKYL_SPECIES_ZERO_FLUX &&
        app->local.lower[dir] == app->global.lower[dir]) {
      zero_flux_flags[dir] = true;
    }
    if (vms->upper_bc[dir].type == GKYL_SPECIES_ZERO_FLUX &&
        app->local.upper[dir] == app->global.upper[dir]) {
      zero_flux_flags[dir + pdim] = true;
    }
  }
  // Default: zero-flux BCs in velocity space
  for (int dir = cdim; dir < pdim; ++dir) {
    zero_flux_flags[dir] = zero_flux_flags[dir + pdim] = 1;
  }

  cls->slvr = gkyl_hyper_dg_new(
    &vms->grid, &vms->basis, cls->eqn, num_up_dirs, up_dirs, zero_flux_flags, 1, app->use_gpu
  );

  cls->wall = vm_species_collisionless_wall_new(app, vms, cls);

  cls->rhs_func = cls->wall ? vm_species_collisionless_rhs_walls :
                              vm_species_collisionless_rhs_enabled;
  if (vms->info.no_collisionless_terms) {
    cls->rhs_func = vm_species_collisionless_rhs_disabled;
  }
}

void
vm_species_collisionless_app_accel(gkyl_vlasov_app *app, struct vm_collisionless *cls, double tm)
{
  if (cls->app_accel_proj) {
    gkyl_proj_on_basis_advance(cls->app_accel_proj, tm, &app->local_ext, cls->app_accel_host);
    if (app->use_gpu) {
      // note: app_accel_host is same as app_accel when not on GPUs
      gkyl_array_copy(cls->app_accel, cls->app_accel_host);
    }
  } else {
    gkyl_array_clear(cls->app_accel, 0.0);
  }
  if (cls->background_accel) {
    gkyl_array_accumulate(cls->app_accel, 1.0, cls->background_accel);
  }
}

void
vm_species_collisionless_rhs(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  cls->rhs_func(app, vms, cls, fin, em, rhs);
}

void
vm_species_collisionless_release(
  const struct gkyl_vlasov_app *app, const struct vm_species *vms,
  const struct vm_collisionless *cls
)
{
  if (vms->model_id == GKYL_MODEL_TRIAD || vms->hamil_id == GKYL_HAMIL_PHASE) {
    gkyl_dg_vlasov_conf_flux_surf_release(cls->calc_conf_flux);
    gkyl_array_release(cls->conf_flux_surf);
    gkyl_array_release(cls->conf_rate_surf);
  }
  gkyl_dg_vlasov_vel_flux_surf_release(cls->calc_vel_flux);
  gkyl_array_release(cls->qmem);
  if (cls->has_gr_em_triad_coupling) {
    gkyl_dg_gr_maxwell_lorentz_conf_release(cls->calc_lorentz);
    gkyl_dg_gr_maxwell_current_deposition_release(cls->calc_current_dep);
  }
  if (cls->em_no_J) {
    gkyl_array_release(cls->em_no_J);
  }
  gkyl_array_release(cls->pot_tot);
  gkyl_array_release(cls->app_accel);
  if (cls->app_accel_proj) {
    gkyl_array_release(cls->app_accel_host);
    gkyl_proj_on_basis_release(cls->app_accel_proj);
  }
  if (cls->background_accel) {
    gkyl_array_release(cls->background_accel);
  }
  gkyl_array_release(cls->vel_flux_surf);
  gkyl_array_release(cls->vel_rate_surf);
  gkyl_hyper_dg_release(cls->slvr);
  if (cls->wall) {
    gkyl_dg_vlasov_wall_release(cls->wall);
  }
  gkyl_dg_eqn_release(cls->eqn);
}
