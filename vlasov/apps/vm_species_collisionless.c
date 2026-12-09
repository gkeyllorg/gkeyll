#include <assert.h>
#include <gkyl_vlasov_priv.h>

#ifdef GKYL_HAVE_CUDA
#if defined(__has_include)
#if __has_include(<gkyl_dg_vlasov_colless_1x3v_p2_priv.h>)
#include <gkyl_dg_vlasov_colless_1x3v_p2_priv.h>
#define VM_HAVE_COLLESS_1X3V_P2 1
#endif
#if __has_include(<gkyl_dg_vlasov_colless_2x3v_p2_priv.h>)
#include <gkyl_dg_vlasov_colless_2x3v_p2_priv.h>
#define VM_HAVE_COLLESS_2X3V_P2 1
#endif
#if __has_include(<gkyl_dg_vlasov_colless_1x2v_p2_priv.h>)
#include <gkyl_dg_vlasov_colless_1x2v_p2_priv.h>
#define VM_HAVE_COLLESS_1X2V_P2 1
#endif
#if __has_include(<gkyl_dg_vlasov_colless_2x2v_p2_priv.h>)
#include <gkyl_dg_vlasov_colless_2x2v_p2_priv.h>
#define VM_HAVE_COLLESS_2X2V_P2 1
#endif
#if __has_include(<gkyl_dg_vlasov_colless_3x3v_p1_priv.h>)
#include <gkyl_dg_vlasov_colless_3x3v_p1_priv.h>
#define VM_HAVE_COLLESS_3X3V_P1 1
#endif
#endif
#endif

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

  // Divide out the velocity-space Jacobian; on the identity map fin already is f/J_v.
  const struct gkyl_array *f_no_Jv = fin;
  if (!vms->vel_map->is_identity) {
    gkyl_vlasov_velocity_map_divide_jacobvel(
      vms->vel_map, &app->basis, &vms->basis, &vms->local, fin, vms->f_no_J
    );
    f_no_Jv = vms->f_no_J;
  }

  // Compute the surface expansion of the phase space flux in configuration space.
  if (vms->model_id == GKYL_MODEL_TRIAD || vms->hamil_id == GKYL_HAMIL_PHASE) {
    gkyl_dg_vlasov_conf_flux_surf_advance(
      cls->calc_conf_flux, &app->local, &vms->local, &vms->local_ext, vms->conf_poisson_tensor_surf,
      vms->hamil, fin, vms->cflrate, cls->conf_flux_surf
    );
  }

  // Compute the surface expansion of the phase space flux in velocity space.
  gkyl_dg_vlasov_vel_flux_surf_advance(
    cls->calc_vel_flux, &app->local, &vms->local, vms->conf_poisson_tensor, vms->hamil, cls->qmem,
    cls->pot_tot, vms->rad, f_no_Jv, vms->cflrate, cls->vel_flux_surf
  );

  gkyl_hyper_dg_advance(cls->slvr, &vms->local, fin, vms->cflrate, rhs);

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

#if defined(VM_HAVE_COLLESS_1X3V_P2) || defined(VM_HAVE_COLLESS_2X3V_P2) || \
  defined(VM_HAVE_COLLESS_1X2V_P2) || defined(VM_HAVE_COLLESS_2X2V_P2)
// True when the active field coupling will consume vms->m1i.marr directly from
// the fused collisionless kernel for this stage (non-static E_B Maxwell field
// and non-static kinetic species with compatible M1i buffer).
static bool
vm_species_use_fused_m1i(const gkyl_vlasov_app *app, const struct vm_species *vms)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  (void)app;
  (void)vms;
  return false;
#else
  return app->field && !app->field->info.is_static && app->field->field_id == GKYL_FIELD_E_B &&
         !vms->info.is_static && vms->m1i.marr &&
         vms->m1i.marr->ncomp >= (size_t)(app->vdim * app->basis.num_basis);
#endif
}
#endif

#ifdef VM_HAVE_COLLESS_3X3V_P1
static void
vm_species_collisionless_rhs_3x3v_p1(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  // Identity velocity map is required by the fast path; fin is f/J_v already,
  // and the fused surface pass reads it directly.

  struct gkyl_dg_vlasov_colless_3x3v_p1_inp inp = {
    .phase_grid = &vms->grid,
    .conf_range = &app->local,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .rhs_range = &vms->fnew_range,
    .vel_flux_range = &vms->local,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .has_E = cls->has_E,
    .has_B = cls->has_B,
    .overwrite_rhs = vms->skip_rhs_clear,
    .overwrite_cflrate = vms->skip_cflrate_clear,
  };
  memcpy(inp.zero_flux_flags, cls->zero_flux_flags, sizeof inp.zero_flux_flags);

  // Fused pass: cls->vel_flux_surf is NULL, so no gkyl_dg_vlasov_vel_flux_surf
  // updater runs and no velocity-surface flux array is ever touched.
  gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&inp, fin, cls->vel_flux_surf, vms->cflrate, rhs);

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}
#endif

#ifdef VM_HAVE_COLLESS_1X3V_P2
static void
vm_species_collisionless_rhs_1x3v_p2(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp inp = {
    .phase_grid = &vms->grid,
    .conf_range = &app->local,
    .vel_range = &vms->local_vel,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .rhs_range = &vms->fnew_range,
    .vel_flux_range = cls->caps.vel_flux_mode == VM_COLLESS_VEL_FLUX_LOCAL ? &vms->local_packed :
                                                                             &vms->local,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .jacob_pos = vms->pos_map->jacob_pos,
    .jacob_vel = vms->vel_map->jacob_vel,
    .jacob_vel_surf = vms->vel_map->jacob_vel_surf,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .has_E = cls->has_E,
    .has_B = cls->has_B,
    .overwrite_rhs = vms->skip_rhs_clear,
    .overwrite_cflrate = vms->skip_cflrate_clear,
  };
  memcpy(inp.zero_flux_flags, cls->zero_flux_flags, sizeof inp.zero_flux_flags);

#if defined(GKYL_DG_VLASOV_COLLESS_1X3V_P2_HAS_FUSED) && GKYL_DG_VLASOV_COLLESS_1X3V_P2_HAS_FUSED
  struct gkyl_array *m1i_out = vm_species_use_fused_m1i(app, vms) ? vms->m1i.marr : 0;
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, fin, vms->cflrate, rhs, m1i_out);
  if (m1i_out) {
    vms->m1i_fused_fin = fin;
  }
#else
  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, fin, vms->cflrate, cls->vel_flux_surf);
  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, fin, cls->vel_flux_surf, vms->cflrate, rhs);
#endif

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}
#endif

#ifdef VM_HAVE_COLLESS_2X3V_P2
static void
vm_species_collisionless_rhs_2x3v_p2(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &vms->grid,
    .conf_range = &app->local,
    .vel_range = &vms->local_vel,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .rhs_range = &vms->fnew_range,
    .vel_flux_range = cls->caps.vel_flux_mode == VM_COLLESS_VEL_FLUX_LOCAL ? &vms->local_packed :
                                                                             &vms->local,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .jacob_pos = vms->pos_map->jacob_pos,
    .jacob_vel = vms->vel_map->jacob_vel,
    .jacob_vel_surf = vms->vel_map->jacob_vel_surf,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .has_E = cls->has_E,
    .has_B = cls->has_B,
    .overwrite_rhs = vms->skip_rhs_clear,
    .overwrite_cflrate = vms->skip_cflrate_clear,
  };
  memcpy(inp.zero_flux_flags, cls->zero_flux_flags, sizeof inp.zero_flux_flags);

#if defined(GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED) && GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED
  struct gkyl_array *m1i_out = vm_species_use_fused_m1i(app, vms) ? vms->m1i.marr : 0;
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin, vms->cflrate, rhs, m1i_out);
  if (m1i_out) {
    vms->m1i_fused_fin = fin;
  }
#else
  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin, vms->cflrate, cls->vel_flux_surf);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin, cls->vel_flux_surf, vms->cflrate, rhs);
#endif

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}
#endif

#ifdef VM_HAVE_COLLESS_1X2V_P2
static void
vm_species_collisionless_rhs_1x2v_p2(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  struct gkyl_dg_vlasov_colless_1x2v_p2_inp inp = {
    .phase_grid = &vms->grid,
    .conf_range = &app->local,
    .vel_range = &vms->local_vel,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .rhs_range = &vms->fnew_range,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .jacob_pos = vms->pos_map->jacob_pos,
    .jacob_vel = vms->vel_map->jacob_vel,
    .jacob_vel_surf = vms->vel_map->jacob_vel_surf,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .has_E = cls->has_E,
    .has_B = cls->has_B,
    .overwrite_rhs = vms->skip_rhs_clear,
    .overwrite_cflrate = vms->skip_cflrate_clear,
  };
  memcpy(inp.zero_flux_flags, cls->zero_flux_flags, sizeof inp.zero_flux_flags);

  struct gkyl_array *m1i_out = vm_species_use_fused_m1i(app, vms) ? vms->m1i.marr : 0;
  gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(&inp, fin, vms->cflrate, rhs, m1i_out);
  if (m1i_out) {
    vms->m1i_fused_fin = fin;
  }

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}
#endif

#ifdef VM_HAVE_COLLESS_2X2V_P2
static void
vm_species_collisionless_rhs_2x2v_p2(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  vm_species_collisionless_calc_force(app, vms, cls, em);

  struct gkyl_dg_vlasov_colless_2x2v_p2_inp inp = {
    .phase_grid = &vms->grid,
    .conf_range = &app->local,
    .vel_range = &vms->local_vel,
    .hamil_range = &vms->hamil_range,
    .phase_range = &vms->local,
    .rhs_range = &vms->fnew_range,
    .hamil = vms->hamil,
    .qmem = cls->qmem,
    .jacob_pos = vms->pos_map->jacob_pos,
    .jacob_vel = vms->vel_map->jacob_vel,
    .jacob_vel_surf = vms->vel_map->jacob_vel_surf,
    .skip_cell_thresh = vms->info.skip_cell_thresh > 0.0 ? vms->info.skip_cell_thresh : 0.0,
    .has_E = cls->has_E,
    .has_B = cls->has_B,
    .overwrite_rhs = vms->skip_rhs_clear,
    .overwrite_cflrate = vms->skip_cflrate_clear,
  };
  memcpy(inp.zero_flux_flags, cls->zero_flux_flags, sizeof inp.zero_flux_flags);

  struct gkyl_array *m1i_out = vm_species_use_fused_m1i(app, vms) ? vms->m1i.marr : 0;
  gkyl_dg_vlasov_colless_2x2v_p2_fused_advance_cu(&inp, fin, vms->cflrate, rhs, m1i_out);
  if (m1i_out) {
    vms->m1i_fused_fin = fin;
  }

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(wst);
}
#endif

// Determine whether boundary fluxes will require the stock Vlasov equation object
// (vm_species_bflux_init runs later in vm_species_new_{dynamic,static}).
static bool
vm_species_needs_bflux(const struct gkyl_vlasov_app *app, const struct vm_species *vms)
{
  if (vms->calc_bflux || vms->info.source.source_id == GKYL_BFLUX_SOURCE) {
    return true;
  }
  int is_np[3] = {1, 1, 1};
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }
  for (int d = 0; d < app->cdim; ++d) {
    if (is_np[d] && (vms->lower_bc[d].type == GKYL_SPECIES_EMISSION ||
                     vms->upper_bc[d].type == GKYL_SPECIES_EMISSION)) {
      return true;
    }
  }
  return false;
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

  // Initialize applied acceleration for use in force update.
  cls->app_accel = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(cls->app_accel, 0.0);
  cls->has_app_accel = false;
  cls->app_accel_evolve = false;
  // setup applied acceleration
  if (vms->info.app_accel) {
    cls->has_app_accel = true;
    if (vms->info.app_accel_evolve) {
      cls->app_accel_evolve = vms->info.app_accel_evolve;
    }

    // Host-side distribution function for projection on GPUs.
    cls->app_accel_host = app->use_gpu ? mkarr(false, cls->app_accel->ncomp, cls->app_accel->size) :
                                         gkyl_array_acquire(cls->app_accel);
    // The acceleration enters the force as a physical quantity, sampled at physical coordinates.
    cls->app_accel_proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = 3,
      .eval = vms->info.app_accel,
      .ctx = vms->info.app_accel_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = vms->pos_map,
    });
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
  cls->use_vierbein = false;
  if (vms->info.use_vierbein == true) {
    cls->use_vierbein = true;
  }
  cls->use_extended_hamil_def = false;
  if (vms->info.use_extended_hamil_def == true) {
    cls->use_extended_hamil_def = true;
  }
  cls->use_preset_geom = false;
  if (vms->geom && vms->geom->use_preset_geom) {
    cls->use_preset_geom = true;
  }

  // Default: no zero-flux BCs in any configuration-space direction. hyper_dg drops
  // the flux on the faces at the edges of its (local) update range, so only a rank
  // whose local range reaches the physical boundary sets the flag; the other ranks
  // keep the flux across their inter-rank faces.
  memset(cls->zero_flux_flags, 0, sizeof cls->zero_flux_flags);
  for (int dir = 0; dir < cdim; ++dir) {
    if (vms->lower_bc[dir].type == GKYL_SPECIES_ZERO_FLUX &&
        app->local.lower[dir] == app->global.lower[dir]) {
      cls->zero_flux_flags[dir] = 1;
    }
    if (vms->upper_bc[dir].type == GKYL_SPECIES_ZERO_FLUX &&
        app->local.upper[dir] == app->global.upper[dir]) {
      cls->zero_flux_flags[dir + pdim] = 1;
    }
  }
  // Default: zero-flux BCs in velocity space.
  for (int dir = cdim; dir < pdim; ++dir) {
    cls->zero_flux_flags[dir] = cls->zero_flux_flags[dir + pdim] = 1;
  }

  bool needs_bflux = vm_species_needs_bflux(app, vms);

  // If collisionless terms are disabled (or species is static) and no boundary-flux
  // consumer needs cls->eqn, skip allocating the phase-space flux buffers and solvers.
  if ((vms->info.no_collisionless_terms || vms->info.is_static) && !needs_bflux) {
    cls->caps = (struct vm_colless_caps){
      .vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE,
      .supports_local_rhs = true,
      .overwrites_rhs = false,
      .overwrites_cflrate = false,
    };
    cls->rhs_func = vm_species_collisionless_rhs_disabled;
    return;
  }

#ifdef VM_HAVE_COLLESS_3X3V_P1
  if (!vms->info.no_collisionless_terms && !vms->info.is_static && !needs_bflux && app->use_gpu &&
      gkyl_dg_vlasov_colless_3x3v_p1_supported(
        &app->basis, &vms->basis, vms->model_id, vms->hamil_id, vms->field_id, vms->pos_map,
        vms->vel_map, cls->has_E, cls->has_B, cls->has_phi, vms->has_rad, cls->use_lo,
        cls->zero_flux_flags, app->use_gpu
      )) {
#if defined(GKYL_DG_VLASOV_COLLESS_3X3V_P1_HAS_FUSED) && GKYL_DG_VLASOV_COLLESS_3X3V_P1_HAS_FUSED
    // Fused velocity surfaces: no vel_flux_surf allocation, no vel-flux
    // updater, no global velocity-surface flux traffic (VRAM elimination).
    cls->calc_vel_flux = 0;
    cls->vel_flux_surf = 0;
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE;
    cls->caps.overwrites_cflrate = true;
    cls->caps.overwrites_rhs = true;
#if defined(GKYL_DG_VLASOV_COLLESS_3X3V_P1_SUPPORTS_LOCAL_RHS) && \
  GKYL_DG_VLASOV_COLLESS_3X3V_P1_SUPPORTS_LOCAL_RHS
    cls->caps.supports_local_rhs = true;
#else
    cls->caps.supports_local_rhs = false;
#endif
    cls->rhs_func = vm_species_collisionless_rhs_3x3v_p1;
    return;
#else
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
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_EXT;
    cls->vel_flux_surf = mkarr(app->use_gpu, vdim * cls->num_surf_vel_basis, vms->local_ext.volume);
    cls->caps.overwrites_cflrate = false;
    cls->caps.supports_local_rhs = false;
    cls->caps.overwrites_rhs = true;
    cls->rhs_func = vm_species_collisionless_rhs_3x3v_p1;
    return;
#endif
  }
#endif

#ifdef VM_HAVE_COLLESS_1X3V_P2
  if (!vms->info.no_collisionless_terms && !vms->info.is_static && !needs_bflux && app->use_gpu &&
      gkyl_dg_vlasov_colless_1x3v_p2_supported(
        &app->basis, &vms->basis, vms->model_id, vms->hamil_id, vms->field_id, vms->pos_map,
        vms->vel_map, cls->has_E, cls->has_B, cls->has_phi, vms->has_rad, cls->use_lo,
        cls->zero_flux_flags, app->use_gpu
      )) {
#if defined(GKYL_DG_VLASOV_COLLESS_1X3V_P2_HAS_FUSED) && GKYL_DG_VLASOV_COLLESS_1X3V_P2_HAS_FUSED
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE;
    cls->caps.overwrites_cflrate = true;
    cls->vel_flux_surf = 0;
#else
#if defined(GKYL_DG_VLASOV_COLLESS_1X3V_P2_VEL_FLUX_LOCAL) && \
  GKYL_DG_VLASOV_COLLESS_1X3V_P2_VEL_FLUX_LOCAL
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_LOCAL;
    long vel_flux_vol = vms->local.volume;
#else
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_EXT;
    long vel_flux_vol = vms->local_ext.volume;
#endif
    cls->num_surf_vel_basis = vms->basis_surf.num_basis;
    cls->vel_flux_surf = mkarr(app->use_gpu, vdim * cls->num_surf_vel_basis, vel_flux_vol);
    cls->caps.overwrites_cflrate = false;
#endif
#if defined(GKYL_DG_VLASOV_COLLESS_1X3V_P2_SUPPORTS_LOCAL_RHS) && \
  GKYL_DG_VLASOV_COLLESS_1X3V_P2_SUPPORTS_LOCAL_RHS
    cls->caps.supports_local_rhs = true;
#else
    cls->caps.supports_local_rhs = false;
#endif
    cls->caps.overwrites_rhs = true;
    cls->rhs_func = vm_species_collisionless_rhs_1x3v_p2;
    return;
  }
#endif

#ifdef VM_HAVE_COLLESS_2X3V_P2
  if (!vms->info.no_collisionless_terms && !vms->info.is_static && !needs_bflux && app->use_gpu &&
      gkyl_dg_vlasov_colless_2x3v_p2_supported(
        &app->basis, &vms->basis, vms->model_id, vms->hamil_id, vms->field_id, vms->pos_map,
        vms->vel_map, cls->has_E, cls->has_B, cls->has_phi, vms->has_rad, cls->use_lo,
        cls->zero_flux_flags, app->use_gpu
      )) {
#if defined(GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED) && GKYL_DG_VLASOV_COLLESS_2X3V_P2_HAS_FUSED
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE;
    cls->caps.overwrites_cflrate = true;
    cls->vel_flux_surf = 0;
#else
#if defined(GKYL_DG_VLASOV_COLLESS_2X3V_P2_VEL_FLUX_LOCAL) && \
  GKYL_DG_VLASOV_COLLESS_2X3V_P2_VEL_FLUX_LOCAL
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_LOCAL;
    long vel_flux_vol = vms->local.volume;
#else
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_EXT;
    long vel_flux_vol = vms->local_ext.volume;
#endif
    cls->num_surf_vel_basis = vms->basis_surf.num_basis;
    cls->vel_flux_surf = mkarr(app->use_gpu, vdim * cls->num_surf_vel_basis, vel_flux_vol);
    cls->caps.overwrites_cflrate = false;
#endif
#if defined(GKYL_DG_VLASOV_COLLESS_2X3V_P2_SUPPORTS_LOCAL_RHS) && \
  GKYL_DG_VLASOV_COLLESS_2X3V_P2_SUPPORTS_LOCAL_RHS
    cls->caps.supports_local_rhs = true;
#else
    cls->caps.supports_local_rhs = false;
#endif
    cls->caps.overwrites_rhs = true;
    cls->rhs_func = vm_species_collisionless_rhs_2x3v_p2;
    return;
  }
#endif

#ifdef VM_HAVE_COLLESS_1X2V_P2
  if (!vms->info.no_collisionless_terms && !vms->info.is_static && !needs_bflux && app->use_gpu &&
      gkyl_dg_vlasov_colless_1x2v_p2_supported(
        &app->basis, &vms->basis, vms->model_id, vms->hamil_id, vms->field_id, vms->pos_map,
        vms->vel_map, cls->has_E, cls->has_B, cls->has_phi, vms->has_rad, cls->use_lo,
        cls->zero_flux_flags, app->use_gpu
      )) {
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE;
    cls->caps.overwrites_cflrate = true;
    cls->vel_flux_surf = 0;
#if defined(GKYL_DG_VLASOV_COLLESS_1X2V_P2_SUPPORTS_LOCAL_RHS) && \
  GKYL_DG_VLASOV_COLLESS_1X2V_P2_SUPPORTS_LOCAL_RHS
    cls->caps.supports_local_rhs = true;
#else
    cls->caps.supports_local_rhs = false;
#endif
    cls->caps.overwrites_rhs = true;
    cls->rhs_func = vm_species_collisionless_rhs_1x2v_p2;
    return;
  }
#endif

#ifdef VM_HAVE_COLLESS_2X2V_P2
  if (!vms->info.no_collisionless_terms && !vms->info.is_static && !needs_bflux && app->use_gpu &&
      gkyl_dg_vlasov_colless_2x2v_p2_supported(
        &app->basis, &vms->basis, vms->model_id, vms->hamil_id, vms->field_id, vms->pos_map,
        vms->vel_map, cls->has_E, cls->has_B, cls->has_phi, vms->has_rad, cls->use_lo,
        cls->zero_flux_flags, app->use_gpu
      )) {
    cls->caps.vel_flux_mode = VM_COLLESS_VEL_FLUX_NONE;
    cls->caps.overwrites_cflrate = true;
    cls->vel_flux_surf = 0;
#if defined(GKYL_DG_VLASOV_COLLESS_2X2V_P2_SUPPORTS_LOCAL_RHS) && \
  GKYL_DG_VLASOV_COLLESS_2X2V_P2_SUPPORTS_LOCAL_RHS
    cls->caps.supports_local_rhs = true;
#else
    cls->caps.supports_local_rhs = false;
#endif
    cls->caps.overwrites_rhs = true;
    cls->rhs_func = vm_species_collisionless_rhs_2x2v_p2;
    return;
  }
#endif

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
    // NULL on the identity velocity map: the volume terms then read fin itself.
    .f_no_J = vms->vel_map->is_identity ? 0 : vms->f_no_J,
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

  cls->slvr = gkyl_hyper_dg_new(
    &vms->grid, &vms->basis, cls->eqn, num_up_dirs, up_dirs, cls->zero_flux_flags, 1, app->use_gpu
  );

  cls->caps = (struct vm_colless_caps){
    .vel_flux_mode = VM_COLLESS_VEL_FLUX_EXT,
    .supports_local_rhs = false,
    .overwrites_rhs = false,
    .overwrites_cflrate = false,
  };

  cls->rhs_func = vm_species_collisionless_rhs_enabled;
  if (vms->info.no_collisionless_terms) {
    cls->rhs_func = vm_species_collisionless_rhs_disabled;
  }
}

struct vm_colless_caps
vm_species_collisionless_caps(const struct vm_collisionless *cls)
{
  return cls->caps;
}

void
vm_species_collisionless_app_accel(gkyl_vlasov_app *app, struct vm_collisionless *cls, double tm)
{
  if (cls->has_app_accel) {
    gkyl_proj_on_basis_advance(cls->app_accel_proj, tm, &app->local_ext, cls->app_accel_host);
    if (app->use_gpu) {
      // note: app_accel_host is same as app_accel when not on GPUs
      gkyl_array_copy(cls->app_accel, cls->app_accel_host);
    }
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
  if (cls->calc_conf_flux) {
    gkyl_dg_vlasov_conf_flux_surf_release(cls->calc_conf_flux);
  }
  gkyl_array_release(cls->conf_flux_surf);
  if (cls->calc_vel_flux) {
    gkyl_dg_vlasov_vel_flux_surf_release(cls->calc_vel_flux);
  }
  gkyl_array_release(cls->qmem);
  if (cls->has_gr_em_triad_coupling) {
    gkyl_dg_gr_maxwell_lorentz_conf_release(cls->calc_lorentz);
    gkyl_dg_gr_maxwell_current_deposition_release(cls->calc_current_dep);
  }
  gkyl_array_release(cls->em_no_J);
  gkyl_array_release(cls->pot_tot);
  gkyl_array_release(cls->app_accel);
  if (cls->has_app_accel) {
    gkyl_array_release(cls->app_accel_host);
    gkyl_proj_on_basis_release(cls->app_accel_proj);
  }
  gkyl_array_release(cls->vel_flux_surf);
  if (cls->slvr) {
    gkyl_hyper_dg_release(cls->slvr);
  }
  if (cls->eqn) {
    gkyl_dg_eqn_release(cls->eqn);
  }
}
