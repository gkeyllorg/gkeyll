#include <gkyl_array_rio_priv.h>
#include <gkyl_moment_priv.h>

void
moment_convect_init(
  const struct gkyl_moment_app *app, const struct gkyl_array *mask, struct moment_convect *cv
)
{
  cv->slvr = gkyl_bulk_convect_field_inew(&(struct gkyl_bulk_convect_field_inp){
    .grid = &app->grid,
    .range = &app->local,
    .range_ext = &app->local_ext,
    .mapc2p = app->has_mapc2p ? app->mapc2p : 0,
    .c2p_ctx = app->c2p_ctx,
    .mask = mask,
  });
  cv->vel = mkarr(false, 3, app->local_ext.volume);
  cv->background = mkarr(false, 1, app->local_ext.volume);
}

// Add epsilon_0 div(E) of the field em to the background of a convection.
static void
moment_convect_add_field_charge(
  const gkyl_moment_app *app, struct moment_convect *cv, double epsilon0,
  const struct gkyl_array *em
)
{
  gkyl_array_clear(cv->background, 0.0);
  for (int d = 0; d < app->ndim; ++d) {
    if (!app->is_dir_skipped[d]) {
      gkyl_bulk_convect_field_add_divergence(cv->slvr, d, em, cv->background);
    }
  }
  gkyl_array_scale(cv->background, epsilon0);
}

void
moment_convect_set_background(gkyl_moment_app *app)
{
  // The density is the first component of the state of all of these fluids.
  struct moment_convect *cv = &app->sources.convect;
  if (cv->slvr) {
    moment_convect_add_field_charge(app, cv, app->field.epsilon0, app->field.fcurr);
    for (int i = 0; i < app->num_species; ++i) {
      const struct moment_species *sp = &app->species[i];
      if (sp->charge != 0.0) {
        gkyl_array_accumulate_offset_range(
          cv->background, -sp->charge / sp->mass, sp->fcurr, 0, &app->local
        );
      }
    }
  }
  cv = &app->gr_convect;
  if (cv->slvr) {
    moment_convect_add_field_charge(app, cv, 1.0, app->species[app->gr_em_idx].fcurr);
    for (int i = 0; i < app->num_gr_fluids; ++i) {
      const struct moment_species *sp = &app->species[app->gr_fluid_idx[i]];
      gkyl_array_accumulate_offset_range(
        cv->background, -sp->charge / sp->mass, sp->fcurr, 0, &app->local
      );
    }
  }
  app->has_background = true;
}

void
moment_convect_extend_velocity(const gkyl_moment_app *app, struct moment_convect *cv)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    int idx[GKYL_MAX_CDIM];
    bool is_ghost = false;
    for (int d = 0; d < app->ndim; ++d) {
      idx[d] = GKYL_MAX2(app->local.lower[d], GKYL_MIN2(app->local.upper[d], iter.idx[d]));
      is_ghost = is_ghost || idx[d] != iter.idx[d];
    }
    if (is_ghost) {
      gkyl_copy_double_arr(
        3, gkyl_array_cfetch(cv->vel, gkyl_range_idx(&app->local_ext, idx)),
        gkyl_array_fetch(cv->vel, gkyl_range_idx(&app->local_ext, iter.idx))
      );
    }
  }
  gkyl_comm_array_sync(app->comm, &app->local, &app->local_ext, cv->vel);
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, app->num_periodic_dir, app->periodic_dirs, cv->vel
  );
}

void
moment_convect_update(
  gkyl_moment_app *app, const struct moment_convect *cv, bool is_reversed, double tout, double dt,
  struct gkyl_array *f, const struct moment_species *species, const struct moment_field *field
)
{
  for (int k = 0; k < app->ndim; ++k) {
    int dir = is_reversed ? app->ndim - 1 - k : k;
    if (app->is_dir_skipped[dir]) {
      continue;
    }
    gkyl_bulk_convect_field_advance(cv->slvr, dir, dt, cv->vel, f);
    if (species) {
      moment_species_apply_bc(app, tout, species, f);
    } else {
      moment_field_apply_bc(app, tout, field, f);
    }
  }
}

void
moment_convect_release(const struct moment_convect *cv)
{
  if (cv->slvr) {
    gkyl_bulk_convect_field_release(cv->slvr);
    gkyl_array_release(cv->vel);
    gkyl_array_release(cv->background);
  }
}

void
moment_coll_share_start(const gkyl_moment_app *app, struct moment_coupling *src)
{
  if (app->update_sources && app->has_collision) {
    for (int i = 0; i < app->num_species; ++i) {
      gkyl_array_set_offset(src->coll_mom[i], 1.0, app->species[i].fcurr, 0);
    }
  }
}

void
moment_coll_share_end(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, bool is_trial
)
{
  if (!app->update_sources || !app->has_collision) {
    return;
  }
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];
  const struct gkyl_array *fluids_old[GKYL_MAX_SPECIES];
  for (int i = 0; i < app->num_species; ++i) {
    fluids[i] = app->species[i].fcurr;
    fluids_old[i] = src->coll_mom[i];
  }
  double dt_sweep = part == GKYL_MOMENT_STEP_WHOLE ? dt : 0.5 * dt;
  // A trial step of the sources outside leaves the fluids as they were and gives the first solve
  // of the run its force, which the sweeps of a step before it would have left to it (the sources
  // in the middle need none: the first sweep of a step gives the solve after it its force).
  if (is_trial) {
    for (int i = 0; i < app->num_species; ++i) {
      gkyl_array_clear(src->coll_share[i], 0.0);
    }
  }
  gkyl_moment_em_coupling_take_share(
    src->slvr, &app->local, dt, dt_sweep, is_trial, fluids, fluids_old, src->coll_share
  );
  src->has_coll_share = true;
  // the ghost cells of the fluids that the share changed, at the time of the end of the sweeps
  double tout = tcurr + (part == GKYL_MOMENT_STEP_FIRST_HALF ? 0.5 : 1.0) * dt;
  for (int i = 0; i < (is_trial ? 0 : app->num_species); ++i) {
    moment_species_apply_bc(app, tout, &app->species[i], app->species[i].fcurr);
  }
}

static cstr
moment_coll_share_file(const gkyl_moment_app *app, int sidx, int frame)
{
  return cstr_from_fmt("%s-%s-coll_share_%d.gkyl", app->name, app->species[sidx].name, frame);
}

void
moment_coll_share_write(
  const gkyl_moment_app *app, const struct moment_coupling *src, int sidx, double tm, int frame
)
{
  if (app->update_sources && app->has_collision) {
    // written in every frame, with whether the run has a share yet (a file of a frame before the
    // first step holds zeros)
    struct gkyl_msgpack_data *mt = moment_array_meta_new((struct moment_output_meta){
      .frame = frame,
      .stime = tm,
      .coll_share = src->has_coll_share ? MOMENT_COLL_SHARE_LAYOUT : 1,
    });
    cstr fileNm = moment_coll_share_file(app, sidx, frame);
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, src->coll_share[sidx], fileNm.str);
    cstr_drop(&fileNm);
    moment_array_meta_release(mt);
  }
}

// The state of the share of a file (moment_output_meta.coll_share; 0 without the file).
static int
moment_coll_share_file_state(const char *fname)
{
  int state = 0;
  FILE *fp = 0;
  with_file(fp, fname, "r")
  {
    struct gkyl_rect_grid grid;
    struct gkyl_array_header_info hdr;
    if (gkyl_grid_sub_array_header_read_fp(&grid, &hdr, fp) == GKYL_ARRAY_RIO_SUCCESS) {
      struct moment_output_meta meta = moment_meta_from_mpack(&(struct gkyl_msgpack_data){
        .meta = hdr.meta,
        .meta_sz = hdr.meta_size,
      });
      state = meta.coll_share;
      gkyl_grid_sub_array_header_release(&hdr);
    }
  }
  return state;
}

struct gkyl_app_restart_status
moment_coll_share_read(gkyl_moment_app *app, struct moment_coupling *src, int frame)
{
  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_SUCCESS};
  if (!app->update_sources || !app->has_collision) {
    return rstat;
  }
  cstr fileNm0 = moment_coll_share_file(app, 0, frame);
  int state = moment_coll_share_file_state(fileNm0.str);
  if (state > 1 && state != MOMENT_COLL_SHARE_LAYOUT) {
    // the impulse of an earlier layout (2: what the next solves were to give back, with no rate),
    // which the next solves cannot use
    gkyl_moment_app_cout(
      app, stderr,
      "moment: frame %d holds the share of the sweeps with collisions in layout %d (%s); this "
      "version reads layout %d only (the balance of the share and the force of the sweeps). "
      "Restart from frame 0, or from a frame written by this version.\n",
      frame, state, fileNm0.str, MOMENT_COLL_SHARE_LAYOUT
    );
    cstr_drop(&fileNm0);
    rstat.io_status = GKYL_ARRAY_RIO_BAD_VERSION;
    return rstat;
  }
  src->has_coll_share = state == MOMENT_COLL_SHARE_LAYOUT;
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_array_clear(src->coll_share[i], 0.0);
    cstr fileNm = moment_coll_share_file(app, i, frame);
    if (src->has_coll_share && rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
      rstat.io_status =
        gkyl_comm_array_read(app->comm, &app->grid, &app->local, src->coll_share[i], fileNm.str);
    }
    cstr_drop(&fileNm);
  }
  if (state == 0) {
    // a frame written before the share was kept (whose files of the force of the sweeps,
    // coll_force, the run does not read)
    gkyl_moment_app_cout(
      app, stderr,
      "moment: frame %d has no share of the sweeps with collisions (%s): the collisions take it as "
      "at the start of a run.\n",
      frame, fileNm0.str
    );
  }
  cstr_drop(&fileNm0);
  return rstat;
}

// initialize source solver: this should be called after all species
// and fields are initialized
void
moment_coupling_init(const struct gkyl_moment_app *app, struct moment_coupling *src)
{
  struct gkyl_moment_em_coupling_inp src_inp = {
    .grid = &app->grid,
    .nfluids = app->num_species,
    // if there is a field, need to update electric field too, otherwise just updating fluid
    .epsilon0 = app->field.epsilon0 ? app->field.epsilon0 : 0.0,
    .mu0 = app->field.mu0 ? app->field.mu0 : 0.0,
    // is the field static?
    .static_field = app->field.is_static,
    // linear ramping function for slowing turning on applied accelerations, E fields, or currents
    .t_ramp_E = app->field.t_ramp_E ? app->field.t_ramp_E : 0.0,
    .t_ramp_curr = app->field.t_ramp_curr ? app->field.t_ramp_curr : 0.0,
  };

  for (int i = 0; i < app->num_species; ++i) {
    src_inp.param[i] = (struct gkyl_moment_em_coupling_data){
      .type = app->species[i].eqn_type,
      .charge = app->species[i].charge,
      .mass = app->species[i].mass,
      // The gradient-based closure defines its heat flux through k0, so k0=0.0 in the source solve to avoid double-applying it.
      // The neural-network closure supplies the heat flux directly, so k0 is retained here as the integrating-factor relaxation rate.
      .k0 = (app->species[i].has_grad_closure) ? 0.0 : app->species[i].k0,
      .equation = app->species[i].equation,
    };
  }

  src_inp.has_collision = app->has_collision;
  for (int s = 0; s < app->num_species; ++s) {
    for (int r = 0; r < app->num_species; ++r) {
      src_inp.nu_base[s][r] = app->nu_base[s][r];
    }
  }

  src_inp.has_nT_sources = false;
  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].proj_nT_source) {
      src_inp.has_nT_sources = true;
    }
  }

  // check for relativistic-species
  bool use_rel = 0;
  for (int n = 0; n < app->num_species; ++n) {
    use_rel = use_rel || (app->species[n].eqn_type == GKYL_EQN_COLDFLUID_SR) ||
              app->field.use_explicit_em_coupling;
  }

  src_inp.has_volume_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_volume_sources) {
      src_inp.has_volume_sources = true;

      if (app->species[i].volume_gas_gamma != 0.0 || app->species[i].volume_U0 != 0.0 ||
          app->species[i].volume_R0 != 0.0) {
        src_inp.volume_gas_gamma = app->species[i].volume_gas_gamma;
        src_inp.volume_U0 = app->species[i].volume_U0;
        src_inp.volume_R0 = app->species[i].volume_R0;
      }
    }
  }
  if (app->field.has_volume_sources) {
    src_inp.has_volume_sources = true;

    if (app->field.volume_gas_gamma != 0.0 || app->field.volume_U0 != 0.0 ||
        app->field.volume_R0 != 0.0) {
      src_inp.volume_gas_gamma = app->field.volume_gas_gamma;
      src_inp.volume_U0 = app->field.volume_U0;
      src_inp.volume_R0 = app->field.volume_R0;
    }
  }

  src_inp.has_reactive_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_reactivity) {
      src_inp.has_reactive_sources = true;

      if (app->species[i].reactivity_gas_gamma != 0.0 ||
          app->species[i].reactivity_specific_heat_capacity != 0.0 ||
          app->species[i].reactivity_energy_of_formation != 0.0 ||
          app->species[i].reactivity_ignition_temperature != 0.0 ||
          app->species[i].reactivity_reaction_rate != 0.0) {
        src_inp.reactivity_gas_gamma = app->species[i].reactivity_gas_gamma;
        src_inp.reactivity_specific_heat_capacity =
          app->species[i].reactivity_specific_heat_capacity;
        src_inp.reactivity_energy_of_formation = app->species[i].reactivity_energy_of_formation;
        src_inp.reactivity_ignition_temperature = app->species[i].reactivity_ignition_temperature;
        src_inp.reactivity_reaction_rate = app->species[i].reactivity_reaction_rate;
      }
    }
  }

  src_inp.has_einstein_medium_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_einstein_medium) {
      src_inp.has_einstein_medium_sources = true;

      if (app->species[i].medium_gas_gamma != 0.0 || app->species[i].medium_kappa != 0.0) {
        src_inp.medium_gas_gamma = app->species[i].medium_gas_gamma;
        src_inp.medium_kappa = app->species[i].medium_kappa;
      }
    }
  }

  src_inp.has_gr_twofluid_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_gr_twofluid) {
      src_inp.has_gr_twofluid_sources = true;

      if (app->species[i].gr_twofluid_mass_elc != 0.0 ||
          app->species[i].gr_twofluid_mass_ion != 0.0 ||
          app->species[i].gr_twofluid_charge_elc != 0.0 ||
          app->species[i].gr_twofluid_charge_ion != 0.0 ||
          app->species[i].gr_twofluid_gas_gamma_elc != 0.0 ||
          app->species[i].gr_twofluid_gas_gamma_ion != 0.0 ||
          app->species[i].gr_twofluid_e_fact != 0.0) {
        src_inp.gr_twofluid_mass_elc = app->species[i].gr_twofluid_mass_elc;
        src_inp.gr_twofluid_mass_ion = app->species[i].gr_twofluid_mass_ion;
        src_inp.gr_twofluid_charge_elc = app->species[i].gr_twofluid_charge_elc;
        src_inp.gr_twofluid_charge_ion = app->species[i].gr_twofluid_charge_ion;
        src_inp.gr_twofluid_gas_gamma_elc = app->species[i].gr_twofluid_gas_gamma_elc;
        src_inp.gr_twofluid_gas_gamma_ion = app->species[i].gr_twofluid_gas_gamma_ion;
        src_inp.gr_twofluid_e_fact = app->species[i].gr_twofluid_e_fact;
      }
    }
  }

  src_inp.has_vacuum_einstein_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_vacuum_einstein) {
      src_inp.has_vacuum_einstein_sources = true;

      src_inp.vacuum_einstein_excision_threshold =
        app->species[i].vacuum_einstein_excision_threshold;
      src_inp.vacuum_einstein_spacetime_slicing = app->species[i].vacuum_einstein_spacetime_slicing;
      src_inp.vacuum_einstein_spacetime_evolution =
        app->species[i].vacuum_einstein_spacetime_evolution;
    }
  }

  src_inp.has_vacuum_einstein_conformal_sources = false;
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].has_vacuum_einstein_conformal) {
      src_inp.has_vacuum_einstein_conformal_sources = true;

      src_inp.vacuum_einstein_conformal_excision_threshold =
        app->species[i].vacuum_einstein_conformal_excision_threshold;
      src_inp.vacuum_einstein_conformal_spacetime_slicing =
        app->species[i].vacuum_einstein_conformal_spacetime_slicing;
      src_inp.vacuum_einstein_conformal_spacetime_evolution =
        app->species[i].vacuum_einstein_conformal_spacetime_evolution;
    }
  }

  // save the use-rel bool
  src_inp.use_rel = use_rel;

  // check for explicit em-coupling
  src_inp.use_explicit_em_coupling = 0;
  if (app->field.use_explicit_em_coupling) {
    src_inp.use_explicit_em_coupling = 1;
  }

  // A charged relativistic species may stream faster than its sound speed at speeds near that of
  // light, which is stable with long time steps only if the field moves with the flow.
  src->convect.slvr = 0;
  bool use_bulk_convection = false;
  if (app->has_field && !app->field.is_static && !app->field.use_explicit_em_coupling) {
    for (int i = 0; i < app->num_species; ++i) {
      const struct moment_species *sp = &app->species[i];
      if (sp->eqn_type == GKYL_EQN_SR_EULER && sp->charge != 0.0) {
        use_bulk_convection = true;
      }
    }
    if (use_bulk_convection) {
      moment_convect_init(app, app->field.embed_mask, &src->convect);
    }
  }

  // create updater to solve for sources
  src->slvr = gkyl_moment_em_coupling_new(src_inp);

  for (int n = 0; n < app->num_species; ++n) {
    int meqn = app->species[n].num_equations;
    src->pr_rhs[n] = mkarr(false, meqn, app->local_ext.volume);
    src->non_ideal_cflrate[n] = mkarr(false, 1, app->local_ext.volume);
  }

  src->has_coll_share = src->has_coll_share_dup = false;
  for (int n = 0; n < (app->has_collision ? app->num_species : 0); ++n) {
    src->coll_share[n] = mkarr(false, 6, app->local_ext.volume);
    src->coll_share_dup[n] = mkarr(false, 6, app->local_ext.volume);
    src->coll_mom[n] = mkarr(false, 4, app->local_ext.volume);
  }

  int ghost[3] = {1, 1, 1};
  // create non-ideal local extended range from local range
  // has one additional cell in each direction because non-ideal
  // variables are stored at cell vertices
  gkyl_create_vertex_ranges(&app->local, ghost, &src->non_ideal_local_ext, &src->non_ideal_local);

  // check if gradient-closure is present
  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_grad_closure) {
      int nadj[3] = {1, 4, 8}; // cells adjacent to a vertex
      src->non_ideal_vars[i] =
        mkarr(false, nadj[app->ndim - 1] * 10, src->non_ideal_local_ext.volume);
      struct gkyl_ten_moment_grad_closure_inp grad_closure_inp = {
        .grid = &app->grid,
        .k0 = app->species[i].k0,
        .cfl = app->cfl,
        .comm = app->comm,
        .update_range = &app->local,
        .heat_flux_range = &src->non_ideal_local,
      };
      src->grad_closure_slvr[i] = gkyl_ten_moment_grad_closure_new(&grad_closure_inp);
    }
  }

  // Check whether neural network-based closure is present.
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_nn_closure) {
      struct gkyl_ten_moment_nn_closure_inp nn_closure_inp = {
        .grid = &app->grid,
        .k0 = app->species[i].k0,
        .poly_order = app->species[i].poly_order,
        .ann = app->species[i].ann,
      };
      src->nn_closure_slvr[i] = gkyl_ten_moment_nn_closure_new(nn_closure_inp);
    }
  }

  // check if braginskii terms are present
  if (app->has_braginskii) {
    struct gkyl_moment_braginskii_inp brag_inp = {
      .grid = &app->grid,
      .nfluids = app->num_species,
      .epsilon0 = app->field.epsilon0,
      // Check for multiplicative collisionality factor, default is 1.0
      .coll_fac = app->coll_fac == 0 ? 1.0 : app->coll_fac,
    };
    for (int i = 0; i < app->num_species; ++i) {
      // Six stress components and three heat-flux components at each vertex.
      // A gradient closure, if present, has already allocated a larger array.
      if (!(app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_grad_closure)) {
        src->non_ideal_vars[i] = mkarr(false, 9, src->non_ideal_local_ext.volume);
      }
      // Braginskii coefficients depend on pressure and coefficient to obtain
      // pressure is different for different equation systems (gasGamma, vt, Tr(P))
      double p_fac = 1.0;
      if (app->species[i].eqn_type == GKYL_EQN_EULER) {
        p_fac = gkyl_wv_euler_gas_gamma(app->species[i].equation);
      } else if (app->species[i].eqn_type == GKYL_EQN_ISO_EULER) {
        p_fac = gkyl_wv_iso_euler_vt(app->species[i].equation);
      }
      brag_inp.param[i] = (struct gkyl_moment_braginskii_data){
        .type_eqn = app->species[i].eqn_type,
        .type_brag = app->species[i].type_brag,
        .charge = app->species[i].charge,
        .mass = app->species[i].mass,
        .p_fac = p_fac,
      };
    }
    src->brag_slvr = gkyl_moment_braginskii_new(brag_inp);
  }
}

struct gkyl_update_status
moment_coupling_update(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, double tout
)
{
  // Size, start and middle of the part of the step.
  double dt_frac = part == GKYL_MOMENT_STEP_WHOLE ? 1.0 : 0.5;
  double dt_part = dt_frac * dt;
  double tstart = part == GKYL_MOMENT_STEP_SECOND_HALF ? tcurr + dt_part : tcurr;
  double tmid = tstart + 0.5 * dt_part;

  struct gkyl_array *em = app->field.fcurr;
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];
  const struct gkyl_array *app_accels[GKYL_MAX_SPECIES];
  const struct gkyl_array *pr_rhs_const[GKYL_MAX_SPECIES];
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES];

  double dt_suggested = DBL_MAX;
  struct gkyl_ten_moment_grad_closure_status stat;

  for (int i = 0; i < app->num_species; ++i) {
    fluids[i] = app->species[i].fcurr;
  }

  // The convection of the field stands between the sweeps and the sources: on one side of the
  // sources in the halves of a step, and on both in a whole one.
  if (src->convect.slvr) {
    gkyl_moment_em_coupling_bulk_velocity(src->slvr, &app->local, fluids, src->convect.vel);
    moment_convect_extend_velocity(app, &src->convect);
    if (part != GKYL_MOMENT_STEP_FIRST_HALF) {
      moment_convect_update(app, &src->convect, true, tout, 0.5 * dt, em, 0, &app->field);
    }
  }

  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].app_accel_evolve) {
      gkyl_fv_proj_advance(
        app->species[i].app_accel_proj, tmid, &app->local, app->species[i].app_accel
      );
    }
    app_accels[i] = app->species[i].app_accel;

    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_grad_closure) {
      // Non-ideal variables are defined on an extended range with one additional "cell" in each direction.
      // This additional cell accounts for the fact that non-ideal variables are stored at cell vertices.
      stat = gkyl_ten_moment_grad_closure_advance(
        src->grad_closure_slvr[i], &src->non_ideal_local, &app->local, fluids[i], em,
        src->non_ideal_cflrate[i], dt_part, src->non_ideal_vars[i], src->pr_rhs[i]
      );

      // the closure suggests the size of a part
      if (!stat.success) {
        return (struct gkyl_update_status){
          .success = false,
          .dt_suggested = stat.dt_suggested / dt_frac,
        };
      }

      dt_suggested = fmin(dt_suggested, stat.dt_suggested / dt_frac);
    }

    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_nn_closure) {
      // Non-ideal variables are defined on an extended range with one additional "cell" in each direction.
      // This additional cell accounts for the fact that non-ideal variables are stored at cell vertices.
      gkyl_ten_moment_nn_closure_advance(
        src->nn_closure_slvr[i], &src->non_ideal_local, &app->local, fluids[i], em,
        src->non_ideal_vars[i], src->pr_rhs[i]
      );
    }
  }

  if (app->has_braginskii) {
    gkyl_moment_braginskii_advance(
      src->brag_slvr, src->non_ideal_local, app->local, fluids, em, src->non_ideal_cflrate,
      src->non_ideal_vars, src->pr_rhs
    );
  }

  if (app->field.ext_em_evolve) {
    gkyl_fv_proj_advance(app->field.ext_em_proj, tmid, &app->local, app->field.ext_em);
  }

  if (app->field.app_current_evolve) {
    if (app->field.use_explicit_em_coupling) {
      // the stages of an SSP-RK3 step over the whole step
      gkyl_fv_proj_advance(app->field.app_current_proj, tcurr, &app->local, app->field.app_current);
      gkyl_fv_proj_advance(
        app->field.app_current_proj, tcurr + dt, &app->local, app->field.app_current1
      );
      gkyl_fv_proj_advance(
        app->field.app_current_proj, tcurr + 0.5 * dt, &app->local, app->field.app_current2
      );
    } else {
      gkyl_fv_proj_advance(app->field.app_current_proj, tmid, &app->local, app->field.app_current);
    }
  }

  // Get the RHS pointer for accumulation during source update
  for (int i = 0; i < app->num_species; ++i) {
    pr_rhs_const[i] = src->pr_rhs[i];
  }

  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].proj_nT_source &&
        !(app->species[i].nT_source_set_only_once && app->species[i].nT_source_is_set)) {
      gkyl_fv_proj_advance(
        app->species[i].proj_nT_source, tmid, &app->local, app->species[i].nT_source
      );
    }
    nT_sources[i] = app->species[i].nT_source;
    app->species[i].nT_source_is_set = true;
  }

  if (app->field.use_explicit_em_coupling) {
    gkyl_moment_em_coupling_explicit_advance(
      src->slvr, tstart, dt_part, &app->local, fluids, app_accels, pr_rhs_const, em,
      app->field.app_current, app->field.app_current1, app->field.app_current2, app->field.ext_em,
      nT_sources, app->field.app_current_proj, part == GKYL_MOMENT_STEP_SECOND_HALF ? 1 : 0
    );
  } else {
    gkyl_moment_em_coupling_implicit_advance(
      src->slvr, tstart, dt_part, &app->local, fluids, app_accels, pr_rhs_const, em,
      app->field.app_current, app->field.ext_em, nT_sources,
      src->convect.slvr ? src->convect.background : 0, app->has_collision ? src->coll_share : 0,
      part
    );
  }

  for (int i = 0; i < app->num_species; ++i) {
    moment_species_apply_bc(app, tout, &app->species[i], fluids[i]);
  }
  if (app->has_field) {
    moment_field_apply_bc(app, tout, &app->field, em);
  }
  if (src->convect.slvr && part != GKYL_MOMENT_STEP_SECOND_HALF) {
    moment_convect_update(app, &src->convect, false, tout, 0.5 * dt, em, 0, &app->field);
  }
  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

// free sources
void
moment_coupling_release(const struct gkyl_moment_app *app, const struct moment_coupling *src)
{
  gkyl_moment_em_coupling_release(src->slvr);
  moment_convect_release(&src->convect);
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_array_release(src->pr_rhs[i]);
    gkyl_array_release(src->non_ideal_cflrate[i]);
    gkyl_array_release(src->non_ideal_vars[i]);
    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_grad_closure) {
      gkyl_ten_moment_grad_closure_release(src->grad_closure_slvr[i]);
    }
    if (app->species[i].eqn_type == GKYL_EQN_TEN_MOMENT && app->species[i].has_nn_closure) {
      gkyl_ten_moment_nn_closure_release(src->nn_closure_slvr[i]);
    }
  }
  for (int i = 0; i < (app->has_collision ? app->num_species : 0); ++i) {
    gkyl_array_release(src->coll_share[i]);
    gkyl_array_release(src->coll_share_dup[i]);
    gkyl_array_release(src->coll_mom[i]);
  }
  if (app->has_braginskii) {
    gkyl_moment_braginskii_release(src->brag_slvr);
  }
}
