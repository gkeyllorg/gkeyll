#include <gkyl_moment_priv.h>

// Time step of the wave-propagation scheme. With S the sources and H_d the sweep of direction d, a
// step of size dt with more than one direction is
//
//   S(dt/2) H_1(dt/2) ... H_n(dt/2) H_n(dt/2) ... H_1(dt/2) S(dt/2)   (GKYL_MOMENT_SOURCE_OUTER),
//   H_1(dt/2) ... H_n(dt/2) S(dt) H_n(dt/2) ... H_1(dt/2)             (GKYL_MOMENT_SOURCE_MIDDLE),
//
// the same read forwards and backwards, and hence of second order in dt for operators that do not
// commute if every one of them is. A sequence that always runs through the directions in the same
// order, H_1(dt) ... H_n(dt), leaves an error of first order in the splitting: small for most
// solutions, but of one sign in every step, which a source that damps what the sweeps leave (that
// of the GLM correction of MHD) accumulates. With a single direction the first of the two is
// S(dt/2) H_1(dt) S(dt/2).
//
// The sweeps limit the step: with two in each direction each takes half of it, so a step may be
// twice as long as the time step of a sweep and costs as many sweeps per unit time as with whole
// sweeps. The sources are applied over half a step at a time, in one order in the first half and in
// the opposite one in the second; in the middle of the step the two halves join, and the coupling
// of the fluids with the electric field is solved once for both.

struct gkyl_wave_prop_status
moment_wave_prop_sweeps(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt,
  gkyl_wave_prop *const slvr[], const struct gkyl_array *mask, struct gkyl_array *const f[],
  const struct moment_species *species, const struct moment_field *field,
  const struct moment_spacetime *spacetime
)
{
  struct gkyl_wave_prop_status stat = {.success = 1, .dt_suggested = DBL_MAX, .max_speed = 0.0};

  int k_start = part == GKYL_MOMENT_STEP_SECOND_HALF ? app->num_sweeps / 2 : 0;
  int k_end = part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : app->num_sweeps;
  for (int k = k_start; k < k_end; ++k) {
    const struct moment_sweep *sweep = &app->sweeps[k];
    struct gkyl_array *fout = f[sweep->out];
    struct gkyl_wave_prop_status sweep_stat = gkyl_wave_prop_advance(
      slvr[sweep->dir], tcurr, app->sweep_dt_frac * dt, &app->local, mask, f[sweep->in], fout
    );

    double dt_suggested = sweep_stat.dt_suggested / app->sweep_dt_frac;
    if (!sweep_stat.success) {
      return (struct gkyl_wave_prop_status){.success = 0, .dt_suggested = dt_suggested};
    }
    stat.dt_suggested = fmin(stat.dt_suggested, dt_suggested);
    stat.max_speed = fmax(stat.max_speed, sweep_stat.max_speed);

    double tbc = tcurr + sweep->bc_time_frac * dt;
    if (species) {
      moment_species_apply_bc(app, tbc, species, fout);
    } else if (field) {
      moment_field_apply_bc(app, tbc, field, fout);
    } else {
      moment_spacetime_apply_bc(app, tbc, spacetime, fout);
    }
  }

  if (app->num_sweeps == 1) {
    gkyl_array_copy(f[0], f[1]);
  }
  return stat;
}

// Geometric sources of the general relativistic species over a time dt, giving a state at the time
// tout.
static void
moment_geom_source_update(gkyl_moment_app *app, double tout, double dt)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct moment_species *sp = &app->species[i];
    if (sp->gr_euler_source) {
      gkyl_gr_euler_source_advance(sp->gr_euler_source, dt, sp->fcurr);
      moment_species_apply_bc(app, tout, sp, sp->fcurr);
    }
    if (sp->gr_mhd_source) {
      gkyl_gr_mhd_source_advance(sp->gr_mhd_source, dt, sp->fcurr);
      moment_species_apply_bc(app, tout, sp, sp->fcurr);
    }
  }
}

// Coupling of the charged general relativistic fluids with their field over a part of a step dt,
// giving a state at the time tout. The convection of the field with the fluids stands between the
// sweeps and the coupling, on both sides of it in a whole step.
static void
moment_gr_fluid_em_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tout, double dt
)
{
  if (!app->gr_fluid_em_source) {
    return;
  }
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
  for (int i = 0; i < app->num_gr_fluids; ++i) {
    fluid[i] = app->species[app->gr_fluid_idx[i]].fcurr;
  }
  const struct moment_species *em = &app->species[app->gr_em_idx];
  gkyl_gr_fluid_em_source_bulk_velocity(app->gr_fluid_em_source, fluid, app->gr_convect.vel);
  moment_convect_extend_velocity(app, &app->gr_convect);
  if (part != GKYL_MOMENT_STEP_FIRST_HALF) {
    moment_convect_update(app, &app->gr_convect, true, tout, 0.5 * dt, em->fcurr, em, 0);
  }

  double dt_part = part == GKYL_MOMENT_STEP_WHOLE ? dt : 0.5 * dt;
  gkyl_gr_fluid_em_source_advance(
    app->gr_fluid_em_source, dt_part, fluid, em->fcurr, app->gr_convect.background
  );
  for (int i = 0; i < app->num_gr_fluids; ++i) {
    moment_species_apply_bc(app, tout, &app->species[app->gr_fluid_idx[i]], fluid[i]);
  }
  moment_species_apply_bc(app, tout, em, em->fcurr);

  if (part != GKYL_MOMENT_STEP_SECOND_HALF) {
    moment_convect_update(app, &app->gr_convect, false, tout, 0.5 * dt, em->fcurr, em, 0);
  }
}

// Sources over a part of a step dt that starts at tcurr. The second half takes them in the opposite
// order of the first, and a whole step in the order of the second half and then that of the first,
// with one solve of the coupling of the fluids with the field in between.
static struct gkyl_update_status
moment_source_update(gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  struct gkyl_update_status status = {.success = true, .dt_suggested = DBL_MAX};

  bool is_whole = part == GKYL_MOMENT_STEP_WHOLE;
  double dt_half = 0.5 * dt;
  // time of the boundary conditions of the state after the sources
  double tout = is_whole ? tcurr + dt_half :
                           (part == GKYL_MOMENT_STEP_FIRST_HALF ? tcurr : tcurr + dt);

  if (part != GKYL_MOMENT_STEP_FIRST_HALF) {
    moment_geom_source_update(app, tout, dt_half);
    if (app->update_mhd_source) {
      mhd_src_update(app, &app->mhd_source, tout, dt_half);
    }
    if (app->spacetime.evolve &&
        !moment_spacetime_source_update(app, &app->spacetime, tout, dt_half)) {
      // An invalid evolved state of the spacetime: the step is retried with half of it.
      return (struct gkyl_update_status){.success = false, .dt_suggested = 0.5 * dt};
    }
  }
  if (part == GKYL_MOMENT_STEP_SECOND_HALF) {
    moment_gr_fluid_em_update(app, part, tout, dt);
  }
  if (app->update_sources) {
    status = moment_coupling_update(app, &app->sources, part, tcurr, dt, tout);
  }
  if (part != GKYL_MOMENT_STEP_SECOND_HALF && status.success) {
    moment_gr_fluid_em_update(app, part, tout, dt);
    if (app->spacetime.evolve &&
        !moment_spacetime_source_update(app, &app->spacetime, tout, dt_half)) {
      // An invalid evolved state of the spacetime: the step is retried with half of it.
      return (struct gkyl_update_status){.success = false, .dt_suggested = 0.5 * dt};
    }
    if (app->update_mhd_source) {
      mhd_src_update(app, &app->mhd_source, tout, dt_half);
    }
    moment_geom_source_update(app, tout, dt_half);
  }

  app->stat.sources_tm += gkyl_time_diff_now_sec(wst);
  return status;
}

// Hyperbolic update of the field, of the species and of the evolved spacetime over a part of a step
// dt that starts at tcurr.
static struct gkyl_update_status
moment_hyperbolic_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt
)
{
  struct gkyl_update_status s = {.success = true, .dt_suggested = DBL_MAX};
  double dt_suggested = DBL_MAX;

  if (app->has_field) {
    struct timespec fl_tm = gkyl_wall_clock();
    s = moment_field_update(app, part, &app->field, tcurr, dt);
    app->stat.field_tm += gkyl_time_diff_now_sec(fl_tm);
    if (!s.success) {
      return s;
    }
    dt_suggested = fmin(dt_suggested, s.dt_suggested);
  }

  struct timespec sp_tm = gkyl_wall_clock();
  for (int i = 0; i < app->num_species && s.success; ++i) {
    s = moment_species_update(app, part, &app->species[i], tcurr, dt);
    dt_suggested = fmin(dt_suggested, s.dt_suggested);
  }
  app->stat.species_tm += gkyl_time_diff_now_sec(sp_tm);
  if (!s.success) {
    return s;
  }

  if (app->spacetime.evolve) {
    struct timespec st_tm = gkyl_wall_clock();
    s = moment_spacetime_update(app, part, &app->spacetime, tcurr, dt);
    app->stat.spacetime_tm += gkyl_time_diff_now_sec(st_tm);
    if (!s.success) {
      return s;
    }
    dt_suggested = fmin(dt_suggested, s.dt_suggested);
  }
  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

// Copies of the solution at the start of a step, and back.
static void
moment_save_solution(gkyl_moment_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_array_copy(app->species[i].fdup, app->species[i].f[0]);
  }
  if (app->has_field) {
    gkyl_array_copy(app->field.fdup, app->field.f[0]);
  }
  if (app->spacetime.evolve) {
    gkyl_array_copy(app->spacetime.fdup, app->spacetime.f[0]);
  }
}

static void
moment_restore_solution(gkyl_moment_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    app->species[i].fcurr = app->species[i].f[0];
    gkyl_array_copy(app->species[i].fcurr, app->species[i].fdup);
  }
  if (app->has_field) {
    app->field.fcurr = app->field.f[0];
    gkyl_array_copy(app->field.fcurr, app->field.fdup);
  }
  if (app->spacetime.evolve) {
    app->spacetime.fcurr = app->spacetime.f[0];
    gkyl_array_copy(app->spacetime.fcurr, app->spacetime.fdup);
  }
}

// Attempt a step of size dt on the solution in f[0]. If one of its parts allows only a smaller step,
// the status is that of a failure, with that step suggested, and f[0] holds no solution.
static struct gkyl_update_status
moment_attempt_step(gkyl_moment_app *app, double tcurr, double dt)
{
  // The adaptive speed of the GLM correction of the step, for all of its parts.
  for (int i = 0; i < app->num_species; ++i) {
    moment_species_glm_ch_start(app, &app->species[i]);
  }

  // The parts of the step, in order.
  enum { NUM_PARTS = 3 };
  bool is_source_outer = app->source_split == GKYL_MOMENT_SOURCE_OUTER;
  double dt_suggested = DBL_MAX;
  for (int k = 0; k < NUM_PARTS; ++k) {
    enum gkyl_moment_step_part part = GKYL_MOMENT_STEP_WHOLE;
    if (k != 1) {
      part = k == 0 ? GKYL_MOMENT_STEP_FIRST_HALF : GKYL_MOMENT_STEP_SECOND_HALF;
    }
    bool is_source = is_source_outer == (k != 1);
    if (!is_source) {
      moment_coll_share_start(app, &app->sources);
    }
    struct gkyl_update_status s = is_source ? moment_source_update(app, part, tcurr, dt) :
                                              moment_hyperbolic_update(app, part, tcurr, dt);
    if (!s.success) {
      return s;
    }
    if (!is_source) {
      moment_coll_share_end(app, &app->sources, part, tcurr, dt, false);
    }
    dt_suggested = fmin(dt_suggested, s.dt_suggested);
  }
  app->spacetime.der_damp_update(app, &app->spacetime, tcurr + dt, dt);

  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

// The share of the sweeps for the first step of a run with collisions and the sources outside, from
// sweeps over the step they allow, at most dt, of the solution at the start of the step.
static void
moment_trial_coll_share(gkyl_moment_app *app, double dt)
{
  struct gkyl_update_status s = {.success = false};
  while (!s.success) {
    moment_coll_share_start(app, &app->sources);
    s = moment_hyperbolic_update(app, GKYL_MOMENT_STEP_WHOLE, app->tcurr, dt);
    if (s.success) {
      moment_coll_share_end(app, &app->sources, GKYL_MOMENT_STEP_WHOLE, app->tcurr, dt, true);
    }
    dt = s.dt_suggested;
    moment_restore_solution(app);
  }
}

// Copies of the share of the sweeps with collisions at the start of a step, and back.
static void
moment_save_coll_share(gkyl_moment_app *app)
{
  struct moment_coupling *src = &app->sources;
  for (int i = 0; i < (app->has_collision ? app->num_species : 0); ++i) {
    gkyl_array_copy(src->coll_share_dup[i], src->coll_share[i]);
  }
  src->has_coll_share_dup = src->has_coll_share;
}

static void
moment_restore_coll_share(gkyl_moment_app *app)
{
  struct moment_coupling *src = &app->sources;
  for (int i = 0; i < (app->has_collision ? app->num_species : 0); ++i) {
    gkyl_array_copy(src->coll_share[i], src->coll_share_dup[i]);
  }
  src->has_coll_share = src->has_coll_share_dup;
}

struct gkyl_update_status
moment_update_one_step(gkyl_moment_app *app, double dt0)
{
  // in case the step has to be taken again
  moment_save_solution(app);

  if (app->has_collision && app->update_sources && !app->sources.has_coll_share &&
      app->source_split == GKYL_MOMENT_SOURCE_OUTER) {
    moment_trial_coll_share(app, dt0);
  }
  moment_save_coll_share(app);

  double dt = dt0;
  struct gkyl_update_status s = moment_attempt_step(app, app->tcurr, dt);
  while (!s.success) {
    app->stat.nfail += 1;
    dt = s.dt_suggested;
    moment_restore_solution(app);
    moment_restore_coll_share(app);
    s = moment_attempt_step(app, app->tcurr, dt);
  }

  // A solution with nans on any rank is a failure of the update: go back to the last solution, so
  // that it can be written out.
  double has_nans = 0.0, has_nans_global = 0.0;
  for (int i = 0; i < app->num_species; ++i) {
    has_nans = check_for_nans(app->species[i].f[0], app->local) ? 1.0 : has_nans;
  }
  if (app->spacetime.evolve) {
    has_nans = check_for_nans(app->spacetime.f[0], app->local) ? 1.0 : has_nans;
  }
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &has_nans, &has_nans_global);
  if (has_nans_global > 0.0) {
    moment_restore_solution(app);
    moment_restore_coll_share(app);
  }

  return (struct gkyl_update_status){
    .success = !(has_nans_global > 0.0),
    .dt_actual = dt,
    .dt_suggested = s.dt_suggested,
  };
}
