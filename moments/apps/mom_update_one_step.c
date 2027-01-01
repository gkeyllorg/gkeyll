#include <gkyl_moment_priv.h>

// Time step of the wave-propagation scheme. With S the sources and H_d the sweep along direction
// d, a step of size dt over n > 1 directions is
//
//   S(dt/2) H_1(dt/2) ... H_n(dt/2) H_n(dt/2) ... H_1(dt/2) S(dt/2)   (GKYL_MOMENT_SOURCE_OUTER)
//   H_1(dt/2) ... H_n(dt/2) S(dt) H_n(dt/2) ... H_1(dt/2)             (GKYL_MOMENT_SOURCE_MIDDLE)
//
// Both sequences are symmetric in time, which makes the splitting second order in dt for
// second-order operators that do not commute. A step that sweeps the directions in one fixed
// order, H_1(dt) ... H_n(dt), has a first-order splitting error. On a mapped grid, the flux
// difference of the two faces of a cell for a uniform state vanishes in the sum over the
// directions. A single sweep therefore changes a uniform state, and the fixed order reduces the
// scheme to first order.
//
// With one direction, the first sequence is S(dt/2) H_1(dt) S(dt/2).
//
// Each sweep of a step over n > 1 directions advances dt/2, so the CFL limit of a sweep allows a
// step of twice the time step of a sweep. The number of sweeps per unit time equals that of a
// step with one sweep of dt per direction.

struct gkyl_wave_prop_status
moment_wave_prop_sweeps(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt,
  gkyl_wave_prop *const slvr[], const struct gkyl_array *mask, struct gkyl_array *const f[],
  const struct moment_species *species, const struct moment_field *field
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

    // Convert the time step the sweep suggests to that of a step.
    double dt_suggested = sweep_stat.dt_suggested / app->sweep_dt_frac;
    if (!sweep_stat.success) {
      return (struct gkyl_wave_prop_status){.success = 0, .dt_suggested = dt_suggested};
    }
    stat.dt_suggested = fmin(stat.dt_suggested, dt_suggested);
    stat.max_speed = fmax(stat.max_speed, sweep_stat.max_speed);

    double tbc = tcurr + sweep->bc_time_frac * dt;
    if (species) {
      moment_species_apply_bc(app, tbc, species, fout);
    } else {
      moment_field_apply_bc(app, tbc, field, fout);
    }
  }

  if (app->num_sweeps == 1) {
    gkyl_array_copy(f[0], f[1]);
  }
  return stat;
}

/**
 * Apply the sources over a part of a step. The second half applies them in the reverse order of
 * the first half. A whole step applies them in the order of the second half and then in that of
 * the first half, with one update of the fluid-field coupling in between.
 *
 * @param app Moment app.
 * @param part Part of the step to cover.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @return Status of the update, with the suggested time step.
 */
static struct gkyl_update_status
moment_source_update(gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  struct gkyl_update_status status = {.success = true, .dt_suggested = DBL_MAX};

  bool is_whole = part == GKYL_MOMENT_STEP_WHOLE;
  double dt_half = 0.5 * dt;
  // Time of the boundary conditions of the state after the sources.
  double tout = is_whole ? tcurr + dt_half :
                           (part == GKYL_MOMENT_STEP_FIRST_HALF ? tcurr : tcurr + dt);

  if (part != GKYL_MOMENT_STEP_FIRST_HALF && app->update_mhd_source) {
    mhd_src_update(app, &app->mhd_source, tcurr, dt_half);
  }
  if (app->update_sources) {
    status = moment_coupling_update(app, &app->sources, part, tcurr, dt, tout);
  }
  if (part != GKYL_MOMENT_STEP_SECOND_HALF && status.success && app->update_mhd_source) {
    mhd_src_update(app, &app->mhd_source, tcurr, dt_half);
  }

  app->stat.sources_tm += gkyl_time_diff_now_sec(wst);
  return status;
}

/**
 * Update the field and the species by the sweeps of a part of a step.
 *
 * @param app Moment app.
 * @param part Part of the step to cover.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @return Status of the update, with the suggested time step.
 */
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
  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

/**
 * Save the solution at the start of a step.
 *
 * @param app Moment app.
 */
static void
moment_save_solution(gkyl_moment_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_array_copy(app->species[i].fdup, app->species[i].f[0]);
  }
  if (app->has_field) {
    gkyl_array_copy(app->field.fdup, app->field.f[0]);
  }
}

/**
 * Restore the solution saved by moment_save_solution.
 *
 * @param app Moment app.
 */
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
}

/**
 * Attempt a step on the solution in f[0]. The attempt fails if one of its parts needs a smaller
 * time step. The status then carries that time step, and f[0] holds no solution.
 *
 * @param app Moment app.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @return Status of the attempt, with the suggested time step.
 */
static struct gkyl_update_status
moment_attempt_step(gkyl_moment_app *app, double tcurr, double dt)
{
  // A step has three parts: the outer operator over the first half, the middle operator over the
  // whole step and the outer operator over the second half.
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

  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

/**
 * Compute the share of the sweeps for the first step of a run with collisions and the sources
 * outside the sweeps. The trial sweeps start from the solution at the start of the step and cover
 * the largest step they allow, at most dt. The solution is unchanged on return.
 *
 * @param app Moment app.
 * @param dt Size of the step.
 */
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

/**
 * Save the share of the sweeps with collisions at the start of a step.
 *
 * @param app Moment app.
 */
static void
moment_save_coll_share(gkyl_moment_app *app)
{
  struct moment_coupling *src = &app->sources;
  bool has_share = app->has_collision && app->update_sources;
  for (int i = 0; i < (has_share ? app->num_species : 0); ++i) {
    gkyl_array_copy(src->coll_share_dup[i], src->coll_share[i]);
  }
  src->has_coll_share_dup = src->has_coll_share;
}

/**
 * Restore the share saved by moment_save_coll_share.
 *
 * @param app Moment app.
 */
static void
moment_restore_coll_share(gkyl_moment_app *app)
{
  struct moment_coupling *src = &app->sources;
  bool has_share = app->has_collision && app->update_sources;
  for (int i = 0; i < (has_share ? app->num_species : 0); ++i) {
    gkyl_array_copy(src->coll_share[i], src->coll_share_dup[i]);
  }
  src->has_coll_share = src->has_coll_share_dup;
}

struct gkyl_update_status
moment_update_one_step(gkyl_moment_app *app, double dt0)
{
  // Save the solution in case the step fails.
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

  // A solution with nans on any rank fails the step. We restore the last solution so that the
  // app can write it out. The check reads the host arrays and does not run on GPUs.
  double has_nans = 0.0, has_nans_global = 0.0;
  for (int i = 0; i < app->num_species && !app->use_gpu; ++i) {
    has_nans = check_for_nans(app->species[i].f[0], app->local) ? 1.0 : has_nans;
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &has_nans, &has_nans_global);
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
