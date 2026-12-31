#include <gkyl_moment_priv.h>

// Time step of the wave-propagation scheme. With S the sources and H_d the sweep of direction d, a
// step of size dt with more than one direction is
//
//   S(dt/2) H_1(dt/2) ... H_n(dt/2) H_n(dt/2) ... H_1(dt/2) S(dt/2)   (GKYL_MOMENT_SOURCE_OUTER),
//   H_1(dt/2) ... H_n(dt/2) S(dt) H_n(dt/2) ... H_1(dt/2)             (GKYL_MOMENT_SOURCE_MIDDLE),
//
// the same read forwards and backwards, and hence of second order in dt for operators that do not
// commute if every one of them is. A sequence that always runs through the directions in the same
// order, H_1(dt) ... H_n(dt), leaves an error of first order in the splitting. On a uniform grid it
// is small for most solutions, but of one sign in every step. On a mapped grid the sweep of a
// direction advances a cell by the difference of the fluxes of its two faces of that direction,
// which does not vanish for a uniform state (only the sum over the directions does), and the error
// is that of a scheme of first order. With a single direction the first of the two is
// S(dt/2) H_1(dt) S(dt/2).
//
// The sweeps limit the step: with two in each direction each takes half of it, so a step may be
// twice as long as the time step of a sweep and costs as many sweeps per unit time as with whole
// sweeps.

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

    // a sweep suggests its own time step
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

// Sources over a part of a step dt that starts at tcurr. The second half takes them in the opposite
// order of the first, and a whole step in the order of the second half and then that of the first,
// with one update of the coupling of the fluids with the field in between.
static struct gkyl_update_status
moment_source_update(gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  struct gkyl_update_status status = {.success = true, .dt_suggested = DBL_MAX};

  double dt_half = 0.5 * dt;
  double dt_part = part == GKYL_MOMENT_STEP_WHOLE ? dt : dt_half;

  if (part != GKYL_MOMENT_STEP_FIRST_HALF && app->update_mhd_source) {
    mhd_src_update(app, &app->mhd_source, tcurr, dt_half);
  }
  if (app->update_sources) {
    int nstrang = part == GKYL_MOMENT_STEP_SECOND_HALF ? 1 : 0;
    status = moment_coupling_update(app, &app->sources, nstrang, tcurr, dt_part);
  }
  if (part != GKYL_MOMENT_STEP_SECOND_HALF && status.success && app->update_mhd_source) {
    mhd_src_update(app, &app->mhd_source, tcurr, dt_half);
  }

  app->stat.sources_tm += gkyl_time_diff_now_sec(wst);
  return status;
}

// Hyperbolic update of the field and of the species over a part of a step dt that starts at tcurr.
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
}

// Attempt a step of size dt on the solution in f[0]. If one of its parts allows only a smaller step,
// the status is that of a failure, with that step suggested, and f[0] holds no solution.
static struct gkyl_update_status
moment_attempt_step(gkyl_moment_app *app, double tcurr, double dt)
{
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
    struct gkyl_update_status s = is_source ? moment_source_update(app, part, tcurr, dt) :
                                              moment_hyperbolic_update(app, part, tcurr, dt);
    if (!s.success) {
      return s;
    }
    dt_suggested = fmin(dt_suggested, s.dt_suggested);
  }

  return (struct gkyl_update_status){.success = true, .dt_suggested = dt_suggested};
}

struct gkyl_update_status
moment_update_one_step(gkyl_moment_app *app, double dt0)
{
  // in case the step has to be taken again
  moment_save_solution(app);

  double dt = dt0;
  struct gkyl_update_status s = moment_attempt_step(app, app->tcurr, dt);
  while (!s.success) {
    app->stat.nfail += 1;
    dt = s.dt_suggested;
    moment_restore_solution(app);
    s = moment_attempt_step(app, app->tcurr, dt);
  }

  // A solution with nans on any rank is a failure of the update: go back to the last solution, so
  // that it can be written out. The check reads the arrays on the host.
  double has_nans = 0.0, has_nans_global = 0.0;
  for (int i = 0; i < app->num_species && !app->use_gpu; ++i) {
    has_nans = check_for_nans(app->species[i].f[0], app->local) ? 1.0 : has_nans;
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &has_nans, &has_nans_global);
  if (has_nans_global > 0.0) {
    moment_restore_solution(app);
  }

  return (struct gkyl_update_status){
    .success = !(has_nans_global > 0.0),
    .dt_actual = dt,
    .dt_suggested = s.dt_suggested,
  };
}
