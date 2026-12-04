#include <gkyl_gk_neut_species_priv.h>

static void
gk_neut_species_calc_integ_mom_dt_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **mom_dt
)
{
  // No time-rate diagnostics for this species.
}

static void
gk_neut_species_calc_integ_mom_dt_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **mom_dt
)
{
  struct timespec wst = gkyl_wall_clock();
  gk_integ_moms_neut_calc(app, gkns, &gkns->fdot_integ_moms, fin);
  gk_integ_moms_save_dt(&gkns->fdot_integ_moms, dt, mom_dt);
  app->stat.fdot_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_neut_species_calc_integ_mom_dt(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
)
{
  gkns->calc_integ_mom_dt_func(app, gkns, fin, dt, fdot_integ_mom);
}

void
gk_neut_species_init_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gkns)
{
  const enum gkyl_distribution_moments types[] = {GKYL_F_MOMENT_M0M1M2};
  gk_integ_moms_neut_init(app, gkns, &gkns->integ_moms, 1, types);
  gkns->time_rate_diags = gkns->info.time_rate_diagnostics || gkns->gksbal.num_diags > 0;
  if (gkns->time_rate_diags) {
    gk_integ_moms_neut_init(app, gkns, &gkns->fdot_integ_moms, 1, types);
    gkns->fdot_mom_old = gk_integ_moms_alloc_dt(app, &gkns->fdot_integ_moms);
    gkns->fdot_mom_new = gk_integ_moms_alloc_dt(app, &gkns->fdot_integ_moms);
    gkns->calc_integ_mom_dt_func = gk_neut_species_calc_integ_mom_dt_enabled;
  }
}

void
gk_neut_species_release_integrated_mom(
  const gkyl_gyrokinetic_app *app, const struct gk_species *gkns
)
{
  gk_integ_moms_release(app, &gkns->integ_moms);
  if (gkns->time_rate_diags) {
    gk_integ_moms_release_dt(&gkns->fdot_integ_moms, gkns->fdot_mom_old);
    gk_integ_moms_release_dt(&gkns->fdot_integ_moms, gkns->fdot_mom_new);
    gk_integ_moms_release(app, &gkns->fdot_integ_moms);
  }
}

void
gk_neut_species_init(struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_species *gkns)
{
  struct gkyl_gyrokinetic_species info = gkns->info;
  // The shared input also exposes charged-only modules; never silently ignore them.
  if (info.flr.type || info.positivity.type || info.positivity.quasineutrality_rescale ||
      info.time_rate_multiplier.num_multipliers || info.scale_with_polarization ||
      info.damping.type || info.anomalous_diffusion.anomalous_diff_id ||
      info.source_bgk.source_bgk_id || info.radiation.radiation_id || info.react.num_react ||
      info.write_omega_cfl || info.num_integrated_diag_moments) {
    gkyl_exit("Neutral species requested a charged-only operator or diagnostic.");
  }
  if (info.collisionless.type != GKYL_GK_COLLISIONLESS_NONE &&
      info.collisionless.type != GKYL_GK_COLLISIONLESS_NEUTRAL) {
    gkyl_exit("Neutral species require NEUTRAL or NONE collisionless terms.");
  }
  if (info.collisions.collision_id != GKYL_NO_COLLISIONS &&
      info.collisions.collision_id != GKYL_BGK_COLLISIONS) {
    gkyl_exit("Neutral species support BGK collisions only.");
  }
  if (info.scaling.type && info.scaling.type != GKYL_GK_SPECIES_SCALING_RECYCLING_IZ_BALANCE) {
    gkyl_exit("Neutral species support recycling/ionization-balance scaling only.");
  }
  if (info.cells[0] == 0 && info.source.source_id) {
    gkyl_exit("Sources are not supported for fluid neutral species.");
  }
  if (info.cells[0] != 0 && info.vdim != 3) {
    gkyl_exit("Kinetic neutral species require three velocity dimensions.");
  }
  memset(gkns, 0, sizeof *gkns);
  gkns->info = info;
  gkns->calc_integ_mom_dt_func = gk_neut_species_calc_integ_mom_dt_disabled;
  if (gkns->info.cells[0] == 0) {
    // Fluid neutrals.
    gk_neut_species_fluid_init(gk, app, gkns);
  } else {
    // Kinetic neutrals.
    gk_neut_species_kinetic_init(gk, app, gkns);
  }
  gk_species_balance_init(app, &gkns->gksbal);
}

void
gk_neut_species_apply_ic(gkyl_gyrokinetic_app *app, struct gk_species *gkns, double t0)
{
  if (gkns->time_rate_diags) {
    gk_integ_moms_clear_dt(&gkns->fdot_integ_moms, gkns->fdot_mom_old, gkns->fdot_mom_new);
  }
  if (gkns->info.init_from_file.type == 0) {
    gk_neut_species_projection_calc(app, gkns, &gkns->proj_init, gkns->f, t0);
  }

  // We are pre-computing source for now as it is time-independent.
  gk_neut_species_source_calc(app, gkns, &gkns->src, gkns->lte.f_lte, t0);
}

void
gk_neut_species_apply_ic_cross(gkyl_gyrokinetic_app *app, struct gk_species *gkns_self, double t0)
{
  // Store initial density in scaling operator.
  gk_neut_species_scaling_apply_ic_cross(app, gkns_self, &gkns_self->sca);
}

double
gk_neut_species_cfl_dt(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *cflrate
)
{
  app->stat.n_neut_species_omega_cfl += 1;
  struct timespec tm = gkyl_wall_clock();
  gkyl_array_reduce_range(gkns->omega_cfl, cflrate, GKYL_MAX, &gkns->local);
  double omega_cfl_ho;
  if (app->use_gpu) {
    gkyl_cu_memcpy(&omega_cfl_ho, gkns->omega_cfl, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    omega_cfl_ho = gkns->omega_cfl[0];
  }
  app->stat.neut_species_omega_cfl_tm += gkyl_time_diff_now_sec(tm);
  return omega_cfl_ho > 0.0 ? app->cfl / omega_cfl_ho : DBL_MAX;
}

double
gk_neut_species_rhs_cfl_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin,
  uint64_t methods, struct gkyl_array *cflrate
)
{
  return cflrate ? gk_neut_species_cfl_dt(app, gkns, cflrate) : DBL_MAX;
}

void
gk_neut_species_rhs_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_gyrokinetic_fdot_args *args,
  uint64_t methods, double dt, struct gkyl_array *cflrate
)
{
  int idx = gkns - app->species;
  gkyl_array_clear(args->fout[idx], 0.0);
  gk_stepped_moms_clear(&gkns->step_moms, args->smom_out[idx], 0.0);
  for (int i = 0; i < gkns->num_rhs_ops; ++i) {
    gk_rhs_operator_advance(app, gkns->rhs_ops[i], args, methods, dt, cflrate);
  }
}

double
gk_neut_species_rhs_cfl(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin,
  uint64_t methods, struct gkyl_array *cflrate
)
{
  return gkns->rhs_cfl_func(app, gkns, fin, methods, cflrate);
}

void
gk_neut_species_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_gyrokinetic_fdot_args *args,
  uint64_t methods, double dt, struct gkyl_array *cflrate
)
{
  gkns->rhs_func(app, gkns, args, methods, dt, cflrate);
}

void
gk_neut_species_step_f(
  struct gk_species *gkns, struct gkyl_array *out, double a, const struct gkyl_array *inp
)
{
  // Accummulate function for forward euler method.
  gkns->step_f_func(out, a, inp);
}

void
gk_neut_species_combine(
  struct gk_species *gkns, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  // Combine function for rk3 updates.
  gkns->combine_func(out, c1, arr1, c2, arr2, rng);
}

void
gk_neut_species_copy_range(
  struct gk_species *gkns, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  // Copy function for rk3 updates.
  gkns->copy_func(out, inp, range);
}

void
gk_neut_species_apply_bc(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, struct gkyl_array *f
)
{
  gkns->bc_func(app, gkns, tm, f);
}

void
gk_neut_species_write(gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame)
{
  gkns->write_func(app, gkns, tm, frame);
}

void
gk_neut_species_write_mom(gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame)
{
  gkns->write_mom_func(app, gkns, tm, frame);
}

void
gk_neut_species_calc_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm)
{
  gkns->calc_integrated_mom_func(app, gkns, tm);
}

void
gk_neut_species_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gkns)
{
  gkns->write_integrated_mom_func(app, gkns);
}

void
gk_neut_species_n_iter_corr(gkyl_gyrokinetic_app *app, const struct gk_species *gkns, int sidx)
{
  gkns->report_n_iter_corr_func(app, gkns, sidx);
}

void
gk_neut_species_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gkns)
{
  gk_species_balance_release(app, &gkns->gksbal);
  gkns->release_func(app, gkns);
}

/**
 *
 * Methods common to fluid and kinetic neutrals.
 *
 */

double
gk_neut_species_rhs_cfl_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin,
  uint64_t methods, struct gkyl_array *cflrate
)
{
  return DBL_MAX;
}

void
gk_neut_species_rhs_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_gyrokinetic_fdot_args *args,
  uint64_t methods, double dt, struct gkyl_array *cflrate
)
{
  int idx = gkns - app->species;
  gk_stepped_moms_clear(&gkns->step_moms, args->smom_out[idx], 0.0);
}

void
gk_neut_species_apply_bc_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, struct gkyl_array *f
)
{
  // empty function
}

void
gk_neut_species_step_f_dynamic(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  gkyl_array_accumulate(gkyl_array_scale(out, dt), 1.0, inp);
}

void
gk_neut_species_step_f_static(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  // Do nothing.
}

void
gk_neut_species_combine_dynamic(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  gkyl_array_accumulate_range(gkyl_array_set_range(out, c1, arr1, rng), c2, arr2, rng);
}

void
gk_neut_species_combine_static(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  // Do nothing.
}

void
gk_neut_species_copy_range_dynamic(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  gkyl_array_copy_range(out, inp, range);
}

void
gk_neut_species_copy_range_static(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  // Do nothing.
}

void
gk_neut_species_write_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  struct timespec wst = gkyl_wall_clock();
  // Package metadata.
  gkyl_msgpack_map_elem_set_double(gkns->io_meta_phase_len, gkns->io_meta_phase, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gkns->io_meta_phase_len, gkns->io_meta_phase, "frame", frame);
  struct gkyl_msgpack_map_elem desc_f[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = gkns->is_fluid ? "Neutral fluid moments times Jacobians." :
                               "Neutral species distribution times Jacobians.",
    },
    {.key = "is_fluid", .elem_type = GKYL_MP_BOOL, .bval = gkns->is_fluid},
  };
  int desc_f_len = sizeof(desc_f) / sizeof(desc_f[0]);
  int io_meta_len[] = {gkns->io_meta_phase_len, app->gk_geom->io_meta_basic_len, desc_f_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gkns->io_meta_phase, app->gk_geom->io_meta_basic, desc_f
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gkns->info.name, frame);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gkns->info.name, frame);

  // Copy data from device to host before writing it out.
  if (app->use_gpu) {
    gkyl_array_copy(gkns->f_host, gkns->f);
  }

  struct timespec wtm = gkyl_wall_clock();
  gkyl_comm_array_write(gkns->comm, &gkns->grid, &gkns->local, mt, gkns->f_host, fileNm);
  app->stat.neut_species_io_tm += gkyl_time_diff_now_sec(wtm);
  app->stat.n_neut_io += 1;

  gkyl_msgpack_data_release(mt);
}

void
gk_neut_species_write_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  // Package metadata.
  gkyl_msgpack_map_elem_set_double(gkns->io_meta_phase_len, gkns->io_meta_phase, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gkns->io_meta_phase_len, gkns->io_meta_phase, "frame", frame);
  for (int m = 0; m < gkns->info.num_diag_moments; ++m) {
    struct timespec wst = gkyl_wall_clock();
    gk_neut_species_moment_calc(app, &gkns->moms[m], gkns->local, app->local, gkns->f);
    app->stat.n_neut_mom += 1;

    // Rescale moment by inverse of Jacobian if necessary.
    gk_neut_species_moment_diag_jacobgeo_div(
      app, &gkns->moms[m], gkns->moms[m].marr, gkns->moms[m].marr
    );
    app->stat.neut_species_diag_calc_tm += gkyl_time_diff_now_sec(wst);

    struct timespec wtm = gkyl_wall_clock();
    if (app->use_gpu) {
      gkyl_array_copy(gkns->moms[m].marr_host, gkns->moms[m].marr);
    }

    struct gkyl_msgpack_map_elem desc_mom[] = {
      {
        .key = "Description",
        .elem_type = GKYL_MP_STRING,
        .cval = (char *)gkyl_distribution_moments_descriptions[gkns->info.diag_moments[m]],
      },
    };
    int io_meta_len[] = {gkns->io_meta_phase_len, app->gk_geom->io_meta_basic_len, 1};
    const struct gkyl_msgpack_map_elem *io_meta[] = {
      gkns->io_meta_phase, app->gk_geom->io_meta_basic, desc_mom
    };
    struct gkyl_msgpack_data *mt =
      gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

    const char *fmt = "%s-%s_%s_%d.gkyl";
    int sz = gkyl_calc_strlen(
      fmt, app->name, gkns->info.name, gkyl_distribution_moments_strs[gkns->info.diag_moments[m]],
      frame
    );
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(
      fileNm, sizeof fileNm, fmt, app->name, gkns->info.name,
      gkyl_distribution_moments_strs[gkns->info.diag_moments[m]], frame
    );

    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gkns->moms[m].marr_host, fileNm);
    gkyl_msgpack_data_release(mt);
    app->stat.neut_species_diag_io_tm += gkyl_time_diff_now_sec(wtm);
    app->stat.n_neut_diag_io += 1;
  }
}

void
gk_neut_species_calc_integrated_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm
)
{
  struct timespec wst = gkyl_wall_clock();

  gk_integ_moms_neut_calc_append(app, gkns, &gkns->integ_moms, gkns->f, tm);
  if (gkns->time_rate_diags) {
    gk_integ_moms_calc_rate(app, &gkns->fdot_integ_moms, gkns->fdot_mom_old, gkns->fdot_mom_new, tm);
  }

  app->stat.neut_species_diag_calc_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_neut_diag += 1;
}

void
gk_neut_species_write_integrated_mom_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gkns)
{
  struct timespec wst = gkyl_wall_clock();

  gk_integ_moms_neut_write(
    app, gkns, &gkns->integ_moms, "", "Volume integrated moments of neutral species."
  );
  if (gkns->time_rate_diags) {
    gk_integ_moms_neut_write(
      app, gkns, &gkns->fdot_integ_moms, "fdot_",
      "Volume integrated moments of neutral time rate of change; each component is per unit time."
    );
  }

  app->stat.neut_species_diag_io_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_neut_species_write_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  // Do nothing.
}

void
gk_neut_species_write_init_only(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  gk_neut_species_write_dynamic(app, gkns, tm, frame);
  gkns->write_func = gk_neut_species_write_static;
}

void
gk_neut_species_write_mom_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  // Do nothing.
}

void
gk_neut_species_write_mom_init_only(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
)
{
  gk_neut_species_write_mom_dynamic(app, gkns, tm, frame);
  gkns->write_mom_func = gk_neut_species_write_mom_static;
}

void
gk_neut_species_calc_integrated_mom_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm
)
{
  // Do nothing.
}

void
gk_neut_species_write_integrated_mom_static(gkyl_gyrokinetic_app *app, struct gk_species *gkns)
{
  // Do nothing.
}

void
gk_neut_species_n_iter_corr_enabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gkns, int sidx
)
{
  app->stat.num_corr[sidx] = gkns->lte.num_corr;
  app->stat.n_iter_corr[sidx] = gkns->lte.n_iter;
}

void
gk_neut_species_n_iter_corr_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gkns, int sidx
)
{
}

void
gk_neut_species_release_static(const gkyl_gyrokinetic_app *app, const struct gk_species *gkns)
{
  // Do nothing.
}
