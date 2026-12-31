#include <gkyl_gk_neut_species_priv.h>

static void
gk_neut_species_calc_integ_mom_dt_disabled(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **mom_dt
)
{
  // No time-rate diagnostics for this species.
}

static void
gk_neut_species_calc_integ_mom_dt_enabled(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin, double dt,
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
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
)
{
  gkns->calc_integ_mom_dt_func(app, gkns, fin, dt, fdot_integ_mom);
}

void
gk_neut_species_init_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns)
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
  const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns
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
gk_neut_species_init(
  struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns
)
{
  gkns->time_rate_diags = false;
  gkns->integ_moms = (struct gk_integ_moms){};
  gkns->fdot_integ_moms = (struct gk_integ_moms){};
  gkns->fdot_mom_old = gkns->fdot_mom_new = 0;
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
gk_neut_species_apply_ic(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double t0)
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
gk_neut_species_apply_ic_cross(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns_self, double t0
)
{
  // Store initial density in scaling operator.
  gk_neut_species_scaling_apply_ic_cross(app, gkns_self, &gkns_self->sca);
  // Impose a prescribed fluid-neutral temperature (needs the ion state).
  if (gkns_self->is_fluid) {
    gk_neut_species_fluid_apply_temp_model(app, gkns_self, gkns_self->f);
  }
}

double
gk_neut_species_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
)
{
  // Compute the RHS for species update, returning maximum stable time-step.
  return gkns->rhs_func(app, gkns, fin, rhs, bflux_moms);
}

double
gk_neut_species_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
)
{
  // Compute the implicit RHS for species update, returning maximum stable time-step.
  return gkns->rhs_implicit_func(app, gkns, fin, rhs, bflux_moms, dt);
}

void
gk_neut_species_step_f(
  struct gk_neut_species *gkns, struct gkyl_array *out, double a, const struct gkyl_array *inp
)
{
  // Accummulate function for forward euler method.
  gkns->step_f_func(out, a, inp);
}

void
gk_neut_species_combine(
  struct gk_neut_species *gkns, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  // Combine function for rk3 updates.
  gkns->combine_func(out, c1, arr1, c2, arr2, rng);
}

void
gk_neut_species_copy_range(
  struct gk_neut_species *gkns, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  // Copy function for rk3 updates.
  gkns->copy_func(out, inp, range);
}

void
gk_neut_species_apply_bc(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gkyl_array *f
)
{
  gkns->bc_func(app, gkns, f);
}

void
gk_neut_species_write(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame)
{
  gkns->write_func(app, gkns, tm, frame);
}

void
gk_neut_species_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  gkns->write_mom_func(app, gkns, tm, frame);
}

void
gk_neut_species_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
)
{
  gkns->calc_integrated_mom_func(app, gkns, tm);
}

void
gk_neut_species_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns)
{
  gkns->write_integrated_mom_func(app, gkns);
}

void
gk_neut_species_n_iter_corr(gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, int sidx)
{
  gkns->report_n_iter_corr_func(app, gkns, sidx);
}

void
gk_neut_species_release(const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns)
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
gk_neut_species_rhs_static(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
)
{
  double omega_cfl = 1 / DBL_MAX;
  return app->cfl / omega_cfl;
}

double
gk_neut_species_rhs_implicit_static(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
)
{
  double omega_cfl = 1 / DBL_MAX;
  return app->cfl / omega_cfl;
}

void
gk_neut_species_apply_bc_static(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gkyl_array *f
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
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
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
    {.key = "dt_suggested", .elem_type = GKYL_MP_DOUBLE, .dval = app->dt_suggested_last},
  };
  int desc_f_len = sizeof(desc_f) / sizeof(desc_f[0]);
  int io_meta_len[] = {gkns->io_meta_phase_len, app->gk_geom->io_meta_basic_len, desc_f_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gkns->io_meta_phase, app->gk_geom->io_meta_basic, desc_f
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, gkns->info.name, frame);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, gkns->info.name, frame);

  // Copy data from device to host before writing it out.
  if (app->use_gpu) {
    gkyl_array_copy(gkns->f_host, gkns->f);
  }

  struct timespec wtm = gkyl_wall_clock();
  gkyl_comm_array_write(gkns->comm, &gkns->grid, &gkns->local, mt, gkns->f_host, fileNm);

  if (gkns->is_fluid && gkns->has_diffusion && gkns->info.diffusion.write_diagnostics) {
    // The array writer is host-only. Keep the diagnostic mirrors current
    // before passing them to gkyl_comm_array_write.
    if (app->use_gpu) {
      gkyl_array_copy(gkns->diffusion_coeff_host, gkns->diffusion_coeff);
      gkyl_array_copy(gkns->diffusion_cflrate_host, gkns->diffusion_cflrate);
      if (gkns->ionization_cflrate) {
        gkyl_array_copy(gkns->ionization_cflrate_host, gkns->ionization_cflrate);
      }
    }
    gkyl_msgpack_map_elem_set_double(gkns->io_meta_conf_len, gkns->io_meta_conf, "time", tm);
    gkyl_msgpack_map_elem_set_uint(gkns->io_meta_conf_len, gkns->io_meta_conf, "frame", frame);
    struct gkyl_msgpack_map_elem desc_diag[] = {
      {
        .key = "implicit_iterations",
        .elem_type = GKYL_MP_UNSIGNED_INT,
        .uval = gkns->implicit_diffusion ? gkns->diffusion_implicit_last_iter : 0,
      },
      {
        .key = "implicit_relative_residual",
        .elem_type = GKYL_MP_DOUBLE,
        .dval = gkns->implicit_diffusion ? gkns->diffusion_implicit_last_residual : 0.0,
      },
    };
    int diag_meta_len[] = {
      gkns->io_meta_conf_len, sizeof(desc_diag) / sizeof(desc_diag[0]),
      app->gk_geom->io_meta_basic_len
    };
    const struct gkyl_msgpack_map_elem *diag_meta[] = {
      gkns->io_meta_conf, desc_diag, app->gk_geom->io_meta_basic
    };
    struct gkyl_msgpack_data *dmt = gkyl_msgpack_create_union(3, diag_meta_len, diag_meta);

    const char *dfmt = "%s-%s_%s_%d.gkyl";
    const char *dname = "diffusion_coeff";
    int dsz = gkyl_calc_strlen(dfmt, app->name, gkns->info.name, dname, frame);
    char dfile[dsz + 1];
    snprintf(dfile, sizeof dfile, dfmt, app->name, gkns->info.name, dname, frame);
    gkyl_comm_array_write(
      gkns->comm, &gkns->grid, &gkns->local, dmt, gkns->diffusion_coeff_host, dfile
    );

    struct gkyl_msgpack_map_elem *io_meta_cfl =
      gkyl_msgpack_map_elem_clone(gkns->io_meta_conf_len, gkns->io_meta_conf);
    gkyl_msgpack_map_elem_set_uint(gkns->io_meta_conf_len, io_meta_cfl, "poly_order", 0);
    int cfl_meta_len[] = {gkns->io_meta_conf_len, app->gk_geom->io_meta_basic_len};
    const struct gkyl_msgpack_map_elem *cfl_meta[] = {io_meta_cfl, app->gk_geom->io_meta_basic};
    struct gkyl_msgpack_data *cmt = gkyl_msgpack_create_union(2, cfl_meta_len, cfl_meta);
    gkyl_msgpack_map_elem_release(gkns->io_meta_conf_len, io_meta_cfl);

    dname = "diffusion_cflrate";
    dsz = gkyl_calc_strlen(dfmt, app->name, gkns->info.name, dname, frame);
    char dcflfile[dsz + 1];
    snprintf(dcflfile, sizeof dcflfile, dfmt, app->name, gkns->info.name, dname, frame);
    gkyl_comm_array_write(
      gkns->comm, &gkns->grid, &gkns->local, cmt, gkns->diffusion_cflrate_host, dcflfile
    );

    if (gkns->ionization_cflrate) {
      dname = "ionization_cflrate";
      dsz = gkyl_calc_strlen(dfmt, app->name, gkns->info.name, dname, frame);
      char izcflfile[dsz + 1];
      snprintf(izcflfile, sizeof izcflfile, dfmt, app->name, gkns->info.name, dname, frame);
      gkyl_comm_array_write(
        gkns->comm, &gkns->grid, &gkns->local, cmt, gkns->ionization_cflrate_host, izcflfile
      );
    }
    gkyl_msgpack_data_release(cmt);
    gkyl_msgpack_data_release(dmt);
  }
  app->stat.neut_species_io_tm += gkyl_time_diff_now_sec(wtm);
  app->stat.n_neut_io += 1;

  gkyl_msgpack_data_release(mt);
}

void
gk_neut_species_write_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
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

    const char *fmt = "%s%s_%s_%d.gkyl";
    int sz = gkyl_calc_strlen(
      fmt, app->io_prefix, gkns->info.name,
      gkyl_distribution_moments_strs[gkns->info.diag_moments[m]], frame
    );
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(
      fileNm, sizeof fileNm, fmt, app->io_prefix, gkns->info.name,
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
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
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
gk_neut_species_write_integrated_mom_dynamic(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns)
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
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  // Do nothing.
}

void
gk_neut_species_write_init_only(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  gk_neut_species_write_dynamic(app, gkns, tm, frame);
  gkns->write_func = gk_neut_species_write_static;
}

void
gk_neut_species_write_mom_static(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  // Do nothing.
}

void
gk_neut_species_write_mom_init_only(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  gk_neut_species_write_mom_dynamic(app, gkns, tm, frame);
  gkns->write_mom_func = gk_neut_species_write_mom_static;
}

void
gk_neut_species_calc_integrated_mom_static(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
)
{
  // Do nothing.
}

void
gk_neut_species_write_integrated_mom_static(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns)
{
  // Do nothing.
}

void
gk_neut_species_n_iter_corr_enabled(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, int sidx
)
{
  app->stat.neut_num_corr[sidx] = gkns->lte.num_corr;
  app->stat.neut_n_iter_corr[sidx] = gkns->lte.n_iter;
}

void
gk_neut_species_n_iter_corr_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, int sidx
)
{
}

void
gk_neut_species_release_static(const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns)
{
  // Do nothing.
}
