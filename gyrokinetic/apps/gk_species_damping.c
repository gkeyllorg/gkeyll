#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_alloc.h>

static void
gk_species_damping_update_integrated_diags_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *rate_f, struct gkyl_array **step_moms_out
)
{
}

static void
gk_species_damping_update_integrated_diags_enabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *rate_f, struct gkyl_array **step_moms_out
)
{
  // The RHS buffer holds +rate*f; injection/removal diagnostics need -rate*f.
  gk_integ_moms_calc(app, gks, &damp->integ_moms, rate_f);
  gkyl_array_set(step_moms_out[damp->step_moms_idx], -1.0, damp->integ_moms.ops[0].marr);
}

// Recompute physical density from the current RK stage, including its Jacobian.
static void
gk_species_damping_update_rate(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *fin
)
{
  gk_species_moment_calc(app, &gks->m0, gks->local, app->local, fin);
  gkyl_gk_damping_rate_advance(
    damp->rate_op, &app->local, damp->input_rate, gks->m0.marr, app->gk_geom->geo_int.jacobgeo,
    damp->rate
  );
}

static void
gk_species_damping_rhs_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *fin, struct gkyl_array *f_buffer, struct gkyl_array *rhs,
  struct gkyl_array *cflrate
)
{
}

static void
gk_species_damping_rhs_user_input(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *fin, struct gkyl_array *f_buffer, struct gkyl_array *rhs,
  struct gkyl_array *cflrate
)
{
  gkyl_array_set(f_buffer, 1.0, fin);
  gkyl_array_scale_by_cell(f_buffer, damp->rate);
  gkyl_array_accumulate(rhs, -1.0, f_buffer);
  gkyl_array_accumulate(cflrate, 1.0, damp->rate);
}

static void
gk_species_damping_rhs_input_over_den(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *fin, struct gkyl_array *f_buffer, struct gkyl_array *rhs,
  struct gkyl_array *cflrate
)
{
  gk_species_damping_update_rate(app, gks, damp, fin);
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gks->basis, f_buffer, damp->rate, fin, &app->local, &gks->local
  );
  gkyl_array_accumulate_range(rhs, -1.0, f_buffer, &gks->local);
  gkyl_gk_damping_rate_cfl(damp->rate_op, &app->local, &gks->local, damp->rate, cflrate);
}

void
gk_species_damping_write_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
)
{
}

void
gk_species_damping_write_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
)
{
  struct timespec wst = gkyl_wall_clock();
  bool conf_rate = gks->damping.type == GKYL_GK_DAMPING_INPUT_OVER_DEN;
  if (conf_rate) {
    // Diagnostics describe the current distribution, including the initial frame.
    gk_species_damping_update_rate(app, gks, &gks->damping, gks->f);
  }
  // DG metadata for damping rate.
  struct gkyl_msgpack_map_elem mpe_drate[] = {
    {
      .key = "poly_order",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = conf_rate ? app->poly_order : 0,
    },
    {
      .key = "basis_type",
      .elem_type = GKYL_MP_STRING,
      .cval = conf_rate ? app->basis.id : "serendipity",
    },
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = conf_rate ? "modal" : "nodal"},
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "Rate of the damping term."},
    {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = tm},
    {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = frame},
  };

  int mpe_drate_len = sizeof(mpe_drate) / sizeof(mpe_drate[0]);
  // Package metadata.
  int io_meta_len[] = {gks->io_meta_basic_len, mpe_drate_len, app->gk_geom->io_meta_basic_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_basic, mpe_drate, app->gk_geom->io_meta_basic
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  // Write out the damping rate.
  const char *fmt = "%s-%s_damping_rate_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, frame);

  // Copy data from device to host before writing it out.
  if (app->use_gpu) {
    gkyl_array_copy(gks->damping.rate_host, gks->damping.rate);
  }

  if (conf_rate) {
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gks->damping.rate_host, fileNm);
  } else {
    gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, gks->damping.rate_host, fileNm);
  }
  app->stat.n_io += 1;

  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_species_damping_write_init_only(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
)
{
  gk_species_damping_write_enabled(app, gks, tm, frame);
  gks->damping.write_func = gk_species_damping_write_disabled;
}

static void
proj_on_basis_c2p_phase_func(const double *xcomp, double *xphys, void *ctx)
{
  struct gk_proj_on_basis_c2p_func_ctx *c2p_ctx = ctx;
  int cdim = c2p_ctx->cdim; // Assumes update range is a phase range.
  gkyl_velocity_map_eval_c2p(c2p_ctx->vel_map, &xcomp[cdim], &xphys[cdim]);
}

static void
gk_species_damping_eval_input(double t, const double *xn, double *out, void *ctx)
{
  const struct gkyl_gyrokinetic_damping *inp = ctx;
  inp->rate_profile(t, xn, out, inp->rate_profile_ctx);
  if (!gkyl_is_dfinite(out[0])) {
    gkyl_exit("Density-normalized damping requires a finite input particle rate.");
  }
}

void
gk_species_damping_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_damping *damp
)
{
  *damp = (struct gk_damping){};
  damp->type = gks->info.damping.type;
  damp->evolve = false; // Whether the rate is time dependent.

  bool conf_rate = damp->type == GKYL_GK_DAMPING_INPUT_OVER_DEN;
  int num_quad = gks->info.damping.num_quad ? gks->info.damping.num_quad :
                                              (conf_rate ? app->poly_order + 2 : 1);
  if (!conf_rate) {
    assert(num_quad == 1);
  }
  damp->write_func = gk_species_damping_write_disabled;
  damp->rhs_func = gk_species_damping_rhs_disabled;
  damp->update_integrated_diags_func = gk_species_damping_update_integrated_diags_disabled;

  if (damp->type) {
    if (!gks->info.damping.rate_profile) {
      gkyl_exit("Gyrokinetic damping requires a rate_profile callback.");
    }
    // A DG configuration rate for INPUT_OVER_DEN; a phase-cell scalar otherwise.
    damp->rate = mkarr(
      app->use_gpu, conf_rate ? app->basis.num_basis : 1,
      conf_rate ? app->local_ext.volume : gks->local_ext.volume
    );
    damp->rate_host = damp->rate;
    if (app->use_gpu) {
      damp->rate_host = mkarr(false, damp->rate->ncomp, damp->rate->size);
    }

    if (damp->type == GKYL_GK_DAMPING_USER_INPUT) {
      damp->rhs_func = gk_species_damping_rhs_user_input;
      struct gk_proj_on_basis_c2p_func_ctx proj_on_basis_c2p_ctx; // c2p function context.
      proj_on_basis_c2p_ctx.cdim = app->cdim;
      proj_on_basis_c2p_ctx.vdim = gks->local_vel.ndim;
      proj_on_basis_c2p_ctx.vel_map = gks->vel_map;
      gkyl_proj_on_basis *projup = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
        .grid = &gks->grid,
        .basis = &gks->basis,
        .num_quad = num_quad,
        .num_ret_vals = 1,
        .eval = gks->info.damping.rate_profile,
        .ctx = gks->info.damping.rate_profile_ctx,
        .c2p_func = proj_on_basis_c2p_phase_func,
        .c2p_func_ctx = &proj_on_basis_c2p_ctx,
      });
      gkyl_proj_on_basis_advance(projup, 0.0, &gks->local, damp->rate_host);
      gkyl_proj_on_basis_release(projup);
      gkyl_array_copy(damp->rate, damp->rate_host);

      if (num_quad == 1) {
        gkyl_array_scale_range(damp->rate, 1.0 / pow(sqrt(2.0), gks->grid.ndim), &gks->local);
      }
    }

    if (conf_rate) {
      damp->rate_op = gkyl_gk_damping_rate_new(
        &app->basis, num_quad, gks->info.damping.density_floor, app->use_gpu
      );
      damp->input_rate = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
      struct gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(
        &app->grid, &app->basis, num_quad, 1, gk_species_damping_eval_input, &gks->info.damping
      );
      gkyl_proj_on_basis_advance(proj, 0.0, &app->local, damp->rate_host);
      gkyl_array_copy(damp->input_rate, damp->rate_host);
      gkyl_proj_on_basis_release(proj);
      damp->evolve = true; // R is static, but R/max(n,n_floor) evolves with f.
      damp->rhs_func = gk_species_damping_rhs_input_over_den;
    }

    if (gks->info.damping.write_diagnostics) {
      enum gkyl_distribution_moments mom = GKYL_F_MOMENT_M0M1M2;
      gk_integ_moms_init(app, gks, &damp->integ_moms, 1, &mom);
      struct gkyl_array *marr = damp->integ_moms.ops[0].marr;
      gk_stepped_moms_add(&damp->step_moms, app->use_gpu, marr->ncomp, marr->size, &app->local);
      damp->update_integrated_diags_func = gk_species_damping_update_integrated_diags_enabled;
      damp->write_func = damp->evolve ? gk_species_damping_write_enabled :
                                        gk_species_damping_write_init_only;
    }
  }
}

void
gk_species_damping_advance(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *phi, const struct gkyl_array *fin, struct gkyl_array *f_buffer,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array **step_moms_out
)
{
  if (damp->type) {
    struct timespec wst = gkyl_wall_clock();
    damp->rhs_func(app, gks, damp, fin, f_buffer, rhs, cflrate);
    damp->update_integrated_diags_func(app, gks, damp, f_buffer, step_moms_out);

    app->stat.species_damp_tm += gkyl_time_diff_now_sec(wst);
  }
}

void
gk_species_damping_write(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  gks->damping.write_func(app, gks, tm, frame);
}

void
gk_species_damping_calc_integrated_diags(
  gkyl_gyrokinetic_app *app, struct gk_damping *damp, double tm
)
{
  if (damp->integ_moms.num > 0) {
    struct timespec wst = gkyl_wall_clock();
    gk_integ_moms_reduce_append(app, &damp->integ_moms, damp->step_moms.f, tm);
    app->stat.species_diag_calc_tm += gkyl_time_diff_now_sec(wst);
    app->stat.n_diag += 1;
  }
}

void
gk_species_damping_write_integrated_diags(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp
)
{
  if (damp->integ_moms.num > 0) {
    struct timespec wst = gkyl_wall_clock();
    gk_integ_moms_write(
      app, gks, &damp->integ_moms, "damping_",
      "Volume integrated moments of the damping source, averaged over the last time step."
    );
    app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  }
}

void
gk_species_damping_release(const struct gkyl_gyrokinetic_app *app, const struct gk_damping *damp)
{
  gk_stepped_moms_release(&damp->step_moms);
  if (damp->integ_moms.num > 0) {
    gk_integ_moms_release(app, &damp->integ_moms);
  }
  if (damp->type) {
    gkyl_array_release(damp->rate);
    if (app->use_gpu) {
      gkyl_array_release(damp->rate_host);
    }

    if (damp->type == GKYL_GK_DAMPING_INPUT_OVER_DEN) {
      gkyl_array_release(damp->input_rate);
      gkyl_gk_damping_rate_release(damp->rate_op);
    }
  }
}
