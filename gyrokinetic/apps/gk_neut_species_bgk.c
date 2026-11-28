#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_const.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>

void
gk_neut_species_bgk_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
)
{
  struct timespec wst = gkyl_wall_clock();

  // Compute Maxwellian moments (n, u_x, u_y, u_z, T/m).
  gk_neut_species_moment_calc(app, &gkns->lte.moms, gkns->local, app->local, fin);
  gkyl_dg_div_op_range(
    gkns->lte.moms.mem_geo, &app->basis, 0, gkns->lte.moms.marr, 0, gkns->lte.moms.marr, 0,
    app->gk_geom->geo_int.jacobgeo, &app->local
  );

  // Calculate nu_ss.
  bgk->self_nu_func_neut(app, gkns, bgk);

  app->stat.species_coll_mom_tm += gkyl_time_diff_now_sec(wst);
}

static void
gkbgk_self_nu_calc_constNu(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
)
{
  // Empty method.
}

// Consume prepared LTE moments before another module can overwrite their workspace.
void
gk_neut_species_bgk_cross_moms(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
)
{
  struct timespec wst = gkyl_wall_clock();

  // Compute the self-collisions Maxwellian.
  struct gk_lte *lte = &gkns->lte;
  gk_neut_species_lte_from_moms(app, gkns, lte, lte->moms.marr);

  // Multiply the Maxwellian by self-species collision frequency.
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gkns->basis, bgk->nu_fmax, bgk->self_nu, lte->f_lte, &app->local, &gkns->local
  );

  // Consume all partner moments before another RHS operator can overwrite them.
  for (int i = 0; i < bgk->num_cross_collisions; ++i) {
    gkyl_vlasov_cross_prim_moms_bgk_advance(
      bgk->cross_calc_neut, &app->local, bgk->delta_sr, bgk->betaGreenep1, gkns->info.mass,
      lte->moms.marr, bgk->other_m[i], bgk->other_prim_moms[i], bgk->cross_prim_moms
    );
    gk_neut_species_lte_from_moms(app, gkns, lte, bgk->cross_prim_moms);
    gkyl_dg_mul_conf_phase_op_range(
      &app->basis, &gkns->basis, lte->f_lte, bgk->cross_nu[i], lte->f_lte, &app->local, &gkns->local
    );
    gkyl_array_accumulate(bgk->nu_fmax, 1.0, lte->f_lte);
  }

  // Multiply the Maxwellian by the configuration-space Jacobian.
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gkns->basis, bgk->nu_fmax, app->gk_geom->geo_int.jacobgeo, bgk->nu_fmax,
    &app->local, &gkns->local
  );

  app->stat.species_coll_tm += gkyl_time_diff_now_sec(wst);
}

static void
gkbgk_rhs_enabled(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin, double dt, struct gkyl_array *rhs, struct gkyl_array *cflrate
)
{
  struct timespec wst = gkyl_wall_clock();

  // Apply BGK collisions.
  gkyl_bgk_collisions_advance(
    bgk->up_bgk, &app->local, &gkns->local, bgk->nu_sum, bgk->nu_fmax, fin, bgk->implicit_step, dt,
    rhs, cflrate
  );

  app->stat.species_coll_tm += gkyl_time_diff_now_sec(wst);
}

static void
gkbgk_write_mom_disabled(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  // Empty method.
}

static void
gkbgk_write_mom_enabled(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  struct timespec wtm = gkyl_wall_clock();
  // Package metadata.
  gkyl_msgpack_map_elem_set_double(gkns->io_meta_conf_len, gkns->io_meta_conf, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gkns->io_meta_conf_len, gkns->io_meta_conf, "frame", frame);
  struct gkyl_msgpack_map_elem desc[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Sum of collision frequencies for BGK collisions.",
    },
  };
  int io_meta_len[] = {gkns->io_meta_conf_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gkns->io_meta_conf, app->gk_geom->io_meta_basic, desc
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  // Write out nu_sum.
  const char *fmt = "%s-%s_nu_sum_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gkns->info.name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gkns->info.name, frame);

  // Copy data from device to host before writing it out.
  if (app->use_gpu) {
    gkyl_array_copy(gkns->bgk.nu_sum_host, gkns->bgk.nu_sum);
  }

  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gkns->bgk.nu_sum_host, fileNm);
  app->stat.n_diag_io += 2;

  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wtm);
}

// Apply the collision RHS using quantities prepared for this trial state.
static void
gk_neut_species_bgk_eval(
  gkyl_gyrokinetic_app *app, struct gk_rhs_operator *op,
  const struct gkyl_gyrokinetic_fdot_args *args, double dt, struct gkyl_array *cflrate
)
{
  int idx = op->species_idx;
  struct gk_neut_species *gkns = &app->neut_species[idx];
  struct gk_bgk_collisions *bgk = op->ctx;

  gkbgk_rhs_enabled(app, gkns, bgk, args->fin_neut[idx], dt, args->fout_neut[idx], cflrate);
}

void
gk_neut_species_bgk_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
)
{
  bgk->collision_id = gkns->info.collisions.collision_id;
  bgk->write_diagnostics = gkns->info.collisions.write_diagnostics;

  // Empty methods.
  bgk->write_mom_func_neut = gkbgk_write_mom_disabled;

  if (bgk->collision_id == GKYL_BGK_COLLISIONS) {
    bgk->implicit_step =
      (gkns->info.collisions.time_stepping_type == GKYL_TIME_STEPPING_TYPE_IMPLICIT);
    bgk->num_cross_collisions = gkns->info.collisions.num_cross_collisions;
    if (bgk->num_cross_collisions < 0 || bgk->num_cross_collisions > GKYL_MAX_SPECIES) {
      gkyl_exit("Invalid number of neutral BGK collision partners.");
    }

    // Allocate self-species collision frequency and sum of collision frequencies.
    bgk->self_nu = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    bgk->nu_sum = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

    double nu_frac = gkns->info.collisions.nu_frac ? gkns->info.collisions.nu_frac : 1.0;

    if (gkns->info.collisions.self_nu) {
      // Project user's self-species collision frequency.
      bgk->norm_nu_self = false;

      struct gkyl_array *self_nu_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
      gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(
        &app->grid, &app->basis, app->poly_order + 1, 1, gkns->info.collisions.self_nu,
        gkns->info.collisions.self_nu_ctx
      );
      gkyl_proj_on_basis_advance(proj, 0.0, &app->local, self_nu_ho);
      gkyl_proj_on_basis_release(proj);
      gkyl_array_copy(bgk->self_nu, self_nu_ho);
      gkyl_array_release(self_nu_ho);

      gkyl_array_scale(bgk->self_nu, nu_frac);
      gkyl_array_set(bgk->nu_sum, 1.0, bgk->self_nu);

      // Set pointers to functions chosen at runtime.
      bgk->self_nu_func_neut = gkbgk_self_nu_calc_constNu;
    } else {
      gkyl_exit("Neutral BGK collisions require a prescribed self_nu.");
    }

    // Host-side copy for I/O.
    if (bgk->write_diagnostics) {
      if (app->use_gpu) {
        bgk->nu_sum_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
      } else {
        bgk->nu_sum_host = bgk->nu_sum;
      }
    }

    // Collision frequency times Maxwellian.
    if (!gkns->is_fluid) {
      bgk->nu_fmax = mkarr(app->use_gpu, gkns->basis.num_basis, gkns->local_ext.volume);
    }

    // BGK updater.
    if (!gkns->is_fluid) {
      bgk->up_bgk = gkyl_bgk_collisions_new(&app->basis, &gkns->basis, app->use_gpu);
    }

    if (bgk->write_diagnostics) {
      bgk->write_mom_func_neut = gkbgk_write_mom_enabled;
    }
  }

  gk_rhs_operator_init(
    &bgk->rhs_op, bgk, gkns - app->neut_species, gkns->info.name, "gk_neut_species_bgk",
    bgk->collision_id == GKYL_BGK_COLLISIONS, gkns->info.collisions.time_stepping_type,
    GK_TIME_EXPLICIT_METHODS | GK_TIME_METHOD_BIT(GKYL_TIME_STEPPING_TYPE_IMPLICIT),
    gkns->is_fluid || gkns->info.collisions.not_in_dfdt ? NULL : gk_neut_species_bgk_eval
  );
}

void
gk_neut_species_bgk_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
)
{
  if (bgk->collision_id != GKYL_BGK_COLLISIONS || !bgk->num_cross_collisions) {
    return;
  }

  bgk->betaGreenep1 = 1.0;
  bgk->delta_sr = 2.0;
  for (int i = 0; i < bgk->num_cross_collisions; ++i) {
    struct gk_neut_species *other =
      gk_find_neut_species(app, gkns->info.collisions.collide_with[i]);
    if (!other || other == gkns || other->info.collisions.collision_id != GKYL_BGK_COLLISIONS ||
        (!other->is_fluid && !gkns->is_fluid && other->info.vdim != gkns->info.vdim)) {
      gkyl_exit(
        "Neutral BGK cross collisions require distinct neutral BGK partners with matching velocity dimensions."
      );
    }
    if (other->info.collisions.time_stepping_type != gkns->info.collisions.time_stepping_type) {
      gkyl_exit("Neutral BGK cross collisions require matching time-stepping methods.");
    }
    for (int k = 0; k < i; ++k) {
      if (bgk->collide_with_neut[k] == other) {
        gkyl_exit("Duplicate neutral BGK collision partner.");
      }
    }
    int reciprocal_idx = -1;
    for (int k = 0; k < other->bgk.num_cross_collisions; ++k) {
      if (strcmp(gkns->info.name, other->info.collisions.collide_with[k]) == 0) {
        reciprocal_idx = k;
        break;
      }
    }
    if (reciprocal_idx < 0) {
      gkyl_exit("Neutral BGK cross collisions require reciprocal collide_with lists.");
    }
    if (!gkns->info.collisions.cross_nu[i] || !other->info.collisions.cross_nu[reciprocal_idx]) {
      gkyl_exit("Neutral BGK cross collisions require prescribed cross_nu for both partners.");
    }
    bgk->collide_with_neut[i] = other;
    bgk->collide_with_idx[i] = other - app->neut_species;
    bgk->other_m[i] = other->info.mass;
    bgk->other_prim_moms[i] = other->lte.moms.marr;
  }

  // Neutral frequencies are prescribed; no Coulomb-log or reference temperatures are needed.
  double nu_frac = gkns->info.collisions.nu_frac ? gkns->info.collisions.nu_frac : 1.0;
  struct gkyl_array *cross_nu_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  for (int i = 0; i < bgk->num_cross_collisions; ++i) {
    bgk->cross_nu[i] = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(
      &app->grid, &app->basis, app->poly_order + 1, 1, gkns->info.collisions.cross_nu[i],
      gkns->info.collisions.cross_nu_ctx
    );
    gkyl_proj_on_basis_advance(proj, 0.0, &app->local, cross_nu_ho);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_copy(bgk->cross_nu[i], cross_nu_ho);
    gkyl_array_scale(bgk->cross_nu[i], nu_frac);
    gkyl_array_accumulate(bgk->nu_sum, 1.0, bgk->cross_nu[i]);
  }
  gkyl_array_release(cross_nu_ho);

  // Fluid partners supply moments but do not build or advance a distribution.
  if (!gkns->is_fluid) {
    bgk->cross_prim_moms =
      mkarr(app->use_gpu, (gkns->info.vdim + 2) * app->basis.num_basis, app->local_ext.volume);
    bgk->cross_calc_neut =
      gkyl_vlasov_cross_prim_moms_bgk_new(&gkns->basis, &app->basis, app->use_gpu);
  }
}

void
gk_neut_species_bgk_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
)
{
  gkns->bgk.write_mom_func_neut(app, gkns, tm, frame);
}

void
gk_neut_species_bgk_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_bgk_collisions *bgk
)
{
  if (bgk->collision_id == GKYL_BGK_COLLISIONS) {
    if (bgk->cross_calc_neut) {
      gkyl_vlasov_cross_prim_moms_bgk_release(bgk->cross_calc_neut);
      gkyl_array_release(bgk->cross_prim_moms);
    }
    for (int i = 0; i < bgk->num_cross_collisions; ++i) {
      gkyl_array_release(bgk->cross_nu[i]);
    }
    if (bgk->nu_fmax) {
      gkyl_array_release(bgk->nu_fmax);
    }
    if (bgk->up_bgk) {
      gkyl_bgk_collisions_release(bgk->up_bgk);
    }

    if (bgk->write_diagnostics) {
      if (app->use_gpu) {
        gkyl_array_release(bgk->nu_sum_host);
      }
    }

    gkyl_array_release(bgk->nu_sum);
    gkyl_array_release(bgk->self_nu);
  }
}
