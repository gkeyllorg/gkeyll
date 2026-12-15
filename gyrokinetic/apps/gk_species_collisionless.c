#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>

static void
eval_on_nodes_c2p_position_func(const double *xcomp, double *xphys, void *ctx)
{
  struct gkyl_position_map *gpm = ctx;
  gkyl_position_map_eval_mc2nu(gpm, xcomp, xphys);
}

static void
gk_species_collisionless_flux_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Do nothing.
}

static void
gk_species_collisionless_flux_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Compute the surface expansion of the phase space flux
  // Note: Each cell stores the *lower* surface expansions of the
  // phase space flux, so local_ext range needed to index the output
  // values of flux_surf even though we only loop over local ranges
  // to avoid evaluating quantities such as geometry in ghost cells
  // where they are not defined.
  gkyl_gk_collisionless_flux_surf(
    gkcls->surf_flux_op, &app->local, &species->local, &app->local_ext, &species->local_ext,
    species->hamil_phi, species->hamil_num_mu, species->gyro_apar, species->gyro_apardot, fin,
    gkcls->flux_surf, species->cflrate
  );
}

static void
gk_species_collisionless_flux_em_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Compute the surface expansion of the phase space flux for ES + Apar contributions.
  gkyl_gk_collisionless_flux_surf(
    gkcls->surf_flux_em_complete_op, &app->local, &species->local, &app->local_ext,
    &species->local_ext, species->hamil_phi, species->hamil_num_mu, species->gyro_apar,
    species->gyro_apardot, fin, gkcls->flux_surf, species->cflrate
  );
}

static void
gk_species_collisionless_flux_deltaf(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Compute the surface expansion of the phase space flux of the perturbation
  // fin, including that of the background due to the perturbed fields.
  gkyl_gk_collisionless_flux_surf_deltaf(
    gkcls->surf_flux_op, &app->local, &species->local, &app->local_ext, &species->local_ext,
    species->hamil_phi, species->hamil_num_mu, species->gyro_apar, species->gyro_apardot, gkcls->f0,
    fin, gkcls->flux_surf, species->cflrate
  );
}

static void
gk_species_collisionless_flux_em_deltaf(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Same as gk_species_collisionless_flux_em_enabled, for a perturbation.
  gkyl_gk_collisionless_flux_surf_deltaf(
    gkcls->surf_flux_em_complete_op, &app->local, &species->local, &app->local_ext,
    &species->local_ext, species->hamil_phi, species->hamil_num_mu, species->gyro_apar,
    species->gyro_apardot, gkcls->f0, fin, gkcls->flux_surf, species->cflrate
  );
}

static void
gk_species_collisionless_total_dens_evolved(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Density of the distribution being evolved.
  gk_species_moment_calc(app, &species->m0, species->local, app->local, fin);
}

static void
gk_species_collisionless_total_dens_deltaf_linear(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Density of the static background (computed at initialization).
  gkyl_array_set_range(species->m0.marr, 1.0, gkcls->f0_m0, &app->local);
}

static void
gk_species_collisionless_total_dens_deltaf_nonlinear(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Density of the static background plus that of the perturbation.
  gk_species_moment_calc(app, &species->m0, species->local, app->local, fin);
  gkyl_array_accumulate_range(species->m0.marr, 1.0, gkcls->f0_m0, &app->local);
}

static void
gk_species_collisionless_total_dens_gyroavg_evolved(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Gyroaveraged density of the distribution being evolved.
  gk_species_moment_calc(app, &species->m0, species->local, app->local, fin);
  gk_species_flr_gyroaverage_mom(
    app, species, &species->flr, &species->m0, fin, species->m0_gyroavg
  );
}

static void
gk_species_collisionless_total_dens_gyroavg_deltaf_linear(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Density of the static background (computed at initialization). It is not gyroaveraged:
  // the gyroaveraged minus gyrocenter density of a background is not a physical FLR effect
  // (models that gyroaverage the density of a full distribution remove that of its initial
  // condition).
  gkyl_array_set_range(species->m0_gyroavg, 1.0, gkcls->f0_m0, &app->local);
}

static void
gk_species_collisionless_total_dens_gyroavg_deltaf_nonlinear(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  // Density of the static background (see the linear case) plus the gyroaveraged density
  // of the perturbation.
  gk_species_collisionless_total_dens_gyroavg_evolved(app, species, gkcls, fin);
  gkyl_array_accumulate_range(species->m0_gyroavg, 1.0, gkcls->f0_m0, &app->local);
}

static void
gk_species_collisionless_subtract_background_disabled(
  const struct gk_collisionless *gkcls, struct gkyl_array *fin, const struct gkyl_range *phase_rng
)
{
  // Do nothing.
}

static void
gk_species_collisionless_subtract_background_enabled(
  const struct gk_collisionless *gkcls, struct gkyl_array *fin, const struct gkyl_range *phase_rng
)
{
  gkyl_array_accumulate_range(fin, -1.0, gkcls->f0, phase_rng);
}

static void
gk_species_collisionless_rhs_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
}

static void
gk_species_collisionless_rhs_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  gkcls->flux_func(app, species, gkcls, fin);

  species->bc_ts_flux_func(app, species, fin, rhs);

  gkyl_dg_updater_gyrokinetic_advance(gkcls->slvr, &species->local, fin, species->cflrate, rhs);

  gkcls->fdot_scaling(app, species, gkcls, rhs, species->cflrate, &species->local);

  app->stat.species_collisionless_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_species_collisionless_rhs_em_complete_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  gkcls->flux_func_em_complete(app, species, gkcls, fin);

  gkyl_dg_updater_gyrokinetic_advance(
    gkcls->slvr_em_complete, &species->local, fin, species->cflrate, rhs
  );

  // AH Note: I'm not sure we need this here.
  gkcls->fdot_scaling(app, species, gkcls, rhs, species->cflrate, &species->local);

  app->stat.species_collisionless_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_species_collisionless_passive_flux(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  gkyl_gk_collisionless_passive_flux_surf(
    gkcls->passive_surf_flux_op, &app->local, &species->local, &app->local_ext, &species->local_ext,
    fin, gkcls->flux_surf, species->cflrate
  );
}

static void
gk_species_collisionless_passive_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  gkcls->flux_func(app, species, gkcls, fin);

  species->bc_ts_flux_func(app, species, fin, rhs);

  gkyl_dg_updater_gyrokinetic_passive_advance(
    gkcls->passive_slvr, &species->local, fin, species->cflrate, rhs
  );

  gkcls->fdot_scaling(app, species, gkcls, rhs, species->cflrate, &species->local);

  app->stat.species_collisionless_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_species_collisionless_fdot_scaling_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_range *rng
)
{
  // Do nothing.
}

static void
gk_species_collisionless_fdot_scaling_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_range *rng
)
{
  gkyl_array_scale_range(rhs, gkcls->scale_fac, rng);
  gkyl_array_scale_range(cflrate, gkcls->scale_fac, rng);
}

static void
gk_species_collisionless_write_diags_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls, double tm,
  int frame
)
{
  // Do nothing.
}

static void
gk_species_collisionless_write_diags_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls, double tm,
  int frame
)
{
  struct timespec wst = gkyl_wall_clock();

  // Package metadata.
  gkyl_msgpack_map_elem_set_double(gks->io_meta_phase_len, gks->io_meta_phase, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_phase_len, gks->io_meta_phase, "frame", frame);
  struct gkyl_msgpack_map_elem desc[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Collisionless flux at cell surface.",
    },
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
  };
  int io_meta_len[] = {gks->io_meta_phase_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_phase, app->gk_geom->io_meta_basic, desc
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  // Write gkcls->flux_surf
  const char *fmt = "%s-%s_collisionless_surf_flux_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, frame);
  gkyl_array_copy(gkcls->flux_surf_ho, gkcls->flux_surf);
  gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, gkcls->flux_surf_ho, fileNm);

  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_io += 1;
}

static void
gk_species_collisionless_init_passive(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const bool *is_zero_flux, const enum gkyl_gyrokinetic_bc_type *bctype_conf,
  const struct gkyl_basis *surf_basis
)
{
  int cdim = app->cdim;

  gkcls->flux_surf = mkarr(app->use_gpu, cdim * surf_basis->num_basis, gks->local_ext.volume);

  gkcls->passive_speeds = mkarr(app->use_gpu, cdim * app->basis.num_basis, app->local_ext.volume);
  gkcls->passive_speeds_ho =
    app->use_gpu ? mkarr(false, gkcls->passive_speeds->ncomp, gkcls->passive_speeds->size) :
                   gkyl_array_acquire(gkcls->passive_speeds);

  struct gkyl_eval_on_nodes *speeds_proj = gkyl_eval_on_nodes_inew(&(struct gkyl_eval_on_nodes_inp){
    .grid = &app->grid,
    .basis = &app->basis,
    .num_ret_vals = cdim,
    .eval = gks->info.collisionless.passive_speeds,
    .ctx = gks->info.collisionless.passive_speeds_ctx,
    .c2p_func = eval_on_nodes_c2p_position_func,
    .c2p_func_ctx = app->position_map,
  });
  gkyl_eval_on_nodes_advance(speeds_proj, 0.0, &app->local, gkcls->passive_speeds_ho);
  gkyl_eval_on_nodes_release(speeds_proj);
  gkyl_array_copy(gkcls->passive_speeds, gkcls->passive_speeds_ho);

  // Sync speeds.
  int num_periodic_dir = app->num_periodic_dir;
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, num_periodic_dir, app->periodic_dirs,
    gkcls->passive_speeds
  );
  gkyl_comm_array_sync(app->comm, &app->local, &app->local_ext, gkcls->passive_speeds);

  gkcls->passive_surf_flux_op = gkyl_gk_collisionless_passive_flux_new(
    &gks->grid, &app->basis, &gks->basis, gkcls->passive_speeds, gks->info.charge, gks->info.mass,
    app->gk_geom, app->dg_geom, app->gk_dg_geom, gks->vel_map, bctype_conf, app->use_gpu
  );

  struct gkyl_dg_gyrokinetic_passive_auxfields passive_aux = {
    .flux_surf = gkcls->flux_surf,
    .speeds = gkcls->passive_speeds,
  };
  gkcls->passive_slvr = gkyl_dg_updater_gyrokinetic_passive_new(
    &gks->grid, &app->basis, &gks->basis, &app->local, &gks->local, is_zero_flux, gks->info.charge,
    gks->info.mass, app->gk_geom, gks->vel_map, &passive_aux, app->use_gpu
  );

  if (gkcls->write_diagnostics) {
    gkyl_msgpack_map_elem_set_double(gks->io_meta_conf_len, gks->io_meta_conf, "time", 0.0);
    gkyl_msgpack_map_elem_set_uint(gks->io_meta_conf_len, gks->io_meta_conf, "frame", 0);
    struct gkyl_msgpack_map_elem desc[] = {
      {
        .key = "Description",
        .elem_type = GKYL_MP_STRING,
        .cval = "Conf-space passive advection speeds.",
      },
    };
    int io_meta_len[] = {gks->io_meta_conf_len, app->gk_geom->io_meta_basic_len, 1};
    const struct gkyl_msgpack_map_elem *io_meta[] = {
      gks->io_meta_conf, app->gk_geom->io_meta_basic, desc
    };
    struct gkyl_msgpack_data *mt =
      gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

    const char *fmt = "%s-%s_passive_speeds_%d.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, 0);
    char fileNm[sz + 1];
    snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, 0);
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gkcls->passive_speeds_ho, fileNm);

    gkyl_msgpack_data_release(mt);
  }

  gkcls->flux_func = gk_species_collisionless_passive_flux;
  gkcls->rhs_func = gk_species_collisionless_passive_rhs;
}

static void
gk_species_collisionless_init_deltaf(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls
)
{
  // Set up the evolution of the perturbation around a static background (delta-f).

  // Options that are not available (yet) when evolving a perturbation, either because
  // they are nonlinear in the distribution, they assume it is positive, or they would
  // need the background too.
  const struct gkyl_gyrokinetic_species *info = &gks->info;
  if (app->field->gkfield_id != GKYL_GK_FIELD_ES && app->field->gkfield_id != GKYL_GK_FIELD_EM) {
    gkyl_exit("Delta-f species are only available with the electrostatic and electromagnetic field "
              "solvers.");
  }
  if (gkcls->no_by) {
    gkyl_exit("Delta-f species are not available without toroidal field (no_by).");
  }
  if (app->gk_geom->has_LCFS) {
    gkyl_exit("Delta-f species are not available in domains with an LCFS.");
  }
  if (info->is_static || info->scaling.type || info->init_from_file.type != GKYL_IC_IMPORT_NONE) {
    gkyl_exit("Delta-f species cannot be static, scaled or initialized from file.");
  }
  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].info.scale_with_polarization) {
      // It scales a distribution with densities that here are those of perturbations.
      gkyl_exit("Delta-f species do not support scale_with_polarization (of any species).");
    }
  }
  if (info->positivity.type != GKYL_GK_POSITIVITY_NONE || info->collisions.collision_id ||
      info->source.source_id || info->radiation.radiation_id || info->react.num_react > 0 ||
      info->react_neut.num_react > 0) {
    gkyl_exit(
      "Delta-f species do not support positivity, collisions, sources, radiation or reactions."
    );
  }
  if (info->source_bgk.source_bgk_id != GKYL_NO_SOURCE_BGK &&
      info->source_bgk.source_bgk_id != GKYL_SOURCE_BGK_STATIC) {
    // The other BGK sources use Maxwellian moments of the distribution evolved.
    gkyl_exit("Delta-f species only support the static BGK source.");
  }
  for (int k = 0; k < info->time_rate_multiplier.num_multipliers; ++k) {
    enum gkyl_gyrokinetic_fdot_multiplier_type mult_type =
      info->time_rate_multiplier.multiplier[k].type;
    if (mult_type == GKYL_GK_FDOT_MULTIPLIER_MASK_F_THRESHOLD ||
        mult_type == GKYL_GK_FDOT_MULTIPLIER_MASK_F_FRAC_LOCAL ||
        mult_type == GKYL_GK_FDOT_MULTIPLIER_MASK_F_FRAC_GLOBAL) {
      gkyl_exit("Delta-f species do not support df/dt multipliers that mask on the distribution.");
    }
  }
  int num_bal[] = {info->num_balance_diags, app->gkbal.num_diags};
  const enum gkyl_gyrokinetic_balance_diag *bal[] = {info->balance_diags, app->gkbal.diag_types};
  for (int k = 0; k < 2; ++k) {
    for (int d = 0; d < num_bal[k]; ++d) {
      if (bal[k][d] == GKYL_GK_BALANCE_ENERGY) {
        // The energy of the perturbation alone is not the conserved quantity.
        gkyl_exit("Delta-f species do not support the energy balance diagnostic.");
      }
    }
  }
  const struct gkyl_gyrokinetic_projection *bg_inp = &info->collisionless.background;
  if ((bg_inp->proj_id == GKYL_PROJ_FUNC && bg_inp->func == NULL) ||
      bg_inp->proj_id == GKYL_PROJ_MAXWELLIAN_GAUSSIAN) {
    gkyl_exit("Delta-f species need a background projection (other than Maxwellian-Gaussian) in "
              "collisionless.background.");
  }
  for (int d = 0; d < app->cdim; ++d) {
    enum gkyl_gyrokinetic_bc_type bc_types[] = {gks->lower_bc[d].type, gks->upper_bc[d].type};
    for (int e = 0; e < 2; ++e) {
      // Copy, absorb and reflect BCs would act on the perturbation only, while the ghost
      // cells of the background hold its boundary value.
      if (!(bc_types[e] == GKYL_BC_GK_SPECIES_PERIODIC ||
            bc_types[e] == GKYL_BC_GK_SPECIES_TWISTSHIFT ||
            bc_types[e] == GKYL_BC_GK_SPECIES_FIXED_FUNC ||
            bc_types[e] == GKYL_BC_GK_SPECIES_ZERO_FLUX)) {
        gkyl_exit(
          "Delta-f species need periodic, twist-shift, fixed-function or zero-flux BCs in every "
          "direction."
        );
      }
    }
  }
  const struct gkyl_phase_diagnostics_inp *bflux_diag = &info->boundary_flux_diagnostics;
  int num_moms[] = {
    info->num_diag_moments, info->num_integrated_diag_moments, bflux_diag->num_diag_moments,
    bflux_diag->num_integrated_diag_moments
  };
  const enum gkyl_distribution_moments *moms[] = {
    info->diag_moments, info->integrated_diag_moments, bflux_diag->diag_moments,
    bflux_diag->integrated_diag_moments
  };
  for (int k = 0; k < 4; ++k) {
    for (int m = 0; m < num_moms[k]; ++m) {
      if (moms[k][m] == GKYL_F_MOMENT_MAXWELLIAN || moms[k][m] == GKYL_F_MOMENT_BIMAXWELLIAN ||
          moms[k][m] == GKYL_F_MOMENT_LTE) {
        // These divide by the density, which here is that of the perturbation.
        gkyl_exit("Delta-f species only support diagnostic moments that are linear in f.");
      }
    }
  }

  // Project the background distribution (times the Jacobians).
  gkcls->f0 = mkarr(app->use_gpu, gks->basis.num_basis, gks->local_ext.volume);
  gkyl_array_clear(gkcls->f0, 0.0);
  struct gk_proj proj_bg;
  gk_species_projection_init(app, gks, info->collisionless.background, &proj_bg);
  gk_species_projection_calc(app, gks, &proj_bg, gkcls->f0, 0.0);
  gk_species_projection_release(app, &proj_bg);

  // Write the background out (once), needed to reconstruct the full distribution.
  gkyl_msgpack_map_elem_set_double(gks->io_meta_phase_len, gks->io_meta_phase, "time", 0.0);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_phase_len, gks->io_meta_phase, "frame", 0);
  struct gkyl_msgpack_map_elem desc[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Static background distribution of a delta-f species.",
    },
  };
  int io_meta_len[] = {gks->io_meta_phase_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_phase, app->gk_geom->io_meta_basic, desc
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_background_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, 0);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, 0);
  struct gkyl_array *f0_ho = app->use_gpu ? mkarr(false, gkcls->f0->ncomp, gkcls->f0->size) :
                                            gkyl_array_acquire(gkcls->f0);
  gkyl_array_copy(f0_ho, gkcls->f0);
  gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, f0_ho, fileNm);
  gkyl_array_release(f0_ho);
  gkyl_msgpack_data_release(mt);
  app->stat.n_io += 1;

  // Without the charge of the background in the field equation, the FLR model has no
  // density offset to remove, and it weights averages over mu with the background.
  gk_species_flr_use_background(app, gks, &gks->flr, gkcls->f0);

  // Density of the background: it sets the omega_H time step limit, weights dApar/dt in
  // Ohm's law and its integral normalizes the particle balance.
  gkcls->f0_m0 = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gk_species_moment_calc(app, &gks->m0, gks->local, app->local, gkcls->f0);
  gkyl_array_copy(gkcls->f0_m0, gks->m0.marr);

  double *m0_int = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  double *m0_int_global = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  struct gkyl_array_integrate *int_op = gkyl_array_integrate_new(
    &app->grid, &app->basis, 1, GKYL_ARRAY_INTEGRATE_OP_NONE, app->use_gpu
  );
  gkyl_array_integrate_advance(int_op, gkcls->f0_m0, 1.0, NULL, &app->local, NULL, m0_int);
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, m0_int, m0_int_global);
  if (app->use_gpu) {
    gkyl_cu_memcpy(&gkcls->f0_int_m0, m0_int_global, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    gkcls->f0_int_m0 = m0_int_global[0];
  }
  gkyl_array_integrate_release(int_op);
  gkyl_free_hodev(app->use_gpu, m0_int);
  gkyl_free_hodev(app->use_gpu, m0_int_global);

  gkcls->subtract_background_func = gk_species_collisionless_subtract_background_enabled;
  if (gkcls->deltaf_id == GKYL_GK_DELTAF_NONLINEAR) {
    gkcls->total_dens_func = gk_species_collisionless_total_dens_deltaf_nonlinear;
    gkcls->total_dens_gyroavg_func = gk_species_collisionless_total_dens_gyroavg_deltaf_nonlinear;
  } else {
    gkcls->total_dens_func = gk_species_collisionless_total_dens_deltaf_linear;
    gkcls->total_dens_gyroavg_func = gk_species_collisionless_total_dens_gyroavg_deltaf_linear;
  }
}

void
gk_species_collisionless_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls
)
{
  gkcls->collisionless_id = gks->info.collisionless.type;
  gkcls->deltaf_id = gks->info.collisionless.deltaf;
  gkcls->no_by = gks->info.collisionless.no_by;
  gkcls->write_diagnostics = gks->info.collisionless.write_diagnostics;

  gkcls->write_diags_func = gk_species_collisionless_write_diags_disabled;
  gkcls->flux_func = gk_species_collisionless_flux_disabled;
  gkcls->rhs_func = gk_species_collisionless_rhs_disabled;
  gkcls->rhs_em_complete_func = gk_species_collisionless_rhs_disabled;
  gkcls->subtract_background_func = gk_species_collisionless_subtract_background_disabled;
  gkcls->total_dens_func = gk_species_collisionless_total_dens_evolved;
  gkcls->total_dens_gyroavg_func = gk_species_collisionless_total_dens_gyroavg_evolved;
  gkcls->f0_int_m0 = 0.0;
  bool is_deltaf = gk_collisionless_is_deltaf(&gks->info.collisionless);
  if (is_deltaf && gkcls->collisionless_id != GKYL_GK_COLLISIONLESS_ES &&
      gkcls->collisionless_id != GKYL_GK_COLLISIONLESS_EM) {
    gkyl_exit("The delta-f model is only available for ES and EM collisionless terms.");
  }

  if (gkcls->collisionless_id) {
    int cdim = app->cdim, vdim = gks->info.vdim;
    int pdim = cdim + vdim;

    // Determine which directions are zero-flux. By default
    // we do not have zero-flux boundary conditions in any direction.
    bool is_zero_flux[2 * GKYL_MAX_DIM] = {false};
    for (int dir = 0; dir < app->cdim; ++dir) {
      if (gks->lower_bc[dir].type == GKYL_BC_GK_SPECIES_ZERO_FLUX) {
        is_zero_flux[dir] = true;
      }
      if (gks->upper_bc[dir].type == GKYL_BC_GK_SPECIES_ZERO_FLUX) {
        is_zero_flux[dir + pdim] = true;
      }
    }

    // Need to figure out size of flux_surf by finding size of surface basis set
    struct gkyl_basis surf_basis;
    struct gkyl_basis surf_vpar_basis;
    // Define surface bases
    if (app->poly_order > 1) {
      gkyl_cart_modal_serendip(&surf_basis, pdim - 1, app->poly_order);
    } else {
      gkyl_cart_modal_serendip(&surf_vpar_basis, pdim - 1, app->poly_order);
      if (vdim > 1) {
        gkyl_cart_modal_gkhybrid(&surf_basis, cdim - 1, vdim); // p=2 in vparallel
      } else {
        gkyl_cart_modal_serendip(&surf_basis, pdim - 1, 2); // p=2 in vparallel
      }
    }

    enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
    for (int d = 0; d < app->cdim; d++) {
      bctype_conf[d] = gks->lower_bc[d].type;
      bctype_conf[GKYL_MAX_CDIM + d] = gks->upper_bc[d].type;
    }

    if (gkcls->collisionless_id == GKYL_GK_COLLISIONLESS_PASSIVE) {
      gk_species_collisionless_init_passive(app, gks, gkcls, is_zero_flux, bctype_conf, &surf_basis);
    } else {
      // Allocate arrays to store surface phase space flux.
      gkcls->flux_surf = mkarr(
        app->use_gpu, cdim * surf_basis.num_basis + surf_vpar_basis.num_basis, gks->local_ext.volume
      );

      gkcls->f0 = NULL;
      if (is_deltaf) {
        gk_species_collisionless_init_deltaf(app, gks, gkcls);
      }

      bool complete_em = false;
      gkcls->surf_flux_op = gkyl_gk_collisionless_flux_new(
        &gks->grid, &app->basis, &gks->basis, gks->info.charge, gks->info.mass,
        gkcls->collisionless_id, gkcls->no_by, complete_em, gkcls->deltaf_id, app->gk_geom,
        app->dg_geom, app->gk_dg_geom, gks->vel_map, bctype_conf, app->use_gpu
      );

      struct gkyl_dg_gyrokinetic_auxfields aux_inp = {
        .flux_surf = gkcls->flux_surf,
        .phi = gks->hamil_phi,
        .num_mu = gks->hamil_num_mu,
        .apar = gks->gyro_apar,
        .apardot = gks->gyro_apardot,
        .f0 = gkcls->f0,
      };
      // Create solver.
      gkcls->slvr = gkyl_dg_updater_gyrokinetic_new(
        &gks->grid, &app->basis, &gks->basis, &app->local, &gks->local, is_zero_flux,
        gks->info.charge, gks->info.mass, gkcls->collisionless_id, gkcls->no_by, complete_em,
        gkcls->deltaf_id, app->gk_geom, gks->vel_map, &aux_inp, app->use_gpu
      );

      gkcls->flux_func = is_deltaf ? gk_species_collisionless_flux_deltaf :
                                     gk_species_collisionless_flux_enabled;
      gkcls->rhs_func = gk_species_collisionless_rhs_enabled;

      // Electromagnetic set up.
      if (gkcls->collisionless_id == GKYL_GK_COLLISIONLESS_EM) {
        // Set up ES + Apar contributions to flux and solver.
        complete_em = true;
        gkcls->surf_flux_em_complete_op = gkyl_gk_collisionless_flux_new(
          &gks->grid, &app->basis, &gks->basis, gks->info.charge, gks->info.mass,
          gkcls->collisionless_id, gkcls->no_by, complete_em, gkcls->deltaf_id, app->gk_geom,
          app->dg_geom, app->gk_dg_geom, gks->vel_map, bctype_conf, app->use_gpu
        );
        gkcls->slvr_em_complete = gkyl_dg_updater_gyrokinetic_new(
          &gks->grid, &app->basis, &gks->basis, &app->local, &gks->local, is_zero_flux,
          gks->info.charge, gks->info.mass, gkcls->collisionless_id, gkcls->no_by, complete_em,
          gkcls->deltaf_id, app->gk_geom, gks->vel_map, &aux_inp, app->use_gpu
        );
        // Methods chosen at runtime.
        gkcls->flux_func_em_complete = is_deltaf ? gk_species_collisionless_flux_em_deltaf :
                                                   gk_species_collisionless_flux_em_enabled;
        gkcls->rhs_em_complete_func = gk_species_collisionless_rhs_em_complete_enabled;
      }
    }

    gkcls->scale_fac = 1.0; // Not used if scale_factor in input file is not given.
    gkcls->fdot_scaling = gk_species_collisionless_fdot_scaling_disabled;
    if (1.0e-16 < fabs(gks->info.collisionless.scale_factor)) {
      gkcls->scale_fac = gks->info.collisionless.scale_factor;
      gkcls->fdot_scaling = gk_species_collisionless_fdot_scaling_enabled;
    }

    if (gkcls->write_diagnostics) {
      gkcls->flux_surf_ho = mkarr(false, gkcls->flux_surf->ncomp, gkcls->flux_surf->size);
      gkcls->write_diags_func = gk_species_collisionless_write_diags_enabled;
    }
  }
}

void
gk_species_collisionless_flux(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  gkcls->flux_func(app, species, gkcls, fin);
}

void
gk_species_collisionless_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  // gkyl_array_clear(gkcls->flux_surf, 0.0);
  gkcls->rhs_func(app, species, gkcls, fin, rhs);
}

void
gk_species_collisionless_total_dens(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  gkcls->total_dens_func(app, gks, gkcls, fin);
}

void
gk_species_collisionless_total_dens_gyroavg(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
)
{
  gkcls->total_dens_gyroavg_func(app, gks, gkcls, fin);
}

void
gk_species_collisionless_subtract_background(
  const struct gk_collisionless *gkcls, struct gkyl_array *fin, const struct gkyl_range *phase_rng
)
{
  gkcls->subtract_background_func(gkcls, fin, phase_rng);
}

void
gk_species_collisionless_rhs_em_complete(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  gkcls->rhs_em_complete_func(app, species, gkcls, fin, rhs);
}

void
gk_species_collisionless_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls, double tm,
  int frame
)
{
  gkcls->write_diags_func(app, gks, gkcls, tm, frame);
}

void
gk_species_collisionless_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_collisionless *gkcls
)
{
  if (gkcls->collisionless_id) {
    gkyl_array_release(gkcls->flux_surf);

    if (gkcls->collisionless_id == GKYL_GK_COLLISIONLESS_PASSIVE) {
      gkyl_array_release(gkcls->passive_speeds);
      gkyl_array_release(gkcls->passive_speeds_ho);
      gkyl_gk_collisionless_passive_flux_release(gkcls->passive_surf_flux_op);
      gkyl_dg_updater_gyrokinetic_passive_release(gkcls->passive_slvr);
    } else {
      gkyl_gk_collisionless_flux_release(gkcls->surf_flux_op);
      gkyl_dg_updater_gyrokinetic_release(gkcls->slvr);
      if (gkcls->deltaf_id != GKYL_GK_DELTAF_NONE) {
        gkyl_array_release(gkcls->f0);
        gkyl_array_release(gkcls->f0_m0);
      }
    }

    if (gkcls->collisionless_id == GKYL_GK_COLLISIONLESS_EM) {
      gkyl_gk_collisionless_flux_release(gkcls->surf_flux_em_complete_op);
      gkyl_dg_updater_gyrokinetic_release(gkcls->slvr_em_complete);
    }

    if (gkcls->write_diagnostics) {
      gkyl_array_release(gkcls->flux_surf_ho);
    }
  }
}

void
gk_species_collisionless_reset(
  gkyl_gyrokinetic_app *app, double tm, struct gk_species *gks, struct gk_collisionless *gkcls,
  struct gkyl_gyrokinetic_collisionless gkcls_inp
)
{
  gkcls->scale_fac = 1.0;
  gkcls->fdot_scaling = gk_species_collisionless_fdot_scaling_disabled;
  if (1.0e-16 < fabs(gkcls_inp.scale_factor)) {
    gks->info.collisionless.scale_factor = gkcls_inp.scale_factor;

    gkcls->scale_fac = gkcls_inp.scale_factor;
    gkcls->fdot_scaling = gk_species_collisionless_fdot_scaling_enabled;
  }
}
