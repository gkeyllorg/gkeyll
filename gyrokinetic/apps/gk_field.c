#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_const.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_position_map.h>
#include <gkyl_util.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_gk_field_priv.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_comm_io.h>

#include <assert.h>
#include <float.h>
#include <time.h>

// Functions related to setting the potential by adjusting the polarization density
static void
eval_on_nodes_c2p_position_func(const double *xcomp, double *xphys, void *ctx)
{
  struct gkyl_position_map *gpm = ctx;
  gkyl_position_map_eval_mc2nu(gpm, xcomp, xphys);
}

static struct gkyl_app_restart_status
header_from_file(gkyl_gyrokinetic_app *app, const char *fname)
{
  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_FOPEN_FAILED};

  FILE *fp = 0;
  with_file(fp, fname, "r")
  {
    struct gkyl_rect_grid grid;
    struct gkyl_array_header_info hdr;
    rstat.io_status = gkyl_grid_sub_array_header_read_fp(&grid, &hdr, fp);

    if (GKYL_ARRAY_RIO_SUCCESS == rstat.io_status) {
      if (hdr.etype != GKYL_DOUBLE) {
        rstat.io_status = GKYL_ARRAY_RIO_DATA_MISMATCH;
      }
    }

    struct gkyl_msgpack_map_elem elem_list[] = {
      {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
      {.key = "time", .elem_type = GKYL_MP_DOUBLE, .cval = 0},
    };
    int elem_list_len = sizeof(elem_list) / sizeof(elem_list[0]);
    gkyl_msgpack_to_map_elem_list(
      &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size}, elem_list_len,
      elem_list
    );

    rstat.frame = gkyl_msgpack_map_elem_get_uint(elem_list_len, elem_list, "frame");
    rstat.stime = gkyl_msgpack_map_elem_get_double(elem_list_len, elem_list, "time");

    gkyl_grid_sub_array_header_release(&hdr);
  }

  return rstat;
}

static void
gk_field_polarization_potential_new(struct gk_field *gkf, struct gkyl_gyrokinetic_app *app)
{
  // Project the initial potential onto a p+1 tensor basis and compute the polarization
  // density to use use by species in calculating the initial ion density.
  gkf->init_phi_pol = true;
  struct gkyl_basis phi_pol_basis;
  gkyl_cart_modal_tensor(&phi_pol_basis, app->cdim, app->poly_order + 1);

  gkf->phi_pol = mkarr(app->use_gpu, phi_pol_basis.num_basis, app->local_ext.volume);
  struct gkyl_array *phi_pol_ho = app->use_gpu ?
                                    mkarr(false, gkf->phi_pol->ncomp, gkf->phi_pol->size) :
                                    gkyl_array_acquire(gkf->phi_pol);

  struct gkyl_eval_on_nodes *phi_pol_proj =
    gkyl_eval_on_nodes_inew(&(struct gkyl_eval_on_nodes_inp){
      .grid = &app->grid,
      .basis = &phi_pol_basis,
      .num_ret_vals = 1,
      .eval = gkf->info.polarization_potential,
      .ctx = gkf->info.polarization_potential_ctx,
      .c2p_func = eval_on_nodes_c2p_position_func,
      .c2p_func_ctx = app->position_map,
    });

  gkyl_eval_on_nodes_advance(phi_pol_proj, 0.0, &app->local, phi_pol_ho);
  gkyl_array_copy(gkf->phi_pol, phi_pol_ho);

  gkyl_eval_on_nodes_release(phi_pol_proj);
  gkyl_array_release(phi_pol_ho);
}

static void
gk_field_polarization_potential_from_file_new(
  struct gk_field *gkf, struct gkyl_gyrokinetic_app *app, struct gkyl_gyrokinetic_ic_import inp
)
{
  gkf->init_phi_pol = true;
  struct gkyl_basis phi_pol_basis;
  gkyl_cart_modal_tensor(&phi_pol_basis, app->cdim, app->poly_order + 1);

  gkf->phi_pol = mkarr(app->use_gpu, phi_pol_basis.num_basis, app->local_ext.volume);
  struct gkyl_array *phi_pol_ho = app->use_gpu ?
                                    mkarr(false, gkf->phi_pol->ncomp, gkf->phi_pol->size) :
                                    gkyl_array_acquire(gkf->phi_pol);

  struct gkyl_app_restart_status rstat = header_from_file(app, inp.file_name);
  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, phi_pol_ho, inp.file_name);
    assert(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
    gkyl_array_copy(gkf->phi_pol, phi_pol_ho);
  } else {
    assert(false);
  }

  gkyl_array_release(phi_pol_ho);
}

static void
gk_field_polarization_potential_release(struct gk_field *gkf)
{
  gkyl_array_release(gkf->phi_pol);
}

// Functions related to the field energy allocations, diagnostics, and release

// factor times the field energy in the local range, without reducing it.
static void
gk_field_calc_energy_local(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double factor, double *out
)
{
  gkyl_array_integrate_advance(
    field->calc_em_energy, field->phi_smooth, factor, field->es_energy_fac, &app->local,
    &app->local, out
  );
  field->energy_adiab_func(app, field, factor, out);
}

// Sum a local energy over the communicator.
static double
gk_field_energy_reduce(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, const double *energy_local
)
{
  gkyl_comm_allreduce(
    app->comm, GKYL_DOUBLE, GKYL_SUM, 1, energy_local, field->em_energy_red_global
  );
  double energy;
  if (app->use_gpu) {
    gkyl_cu_memcpy(&energy, field->em_energy_red_global, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    energy = field->em_energy_red_global[0];
  }
  return energy;
}

// The 1x field energy uses a scalar factor.
static double
gk_field_em_energy_reduce(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, const double *energy_local
)
{
  double energy = gk_field_energy_reduce(app, field, energy_local);
  return app->cdim == 1 ? energy * field->es_energy_fac_1d : energy;
}

static void
gk_field_energy_bg_none(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double factor, double *out
)
{
}

static void
gk_field_calc_energy_dt_active(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
)
{
  struct timespec wst = gkyl_wall_clock();
  gk_field_calc_energy_local(
    app, field, 1.0 / dt, is_old ? field->em_energy_red_old : field->em_energy_red_new
  );
  field->energy_bg_func(
    app, field, 1.0 / dt, is_old ? field->bg_energy_red_old : field->bg_energy_red_new
  );
  app->stat.phidot_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_field_calc_apar_energy_dt_active(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_array_integrate_advance(
    field->calc_em_energy, field->apar, 1.0 / dt, field->apar_energy_fac, &app->local, &app->local,
    is_old ? field->apar_energy_red_old : field->apar_energy_red_new
  );
  app->stat.phidot_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_field_calc_energy_dt_none(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
)
{
  // Do nothing.
}

static void
gk_field_calc_energy_enabled(
  struct gkyl_gyrokinetic_app *app, const struct gk_field *field, double tm
)
{
  gk_field_calc_energy_local(app, field, 1.0, field->em_energy_red);
  double energy_global[1] = {gk_field_em_energy_reduce(app, field, field->em_energy_red)};
  gkyl_dynvec_append(field->integ_energy, tm, energy_global);

  if (field->time_rate_diags) {
    double energy_dot_global[1] = {
      gk_field_em_energy_reduce(app, field, field->em_energy_red_new) -
      gk_field_em_energy_reduce(app, field, field->em_energy_red_old)
    };
    gkyl_dynvec_append(field->integ_energy_dot, tm, energy_dot_global);
  }

  if (field->is_em) {
    // Calculate Aparallel energy.
    gkyl_array_integrate_advance(
      field->calc_em_energy, field->apar, 1.0, field->apar_energy_fac, &app->local, &app->local,
      field->em_energy_red
    );

    gkyl_comm_allreduce(
      app->comm, GKYL_DOUBLE, GKYL_SUM, 1, field->em_energy_red, field->em_energy_red_global
    );

    double energy_global[1] = {0.0};
    if (app->use_gpu) {
      gkyl_cu_memcpy(
        energy_global, field->em_energy_red_global, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
      );
    } else {
      energy_global[0] = field->em_energy_red_global[0];
    }

    if (app->cdim == 1) {
      energy_global[0] *= field->apar_energy_fac_1d;
    }

    gkyl_dynvec_append(field->integ_apar_energy, tm, energy_global);

    // Calculate d(Aparallel)/dt energy.
    gkyl_array_integrate_advance(
      field->calc_em_energy, field->apardot, 1.0, field->apar_energy_fac, &app->local, &app->local,
      field->em_energy_red
    );

    gkyl_comm_allreduce(
      app->comm, GKYL_DOUBLE, GKYL_SUM, 1, field->em_energy_red, field->em_energy_red_global
    );

    double energy_dot_global[1] = {0.0};
    if (app->use_gpu) {
      gkyl_cu_memcpy(
        energy_dot_global, field->em_energy_red_global, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
      );
    } else {
      energy_dot_global[0] = field->em_energy_red_global[0];
    }

    // if (app->cdim == 1)
    //   energy_dot_global[0] *= field->apar_energy_fac_1d;

    gkyl_dynvec_append(field->integ_apardot_energy, tm, energy_dot_global);

    if (field->time_rate_diags) {
      gkyl_comm_allreduce(
        app->comm, GKYL_DOUBLE, GKYL_SUM, 1, field->apar_energy_red_old, field->em_energy_red_global
      );
      double energy_dot_global_old[1] = {0.0};
      if (app->use_gpu) {
        gkyl_cu_memcpy(
          energy_dot_global_old, field->em_energy_red_global, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
        );
      } else {
        energy_dot_global_old[0] = field->em_energy_red_global[0];
      }
      if (app->cdim == 1) {
        energy_dot_global_old[0] *= field->apar_energy_fac_1d;
      }

      gkyl_comm_allreduce(
        app->comm, GKYL_DOUBLE, GKYL_SUM, 1, field->apar_energy_red_new, field->em_energy_red_global
      );
      double energy_dot_global_new[1] = {0.0};
      if (app->use_gpu) {
        gkyl_cu_memcpy(
          energy_dot_global_new, field->em_energy_red_global, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
        );
      } else {
        energy_dot_global_new[0] = field->em_energy_red_global[0];
      }
      if (app->cdim == 1) {
        energy_dot_global_new[0] *= field->apar_energy_fac_1d;
      }

      double energy_dot_global[1] = {0.0};
      energy_dot_global[0] = energy_dot_global_new[0] - energy_dot_global_old[0];

      gkyl_dynvec_append(field->integ_apar_energy_dot, tm, energy_dot_global);
    }
  }
}

static void
gk_field_calc_energy_disabled(
  struct gkyl_gyrokinetic_app *app, const struct gk_field *field, double tm
)
{
  // Do nothing.
}

static void
gk_field_combine_enabled(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  gkyl_array_accumulate_range(gkyl_array_set_range(out, c1, arr1, rng), c2, arr2, rng);
}

static void
gk_field_combine_disabled(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  // Do nothing.
}

static void
gk_field_step_apar_enabled(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out, double dt,
  const struct gkyl_array *inp
)
{
  // Apar^{n+1} = Apar^{n} + S(dt*dApar/dt), where S is the smoother along z.
  gkyl_array_scale(out, dt);
  field->fem_projection_par_apar_func(app, field, out, out);
  gkyl_array_accumulate(out, 1.0, inp);
}

static void
gk_field_step_apar_disabled(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out, double dt,
  const struct gkyl_array *inp
)
{
  // Do nothing.
}

static void
gk_field_copy_range_enabled(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  gkyl_array_copy_range(out, inp, range);
}

static void
gk_field_copy_range_disabled(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  // Do nothing.
}

static void
gk_field_energy_dt_new(struct gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  // Energies/dt at the beginning and end of a time step, for the energy rate
  // diagnostic and the energy balance of the app.
  gkf->calc_energy_dt_func = gk_field_calc_energy_dt_active;
  gkf->em_energy_red_old = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->em_energy_red_new = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->bg_energy_red = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->bg_energy_red_old = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->bg_energy_red_new = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->integ_energy_dot = gkyl_dynvec_new(GKYL_DOUBLE, 1);
  gkf->is_first_energy_dot_write_call = true;
  if (gkf->is_em) {
    gkf->calc_apar_energy_dt_func = gk_field_calc_apar_energy_dt_active;
    if (app->use_gpu) {
      gkf->apar_energy_red_new = gkyl_cu_malloc(sizeof(double[1]));
      gkf->apar_energy_red_old = gkyl_cu_malloc(sizeof(double[1]));
      gkyl_cu_memset(gkf->apar_energy_red_new, 0, sizeof(double[1]));
      gkyl_cu_memset(gkf->apar_energy_red_old, 0, sizeof(double[1]));
    } else {
      gkf->apar_energy_red_new = gkyl_malloc(sizeof(double[1]));
      gkf->apar_energy_red_old = gkyl_malloc(sizeof(double[1]));
      memset(gkf->apar_energy_red_new, 0, sizeof(double[1]));
      memset(gkf->apar_energy_red_old, 0, sizeof(double[1]));
    }
    gkf->integ_apar_energy_dot = gkyl_dynvec_new(GKYL_DOUBLE, 1);
  }
  gkf->is_first_apar_energy_dot_write_call = true;
}

static void
gk_field_energy_new(struct gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  // Allocate energy reduction arrays.
  gkf->em_energy_red = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  gkf->em_energy_red_global = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));

  gkf->integ_energy = gkyl_dynvec_new(GKYL_DOUBLE, 1);
  gkf->is_first_energy_write_call = true;

  gkf->calc_energy_func = gk_field_calc_energy_enabled;
  gkf->calc_energy_dt_func = gk_field_calc_energy_dt_none;
  gkf->calc_apar_energy_dt_func = gk_field_calc_energy_dt_none;
  gkf->energy_bg_func = gk_field_energy_bg_none;

  gkf->time_rate_diags = gkf->info.time_rate_diagnostics || gkf->energy_balance;
  if (gkf->time_rate_diags) {
    gk_field_energy_dt_new(app, gkf);
  }

  // Factors for ES energy.
  gkf->es_energy_fac =
    mkarr(app->use_gpu, (2 * (app->cdim / 3) + 1) * app->basis.num_basis, app->local_ext.volume);
  gkf->es_energy_fac_1d = 0.0;

  if (gkf->is_em) {
    gkf->integ_apar_energy = gkyl_dynvec_new(GKYL_DOUBLE, 1);
    gkf->integ_apardot_energy = gkyl_dynvec_new(GKYL_DOUBLE, 1);
    gkf->apar_energy_fac =
      mkarr(app->use_gpu, (2 * (app->cdim / 3) + 1) * app->basis.num_basis, app->local_ext.volume);
    gkf->apar_energy_fac_1d = 0;
  }
}

static void
gk_field_energy_dt_release(const struct gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  gkf->calc_energy_dt_func = gk_field_calc_energy_dt_none;
  gkyl_free_hodev(app->use_gpu, gkf->em_energy_red_old);
  gkyl_free_hodev(app->use_gpu, gkf->em_energy_red_new);
  gkyl_free_hodev(app->use_gpu, gkf->bg_energy_red);
  gkyl_free_hodev(app->use_gpu, gkf->bg_energy_red_old);
  gkyl_free_hodev(app->use_gpu, gkf->bg_energy_red_new);
  gkyl_dynvec_release(gkf->integ_energy_dot);
  if (gkf->is_em) {
    if (app->use_gpu) {
      gkyl_cu_free(gkf->apar_energy_red_new);
      gkyl_cu_free(gkf->apar_energy_red_old);
    } else {
      gkyl_free(gkf->apar_energy_red_new);
      gkyl_free(gkf->apar_energy_red_old);
    }
    gkyl_dynvec_release(gkf->integ_apar_energy_dot);
  }
}

static void
gk_field_energy_release(const struct gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  gkyl_dynvec_release(gkf->integ_energy);
  gkyl_free_hodev(app->use_gpu, gkf->em_energy_red);
  gkyl_free_hodev(app->use_gpu, gkf->em_energy_red_global);

  if (gkf->time_rate_diags) {
    gk_field_energy_dt_release(app, gkf);
  }

  gkyl_array_release(gkf->es_energy_fac);

  if (gkf->is_em) {
    gkyl_dynvec_release(gkf->integ_apar_energy);
    gkyl_dynvec_release(gkf->integ_apardot_energy);
    gkyl_array_release(gkf->apar_energy_fac);
  }
}

static void
gk_field_accumulate_rho_c_bg_none(gkyl_gyrokinetic_app *app, struct gk_field *field)
{
}

static void
gk_field_adiabatic_energy_none(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double factor, double *out
)
{
}

// Initialize field object.
struct gk_field *
gk_field_new(struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app)
{
  struct gk_field *gkf = gkyl_malloc(sizeof(struct gk_field));

  gkf->info = gk->field;
  gkf->poisson_bcs = (struct gkyl_poisson_bc){};

  gkf->gkfield_id = gkf->info.gkfield_id ? gkf->info.gkfield_id : GKYL_GK_FIELD_ES;

  gkf->is_em = gkf->gkfield_id == GKYL_GK_FIELD_EM;
  // EM collisionless terms need EM field.
  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].info.collisionless.type == GKYL_GK_COLLISIONLESS_EM && !gkf->is_em) {
      gkyl_exit("Species with EM collisionless terms require the field gkfield_id = "
                "GKYL_GK_FIELD_EM.");
    }
  }
  if (gkf->is_em) {
    gkf->mu0 = gkf->info.mu0 > 0.0 ? gkf->info.mu0 : GKYL_MU0;
    gkf->step_apar = gk_field_step_apar_enabled;
    gkf->em_combine_func = gk_field_combine_enabled;
    gkf->em_copy_func = gk_field_copy_range_enabled;
  } else {
    gkf->step_apar = gk_field_step_apar_disabled;
    gkf->em_combine_func = gk_field_combine_disabled;
    gkf->em_copy_func = gk_field_copy_range_disabled;
  }
  gkf->calc_init_apar = gkf->info.calc_init_apar;
  // Static background of A_parallel, removed from Ampere's law.
  gkf->apar_bg = gkf->is_em && gkf->info.zero_init_apar ?
                   mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume) :
                   0;

  gkf->calc_init_field = !gkf->info.zero_init_field;
  gkf->update_field = !gkf->info.is_static;
  // The combination update_field=true, calc_init_field=false is not allowed.
  assert(!(gkf->update_field && (!gkf->calc_init_field)));

  // Initialize polarization potential if needed.
  gkf->init_phi_pol = false;
  if (gkf->info.polarization_potential) {
    gk_field_polarization_potential_new(gkf, app);
  } else if (gkf->info.polarization_potential_import.type != GKYL_IC_IMPORT_NONE) {
    gk_field_polarization_potential_from_file_new(gkf, app, gkf->info.polarization_potential_import);
  }

  // The energy balance of the app needs the energy rate diagnostic and the
  // background-charge energy.
  gkf->energy_balance = false;
  for (int d = 0; d < gk->diagnostics.num_balance_diags; d++) {
    gkf->energy_balance = gkf->energy_balance ||
                          gk->diagnostics.balance_diags[d] == GKYL_GK_BALANCE_ENERGY;
  }

  // Initialize energy diagnostics.
  gk_field_energy_new(app, gkf);

  // Species with an adiabatic response enter the field equation through their background
  // density and K = sum_s (q_s^2 n_s0/T_s)*J instead of their charge density (see
  // gk_field_adiabatic.c).
  memset(&gkf->gk_adiab, 0, sizeof(gkf->gk_adiab));
  gkf->num_rhoc_species = 0;
  for (int i = 0; i < app->num_species; ++i) {
    if (app->species[i].info.scaling.type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
      gkf->gk_adiab.species_idx[gkf->gk_adiab.num_species++] = i;
    } else {
      gkf->rhoc_species_idx[gkf->num_rhoc_species++] = i;
    }
  }
  gkf->has_adiabatic_species = gkf->gk_adiab.num_species > 0;
  // The charge density is either that of full distributions or that of perturbations.
  int num_deltaf_species = 0;
  for (int k = 0; k < gkf->num_rhoc_species; k++) {
    const struct gkyl_gyrokinetic_species *info = &app->species[gkf->rhoc_species_idx[k]].info;
    num_deltaf_species += gk_collisionless_is_deltaf(&info->collisionless) ? 1 : 0;
  }
  if (num_deltaf_species > 0 && num_deltaf_species != gkf->num_rhoc_species) {
    gkyl_exit("Delta-f species cannot be mixed with species evolving their full distribution.");
  }
  gkf->accumulate_rhoc_bg_func = gk_field_accumulate_rho_c_bg_none;
  gkf->energy_adiab_func = gk_field_adiabatic_energy_none;

  // Initialize the field solver
  if (gk_field_is_boltzmann(gkf->gkfield_id)) {
    gk_field_fem_new_boltzmann(app, gkf);
  } else {
    if (app->cdim == 1) {
      gk_field_fem_new_1x(app, gkf);
    } else if (app->cdim > 1) {
      gk_field_fem_new_2x3x(app, gkf);
    }
  }

  // Set up the adiabatic response, which may replace the field solve.
  if (gkf->has_adiabatic_species) {
    gk_field_adiabatic_new(app, gkf);
  }

  return gkf;
}

void
gk_field_fem_parproj_new(
  struct gkyl_gyrokinetic_app *app, struct gk_field *gkf, const struct gkyl_array *weight
)
{
  enum gkyl_fem_parproj_bc_type fem_parproj_bc = GKYL_FEM_PARPROJ_NONE;
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    if (app->periodic_dirs[d] == app->cdim - 1) {
      fem_parproj_bc = GKYL_FEM_PARPROJ_PERIODIC;
    }
  }

  // Gather the weight for the (global) projection in z.
  struct gkyl_array *weight_global = 0;
  if (weight) {
    weight_global = mkarr(app->use_gpu, weight->ncomp, app->global_ext.volume);
    gkyl_comm_array_allgather(app->comm, &app->local, &app->global, weight, weight_global);
  }

  gkf->fem_parproj = gkyl_fem_parproj_new(
    &app->global, &app->grid, &app->basis, fem_parproj_bc, 0, weight_global, 0, app->use_gpu
  );

  if (weight) {
    gkyl_array_release(weight_global);
  }
}

// RHS functions for calculations

void
gk_field_rhs(
  gkyl_gyrokinetic_app *app, struct gk_field *field, double tcurr, const struct gkyl_array *fin[]
)
{
  // Compute the electrostatic potential.
  struct timespec wst = gkyl_wall_clock();
  field->rhs_phi_func(app, field, tcurr, fin); // set inside the initialization function
  app->stat.field_phi_solve_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_em_rhs(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *f_in[],
  struct gkyl_array *rhs_in[]
)
{
  // Compute Apardot through Ohm's law.
  struct timespec wst = gkyl_wall_clock();
  field->em_rhs_func(app, field, f_in, rhs_in);
  app->stat.field_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_calc_apar_ic(gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out)
{
  struct timespec wst = gkyl_wall_clock();
  field->ampere_solve(app, field, out);
  if (field->apar_bg) {
    gkyl_array_accumulate(out, -1.0, field->apar_bg);
  }
  app->stat.field_apar_solve_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_calc_apar_bg(gkyl_gyrokinetic_app *app, struct gk_field *field)
{
  if (field->apar_bg) {
    struct timespec wst = gkyl_wall_clock();
    field->ampere_solve(app, field, field->apar_bg);
    app->stat.field_apar_solve_tm += gkyl_time_diff_now_sec(wst);
  }
}

void
gk_field_step_apar(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out, double a,
  const struct gkyl_array *inp
)
{
  struct timespec wst = gkyl_wall_clock();
  field->step_apar(app, field, out, a, inp);
  app->stat.field_apar_solve_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_em_combine(
  struct gk_field *field, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  field->em_combine_func(out, c1, arr1, c2, arr2, rng);
}

void
gk_field_em_copy_range(
  struct gk_field *field, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  field->em_copy_func(out, inp, range);
}

void
gk_field_calc_energy(gkyl_gyrokinetic_app *app, double tm, const struct gk_field *field)
{
  struct timespec wst = gkyl_wall_clock();
  field->calc_energy_func(app, field, tm);
  app->stat.field_diag_calc_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_calc_energy_dt(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
)
{
  field->calc_energy_dt_func(app, field, dt, is_old);
}

void
gk_field_calc_energy_balance(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double tm, double *energy,
  double *energy_dot, double *apar_energy, double *apar_energy_dot, double *bg_energy,
  double *bg_energy_dot
)
{
  // Field energy and its rate of change from the field energy diagnostics,
  // which must be computed at tm first.
  bool has_energy = gkyl_dynvec_getlast(field->integ_energy, energy) &&
                    gkyl_dynvec_getlast(field->integ_energy_dot, energy_dot);
  assert(
    has_energy && gkyl_dynvec_getlast_tm(field->integ_energy) == tm &&
    gkyl_dynvec_getlast_tm(field->integ_energy_dot) == tm
  );
  // A_parallel energy and its rate of change, also from the field energy diagnostics.
  *apar_energy = 0.0;
  *apar_energy_dot = 0.0;
  if (field->is_em) {
    bool has_apar_energy = gkyl_dynvec_getlast(field->integ_apar_energy, apar_energy) &&
                           gkyl_dynvec_getlast(field->integ_apar_energy_dot, apar_energy_dot);
    assert(
      has_apar_energy && gkyl_dynvec_getlast_tm(field->integ_apar_energy) == tm &&
      gkyl_dynvec_getlast_tm(field->integ_apar_energy_dot) == tm
    );
  }
  // Background-charge energy now, and its rate of change from the energies/dt
  // stored by gk_field_calc_energy_dt at the beginning and end of the last time step.
  field->energy_bg_func(app, field, 1.0, field->bg_energy_red);
  *bg_energy = gk_field_energy_reduce(app, field, field->bg_energy_red);
  *bg_energy_dot = gk_field_energy_reduce(app, field, field->bg_energy_red_new) -
                   gk_field_energy_reduce(app, field, field->bg_energy_red_old);
}

void
gk_field_calc_apar_energy_dt(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
)
{
  field->calc_apar_energy_dt_func(app, field, dt, is_old);
}

void
gk_field_accumulate_rho_c_poisson(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gk_species *gks
)
{
  gkyl_array_accumulate_range(field->rho_c, gks->info.charge, gks->m0_gyroavg, &app->local);
}

void
gk_field_accumulate_rho_c(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_array_clear(field->rho_c, 0.0);
  for (int k = 0; k < field->num_rhoc_species; ++k) {
    int i = field->rhoc_species_idx[k];
    struct gk_species *gks = &app->species[i];
    gk_species_moment_calc(app, &gks->m0, gks->local, app->local, fin[i]);
    // Gyroaverage the density if the species has FLR effects.
    gk_species_flr_gyroaverage_mom(app, gks, &gks->flr, &gks->m0, fin[i], gks->m0_gyroavg);
    field->accumulate_rhoc_func(app, field, gks);
  }
  field->accumulate_rhoc_bg_func(app, field);
  app->stat.field_phi_rhs_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_accumulate_current_dens(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_array_clear(field->currentDens, 0.0);
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *s = &app->species[i];
    gk_species_moment_calc(app, &s->m1, s->local, app->local, fin[i]);
    gk_species_flr_gyroaverage_mom(app, s, &s->flr, &s->m1, fin[i], s->m1_gyroavg);
    gkyl_array_accumulate_range(field->currentDens, s->info.charge, s->m1_gyroavg, &app->local);
  }
  app->stat.field_apar_rhs_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_accumulate_current_dens_dot(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *rhs_in[]
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_array_clear(field->currentDensdot, 0.0);
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *s = &app->species[i];
    gk_species_moment_calc(app, &s->m1, s->local, app->local, rhs_in[i]);
    gk_species_flr_gyroaverage_mom(app, s, &s->flr, &s->m1, rhs_in[i], s->m1_gyroavg);
    gkyl_array_accumulate_range(field->currentDensdot, s->info.charge, s->m1_gyroavg, &app->local);
  }
  app->stat.field_apar_rhs_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_accumulate_ohms_kSq(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_array_clear(field->dApartdtSlvr_kSq, 0.0);
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *s = &app->species[i];
    // Gyroaveraged density of the species (including the background of delta-f species).
    gk_species_collisionless_total_dens_gyroavg(app, s, &s->collisionless, fin[i]);
    // Use m0 to update also update the kSq matrix for the Ohm's law solver.
    double fac = -s->info.charge * s->info.charge / s->info.mass;
    gkyl_array_accumulate_range(field->dApartdtSlvr_kSq, fac, s->m0_gyroavg, &app->local);
  }
  app->stat.field_apar_rhs_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_field_fem_projection_par(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Project a DG field onto the parallel FEM basis to make it
  // continuous along z (or to solve a Poisson equation in 1x).

  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(field->fem_parproj, field->rho_c_global_dg, field->rho_c_global_dg);
  gkyl_fem_parproj_solve(field->fem_parproj, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

void
gk_field_file_import_init(struct gkyl_gyrokinetic_app *app, struct gkyl_gyrokinetic_ic_import inp)
{
  // Import initial condition from a file.
  struct gkyl_app_restart_status rstat = header_from_file(app, inp.file_name);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    struct gkyl_app_restart_status rstat;
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, app->field->phi_host, inp.file_name);
    gkyl_array_copy(app->field->phi_smooth, app->field->phi_host);
  } else {
    assert(false);
  }
}

void
gk_field_project_init(struct gkyl_gyrokinetic_app *app)
{
  // Project the initial field.
  struct gkyl_eval_on_nodes *phi_proj = gkyl_eval_on_nodes_new(
    &app->grid, &app->basis, 1, app->field->info.init_field_profile,
    app->field->info.init_field_profile_ctx
  );
  gkyl_eval_on_nodes_advance(phi_proj, 0.0, &app->local, app->field->phi_host);
  gkyl_eval_on_nodes_release(phi_proj);
  gkyl_array_copy(app->field->phi_smooth, app->field->phi_host);
}

// Release resources for field.
void
gk_field_release(const gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  // Release polarization potential if used.
  if (gkf->init_phi_pol) {
    gk_field_polarization_potential_release(gkf);
  }

  // Release solver-specific resources.
  gkf->release_func(app, gkf);

  if (gkf->has_adiabatic_species) {
    gk_field_adiabatic_release(app, gkf);
  }

  if (gkf->apar_bg) {
    gkyl_array_release(gkf->apar_bg);
  }

  // Release energy diagnostics.
  gk_field_energy_release(app, gkf);

  gkyl_free(gkf);
}
