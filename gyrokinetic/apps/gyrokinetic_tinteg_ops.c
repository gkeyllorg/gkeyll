// Collections of operations common in time steppers.
#include <gkyl_gyrokinetic_priv.h>

static void
gyrokinetic_fdot_args_init(struct gkyl_gyrokinetic_app *app)
{
  // Allocate the top-level pointer arrays; all data is owned by other modules.
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;

  args->num_species = app->num_species;
  size_t ns = app->num_species;
  args->fin = ns ? gkyl_calloc(ns, sizeof(*args->fin)) : NULL;
  args->fout = ns ? gkyl_calloc(ns, sizeof(*args->fout)) : NULL;
  args->smom_in = ns ? gkyl_calloc(ns, sizeof(*args->smom_in)) : NULL;
  args->smom_out = ns ? gkyl_calloc(ns, sizeof(*args->smom_out)) : NULL;
}

static void
gyrokinetic_fdot_args_release(struct gkyl_gyrokinetic_fdot_args *args)
{
  // Release pointer storage without releasing any borrowed state arrays.
  gkyl_free(args->fin);
  gkyl_free(args->fout);
  gkyl_free(args->smom_in);
  gkyl_free(args->smom_out);
}

void
gyrokinetic_tinteg_ops_check_indices(
  const gkyl_gyrokinetic_app *app, int idx_in, int idx_out, int num_buffers, const int idx_buffers[]
)
{
  assert(idx_in != idx_out && (num_buffers == 0 || idx_buffers));
  for (int i = 0; i < app->num_species; ++i) {
    const struct gk_species *sp = &app->species[i];
    assert(idx_in >= 0 && idx_in < sp->num_fstates);
    assert(idx_out >= 0 && idx_out < sp->num_fstates);
    assert(sp->step_moms.num_fstates == sp->num_fstates);
    for (int b = 0; b < num_buffers; ++b) {
      assert(idx_buffers[b] >= 0 && idx_buffers[b] < sp->num_fstates);
      assert(idx_buffers[b] != idx_in && idx_buffers[b] != idx_out);
      for (int prev = 0; prev < b; ++prev) {
        assert(idx_buffers[b] != idx_buffers[prev]);
      }
    }
  }
}

void
gyrokinetic_tinteg_ops_bind(
  gkyl_gyrokinetic_app *app, int idx_in, int idx_out, struct gkyl_gyrokinetic_fdot_args *args
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *sp = &app->species[i];
    assert(idx_in >= 0 && idx_in < sp->num_fstates);
    assert(idx_out >= 0 && idx_out < sp->num_fstates);
    args->fin[i] = sp->fstates[idx_in];
    args->fout[i] = sp->fstates[idx_out];
    args->smom_in[i] = sp->step_moms.fstates[idx_in];
    args->smom_out[i] = sp->step_moms.fstates[idx_out];
  }
}

void
gyrokinetic_tinteg_ops_publish(
  gkyl_gyrokinetic_app *app, int idx_out, struct gkyl_gyrokinetic_fdot_args *args
)
{
  struct timespec wst = gkyl_wall_clock();
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *sp = &app->species[i];
    assert(idx_out >= 0 && idx_out < sp->num_fstates);
    gk_species_copy_range(sp, sp->f, sp->fstates[idx_out], &sp->local_ext);
    gk_stepped_moms_copy(&sp->step_moms, sp->step_moms.f, sp->step_moms.fstates[idx_out]);
  }
  gyrokinetic_tinteg_ops_bind(app, 0, 0, args);
  app->stat.time_stepper_arithmetic_tm += gkyl_time_diff_now_sec(wst);
}

void
gyrokinetic_tinteg_ops_release(gkyl_gyrokinetic_app *app)
{
#ifdef GKYL_HAVE_SUNDIALS
  gyrokinetic_sundials_release(app);
  gkyl_free(app->sundials);
#endif
  gyrokinetic_fdot_args_release(&app->fdot_args);
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *species = &app->species[i];
    gk_stepped_moms_release_window(&species->step_moms);
    species->step_moms = (struct gk_stepped_moms){0};
    gk_stepped_moms_release_fstates(&species->bflux.step_moms);
    gk_stepped_moms_release_fstates(&species->bgk_src.step_moms);
    for (int fsi = 0; fsi < species->num_fstates; ++fsi) {
      gkyl_array_release(species->fstates[fsi]);
    }
    gkyl_free(species->fstates);
    species->fstates = NULL;
    species->num_fstates = 0;
  }
  for (int c = 0; c < app->eirene->info.num_coupling_species; ++c) {
    gk_stepped_moms_release_fstates(&app->eirene->bgk_src[c].step_moms);
  }
}

// Allocate all fstates and bind aggregate moment windows after method selection.
static void
gyrokinetic_tinteg_ops_alloc(gkyl_gyrokinetic_app *app)
{
  // Reserve input and output fstates; current Lie-Trotter substeps reuse buffers.
  int num_fstates = 2;
  for (int i = 0; i < app->num_step_tsmethods; ++i) {
    num_fstates = GKYL_MAX2(num_fstates, 2 + app->step_tsmethods[i]->num_buffers);
  }

  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *species = &app->species[i];

    species->num_fstates = num_fstates;
    species->fstates = gkyl_malloc(num_fstates * sizeof(*species->fstates));

    species->fstates[0] = gkyl_array_acquire(species->f);
    for (int fsi = 1; fsi < num_fstates; ++fsi) {
      species->fstates[fsi] = species->info.is_static ?
                                gkyl_array_acquire(species->f) :
                                mkarr(app->use_gpu, species->f->ncomp, species->f->size);
    }

    // Preserve moment ordering: boundary fluxes, the species source, then EIRENE sources.
    struct gk_stepped_moms *owners[2 + GKYL_MAX_SPECIES] = {
      &species->bflux.step_moms, &species->bgk_src.step_moms
    };

    int num_owners = 2;
    species->bflux.step_moms_idx = 0;
    species->bgk_src.step_moms_idx = species->bflux.step_moms.num;
    int num_moms = species->bflux.step_moms.num + species->bgk_src.step_moms.num;

    for (int c = 0; c < app->eirene->info.num_coupling_species; ++c) {
      if (app->eirene->coupling_species[c] == species) {
        struct gk_source_bgk *src = &app->eirene->bgk_src[c];
        src->step_moms_idx = num_moms;
        num_moms += src->step_moms.num;
        owners[num_owners++] = &src->step_moms;
      }
    }

    for (int o = 0; o < num_owners; ++o) {
      if (owners[o]->num) {
        gk_stepped_moms_alloc_fstates(owners[o], app->use_gpu, num_fstates);
      }
    }
    gk_stepped_moms_init_window(&species->step_moms, num_fstates, num_owners, owners);
  }
}

const struct gk_time_stepper *
gyrokinetic_tinteg_ops_get_stepper(enum gkyl_time_stepping_method tsmethod)
{
  static const struct gk_time_stepper steppers[GKYL_TIME_STEPPING_METHOD_COUNT] = {
    [GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3] =
      {
        .tstype = GKYL_TIME_STEPPING_TYPE_EXPLICIT,
        .can_reduce_dt = true,
        .num_buffers = 1,
        .step = gyrokinetic_step_ssp_rk3,
        .update = gyrokinetic_update_ssp_rk3,
      },
    [GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2] =
      {
        .tstype = GKYL_TIME_STEPPING_TYPE_EXPLICIT,
        .can_reduce_dt = true,
        .num_buffers = 1,
        .step = gyrokinetic_step_ssp_rk2,
        .update = gyrokinetic_update_ssp_rk2,
      },
    [GKYL_TIME_STEPPING_METHOD_IMPLICIT_BACKWARD_EULER] =
      {
        .tstype = GKYL_TIME_STEPPING_TYPE_IMPLICIT,
        .step = gyrokinetic_step_implicit,
        .update = gyrokinetic_update_implicit,
      },
  };
  return tsmethod > GKYL_TIME_STEPPING_METHOD_DEFAULT &&
             tsmethod < GKYL_TIME_STEPPING_METHOD_COUNT ?
           &steppers[tsmethod] :
           NULL;
}

static void
gk_tinteg_check_sanity(gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_time_integ *inp)
{
  // Sanity checks.
#ifndef GKYL_HAVE_SUNDIALS
  if (inp->sundials.type != GKYL_GK_SUNDIALS_NONE) {
    gkyl_exit("SUNDIALS was requested but Gkeyll was built without it.");
  }
#endif
  if (inp->splitting_method != GKYL_OP_SPLITTING_LIE_TROTTER) {
    gkyl_exit("Time stepping supports only Lie-Trotter splitting; Strang is reserved.");
  }
  if (inp->num_methods < 0 || inp->num_methods > GKYL_TIME_STEPPING_TYPE_COUNT) {
    gkyl_exit("Invalid number of time-stepping methods.");
  }
}

void
gyrokinetic_tinteg_ops_init(gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_time_integ *inp)
{
  app->sundials = NULL;
  gk_tinteg_check_sanity(app, inp);

  uint64_t active_tstypes = 0;
  for (int i = 0; i < app->num_species; ++i) {
    active_tstypes |= app->species[i].rhs_tstypes;
  }
  if (active_tstypes & GKYL_TIME_STEPPING_TYPE_BIT(GKYL_TIME_STEPPING_TYPE_STS)) {
    gkyl_exit("STS time stepping is not implemented yet.");
  }

  enum gkyl_time_stepping_method tsmethod_explicit = GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3;
  enum gkyl_time_stepping_method method_by_tstype[GKYL_TIME_STEPPING_TYPE_COUNT] = {0};
  if (inp->num_methods) {
    uint64_t listed_tstypes = 0;
    for (int i = 0; i < inp->num_methods; ++i) {
      enum gkyl_time_stepping_method tsmethod = inp->stepping_methods[i];
      if (tsmethod == GKYL_TIME_STEPPING_METHOD_DEFAULT) {
        tsmethod = GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3;
      }
      enum gkyl_time_stepping_type tstype = gkyl_time_stepping_method_type(tsmethod);
      if (tstype == GKYL_TIME_STEPPING_TYPE_COUNT) {
        gkyl_exit("Invalid time-stepping method.");
      }
      uint64_t tstype_bit = GKYL_TIME_STEPPING_TYPE_BIT(tstype);
      if (listed_tstypes & tstype_bit) {
        gkyl_exit("Duplicate time-stepping type in the schedule.");
      }
      listed_tstypes |= tstype_bit;
      method_by_tstype[tstype] = tsmethod;
      if (tstype == GKYL_TIME_STEPPING_TYPE_EXPLICIT) {
        tsmethod_explicit = tsmethod;
      }
    }
    if (active_tstypes & ~listed_tstypes) {
      gkyl_exit("The time-stepping schedule omits an active operator type.");
    }
  } else {
    method_by_tstype[GKYL_TIME_STEPPING_TYPE_EXPLICIT] =
      GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3;
    method_by_tstype[GKYL_TIME_STEPPING_TYPE_IMPLICIT] =
      GKYL_TIME_STEPPING_METHOD_IMPLICIT_BACKWARD_EULER;
  }

  app->num_step_tsmethods = 0;
#ifdef GKYL_HAVE_SUNDIALS
  if (inp->sundials.type != GKYL_GK_SUNDIALS_NONE) {
    if (active_tstypes & ~GKYL_TIME_STEPPING_TYPE_BIT(GKYL_TIME_STEPPING_TYPE_EXPLICIT)) {
      gkyl_exit("SUNDIALS currently requires a single explicit SSP group.");
    }
    // SUNDIALS owns stage storage; method support is checked by its initializer.
    static const struct gk_time_stepper sundials_stepper = {
      .tstype = GKYL_TIME_STEPPING_TYPE_EXPLICIT,
      .can_reduce_dt = true,
      .num_buffers = 0,
      .update = gyrokinetic_update_sundials,
    };
    app->step_tsmethods[app->num_step_tsmethods++] = &sundials_stepper;
  } else
#endif
  {
    // Native Lie-Trotter advances explicit then implicit, regardless of input order.
    const enum gkyl_time_stepping_type order[] = {
      GKYL_TIME_STEPPING_TYPE_EXPLICIT, GKYL_TIME_STEPPING_TYPE_IMPLICIT
    };
    for (int i = 0; i < sizeof order / sizeof order[0]; ++i) {
      if (active_tstypes & GKYL_TIME_STEPPING_TYPE_BIT(order[i])) {
        const struct gk_time_stepper *stepper =
          gyrokinetic_tinteg_ops_get_stepper(method_by_tstype[order[i]]);
        if (!stepper || !stepper->step) {
          gkyl_exit("Requested method has no native time stepper; select SUNDIALS.");
        }
        app->step_tsmethods[app->num_step_tsmethods++] = stepper;
      }
    }
    // Preserve identity-step bookkeeping when no operator contributes a rate.
    if (!app->num_step_tsmethods) {
      app->step_tsmethods[app->num_step_tsmethods++] =
        gyrokinetic_tinteg_ops_get_stepper(GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3);
    }
  }

  if (app->num_step_tsmethods == 2) {
    if (app->step_tsmethods[1]->can_reduce_dt) {
      gkyl_exit(
        "Lie-Trotter requires an explicit method followed by a fixed-duration implicit method."
      );
    }
    app->update_func = gyrokinetic_update_lie_trotter;
  } else {
    app->update_func = app->step_tsmethods[0]->update;
  }

  gyrokinetic_tinteg_ops_alloc(app);
  for (int m = 0; m < app->num_step_tsmethods; ++m) {
    gyrokinetic_tinteg_ops_check_indices(app, 0, 1, app->step_tsmethods[m]->num_buffers, (int[]){2});
  }
  gyrokinetic_fdot_args_init(app);
#ifdef GKYL_HAVE_SUNDIALS
  if (inp->sundials.type != GKYL_GK_SUNDIALS_NONE) {
    gyrokinetic_sundials_init(app, &inp->sundials, tsmethod_explicit);
  }
#endif
}

void
gyrokinetic_tinteg_ops_pre_process_step(
  gkyl_gyrokinetic_app *app, double tcurr, struct gkyl_gyrokinetic_fdot_args *args
)
{
  gyrokinetic_tinteg_ops_bind(app, 0, 0, args);

  // Adapt sources using the previous accepted average rates.
  struct gkyl_array **rates[app->num_species];
  for (int i = 0; i < app->num_species; ++i) {
    rates[i] = app->species[i].step_moms.rate;
  }
  for (int i_char = 0; i_char < app->num_species_char; ++i_char) {
    int i = app->species_idx_char[i_char];
    struct gk_species *gks = &app->species[i];
    gk_species_source_adapt(app, gks, &gks->src, gks->lte.f_lte, rates, tcurr);
  }
  // Start a new whole-step integral without disturbing the previous accepted rates.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    gk_stepped_moms_clear(sm, sm->fstates[0], 0.0);
  }
  gyrokinetic_tinteg_ops_save_old_step_diagnostics(app, 1.0, args);
}

void
gyrokinetic_tinteg_ops_save_old_step_diagnostics(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_calc_integ_mom_dt(app, gks, args->fin[i], dt, gks->fdot_mom_old);
  }
  gk_field_calc_energy_dt(app, app->field, dt, true);
}

void
gyrokinetic_tinteg_ops_normalize_old_step_diagnostics(gkyl_gyrokinetic_app *app, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *sp = &app->species[i];
    for (int m = 0; m < sp->fdot_integ_moms.num; ++m) {
      gkyl_array_scale_range(sp->fdot_mom_old[m], 1.0 / dt, &app->local);
    }
  }
  app->stat.fdot_tm += gkyl_time_diff_now_sec(wst);
  gk_field_normalize_old_energy(app, app->field, dt);
}

void
gyrokinetic_tinteg_ops_save_new_step_diagnostics(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_calc_integ_mom_dt(app, gks, args->fout[i], dt, gks->fdot_mom_new);
  }
}

void
gyrokinetic_tinteg_ops_prepare_substep_init(gkyl_gyrokinetic_app *app)
{
  app->num_scale_before_field = app->num_scale_after_field = 0;

  int num_fixed_frac = 0;
  for (int i_char = 0; i_char < app->num_species_char; ++i_char) {
    int i = app->species_idx_char[i_char];
    struct gk_scaling *sca = &app->species[i].sca;
    if (sca->type == GKYL_GK_SPECIES_SCALING_FIXED_FRACTION) {
      int ref = sca->ref_species_idx;
      if (ref < 0 || ref >= app->num_species) {
        gkyl_exit("Fixed-fraction scaling requires an existing reference species.");
      }
      if (app->species[ref].sca.type == GKYL_GK_SPECIES_SCALING_BOLTZMANN ||
          app->species[ref].sca.type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
        gkyl_exit("Fixed-fraction cannot use Boltzmann or adiabatic species as reference.");
      }
      ++num_fixed_frac;
    } else if (sca->type == GKYL_GK_SPECIES_SCALING_BOLTZMANN ||
               sca->type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
      app->scale_after_field[app->num_scale_after_field++] = i;
    }
  }

  // Order fixed-fraction chains, with each reference preceding its dependents.
  bool ordered[GKYL_MAX_SPECIES] = {false};
  while (app->num_scale_before_field < num_fixed_frac) {
    int num_ordered = app->num_scale_before_field;
    for (int i_char = 0; i_char < app->num_species_char; ++i_char) {
      int i = app->species_idx_char[i_char];
      struct gk_scaling *sca = &app->species[i].sca;
      if (sca->type == GKYL_GK_SPECIES_SCALING_FIXED_FRACTION && !ordered[i]) {
        int ref = sca->ref_species_idx;
        if (app->species[ref].sca.type != GKYL_GK_SPECIES_SCALING_FIXED_FRACTION || ordered[ref]) {
          app->scale_before_field[app->num_scale_before_field++] = i;
          ordered[i] = true;
        }
      }
    }
    if (app->num_scale_before_field == num_ordered) {
      gkyl_exit("Fixed-fraction scaling references form a cycle.");
    }
  }
}

void
gyrokinetic_tinteg_ops_prepare_substep(
  gkyl_gyrokinetic_app *app, double t_end, double dt, int idx_buffer,
  struct gkyl_gyrokinetic_fdot_args *args
)
{
  // Use the supplied temporary moment fstate for scaling averages.
  // Accepted rates remain untouched until finalization.
  struct gkyl_array **rates[app->num_species];
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    assert(idx_buffer >= 0 && idx_buffer < sm->num_fstates);
    assert(!sm->num || sm->fstates[idx_buffer] != args->smom_out[i]);
    gk_stepped_moms_set(sm, sm->fstates[idx_buffer], 1.0 / dt, args->smom_out[i]);
    rates[i] = sm->fstates[idx_buffer];
  }
  // Fixed-fraction densities contribute to the field source.
  for (int n = 0; n < app->num_scale_before_field; ++n) {
    int i = app->scale_before_field[n];
    struct gk_species *gks = &app->species[i];
    gk_species_scaling_apply(app, gks, &gks->sca, args->fout, rates);
  }
  gyrokinetic_calc_field(app, t_end, (const struct gkyl_array **)args->fout);

  // Reconstruct field-dependent densities, then scale neutrals using prepared recycling data.
  for (int n = 0; n < app->num_scale_after_field; ++n) {
    int i = app->scale_after_field[n];
    struct gk_species *gks = &app->species[i];
    gk_species_scaling_apply(app, gks, &gks->sca, args->fout, rates);
  }
  for (int i_neut = 0; i_neut < app->num_species_neut; ++i_neut) {
    int i = app->species_idx_neut[i_neut];
    struct gk_species *gkns = &app->species[i];
    gk_species_scaling_apply(app, gkns, &gkns->sca, args->fout, rates);
  }
  gyrokinetic_apply_bc(app, t_end, args->fout);
}

void
gyrokinetic_tinteg_ops_post_process_step(
  gkyl_gyrokinetic_app *app, double t_end, double dt, int idx_out,
  struct gkyl_gyrokinetic_fdot_args *args
)
{
  gyrokinetic_tinteg_ops_publish(app, idx_out, args);
  gyrokinetic_tinteg_ops_normalize_old_step_diagnostics(app, dt);
  gyrokinetic_positivity_advance(app, 0, 0, args);
  gyrokinetic_tinteg_ops_prepare_substep(app, t_end, dt, 1, args);
  gyrokinetic_tinteg_ops_save_new_step_diagnostics(app, dt, args);
  gk_field_calc_energy_dt(app, app->field, dt, false);

  // Publish average rates only after acceptance, leaving integral states intact.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    gk_stepped_moms_set(sm, sm->rate, 1.0 / dt, args->smom_out[i]);
  }
}

double
gyrokinetic_tinteg_ops_dt_reduce(gkyl_gyrokinetic_app *app, double dt_local)
{
  struct timespec wtm = gkyl_wall_clock();
  double dt_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dt_local, &dt_global);
  app->stat.dfdt_dt_reduce_tm += gkyl_time_diff_now_sec(wtm);
  return dt_global;
}

void
gyrokinetic_tinteg_ops_dt_update(
  double dt_requested, double dt_bound, struct gkyl_update_status *status
)
{
  // Avoid retaking a step when the global bound is less than 1% below the request.
  double dt_max_rel_diff = 0.01;
  double dt_rel_diff = (dt_requested - dt_bound) / dt_requested;
  if (dt_rel_diff > 0 && dt_rel_diff < dt_max_rel_diff) {
    dt_bound = dt_requested;
  }
  status->dt_actual = fmin(dt_requested, dt_bound);
  status->dt_suggested = dt_bound;
}

void
gyrokinetic_tinteg_ops_step_f(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  // All species rates must be ready before advancing any state, including static aliases.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_step_f(gks, args->fout[i], dt, args->fin[i]);
    gk_stepped_moms_step_f(&gks->step_moms, args->smom_out[i], dt, args->smom_in[i]);
  }
}

void
gyrokinetic_tinteg_ops_forward_euler(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  enum gkyl_time_stepping_type tstype, struct gkyl_update_status *st
)
{
  struct timespec wst_fe = gkyl_wall_clock();
  // Take a forward Euler step with the suggested time-step dt. This may
  // not be the actual time-step taken. However, the function will never
  // take a time-step larger than dt even if it is allowed by
  // stability. The actual time-step and dt_suggested are returned in
  // the status object.
  app->stat.nfeuler += 1;

  // Compute the time rate of change of the distributions, df/dt.
  double dt_local = gyrokinetic_dfdt(app, tcurr, dt, fdot_args, tstype);
  double dt_global = gyrokinetic_tinteg_ops_dt_reduce(app, dt_local);
  gyrokinetic_tinteg_ops_dt_update(dt, dt_global, st);

  struct timespec wst = gkyl_wall_clock();

  gyrokinetic_tinteg_ops_step_f(app, st->dt_actual, fdot_args);

  app->stat.fwd_euler_step_f_tm += gkyl_time_diff_now_sec(wst);
  app->stat.fwd_euler_tm += gkyl_time_diff_now_sec(wst_fe);
}
