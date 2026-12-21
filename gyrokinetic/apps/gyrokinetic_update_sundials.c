#include <gkyl_gyrokinetic_priv.h>

#ifdef GKYL_HAVE_SUNDIALS

#include <gkyl_sundials_gk_priv.h>
#include <gkyl_sundials_gk_nvector_priv.h>
#include <nvector/nvector_manyvector.h>
#include <arkode/arkode_erkstep.h>
#include <arkode/arkode_lsrkstep.h>

// Bind by vector contents, including cloned RK states; no stage-index assumptions.
static void
gyrokinetic_sundials_bind(struct gk_sundials_tstepper *ss, N_Vector state, N_Vector rate)
{
  int idx_nvector = 0;
  for (int i = 0; i < ss->app->num_species; ++i) {
    struct gk_species *sp = &ss->app->species[i];
    if (sp->info.is_static) {
      ss->fdot_args.fin[i] = sp->f;
      ss->fdot_args.fout[i] = sp->fstates[1];
      for (int m = 0; m < sp->step_moms.num; ++m) {
        ss->fdot_args.smom_in[i][m] = sp->step_moms.fstates[0][m];
        ss->fdot_args.smom_out[i][m] = sp->step_moms.fstates[1][m];
      }
      continue;
    }
    ss->fdot_args.fin[i] =
      gkyl_sundials_gk_nvector_array(N_VGetSubvector_ManyVector(state, idx_nvector)->content);
    ss->fdot_args.fout[i] =
      gkyl_sundials_gk_nvector_array(N_VGetSubvector_ManyVector(rate, idx_nvector++)->content);
    for (int m = 0; m < sp->step_moms.num; ++m) {
      ss->fdot_args.smom_in[i][m] =
        gkyl_sundials_gk_nvector_array(N_VGetSubvector_ManyVector(state, idx_nvector)->content);
      ss->fdot_args.smom_out[i][m] =
        gkyl_sundials_gk_nvector_array(N_VGetSubvector_ManyVector(rate, idx_nvector++)->content);
    }
  }
}

// Preserve ordinary vector norms; encode the distribution-only error metric in weights.
static int
gyrokinetic_sundials_error_weights(N_Vector state, N_Vector weight, void *ctx)
{
  struct gk_sundials_tstepper *ss = ctx;
  int idx_nvector = 0;
  for (int i = 0; i < ss->app->num_species; ++i) {
    const struct gk_species *sp = &ss->app->species[i];
    if (sp->info.is_static) {
      continue;
    }
    struct sundials_gk_nvector *fin = N_VGetSubvector_ManyVector(state, idx_nvector)->content;
    struct sundials_gk_nvector *ewt = N_VGetSubvector_ManyVector(weight, idx_nvector++)->content;
    sundials_gk_error_weights(
      fin->array, ewt->array, &sp->local, sp->basis.num_basis, sp->basis.ndim,
      ss->error_norm_factor, ss->info.relative_tol, ss->info.absolute_tol
    );
    for (int m = 0; m < sp->step_moms.num; ++m) {
      N_VConst(0.0, N_VGetSubvector_ManyVector(weight, idx_nvector++));
    }
  }
  return 0;
}

static double
gyrokinetic_sundials_dfdt(struct gk_sundials_tstepper *ss, double t, N_Vector state, N_Vector rate)
{
  gyrokinetic_sundials_bind(ss, state, rate);
  // BCs update ghost cells in the otherwise read-only RHS input.
  gyrokinetic_calc_field_and_apply_bc(ss->app, t, (struct gkyl_array **)ss->fdot_args.fin);
  // A single complete explicit group uses the ordinary CFL/multiplier workflow.
  double dt_local =
    gyrokinetic_dfdt(ss->app, t, 0.0, &ss->fdot_args, GKYL_TIME_STEPPING_TYPE_EXPLICIT);
  double dt_fe = gyrokinetic_tinteg_ops_dt_reduce(ss->app, dt_local);
  if (!(dt_fe > 0.0) || !gkyl_is_dfinite(dt_fe)) {
    return dt_fe;
  }
  return dt_fe < DBL_MAX / ss->ssp_coeff ? ss->ssp_coeff * dt_fe : DBL_MAX;
}

static int
gyrokinetic_sundials_rhs(sunrealtype t, N_Vector state, N_Vector rate, void *ctx)
{
  struct gk_sundials_tstepper *ss = ctx;
  ss->dt_bound = gyrokinetic_sundials_dfdt(ss, t, state, rate);
  if (!(ss->dt_bound > 0.0) || !gkyl_is_dfinite(ss->dt_bound)) {
    return -1;
  }
  struct gkyl_update_status st = {0};
  double dt_trial = ss->dt;
  if (ss->info.adaptive && ARKodeGetCurrentStep(ss->arkode, &dt_trial) != ARK_SUCCESS) {
    return -1;
  }
  gyrokinetic_tinteg_ops_dt_update(dt_trial, ss->dt_bound, &st);
  ss->dt_bound = st.dt_suggested;
  if (st.dt_actual < dt_trial) {
    ss->cfl_retry = true;
    // Retry CFL failures in the app, not inside LSRKStep's recoverable-RHS loop.
    return -1;
  }
  return 0;
}

// The cap applies to this accepted step, not the controller's next-step suggestion.
// ONE_STEP returns immediately afterwards; no further step can cross the removed cap.
static int
gyrokinetic_sundials_end_trial(sunrealtype t, N_Vector state, long step, void *ctx)
{
  struct gk_sundials_tstepper *ss = ctx;
  return ARKodeClearStopTime(ss->arkode);
}

struct gkyl_update_status
gyrokinetic_update_sundials(gkyl_gyrokinetic_app *app, double dt0)
{
  struct gk_sundials_tstepper *ss = app->sundials;
  struct gkyl_update_status st = {0};
  if (!(dt0 > 0.0) || !gkyl_is_dfinite(dt0) || !gkyl_is_dfinite(app->tcurr + dt0)) {
    return st;
  }
  gyrokinetic_tinteg_ops_pre_process_step(app, app->tcurr, &app->fdot_args);
  if (!ss->num_nvectors) {
    st = (struct gkyl_update_status){.success = true, .dt_actual = dt0, .dt_suggested = dt0};
    gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + dt0, dt0, 0, &app->fdot_args);
    return st;
  }

  // Select the initial CFL cap before asking ARKODE to attempt one step.
  ss->cfl_retry = false;
  ss->dt_bound =
    gyrokinetic_sundials_dfdt(ss, app->tcurr, ss->state[0]->nvector, ss->state[1]->nvector);
  if (!(ss->dt_bound > 0.0) || !gkyl_is_dfinite(ss->dt_bound)) {
    goto failed;
  }
  gyrokinetic_tinteg_ops_dt_update(dt0, ss->dt_bound, &st);
  ss->dt = st.dt_actual;

  if (!ss->arkode) {
    int flag;
    if (ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2 ||
        ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3) {
      ss->arkode =
        ERKStepCreate(gyrokinetic_sundials_rhs, app->tcurr, ss->state[0]->nvector, ss->sungk->ctx);
      flag = ss->arkode ?
               ERKStepSetTableNum(
                 ss->arkode, ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2 ?
                               ARKODE_HEUN_EULER_2_1_2 :
                               ARKODE_SHU_OSHER_3_2_3
               ) :
               ARK_MEM_NULL;
    } else {
      ss->arkode = LSRKStepCreateSSP(
        gyrokinetic_sundials_rhs, app->tcurr, ss->state[0]->nvector, ss->sungk->ctx
      );
      ARKODE_LSRKMethodType method =
        ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_2 ?
          ARKODE_LSRK_SSP_S_2 :
          (ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_3 ? ARKODE_LSRK_SSP_S_3 :
                                                                           ARKODE_LSRK_SSP_10_4);
      flag = ss->arkode ? LSRKStepSetSSPMethod(ss->arkode, method) : ARK_MEM_NULL;
      if (flag == ARK_SUCCESS) {
        flag = LSRKStepSetNumSSPStages(ss->arkode, ss->info.num_stages);
      }
    }
    if (flag != ARK_SUCCESS || ARKodeSetUserData(ss->arkode, ss) != ARK_SUCCESS ||
        ARKodeSetInterpolantType(ss->arkode, ARK_INTERP_NONE) != ARK_SUCCESS ||
        (ss->info.adaptive &&
         (ARKodeWFtolerances(ss->arkode, gyrokinetic_sundials_error_weights) != ARK_SUCCESS ||
          ARKodeSetPostStepFn(ss->arkode, gyrokinetic_sundials_end_trial) != ARK_SUCCESS))) {
      // A later update must retry setup, not reuse a partially configured integrator.
      ARKodeFree(&ss->arkode);
      goto failed;
    }
  }

  // Reset imports IC/restart data, corrected accepted states, and zeroed moment integrals.
  // Unlike ReInit it preserves the integrator's accumulated statistics.
  for (int retry = 0; retry < 100; ++retry) {
    if (!(ss->dt > 0.0) || app->tcurr + ss->dt == app->tcurr) {
      break;
    }
    ss->cfl_retry = false;
    if (ARKodeReset(ss->arkode, app->tcurr, ss->state[0]->nvector) != ARK_SUCCESS ||
        ARKodeSetStopTime(ss->arkode, app->tcurr + ss->dt) != ARK_SUCCESS) {
      break;
    }
    if (ss->info.adaptive) {
      double dt_init = ss->dt_next > 0.0 ? GKYL_MIN2(ss->dt, ss->dt_next) : ss->dt;
      if (ARKodeSetFixedStep(ss->arkode, 0.0) != ARK_SUCCESS ||
          ARKodeSetInitStep(ss->arkode, dt_init) != ARK_SUCCESS ||
          ARKodeSetMaxStep(ss->arkode, ss->dt_bound) != ARK_SUCCESS) {
        break;
      }
    } else if (ARKodeSetFixedStep(ss->arkode, ss->dt) != ARK_SUCCESS) {
      break;
    }
    sunrealtype t_end = app->tcurr;
    int flag =
      ARKodeEvolve(ss->arkode, app->tcurr + ss->dt, ss->state[1]->nvector, &t_end, ARK_ONE_STEP);
    if ((flag == ARK_SUCCESS || flag == ARK_TSTOP_RETURN) && !ss->cfl_retry) {
      double dt_actual = ss->info.adaptive ? t_end - app->tcurr : ss->dt;
      double dt_suggested = ss->dt_bound;
      if (ss->info.adaptive) {
        if (ARKodeGetCurrentStep(ss->arkode, &ss->dt_next) != ARK_SUCCESS) {
          goto failed;
        }
        dt_suggested = GKYL_MIN2(dt_suggested, ss->dt_next);
      }
      st = (struct gkyl_update_status){
        .success = true,
        .dt_actual = dt_actual,
        .dt_suggested = dt_suggested,
      };
      gyrokinetic_tinteg_ops_post_process_step(
        app, app->tcurr + dt_actual, dt_actual, 1, &app->fdot_args
      );
      return st;
    }
    if (!ss->cfl_retry || (flag != ARK_RHSFUNC_FAIL && flag != ARK_UNREC_RHSFUNC_ERR)) {
      break;
    }
    // Consume the expected callback error before resetting and retrying.
    SUNContext_GetLastError(ss->sungk->ctx);
    ss->num_cfl_retries++;
    ss->dt = ss->dt_bound;
  }

failed:
  ss->cfl_retry = false;
  gyrokinetic_tinteg_ops_bind(app, 0, 0, &app->fdot_args);
  gyrokinetic_calc_field(app, app->tcurr, app->fdot_args.fin);
  // Accepted distributions/rates are unchanged, and the app must not advance its time.
  return (struct gkyl_update_status){.dt_suggested = ss->dt_bound};
}

#endif
