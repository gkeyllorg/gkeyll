#include <gkyl_gyrokinetic_priv.h>

#ifdef GKYL_HAVE_SUNDIALS

#include <gkyl_sundials_gk_priv.h>
#include <gkyl_sundials_gk_nvector_priv.h>
#include <nvector/nvector_manyvector.h>
#include <arkode/arkode_erkstep.h>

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

static double
gyrokinetic_sundials_dfdt(struct gk_sundials_tstepper *ss, double t, N_Vector state, N_Vector rate)
{
  gyrokinetic_sundials_bind(ss, state, rate);
  // BCs update ghost cells in the otherwise read-only RHS input.
  gyrokinetic_calc_field_and_apply_bc(ss->app, t, (struct gkyl_array **)ss->fdot_args.fin);
  // A single complete explicit group uses the ordinary CFL/multiplier workflow.
  double dt_local =
    gyrokinetic_dfdt(ss->app, t, 0.0, &ss->fdot_args, GKYL_TIME_STEPPING_TYPE_EXPLICIT);
  return gyrokinetic_tinteg_ops_dt_reduce(ss->app, dt_local);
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
  gyrokinetic_tinteg_ops_dt_update(ss->dt, ss->dt_bound, &st);
  ss->dt_bound = st.dt_suggested;
  if (st.dt_actual < ss->dt) {
    ss->cfl_retry = true;
    return 1;
  }
  return 0;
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

  // Select the initial CFL cap before asking ERKStep to take a fixed-duration trial.
  ss->cfl_retry = false;
  ss->dt_bound =
    gyrokinetic_sundials_dfdt(ss, app->tcurr, ss->state[0]->nvector, ss->state[1]->nvector);
  if (!(ss->dt_bound > 0.0) || !gkyl_is_dfinite(ss->dt_bound)) {
    goto failed;
  }
  gyrokinetic_tinteg_ops_dt_update(dt0, ss->dt_bound, &st);
  ss->dt = st.dt_actual;

  if (!ss->erk) {
    ss->erk =
      ERKStepCreate(gyrokinetic_sundials_rhs, app->tcurr, ss->state[0]->nvector, ss->sungk->ctx);
    if (!ss->erk || ARKodeSetUserData(ss->erk, ss) != ARK_SUCCESS ||
        ERKStepSetTableNum(
          ss->erk, ss->tsmethod == GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2 ?
                     ARKODE_HEUN_EULER_2_1_2 :
                     ARKODE_SHU_OSHER_3_2_3
        ) != ARK_SUCCESS ||
        ARKodeSetInterpolantType(ss->erk, ARK_INTERP_NONE) != ARK_SUCCESS) {
      // A later update must retry setup, not reuse a partially configured integrator.
      ARKodeFree(&ss->erk);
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
    if (ARKodeReset(ss->erk, app->tcurr, ss->state[0]->nvector) != ARK_SUCCESS ||
        ARKodeSetFixedStep(ss->erk, ss->dt) != ARK_SUCCESS ||
        ARKodeSetStopTime(ss->erk, app->tcurr + ss->dt) != ARK_SUCCESS) {
      break;
    }
    sunrealtype t_end = app->tcurr;
    int flag =
      ARKodeEvolve(ss->erk, app->tcurr + ss->dt, ss->state[1]->nvector, &t_end, ARK_ONE_STEP);
    if ((flag == ARK_SUCCESS || flag == ARK_TSTOP_RETURN) && !ss->cfl_retry) {
      st = (struct gkyl_update_status){
        .success = true,
        .dt_actual = ss->dt,
        .dt_suggested = ss->dt_bound,
      };
      gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + ss->dt, ss->dt, 1, &app->fdot_args);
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
