#include <gkyl_gyrokinetic_priv.h>

#ifdef GKYL_HAVE_SUNDIALS

#include <gkyl_sundials_gk_priv.h>
#include <gkyl_sundials_gk_nvector_priv.h>
#include <arkode/arkode_erkstep.h>
#include <sundials/sundials_errors.h>

// CFL rejection is an expected outer retry; retain SUNDIALS logging for other errors.
static void
gyrokinetic_sundials_error(
  int line, const char *func, const char *file, const char *msg, SUNErrCode code, void *ctx,
  SUNContext sunctx
)
{
  struct gk_sundials_tstepper *ss = ctx;
  if (!ss->cfl_retry) {
    SUNLogErrHandlerFn(line, func, file, msg, code, NULL, sunctx);
  }
}

void
gyrokinetic_sundials_init(
  gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_sundials *inp,
  enum gkyl_time_stepping_method tsmethod
)
{
  if (inp->type != GKYL_GK_SUNDIALS_STANDARD || app->is_multib) {
    gkyl_exit("SUNDIALS STANDARD currently supports only single-block apps.");
  }
  if (inp->write_dom_eig) {
    gkyl_exit("Dominant-eigenvalue diagnostics require an STS method (not implemented yet).");
  }

  if (inp->num_stages < 0 || !gkyl_is_dfinite(inp->relative_tol) ||
      !gkyl_is_dfinite(inp->absolute_tol) || inp->relative_tol < 0 || inp->absolute_tol < 0) {
    gkyl_exit("SUNDIALS tolerances must be finite and nonnegative; num_stages cannot be negative.");
  }
  int stages = inp->num_stages;
  double ssp_coeff = 1.0;
  switch (tsmethod) {
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3:
      if (stages) {
        gkyl_exit("num_stages is only used by LSRK SSP methods.");
      }
      break;
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_2:
      stages = stages ? stages : 2;
      if (stages < 2) {
        gkyl_exit("SSP(s,2) requires at least two stages.");
      }
      ssp_coeff = stages - 1;
      break;
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_3: {
      stages = stages ? stages : 4;
      int root = (int)sqrt(stages);
      if (stages < 4 || root * root != stages) {
        gkyl_exit("SSP(s,3) requires a square stage count of at least four.");
      }
      ssp_coeff = stages - root;
      break;
    }
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_10_4:
      stages = stages ? stages : 10;
      if (stages != 10) {
        gkyl_exit("SSP(10,4) requires ten stages.");
      }
      ssp_coeff = 6.0;
      break;
    default:
      gkyl_exit("Unsupported SUNDIALS SSP method.");
  }

  struct gk_sundials_tstepper *ss = gkyl_malloc(sizeof *ss);
  *ss = (struct gk_sundials_tstepper){
    .type = inp->type,
    .app = app,
    .info = *inp,
    .tsmethod = tsmethod,
    .ssp_coeff = ssp_coeff,
  };

  ss->info.num_stages = stages;
  ss->info.relative_tol = inp->relative_tol ? inp->relative_tol : 1e-4;
  ss->info.absolute_tol = inp->absolute_tol ? inp->absolute_tol : 1e-10;
  app->sundials = ss;
  ss->sungk = gkyl_sundials_gk_new();

  if (!ss->sungk) {
    gkyl_exit("Could not create the gyrokinetic SUNDIALS context.");
  }
  SUNContext_ClearErrHandlers(ss->sungk->ctx);
  SUNContext_PushErrHandler(ss->sungk->ctx, gyrokinetic_sundials_error, ss);

  // Own only pointer tables; callback vectors own the state and rate arrays.
  struct gkyl_gyrokinetic_fdot_args *args = &ss->fdot_args;
  args->num_species = app->num_species;
  size_t ns = app->num_species;
  args->fin = ns ? gkyl_calloc(ns, sizeof *args->fin) : NULL;
  args->fout = ns ? gkyl_calloc(ns, sizeof *args->fout) : NULL;
  args->smom_in = ns ? gkyl_calloc(ns, sizeof *args->smom_in) : NULL;
  args->smom_out = ns ? gkyl_calloc(ns, sizeof *args->smom_out) : NULL;
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *sp = &app->species[i];
    ss->fdot_args.smom_in[i] =
      sp->step_moms.num ? gkyl_malloc(sp->step_moms.num * sizeof(struct gkyl_array *)) : NULL;
    ss->fdot_args.smom_out[i] =
      sp->step_moms.num ? gkyl_malloc(sp->step_moms.num * sizeof(struct gkyl_array *)) : NULL;
    if (!sp->info.is_static) {
      ss->num_nvectors += 1 + sp->step_moms.num;
    }
  }
  if (!ss->num_nvectors) {
    return; // All-static apps need only whole-step bookkeeping.
  }
  double num_cell_fields = 0.0;
  for (int fsi = 0; fsi < 2; ++fsi) {
    ss->nvectors[fsi] = gkyl_malloc(ss->num_nvectors * sizeof *ss->nvectors[fsi]);
    int idx_nvector = 0;
    for (int i = 0; i < app->num_species; ++i) {
      struct gk_species *sp = &app->species[i];
      if (sp->info.is_static) {
        continue;
      }
      struct sundials_gk_nvector *vec =
        gkyl_sundials_gk_nvector_new(ss->sungk, sp->fstates[fsi], &sp->local, sp->comm);
      if (!vec) {
        gkyl_exit("Could not create a SUNDIALS distribution vector.");
      }
      ss->nvectors[fsi][idx_nvector++] = vec;
      if (fsi == 0) {
        num_cell_fields += (double)vec->global_length / sp->basis.num_basis;
      }
      for (int m = 0; m < sp->step_moms.num; ++m) {
        vec = gkyl_sundials_gk_nvector_new(
          ss->sungk, sp->step_moms.fstates[fsi][m], sp->step_moms.range[m], app->comm
        );
        if (!vec) {
          gkyl_exit("Could not create a SUNDIALS moment vector.");
        }
        ss->nvectors[fsi][idx_nvector++] = vec;
      }
    }
    ss->state[fsi] =
      gkyl_sundials_gk_nvector_many_new(ss->sungk, ss->num_nvectors, ss->nvectors[fsi]);
    if (!ss->state[fsi]) {
      gkyl_exit("Could not create the SUNDIALS composite state.");
    }
  }
  ss->error_norm_factor = (double)N_VGetLength(ss->state[0]->nvector) / num_cell_fields;
}

void
gyrokinetic_sundials_release(gkyl_gyrokinetic_app *app)
{
  struct gk_sundials_tstepper *ss = app->sundials;
  if (!ss) {
    return;
  }
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (ss->info.print_arkode_stats && ss->arkode && rank == 0) {
    ARKodePrintAllStats(ss->arkode, stdout, SUN_OUTPUTFORMAT_TABLE);
    printf("SUNDIALS CFL retries: %ld\n", ss->num_cfl_retries);
  }
  ARKodeFree(&ss->arkode);
  for (int fsi = 0; fsi < 2; ++fsi) {
    gkyl_sundials_gk_nvector_release(ss->state[fsi]);
    for (int idx_nvector = 0; idx_nvector < ss->num_nvectors; ++idx_nvector) {
      gkyl_sundials_gk_nvector_release(ss->nvectors[fsi][idx_nvector]);
    }
    gkyl_free(ss->nvectors[fsi]);
  }
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_free(ss->fdot_args.smom_in[i]);
    gkyl_free(ss->fdot_args.smom_out[i]);
  }
  gkyl_free(ss->fdot_args.fin);
  gkyl_free(ss->fdot_args.fout);
  gkyl_free(ss->fdot_args.smom_in);
  gkyl_free(ss->fdot_args.smom_out);
  gkyl_sundials_gk_release(ss->sungk);
}
#endif
