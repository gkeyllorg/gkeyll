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

  struct gk_sundials_tstepper *ss = gkyl_malloc(sizeof *ss);
  *ss = (struct gk_sundials_tstepper){
    .type = inp->type,
    .app = app,
    .info = *inp,
    .tsmethod = tsmethod,
  };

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
  if (ss->info.print_arkode_stats && ss->erk && rank == 0) {
    ARKodePrintAllStats(ss->erk, stdout, SUN_OUTPUTFORMAT_TABLE);
    printf("SUNDIALS CFL retries: %ld\n", ss->num_cfl_retries);
  }
  ARKodeFree(&ss->erk);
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
