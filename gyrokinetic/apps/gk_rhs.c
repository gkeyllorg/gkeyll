#include <gkyl_gyrokinetic_priv.h>

static void
gk_rhs_disabled(
  gkyl_gyrokinetic_app *app, struct gk_rhs_operator *op,
  const struct gkyl_gyrokinetic_fdot_args *args, double dt, struct gkyl_array *cflrate
)
{
}

void
gk_rhs_operator_init(
  struct gk_rhs_operator *op, void *ctx, int species_idx, const char *species_name,
  const char *module_name, bool enabled, enum gkyl_time_stepping_type method, uint64_t supported,
  void (*advance)(gkyl_gyrokinetic_app *, struct gk_rhs_operator *, const struct gkyl_gyrokinetic_fdot_args *, double, struct gkyl_array *)
)
{
  *op = (struct gk_rhs_operator){.ctx = ctx, .species_idx = species_idx};
  // Start with no contributions; disabled physics ignores its unused method setting.
  for (int m = 0; m < GKYL_TIME_STEPPING_TYPE_COUNT; ++m) {
    op->advance[m] = gk_rhs_disabled;
  }
  if (!enabled) {
    return;
  }
  if (method < 0 || method >= GKYL_TIME_STEPPING_TYPE_COUNT ||
      !(supported & GK_TIME_METHOD_BIT(method))) {
    const char *names[GKYL_TIME_STEPPING_TYPE_COUNT] = {
      [GKYL_TIME_STEPPING_TYPE_RKSSP_3_3] = "RKSSP_3_3",
      [GKYL_TIME_STEPPING_TYPE_IMPLICIT] = "IMPLICIT",
      [GKYL_TIME_STEPPING_TYPE_RKC_2] = "RKC_2",
      [GKYL_TIME_STEPPING_NONE] = "NONE",
    };
    const char *name = method >= 0 && method < GKYL_TIME_STEPPING_TYPE_COUNT && names[method] ?
                         names[method] :
                         "invalid";
    char message[256];
    snprintf(
      message, sizeof message, "Species '%s': %s does not support time-stepping method %s (%d).",
      species_name, module_name, name, method
    );
    gkyl_exit(message);
  }
  // A NULL callback keeps the module available for moments without contributing to df/dt.
  if (advance) {
    op->methods = GK_TIME_METHOD_BIT(method);
    op->advance[method] = advance;
  }
}

void
gk_rhs_operator_advance(
  gkyl_gyrokinetic_app *app, struct gk_rhs_operator *op,
  const struct gkyl_gyrokinetic_fdot_args *args, uint64_t methods, double dt,
  struct gkyl_array *cflrate
)
{
  // Run only callbacks belonging to both the requested groups and this operator.
  uint64_t selected = methods & op->methods;
  for (int method = 0; method < GKYL_TIME_STEPPING_TYPE_COUNT; ++method) {
    if (selected & GK_TIME_METHOD_BIT(method)) {
      op->advance[method](app, op, args, dt, cflrate);
    }
  }
}

void
gk_rhs_init(gkyl_gyrokinetic_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    struct gk_rhs_operator *ops[] = {&gks->collisionless.rhs_op, &gks->damping.rhs_op,
                                     &gks->lbo.rhs_op,           &gks->bgk.rhs_op,
                                     &gks->anom_diff.rhs_op,     &gks->rad.rhs_op,
                                     &gks->react.rhs_op,         &gks->react_neut.rhs_op,
                                     &gks->bgk_src.rhs_op};
    // Keep contributing operators and collect the methods needed by this species.
    gks->num_rhs_ops = 0;
    gks->rhs_methods = 0;
    for (int k = 0; k < sizeof ops / sizeof ops[0]; ++k) {
      if (ops[k]->methods) {
        gks->rhs_ops[gks->num_rhs_ops++] = ops[k];
        gks->rhs_methods |= ops[k]->methods;
      }
    }
    // Ordinary and EIRENE sources run separately; include their methods in the species mask.
    gks->rhs_methods |= gks->src.rhs_op.methods;
    for (int k = 0; k < app->eirene->info.num_coupling_species; ++k) {
      if (app->eirene->coupling_species[k] == gks) {
        gks->rhs_methods |= app->eirene->bgk_src[k].rhs_op.methods;
      }
    }
    if (gks->info.is_static) {
      gks->rhs_methods = 0;
    }
    // Allocate CFL buffers only for active explicit groups with kinetic evolution.
    for (int m = 0; m < GKYL_TIME_STEPPING_TYPE_COUNT; ++m) {
      gks->cflrate_method[m] = NULL;
      if (!gks->info.is_static && !gks->is_fluid &&
          (gks->rhs_methods & GK_TIME_EXPLICIT_METHODS & GK_TIME_METHOD_BIT(m))) {
        gks->cflrate_method[m] = mkarr(app->use_gpu, 1, gks->local_ext.volume);
      }
    }
  }
  // Neutrals follow the same setup, with their own operators and ordinary sources.
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    struct gk_rhs_operator *ops[] = {
      &gkns->collisionless.rhs_op, &gkns->bgk.rhs_op, &gkns->react_neut.rhs_op, &gkns->sca.rhs_op
    };
    gkns->num_rhs_ops = 0;
    gkns->rhs_methods = 0;
    for (int k = 0; k < sizeof ops / sizeof ops[0]; ++k) {
      if (ops[k]->methods) {
        gkns->rhs_ops[gkns->num_rhs_ops++] = ops[k];
        gkns->rhs_methods |= ops[k]->methods;
      }
    }
    gkns->rhs_methods |= gkns->src.rhs_op.methods;
    if (gkns->info.is_static) {
      gkns->rhs_methods = 0;
    }
    for (int m = 0; m < GKYL_TIME_STEPPING_TYPE_COUNT; ++m) {
      gkns->cflrate_method[m] = NULL;
      if (!gkns->info.is_static &&
          (gkns->rhs_methods & GK_TIME_EXPLICIT_METHODS & GK_TIME_METHOD_BIT(m))) {
        gkns->cflrate_method[m] = mkarr(app->use_gpu, 1, gkns->local_ext.volume);
      }
    }
  }
}
