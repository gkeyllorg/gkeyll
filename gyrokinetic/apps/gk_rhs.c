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
  const char *module_name, bool enabled, enum gkyl_time_stepping_type method, unsigned supported,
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

  const struct gk_time_stepper *stepper = gyrokinetic_tint_ops_get_stepper(method);

  if (!stepper || !stepper->step || !(supported & stepper->eval_type)) {
    const char *name = stepper ? gkyl_time_stepping_type_strs[method] : "invalid";
    char message[256];
    snprintf(
      message, sizeof message, "Species '%s': %s does not support time-stepping method %s (%d).",
      species_name, module_name, name, method
    );
    gkyl_exit(message);
  }
  // A NULL callback keeps the module available for moments without contributing to df/dt.
  if (advance) {
    op->methods = GKYL_TIME_STEPPING_TYPE_BIT(method);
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
  uint64_t selected_methods = methods & op->methods;
  for (int method = 0; method < GKYL_TIME_STEPPING_TYPE_COUNT; ++method) {
    if (selected_methods & GKYL_TIME_STEPPING_TYPE_BIT(method)) {
      op->advance[method](app, op, args, dt, cflrate);
    }
  }
}

void
gk_rhs_init(gkyl_gyrokinetic_app *app)
{
  for (int i_char = 0; i_char < app->num_species_char; ++i_char) {
    int i = app->species_idx_char[i_char];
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
          (gks->rhs_methods & GKYL_TIME_STEPPING_TYPE_BIT(m)) &&
          gyrokinetic_tint_ops_get_stepper(m)->eval_type == GK_RHS_EVAL_RATE) {
        gks->cflrate_method[m] = mkarr(app->use_gpu, 1, gks->local_ext.volume);
      }
    }
  }
  // Neutrals follow the same setup, with their own operators and ordinary sources.
  for (int i_neut = 0; i_neut < app->num_species_neut; ++i_neut) {
    int i = app->species_idx_neut[i_neut];
    struct gk_species *gkns = &app->species[i];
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
      if (!gkns->info.is_static && (gkns->rhs_methods & GKYL_TIME_STEPPING_TYPE_BIT(m)) &&
          gyrokinetic_tint_ops_get_stepper(m)->eval_type == GK_RHS_EVAL_RATE) {
        gkns->cflrate_method[m] = mkarr(app->use_gpu, 1, gkns->local_ext.volume);
      }
    }
  }
}
