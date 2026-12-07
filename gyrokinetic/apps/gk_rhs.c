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

  const struct gk_time_stepper *stepper = gyrokinetic_tinteg_ops_get_stepper(method);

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
  // Honor species exclusions even for sources dispatched outside the species RHS.
  uint64_t selected_methods = methods & op->methods & app->species[op->species_idx].rhs_methods;
  for (int method = 0; method < GKYL_TIME_STEPPING_TYPE_COUNT; ++method) {
    if (selected_methods & GKYL_TIME_STEPPING_TYPE_BIT(method)) {
      op->advance[method](app, op, args, dt, cflrate);
    }
  }
}

// Keep contributing operators in their numerical accumulation order.
static void
gk_rhs_register_species(struct gk_species *gks, int num_ops, struct gk_rhs_operator **ops)
{
  assert(num_ops <= sizeof gks->rhs_ops / sizeof gks->rhs_ops[0]);
  gks->num_rhs_ops = 0;
  gks->rhs_methods = 0;
  for (int k = 0; k < num_ops; ++k) {
    if (ops[k]->methods) {
      gks->rhs_ops[gks->num_rhs_ops++] = ops[k];
      gks->rhs_methods |= ops[k]->methods;
    }
  }
}

void
gk_rhs_init(gkyl_gyrokinetic_app *app)
{
  // Only inspect resources belonging to the species' active model.
  for (int i_char = 0; i_char < app->num_species_char; ++i_char) {
    struct gk_species *gks = &app->species[app->species_idx_char[i_char]];
    struct gk_rhs_operator *ops[] = {&gks->collisionless.rhs_op, &gks->damping.rhs_op,
                                     &gks->lbo.rhs_op,           &gks->bgk.rhs_op,
                                     &gks->anom_diff.rhs_op,     &gks->rad.rhs_op,
                                     &gks->react.rhs_op,         &gks->react_neut.rhs_op,
                                     &gks->bgk_src.rhs_op};
    gk_rhs_register_species(gks, sizeof ops / sizeof ops[0], ops);
    for (int k = 0; k < app->eirene->info.num_coupling_species; ++k) {
      if (app->eirene->coupling_species[k] == gks) {
        gks->rhs_methods |= app->eirene->bgk_src[k].rhs_op.methods;
      }
    }
  }
  for (int i_neut = 0; i_neut < app->num_species_neut; ++i_neut) {
    struct gk_species *gks = &app->species[app->species_idx_neut[i_neut]];
    struct gk_rhs_operator *ops[] = {
      &gks->collisionless.rhs_op, &gks->bgk.rhs_op, &gks->react_neut.rhs_op, &gks->sca.rhs_op
    };
    gk_rhs_register_species(gks, sizeof ops / sizeof ops[0], ops);
  }
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    // Ordinary sources run after the registered operators.
    gks->rhs_methods |= gks->src.rhs_op.methods;
    if (gks->info.is_static) {
      gks->rhs_methods = 0;
    }
    // Charged fluids have no CFL operator; dynamic neutrals retain their CFL storage.
    bool has_cfl = !gks->info.is_static && (!gks->is_fluid || gks->info.charge == 0.0);
    for (int m = 0; m < GKYL_TIME_STEPPING_TYPE_COUNT; ++m) {
      gks->cflrate_method[m] = NULL;
      if (has_cfl && (gks->rhs_methods & GKYL_TIME_STEPPING_TYPE_BIT(m)) &&
          gyrokinetic_tinteg_ops_get_stepper(m)->eval_type == GK_RHS_EVAL_RATE) {
        gks->cflrate_method[m] = mkarr(app->use_gpu, 1, gks->local_ext.volume);
      }
    }
  }
}
