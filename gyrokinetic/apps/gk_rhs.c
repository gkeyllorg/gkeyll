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
  const char *module_name, bool enabled, enum gkyl_time_stepping_type tstype_inp,
  unsigned supported_tstypes,
  void (*advance)(gkyl_gyrokinetic_app *, struct gk_rhs_operator *, const struct gkyl_gyrokinetic_fdot_args *, double, struct gkyl_array *)
)
{
  *op = (struct gk_rhs_operator){
    .ctx = ctx,
    .species_idx = species_idx,
    .supported_tstypes = supported_tstypes,
  };
  // Start with no contributions; disabled physics ignores its unused type setting.
  for (int tstype = 0; tstype < GKYL_TIME_STEPPING_TYPE_COUNT; ++tstype) {
    op->advance[tstype] = gk_rhs_disabled;
  }
  if (!enabled) {
    return;
  }

  enum gkyl_time_stepping_type tstype = gkyl_time_stepping_type_resolve(tstype_inp);
  if (tstype <= GKYL_TIME_STEPPING_TYPE_DEFAULT || tstype >= GKYL_TIME_STEPPING_TYPE_COUNT ||
      !(supported_tstypes & GKYL_TIME_STEPPING_TYPE_BIT(tstype))) {
    const char *name = tstype_inp >= 0 && tstype_inp < GKYL_TIME_STEPPING_TYPE_COUNT ?
                         gkyl_time_stepping_type_strs[tstype_inp] :
                         "invalid";
    char message[256];
    snprintf(
      message, sizeof message, "Species '%s': %s does not support time-stepping type %s (%d).",
      species_name, module_name, name, tstype_inp
    );
    gkyl_exit(message);
  }
  // A NULL callback keeps the module available for moments without contributing to df/dt.
  if (advance) {
    op->tstypes = GKYL_TIME_STEPPING_TYPE_BIT(tstype);
    op->advance[tstype] = advance;
  }
}

void
gk_rhs_operator_advance(
  gkyl_gyrokinetic_app *app, struct gk_rhs_operator *op,
  const struct gkyl_gyrokinetic_fdot_args *args, uint64_t tstypes, double dt,
  struct gkyl_array *cflrate
)
{
  // Honor species exclusions even for sources dispatched outside the species RHS.
  uint64_t selected_tstypes = tstypes & op->tstypes & app->species[op->species_idx].rhs_tstypes;
  for (int tstype = 0; tstype < GKYL_TIME_STEPPING_TYPE_COUNT; ++tstype) {
    if (selected_tstypes & GKYL_TIME_STEPPING_TYPE_BIT(tstype)) {
      op->advance[tstype](app, op, args, dt, cflrate);
    }
  }
}

// Keep contributing operators in their numerical accumulation order.
static void
gk_rhs_register_species(struct gk_species *gks, int num_ops, struct gk_rhs_operator **ops)
{
  assert(num_ops <= sizeof gks->rhs_ops / sizeof gks->rhs_ops[0]);
  gks->num_rhs_ops = 0;
  gks->rhs_tstypes = 0;
  for (int k = 0; k < num_ops; ++k) {
    if (ops[k]->tstypes) {
      gks->rhs_ops[gks->num_rhs_ops++] = ops[k];
      gks->rhs_tstypes |= ops[k]->tstypes;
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
        gks->rhs_tstypes |= app->eirene->bgk_src[k].rhs_op.tstypes;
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
    gks->rhs_tstypes |= gks->src.rhs_op.tstypes;
    if (gks->info.is_static) {
      gks->rhs_tstypes = 0;
    }
    // Charged fluids have no CFL operator; dynamic neutrals retain their CFL storage.
    bool has_cfl = !gks->info.is_static && (!gks->is_fluid || gks->info.charge == 0.0);
    for (int tstype = 0; tstype < GKYL_TIME_STEPPING_TYPE_COUNT; ++tstype) {
      gks->cflrate_tstype[tstype] = NULL;
      if (has_cfl && (gks->rhs_tstypes & GKYL_TIME_STEPPING_TYPE_BIT(tstype)) &&
          tstype != GKYL_TIME_STEPPING_TYPE_IMPLICIT) {
        gks->cflrate_tstype[tstype] = mkarr(app->use_gpu, 1, gks->local_ext.volume);
      }
    }
  }
}
