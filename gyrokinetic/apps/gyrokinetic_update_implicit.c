#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_update_implicit(gkyl_gyrokinetic_app *app, double dt)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  // Initial diagnostics must use the app-owned state, not a previous trial buffer.
  for (int i = 0; i < app->num_species; ++i) {
    args->fin[i] = app->species[i].f;
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    args->fin_neut[i] = app->neut_species[i].f;
  }
  gyrokinetic_tint_ops_pre_process_step(app, app->tcurr, args);
  gyrokinetic_tint_ops_save_old_step_diagnostics(app, dt, args);

  struct gkyl_update_status st = app->step_methods[0]->step(app, app->tcurr, dt);
  if (st.success) {
    gyrokinetic_tint_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, args);
  }
  return st;
}
