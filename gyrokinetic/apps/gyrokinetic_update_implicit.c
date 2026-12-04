#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_update_implicit(gkyl_gyrokinetic_app *app, double dt)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tinteg_ops_bind(app, 0, 0, args);
  gyrokinetic_tinteg_ops_pre_process_step(app, app->tcurr, args);
  gyrokinetic_tinteg_ops_save_old_step_diagnostics(app, 1.0, args);

  struct gkyl_update_status st = app->step_methods[0]->step(app, app->tcurr, dt, 0, 1, NULL);
  if (st.success) {
    gyrokinetic_tinteg_ops_publish(app, 1, args);
    gyrokinetic_tinteg_ops_normalize_old_step_diagnostics(app, st.dt_actual);
    gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, args);
  }
  return st;
}
