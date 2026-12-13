#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_update_implicit(gkyl_gyrokinetic_app *app, double dt)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tinteg_ops_pre_process_step(app, app->tcurr, args);

  struct gkyl_update_status st = app->step_tsmethods[0]->step(app, app->tcurr, dt, 0, 1, NULL);

  if (st.success) {
    gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, 1, args);
  }
  return st;
}
