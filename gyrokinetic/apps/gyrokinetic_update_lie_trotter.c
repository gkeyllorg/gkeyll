#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_update_lie_trotter(gkyl_gyrokinetic_app *app, double dt0)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tinteg_ops_bind(app, 0, 0, args);
  gyrokinetic_tinteg_ops_pre_process_step(app, app->tcurr, args);

  gyrokinetic_tinteg_ops_save_old_step_diagnostics(app, 1.0, args);

  struct gkyl_update_status st = app->step_methods[0]->step(app, app->tcurr, dt0, 0, 1, (int[]){2});

  if (!st.success) {
    return st;
  }

  gyrokinetic_tinteg_ops_publish(app, 1, args);

  // Prepare the constrained explicit state for the implicit substep.
  gyrokinetic_tinteg_ops_prepare_substep(app, app->tcurr + st.dt_actual, st.dt_actual, 1, args);

  // Use the accepted explicit timestep for the implicit substep.
  struct gkyl_update_status second =
    app->step_methods[1]->step(app, app->tcurr, st.dt_actual, 0, 1, NULL);

  // Later callbacks must honor the accepted duration: composition rollback is not implemented.
  if (!second.success || second.dt_actual != st.dt_actual) {
    gkyl_exit("The second Lie-Trotter substep must accept the prescribed timestep.");
  }

  gyrokinetic_tinteg_ops_publish(app, 1, args);
  gyrokinetic_tinteg_ops_normalize_old_step_diagnostics(app, st.dt_actual);
  gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, args);

  return st;
}
