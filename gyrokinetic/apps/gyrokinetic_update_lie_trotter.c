#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_update_lie_trotter(gkyl_gyrokinetic_app *app, double dt0)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tint_ops_pre_process_step(app, app->tcurr, args);

  struct gkyl_update_status st = gyrokinetic_step_ssp_rk3(app, dt0);

  if (!st.success) {
    return st;
  }

  // Prepare the constrained SSP state for the implicit substep.
  gyrokinetic_tint_ops_prepare_substep(app, app->tcurr + st.dt_actual, st.dt_actual, args);

  // Use the accepted SSP timestep for the implicit substep.
  gyrokinetic_step_implicit(app, st.dt_actual);

  gyrokinetic_tint_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, args);

  return st;
}
