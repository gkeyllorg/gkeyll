#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_step_implicit(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, int idx_in, int idx_out,
  const int idx_buffers[]
)
{
  assert(idx_in != idx_out);
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tinteg_ops_bind(app, idx_in, idx_out, args);

  // Cross-species preparation and effective rates use the supplied input and duration.
  gyrokinetic_dfdt(app, tcurr, dt, args, GKYL_TIME_STEPPING_TYPE_IMPLICIT);
  gyrokinetic_tinteg_ops_step_f(app, dt, args);

  return (struct gkyl_update_status){.success = true, .dt_actual = dt, .dt_suggested = dt};
}
