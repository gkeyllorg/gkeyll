#include <gkyl_gyrokinetic_priv.h>

// Apply implicit effective rates using the prescribed substep duration.
struct gkyl_update_status
gyrokinetic_step_implicit(gkyl_gyrokinetic_app *app, double tcurr, double dt)
{
  const int ns = app->num_species;
  struct gkyl_gyrokinetic_fdot_args *fdot_args = &app->fdot_args;
  const struct gkyl_array **fin = fdot_args->fin;
  struct gkyl_array **fout = fdot_args->fout;
  struct gkyl_array ***smom_in = fdot_args->smom_in;
  struct gkyl_array ***smom_out = fdot_args->smom_out;

  // Fetch input and output arrays.
  for (int i = 0; i < ns; ++i) {
    struct gk_species *gks = &app->species[i];
    fin[i] = gks->f;
    fout[i] = gks->fstates[1];
    smom_in[i] = gks->step_moms.fstates[0];
    smom_out[i] = gks->step_moms.fstates[1];
  }

  // Compute effective rates from implicit terms using the prescribed substep duration.
  gyrokinetic_dfdt(app, tcurr, dt, fdot_args, GKYL_TIME_STEPPING_TYPE_IMPLICIT);

  // Apply effective rates with exactly the timestep used to construct them.
  gyrokinetic_tinteg_ops_step_f(app, dt, fdot_args);

  // Copy all species before the caller enforces constraints and prepares the field and BCs.
  for (int i = 0; i < ns; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_copy_range(gks, gks->f, fout[i], &gks->local_ext);
    gk_stepped_moms_copy(&gks->step_moms, gks->step_moms.fstates[0], smom_out[i]);
    fout[i] = gks->f;
    smom_out[i] = gks->step_moms.fstates[0];
  }

  return (struct gkyl_update_status){.success = true, .dt_actual = dt, .dt_suggested = dt};
}
