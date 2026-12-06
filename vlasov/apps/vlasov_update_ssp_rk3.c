#include <gkyl_vlasov_priv.h>

// Gather RK input/output buffers for Stage 1. Fused kinetic species write their
// RHS into fnew (which may be packed local-only via fnew_range) and then
// materialize f1 = f + dt*fnew; non-fused kinetic and fluid species use f1 / fluid1.
static void
vlasov_gather_stage1_state(
  gkyl_vlasov_app *app, const struct gkyl_array *fin[], struct gkyl_array *fout[],
  const struct gkyl_array *fluidin[], struct gkyl_array *fluidout[]
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct vlasov_species *sp = &app->species[i];
    if (sp->kinetic) {
      fin[i] = sp->kinetic->f;
      fout[i] = sp->kinetic->use_fused_rk ? sp->kinetic->fnew : sp->kinetic->f1;
    } else {
      fin[i] = 0;
      fout[i] = 0;
    }
    fluidin[i] = sp->fluid ? sp->fluid->fluid : 0;
    fluidout[i] = sp->fluid ? sp->fluid->fluid1 : 0;
  }
}

// Take time-step using the SSP-RK3 method. Also sets the status object
// which has the actual and suggested dts used. These can be different
// from the actual time-step.
//
// For kinetic species with affine-commuting BCs (use_fused_rk == true):
//   - Stage 1 writes RHS into fnew, forms f1 = f + dt*fnew on local, then applies BCs to f1.
//   - Rejected Stage 2/3 (st.dt_actual < dt) skips step_f, combine, field complete_update,
//     apply_bc, and limiter, restarting Stage 1 with f (interior + ghosts) untouched.
//   - Accepted Stage 2 runs vlasov_field_complete_update while fin == f1 is intact, then
//     fuses f1 = 3/4*f + 1/4*f1 + (dt/4)*rhs in one pass on local and applies BCs to f1.
//   - Accepted Stage 3 runs vlasov_field_complete_update, then fuses
//     f = 1/3*f + 2/3*f1 + (2*dt/3)*rhs in one pass on local and applies BCs to f.
// Non-fused kinetic species (e.g. emitting walls) and fluid species keep the materialized
// fnew/fluidnew + BC + limiter + combine path.
struct gkyl_update_status
vlasov_update_ssp_rk3(gkyl_vlasov_app *app, double dt0)
{
  int num_species = app->num_species;

  const struct gkyl_array *fin[num_species];
  struct gkyl_array *fout[num_species];
  const struct gkyl_array *fluidin[num_species];
  struct gkyl_array *fluidout[num_species];
  struct gkyl_update_status st = {.success = true};

  // Time-stepper state.
  enum { RK_STAGE_1, RK_STAGE_2, RK_STAGE_3, RK_COMPLETE } state = RK_STAGE_1;

  double tcurr = app->tcurr, dt = dt0;
  while (state != RK_COMPLETE) {
    switch (state) {
      case RK_STAGE_1:
        do {
          struct timespec rk3_s1_tm = gkyl_wall_clock();

          vlasov_gather_stage1_state(app, fin, fout, fluidin, fluidout);
          vlasov_forward_euler_rhs(
            app, tcurr, dt, fin, fluidin, app->field->em, fout, fluidout, app->field->em1, &st
          );

          double dta = st.dt_actual;
          // Complete field update before species modifications (reads fin == f).
          vlasov_field_complete_update(app, dta, fin, fluidin, app->field->em, app->field->em1);
          vlasov_field_apply_bc(app, app->field->em1);
          vlasov_field_limiter(app, app->field->em1); // no-op for the null field

          for (int i = 0; i < num_species; ++i) {
            struct vlasov_species *sp = &app->species[i];
            if (sp->kinetic) {
              if (sp->kinetic->use_fused_rk) {
                vm_species_step_f_to(
                  sp->kinetic, sp->kinetic->f1, dta, sp->kinetic->f, sp->kinetic->fnew
                );
                vm_species_apply_bc(app, sp->kinetic, sp->kinetic->f1, tcurr);
              } else {
                vm_species_step_f(sp->kinetic, fout[i], dta, fin[i]);
                vm_species_apply_bc(app, sp->kinetic, fout[i], tcurr);
              }
            }
            if (sp->fluid) {
              vm_fluid_species_step_f(sp->fluid, fluidout[i], dta, fluidin[i]);
              vm_fluid_species_apply_bc(app, sp->fluid, fluidout[i]);
              vm_fluid_species_limiter(app, sp->fluid, fluidout[i]);
            }
          }

          dt = dta;
          state = RK_STAGE_2;

          app->stat.rk3_tm += gkyl_time_diff_now_sec(rk3_s1_tm);
        } while (0);
        break;

      case RK_STAGE_2:
        do {
          struct timespec rk3_s2_tm = gkyl_wall_clock();

          vlasov_species_gather_rk_state(app, VM_RK_F1, VM_RK_FNEW, fin, fout, fluidin, fluidout);
          vlasov_forward_euler_rhs(
            app, tcurr + dt, dt, fin, fluidin, app->field->em1, fout, fluidout, app->field->emnew,
            &st
          );

          if (st.dt_actual < dt) {
            // Collect stats and restart cleanly from Stage 1 with f untouched.
            for (int i = 0; i < num_species; ++i) {
              if (app->species[i].kinetic) {
                app->species[i].kinetic->m1i_fused_fin = 0;
              }
            }
            double dt_rel_diff = (dt - st.dt_actual) / st.dt_actual;
            app->stat.stage_2_dt_diff[0] = fmin(app->stat.stage_2_dt_diff[0], dt_rel_diff);
            app->stat.stage_2_dt_diff[1] = fmax(app->stat.stage_2_dt_diff[1], dt_rel_diff);
            app->stat.nstage_2_fail += 1;

            dt = st.dt_actual;
            state = RK_STAGE_1; // restart from stage 1
          } else {
            double dta = st.dt_actual;
            // Complete field update BEFORE any species overwrites f1 in place
            // (Maxwell current deposition reads fin == f1).
            vlasov_field_complete_update(app, dta, fin, fluidin, app->field->em1, app->field->emnew);
            vlasov_field_apply_bc(app, app->field->emnew);
            vlasov_field_limiter(app, app->field->emnew); // no-op for the null field
            vlasov_field_combine(
              app, app->field->em1, 3.0 / 4.0, app->field->em, 1.0 / 4.0, app->field->emnew
            ); // no-op for null field

            for (int i = 0; i < num_species; ++i) {
              struct vlasov_species *sp = &app->species[i];
              if (sp->kinetic) {
                if (sp->kinetic->use_fused_rk) {
                  vm_species_combine3_rk(
                    sp->kinetic, sp->kinetic->f1, 3.0 / 4.0, sp->kinetic->f, 1.0 / 4.0,
                    sp->kinetic->f1, 0.25 * dta, sp->kinetic->fnew
                  );
                  vm_species_apply_bc(app, sp->kinetic, sp->kinetic->f1, tcurr);
                } else {
                  vm_species_step_f(sp->kinetic, fout[i], dta, fin[i]);
                  vm_species_apply_bc(app, sp->kinetic, fout[i], tcurr);
                  vm_species_combine(
                    sp->kinetic, sp->kinetic->f1, 3.0 / 4.0, sp->kinetic->f, 1.0 / 4.0,
                    sp->kinetic->fnew
                  );
                }
              }
              if (sp->fluid) {
                vm_fluid_species_step_f(sp->fluid, fluidout[i], dta, fluidin[i]);
                vm_fluid_species_apply_bc(app, sp->fluid, fluidout[i]);
                vm_fluid_species_limiter(app, sp->fluid, fluidout[i]);
                vm_fluid_species_combine(
                  sp->fluid, sp->fluid->fluid1, 3.0 / 4.0, sp->fluid->fluid, 1.0 / 4.0,
                  sp->fluid->fluidnew
                );
              }
            }

            state = RK_STAGE_3;
          }

          app->stat.rk3_tm += gkyl_time_diff_now_sec(rk3_s2_tm);
        } while (0);
        break;

      case RK_STAGE_3:
        do {
          struct timespec rk3_s3_tm = gkyl_wall_clock();

          vlasov_species_gather_rk_state(app, VM_RK_F1, VM_RK_FNEW, fin, fout, fluidin, fluidout);
          vlasov_forward_euler_rhs(
            app, tcurr + dt / 2, dt, fin, fluidin, app->field->em1, fout, fluidout,
            app->field->emnew, &st
          );

          if (st.dt_actual < dt) {
            // Collect stats and restart cleanly from Stage 1 with f untouched.
            for (int i = 0; i < num_species; ++i) {
              if (app->species[i].kinetic) {
                app->species[i].kinetic->m1i_fused_fin = 0;
              }
            }
            double dt_rel_diff = (dt - st.dt_actual) / st.dt_actual;
            app->stat.stage_3_dt_diff[0] = fmin(app->stat.stage_3_dt_diff[0], dt_rel_diff);
            app->stat.stage_3_dt_diff[1] = fmax(app->stat.stage_3_dt_diff[1], dt_rel_diff);
            app->stat.nstage_3_fail += 1;

            dt = st.dt_actual;
            state = RK_STAGE_1; // restart from stage 1

            app->stat.nstage_2_fail += 1;
          } else {
            double dta = st.dt_actual;
            // Complete field update before species combine into f.
            vlasov_field_complete_update(app, dta, fin, fluidin, app->field->em1, app->field->emnew);
            vlasov_field_apply_bc(app, app->field->emnew);
            vlasov_field_limiter(app, app->field->emnew); // no-op for the null field
            vlasov_field_combine(
              app, app->field->em, 1.0 / 3.0, app->field->em, 2.0 / 3.0, app->field->emnew
            ); // no-op for the null field

            // Combine into the solution in place, f = 1/3*f + 2/3*f1 + (2*dt/3)*rhs:
            // each element of f is read before it is written, and no later stage reads f1
            // before stage 1 rewrites it.
            for (int i = 0; i < num_species; ++i) {
              struct vlasov_species *sp = &app->species[i];
              if (sp->kinetic) {
                if (sp->kinetic->use_fused_rk) {
                  vm_species_combine3_rk(
                    sp->kinetic, sp->kinetic->f, 1.0 / 3.0, sp->kinetic->f, 2.0 / 3.0,
                    sp->kinetic->f1, (2.0 / 3.0) * dta, sp->kinetic->fnew
                  );
                  vm_species_apply_bc(app, sp->kinetic, sp->kinetic->f, tcurr);
                } else {
                  vm_species_step_f(sp->kinetic, fout[i], dta, fin[i]);
                  vm_species_apply_bc(app, sp->kinetic, fout[i], tcurr);
                  vm_species_combine(
                    sp->kinetic, sp->kinetic->f, 1.0 / 3.0, sp->kinetic->f, 2.0 / 3.0,
                    sp->kinetic->fnew
                  );
                }
              }
              if (sp->fluid) {
                vm_fluid_species_step_f(sp->fluid, fluidout[i], dta, fluidin[i]);
                vm_fluid_species_apply_bc(app, sp->fluid, fluidout[i]);
                vm_fluid_species_limiter(app, sp->fluid, fluidout[i]);
                vm_fluid_species_combine(
                  sp->fluid, sp->fluid->fluid, 1.0 / 3.0, sp->fluid->fluid, 2.0 / 3.0,
                  sp->fluid->fluidnew
                );
              }
            }

            state = RK_COMPLETE;
          }

          app->stat.rk3_tm += gkyl_time_diff_now_sec(rk3_s3_tm);
        } while (0);
        break;

      case RK_COMPLETE: // can't happen: suppresses warning
        break;
    }
  }

  return st;
}
