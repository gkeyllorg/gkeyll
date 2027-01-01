// Ohm's law of a driven electron-ion pair in 1x, next to two species that take no part in it. The
// state is uniform with periodic boundaries. An applied acceleration pushes the electrons along x
// and an opposite one the ions, with equal and opposite forces per unit volume. The electric
// field E_x = E0 pulls them back, and the friction of the pair (has_collision, nu_base, with
// K = nu_ei rho_e and nu_ei = 0.025) balances the rest,
//   rho_e a_e - e n E0 + K (u_i - u_e) = 0,   rho_i a_i + e n E0 + K (u_e - u_i) = 0.
// An applied current J_app = e n (u_e - u_i) cancels the current of the pair, so E_x stays at E0.
// The run starts in this balance, with u_e = 2.8846e-4, u_i = -1.1538e-5 and no total momentum.
// The other two species start at rest and do not collide. The dust is charged, and an applied
// acceleration -q E0/m holds it in the field. The neutral gas feels no force.
//
// Figures of merit (4 cells, 200 steps of dt = 10, so nu_ei dt = 0.25 and omega_pe dt = 10). E_x
// stays at E0 within 1e-12 of it, and the flows of the pair stay within 2e-14 of their values.
// The dust and the neutrals stay at rest (|u| < 1e-18) with unchanged energies. The internal
// energy of the pair rises by the heat of the drive, K (u_e - u_i)^2 t = 4.5e-6 per unit length
// at t = 2000, within 3e-11 of it.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ohm_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_dust; // Dust mass.
  double charge_dust; // Dust charge.
  double mass_neut; // Neutral mass.
  double n0; // Number density of the electrons and of the ions.
  double n_spec; // Number density of the dust and of the neutrals.
  double T0; // Temperature of each species.
  double nu_ei; // Electron-ion collision frequency.
  double E0; // Electric field (x-direction).
  double accel_elc; // Electron applied acceleration (x-direction).

  // Derived physical quantities (using normalized code units).
  double accel_ion; // Ion applied acceleration (x-direction).
  double accel_dust; // Dust applied acceleration (x-direction).
  double K_ei; // Exchange coefficient of the electrons and the ions.
  double u_rel; // Electron velocity minus ion velocity.
  double u_elc; // Electron velocity (x-direction).
  double u_ion; // Ion velocity (x-direction).
  double J_app; // Applied current (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.
  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct ohm_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_dust = 10.0; // Dust mass.
  double charge_dust = 1.0; // Dust charge.
  double mass_neut = 4.0; // Neutral mass.
  double n0 = 1.0; // Number density of the electrons and of the ions.
  double n_spec = 0.5; // Number density of the dust and of the neutrals.
  double T0 = 1.0e-3; // Temperature of each species.
  double nu_ei = 0.025; // Electron-ion collision frequency.
  double E0 = -1.0e-6; // Electric field (x-direction).
  double accel_elc = 6.5e-6; // Electron applied acceleration (x-direction).

  // Derived physical quantities (using normalized code units).
  double accel_ion = -(mass_elc / mass_ion) * accel_elc; // Ion applied acceleration (x-direction).
  double accel_dust = -charge_dust * E0 / mass_dust; // Dust applied acceleration (x-direction).
  double K_ei = nu_ei * n0 * mass_elc; // Exchange coefficient of the electrons and the ions.
  double u_rel =
    n0 * (mass_elc * accel_elc + charge_elc * E0) / K_ei; // Electron velocity minus ion velocity.
  double u_elc = u_rel * mass_ion / (mass_elc + mass_ion); // Electron velocity (x-direction).
  double u_ion = -u_rel * mass_elc / (mass_elc + mass_ion); // Ion velocity (x-direction).
  double J_app = -n0 * (charge_elc * u_elc + charge_ion * u_ion); // Applied current (x-direction).

  // Simulation parameters.
  int Nx = 4; // Cell count (x-direction).
  double Lx = 40.0; // Domain size (x-direction).
  double cfl_frac = 1.0; // CFL coefficient.
  double t_end = 2000.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ohm_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_dust = mass_dust,
    .charge_dust = charge_dust,
    .mass_neut = mass_neut,
    .n0 = n0,
    .n_spec = n_spec,
    .T0 = T0,
    .nu_ei = nu_ei,
    .E0 = E0,
    .accel_elc = accel_elc,
    .accel_ion = accel_ion,
    .accel_dust = accel_dust,
    .K_ei = K_ei,
    .u_rel = u_rel,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .J_app = J_app,
    .Nx = Nx,
    .Lx = Lx,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalDustInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  double rho = app->n_spec * app->mass_dust; // Dust mass density.
  double u = 0.0;

  // Set dust mass density.
  fout[0] = rho;
  // Set dust momentum density.
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set dust total energy density.
  fout[4] = app->n_spec * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  double rho = app->n0 * app->mass_elc; // Electron mass density.
  double u = app->u_elc;

  // Set electron mass density.
  fout[0] = rho;
  // Set electron momentum density.
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set electron total energy density.
  fout[4] = app->n0 * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  double rho = app->n0 * app->mass_ion; // Ion mass density.
  double u = app->u_ion;

  // Set ion mass density.
  fout[0] = rho;
  // Set ion momentum density.
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set ion total energy density.
  fout[4] = app->n0 * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalNeutInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  double rho = app->n_spec * app->mass_neut; // Neutral mass density.
  double u = 0.0;

  // Set neutral mass density.
  fout[0] = rho;
  // Set neutral momentum density.
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set neutral total energy density.
  fout[4] = app->n_spec * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalDustAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  // Set dust applied acceleration.
  fout[0] = app->accel_dust;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalElcAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  // Set electron applied acceleration.
  fout[0] = app->accel_elc;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalIonAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  // Set ion applied acceleration.
  fout[0] = app->accel_ion;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  // Set electric field.
  fout[0] = app->E0, fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0, fout[4] = 0.0;
  fout[5] = 0.0;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_ctx *app = ctx;

  // Set applied current.
  fout[0] = app->J_app;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
write_data(struct gkyl_tm_trigger *iot, gkyl_moment_app *app, double t_curr, bool force_write)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = iot->curr - 1;
    if (force_write) {
      frame = iot->curr;
    }

    gkyl_moment_app_write(app, t_curr, frame);
    gkyl_moment_app_write_field_energy(app);
    gkyl_moment_app_write_integrated_mom(app);
  }
}

void
calc_field_energy(struct gkyl_tm_trigger *fet, gkyl_moment_app *app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(fet, t_curr) || force_calc) {
    gkyl_moment_app_calc_field_energy(app, t_curr);
  }
}

void
calc_integrated_mom(
  struct gkyl_tm_trigger *imt, gkyl_moment_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(imt, t_curr) || force_calc) {
    gkyl_moment_app_calc_integrated_mom(app, t_curr);
  }
}

int
main(int argc, char **argv)
{
  struct gkyl_app_args app_args = parse_app_args(argc, argv);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Init(&argc, &argv);
  }
#endif

  if (app_args.trace_mem) {
    gkyl_cu_dev_mem_debug_set(true);
    gkyl_mem_debug_set(true);
  }

  struct ohm_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Species equations.
  struct gkyl_wv_eqn *dust_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);
  struct gkyl_wv_eqn *neut_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);

  struct gkyl_moment_species dust = {
    .name = "dust",
    .charge = ctx.charge_dust,
    .mass = ctx.mass_dust,
    .equation = dust_euler,

    .init = evalDustInit,
    .ctx = &ctx,

    .app_accel = evalDustAppAccel,
    .app_accel_ctx = &ctx,
  };

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_euler,

    .init = evalElcInit,
    .ctx = &ctx,

    .app_accel = evalElcAppAccel,
    .app_accel_ctx = &ctx,
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_euler,

    .init = evalIonInit,
    .ctx = &ctx,

    .app_accel = evalIonAppAccel,
    .app_accel_ctx = &ctx,
  };

  struct gkyl_moment_species neut = {
    .name = "neut",
    .charge = 0.0,
    .mass = ctx.mass_neut,
    .equation = neut_euler,

    .init = evalNeutInit,
    .ctx = &ctx,
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mag_error_speed_fact = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,
  };

  int nrank = 1; // Number of processes in simulation.
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
  }
#endif

  int cells[] = {NX};
  int dim = sizeof(cells) / sizeof(cells[0]);

  int cuts[dim];
#ifdef GKYL_HAVE_MPI
  for (int d = 0; d < dim; d++) {
    if (app_args.use_mpi) {
      cuts[d] = app_args.cuts[d];
    } else {
      cuts[d] = 1;
    }
  }
#else
  for (int d = 0; d < dim; d++) {
    cuts[d] = 1;
  }
#endif

  // Construct communicator for use in app.
  struct gkyl_comm *comm;
#ifdef GKYL_HAVE_MPI
  if (app_args.use_gpu && app_args.use_mpi) {
#ifdef GKYL_HAVE_NCCL
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){.mpi_comm = MPI_COMM_WORLD});
#else
    printf(" Using -g and -M together requires NCCL.\n");
    assert(0 == 1);
#endif
  } else if (app_args.use_mpi) {
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  } else {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
  }
#else
  comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
#endif

  int my_rank;
  gkyl_comm_get_rank(comm, &my_rank);
  int comm_size;
  gkyl_comm_get_size(comm, &comm_size);

  int ncuts = 1;
  for (int d = 0; d < dim; d++) {
    ncuts *= cuts[d];
  }

  if (ncuts != comm_size) {
    if (my_rank == 0) {
      fprintf(stderr, "*** Number of ranks, %d, does not match total cuts, %d!\n", comm_size, ncuts);
    }
    goto mpifinalize;
  }

  // Collisions of the electrons with the ions, K = nu_base rho_elc rho_ion.
  double nu_base_ei = ctx.nu_ei / (ctx.n0 * ctx.mass_ion);

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .cfl_frac = ctx.cfl_frac,

    .num_species = 4,
    .species = {dust, elc, ion, neut},

    .field = field,

    .has_collision = true,
    .nu_base =
      {{0.0, 0.0, 0.0, 0.0},
       {0.0, 0.0, nu_base_ei, 0.0},
       {0.0, nu_base_ei, 0.0, 0.0},
       {0.0, 0.0, 0.0, 0.0}},

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Create app object.
  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  gkyl_moment_app *app = gkyl_moment_app_new(&app_inp);

  // Initial and final simulation times.
  double t_curr = 0.0, t_end = ctx.t_end;

  // Initialize simulation.
  int frame_curr = 0;
  if (app_args.is_restart) {
    struct gkyl_app_restart_status status =
      gkyl_moment_app_read_from_frame(app, app_args.restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_moment_app_cout(
        app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status)
      );
      goto freeresources;
    }

    frame_curr = status.frame;
    t_curr = status.stime;

    gkyl_moment_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_moment_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_moment_app_apply_ic(app, t_curr);
  }

  // Create trigger for field energy.
  int field_energy_calcs = ctx.field_energy_calcs;
  struct gkyl_tm_trigger fe_trig = {
    .dt = t_end / field_energy_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_field_energy(&fe_trig, app, t_curr, false);

  // Create trigger for integrated moments.
  int integrated_mom_calcs = ctx.integrated_mom_calcs;
  struct gkyl_tm_trigger im_trig = {
    .dt = t_end / integrated_mom_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_integrated_mom(&im_trig, app, t_curr, false);

  // Create trigger for IO.
  int num_frames = ctx.num_frames;
  struct gkyl_tm_trigger io_trig = {
    .dt = t_end / num_frames,
    .tcurr = gkyl_tm_trigger_anchor(t_end / num_frames, t_curr),
    .curr = frame_curr,
  };

  write_data(&io_trig, app, t_curr, false);

  // Compute initial guess of maximum stable time-step.
  double dt = t_end - t_curr;

  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = ctx.dt_failure_tol;
  int num_failures = 0, num_failures_max = ctx.num_failures_max;

  long step = 1;
  while ((t_curr < t_end) && (step <= app_args.num_steps)) {
    gkyl_moment_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    struct gkyl_update_status status = gkyl_moment_update(app, dt);
    gkyl_moment_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    if (!status.success) {
      gkyl_moment_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      break;
    }

    t_curr += status.dt_actual;
    dt = status.dt_suggested;

    calc_field_energy(&fe_trig, app, t_curr, false);
    calc_integrated_mom(&im_trig, app, t_curr, false);
    write_data(&io_trig, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_moment_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_moment_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_moment_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_moment_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_moment_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max
        );

        calc_field_energy(&fe_trig, app, t_curr, true);
        calc_integrated_mom(&im_trig, app, t_curr, true);
        write_data(&io_trig, app, t_curr, true);

        break;
      }
    } else {
      num_failures = 0;
    }

    step += 1;
  }

  calc_field_energy(&fe_trig, app, t_curr, false);
  calc_integrated_mom(&im_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);
  gkyl_moment_app_stat_write(app);

  struct gkyl_moment_stat stat = gkyl_moment_app_stat(app);

  gkyl_moment_app_cout(app, stdout, "\n");
  gkyl_moment_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_moment_app_cout(app, stdout, "Number of failed time-steps %ld\n", stat.nfail);
  gkyl_moment_app_cout(app, stdout, "Species updates took %g secs\n", stat.species_tm);
  gkyl_moment_app_cout(app, stdout, "Field updates took %g secs\n", stat.field_tm);
  gkyl_moment_app_cout(app, stdout, "Source updates took %g secs\n", stat.sources_tm);
  gkyl_moment_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

freeresources:
  // Free resources after simulation completion.
  gkyl_wv_eqn_release(dust_euler);
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(neut_euler);
  gkyl_comm_release(comm);
  gkyl_moment_app_release(app);

mpifinalize:
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
