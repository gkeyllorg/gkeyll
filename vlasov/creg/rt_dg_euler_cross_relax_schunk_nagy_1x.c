// Relaxation of electrons and O+ ions on static neutral fluids with the stored rate coefficients of
// Schunk and Nagy (1x, no field, SI units). Homogeneous electrons and ions (density 1e11 m^-3, 0.1
// eV, velocities 2e4 and 200 m/s) and three static neutral species at rest at 0.07 eV: N2, O2 and O
// with the densities 3.124e16, 2.750e15 and 1.780e16 m^-3. The electrons and the ions list the
// three neutral species as their partners (not each other), and the collision rates of the app give
// each pair a stored rate coefficient (gkyl_coll_rate_data.h): the fits of the electron-neutral
// collision frequencies, the polarization interaction for O+ with N2 and O2, and resonant charge
// exchange for O+ with O. The app samples each at 256 temperatures from 100 to 5000 K, between
// which ln(k) is linear in ln(T). The collisions with the static species are sources of the
// electrons and of the ions, a friction and a relaxation of the internal energy, integrated exactly
// in the source steps of the staggered operator split (which a run without a field takes for them
// alone), with the rates of the state before each step, and the electrons and the ions write their
// collision diagnostics.
//
// Figures of merit (2 cells, to t = 5 ms, 34 steps). The collision frequencies at the start are,
// with N2, O2 and O, 726.1, 37.96 and 89.66 1/s for the electrons (853.7 in all, at most 0.132 per
// step) and 21.39, 1.832 and 13.41 1/s for the ions (36.63 in all). The flow and the temperature of
// each species at every step equal those of the source steps of the uniform state with the
// collision frequencies of Schunk and Nagy written in their own units (cm^-3, K): to round-off
// through the same table (below 2e-13 for the electrons; below 5e-14 for the ions with e^2 / (4 pi
// epsilon_0) of the app, 2e-8 with the charge in esu), and to 7e-7 (electrons) and 2e-9 (ions) with
// the frequencies themselves, the error of the table. The electrons end at 1.3678e-2 of their
// velocity and 0.100752 eV, the ions at 0.83290 of theirs and 0.096174 eV. The changes of the
// momentum and of the energy of each species equal the sums of its recorded gains from the three
// neutral species to round-off (below 2e-14): the electrons lost 0.83886, 0.04384 and 0.10362 of
// their momentum to N2, O2 and O, the ions 0.09775, 0.00837 and 0.06098.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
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

struct cross_relax_ctx {
  // Physical constants (SI units).
  double gas_gamma; // Adiabatic index.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double amu; // Atomic mass unit.
  double mass_ion; // Ion mass (O+).
  double charge_ion; // Ion charge.
  double mass_n2; // Mass of N2.
  double mass_o2; // Mass of O2.
  double mass_o; // Mass of O.
  double charge_neut; // Neutral charge.
  double n0; // Number density of the electrons and of the ions.
  double n_n2; // Number density of N2.
  double n_o2; // Number density of O2.
  double n_o; // Number density of O.
  double T0; // Temperature of the electrons and of the ions (0.1 eV).
  double T_neut; // Temperature of the neutrals (0.07 eV).
  double u_elc; // Electron velocity.
  double u_ion; // Ion velocity.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct cross_relax_ctx
create_ctx(void)
{
  // Physical constants (SI units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_elc = 9.10938215e-31; // Electron mass.
  double charge_elc = -1.602176487e-19; // Electron charge.
  double amu = 1.660539e-27; // Atomic mass unit.
  double mass_ion = 15.999 * amu; // Ion mass (O+).
  double charge_ion = 1.602176487e-19; // Ion charge.
  double mass_n2 = 28.014 * amu; // Mass of N2.
  double mass_o2 = 31.998 * amu; // Mass of O2.
  double mass_o = 15.999 * amu; // Mass of O.
  double charge_neut = 0.0; // Neutral charge.
  double n0 = 1.0e11; // Number density of the electrons and of the ions.
  double n_n2 = 3.124e16; // Number density of N2.
  double n_o2 = 2.750e15; // Number density of O2.
  double n_o = 1.780e16; // Number density of O.
  double T0 = 0.1 * charge_ion; // Temperature of the electrons and of the ions (0.1 eV).
  double T_neut = 0.07 * charge_ion; // Temperature of the neutrals (0.07 eV).
  double u_elc = 2.0e4; // Electron velocity.
  double u_ion = 2.0e2; // Ion velocity.

  // Simulation parameters.
  int Nx = 2; // Cell count (x-direction).
  double Lx = 160.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0e-3; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cross_relax_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .amu = amu,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_n2 = mass_n2,
    .mass_o2 = mass_o2,
    .mass_o = mass_o,
    .charge_neut = charge_neut,
    .n0 = n0,
    .n_n2 = n_n2,
    .n_o2 = n_o2,
    .n_o = n_o,
    .T0 = T0,
    .T_neut = T_neut,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .Nx = Nx,
    .Lx = Lx,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .integrated_L2_f_calcs = integrated_L2_f_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double u_elc = app->u_elc;

  double rho = n0 * mass_elc; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_elc;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T0 = app->T0;
  double u_ion = app->u_ion;

  double rho = n0 * mass_ion; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_ion;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_ion * u_ion;
}

void
evalN2Init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_n2 = app->mass_n2;
  double n_n2 = app->n_n2;
  double T_neut = app->T_neut;

  double rho = n_n2 * mass_n2; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n_n2 * T_neut / (gas_gamma - 1.0);
}

void
evalO2Init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_o2 = app->mass_o2;
  double n_o2 = app->n_o2;
  double T_neut = app->T_neut;

  double rho = n_o2 * mass_o2; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n_o2 * T_neut / (gas_gamma - 1.0);
}

void
evalOInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_o = app->mass_o;
  double n_o = app->n_o;
  double T_neut = app->T_neut;

  double rho = n_o * mass_o; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n_o * T_neut / (gas_gamma - 1.0);
}

// Snap a trigger whose next time exceeds t_end only by round-off back to t_end.
static void
snap_trigger_to_t_end(struct gkyl_tm_trigger *trig, double t_end)
{
  if (trig->tcurr > t_end && trig->tcurr <= t_end * (1.0 + 1.0e-10)) {
    trig->tcurr = t_end;
  }
}

void
write_data(struct gkyl_tm_trigger *iot, gkyl_vlasov_app *app, double t_curr, bool force_write)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = iot->curr - 1;
    if (force_write) {
      frame = iot->curr;
    }

    gkyl_vlasov_app_write(app, t_curr, frame);
    gkyl_vlasov_app_write_field_energy(app);
    gkyl_vlasov_app_write_integrated_mom(app);
    gkyl_vlasov_app_write_integrated_L2_f(app);
    gkyl_vlasov_app_write_mom(app, t_curr, frame);
  }
}

void
calc_field_energy(struct gkyl_tm_trigger *fet, gkyl_vlasov_app *app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(fet, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_field_energy(app, t_curr);
  }
}

void
calc_integrated_mom(
  struct gkyl_tm_trigger *imt, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(imt, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_mom(app, t_curr);
  }
}

void
calc_integrated_L2_f(
  struct gkyl_tm_trigger *l2t, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(l2t, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_L2_f(app, t_curr);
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

  struct cross_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  int nrank = 1; // Number of processors in simulation.
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
  }
#endif

  int ccells[] = {NX};
  int cdim = sizeof(ccells) / sizeof(ccells[0]);

  int cuts[cdim];
#ifdef GKYL_HAVE_MPI
  for (int d = 0; d < cdim; d++) {
    if (app_args.use_mpi) {
      cuts[d] = app_args.cuts[d];
    } else {
      cuts[d] = 1;
    }
  }
#else
  for (int d = 0; d < cdim; d++) {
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

  // Electrons (HLLC fluxes): they collide with the three neutral species.
  struct gkyl_wv_euler_inp elc_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&elc_euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 3,
        .collide_with = {"n2", "o2", "o"},
        .write_coll_diagnostics = true,
      },
  };

  // Ions (HLLC fluxes): they collide with the three neutral species.
  struct gkyl_wv_euler_inp ion_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&ion_euler_inp);
  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 3,
        .collide_with = {"n2", "o2", "o"},
        .write_coll_diagnostics = true,
      },
  };

  // N2 (static): the electrons and the ions collide with it.
  struct gkyl_wv_euler_inp n2_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *n2_euler = gkyl_wv_euler_inew(&n2_euler_inp);
  struct gkyl_vlasov_fluid_species n2 = {
    .equation = n2_euler,
    .init = evalN2Init,
    .ctx = &ctx,
    .is_static = true,

    .collisions = {.num_cross_collisions = 2, .collide_with = {"elc", "ion"}},
  };

  // O2 (static): the electrons and the ions collide with it.
  struct gkyl_wv_euler_inp o2_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *o2_euler = gkyl_wv_euler_inew(&o2_euler_inp);
  struct gkyl_vlasov_fluid_species o2 = {
    .equation = o2_euler,
    .init = evalO2Init,
    .ctx = &ctx,
    .is_static = true,

    .collisions = {.num_cross_collisions = 2, .collide_with = {"elc", "ion"}},
  };

  // O (static): the electrons and the ions collide with it.
  struct gkyl_wv_euler_inp o_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *o_euler = gkyl_wv_euler_inew(&o_euler_inp);
  struct gkyl_vlasov_fluid_species o = {
    .equation = o_euler,
    .init = evalOInit,
    .ctx = &ctx,
    .is_static = true,

    .collisions = {.num_cross_collisions = 2, .collide_with = {"elc", "ion"}},
  };

  int my_rank;
  gkyl_comm_get_rank(comm, &my_rank);
  int comm_size;
  gkyl_comm_get_size(comm, &comm_size);

  int ncuts = 1;
  for (int d = 0; d < cdim; d++) {
    ncuts *= cuts[d];
  }

  if (ncuts != comm_size) {
    if (my_rank == 0) {
      fprintf(stderr, "*** Number of ranks, %d, does not match total cuts, %d!\n", comm_size, ncuts);
    }
    goto mpifinalize;
  }

  // Vlasov app (fluids, no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .num_periodic_dir = 1,
    .periodic_dirs = {0},

    .num_species = 5,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc,
        },
        {
          .name = "ion",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion,
        },
        {
          .name = "n2",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_neut,
          .mass = ctx.mass_n2,
          .fluid = n2,
        },
        {
          .name = "o2",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_neut,
          .mass = ctx.mass_o2,
          .fluid = o2,
        },
        {
          .name = "o",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_neut,
          .mass = ctx.mass_o,
          .fluid = o,
        },
      },

    .skip_field = true,

    // Rate coefficients of the collisions with the neutrals (Schunk and Nagy).
    .num_coll_rates = 6,
    .coll_rates =
      {
        {
          .side = {{.num_species = 1, .species = {"elc"}}, {.num_species = 1, .species = {"n2"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_ELC_N2},
        },
        {
          .side = {{.num_species = 1, .species = {"elc"}}, {.num_species = 1, .species = {"o2"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_ELC_O2},
        },
        {
          .side = {{.num_species = 1, .species = {"elc"}}, {.num_species = 1, .species = {"o"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_ELC_O},
        },
        {
          .side = {{.num_species = 1, .species = {"ion"}}, {.num_species = 1, .species = {"n2"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_ION_N2},
        },
        {
          .side = {{.num_species = 1, .species = {"ion"}}, {.num_species = 1, .species = {"o2"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_ION_O2},
        },
        {
          .side = {{.num_species = 1, .species = {"ion"}}, {.num_species = 1, .species = {"o"}}},
          .momentum = {.data = GKYL_COLL_RATE_SN_OP_O},
        },
      },

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {cuts[0]}, .comm = comm},
  };

  // Create app object.
  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&app_inp);

  // Initial and final simulation times.
  double t_curr = 0.0, t_end = ctx.t_end;

  // Initialize simulation.
  int frame_curr = 0;
  if (app_args.is_restart) {
    struct gkyl_app_restart_status status =
      gkyl_vlasov_app_read_from_frame(app, app_args.restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_vlasov_app_cout(
        app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status)
      );
      goto freeresources;
    }

    frame_curr = status.frame;
    t_curr = status.stime;

    gkyl_vlasov_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_vlasov_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_vlasov_app_apply_ic(app, t_curr);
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

  // Create trigger for integrated L2 norm of the distribution function.
  int integrated_L2_f_calcs = ctx.integrated_L2_f_calcs;
  struct gkyl_tm_trigger l2f_trig = {
    .dt = t_end / integrated_L2_f_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);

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

  // The requested time-step is shortened near the end of the simulation so that
  // the final step lands exactly on t_end.
  bool is_dt_clipped = false; // Was the requested dt shortened below the stable dt?
  bool is_last_step = true; // Does the requested dt reach t_end?

  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = ctx.dt_failure_tol;
  int num_failures = 0, num_failures_max = ctx.num_failures_max;

  long step = 1;
  while ((t_curr < t_end) && (step <= app_args.num_steps)) {
    gkyl_vlasov_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    struct gkyl_update_status status = gkyl_vlasov_update(app, dt);
    gkyl_vlasov_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    if (!status.success) {
      gkyl_vlasov_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      break;
    }

    // Only a step that took the full requested dt counts as shortened/final.
    bool took_requested_dt = status.dt_actual == dt;
    bool was_dt_clipped = is_dt_clipped && took_requested_dt;
    if (is_last_step && took_requested_dt) {
      // Avoid round-off leaving t_curr just short of t_end.
      t_curr = t_end;
      // Trigger times are accumulated sums and can exceed t_end by round-off.
      // Snap them so the final frame and diagnostics are still produced.
      snap_trigger_to_t_end(&fe_trig, t_end);
      snap_trigger_to_t_end(&im_trig, t_end);
      snap_trigger_to_t_end(&l2f_trig, t_end);
      snap_trigger_to_t_end(&io_trig, t_end);
    } else {
      t_curr += status.dt_actual;
    }

    // Request the next time-step. If the remaining time fits in one stable step,
    // take exactly the remaining time; if it fits in less than two, split it into
    // two equal steps so the final step is never a sliver of the stable dt.
    double t_left = t_end - t_curr;
    dt = status.dt_suggested;
    is_dt_clipped = false;
    is_last_step = false;
    if (t_left <= dt) {
      dt = t_left;
      is_dt_clipped = true;
      is_last_step = true;
    } else if (t_left < 2.0 * dt) {
      dt = 0.5 * t_left;
      is_dt_clipped = true;
    }

    calc_field_energy(&fe_trig, app, t_curr, false);
    calc_integrated_mom(&im_trig, app, t_curr, false);
    calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
    write_data(&io_trig, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (!was_dt_clipped && status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_vlasov_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_vlasov_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_vlasov_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_vlasov_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_vlasov_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max
        );

        calc_field_energy(&fe_trig, app, t_curr, true);
        calc_integrated_mom(&im_trig, app, t_curr, true);
        calc_integrated_L2_f(&l2f_trig, app, t_curr, true);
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
  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);
  gkyl_vlasov_app_stat_write(app);

  struct gkyl_vlasov_stat stat = gkyl_vlasov_app_stat(app);

  gkyl_vlasov_app_cout(app, stdout, "\n");
  gkyl_vlasov_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_vlasov_app_cout(app, stdout, "Number of forward-Euler calls %ld\n", stat.nfeuler);
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-2 failures %ld\n", stat.nstage_2_fail);
  if (stat.nstage_2_fail > 0) {
    gkyl_vlasov_app_cout(
      app, stdout, "  Max rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[1]
    );
    gkyl_vlasov_app_cout(
      app, stdout, "  Min rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[0]
    );
  }
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-3 failures %ld\n", stat.nstage_3_fail);
  gkyl_vlasov_app_cout(app, stdout, "Species RHS calc took %g secs\n", stat.species_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisions RHS calc took %g secs\n", stat.species_coll_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Field RHS calc took %g secs\n", stat.field_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisional moments took %g secs\n", stat.species_coll_mom_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

  gkyl_vlasov_app_cout(app, stdout, "Number of write calls %ld\n", stat.n_io);
  double io_tm =
    stat.field_io_tm + stat.species_io_tm + stat.field_diag_io_tm + stat.species_diag_io_tm;
  gkyl_vlasov_app_cout(app, stdout, "IO time took %g secs \n", io_tm);

freeresources:
  // Free resources after simulation completion.
  gkyl_comm_release(comm);
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(n2_euler);
  gkyl_wv_eqn_release(o2_euler);
  gkyl_wv_eqn_release(o_euler);
  gkyl_vlasov_app_release(app);

mpifinalize:
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
