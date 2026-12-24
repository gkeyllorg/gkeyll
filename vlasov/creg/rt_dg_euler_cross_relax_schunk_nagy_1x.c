// Relaxation of electrons and O+ ions on static neutral fluids with the stored rate coefficients of
// Schunk and Nagy (1x, no field, SI units). Homogeneous electrons and ions (density 1e11 m^-3, 0.1
// eV, velocities 2e4 and 200 m/s) and three static neutral species at rest at 0.07 eV: N2, O2 and O
// with the densities 3.124e16, 2.750e15 and 1.780e16 m^-3. The electrons and the ions list the
// three neutral species as their partners (not each other), and the collision rates of the app give
// each pair a stored rate coefficient (gkyl_coll_rate_data.h): the fits of the electron-neutral
// collision frequencies, the polarization interaction for O+ with N2 and O2, and resonant charge
// exchange for O+ with O. The app samples each at 256 temperatures from 100 to 5000 K, between
// which ln(k) is linear in ln(T). The collisions with the static species are sources of the
// electrons and of the ions, a friction and a relaxation of the internal energy, in the source
// steps of the staggered operator split (which a run without a field takes for them alone), with
// the rates of the time-centred state of each step (two iterations of the solve, the default where
// the frequencies change with the temperatures) and time centred (nu dt < 1), and the electrons and
// the ions write their collision diagnostics.
//
// Figures of merit (2 cells, to t = 5 ms, 34 steps). The collision frequencies at the start are,
// with N2, O2 and O, 726.1, 37.96 and 89.66 1/s for the electrons (853.7 in all, at most 0.132 per
// step) and 21.39, 1.832 and 13.41 1/s for the ions (36.63 in all). The electrons end at 1.3604e-2
// of their velocity (1.3672e-2 with an eighth of the step, second order in it; 1.3678e-2 with the
// friction of each step integrated exactly, which follows the collision frequencies of Schunk and
// Nagy to 7e-7, the error of the table) and 0.100755 eV, the ions at 0.83291 of theirs and 0.096174
// eV. The change of the momentum of each species equals the sum of its recorded gains from the
// three neutral species to round-off (below 6e-15): the electrons lost 0.83892, 0.04385 and 0.10363
// of their momentum to N2, O2 and O, the ions 0.09775, 0.00837 and 0.06097. The energies differ
// from the sums by the kinetic energy of the offsets of the momentum that the staggered split
// writes, which falls with the flow: by 2.1e-5 and 1.4e-7 of the initial energies after the first
// step, 2.1e-9 and 4.1e-8 at the end.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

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

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_vlasov_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .integrated_L2_f_calcs = ctx.integrated_L2_f_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_vlasov_run_simulation(&run_inp);

  gkyl_vlasov_comms_release(comm);
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(n2_euler);
  gkyl_wv_eqn_release(o2_euler);
  gkyl_wv_eqn_release(o_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
