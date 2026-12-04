// Relaxation of two DG Euler fluids on each other and on a static neutral fluid with the collision
// rates of the app (1x, no field): Coulomb collisions, tabulated rate coefficients and the
// collision diagnostics. Homogeneous electrons (mass 1, charge -1, T = 1, velocity 0.3) and ions
// (mass 16, charge 1, T = 0.5, at rest), each with density 1, and static neutrals (mass 28, density
// 50, T = 0.25, velocity -0.1), with adiabatic index 5/3. Every species lists the other two as its
// partners, and the rate of each pair is:
//   electrons, ions: two charged species without an entry, the Spitzer frequencies (nu_frac = 10,
//     Coulomb logarithm at the reference density 1 and temperature 1);
//   electrons, neutrals: the entry that names both, hard spheres of the cross section sigma = 0.02,
//     k = (4/3) sigma sqrt(8 T_en / (pi mu_en));
//   ions, neutrals: the entry that names the neutrals and stands for every charged species, the
//     polarization interaction, k = 2.21 pi sqrt(alpha q^2 / mu_in) with alpha = 4e-4.
// A pair with the rate coefficient k has the exchange coefficient K = nu_frac mu n_s n_r k(T_sr),
// with mu the reduced mass and T_sr = (m_r T_s + m_s T_r) / (m_s + m_r) the reduced temperature.
// The functions are sampled into tables at temperatures uniform in ln(T) from 0.01 to 100 (8 for
// the first, 256 for the second), in which ln(k) is linear in ln(T), so that both power laws are
// exact. The electrons and the ions exchange in one backward-Euler step in each SSP-RK3 stage. The
// collisions with the static neutrals are sources of the electrons and of the ions, a friction and
// a relaxation of the internal energy, integrated exactly in the source steps of the staggered
// operator split (which a run without a field takes for them alone). Both take the rates of the
// state before the step, and every species writes its collision diagnostics: the momentum and the
// energy it gained from each partner.
//
// Figures of merit (2 cells, to t = 6, 32 steps; K_ei rises from 0.44 to 3.31 and K_en falls from
// 20.6 to 10.5 as the electrons cool, K_in = 221.5; nu_en dt reaches 4.6 and nu_in dt 3.1): the
// flows and the temperatures of the electrons and of the ions at every step equal those of the
// split of the uniform state with these rates to round-off (below 5e-15). They end at the flow of
// the neutrals (u_e = u_i = -0.100000) and at T_e = 0.251021 and T_i = 0.250036. The two recorded
// gains of every pair are opposite to round-off, and the changes of the momentum and of the energy
// of the electrons and of the ions equal the sums of their gains from their two partners at every
// step, to below 2e-13 of the initial electron momentum and of the initial energy. The neutrals
// took the momentum 2.0000 and the energy 1.4584 (of 2.2950 at the start); the electrons gave
// 0.1223 of energy to the ions and 1.0411 to the neutrals, the ions 0.4173 to the neutrals.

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
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_neut; // Neutral mass.
  double charge_neut; // Neutral charge.
  double n0; // Number density of the electrons and of the ions.
  double n_neut; // Number density of the neutrals.
  double T_elc; // Electron temperature.
  double T_ion; // Ion temperature.
  double T_neut; // Neutral temperature.
  double u_elc; // Electron velocity.
  double u_neut; // Neutral velocity.
  double nu_frac; // Factor of the collision rates.
  double T_ref; // Reference temperature of the Coulomb logarithm.
  double sigma_en; // Cross section of the electrons with the neutrals (hard spheres).
  double alpha_pol; // Polarizability of the neutrals (with the factor 1 / (4 pi epsilon0)).
  double T_lower; // Lowest temperature of the tables of the rate coefficients.
  double T_upper; // Highest temperature of the tables of the rate coefficients.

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
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 16.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_neut = 28.0; // Neutral mass.
  double charge_neut = 0.0; // Neutral charge.
  double n0 = 1.0; // Number density of the electrons and of the ions.
  double n_neut = 50.0; // Number density of the neutrals.
  double T_elc = 1.0; // Electron temperature.
  double T_ion = 0.5; // Ion temperature.
  double T_neut = 0.25; // Neutral temperature.
  double u_elc = 0.3; // Electron velocity.
  double u_neut = -0.1; // Neutral velocity.
  double nu_frac = 10.0; // Factor of the collision rates.
  double T_ref = 1.0; // Reference temperature of the Coulomb logarithm.
  double sigma_en = 0.02; // Cross section of the electrons with the neutrals (hard spheres).
  double alpha_pol =
    4.0e-4; // Polarizability of the neutrals (with the factor 1 / (4 pi epsilon0)).
  double T_lower = 0.01; // Lowest temperature of the tables of the rate coefficients.
  double T_upper = 100.0; // Highest temperature of the tables of the rate coefficients.

  // Simulation parameters.
  int Nx = 2; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 6.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cross_relax_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_neut = mass_neut,
    .charge_neut = charge_neut,
    .n0 = n0,
    .n_neut = n_neut,
    .T_elc = T_elc,
    .T_ion = T_ion,
    .T_neut = T_neut,
    .u_elc = u_elc,
    .u_neut = u_neut,
    .nu_frac = nu_frac,
    .T_ref = T_ref,
    .sigma_en = sigma_en,
    .alpha_pol = alpha_pol,
    .T_lower = T_lower,
    .T_upper = T_upper,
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
  double T_elc = app->T_elc;
  double u_elc = app->u_elc;

  double rho = n0 * mass_elc; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_elc;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T_elc / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T_ion = app->T_ion;

  double rho = n0 * mass_ion; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T_ion / (gas_gamma - 1.0);
}

void
evalNeutInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_neut = app->mass_neut;
  double n_neut = app->n_neut;
  double T_neut = app->T_neut;
  double u_neut = app->u_neut;

  double rho = n_neut * mass_neut; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_neut;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n_neut * T_neut / (gas_gamma - 1.0) + 0.5 * rho * u_neut * u_neut;
}

// Hard spheres of the cross section sigma_en: (4/3) sigma_en times the mean relative speed.
double
evalRateElcNeut(double temp, const struct gkyl_vlasov_coll_pair *pair, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double pi = app->pi;
  double sigma_en = app->sigma_en;

  double mu = pair->mass[0] * pair->mass[1] / (pair->mass[0] + pair->mass[1]); // Reduced mass.
  return (4.0 / 3.0) * sigma_en * sqrt(8.0 * temp / (pi * mu));
}

// Polarization interaction (Maxwell molecules): no dependence on the temperature.
double
evalRateChargedNeut(double temp, const struct gkyl_vlasov_coll_pair *pair, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double pi = app->pi;
  double alpha_pol = app->alpha_pol;

  double mu = pair->mass[0] * pair->mass[1] / (pair->mass[0] + pair->mass[1]); // Reduced mass.
  return 2.21 * pi * sqrt(alpha_pol * pair->charge[0] * pair->charge[0] / mu);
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

  // Electrons (HLLC fluxes): they collide with the ions and with the neutrals.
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
        .num_cross_collisions = 2,
        .collide_with = {"ion", "neut"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
        .write_coll_diagnostics = true,
      },
  };

  // Ions (HLLC fluxes), at rest: they collide with the electrons and with the neutrals.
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
        .num_cross_collisions = 2,
        .collide_with = {"elc", "neut"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
        .write_coll_diagnostics = true,
      },
  };

  // Neutrals (static): the electrons and the ions collide with them.
  struct gkyl_wv_euler_inp neut_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *neut_euler = gkyl_wv_euler_inew(&neut_euler_inp);
  struct gkyl_vlasov_fluid_species neut = {
    .equation = neut_euler,
    .init = evalNeutInit,
    .ctx = &ctx,
    .is_static = true,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"elc", "ion"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
        .write_coll_diagnostics = true,
      },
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

    .num_species = 3,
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
          .name = "neut",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_neut,
          .mass = ctx.mass_neut,
          .fluid = neut,
        },
      },

    .skip_field = true,

    .num_coll_rates = 2,
    .coll_rates =
      {
        // Electrons with the neutrals.
        {
          .side = {{.num_species = 1, .species = {"elc"}}, {.num_species = 1, .species = {"neut"}}},
          .momentum =
            {
              .func = evalRateElcNeut,
              .ctx = &ctx,
              .num_temp = 8,
              .temp_lower = ctx.T_lower,
              .temp_upper = ctx.T_upper,
            },
        },
        // Every other charged species with the neutrals.
        {
          .side = {{.kind = GKYL_VLASOV_COLL_SIDE_CHARGED}, {.num_species = 1, .species = {"neut"}}},
          .momentum =
            {
              .func = evalRateChargedNeut,
              .ctx = &ctx,
              .temp_lower = ctx.T_lower,
              .temp_upper = ctx.T_upper,
            },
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
  gkyl_wv_eqn_release(neut_euler);
  gkyl_vlasov_app_release(app);

mpifinalize:
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
