// Parallel-propagating firehose instability test, with gradient-based closure, for the 10-moment equations.
// Input parameters match the initial conditions in Section 4.4, from the article:
// M. W. Kunz, J. M. Stone and X-N. Bai (2014), "Pegasus: A new hybrid-kinetic particle-in-cell code for astrophysical plasma dynamics",
// Journal of Computational Physics, Volume 259: 154-174.
// https://www.sciencedirect.com/science/article/pii/S0021999113007973

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>
#include <gkyl_kann_net.h>
#include <gkyl_knutils.h>

struct par_firehose_grad_closure_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double vAe; // Electron Alfven velocity.
  double n0; // Reference number density.

  // Derived physical quantities (using normalized code units).
  double light_speed; // Speed of light.
  double B0; // Reference magnetic field strength.
  double beta; // Trace proton plasma beta.
  double dbeta; // Parallel proton plasma beta - perpendicular proton plasma beta.
  double beta_par; // Parallel proton plasma beta.
  double beta_perp; // Perpendicular proton plasma beta.

  double vte; // Electron thermal velocity.
  double Te; // Electron temperature.

  double Ti_par; // Parallel ion temperature.
  double Ti_perp; // Perpendicular ion temperature.

  double omega_ci; // Ion cyclotron frequency.
  double omega_pe; // Electron plasma frequency.
  double de; // Electron skin depth.
  double omega_pi; // Ion plasma frequency.
  double di; // Ion skin depth.
  double lambdaD; // Electron Debye length.

  double noise_amp; // Noise level for perturbation.
  int mode_init; // Initial wave mode to perturb with noise.
  int mode_final; // Final wave mode to perturb with noise.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double k0_elc; // Closure parameter for electrons.
  double k0_ion; // Closure parameter for ions.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  // Neural network parameters.
  bool use_nn_closure; // Use neural network-based closure?
  int poly_order; // Polynomial order of learned DG coefficients.
  const char *nn_closure_file; // File path of neural network to use.
};

struct par_firehose_grad_closure_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1836.0; // Proton mass.
  double charge_ion = 1.0; // Proton charge.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double vAe = 0.0125; // Electron Alfven velocity.
  double n0 = 1.0; // Reference number density.

  // Derived physical quantities (using normalized code units).
  double light_speed = 1.0 / sqrt(mu0 * epsilon0); // Speed of light.
  double B0 = vAe * sqrt(mu0 * n0 * mass_elc); // Reference magnetic field strength.
  double beta = 300.0 / pi; // Trace proton plasma beta.
  double dbeta = 100.0; // Parallel proton plasma beta - perpendicular proton plasma beta.
  double beta_par = beta + 2.0 * dbeta / 3.0; // Parallel proton plasma beta.
  double beta_perp = beta - dbeta / 3.0; // Perpendicular proton plasma beta.

  double vte = vAe * sqrt(beta); // Electron thermal velocity.
  double Te = vte * vte * mass_elc / 2.0; // Electron temperature.

  double Ti_par = vAe * vAe * (beta_par * mass_elc / 2.0); // Parallel ion temperature.
  double Ti_perp = vAe * vAe * (beta_perp * mass_elc / 2.0); // Perpendicular ion temperature.

  double omega_ci = charge_ion * B0 / mass_ion; // Ion cyclotron frequency.
  double omega_pe =
    sqrt(n0 * charge_elc * charge_elc / (epsilon0 * mass_elc)); // Electron plasma frequency.
  double de = light_speed / omega_pe; // Electron skin depth.
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double di = light_speed / omega_pi; // Ion skin depth.
  double lambdaD = vte / omega_pe; // Electron Debye length.

  double noise_amp = 1.0e-6 * B0; // Noise level for perturbation.
  int mode_init = 1; // Initial wave mode to perturb with noise.
  int mode_final = 48; // Final wave mode to perturb with noise.

  // Simulation parameters.
  int Nx = 560; // Cell count (x-direction).
  double Lx = 300.0 * di; // Domain size (x-direction).
  double k0_elc = 0.1 / de; // Closure parameter for electrons.
  double k0_ion = 0.1 / di; // Closure parameter for ions.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 10.0 / omega_ci; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  // Neural network parameters.
  bool use_nn_closure = false; // Use neural network-based closure?
  int poly_order = 1; // Polynomial order of learned DG coefficients.
  const char *nn_closure_file =
    "moments/data/neural_nets/pkpm_periodic_es_shock_p1_moms_nn_1"; // File path of neural network to use.

  struct par_firehose_grad_closure_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .vAe = vAe,
    .n0 = n0,
    .light_speed = light_speed,
    .B0 = B0,
    .beta = beta,
    .dbeta = dbeta,
    .beta_par = beta_par,
    .beta_perp = beta_perp,
    .vte = vte,
    .Te = Te,
    .Ti_par = Ti_par,
    .Ti_perp = Ti_perp,
    .omega_ci = omega_ci,
    .omega_pe = omega_pe,
    .de = de,
    .omega_pi = omega_pi,
    .di = di,
    .lambdaD = lambdaD,
    .noise_amp = noise_amp,
    .mode_init = mode_init,
    .mode_final = mode_final,
    .Nx = Nx,
    .Lx = Lx,
    .k0_elc = k0_elc,
    .k0_ion = k0_ion,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .use_nn_closure = use_nn_closure,
    .poly_order = poly_order,
    .nn_closure_file = nn_closure_file,
  };

  return ctx;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct par_firehose_grad_closure_ctx *app = ctx;

  double mass_elc = app->mass_elc;

  double n0 = app->n0;

  double Te = app->Te;

  double rhoe = mass_elc * n0; // Electron mass density.
  double mome_x = 0.0; // Electron momentum density (x-direction).
  double mome_y = 0.0; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).

  double pre_xx = n0 * Te + mome_x * mome_x / rhoe; // Electron pressure tensor (xx-component).
  double pre_xy = mome_x * mome_y / rhoe; // Electron pressure tensor (xy-component).
  double pre_xz = mome_x * mome_z / rhoe; // Electron pressure tensor (xz-component).
  double pre_yy = n0 * Te + mome_y * mome_y / rhoe; // Electron pressure tensor (yy-component).
  double pre_yz = mome_y * mome_y / rhoe; // Electron pressure tensor (yz-component).
  double pre_zz = n0 * Te + mome_z * mome_z / rhoe; // Electron pressure tensor (zz-component).

  // Set electron mass density.
  fout[0] = rhoe;
  // Set electron momentum density.
  fout[1] = mome_x;
  fout[2] = mome_y;
  fout[3] = mome_z;
  // Set electron pressure tensor.
  fout[4] = pre_xx;
  fout[5] = pre_xy;
  fout[6] = pre_xz;
  fout[7] = pre_yy;
  fout[8] = pre_yz;
  fout[9] = pre_zz;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct par_firehose_grad_closure_ctx *app = ctx;

  double mass_ion = app->mass_ion;

  double n0 = app->n0;

  double Ti_par = app->Ti_par;
  double Ti_perp = app->Ti_perp;

  double rhoi = mass_ion * n0; // Ion mass density.
  double momi_x = 0.0; // Ion momentum density (x-direction).
  double momi_y = 0.0; // Ion momentum density (y-direction).
  double momi_z = 0.0; // Ion momentum density (z-direction).

  double pri_xx = n0 * Ti_par + momi_x * momi_x / rhoi; // Ion pressure tensor (xx-component).
  double pri_xy = momi_x * momi_y / rhoi; // Ion pressure tensor (xy-component).
  double pri_xz = momi_x * momi_z / rhoi; // Ion pressure tensor (xz-component).
  double pri_yy = n0 * Ti_perp + momi_y * momi_y / rhoi; // Ion pressure tensor (yy-component).
  double pri_yz = momi_y * momi_y / rhoi; // Ion pressure tensor (yz-component).
  double pri_zz = n0 * Ti_perp + momi_z * momi_z / rhoi; // Ion pressure tensor (zz-component).

  // Set ion mass density.
  fout[0] = rhoi;
  // Set ion momentum density.
  fout[1] = momi_x;
  fout[2] = momi_y;
  fout[3] = momi_z;
  // Set ion pressure tensor.
  fout[4] = pri_xx;
  fout[5] = pri_xy;
  fout[6] = pri_xz;
  fout[7] = pri_yy;
  fout[8] = pri_yz;
  fout[9] = pri_zz;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct par_firehose_grad_closure_ctx *app = ctx;

  double pi = app->pi;

  double B0 = app->B0;

  double noise_amp = app->noise_amp;
  double mode_init = app->mode_init;
  double mode_final = app->mode_final;

  double Lx = app->Lx;

  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = B0; // Total magnetic field (x-direction).
  double By = 0.0;
  double Bz = 0.0;

  double alpha = noise_amp * Bx; // Applied amplitude.
  double kx = 2.0 * pi / Lx; // Wave number (x-direction).

  pcg64_random_t rng = gkyl_pcg64_init(0); // Random number generator.

  for (int i = mode_init; i < mode_final; i++) {
    By -= alpha * gkyl_pcg64_rand_double(&rng) *
          sin(
            i * kx * x + 2.0 * pi * gkyl_pcg64_rand_double(&rng)
          ); // Total magnetic field (y-direction).
    Bz -= alpha * gkyl_pcg64_rand_double(&rng) *
          sin(
            i * kx * x + 2.0 * pi * gkyl_pcg64_rand_double(&rng)
          ); // Total magnetic field (z-direction).
  }

  // Set electric field.
  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct par_firehose_grad_closure_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  struct gkyl_kann_net **ann = gkyl_malloc(sizeof(struct gkyl_kann_net *) * 2);
  if (ctx.use_nn_closure) {
    const char *fmt_elc = "%s-%s.dat";
    int sz_elc = gkyl_calc_strlen(fmt_elc, ctx.nn_closure_file, "elc");
    char fileNm_elc[sz_elc + 1];
    snprintf(fileNm_elc, sizeof fileNm_elc, fmt_elc, ctx.nn_closure_file, "elc");
    FILE *file_elc = fopen(fileNm_elc, "r");
    if (file_elc != NULL) {
      ann[0] = gkyl_kann_net_load(fileNm_elc, app_args.use_gpu);
      fclose(file_elc);
    } else {
      ann[0] = 0;
      ctx.use_nn_closure = false;
      fprintf(stderr, "Neural network for elc species not found! Disabling NN-based closure.\n");
    }

    const char *fmt_ion = "%s-%s.dat";
    int sz_ion = gkyl_calc_strlen(fmt_ion, ctx.nn_closure_file, "ion");
    char fileNm_ion[sz_ion + 1];
    snprintf(fileNm_ion, sizeof fileNm_ion, fmt_ion, ctx.nn_closure_file, "ion");
    FILE *file_ion = fopen(fileNm_ion, "r");
    if (file_ion != NULL) {
      ann[1] = gkyl_kann_net_load(fileNm_ion, app_args.use_gpu);
      fclose(file_ion);
    } else {
      ann[1] = 0;
      ctx.use_nn_closure = false;
      fprintf(stderr, "Neural network for ion species not found! Disabling NN-based closure.\n");
    }
  }

  // Electron/ion equations.
  struct gkyl_wv_eqn *elc_ten_moment = gkyl_wv_ten_moment_new(
    ctx.k0_elc, true, ctx.use_nn_closure, ctx.poly_order, ann[0], app_args.use_gpu
  );
  struct gkyl_wv_eqn *ion_ten_moment = gkyl_wv_ten_moment_new(
    ctx.k0_ion, true, ctx.use_nn_closure, ctx.poly_order, ann[1], app_args.use_gpu
  );

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_ten_moment,

    .init = evalElcInit,
    .ctx = &ctx,
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_ten_moment,

    .init = evalIonInit,
    .ctx = &ctx,
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mag_error_speed_fact = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},
    .cfl_frac = ctx.cfl_frac,

    .num_species = 2,
    .species = {elc, ion},

    .field = field,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_moment_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_moment_run_simulation(&run_inp);

  gkyl_moment_comms_release(comm);
  if (ctx.use_nn_closure) {
    for (int i = 0; i < app_inp.num_species; i++) {
      gkyl_kann_net_release(ann[i]);
    }
  }
  gkyl_wv_eqn_release(elc_ten_moment);
  gkyl_wv_eqn_release(ion_ten_moment);
  gkyl_free(ann);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
