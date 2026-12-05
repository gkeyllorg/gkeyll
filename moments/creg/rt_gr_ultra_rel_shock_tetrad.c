// Non-zero tangential velocity Riemann problem for the general relativistic Euler equations in the tetrad basis, assuming an ultra-relativistic equation of state.
// Input parameters taken from the initial conditions in Figure 3 (Riemann problem 1), from the article:
// P. Mach and M. Piętka (2010), "Exact solution of the hydrodynamical Riemann problem with nonzero tangential velocities and the ultrarelativistic equation of state",
// Physical Review E, Volume 81 (4): 046313.
// https://arxiv.org/abs/0905.0349

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_ultra_rel_euler_tetrad.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct ultra_rel_shock_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density.
  double ul; // Left fluid normal velocity.
  double vl; // Left fluid tangential velocity.

  double rhor; // Right fluid mass density.
  double ur; // Right fluid normal velocity.
  double vr; // Right fluid tangential velocity.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge; // Spacetime gauge choice.
  int reinit_freq; // Spacetime reinitialization frequency.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct ultra_rel_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density.
  double ul = 0.5; // Left fluid normal velocity.
  double vl = 1.0 / 3.0; // Left fluid tangential velocity.

  double rhor = 20.0; // Right fluid mass density.
  double ur = 0.5; // Right fluid normal velocity.
  double vr = 0.5; // Right fluid tangential velocity.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Simulation parameters.
  int Nx = 4096; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge = GKYL_STATIC_GAUGE; // Spacetime gauge choice.
  int reinit_freq = 100; // Spacetime reinitialization frequency.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_shock_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .ul = ul,
    .vl = vl,
    .rhor = rhor,
    .ur = ur,
    .vr = vr,
    .spacetime = spacetime,
    .Nx = Nx,
    .Lx = Lx,
    .cfl_frac = cfl_frac,
    .spacetime_gauge = spacetime_gauge,
    .reinit_freq = reinit_freq,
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
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct ultra_rel_shock_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhol = app->rhol;
  double ul = app->ul;
  double vl = app->vl;

  double rhor = app->rhor;
  double ur = app->ur;
  double vr = app->vr;

  double rho = 0.0;
  double u = 0.0;
  double v = 0.0;

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  if (x < 0.0) {
    rho = rhol; // Fluid mass density (left).
    u = ul; // Fluid normal velocity (left).
    v = vl; // Fluid tangential velocity (left).
  } else {
    rho = rhor; // Fluid mass density (right).
    u = ur; // Fluid normal velocity (right).
    v = vr; // Fluid tangential velocity (right).
  }

  double spatial_det, lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  bool in_excision_region;

  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
  }

  double *lapse_der = gkyl_malloc(sizeof(double[3]));
  double **shift_der = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    shift_der[i] = gkyl_malloc(sizeof(double[3]));
  }

  double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));

    for (int j = 0; j < 3; j++) {
      spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
    }
  }

  spacetime->spatial_metric_det_func(spacetime, 0.0, x, 0.0, 0.0, &spatial_det);
  spacetime->lapse_function_func(spacetime, 0.0, x, 0.0, 0.0, &lapse);
  spacetime->shift_vector_func(spacetime, 0.0, x, 0.0, 0.0, &shift);
  spacetime->excision_region_func(spacetime, 0.0, x, 0.0, 0.0, &in_excision_region);

  spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, 0.0, 0.0, &spatial_metric);
  spacetime->extrinsic_curvature_tensor_func(
    spacetime, 0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0, &extrinsic_curvature
  );

  spacetime->lapse_function_der_func(
    spacetime, 0.0, x, 0.0, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &lapse_der
  );
  spacetime->shift_vector_der_func(
    spacetime, 0.0, x, 0.0, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &shift_der
  );
  spacetime->spatial_metric_tensor_der_func(
    spacetime, 0.0, x, 0.0, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
    &spatial_metric_der
  );

  double *vel = gkyl_malloc(sizeof(double[3]));
  double v_sq = 0.0;
  vel[0] = u;
  vel[1] = v;
  vel[2] = 0.0;

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      v_sq += spatial_metric[i][j] * vel[i] * vel[j];
    }
  }

  double W = 1.0 / (sqrt(1.0 - v_sq));
  if (v_sq > 1.0 - pow(10.0, -8.0)) {
    W = 1.0 / sqrt(1.0 - pow(10.0, -8.0));
  }

  double p = (gas_gamma - 1.0) * rho;

  double Etot = sqrt(spatial_det) * (((rho + p) * (W * W)) - p); // Fluid total energy density.
  double mom_x =
    sqrt(spatial_det) * (rho + p) * (W * W) * u; // Fluid momentum density (x-direction).
  double mom_y =
    sqrt(spatial_det) * (rho + p) * (W * W) * v; // Fluid momentum density (y-direction).
  double mom_z = 0.0; // Fluid momentum density (z-direction).

  // Set fluid total energy density.
  fout[0] = Etot;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;

  // Set lapse gauge variable.
  fout[4] = lapse;
  // Set shift gauge variables.
  fout[5] = shift[0];
  fout[6] = shift[1];
  fout[7] = shift[2];

  // Set spatial metric tensor.
  fout[8] = spatial_metric[0][0];
  fout[9] = spatial_metric[0][1];
  fout[10] = spatial_metric[0][2];
  fout[11] = spatial_metric[1][0];
  fout[12] = spatial_metric[1][1];
  fout[13] = spatial_metric[1][2];
  fout[14] = spatial_metric[2][0];
  fout[15] = spatial_metric[2][1];
  fout[16] = spatial_metric[2][2];

  // Set extrinsic curvature tensor.
  fout[17] = extrinsic_curvature[0][0];
  fout[18] = extrinsic_curvature[0][1];
  fout[19] = extrinsic_curvature[0][2];
  fout[20] = extrinsic_curvature[1][0];
  fout[21] = extrinsic_curvature[1][1];
  fout[22] = extrinsic_curvature[1][2];
  fout[23] = extrinsic_curvature[2][0];
  fout[24] = extrinsic_curvature[2][1];
  fout[25] = extrinsic_curvature[2][2];

  // Set excision boundary conditions.
  if (in_excision_region) {
    fout[26] = -1.0;
  } else {
    fout[26] = 1.0;
  }

  // Set lapse function derivatives.
  fout[27] = lapse_der[0];
  fout[28] = lapse_der[1];
  fout[29] = lapse_der[2];
  // Set shift vector derivatives.
  fout[30] = shift_der[0][0];
  fout[31] = shift_der[0][1];
  fout[32] = shift_der[0][2];
  fout[33] = shift_der[1][0];
  fout[34] = shift_der[1][1];
  fout[35] = shift_der[1][2];
  fout[36] = shift_der[2][0];
  fout[37] = shift_der[2][1];
  fout[38] = shift_der[2][2];

  // Set spatial metric tensor derivatives.
  fout[39] = spatial_metric_der[0][0][0];
  fout[40] = spatial_metric_der[0][0][1];
  fout[41] = spatial_metric_der[0][0][2];
  fout[42] = spatial_metric_der[0][1][0];
  fout[43] = spatial_metric_der[0][1][1];
  fout[44] = spatial_metric_der[0][1][2];
  fout[45] = spatial_metric_der[0][2][0];
  fout[46] = spatial_metric_der[0][2][1];
  fout[47] = spatial_metric_der[0][2][2];

  fout[48] = spatial_metric_der[1][0][0];
  fout[49] = spatial_metric_der[1][0][1];
  fout[50] = spatial_metric_der[1][0][2];
  fout[51] = spatial_metric_der[1][1][0];
  fout[52] = spatial_metric_der[1][1][1];
  fout[53] = spatial_metric_der[1][1][2];
  fout[54] = spatial_metric_der[1][2][0];
  fout[55] = spatial_metric_der[1][2][1];
  fout[56] = spatial_metric_der[1][2][2];

  fout[57] = spatial_metric_der[2][0][0];
  fout[58] = spatial_metric_der[2][0][1];
  fout[59] = spatial_metric_der[2][0][2];
  fout[60] = spatial_metric_der[2][1][0];
  fout[61] = spatial_metric_der[2][1][1];
  fout[62] = spatial_metric_der[2][1][2];
  fout[63] = spatial_metric_der[2][2][0];
  fout[64] = spatial_metric_der[2][2][1];
  fout[65] = spatial_metric_der[2][2][2];

  // Set evolution parameter.
  fout[66] = 0.0;

  // Set spatial coordinates.
  fout[67] = x;
  fout[68] = 0.0;
  fout[69] = 0.0;

  if (in_excision_region) {
    for (int i = 0; i < 66; i++) {
      fout[i] = 0.0;
    }
    fout[26] = -1.0;
  }

  // Free all tensorial quantities.
  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
    gkyl_free(extrinsic_curvature[i]);
    gkyl_free(shift_der[i]);

    for (int j = 0; j < 3; j++) {
      gkyl_free(spatial_metric_der[i][j]);
    }
    gkyl_free(spatial_metric_der[i]);
  }
  gkyl_free(spatial_metric);
  gkyl_free(extrinsic_curvature);
  gkyl_free(shift);
  gkyl_free(vel);
  gkyl_free(lapse_der);
  gkyl_free(shift_der);
  gkyl_free(spatial_metric_der);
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

  struct ultra_rel_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_ultra_rel_euler_tetrad = gkyl_wv_gr_ultra_rel_euler_tetrad_new(
    ctx.gas_gamma, ctx.spacetime_gauge, ctx.reinit_freq, ctx.spacetime, app_args.use_gpu
  );

  struct gkyl_moment_species fluid = {
    .name = "gr_ultra_rel_euler_tetrad",
    .equation = gr_ultra_rel_euler_tetrad,

    .init = evalGREulerInit,
    .force_low_order_flux = true, // Use Lax fluxes.
    .ctx = &ctx,

    .has_gr_ultra_rel = true,
    .gr_ultra_rel_gas_gamma = ctx.gas_gamma,

    .bcx = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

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
  gkyl_wv_eqn_release(gr_ultra_rel_euler_tetrad);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
