#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct mhd_blackhole_collapse_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhob; // Background fluid mass density.
  double omega_b; // Background fluid angular velocity.
  double pb; // Background fluid pressure.

  double rhos; // Star fluid mass density.
  double omega_s; // Star fluid angular velocity.
  double ps; // Star fluid pressure.

  double B0; // Reference magnetic field strength.

  double light_speed; // Speed of light.
  double b_fact; // Factor of speed of light for magnetic field correction.

  // Predicted spacetime parameters (using geometric units).
  double mass; // Predicted mass of the black hole.
  double spin; // Predicted spin of the black hole.

  double pos_x; // Predicted position of the black hole (x-direction).
  double pos_y; // Predicted position of the black hole (y-direction).
  double pos_z; // Predicted position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge; // Spacetime gauge choice.
  int reinit_freq; // Spacetime reinitialization frequency.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  double r_star; // Star radius.
};

struct mhd_blackhole_collapse_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhob = 1.0; // Background fluid mass density.
  double omega_b = 0.2; // Background fluid angular velocity.
  double pb = 1.0; // Background fluid pressure.

  double rhos = 10.0; // Star fluid mass density.
  double omega_s = 0.0; // Star fluid angular velocity.
  double ps = 10.0; // Star fluid pressure.

  double B0 = 0.05; // Reference magnetic field strength.

  double light_speed = 1.0; // Speed of light.
  double b_fact = 0.8; // Factor of speed of light for magnetic field correction.

  // Predicted spacetime parameters (using geometric units).
  double mass = 0.3; // Predicted mass of the black hole.
  double spin = 0.9; // Predicted spin of the black hole.

  double pos_x = 2.5; // Predicted position of the black hole (x-direction).
  double pos_y = 2.5; // Predicted position of the black hole (y-direction).
  double pos_z = 0.0; // Predicted position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z);

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 128; // Cell count (y-direction).
  double Lx = 5.0; // Domain size (x-direction).
  double Ly = 5.0; // Domain size (y-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge =
    GKYL_BLACKHOLE_COLLAPSE_GAUGE; // Spacetime gauge choice.
  int reinit_freq = 100; // Spacetime reinitialization frequency.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double r_star = 1.5; // Star radius.

  struct mhd_blackhole_collapse_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhob = rhob,
    .omega_b = omega_b,
    .pb = pb,
    .rhos = rhos,
    .omega_s = omega_s,
    .ps = ps,
    .B0 = B0,
    .light_speed = light_speed,
    .b_fact = b_fact,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .spacetime = spacetime,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .spacetime_gauge = spacetime_gauge,
    .reinit_freq = reinit_freq,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .r_star = r_star,
  };

  return ctx;
}

void
evalGRMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct mhd_blackhole_collapse_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhob = app->rhob;
  double omega_b = app->omega_b;
  double pb = app->pb;

  double rhos = app->rhos;
  double omega_s = app->omega_s;
  double ps = app->ps;

  double B0 = app->B0;

  double Lx = app->Lx;
  double Ly = app->Ly;

  // Initialize to Minkowski space because this is a gravitational collapse problem.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  double r_star = app->r_star;

  double rho = 0.0;
  double u = 0.0;
  double v = 0.0;
  double p = 0.0;

  double r = sqrt((x - (0.5 * Lx)) * (x - (0.5 * Lx)) + (y - (0.5 * Ly)) * (y - (0.5 * Ly)));

  if (r <= r_star) {
    rho = rhos; // Fluid mass density (star).
    u = -omega_s * (y - (0.5 * Ly)); // Fluid velocity (star).
    v = omega_s * (x - (0.5 * Lx));
    p = ps; // Fluid pressure (star).
  } else {
    rho = rhob; // Fluid mass density (background).
    u = -omega_b * (y - (0.5 * Ly)); // Fluid velocity (background).
    v = omega_b * (x - (0.5 * Lx));
    p = pb; // Fluid pressure (background).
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

  spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_det);
  spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse);
  spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift);
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

  spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
  spacetime->extrinsic_curvature_tensor_func(
    spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
    &extrinsic_curvature
  );

  spacetime->lapse_function_der_func(
    spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &lapse_der
  );
  spacetime->shift_vector_der_func(
    spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &shift_der
  );
  spacetime->spatial_metric_tensor_der_func(
    spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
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

  double *mag = gkyl_malloc(sizeof(double[3]));
  mag[0] = 0.0;
  mag[1] = B0;
  mag[2] = 0.0;

  double *cov_mag = gkyl_malloc(sizeof(double[3]));
  for (int i = 0; i < 3; i++) {
    cov_mag[i] = 0.0;

    for (int j = 0; j < 3; j++) {
      cov_mag[i] += spatial_metric[i][j] * mag[j];
    }
  }

  double *cov_vel = gkyl_malloc(sizeof(double[3]));
  for (int i = 0; i < 3; i++) {
    cov_vel[i] = 0.0;

    for (int j = 0; j < 3; j++) {
      cov_vel[i] += spatial_metric[i][j] * vel[j];
    }
  }

  double b0 = 0.0;
  for (int i = 0; i < 3; i++) {
    b0 += W * mag[i] * (cov_vel[i] / lapse);
  }

  double *spacetime_vel = gkyl_malloc(sizeof(double[4]));
  spacetime_vel[0] = W / lapse;
  for (int i = 0; i < 3; i++) {
    spacetime_vel[i + 1] = (W * vel[i]) - (shift[i] * (W / lapse));
  }

  double *b = gkyl_malloc(sizeof(double[3]));
  for (int i = 0; i < 3; i++) {
    b[i] = (mag[i] + (lapse * b0 * spacetime_vel[i + 1])) / W;
  }

  double b_sq = 0.0;
  for (int i = 0; i < 3; i++) {
    b_sq += (mag[i] * cov_mag[i]) / (W * W);
  }
  b_sq += ((lapse * lapse) * (b0 * b0)) / (W * W);

  double *cov_b = gkyl_malloc(sizeof(double[3]));
  for (int i = 0; i < 3; i++) {
    cov_b[i] = 0.0;

    for (int j = 0; j < 3; j++) {
      cov_b[i] += spatial_metric[i][j] * b[j];
    }
  }

  double h_star = 1.0 + ((p / rho) * (gas_gamma / (gas_gamma - 1.0))) + (b_sq / rho);
  double p_star = p + (0.5 * b_sq);

  double rho_rel = sqrt(spatial_det) * rho * W; // Fluid relativistic mass density.
  double mom_x =
    sqrt(spatial_det) * ((rho * h_star * (W * W) * cov_vel[0]) - (lapse * b0 * cov_b[0])
                        ); // Fluid momentum density (x-direction).
  double mom_y =
    sqrt(spatial_det) * ((rho * h_star * (W * W) * cov_vel[1]) - (lapse * b0 * cov_b[1])
                        ); // Fluid momentum density (y-direction).
  double mom_z = 0.0; // Fluid momentum density (z-direction).
  double Etot = sqrt(spatial_det) *
                ((rho * h_star * (W * W)) - p_star - ((lapse * lapse) * (b0 * b0)) - (rho * W)
                ); // Fluid total energy density.

  double Bx_rel = 0.0; // Fluid relativistic magnetic field (x-direction).
  double By_rel = sqrt(spatial_det) * B0; // Fluid relativistic magnetic field (y-direction).
  double Bz_rel = 0.0; // Fluid relativistic magnetic field (z-direction).

  // Set fluid relativistic mass density.
  fout[0] = rho_rel;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  // Set fluid total energy density.
  fout[4] = Etot;

  // Set fluid relativistic magnetic field.
  fout[5] = Bx_rel;
  fout[6] = By_rel;
  fout[7] = Bz_rel;
  // Set correction potential.
  fout[8] = 0.0;

  // Set lapse gauge variable.
  fout[9] = lapse;
  // Set shift gauge variables.
  fout[10] = shift[0];
  fout[11] = shift[1];
  fout[12] = shift[2];

  // Set spatial metric tensor.
  fout[13] = spatial_metric[0][0];
  fout[14] = spatial_metric[0][1];
  fout[15] = spatial_metric[0][2];
  fout[16] = spatial_metric[1][0];
  fout[17] = spatial_metric[1][1];
  fout[18] = spatial_metric[1][2];
  fout[19] = spatial_metric[2][0];
  fout[20] = spatial_metric[2][1];
  fout[21] = spatial_metric[2][2];

  // Set extrinsic curvature tensor.
  fout[22] = extrinsic_curvature[0][0];
  fout[23] = extrinsic_curvature[0][1];
  fout[24] = extrinsic_curvature[0][2];
  fout[25] = extrinsic_curvature[1][0];
  fout[26] = extrinsic_curvature[1][1];
  fout[27] = extrinsic_curvature[1][2];
  fout[28] = extrinsic_curvature[2][0];
  fout[29] = extrinsic_curvature[2][1];
  fout[30] = extrinsic_curvature[2][2];

  // Set excision boundary conditions.
  if (in_excision_region) {
    fout[31] = -1.0;
  } else {
    fout[31] = 1.0;
  }

  // Set lapse function derivatives.
  fout[32] = lapse_der[0];
  fout[33] = lapse_der[1];
  fout[34] = lapse_der[2];
  // Set shift vector derivatives.
  fout[35] = shift_der[0][0];
  fout[36] = shift_der[0][1];
  fout[37] = shift_der[0][2];
  fout[38] = shift_der[1][0];
  fout[39] = shift_der[1][1];
  fout[40] = shift_der[1][2];
  fout[41] = shift_der[2][0];
  fout[42] = shift_der[2][1];
  fout[43] = shift_der[2][2];

  // Set spatial metric tensor derivatives.
  fout[44] = spatial_metric_der[0][0][0];
  fout[45] = spatial_metric_der[0][0][1];
  fout[46] = spatial_metric_der[0][0][2];
  fout[47] = spatial_metric_der[0][1][0];
  fout[48] = spatial_metric_der[0][1][1];
  fout[49] = spatial_metric_der[0][1][2];
  fout[50] = spatial_metric_der[0][2][0];
  fout[51] = spatial_metric_der[0][2][1];
  fout[52] = spatial_metric_der[0][2][2];

  fout[53] = spatial_metric_der[1][0][0];
  fout[54] = spatial_metric_der[1][0][1];
  fout[55] = spatial_metric_der[1][0][2];
  fout[56] = spatial_metric_der[1][1][0];
  fout[57] = spatial_metric_der[1][1][1];
  fout[58] = spatial_metric_der[1][1][2];
  fout[59] = spatial_metric_der[1][2][0];
  fout[60] = spatial_metric_der[1][2][1];
  fout[61] = spatial_metric_der[1][2][2];

  fout[62] = spatial_metric_der[2][0][0];
  fout[63] = spatial_metric_der[2][0][1];
  fout[64] = spatial_metric_der[2][0][2];
  fout[65] = spatial_metric_der[2][1][0];
  fout[66] = spatial_metric_der[2][1][1];
  fout[67] = spatial_metric_der[2][1][2];
  fout[68] = spatial_metric_der[2][2][0];
  fout[69] = spatial_metric_der[2][2][1];
  fout[70] = spatial_metric_der[2][2][2];

  // Set evolution parameter.
  fout[71] = 0.0;

  // Set spatial coordinates.
  fout[72] = x;
  fout[73] = y;
  fout[74] = 0.0;

  if (in_excision_region) {
    for (int i = 0; i < 71; i++) {
      fout[i] = 0.0;
    }
    fout[31] = -1.0;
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

  struct mhd_blackhole_collapse_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_new(
    ctx.gas_gamma, ctx.light_speed, ctx.b_fact, ctx.spacetime_gauge, ctx.reinit_freq, ctx.spacetime,
    app_args.use_gpu
  );

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = gr_mhd,

    .init = evalGRMHDInit,
    .force_low_order_flux = true, // Use Lax fluxes.
    .ctx = &ctx,

    .has_gr_mhd = true,
    .gr_mhd_gas_gamma = ctx.gas_gamma,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
