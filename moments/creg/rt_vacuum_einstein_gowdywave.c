// Collapsing polarized Gowdy wave (the Gowdy test of M. Alcubierre et al. (2004), Class. Quantum
// Grav. 21, 589) for the first-order Bona-Masso vacuum Einstein equations with harmonic slicing and
// zero shift: ds^2 = t^(-1/2) e^(lambda/2) (-dt^2 + dx^2) + t (e^P dy^2 + e^(-P) dz^2), with P =
// J0(2 pi t) cos(2 pi x), from t0 = 9.8753205829098 (a zero of J0(2 pi t)) towards decreasing t. In
// the harmonic time tau of the run t = t0 exp(-tau / t0) and alpha / sqrt(gamma) = 1 / t0. HLL
// flux, 50 cells on the periodic [-0.5, 0.5], to tau = 10 (t = 3.587). The state is [gamma_ij,
// alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
// Figures of merit (50 cells, 1219 steps): the largest over the cells at tau = 10 of |sqrt(g_yy
// g_zz) / t - 1|, of |P - J0(2 pi t) cos(2 pi x)| with P = ln(g_yy / g_zz) / 2, and of |t0 alpha /
// sqrt(gamma) - 1|: 1.3e-1, 4.2e-2, 5.6e-3 (100 cells: 4.1e-2, 9.9e-3, 2.7e-3; 200 cells: 1.1e-2,
// 9.9e-3, 1.3e-3). The smallest lapse is 0.918. Lua twin: luareg/rt_vacuum_einstein_gowdywave.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_vacuum_einstein.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct einstein_gowdywave_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double tau0; // Reparameterized initial time.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.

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

struct einstein_gowdywave_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double tau0 = 9.8753205829098; // Reparameterized initial time.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Evolution parameters.
  double excision_threshold = 0.3; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_HARMONIC_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.

  // Simulation parameters.
  int Nx = 50; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.25; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_gowdywave_ctx ctx = {
    .pi = pi,
    .tau0 = tau0,
    .spacetime = spacetime,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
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
evalVacuumEinsteinInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0];
  struct einstein_gowdywave_ctx *app = ctx;

  double pi = app->pi;
  double tau0 = app->tau0;
  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  double spatial_det, lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  bool in_excision_region;

  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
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
  spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, 0.0, 0.0, &inv_spatial_metric);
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

  double lambda = (-2.0 * pi * tau0 * jn(0, 2.0 * pi * tau0) * jn(1, 2.0 * pi * tau0) *
                   (cos(2.0 * pi * x) * cos(2.0 * pi * x))) +
                  (2.0 * (pi * pi) * (tau0 * tau0) *
                   ((jn(0, 2.0 * pi * tau0) * jn(0, 2.0 * pi * tau0)) +
                    (jn(1, 2.0 * pi * tau0) * jn(1, 2.0 * pi * tau0)))) -
                  (0.5 * (((2.0 * pi) * (2.0 * pi)) * ((jn(0, 2.0 * pi) * jn(0, 2.0 * pi)) +
                                                       (jn(1, 2.0 * pi) * jn(1, 2.0 * pi))))) +
                  (pi * jn(0, 2.0 * pi) * jn(1, 2.0 * pi));
  double lambda_dt =
    2.0 * (pi * pi) * tau0 *
    ((jn(1, 2.0 * pi * tau0) * jn(1, 2.0 * pi * tau0)) * (1.0 + cos(4.0 * pi * x)) +
     (2.0 * (jn(0, 2.0 * pi * tau0) * jn(0, 2.0 * pi * tau0)) *
      (sin(2.0 * pi * x) * sin(2.0 * pi * x))));
  double lambda_dx =
    4.0 * (pi * pi * tau0) * jn(0, 2.0 * pi * tau0) * jn(1, 2.0 * pi * tau0) * sin(4.0 * pi * x);

  double P = jn(0, 2.0 * pi * tau0) * cos(2.0 * pi * x);
  double P_dt = -2.0 * pi * jn(1, 2.0 * pi * tau0) * cos(2.0 * pi * x);
  double P_dx = -2.0 * pi * jn(0, 2.0 * pi * tau0) * sin(2.0 * pi * x);

  spatial_metric[0][0] = (1.0 / sqrt(tau0)) * exp(0.5 * lambda);
  spatial_metric[1][1] = tau0 * exp(P);
  spatial_metric[2][2] = tau0 * exp(-P);

  lapse = (1.0 / pow(tau0, 0.25)) * exp(0.25 * lambda);
  lapse_der[0] = (exp(0.25 * lambda) * lambda_dx) / (4.0 * pow(tau0, 0.25));

  // Extrinsic curvature of the slice t = t0 in York's sign, for the normal towards decreasing t
  // (the collapsing direction): K_ij = d_t gamma_ij / (2 alpha).
  extrinsic_curvature[0][0] =
    -0.25 * (1.0 / pow(tau0, 0.25)) * exp(0.25 * lambda) * ((1.0 / tau0) - lambda_dt);
  extrinsic_curvature[1][1] =
    0.5 * pow(tau0, 0.25) * exp(-0.25 * lambda) * exp(P) * (1.0 + (tau0 * P_dt));
  extrinsic_curvature[2][2] =
    0.5 * pow(tau0, 0.25) * exp(-0.25 * lambda) * exp(-P) * (1.0 - (tau0 * P_dt));

  spatial_metric_der[0][0][0] = (exp(0.5 * lambda) * lambda_dx) / (2.0 * sqrt(tau0));
  spatial_metric_der[0][1][1] = exp(P) * tau0 * P_dx;
  spatial_metric_der[0][2][2] = -exp(-P) * tau0 * P_dx;

  spatial_det = exp(0.5 * lambda) * pow(tau0, 1.5);
  inv_spatial_metric[0][0] = exp(-0.5 * lambda) * sqrt(tau0);
  inv_spatial_metric[1][1] = exp(-P) / tau0;
  inv_spatial_metric[2][2] = exp(P) / tau0;

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der[i][j][k] = 0.5 * spatial_metric_der[i][j][k];
      }

      shift_der[i][j] = 0.5 * shift_der[i][j];
    }
  }

  for (int i = 0; i < 3; i++) {
    lapse_der[i] = lapse_der[i] / lapse;
  }

  double spatial_metric_der_raised1[3][3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der_raised1[k][i][j] = 0.0;

        for (int l = 0; l < 3; l++) {
          spatial_metric_der_raised1[k][i][j] +=
            inv_spatial_metric[k][l] * spatial_metric_der[l][i][j];
        }
      }
    }
  }

  double spatial_metric_der_raised3[3][3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der_raised3[i][j][k] = 0.0;

        for (int l = 0; l < 3; l++) {
          spatial_metric_der_raised3[i][j][k] +=
            inv_spatial_metric[l][k] * spatial_metric_der[i][j][l];
        }
      }
    }
  }

  double aux_vect[3];
  for (int i = 0; i < 3; i++) {
    aux_vect[i] = 0.0;

    for (int s = 0; s < 3; s++) {
      aux_vect[i] += spatial_metric_der_raised3[i][s][s];
      aux_vect[i] -= spatial_metric_der_raised1[s][s][i];
    }
  }

  // Set spatial metric tensor.
  fout[0] = spatial_metric[0][0];
  fout[1] = spatial_metric[0][1];
  fout[2] = spatial_metric[0][2];
  fout[3] = spatial_metric[1][0];
  fout[4] = spatial_metric[1][1];
  fout[5] = spatial_metric[1][2];
  fout[6] = spatial_metric[2][0];
  fout[7] = spatial_metric[2][1];
  fout[8] = spatial_metric[2][2];

  // Set lapse gauge variable.
  fout[9] = lapse;

  // Set extrinsic curvature tensor.
  fout[10] = extrinsic_curvature[0][0];
  fout[11] = extrinsic_curvature[0][1];
  fout[12] = extrinsic_curvature[0][2];
  fout[13] = extrinsic_curvature[1][0];
  fout[14] = extrinsic_curvature[1][1];
  fout[15] = extrinsic_curvature[1][2];
  fout[16] = extrinsic_curvature[2][0];
  fout[17] = extrinsic_curvature[2][1];
  fout[18] = extrinsic_curvature[2][2];

  // Set spatial metric tensor derivatives.
  fout[19] = spatial_metric_der[0][0][0];
  fout[20] = spatial_metric_der[0][0][1];
  fout[21] = spatial_metric_der[0][0][2];
  fout[22] = spatial_metric_der[0][1][0];
  fout[23] = spatial_metric_der[0][1][1];
  fout[24] = spatial_metric_der[0][1][2];
  fout[25] = spatial_metric_der[0][2][0];
  fout[26] = spatial_metric_der[0][2][1];
  fout[27] = spatial_metric_der[0][2][2];

  fout[28] = spatial_metric_der[1][0][0];
  fout[29] = spatial_metric_der[1][0][1];
  fout[30] = spatial_metric_der[1][0][2];
  fout[31] = spatial_metric_der[1][1][0];
  fout[32] = spatial_metric_der[1][1][1];
  fout[33] = spatial_metric_der[1][1][2];
  fout[34] = spatial_metric_der[1][2][0];
  fout[35] = spatial_metric_der[1][2][1];
  fout[36] = spatial_metric_der[1][2][2];

  fout[37] = spatial_metric_der[2][0][0];
  fout[38] = spatial_metric_der[2][0][1];
  fout[39] = spatial_metric_der[2][0][2];
  fout[40] = spatial_metric_der[2][1][0];
  fout[41] = spatial_metric_der[2][1][1];
  fout[42] = spatial_metric_der[2][1][2];
  fout[43] = spatial_metric_der[2][2][0];
  fout[44] = spatial_metric_der[2][2][1];
  fout[45] = spatial_metric_der[2][2][2];

  // Set lapse function derivatives.
  fout[46] = lapse_der[0];
  fout[47] = lapse_der[1];
  fout[48] = lapse_der[2];

  // Set auxiliary vector.
  fout[49] = aux_vect[0];
  fout[50] = aux_vect[1];
  fout[51] = aux_vect[2];

  // Set shift gauge variables.
  fout[52] = shift[0];
  fout[53] = shift[1];
  fout[54] = shift[2];

  // Set shift vector derivatives.
  fout[55] = shift_der[0][0];
  fout[56] = shift_der[0][1];
  fout[57] = shift_der[0][2];
  fout[58] = shift_der[1][0];
  fout[59] = shift_der[1][1];
  fout[60] = shift_der[1][2];
  fout[61] = shift_der[2][0];
  fout[62] = shift_der[2][1];
  fout[63] = shift_der[2][2];

  if (in_excision_region) {
    for (int i = 0; i < 64; i++) {
      fout[i] = 0.0;
    }
  }

  // Free all tensorial quantities.
  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
    gkyl_free(inv_spatial_metric[i]);
    gkyl_free(extrinsic_curvature[i]);
    gkyl_free(shift_der[i]);

    for (int j = 0; j < 3; j++) {
      gkyl_free(spatial_metric_der[i][j]);
    }
    gkyl_free(spatial_metric_der[i]);
  }
  gkyl_free(spatial_metric);
  gkyl_free(inv_spatial_metric);
  gkyl_free(extrinsic_curvature);
  gkyl_free(shift);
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

  struct einstein_gowdywave_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Einstein equations.
  struct gkyl_wv_eqn *vacuum_einstein = gkyl_wv_vacuum_einstein_new(
    ctx.excision_threshold, ctx.spacetime_slicing, ctx.spacetime_evolution, app_args.use_gpu
  );

  struct gkyl_moment_species einstein = {
    .name = "vacuum_einstein",
    .equation = vacuum_einstein,

    .init = evalVacuumEinsteinInit,
    .force_low_order_flux = false, // Use HLL fluxes.
    .ctx = &ctx,

    .has_vacuum_einstein = true,
    .vacuum_einstein_excision_threshold = ctx.excision_threshold,
    .vacuum_einstein_spacetime_slicing = ctx.spacetime_slicing,
    .vacuum_einstein_spacetime_evolution = ctx.spacetime_evolution,
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_gowdywave",

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {einstein},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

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
  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
