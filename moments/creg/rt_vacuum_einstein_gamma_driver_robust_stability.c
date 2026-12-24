// Robust stability (the robust stability test of M. Alcubierre et al. (2004), Class. Quantum Grav.
// 21, 589) for the first-order Bona-Masso vacuum Einstein equations with 1+log slicing and the
// integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to the gauge
// speed, so mu = 0.75 alpha, and eta = 1): Minkowski spacetime with every component perturbed by a
// smooth random field, the sum of 25 Fourier modes sin(2 pi m x + 2 pi s), m = 1 to 25, with
// amplitudes uniform in [0, A), A = 1e-10, and phases s uniform in [0, 1), drawn per component from
// gkyl_pcg64 with seed 0. HLL flux, 50 cells on the periodic [-0.5, 0.5], to t = 1000. The state is
// [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
// Figures of merit (50 cells, 74433 steps): the largest departure of any component from flat space
// (gamma_ij = delta_ij, alpha = 1, the rest 0), 6.0e-10 at t = 0 and 5.9e-11 at t = 1000 (100
// cells: 6.9e-10 and 1.4e-10; 200 cells: 7.5e-10 and 2.0e-10), and the largest |beta^i| at t =
// 1000, 3.0e-12 (100 cells: 2.5e-12; 200 cells: 7.7e-12). Every block of the state decays. Variant
// of rt_vacuum_einstein_robust_stability with 1+log slicing and the Gamma-driver. Lua twin:
// luareg/rt_vacuum_einstein_gamma_driver_robust_stability.lua (Lua's random numbers, other
// figures).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct einstein_robust_stability_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double amp; // Perturbation amplitude.
  int num_modes; // Number of random Fourier modes of the perturbation.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Spacetime shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the Gamma-driver.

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

struct einstein_robust_stability_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double amp = pow(10.0, -10.0); // Perturbation amplitude.
  int num_modes = 25; // Number of random Fourier modes of the perturbation.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Evolution parameters.
  double excision_threshold = 0.3; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_1PLUSLOG_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition =
    GKYL_GAMMA_DRIVER_SHIFT; // Spacetime shift condition.
  double shift_driver_c = 0.375; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta = 1.0; // Damping rate of the Gamma-driver.

  // Simulation parameters.
  int Nx = 50; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 1000.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_robust_stability_ctx ctx = {
    .pi = pi,
    .amp = amp,
    .num_modes = num_modes,
    .spacetime = spacetime,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = shift_condition,
    .shift_driver_c = shift_driver_c,
    .shift_driver_eta = shift_driver_eta,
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
  struct einstein_robust_stability_ctx *app = ctx;

  double pi = app->pi;
  double amp = app->amp;
  int num_modes = app->num_modes;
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

  // Random Fourier modes on every component: for each, the sum over m = 1, ..., num_modes of
  // amp r_m sin(2 pi m x + 2 pi s_m), with r_m and s_m uniform on [0, 1). The generator restarts at
  // every call, so that every call draws the same modes.
  pcg64_random_t rng = gkyl_pcg64_init(0); // Random number generator.
  for (int i = 0; i < 64; i++) {
    for (int m = 1; m <= num_modes; m++) {
      double r = gkyl_pcg64_rand_double(&rng);
      double s = gkyl_pcg64_rand_double(&rng);
      fout[i] += amp * r * sin((2.0 * pi * m * x) + (2.0 * pi * s));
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

  struct einstein_robust_stability_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_gamma_driver_robust_stability",

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .spacetime =
      {
        .evolve = true,
        .excision_threshold = ctx.excision_threshold,
        .spacetime_slicing = ctx.spacetime_slicing,
        .spacetime_evolution = ctx.spacetime_evolution,
        .shift_condition = ctx.shift_condition,
        .shift_driver_c = ctx.shift_driver_c,
        .shift_driver_eta = ctx.shift_driver_eta,
        .init = evalVacuumEinsteinInit,
        .ctx = &ctx,
      },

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
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
