// Two black holes in three dimensions for the conformal first-order Bona-Masso vacuum Einstein
// equations: Brill-Lindquist data (time-symmetric and conformally flat, with the lapse of the
// gkyl_gr_brill_lindquist object and zero shift) for masses 0.5 at (-2.5, 0, 0) and (2.5, 0, 0) in
// the box [-5, 5]^3, with 1+log slicing and the shift held at zero; HLL flux, 48 x 48 x 48 cells,
// copy edges, to t = 10. The data are the zero state at the quadrature points (eight Gauss points a
// cell) within the horizon of either hole, the object's default excision radius alpha_i / (1 +
// alpha_j / d) = 0.228 (alpha_i the coefficients of its conformal factor, d the separation), so the
// cells wholly within one hold the zero state (excised), and a cell whose lapse is below 0.3 is
// frozen (excision_threshold): its faces carry no waves and it takes no source. The state is
// [gamma-tilde_ij, alpha, K_ij, D-tilde_kij, A_k, V-tilde_i, beta^i, B_k^i, W, d_i W, d_i d_j W],
// with gamma-tilde = psi^-4 gamma, psi = det(gamma)^(1/12) and W = psi^-2 of the initial data,
// which the equations hold fixed. Variant of rt_vacuum_einstein_brill_lindquist_3x for the
// conformal system.
// Figures of merit (48 x 48 x 48 cells, 36 steps; 64 x 64 x 64 cells, 48 steps, in parentheses): 0
// (16) cells are excised, and 64 (176) are frozen at t = 0 and 64 (176) at t = 10. Over the cells
// farther than 1 from every frozen cell and than 1.5 from the faces, at t = 10, the lapse lies in
// [1.019, 1.116] ([1.042, 1.144]), and the largest |D-tilde_kij - d_k gamma-tilde_ij / 2| and |A_k
// - d_k ln(alpha)|, by centred differences of the cell averages, are 1.2e-2 and 2.9e-2 (1.1e-2 and
// 2.9e-2). Over the same cells the largest change of W, which the HLL flux diffuses, is 6.3e-2
// (5.0e-2). rt_vacuum_einstein_brill_lindquist_3x gives [0.747, 0.886] ([0.740, 0.879]) for the
// lapse. Lua twin: luareg/rt_vacuum_einstein_conformal_brill_lindquist_3x.lua.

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
#include <gkyl_gr_brill_lindquist.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct einstein_conformal_brill_lindquist_ctx {
  // Spacetime parameters (using geometric units).
  double mass1; // Mass of the first black hole.
  double mass2; // Mass of the second black hole.

  double pos_x1; // Position of the first black hole (x-direction).
  double pos_y1; // Position of the first black hole (y-direction).
  double pos_z1; // Position of the first black hole (z-direction).

  double pos_x2; // Position of the second black hole (x-direction).
  double pos_y2; // Position of the second black hole (y-direction).
  double pos_z2; // Position of the second black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double Lz; // Domain size (z-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct einstein_conformal_brill_lindquist_ctx
create_ctx(void)
{
  // Spacetime parameters (using geometric units).
  double mass1 = 0.5; // Mass of the first black hole.
  double mass2 = 0.5; // Mass of the second black hole.

  double pos_x1 = -2.5; // Position of the first black hole (x-direction).
  double pos_y1 = 0.0; // Position of the first black hole (y-direction).
  double pos_z1 = 0.0; // Position of the first black hole (z-direction).

  double pos_x2 = 2.5; // Position of the second black hole (x-direction).
  double pos_y2 = 0.0; // Position of the second black hole (y-direction).
  double pos_z2 = 0.0; // Position of the second black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_brill_lindquist_new(
    false, mass1, mass2, pos_x1, pos_y1, pos_z1, pos_x2, pos_y2, pos_z2
  );

  // Evolution parameters.
  double excision_threshold = 0.3; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_1PLUSLOG_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.

  // Simulation parameters.
  int Nx = 48; // Cell count (x-direction).
  int Ny = 48; // Cell count (y-direction).
  int Nz = 48; // Cell count (z-direction).
  double Lx = 10.0; // Domain size (x-direction).
  double Ly = 10.0; // Domain size (y-direction).
  double Lz = 10.0; // Domain size (z-direction).
  double cfl_frac = 0.8; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_conformal_brill_lindquist_ctx ctx = {
    .mass1 = mass1,
    .mass2 = mass2,
    .pos_x1 = pos_x1,
    .pos_y1 = pos_y1,
    .pos_z1 = pos_z1,
    .pos_x2 = pos_x2,
    .pos_y2 = pos_y2,
    .pos_z2 = pos_z2,
    .spacetime = spacetime,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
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

  struct einstein_conformal_brill_lindquist_ctx ctx =
    create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_conformal_brill_lindquist_3x",

    .ndim = 3,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly, -0.5 * ctx.Lz},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly, 0.5 * ctx.Lz},
    .cells = {NX, NY, NZ},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .spacetime =
      {
        .evolve = true,
        .excision_threshold = ctx.excision_threshold,
        .spacetime_slicing = ctx.spacetime_slicing,
        .spacetime_evolution = ctx.spacetime_evolution,
        .use_conformal = true,
        .proj_id = GKYL_PROJ_GR_SPACETIME,
        .metric = ctx.spacetime,
        .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
        .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
        .bcz = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
