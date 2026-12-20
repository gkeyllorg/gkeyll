// Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
// (3x). Cartesian Kerr-Schild geometry of a spacetime object with M = 1 and a = 0.95 M; the field A
// = (B_0/2) (psi + 2 a eta) of the axial and time Killing vectors psi and eta, uniform with B_0 = 1
// along z at infinity, is an exact stationary vacuum solution, the Wald state of gkyl_gr_stationary
// (GKYL_GR_STATIONARY_WALD; Wald 1974). The box lies off the axis of the hole, outside the ring
// singularity, with its inner part inside the horizon, and fixed-function conditions hold the
// solution on all faces. Advanced for five time units, the field must remain stationary. Upwind
// flux of the Riemann problem in the locally flat frame of each face; variant of
// rt_dg_gr_maxwell_coord_ks_wald_kerr_3x with the other Riemann solver. Over five time units the
// field changes by 2.6e-4 in the relative L2 norm and the field energy by 4.2e-5.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct wald_ctx {
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a/M.
  double B_0; // Asymptotic magnetic field strength.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double x_lo; // Lower edge (x-direction).
  double x_up; // Upper edge (x-direction).
  double y_lo; // Lower edge (y-direction).
  double y_up; // Upper edge (y-direction).
  double z_lo; // Lower edge (z-direction).
  double z_up; // Upper edge (z-direction).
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

struct wald_ctx
create_ctx(void)
{
  double mass_bh = 1.0; // Black-hole mass.

  struct wald_ctx ctx = {
    .epsilon0 = 1.0,
    .mu0 = 1.0,
    .mass_bh = mass_bh,
    .spin_bh = 0.95,
    .B_0 = 1.0,
    .Nx = 16,
    .Ny = 16,
    .Nz = 16,
    .x_lo = 1.5 * mass_bh,
    .x_up = 5.5 * mass_bh,
    .y_lo = -2.0 * mass_bh,
    .y_up = 2.0 * mass_bh,
    .z_lo = -2.0 * mass_bh,
    .z_up = 2.0 * mass_bh,
    .poly_order = 2,
    .cfl_frac = 1.0,
    .t_end = 5.0,
    .num_frames = 1,
    .field_energy_calcs = INT_MAX,
    .integrated_mom_calcs = INT_MAX,
    .integrated_L2_f_calcs = INT_MAX,
    .dt_failure_tol = 1.0e-4,
    .num_failures_max = 20,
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

  struct wald_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Geometry: Kerr in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Field (GR Maxwell, D and B).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .field_id = GKYL_FIELD_GR_D_B,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .upwind_tau = 1.0,

    .elcErrorSpeedFactor = 1.0, // chi = c*elcErrorSpeedFactor = 1.
    .mgnErrorSpeedFactor = 1.0, // gamma = c*mgnErrorSpeedFactor = 1.
    .K_phi = 1.0, // Damping constant (electric field).
    .K_psi = 1.0, // Damping constant (magnetic field).
    .use_geom_sources = true, // Geometric source terms of the correction potentials.

    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary = {.id = GKYL_GR_STATIONARY_WALD, .field_inf = ctx.B_0},
    .bcx = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
    .bcz = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {ctx.x_lo, ctx.y_lo, ctx.z_lo},
    .upper = {ctx.x_up, ctx.y_up, ctx.z_up},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 0,

    .spacetime = {.metric = spacetime},
    .field = field,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
