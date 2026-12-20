// Juttner gas in global thermal equilibrium (Tolman) between two reflecting walls around a
// Schwarzschild black hole, in ingoing Kerr-Schild coordinates, through the GR triad Vlasov solver
// (1x1v, collisionless): a slab along the x axis of the Cartesian-like coordinates (the Kerr-Schild
// coordinate along the slab is the areal radius), with the walls at the areal radii r = 3 M and r =
// 10 M. The distribution is A exp(-E / T_inf) in the energy E of a particle, with T_inf = 0.1 m, an
// exact stationary state (gkyl_gr_stationary, GKYL_GR_STATIONARY_TOLMAN). The walls are at rest in
// the coordinates and move at V = 2 M / r of the speed of light with respect to the observers of
// the momenta (the shift is along the slab; 0.67 at the inner wall), so the gas at rest with the
// walls has the mean momentum V / sqrt(1 - V^2) (0.89 there) and the momentum grid is not symmetric
// about zero: a particle returns from a wall with the momentum of the same energy. Figures of merit
// (serendipity p2, 32 x 128 cells, 1606 steps): at t = 20 M the number of particles (the sum of the
// cell averages of M0) has changed by less than 1e-13 of itself, and M0 and M1 differ from their
// initial projections by 2.7e-5 and 1.6e-5 of the sum of |M0| (sums over the cells of the
// differences of the cell averages).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_stationary.h>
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

struct tolman_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double mass_bh; // Black hole mass M.
  double r_lo; // Areal radius of the inner wall.
  double r_up; // Areal radius of the outer wall.
  double rho_up; // Rest-mass density at the outer wall.
  double temp_inf; // Temperature far from the hole, T_inf.

  double x_lo; // Coordinate of the inner wall.
  double x_up; // Coordinate of the outer wall.
  double temp_up; // Temperature at the outer wall, T_inf / sqrt(1 - 2 M / r_up).

  int Nx; // Cell count (configuration space: x-direction).
  int Nv; // Cell count (velocity space: momentum along x).
  double p_lo; // Lower boundary of the momentum domain.
  double p_up; // Upper boundary of the momentum domain.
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

struct tolman_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double mass_bh = 1.0; // Black hole mass M.
  double r_lo = 3.0; // Areal radius of the inner wall.
  double r_up = 10.0; // Areal radius of the outer wall.
  double rho_up = 1.0; // Rest-mass density at the outer wall.
  double temp_inf = 0.1; // Temperature far from the hole, T_inf.

  double x_lo = r_lo; // Coordinate of the inner wall.
  double x_up = r_up; // Coordinate of the outer wall.
  // Temperature at the outer wall, T_inf / sqrt(1 - 2 M / r_up).
  double temp_up = temp_inf / sqrt(1.0 - (2.0 * mass_bh / r_up));

  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nv = 128; // Cell count (velocity space: momentum along x).
  double p_lo = -3.0; // Lower boundary of the momentum domain.
  double p_up = 13.0; // Upper boundary of the momentum domain.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct tolman_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .mass_bh = mass_bh,
    .r_lo = r_lo,
    .r_up = r_up,
    .rho_up = rho_up,
    .temp_inf = temp_inf,
    .x_lo = x_lo,
    .x_up = x_up,
    .temp_up = temp_up,
    .Nx = Nx,
    .Nv = Nv,
    .p_lo = p_lo,
    .p_up = p_up,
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

  struct tolman_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NV = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nv);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_TRIAD_GR,
    .lower = {ctx.p_lo},
    .upper = {ctx.p_up},
    .cells = {NV},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_GR_STATIONARY,
        .stationary =
          {
            .id = GKYL_GR_STATIONARY_TOLMAN,
            .ref_point = {ctx.x_up},
            .ref_dens = ctx.rho_up,
            .ref_pres = ctx.rho_up * ctx.temp_up / ctx.mass,
          },
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},

    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Spacetime: a black hole in ingoing Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = neut,
        },
      },

    .skip_field = true,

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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
