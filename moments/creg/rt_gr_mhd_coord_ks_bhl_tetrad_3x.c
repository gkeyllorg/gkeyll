// Bondi-Hoyle-Lyttleton accretion in three dimensions: the magnetized wind of a cold gas (Synge gas
// with three velocity dimensions; rest-mass density 1, velocity 0.3 along x as the Eulerian
// observers see it, pressure 1/60, and a field along x, sqrt(gamma) B^x = 0.2, without divergence:
// 2 p / 0.2^2 = 0.83) past a Kerr black hole of mass M = 1 and spin a = 0.9, for general
// relativistic ideal MHD, with the finite-volume solver (3x, 48^3 cells), HLL in the locally flat
// frame of each face and GLM cleaning (c_h set each step, no damping). The wind fills the box at
// the start. The hole is at the centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates;
// the cells whose centre lies inside of its outer horizon are excised (spacetime.use_excision):
// they stay empty, and their surface, the faces between a live cell and an excised one, is a copy
// boundary (excision_bc of the equation object), so that the gas leaves through it. The wind is
// held at the lower x edge (fixed function), and the other edges copy; to t = 10. The state is
// sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field index up.
// Variant of rt_gr_mhd_coord_ks_bhl_3x with the other Riemann solver; GR MHD twin of
// rt_gr_euler_coord_ks_bhl_tetrad_3x, from which it differs by the field, the Riemann solver
// (HLL for HLLC), the mesh (48^3 cells for 64^3) and cfl_frac (0.7 for 0.9, see gkyl_wv_mhd.h).
// Figures of merit (48 x 48 x 48 cells, 30 steps): the 1944 excised cells are zero at the end; over
// the run the sum of the cell averages of sqrt(gamma) D over the live cells changes by the factor
// 1.930 (rt_gr_euler_coord_ks_bhl_tetrad_3x: 1.919 on 64^3 cells); at the end the largest
// |sqrt(gamma) B| is 5.46 (0.2 at the start) and the largest |sqrt(gamma) psi| 0.500. The problem
// is mirror symmetric in z, and so is the state, to round-off, as in
// rt_gr_euler_coord_ks_bhl_tetrad_3x.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  int vdim; // Velocity dimensions of the gas (Synge equation of state).
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double rho_wind; // Rest-mass density of the wind.
  double u_wind; // Velocity of the wind (x-direction), as the Eulerian observers see it.
  double p_wind; // Pressure of the wind.
  double mag_wind; // Densitized field of the wind (x-direction), sqrt(gamma) B^x.
  double x_up; // Half width of the box.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double cfl_frac; // CFL coefficient.
  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  int vdim = 3; // Velocity dimensions of the gas (Synge equation of state).
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.9; // Black-hole spin parameter a = J / M.
  double rho_wind = 1.0; // Rest-mass density of the wind.
  double u_wind = 0.3; // Velocity of the wind (x-direction), as the Eulerian observers see it.
  double p_wind = 1.0 / 60.0; // Pressure of the wind.
  double mag_wind = 0.2; // Densitized field of the wind (x-direction), sqrt(gamma) B^x.
  double x_up = 5.0; // Half width of the box.

  // Simulation parameters.
  int Nx = 48; // Cell count (x-direction).
  int Ny = 48; // Cell count (y-direction).
  int Nz = 48; // Cell count (z-direction).
  double cfl_frac = 0.7; // CFL coefficient.
  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .vdim = vdim,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .rho_wind = rho_wind,
    .u_wind = u_wind,
    .p_wind = p_wind,
    .mag_wind = mag_wind,
    .x_up = x_up,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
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

// Context of the initial condition: the parameters, the equation object and the spacetime.
struct wind_ctx {
  const struct test_ctx *par;
  const struct gkyl_wv_eqn *equation;
  const struct gkyl_gr_spacetime *spacetime;
};

// The wind: uniform rest-mass density and pressure, a uniform velocity along x as the Eulerian
// observers see it and a uniform densitized field along x. The state is sqrt(gamma) [D, S_x, S_y,
// S_z, tau, B^x, B^y, B^z, psi]; the points of the excision region start empty.
void
evalWindInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct wind_ctx *wind = ctx;
  const struct gkyl_gr_spacetime *spacetime = wind->spacetime;
  double x = xn[0], y = xn[1], z = xn[2];

  for (int i = 0; i < 9; ++i) {
    fout[i] = 0.0;
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, 0.0, x, y, z, &in_excision_region);
  if (!in_excision_region) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, x, y, z, &mp);
    double metric_inv[3][3];
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, metric_inv));
    double vel[3] = {wind->par->u_wind, 0.0, 0.0};
    double mag[3] = {wind->par->mag_wind / sqrt_det, 0.0, 0.0};
    gkyl_wv_gr_mhd_cons_vars(
      wind->equation, &mp, wind->par->rho_wind, wind->par->p_wind, vel, mag, 0.0, fout
    );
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Fluid equations: GLM cleaning (c_h set each step, no damping).
  struct gkyl_wv_eqn *eqn = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = ctx.vdim,
    .rp_type = WV_GR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_no_damping = true,
    .excision_bc = GKYL_WV_EXCISION_COPY,
    .use_gpu = app_args.use_gpu,
  });

  struct wind_ctx wind = {.par = &ctx, .equation = eqn, .spacetime = spacetime};

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = eqn,
    .init = evalWindInit,
    .ctx = &wind,
    // The wind is held at the lower x edge.
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcz = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {
    .ndim = 3,
    .lower = {-ctx.x_up, -ctx.x_up, -ctx.x_up},
    .upper = {ctx.x_up, ctx.x_up, ctx.x_up},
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
    .cfl_frac = ctx.cfl_frac,

    // The cells in the excision region of the spacetime are masked.
    .spacetime = {.metric = spacetime, .use_excision = true},

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
