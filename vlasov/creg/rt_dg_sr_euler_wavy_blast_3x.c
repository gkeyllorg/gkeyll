// Spherical blast in a closed cube with the DG special relativistic Euler solver on a mapped grid
// (3x), an ideal gas, the HLLC flux and the characteristic slope limiter:
// rt_dg_euler_wavy_blast_3x.c for the special relativistic Euler equations. The unit cube is mapped
// onto itself by the non-orthogonal sinusoidal map of rt_dg_euler_wavy_free_stream_3x,
// x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w), y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w),
// z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w), a = 0.03, with reflecting walls on its six faces;
// the evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum
// in the Cartesian components. A gas at rest with the rest-frame mass density 1 and gas_gamma = 1.4
// has the pressure 1 (Theta = p / rho = 1) in a sphere of radius 0.1 around the centre of the cube
// and 1e-5 around it, the ratio of the pressures of rt_dg_euler_wavy_blast_3x.c; t_end = 1.25, when
// the shock is about to reach the walls. The slope limiter limits the physical state at the nodes
// with the characteristics of the directions of the map. The blast starts relativistic and slows
// into the Newtonian regime, where it tends to the spherical similarity solution of the point blast
// (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of numerically robust Sedov
// solutions", Los Alamos report LA-UR-07-2849) with the energy of the sphere.
//
// Figures of merit (serendipity p1, 32 x 32 x 32 cells, 253 steps), the density of a cell being the
// cell average of the rest-frame density of the primitive variables over the computational cell,
// against the average of the similarity solution over the same cell: the integrated energy (tau) at
// t = 0 exceeds that of the ambient gas by 0.01043 (4/3 pi 0.1^3 1 / 0.4 = 0.01047 for the sphere),
// which puts the shock of the similarity solution at R = (E t^2 / (alpha rho))^(1/5) = 0.4533,
// alpha = 0.851072; the density of the cells differs from that of the similarity solution by 10.5%
// of the mean density (L1, weighted with the cell volumes); the largest is 3.315 and the smallest
// 0.0140, against 3.770 for the largest of the similarity solution; the largest speed is 0.121; D
// and tau are conserved to round-off (below 3e-14 of their initial values).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sr_euler_wavy_blast_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
  double p_in; // Fluid pressure inside the sphere.
  double p_out; // Fluid pressure outside the sphere.
  double r_blast; // Radius of the sphere.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double L; // Domain size (every direction).
  double map_amp; // Amplitude of the sinusoidal map.
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_euler_wavy_blast_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Rest-frame mass density.
  double p_in = 1.0; // Fluid pressure inside the sphere.
  double p_out = 1.0e-5; // Fluid pressure outside the sphere.
  double r_blast = 0.1; // Radius of the sphere.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  int Nz = 32; // Cell count (z-direction).
  double L = 1.0; // Domain size (every direction).
  double map_amp = 0.03; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.25; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_wavy_blast_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p_in = p_in,
    .p_out = p_out,
    .r_blast = r_blast,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .L = L,
    .map_amp = map_amp,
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

// Non-orthogonal sinusoidal map of the cube onto itself.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_wavy_blast_ctx *app = ctx;
  double u = zc[0], v = zc[1], w = zc[2], a = app->map_amp, k = 2.0 * app->pi / app->L;
  double su = sin(k * u), sv = sin(k * v), sw = sin(k * w);
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(2.0 * k * v) * sw;
  xp[2] = w + a * su * sv * sin(2.0 * k * w);
}

void
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_blast_ctx *app = ctx;
  double x = xn[0] - 0.5 * app->L, y = xn[1] - 0.5 * app->L, z = xn[2] - 0.5 * app->L;

  // Gas at rest with a sphere of high pressure around the centre of the cube.
  double r = sqrt(x * x + y * y + z * z);
  double p = r < app->r_blast ? app->p_in : app->p_out;

  double rho = app->rho0;

  // Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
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

  struct sr_euler_wavy_blast_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
    .bcz = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {0.0, 0.0, 0.0},
    .upper = {ctx.L, ctx.L, ctx.L},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 1,
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
