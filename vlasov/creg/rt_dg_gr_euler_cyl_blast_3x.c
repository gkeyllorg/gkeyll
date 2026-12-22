// Spherical blast in a closed sector of the cylindrical chart of Minkowski space with the DG
// general relativistic Euler solver (3x), an ideal gas, the HLLC flux and the characteristic slope
// limiter: rt_dg_euler_cyl_blast_3x for the general relativistic Euler equations, with the blast of
// rt_dg_sr_euler_wavy_blast_3x. The chart (geometry) has the coordinates (r, z, phi); the state is
// sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r, with the momentum index down in the basis
// of the chart; the initial condition and the output hold that state (the primitive variables are
// written without sqrt(gamma)). The sector is 0.5 < r < 1.5, |z| < 0.5, |phi| < pi/6, with
// reflecting walls on its six faces. A gas at rest with the rest-frame mass density 1 and
// gas_gamma = 1.4 has the pressure 1 (Theta = p / rho = 1) in a sphere of radius 0.1 around the
// point (r, z, phi) = (1, 0, 0) and 1e-5 around it; t_end = 1.25, when the shock is about to reach
// the walls, each 0.5 from the point. The slope limiter limits the state divided by sqrt(gamma) at
// the nodes, with the momentum in the orthonormal frames of the nodes. The blast starts
// relativistic and slows into the Newtonian regime, where it tends to the spherical similarity
// solution of the point blast (J. R. Kamm and F. X. Timmes (2007), "On efficient generation of
// numerically robust Sedov solutions", Los Alamos report LA-UR-07-2849) with the energy of the
// sphere, which no coordinate of the chart follows.
//
// Figures of merit (serendipity p1, 32 x 32 x 32 cells, 244 steps), a cell average of the
// rest-frame density being its integral over the cell with the volume element r, over that of r:
// the integrated tau at t = 0 exceeds that of the ambient gas by 0.01050
// (4/3 pi 0.1^3 1 / 0.4 = 0.01047 for the sphere), which puts the shock of the similarity solution
// at R = (E t^2 / (alpha rho))^(1/5) = 0.4539, alpha = 0.851072; the density cell averages differ
// from those of the similarity solution by 9.5% of the mean density (L1, weighted with the cell
// volumes); the largest is 3.125 and the smallest 0.0140, against 3.812 for the largest of the
// similarity solution; the largest speed is 0.1205; the cell averages of the state are symmetric
// under the reflections of z and of phi to round-off (below 1e-13 of the largest), and D and tau
// are conserved to round-off (below 2e-13 of their initial values).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct gr_euler_cyl_blast_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
  double p_in; // Fluid pressure inside the sphere.
  double p_out; // Fluid pressure outside the sphere.
  double r_blast; // Radius of the sphere.

  // Simulation parameters.
  int Nr; // Cell count (r-direction).
  int Nz; // Cell count (z-direction).
  int Np; // Cell count (phi-direction).
  double r_inn; // Inner radius of the sector.
  double r_out; // Outer radius of the sector.
  double Lz; // Domain size (z-direction).
  double Lphi; // Opening angle of the sector.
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

struct gr_euler_cyl_blast_ctx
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
  int Nr = 32; // Cell count (r-direction).
  int Nz = 32; // Cell count (z-direction).
  int Np = 32; // Cell count (phi-direction).
  double r_inn = 0.5; // Inner radius of the sector.
  double r_out = 1.5; // Outer radius of the sector.
  double Lz = 1.0; // Domain size (z-direction).
  double Lphi = pi / 3.0; // Opening angle of the sector.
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

  struct gr_euler_cyl_blast_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p_in = p_in,
    .p_out = p_out,
    .r_blast = r_blast,
    .Nr = Nr,
    .Nz = Nz,
    .Np = Np,
    .r_inn = r_inn,
    .r_out = r_out,
    .Lz = Lz,
    .Lphi = Lphi,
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

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gr_euler_cyl_blast_ctx *app = ctx;
  double r = xn[0], z = xn[1], phi = xn[2];

  // Gas at rest with a sphere of high pressure around the point (x, y, z) = (1, 0, 0).
  double x = r * cos(phi) - 1.0, y = r * sin(phi);
  double dist = sqrt(x * x + y * y + z * z);
  double p = dist < app->r_blast ? app->p_in : app->p_out;

  double sqrt_det = r; // Square root of the determinant of the spatial metric.

  // Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau] of the gas at rest, momentum index
  // down: D = rho and tau = p / (gas_gamma - 1).
  fout[0] = sqrt_det * app->rho0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = sqrt_det * p / (app->gas_gamma - 1.0);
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

  struct gr_euler_cyl_blast_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nz);
  int NP = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Np);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  // Spacetime: Minkowski.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .init = evalInit,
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
    .lower = {ctx.r_inn, -0.5 * ctx.Lz, -0.5 * ctx.Lphi},
    .upper = {ctx.r_out, 0.5 * ctx.Lz, 0.5 * ctx.Lphi},
    .cells = {NR, NZ, NP},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        // Chart of flat space: cylindrical, with the grid in (r, z, phi).
        .chart = GKYL_CHART_CYL,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
