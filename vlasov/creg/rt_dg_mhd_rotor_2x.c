// MHD rotor with the DG MHD solver (2x, polynomial order 1, characteristic slope limiter and
// positivity limiter): the first rotor problem of Toth (2000), after Balsara & Spicer (1999). A
// dense disk (rho = 10, rim speed 2, radius 0.1, linear taper to 0.115) spins in a uniform field
// B_x = 5/sqrt(4 pi) of an ambient fluid at rest (rho = 1, p = 1, gas_gamma = 1.4) and launches
// torsional Alfven waves; copy boundaries, to t = 0.15. The HLLD flux (Miyoshi & Kusano 2005) and
// the GLM correction with c_h set each step (damping alpha = 0.4). The DG twin of
// moments/creg/rt_mhd_rotor.c.
// G. Toth (2000), "The div B = 0 constraint in shock-capturing magnetohydrodynamics codes", J.
// Comput. Phys. 161, 605.
//
// Figures of merit (serendipity p1, 128 x 128 cells, 527 steps): density 0.474 to 10.125, pressure
// 0.037 to 1.894, largest |B| 2.255 and |u| 1.145 (rt_mhd_rotor.c at 128 x 128 cells: 0.586 to
// 11.044, 0.035 to 1.939, 2.243 and 1.225). The mass changes by -9.3e-8 of its initial value (the
// fluxes through the copy boundaries) and the energy by -4.5e-5. The mean |div B| dx/|B|, with
// central differences of the cell averages, is 1.2e-3 (rt_mhd_rotor.c: 2.1e-3), and |psi| stays
// below 0.050.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct rotor_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.
  double rho_in; // Fluid mass density (disk).
  double rho_out; // Fluid mass density (ambient).
  double p; // Fluid pressure.
  double u0; // Rim speed of the disk.
  double r0; // Radius of the disk.
  double r1; // Outer radius of the taper.
  double B0; // Magnetic field strength (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double glm_alpha; // Damping of the GLM correction potential.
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

struct rotor_ctx
create_ctx(void)
{
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.
  double rho_in = 10.0; // Fluid mass density (disk).
  double rho_out = 1.0; // Fluid mass density (ambient).
  double p = 1.0; // Fluid pressure.
  double u0 = 2.0; // Rim speed of the disk.
  double r0 = 0.1; // Radius of the disk.
  double r1 = 0.115; // Outer radius of the taper.
  double B0 = 5.0 / sqrt(4.0 * pi); // Magnetic field strength (x-direction).

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 128; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double glm_alpha = 0.4; // Damping of the GLM correction potential.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.15; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct rotor_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rho_in = rho_in,
    .rho_out = rho_out,
    .p = p,
    .u0 = u0,
    .r0 = r0,
    .r1 = r1,
    .B0 = B0,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .glm_alpha = glm_alpha,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct rotor_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mu0 = app->mu0;
  double u0 = app->u0, r0 = app->r0, r1 = app->r1;
  double r = sqrt(x * x + y * y);

  double rho = app->rho_out; // Fluid mass density.
  double u = 0.0; // Fluid velocity (x-direction).
  double v = 0.0; // Fluid velocity (y-direction).
  if (r < r0) {
    rho = app->rho_in;
    u = -u0 * y / r0;
    v = u0 * x / r0;
  } else if (r < r1) {
    double f = (r1 - r) / (r1 - r0); // Linear taper between the disk and the ambient fluid.
    rho = app->rho_out + (app->rho_in - app->rho_out) * f;
    u = -f * u0 * y / r;
    v = f * u0 * x / r;
  }
  double w = 0.0; // Fluid velocity (z-direction).
  double p = app->p; // Fluid pressure.

  double Bx = app->B0; // Magnetic field (x-direction).
  double By = 0.0; // Magnetic field (y-direction).
  double Bz = 0.0; // Magnetic field (z-direction).

  double mom_x = rho * u; // Fluid momentum density (x-direction).
  double mom_y = rho * v; // Fluid momentum density (y-direction).
  double mom_z = rho * w; // Fluid momentum density (z-direction).
  double Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) +
                (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0); // Fluid total energy density.

  // [rho, rho u, E, B, psi], with psi = 0.
  fout[0] = rho;
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  fout[4] = Etot;
  fout[5] = Bx;
  fout[6] = By;
  fout[7] = Bz;
  fout[8] = 0.0;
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

  struct rotor_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations: GLM with c_h set each step (glm_ch = 0).
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .rp_type = WV_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = ctx.glm_alpha,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = mhd,
    .limit_fluid = true,
    .init = evalMHDInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 1,
    .species = {{.name = "mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
