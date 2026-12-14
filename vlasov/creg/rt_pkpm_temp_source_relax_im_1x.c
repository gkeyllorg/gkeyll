// Relaxation of the temperature and of the pressure anisotropy under the BGK-form temperature
// source nu_Q (f_M(n, u, T_Q) - f) and BGK self-collisions with the PKPM system of equations (1x,
// normalized parallel velocity w = v_par/xi), implicit update: the backward-Euler twin of
// rt_pkpm_temp_source_relax_1x.c at 100 times its source rate and collision frequency.
// Two homogeneous neutral species start as drifting bi-Maxwellians at T = 1 with T_par/T = 1.4 and
// T_perp/T = 0.8. The source of the first has T_Q = 10 (heating, T_Q/T = 10 initially) and that of
// the second T_Q = 0.1 (cooling). A static magnetic field along x sets the field direction. Source
// rate 100 and collision frequency nu_c = 100 for both species, with nu_Q dt between 1.60 and 1.73
// (0.85 in the two shortened final steps; the explicit twin starts at nu_Q dt = 0.032). The
// collisions are self-collisions only: the two species are independent cases sharing a run, and the
// kinetic implicit BGK of the Vlasov partner takes no cross collisions.
// vlasov/creg/rt_vlasov_temp_source_relax_im_1x2v.c is the same case with the Vlasov solver in two
// velocity dimensions (T = (T_xx + T_yy)/2, the collisions exchange energy between T_xx and T_yy)
// where PKPM has three degrees of freedom (T = (T_par + 2 T_perp)/3): it checks the same per-step
// factors on a different system.
// The two operators take one backward-Euler step together in each SSP-RK3 stage, over the time
// weight of the stage, with their frequencies summed, so a step multiplies a quantity relaxing at
// the rate nu by R(nu dt), R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3) (0.337
// at z = 1.73, 0.188 at z = 3.46). The collisions leave the temperature to the source, which
// multiplies T - T_Q by R(nu_Q dt), and the pressure anisotropy decays by R((nu_c + nu_Q) dt).
// The stages combine the distributions with weights that follow the temperature change of the
// implicit steps, so the combination is linear in the pressure components although the temperature
// changes seven-fold in the first step of the heated species.
// Figures of merit (2 x 48 cells, to t = 0.5): density and momentum are conserved to round-off and
// the constraints stay at [1, 0, 1]. Each step multiplies T - T_Q by R(nu_Q dt) to within 1e-9 and
// the pressure anisotropy p_par - p_perp by R((nu_c + nu_Q) dt) to within 2e-6 over the 12 steps in
// which it exceeds 1e-9 of its initial value, and the temperature stays between T_0 and T_Q: 6.9697
// and 0.40303 after the first step.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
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

struct relax_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Species mass.
  double charge; // Species charge.

  double n0; // Reference number density.
  double T0; // Initial temperature.
  double Tpar_over_T; // Initial parallel temperature / temperature.
  double ux0; // Flow velocity (x-direction, along the field).
  double uy0; // Flow velocity (y-direction).
  double nu_Q; // Rate of the temperature source.
  double nu; // Collision frequency.
  double T_heat; // Temperature of the source of the heated species.
  double T_cool; // Temperature of the source of the cooled species.
  double B0; // Magnetic field along x (sets the field direction b).

  // Derived physical quantities (using normalized code units).
  double Tperp_over_T; // Initial perpendicular temperature / temperature.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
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

struct relax_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Species mass.
  double charge = 0.0; // Species charge.

  double n0 = 1.0; // Reference number density.
  double T0 = 1.0; // Initial temperature.
  double Tpar_over_T = 1.4; // Initial parallel temperature / temperature.
  double ux0 = 0.5; // Flow velocity (x-direction, along the field).
  double uy0 = 0.3; // Flow velocity (y-direction).
  double nu_Q = 100.0; // Rate of the temperature source.
  double nu = 100.0; // Collision frequency.
  double T_heat = 10.0; // Temperature of the source of the heated species.
  double T_cool = 0.1; // Temperature of the source of the cooled species.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  // Derived physical quantities (using normalized code units).
  double Tperp_over_T =
    0.5 * (3.0 - Tpar_over_T); // Initial perpendicular temperature / temperature.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 2.5; // Domain size (configuration space: x-direction).
  double vx_max = 8.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct relax_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .T0 = T0,
    .Tpar_over_T = Tpar_over_T,
    .ux0 = ux0,
    .uy0 = uy0,
    .nu_Q = nu_Q,
    .nu = nu,
    .T_heat = T_heat,
    .T_cool = T_cool,
    .B0 = B0,
    .Tperp_over_T = Tperp_over_T,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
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
evalDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;
  double Tpar_over_T = app->Tpar_over_T;
  double Tperp_over_T = app->Tperp_over_T;

  // Bi-Maxwellian in w = v_par/xi: F has variance T_par/T and G = (T_perp/T) F.
  double F = exp(-w * w / (2.0 * Tpar_over_T)) / sqrt(2.0 * pi * Tpar_over_T);

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = Tperp_over_T * F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double mass = app->mass;
  double n0 = app->n0;
  double T0 = app->T0;
  double ux0 = app->ux0;
  double uy0 = app->uy0;

  double rho = mass * n0; // Mass density.
  double E = 0.5 * rho * (ux0 * ux0 + uy0 * uy0) + 1.5 * n0 * T0; // Total energy density.

  // Set fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ux0;
  fout[2] = rho * uy0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double nu_Q = app->nu_Q;

  // Set rate of the temperature source.
  fout[0] = nu_Q;
}

void
evalHeatSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double T_heat = app->T_heat;

  // Set temperature of the source of the heated species.
  fout[0] = T_heat;
}

void
evalCoolSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double T_cool = app->T_cool;

  // Set temperature of the source of the cooled species.
  fout[0] = T_cool;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  struct relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Heated species.
  struct gkyl_vlasov_kinetic_species heat_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalHeatSourceTemp,
        .temp_shape_ctx = &ctx,
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species heat_fluid = {.init = evalFluidInit, .ctx = &ctx};

  // Cooled species.
  struct gkyl_vlasov_kinetic_species cool_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalCoolSourceTemp,
        .temp_shape_ctx = &ctx,
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species cool_fluid = {.init = evalFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .is_static = true,
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "heat",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = heat_kinetic,
         .fluid = heat_fluid,
       },
       {
         .name = "cool",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = cool_kinetic,
         .fluid = cool_fluid,
       }},

    .field = field,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
