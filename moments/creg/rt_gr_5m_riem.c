// Two-fluid shock tube of electrons and protons in flat space with the general relativistic Euler
// and Maxwell equations as separate species (c = 1), coupled in the orthonormal frame of the
// Eulerian observer (gkyl_gr_fluid_em_source): the relativistic counterpart of the two-fluid shock
// of entry JE4 of Ammar's Simulation Journal
// (https://ammar-hakim.org/sj/je/je4/je4-twofluid-shock.html; rt_5m_riem.c), with the species and
// units of JE4 and the amplitudes of the relativistic Brio-Wu shock tube (Balsara 2001, test 1). It
// is the problem of rt_sr_5m_riem.c, and that of rt_gr_multifluid_riem.c in units with epsilon_0 =
// mu_0 = 1 instead of the Gaussian ones of that input (4 pi J in Ampere's law): with the charge
// times sqrt(4 pi) and the field over sqrt(4 pi) both give the same solution (L1 differences at
// 2048 cells: 3.5e-4 of the electron density, 2.5e-3 of E, 1.2e-3 of B). The step is the symmetric
// sequence of the finite-volume solver with one implicit fluid-Maxwell source step in the middle of
// the transport (source_split = GKYL_MOMENT_SOURCE_MIDDLE).
//
// Figures of merit at t = 0.4 (1024 cells, 216 steps): the L1 differences from the special
// relativistic solution of rt_sr_5m_riem.c are 9.1e-4 (electron density), 1.7e-3 (electron
// momentum), 3.3e-4 (proton density), 5.1e-5 (E) and 1.1e-5 (B) of the L1 norms, and fall with
// more cells (3.9e-4, 7.0e-4, 8.4e-5, 2.5e-5 and 5.2e-6 with 4096).
// Lua twin: moments/luareg/rt_gr_5m_riem.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_maxwell.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct riem_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rhol_ion; // Left ion mass density.
  double rhor_ion; // Right ion mass density;
  double pl; // Left electron/ion pressure.
  double pr; // Right electron/ion pressure.

  double Bx; // Total magnetic field (x-direction).
  double Byl; // Left total magnetic field (y-direction).
  double Byr; // Right total magnetic field (y-direction).

  // Derived physical quantities (using normalized code units).
  double rhol_elc; // Left electron mass density.
  double rhor_elc; // Right electron mass density.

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

  struct gkyl_wv_eqn *equation; // Equation object (for the conserved state of the primitives).
};

struct riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.
  double mass_ion = 1.0; // Proton mass.
  double charge_ion = 1.0; // Proton charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double rhol_ion = 1.0; // Left ion mass density.
  double rhor_ion = 0.125; // Right ion mass density;
  double pl = 1.0; // Left electron/ion pressure.
  double pr = 0.1; // Right electron/ion pressure.

  double Bx = 0.5; // Total magnetic field (x-direction).
  double Byl = 1.0; // Left total magnetic field (y-direction).
  double Byr = -1.0; // Right total magnetic field (y-direction).

  // Derived physical quantities (using normalized code units).
  double rhol_elc = rhol_ion * mass_elc / mass_ion; // Left electron mass density.
  double rhor_elc = rhor_ion * mass_elc / mass_ion; // Right electron mass density.

  // Simulation parameters.
  int Nx = 1024; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riem_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .rhol_ion = rhol_ion,
    .rhor_ion = rhor_ion,
    .pl = pl,
    .pr = pr,
    .Bx = Bx,
    .Byl = Byl,
    .Byr = Byr,
    .rhol_elc = rhol_elc,
    .rhor_elc = rhor_elc,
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

// State of a species at rest with the mass density rhol and the pressure pl left of the middle of the
// domain, and rhor and pr right of it.
static void
species_init(const struct riem_ctx *app, double rhol, double rhor, double x, double *fout)
{
  bool is_left = x < 0.5 * app->Lx;
  double rho = is_left ? rhol : rhor, p = is_left ? app->pl : app->pr;
  gkyl_wv_sr_euler_cons_vars(app->equation, rho, p / rho, (double[]){0.0, 0.0, 0.0}, fout);
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct riem_ctx *app = ctx;
  species_init(app, app->rhol_elc, app->rhor_elc, xn[0], fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct riem_ctx *app = ctx;
  species_init(app, app->rhol_ion, app->rhor_ion, xn[0], fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct riem_ctx *app = ctx;
  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = app->Bx;
  fout[4] = xn[0] < 0.5 * app->Lx ? app->Byl : app->Byr;
  fout[5] = 0.0;
  // Set correction potentials.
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Electron/ion equations.
  struct gkyl_wv_gr_euler_inp gr_euler_inp = {
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_gr_euler_inew(&gr_euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_gr_euler_inew(&gr_euler_inp);
  ctx.equation = elc_euler;

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_euler,

    .init = evalElcInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_euler,

    .init = evalIonInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Field.
  struct gkyl_wv_eqn *gr_maxwell = gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){
    .b_fact = 1.0,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
  });

  struct gkyl_moment_species field = {
    .name = "field",
    .equation = gr_maxwell,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Geometry: flat space.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 3,
    .species = {elc, ion, field},
    .source_split = GKYL_MOMENT_SOURCE_MIDDLE,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(gr_maxwell);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
