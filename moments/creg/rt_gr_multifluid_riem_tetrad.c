// Two-fluid shock tube of electrons and protons in flat space with the general relativistic
// two-fluid equations (gkyl_wv_gr_twofluid_tetrad) and Gaussian units of the charge and the field
// (4 pi J in Ampere's law): the relativistic counterpart of the two-fluid shock of entry JE4 of
// Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je4/je4-twofluid-shock.html;
// rt_5m_riem.c), with the species of JE4 and the amplitudes of the relativistic Brio-Wu shock tube
// (Balsara 2001, test 1), as in rt_sr_5m_riem.c and rt_gr_5m_riem.c.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_twofluid_tetrad.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct multifluid_riem_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma_elc; // Adiabatic index (electrons).
  double gas_gamma_ion; // Adiabatic index (ions).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rhol_ion; // Left ion mass density.
  double rhor_ion; // Right ion mass density;
  double pl; // Left electron/ion pressure.
  double pr; // Right electron/ion pressure.

  double Bx; // Total magnetic field (x-direction).
  double Byl; // Left total magneic field (y-direction).
  double Byr; // Right total magnetic field (y-direction).

  bool has_collision; // Whether to include collisions.
  double nu_base_ei; // Base electron-ion collision frequency.

  double light_speed; // Speed of light.
  double e_fact; // Factor of speed of light for electric field correction.
  double b_fact; // Factor of speed of light for magnetic field correction.

  // Derived physical quantities (using normalized code units).
  double rhol_elc; // Left electron mass density.
  double rhor_elc; // Right electron mass density.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge; // Spacetime gauge choice.
  int reinit_freq; // Spacetime reinitialization frequency.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct multifluid_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma_elc = 2.0; // Adiabatic index (electrons).
  double gas_gamma_ion = 2.0; // Adiabatic index (ions).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Proton mass.
  double charge_ion = 1.0; // Proton charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double rhol_ion = 1.0; // Left ion mass density.
  double rhor_ion = 0.125; // Right ion mass density;
  double pl = 1.0; // Left electron/ion pressure.
  double pr = 0.1; // Right electron/ion pressure.

  double Bx = 0.5; // Total magnetic field (x-direction).
  double Byl = 1.0; // Left total magneic field (y-direction).
  double Byr = -1.0; // Right total magnetic field (y-direction).

  bool has_collision = false; // Whether to include collisions.
  double nu_base_ei = 0.5; // Base electron-ion collision frequency.

  double light_speed = 1.0; // Speed of light.
  double e_fact = 0.0; // Factor of speed of light for electric field correction.
  double b_fact = 0.0; // Factor of speed of light for magnetic field correction.

  // Derived physical quantities (using normalized code units).
  double rhol_elc = rhol_ion * mass_elc / mass_ion; // Left electron mass density.
  double rhor_elc = rhor_ion * mass_elc / mass_ion; // Right electron mass density.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Simulation parameters.
  int Nx = 4096; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge = GKYL_STATIC_GAUGE; // Spacetime gauge choice.
  int reinit_freq = 100; // Spacetime reinitialization frequency.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct multifluid_riem_ctx ctx = {
    .gas_gamma_elc = gas_gamma_elc,
    .gas_gamma_ion = gas_gamma_ion,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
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
    .has_collision = has_collision,
    .nu_base_ei = nu_base_ei,
    .light_speed = light_speed,
    .e_fact = e_fact,
    .b_fact = b_fact,
    .rhol_elc = rhol_elc,
    .rhor_elc = rhor_elc,
    .spacetime = spacetime,
    .Nx = Nx,
    .Lx = Lx,
    .cfl_frac = cfl_frac,
    .spacetime_gauge = spacetime_gauge,
    .reinit_freq = reinit_freq,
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
evalGRTwoFluidTetradInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0];
  struct multifluid_riem_ctx *app = ctx;

  double gas_gamma_elc = app->gas_gamma_elc;
  double gas_gamma_ion = app->gas_gamma_ion;

  double rhol_elc = app->rhol_elc;
  double rhor_elc = app->rhor_elc;

  double rhol_ion = app->rhol_ion;
  double rhor_ion = app->rhor_ion;

  double pl = app->pl;
  double pr = app->pr;

  double Bx = app->Bx; // Total magnetic field (x-direction).
  double Byl = app->Byl;
  double Byr = app->Byr;

  double Lx = app->Lx;

  double Dx = 0.0; // Total electric field (x-direction).
  double Dy = 0.0; // Total electric field (y-direction).
  double Dz = 0.0; // Total electric field (z-direction).

  double By = 0.0;
  double Bz = 0.0; // Total magnetic field (z-direction).

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  double rhoe = 0.0;
  double rhoi = 0.0;
  double p = 0.0;

  if (x < 0.5 * Lx) {
    rhoe = rhol_elc; // Electron mass density (left).
    rhoi = rhol_ion; // Ion mass density (left).
    p = pl; // Electron/ion pressure (left).
  } else {
    rhoe = rhor_elc; // Electron mass density (right).
    rhoi = rhor_ion; // Ion mass density (right).
    p = pr; // Electron/ion pressure (right).
  }

  if (x < 0.5 * Lx) {
    By = Byl; // Total magnetic field (y-direction, left).
  } else {
    By = Byr; // Total magnetic field (y-direction, right).
  }

  double spatial_det, lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  bool in_excision_region;

  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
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

  double We = 1.0;
  double Wi = 1.0;

  double he = 1.0 + ((p / rhoe) * (gas_gamma_elc / (gas_gamma_elc - 1.0)));
  double hi = 1.0 + ((p / rhoi) * (gas_gamma_ion / (gas_gamma_ion - 1.0)));

  double rhoe_rel = sqrt(spatial_det) * rhoe * We; // Electron relativistic mass density.
  double mome_x = 0.0; // Electron momentum density (x-direction).
  double mome_y = 0.0; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).
  double Ee_tot = sqrt(spatial_det) *
                  ((rhoe * he * (We * We)) - p - (rhoe * We)); // Electron total energy density.

  double rhoi_rel = sqrt(spatial_det) * rhoi * Wi; // Ion relativistic mass density.
  double momi_x = 0.0; // Ion momentum density (x-direction).
  double momi_y = 0.0; // Ion momentum density (y-direction).
  double momi_z = 0.0; // Ion momentum density (z-direction).
  double Ei_tot =
    sqrt(spatial_det) * ((rhoi * hi * (Wi * Wi)) - p - (rhoi * Wi)); // Ion total energy density.

  // Set electron relativistic mass density.
  fout[0] = rhoe_rel;
  // Set electron momentum density.
  fout[1] = mome_x;
  fout[2] = mome_y;
  fout[3] = mome_z;
  // Set electron total energy density.
  fout[4] = Ee_tot;

  // Set ion relativistic mass density.
  fout[5] = rhoi_rel;
  // Set ion momentum density.
  fout[6] = momi_x;
  fout[7] = momi_y;
  fout[8] = momi_z;
  // Set ion total energy density.
  fout[9] = Ei_tot;

  // Set electric field.
  fout[10] = Dx;
  fout[11] = Dy;
  fout[12] = Dz;
  // Set magnetic field.
  fout[13] = Bx;
  fout[14] = By;
  fout[15] = Bz;
  // Set correction potentials.
  fout[16] = 0.0;
  fout[17] = 0.0;

  // Set lapse gauge variable.
  fout[18] = lapse;
  // Set shift gauge variables.
  fout[19] = shift[0];
  fout[20] = shift[1];
  fout[21] = shift[2];

  // Set spatial metric tensor.
  fout[22] = spatial_metric[0][0];
  fout[23] = spatial_metric[0][1];
  fout[24] = spatial_metric[0][2];
  fout[25] = spatial_metric[1][0];
  fout[26] = spatial_metric[1][1];
  fout[27] = spatial_metric[1][2];
  fout[28] = spatial_metric[2][0];
  fout[29] = spatial_metric[2][1];
  fout[30] = spatial_metric[2][2];

  // Set extrinsic curvature tensor.
  fout[31] = extrinsic_curvature[0][0];
  fout[32] = extrinsic_curvature[0][1];
  fout[33] = extrinsic_curvature[0][2];
  fout[34] = extrinsic_curvature[1][0];
  fout[35] = extrinsic_curvature[1][1];
  fout[36] = extrinsic_curvature[1][2];
  fout[37] = extrinsic_curvature[2][0];
  fout[38] = extrinsic_curvature[2][1];
  fout[39] = extrinsic_curvature[2][2];

  // Set excision boundary conditions.
  if (in_excision_region) {
    fout[40] = -1.0;
  } else {
    fout[40] = 1.0;
  }

  // Set lapse function derivatives.
  fout[41] = lapse_der[0];
  fout[42] = lapse_der[1];
  fout[43] = lapse_der[2];
  // Set shift vector derivatives.
  fout[44] = shift_der[0][0];
  fout[45] = shift_der[0][1];
  fout[46] = shift_der[0][2];
  fout[47] = shift_der[1][0];
  fout[48] = shift_der[1][1];
  fout[49] = shift_der[1][2];
  fout[50] = shift_der[2][0];
  fout[51] = shift_der[2][1];
  fout[52] = shift_der[2][2];

  // Set spatial metric tensor derivatives.
  fout[53] = spatial_metric_der[0][0][0];
  fout[54] = spatial_metric_der[0][0][1];
  fout[55] = spatial_metric_der[0][0][2];
  fout[56] = spatial_metric_der[0][1][0];
  fout[57] = spatial_metric_der[0][1][1];
  fout[58] = spatial_metric_der[0][1][2];
  fout[59] = spatial_metric_der[0][2][0];
  fout[60] = spatial_metric_der[0][2][1];
  fout[61] = spatial_metric_der[0][2][2];

  fout[62] = spatial_metric_der[1][0][0];
  fout[63] = spatial_metric_der[1][0][1];
  fout[64] = spatial_metric_der[1][0][2];
  fout[65] = spatial_metric_der[1][1][0];
  fout[66] = spatial_metric_der[1][1][1];
  fout[67] = spatial_metric_der[1][1][2];
  fout[68] = spatial_metric_der[1][2][0];
  fout[69] = spatial_metric_der[1][2][1];
  fout[70] = spatial_metric_der[1][2][2];

  fout[71] = spatial_metric_der[2][0][0];
  fout[72] = spatial_metric_der[2][0][1];
  fout[73] = spatial_metric_der[2][0][2];
  fout[74] = spatial_metric_der[2][1][0];
  fout[75] = spatial_metric_der[2][1][1];
  fout[76] = spatial_metric_der[2][1][2];
  fout[77] = spatial_metric_der[2][2][0];
  fout[78] = spatial_metric_der[2][2][1];
  fout[79] = spatial_metric_der[2][2][2];

  // Set evolution parameter.
  fout[80] = 0.0;

  // Set spatial coordinates.
  fout[81] = x;
  fout[82] = 0.0;
  fout[83] = 0.0;

  if (in_excision_region) {
    for (int i = 0; i < 84; i++) {
      fout[i] = 0.0;
    }
    fout[40] = -1.0;
  }

  // Free all tensorial quantities.
  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
    gkyl_free(extrinsic_curvature[i]);
    gkyl_free(shift_der[i]);

    for (int j = 0; j < 3; j++) {
      gkyl_free(spatial_metric_der[i][j]);
    }
    gkyl_free(spatial_metric_der[i]);
  }
  gkyl_free(spatial_metric);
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

  struct multifluid_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_twofluid_tetrad = gkyl_wv_gr_twofluid_tetrad_new(
    ctx.mass_elc, ctx.mass_ion, ctx.charge_elc, ctx.charge_ion, ctx.gas_gamma_elc,
    ctx.gas_gamma_ion, ctx.light_speed, ctx.e_fact, ctx.b_fact, ctx.spacetime_gauge,
    ctx.reinit_freq, ctx.spacetime, app_args.use_gpu
  );

  struct gkyl_moment_species twofluid_tetrad = {
    .name = "gr_twofluid_tetrad",
    .equation = gr_twofluid_tetrad,

    .init = evalGRTwoFluidTetradInit,
    .force_low_order_flux = false, // Use HLL fluxes.
    .limiter = GKYL_MIN_MOD,
    .ctx = &ctx,

    .has_gr_twofluid = true,
    .gr_twofluid_mass_elc = ctx.mass_elc,
    .gr_twofluid_mass_ion = ctx.mass_ion,
    .gr_twofluid_charge_elc = ctx.charge_elc,
    .gr_twofluid_charge_ion = ctx.charge_ion,
    .gr_twofluid_gas_gamma_elc = ctx.gas_gamma_elc,
    .gr_twofluid_gas_gamma_ion = ctx.gas_gamma_ion,
    .gr_twofluid_e_fact = ctx.e_fact,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {twofluid_tetrad},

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
  gkyl_wv_eqn_release(gr_twofluid_tetrad);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
