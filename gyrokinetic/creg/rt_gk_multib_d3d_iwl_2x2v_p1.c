#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_gen_miller_eqdsk.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_multib.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_math.h>

#include <rt_arg_parse.h>

// Two-block version of rt_gk_d3d_iwl_num_2x2v_p1.c: block 0 is the closed field line
// region (core), block 1 the scrape-off layer (SOL). The input generates the Miller GEQDSK
// (the app's Miller initialization is single-block only) and both blocks use the IWL
// tokamak geometry, so their poloidal grids match at the LCFS. The psi grid and the LCFS
// position are those of the single-block input: Nx_core = 3 Nx_sol reproduces its grid.
// Profiles and sources are evaluated in the analytic input's radial coordinate
// x = r - (r_LCFS - 0.1), with r the Miller minor radius, and in the Miller angle.

// Define the context of the simulation. This is basically all the globals
struct gk_app_ctx {
  int cdim, vdim; // Dimensionality.

  // Geometry and magnetic field.
  double Zvert_axis; // Magnetic axis height [m].
  double Rmajor_axis; // Magnetic axis major radius [m].
  double a_shift; // Parameter in Shafranov shift.
  double kappa; // Elongation (=1 for no elongation).
  double delta; // Triangularity (=0 for no triangularity).
  double R0; // Major radius of the simulation box [m].
  double B0; // Magnetic field magnitude in the simulation box [T].
  double rminor_LCFS; // Miller minor radius of the LCFS [m].
  double x_inner; // Radial coordinate x of the LCFS [m].
  double x_LCFS; // Poloidal flux of the last closed flux surface [Wb/rad].
  struct gkyl_gen_miller_eqdsk_inp miller;
  gkyl_gen_miller_eqdsk *equilibrium; // Flux table for profile callbacks; owned by main.

  // Plasma parameters.
  double me;
  double qe;
  double mi;
  double qi;
  double n0;
  double Te0;
  double Ti0;
  double c_s;
  double rho_s;

  // Collisions.
  double nu_frac;

  // Source parameters.
  double n_srcOMP; // Amplitude of the OMP source
  double x_srcOMP; // Radial location of the OMP source.
  double Te_srcOMP; // Te for the OMP source.
  double Ti_srcOMP; // Ti for the OMP source.
  double sigma_srcOMP; // Radial spread of the OMP source.
  double n_srcGB; // Amplitude of the grad-B source
  double x_srcGB; // Radial location of the grad-B source.
  double sigma_srcGB; // Radial spread of the grad-B source.
  double bfac_srcGB; // Field aligned spread of the grad-B source.
  double Te_srcGB; // Te for the grad-B source.
  double Ti_srcGB; // Ti for the grad-B source.
  double floor_src; // Source floor.

  // Grid parameters.
  double Lx; // Domain size in radial direction.
  double Lz; // Domain size along magnetic field.
  double psi_min; // Poloidal flux of the inner surface [Wb/rad].
  double psi_max; // Poloidal flux of the outer surface [Wb/rad].
  double z_min;
  double z_max;
  int Nx_core; // Radial cells in the core block.
  int Nx_sol; // Radial cells in the SOL block.
  int Nz;
  int Nvpar;
  int Nmu;
  int cells_v[GKYL_MAX_VDIM]; // Number of cells in velocity space.
  int poly_order;
  double vpar_max_elc;
  double mu_max_elc;
  double vpar_max_ion;
  double mu_max_ion;

  double t_end; // End time.
  int num_frames; // Number of output frames.
  double
    write_phase_freq; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num; // Number of integrated diagnostics computations (=INT_MAX for every step).
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

static void
miller_kappa(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->kappa;
}

static void
miller_delta(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->delta;
}

static void
miller_a_shift(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->a_shift;
}

static double
qsafety(double R, void *ctx)
{
  // Cubic fit to the edge q profile of the analytic input. The fit is negative near the
  // axis, so inside R_join use a C1 quadratic in R-R_axis; the Miller generator integrates
  // psi outward from the axis. R_join lies inside the simulated inner surface.
  struct gk_app_ctx *app = ctx;
  const double a[] = {
    384.2108662176567, -2417.1050263480997, 5079.5143390131225, -3563.038325842346
  };
  const double R_join = 2.1;
  double Rq = GKYL_MAX2(R, R_join);
  double q = ((a[0] * Rq + a[1]) * Rq + a[2]) * Rq + a[3];
  if (R >= R_join) {
    return q;
  }
  double dqdR = (3. * a[0] * R_join + 2. * a[1]) * R_join + a[2];
  double c = dqdR / (2. * (R_join - app->Rmajor_axis));
  return q - c * (pow(R_join - app->Rmajor_axis, 2) - pow(R - app->Rmajor_axis, 2));
}

static double
psi_at_x(const struct gk_app_ctx *app, double x)
{
  // Convert the radial coordinate x of the analytic input to poloidal flux (psi).
  return gkyl_gen_miller_eqdsk_psi_at_r(app->equilibrium, x + app->rminor_LCFS - app->x_inner);
}

static double
x_at_psi(const struct gk_app_ctx *app, double psi)
{
  // Radial coordinate x of the analytic input for a given poloidal flux (psi).
  return gkyl_gen_miller_eqdsk_r_at_psi(app->equilibrium, psi) - app->rminor_LCFS + app->x_inner;
}

static double
theta_at_z(const struct gk_app_ctx *app, double z)
{
  // Miller angle for a given computational parallel coordinate.
  return gkyl_gen_miller_eqdsk_theta_at_theta_tok(app->equilibrium, z);
}

// Common source profiles.
static void
density_srcOMP(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double n_srcOMP = app->n_srcOMP;
  double x_srcOMP = app->x_srcOMP;
  double sigma_srcOMP = app->sigma_srcOMP;
  double floor_src = app->floor_src;

  fout[0] = n_srcOMP * (exp(-(pow(x - x_srcOMP, 2)) / (2. * pow(sigma_srcOMP, 2))) + floor_src);
}

static void
zero_func(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

// Electron source profiles.
static void
density_elc_srcGB(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]), z = theta_at_z(app, xn[1]);
  double n_srcGB = app->n_srcGB;
  double x_srcGB = app->x_srcGB;
  double sigma_srcGB = app->sigma_srcGB;
  double bfac_srcGB = app->bfac_srcGB;

  fout[0] = n_srcGB * exp(-pow(x - x_srcGB, 2) / (2. * pow(sigma_srcGB, 2))) *
            GKYL_MAX2(sin(z) * exp(-pow(fabs(z), 1.5) / (2 * pow(bfac_srcGB, 2))), 0.);
}

static void
temp_elc_srcOMP(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double x_srcOMP = app->x_srcOMP;
  double sigma_srcOMP = app->sigma_srcOMP;
  double Te_srcOMP = app->Te_srcOMP;

  if (x < x_srcOMP + 3 * sigma_srcOMP) {
    fout[0] = Te_srcOMP;
  } else {
    fout[0] = Te_srcOMP * 3. / 8.;
  }
}

static void
temp_elc_srcGB(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  fout[0] = app->Te_srcGB;
}

// Ion source profiles.
static void
density_ion_srcGB(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]), z = theta_at_z(app, xn[1]);
  double n_srcGB = app->n_srcGB;
  double x_srcGB = app->x_srcGB;
  double sigma_srcGB = app->sigma_srcGB;
  double bfac_srcGB = app->bfac_srcGB;

  fout[0] = -n_srcGB * exp(-pow(x - x_srcGB, 2) / (2. * pow(sigma_srcGB, 2))) *
            GKYL_MAX2(sin(z) * exp(-pow(fabs(z), 1.5) / (2 * pow(bfac_srcGB, 2))), 0.);
}

static void
temp_ion_srcOMP(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double x_srcOMP = app->x_srcOMP;
  double sigma_srcOMP = app->sigma_srcOMP;
  double Ti_srcOMP = app->Ti_srcOMP;

  if (x < x_srcOMP + 3 * sigma_srcOMP) {
    fout[0] = Ti_srcOMP;
  } else {
    fout[0] = Ti_srcOMP * 3. / 8.;
  }
}

static void
temp_ion_srcGB(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  fout[0] = app->Ti_srcGB;
}

// Ion initial conditions
static void
density_init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double n0 = app->n0;

  fout[0] = n0 * 1.1 * (0.5 * (1. + tanh(2. * (2. - 25. * x))) + 0.01);
}

static void
temp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double Ti0 = app->Ti0;

  fout[0] = Ti0 * ((1. / 3.) * (2. + tanh(2. * (2. - 25. * x))) + 0.01);
}

// Electron initial conditions
static void
temp_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double x = x_at_psi(app, xn[0]);
  double Te0 = app->Te0;

  fout[0] = Te0 * ((1. / 3.) * (2. + tanh(2. * (2. - 25. * x))) + 0.01);
}

static void
diffusion_D_func(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.5; // Diffusivity [m^2/s].
}

static bool
create_ctx(struct gk_app_ctx *out)
{
  // Build the Miller equilibrium and derive the simulation parameters from it.
  // Simulation context (out) must remain alive while geometry functions run.
  // Return true when the equilibrium was created successfully.

  int cdim = 2, vdim = 2; // Dimensionality.

  // Universal constant parameters.
  double eps0 = GKYL_EPSILON0, eV = GKYL_ELEMENTARY_CHARGE;
  double mp = GKYL_PROTON_MASS, me = GKYL_ELECTRON_MASS;
  double qi = eV; // ion charge
  double qe = -eV; // electron charge

  // Geometry and magnetic field.
  double a_shift = 0.6; // Parameter in Shafranov shift.
  double Zvert_axis = 0.00232616113; // Magnetic axis height [m].
  double Rmajor_axis = 1.72068012; // Magnetic axis major radius [m].
  double bmag_axis = 2.0; // Magnetic field at the magnetic axis [T].
  double R_LCFSmid = 2.2801477223421736; // Major radius of the LCFS at the outboard midplane [m].
  double x_inner = 0.1; // Minor radial extent inside the LCFS [m].
  double x_outer = 0.05; // Minor radial extent outside the LCFS [m].
  double R0 = R_LCFSmid - 0.15 / 8; // Major radius of the simulation box [m].
  double kappa = 1.488; // Elongation (=1 for no elongation).
  double delta = 0.1; // Triangularity (=0 for no triangularity).
  double LCFS_frac = 3. / 4.; // Location of the LCFS as a fraction of the psi range.

  // Miller shape functions and q profile need the final context address.
  *out = (struct gk_app_ctx){
    .cdim = cdim,
    .vdim = vdim,
    .Rmajor_axis = Rmajor_axis,
    .a_shift = a_shift,
    .kappa = kappa,
    .delta = delta,
  };

  out->miller = (struct gkyl_gen_miller_eqdsk_inp){
    .input_coord_limits_type = {GKYL_GK_GEOMETRY_COORD_RADIAL_R_OMP, 0, 0},
    .Rmajor_axis = Rmajor_axis,
    .Zvert_axis = Zvert_axis,
    .bmag_axis = -fabs(bmag_axis),
    .Rmajor_LCFS = R_LCFSmid,
    .kappa = miller_kappa,
    .kappa_ctx = out,
    .delta = miller_delta,
    .delta_ctx = out,
    .a_shift = miller_a_shift,
    .a_shift_ctx = out,
    .qsafety = qsafety,
    .qsafety_ctx = out,
    .has_Rmajor_omp_bounds = true,
  };
  double rminor_LCFS = gkyl_gen_miller_eqdsk_rminor_at_R_omp(&out->miller, R_LCFSmid);
  double outer_R = gkyl_gen_miller_eqdsk_R_omp_at_rminor(&out->miller, rminor_LCFS + x_outer);
  out->miller.Rmajor_omp_bounds[0] = Rmajor_axis;
  out->miller.Rmajor_omp_bounds[1] = outer_R;
  out->equilibrium = gkyl_gen_miller_eqdsk_inew(&out->miller);
  if (!out->equilibrium) {
    return false;
  }

  rminor_LCFS = gkyl_gen_miller_eqdsk_get_info(out->equilibrium)->rminor_LCFS;
  double B0 = gkyl_gen_miller_eqdsk_bmag_at_RZ(out->equilibrium, R0, Zvert_axis);
  if (!isfinite(B0) || B0 <= 0) {
    gkyl_gen_miller_eqdsk_release(out->equilibrium);
    out->equilibrium = NULL;
    return false;
  }

  // Plasma parameters. Chosen based on the value of a cubic sline
  // between the last TS data inside the LCFS and the probe data in
  // in the far SOL, near R=0.475 m.
  double AMU = 2.01410177811;
  double mi = mp * AMU; // Deuterium ions.
  double Te0 = 200 * eV;
  double Ti0 = 200 * eV;
  double n0 = 2.0e19; // [1/m^3]

  double nu_frac = 1.0;

  double vte = sqrt(Te0 / me), vti = sqrt(Ti0 / mi); // Thermal speeds.

  double c_s = sqrt(Te0 / mi);
  double omega_ci = fabs(qi * B0 / mi);
  double rho_s = c_s / omega_ci;

  // Configuration domain parameters.
  double Lx = x_inner + x_outer; // Width of the x domain [m].
  out->rminor_LCFS = rminor_LCFS;
  out->x_inner = x_inner;
  double x_LCFS =
    gkyl_round_to_e16_9(gkyl_gen_miller_eqdsk_get_info(out->equilibrium)->psi_boundary);
  double psi_upper = psi_at_x(out, Lx);
  double psi_lower = (x_LCFS - LCFS_frac * psi_upper) / (1. - LCFS_frac);
  double Lz = 2. * M_PI - 1e-10; // Domain size along magnetic field.
  double z_min = -Lz / 2.;
  double z_max = Lz / 2.;

  // Source parameters
  double x_inner_surf = x_at_psi(out, psi_lower); // Radial coordinate x of the inner surface.
  double n_srcOMP = 3.e19;
  double x_srcOMP = x_inner_surf;
  double Te_srcOMP = 2 * Te0;
  double Ti_srcOMP = 2 * Ti0;
  double sigma_srcOMP = 0.03 * Lx;
  double n_srcGB = 0.04 * 1.3553306021427228e+23;
  double x_srcGB = x_inner_surf;
  double sigma_srcGB = 10 * rho_s;
  double bfac_srcGB = 1.2;
  double Te_srcGB = 350 * eV;
  double Ti_srcGB = 350 * eV;
  double floor_src = 1e-2;

  // Grid parameters
  int Nx_core = 6;
  int Nx_sol = 2;
  int Nz = 12;
  int Nvpar = 8;
  int Nmu = 4;
  int poly_order = 1;

  double vpar_max_elc = 4. * vte;
  double mu_max_elc = me * pow(4 * vte, 2) / (2 * B0);
  double vpar_max_ion = 4. * vti;
  double mu_max_ion = mi * pow(4 * vti, 2) / (2 * B0);

  double t_end = 1.e-7;
  int num_frames = 1;
  double write_phase_freq =
    0.2; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num = num_frames * 100;
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gk_app_ctx ctx_tmp = {
    .cdim = cdim,
    .vdim = vdim,
    .Zvert_axis = Zvert_axis,
    .Rmajor_axis = Rmajor_axis,
    .a_shift = a_shift,
    .kappa = kappa,
    .delta = delta,
    .R0 = R0,
    .B0 = B0,
    .rminor_LCFS = rminor_LCFS,
    .x_inner = x_inner,
    .x_LCFS = x_LCFS,
    .miller = out->miller,
    .equilibrium = out->equilibrium,

    .Lx = Lx,
    .Lz = Lz,
    .psi_min = psi_lower,
    .psi_max = psi_upper,
    .z_min = z_min,
    .z_max = z_max,

    .me = me,
    .qe = qe,
    .mi = mi,
    .qi = qi,
    .n0 = n0,
    .Te0 = Te0,
    .Ti0 = Ti0,
    .c_s = c_s,
    .rho_s = rho_s,

    .nu_frac = nu_frac,

    .n_srcOMP = n_srcOMP,
    .x_srcOMP = x_srcOMP,
    .Te_srcOMP = Te_srcOMP,
    .Ti_srcOMP = Ti_srcOMP,
    .sigma_srcOMP = sigma_srcOMP,
    .n_srcGB = n_srcGB,
    .x_srcGB = x_srcGB,
    .sigma_srcGB = sigma_srcGB,
    .bfac_srcGB = bfac_srcGB,
    .Te_srcGB = Te_srcGB,
    .Ti_srcGB = Ti_srcGB,
    .floor_src = floor_src,

    .Nx_core = Nx_core,
    .Nx_sol = Nx_sol,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells_v = {Nvpar, Nmu},
    .poly_order = poly_order,
    .vpar_max_elc = vpar_max_elc,
    .mu_max_elc = mu_max_elc,
    .vpar_max_ion = vpar_max_ion,
    .mu_max_ion = mu_max_ion,

    .t_end = t_end,
    .num_frames = num_frames,
    .write_phase_freq = write_phase_freq,
    .int_diag_calc_num = int_diag_calc_num,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  *out = ctx_tmp;
  return true;
}

static struct gkyl_gk_block_geom *
create_block_geom(const struct gk_app_ctx *ctx, const char *geqdsk_file)
{
  // Core (block 0) and SOL (block 1) blocks, joined radially at the LCFS.
  struct gkyl_gk_block_geom *bgeom = gkyl_gk_block_geom_new(ctx->cdim, 2);

  // Same EFIT and tokamak grid inputs as the single-block Miller initialization.
  struct gkyl_efit_inp efit_inp = {.eqdsk_cocos_index = 3, .rz_poly_order = 2, .flux_poly_order = 1};
  snprintf(efit_inp.filepath, sizeof(efit_inp.filepath), "%s", geqdsk_file);

  const double *RZ = gkyl_gen_miller_eqdsk_get_info(ctx->equilibrium)->RmajorZvert_bounds;
  struct gkyl_tok_geo_grid_inp tok_inp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_IWL,
    .rmin = RZ[0],
    .rmax = RZ[1],
    .rleft = RZ[0],
    .rright = RZ[1],
    .rclose = ctx->miller.Rmajor_LCFS,
    .zmin = RZ[2],
    .zmax = RZ[3],
  };

  // Block 0: core.
  gkyl_gk_block_geom_set_block(
    bgeom, 0,
    &(struct gkyl_gk_block_geom_info){
      .lower = {ctx->psi_min, ctx->z_min},
      .upper = {ctx->x_LCFS, ctx->z_max},
      .cells = {ctx->Nx_core, ctx->Nz},
      .cuts = {1, 1},
      .geometry =
        {.geometry_id = GKYL_GEOMETRY_TOKAMAK, .efit_info = efit_inp, .tok_grid_info = tok_inp},
      .connections[0] =
        {
          // x-direction.
          {.bid = 0, .dir = 0, .edge = GKYL_PHYSICAL}, // Physical boundary.
          {.bid = 1, .dir = 0, .edge = GKYL_LOWER_POSITIVE},
        },
      .connections[1] =
        {
          // z-direction: closed field lines.
          {.bid = 0, .dir = 1, .edge = GKYL_UPPER_POSITIVE},
          {.bid = 0, .dir = 1, .edge = GKYL_LOWER_POSITIVE},
        },
    }
  );

  // Block 1: SOL.
  gkyl_gk_block_geom_set_block(
    bgeom, 1,
    &(struct gkyl_gk_block_geom_info){
      .lower = {ctx->x_LCFS, ctx->z_min},
      .upper = {ctx->psi_max, ctx->z_max},
      .cells = {ctx->Nx_sol, ctx->Nz},
      .cuts = {1, 1},
      .geometry =
        {.geometry_id = GKYL_GEOMETRY_TOKAMAK, .efit_info = efit_inp, .tok_grid_info = tok_inp},
      .connections[0] =
        {
          // x-direction.
          {.bid = 0, .dir = 0, .edge = GKYL_UPPER_POSITIVE},
          {.bid = 1, .dir = 0, .edge = GKYL_PHYSICAL}, // Physical boundary.
        },
      .connections[1] =
        {
          // z-direction: field lines end on the inner wall.
          {.bid = 1, .dir = 1, .edge = GKYL_PHYSICAL},
          {.bid = 1, .dir = 1, .edge = GKYL_PHYSICAL},
        },
    }
  );

  return bgeom;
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

  struct gk_app_ctx ctx = {0}; // Stable context for Miller callbacks and profiles.
  bool initialized = create_ctx(&ctx);

  int cells_v[ctx.vdim];
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells_v[d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  // Write the Miller GEQDSK used by both blocks.
  char geqdsk_file[1024];
  snprintf(geqdsk_file, sizeof(geqdsk_file), "%s-miller.geqdsk", app_args.app_name);
  int failed = !initialized;
  if (rank == 0 && !failed) {
    failed = !gkyl_gen_miller_eqdsk_advance(ctx.equilibrium) ||
             !gkyl_gen_miller_eqdsk_write(ctx.equilibrium, geqdsk_file);
  }
  int any_failed;
  gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    fprintf(stderr, "D3D Miller input failed to create or write the equilibrium.\n");
    gkyl_gen_miller_eqdsk_release(ctx.equilibrium);
    gkyl_gyrokinetic_comms_release(comm);
#ifdef GKYL_HAVE_MPI
    if (app_args.use_mpi) {
      MPI_Finalize();
    }
#endif
    return 1;
  }
  gkyl_comm_barrier(comm);

  if (rank == 0) {
    printf(
      "D3D Miller: psi=[%.12g, %.12g, %.12g] Wb/rad (inner, LCFS, outer), x=[%.6g, %.6g] m.\n",
      ctx.psi_min, ctx.x_LCFS, ctx.psi_max, x_at_psi(&ctx, ctx.psi_min), ctx.Lx
    );
  }

  struct gkyl_gk_block_geom *bgeom = create_block_geom(&ctx, geqdsk_file);

  // Electrons. Initial conditions and sources are the same in both blocks.
  struct gkyl_gyrokinetic_multib_species_pb elc_blocks[1];
  elc_blocks[0] = (struct gkyl_gyrokinetic_multib_species_pb){
    .polarization_density = ctx.n0,

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .ctx_upar = &ctx,
        .ctx_temp = &ctx,
        .density = density_init,
        .upar = zero_func,
        .temp = temp_elc,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 2,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .ctx_upar = &ctx,
            .ctx_temp = &ctx,
            .density = density_srcOMP,
            .upar = zero_func,
            .temp = temp_elc_srcOMP,
          },
        .projection[1] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .ctx_upar = &ctx,
            .ctx_temp = &ctx,
            .density = density_elc_srcGB,
            .upar = zero_func,
            .temp = temp_elc_srcGB,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },
  };

  struct gkyl_gyrokinetic_bc elc_phys_bcs[] = {
    // Block 0 (core).
    {.bidx = 0, .dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
    // Block 1 (SOL).
    {.bidx = 1, .dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
    {.bidx = 1, .dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
    {.bidx = 1, .dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
  };

  struct gkyl_gyrokinetic_multib_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_elc, 0.0},
    .upper = {ctx.vpar_max_elc, ctx.mu_max_elc},
    .cells = {cells_v[0], cells_v[1]},

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .den_ref = ctx.n0,
        .temp_ref = ctx.Te0,
        .nu_frac = ctx.nu_frac,
      },

    .anomalous_diffusion =
      {
        .anomalous_diff_id = GKYL_GK_ANOMALOUS_DIFF_D,
        .D_profile = diffusion_D_func,
        .D_profile_ctx = &ctx,
      },

    .duplicate_across_blocks = true,
    .blocks = elc_blocks,

    .num_physical_bcs = sizeof(elc_phys_bcs) / sizeof(elc_phys_bcs[0]),
    .bcs = elc_phys_bcs,

    .num_diag_moments = 4,
    .diag_moments =
      {GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_BIMAXWELLIAN},
    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },
  };

  // Ions.
  struct gkyl_gyrokinetic_multib_species_pb ion_blocks[1];
  ion_blocks[0] = (struct gkyl_gyrokinetic_multib_species_pb){
    .polarization_density = ctx.n0,

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .ctx_upar = &ctx,
        .ctx_temp = &ctx,
        .density = density_init,
        .upar = zero_func,
        .temp = temp_ion,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 2,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .ctx_upar = &ctx,
            .ctx_temp = &ctx,
            .density = density_srcOMP,
            .upar = zero_func,
            .temp = temp_ion_srcOMP,
          },
        .projection[1] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .ctx_upar = &ctx,
            .ctx_temp = &ctx,
            .density = density_ion_srcGB,
            .upar = zero_func,
            .temp = temp_ion_srcGB,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },
  };

  struct gkyl_gyrokinetic_bc ion_phys_bcs[] = {
    // Block 0 (core).
    {.bidx = 0, .dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
    // Block 1 (SOL).
    {.bidx = 1, .dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
    {.bidx = 1, .dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
    {.bidx = 1, .dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
  };

  struct gkyl_gyrokinetic_multib_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_ion, 0.0},
    .upper = {ctx.vpar_max_ion, ctx.mu_max_ion},
    .cells = {cells_v[0], cells_v[1]},

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .den_ref = ctx.n0,
        .temp_ref = ctx.Ti0,
        .nu_frac = ctx.nu_frac,
      },

    .anomalous_diffusion =
      {
        .anomalous_diff_id = GKYL_GK_ANOMALOUS_DIFF_D,
        .D_profile = diffusion_D_func,
        .D_profile_ctx = &ctx,
      },

    .duplicate_across_blocks = true,
    .blocks = ion_blocks,

    .num_physical_bcs = sizeof(ion_phys_bcs) / sizeof(ion_phys_bcs[0]),
    .bcs = ion_phys_bcs,

    .num_diag_moments = 4,
    .diag_moments =
      {GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_BIMAXWELLIAN},
    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },
  };

  // Field.
  struct gkyl_gyrokinetic_multib_field_pb field_blocks[1];
  field_blocks[0] = (struct gkyl_gyrokinetic_multib_field_pb){.time_rate_diagnostics = true};

  struct gkyl_gyrokinetic_bc field_phys_bcs[] = {
    {
      .bidx = 0,
      .dir = 0,
      .edge = GKYL_LOWER_EDGE,
      .type = GKYL_BC_GK_FIELD_DIRICHLET,
      .value = {0.0},
    },
    {
      .bidx = 1,
      .dir = 0,
      .edge = GKYL_UPPER_EDGE,
      .type = GKYL_BC_GK_FIELD_DIRICHLET,
      .value = {0.0},
    },
  };

  struct gkyl_gyrokinetic_multib_field field = {
    .gkfield_id = GKYL_GK_FIELD_ES,
    .duplicate_across_blocks = true,
    .blocks = field_blocks,

    .num_physical_bcs = sizeof(field_phys_bcs) / sizeof(field_phys_bcs[0]),
    .bcs = field_phys_bcs,

    .time_rate_diagnostics = true,
  };

  // rho_s is the reference sound gyroradius.
  struct gkyl_msgpack_map_elem additional_metadata[] = {
    {.key = "rho_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.rho_s},
    {.key = "Rmajor_axis", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Rmajor_axis},
    {.key = "Te0", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Te0},
    {.key = "c_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.c_s},
  };

  struct gkyl_gyrokinetic_multib *app_inp = gkyl_calloc(1, sizeof(struct gkyl_gyrokinetic_multib));
  app_inp->cdim = ctx.cdim;
  app_inp->poly_order = ctx.poly_order;
  app_inp->basis_type = app_args.basis_type;
  app_inp->use_gpu = app_args.use_gpu;
  app_inp->cfl_frac = 1.0;
  app_inp->cfl_frac_omegaH = 1.0;
  app_inp->gk_block_geom = bgeom;
  app_inp->diagnostics = (struct gkyl_phase_diagnostics_inp){
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };
  app_inp->num_species = 2;
  app_inp->species[0] = elc;
  app_inp->species[1] = ion;
  app_inp->field = field;
  app_inp->comm = comm;
  app_inp->metadata = (struct gkyl_gyrokinetic_metadata_inp){
    .num_attributes = sizeof(additional_metadata) / sizeof(additional_metadata[0]),
    .attributes = additional_metadata,
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp->name, sizeof(app_inp->name), "%s", app_args.app_name);

  struct gkyl_gyrokinetic_run_inp run_inp = {
    .app_type = GKYL_GK_MULTIB,
    .multib_app_inp = *app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .write_phase_freq = ctx.write_phase_freq,
        .int_diag_calc_num = ctx.int_diag_calc_num,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };

  gkyl_gyrokinetic_run_simulation(&run_inp);

  gkyl_gk_block_geom_release(bgeom);
  gkyl_free(app_inp);
  gkyl_gen_miller_eqdsk_release(ctx.equilibrium);
  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
