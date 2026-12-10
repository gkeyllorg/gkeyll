#include <math.h>
#include <stdio.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_gen_miller_eqdsk.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_math.h>

#include <rt_arg_parse.h>

// Numerical-equilibrium counterpart of rt_gk_d3d_iwl_2x2v_p1.c.
// Computational coordinates are (psi, normalized poloidal arc length).
// Keep the original outer surface and put the LCFS at 3/4 of the uniform psi grid, which
// places the inner surface within 2 cm of the analytic one. Nx must be divisible by 4.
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
  double x_min; // Outboard midplane major radius of the inner surface [m].
  double x_max; // Outboard midplane major radius of the outer surface [m].
  double z_min;
  double z_max;
  int Nx;
  int Nz;
  int Nvpar;
  int Nmu;
  int cells[GKYL_MAX_DIM]; // Number of cells in all directions.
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
  double LCFS_frac = 3. / 4.; // Location of the LCFS as a fraction of the psi grid.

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
  double x_min = gkyl_gen_miller_eqdsk_R_omp_at_psi(out->equilibrium, psi_lower);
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
  int Nx = 8; // The LCFS is at 3/4 of the domain, so Nx must be divisible by 4.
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
    .x_min = x_min,
    .x_max = outer_R,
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

    .Nx = Nx,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nx, Nz, Nvpar, Nmu},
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

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d = 0; d < ctx.cdim; d++) {
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  }
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim + d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  int failed = !initialized || cells_x[0] < 4 || cells_x[0] % 4 != 0;
  int any_failed;
  gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    fprintf(stderr, "D3D Miller input requires a valid equilibrium and Nx divisible by 4.\n");
    gkyl_gen_miller_eqdsk_release(ctx.equilibrium);
    gkyl_gyrokinetic_comms_release(comm);
#ifdef GKYL_HAVE_MPI
    if (app_args.use_mpi) {
      MPI_Finalize();
    }
#endif
    return 1;
  }

  int rank;
  gkyl_comm_get_rank(comm, &rank);
  if (rank == 0) {
    double psi_lower = gkyl_gen_miller_eqdsk_psi_at_R_omp(ctx.equilibrium, ctx.x_min);
    printf(
      "D3D Miller: R_omp=[%.12g, %.12g] m, x=[%.6g, %.6g] m, psi_LCFS=%.12g Wb/rad.\n", ctx.x_min,
      ctx.x_max, x_at_psi(&ctx, psi_lower), ctx.Lx, ctx.x_LCFS
    );
  }

  // Electrons.
  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_elc, 0.0},
    .upper = {ctx.vpar_max_elc, ctx.mu_max_elc},
    .cells = {cells_v[0], cells_v[1]},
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

    .anomalous_diffusion =
      {
        .anomalous_diff_id = GKYL_GK_ANOMALOUS_DIFF_D,
        .D_profile = diffusion_D_func,
        .D_profile_ctx = &ctx,
      },

    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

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
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_ion, 0.0},
    .upper = {ctx.vpar_max_ion, ctx.mu_max_ion},
    .cells = {cells_v[0], cells_v[1]},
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

    .anomalous_diffusion =
      {
        .anomalous_diff_id = GKYL_GK_ANOMALOUS_DIFF_D,
        .D_profile = diffusion_D_func,
        .D_profile_ctx = &ctx,
      },

    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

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

  // field
  struct gkyl_gyrokinetic_field field = {
    .gkfield_id = GKYL_GK_FIELD_ES,
    .poisson_bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
      },
    .time_rate_diagnostics = true,
  };

  // rho_s is the reference sound gyroradius.
  struct gkyl_msgpack_map_elem additional_metadata[] = {
    {.key = "rho_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.rho_s},
    {.key = "Rmajor_axis", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Rmajor_axis},
    {.key = "Te0", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Te0},
    {.key = "c_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.c_s},
  };

  // GK app
  struct gkyl_gk app_inp = {

    .cfl_frac_omegaH = 1.0,
    .cfl_frac = 1.0,

    .cdim = ctx.cdim,
    .lower = {ctx.x_min, ctx.z_min},
    .upper = {ctx.x_max, ctx.z_max},
    .cells = {cells_x[0], cells_x[1]},
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,

    // The app writes <app-name>-miller.geqdsk and initializes numerical tokamak geometry.
    // It also derives the LCFS split from that equilibrium.
    .geometry = {.geometry_id = GKYL_GEOMETRY_MILLER, .miller_grid_info = ctx.miller},

    .num_periodic_dir = 0,
    .periodic_dirs = {},

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = 2,
    .species = {elc, ion},
    .field = field,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},

    .metadata =
      {
        .num_attributes = sizeof(additional_metadata) / sizeof(additional_metadata[0]),
        .attributes = additional_metadata,
      },
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_gyrokinetic_run_inp run_inp = {
    .app_inp = app_inp,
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

  gkyl_gen_miller_eqdsk_release(ctx.equilibrium);

  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
