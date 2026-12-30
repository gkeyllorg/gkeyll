// Method of manufactured solutions for fluid-neutral diffusion with variable coefficients.
// A static plasma (uniform n0, Te, Ti) and a prescribed neutral temperature
//   T_n(z) = w T_cold + (1 - w) T_i,  w = (1 + cos(k z))/2,  k = pi/L,
// make the closure factor s^g (s = T_n/m_n) and the CX rate nu_cx = n0 <sigma v>_cx(V) vary with
// z, with V = sqrt((8/pi)(T_i/m_i + T_n/m_n)) and <sigma v>_cx = (a - b ln V) V (dg_cx.c). The
// steady state of
//   dn/dt = d/dz(D d(n s^g)/dz) - nu_iz n + S,  D = s^(1-g)/nu_cx,
// is the manufactured n_m(z) = n_b (1.5 + 0.5 cos(k z) + 0.3 sin(2 k z)) when
//   S = nu_iz n_m - d/dz(D d(n_m s^g)/dz),
// with Dirichlet densities n_m(0) and n_m(L). nu_iz (uniform, from ADAS at n0 and Te) is an
// input; take it from D0_ionization_cflrate of a previous run.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_util.h>

#include <rt_arg_parse.h>

struct mms_ctx {
  double me, mi, qe, qi; // Masses and charges.
  double n0, Te, Ti, B0; // Uniform static plasma.
  double n_b, Tn_cold; // Neutral density scale and cold neutral temperature.
  double Lz; // Domain length.
  double a_cx, b_cx; // CX cross-section fit for D (dg_cx.c).
  double nu_iz; // Ionization frequency n0 <sigma v>_iz.
  double g; // Closure exponent.
  int closure; // 0 = PRESSURE, 1 = HELANDER.
  int is_implicit; // Implicit (1) or explicit (0) diffusion.
  double vpar_max_elc, mu_max_elc, vpar_max_ion, mu_max_ion; // Velocity extents.
  double t_end; // End time.
  int num_frames; // Number of output frames.
  double cfl_frac; // CFL fraction.
};

static struct mms_ctx
create_ctx(void)
{
  struct mms_ctx ctx = {
    .me = GKYL_ELECTRON_MASS,
    .mi = 2.014 * GKYL_PROTON_MASS,
    .qe = -GKYL_ELEMENTARY_CHARGE,
    .qi = GKYL_ELEMENTARY_CHARGE,
    .n0 = 1.0e19,
    .Te = 10.0 * GKYL_ELEMENTARY_CHARGE,
    .Ti = 15.0 * GKYL_ELEMENTARY_CHARGE,
    .B0 = 1.0,
    .n_b = 1.0e17,
    .Tn_cold = 3.0 * GKYL_ELEMENTARY_CHARGE,
    .Lz = 0.5,
    .a_cx = 1.09e-18,
    .b_cx = 7.15e-20,
    .nu_iz = 0.0,
    .closure = 0,
    .is_implicit = 1,
    .t_end = 2.0e-4,
    .num_frames = 4,
    .cfl_frac = 1.0e-2,
  };
  double vte = sqrt(ctx.Te / ctx.me), vti = sqrt(ctx.Ti / ctx.mi);
  ctx.vpar_max_elc = 4.0 * vte;
  ctx.mu_max_elc = 0.75 * ctx.me * pow(4.0 * vte, 2) / (2.0 * ctx.B0);
  ctx.vpar_max_ion = 4.0 * vti;
  ctx.mu_max_ion = 0.75 * ctx.mi * pow(4.0 * vti, 2) / (2.0 * ctx.B0);
  return ctx;
}

// Manufactured density and its first two derivatives.
static void
mms_density(const struct mms_ctx *ctx, double z, double *n)
{
  double k = M_PI / ctx->Lz;
  n[0] = ctx->n_b * (1.5 + 0.5 * cos(k * z) + 0.3 * sin(2.0 * k * z));
  n[1] = ctx->n_b * (-0.5 * k * sin(k * z) + 0.6 * k * cos(2.0 * k * z));
  n[2] = ctx->n_b * (-0.5 * k * k * cos(k * z) - 1.2 * k * k * sin(2.0 * k * z));
}

// Cold-neutral weight w(z) and its first two derivatives.
static void
mms_weight(const struct mms_ctx *ctx, double z, double *w)
{
  double k = M_PI / ctx->Lz;
  w[0] = 0.5 * (1.0 + cos(k * z));
  w[1] = -0.5 * k * sin(k * z);
  w[2] = -0.5 * k * k * cos(k * z);
}

static void
eval_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct mms_ctx *)vctx)->n0;
}

static void
eval_zero(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = 0.0;
}

static void
eval_zero_udrift(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

static void
eval_temp_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct mms_ctx *)vctx)->Te;
}

static void
eval_temp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct mms_ctx *)vctx)->Ti;
}

// Initial neutral density: linear between the two boundary values.
static void
eval_neut_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  struct mms_ctx *ctx = vctx;
  double n_lo[3], n_up[3];
  mms_density(ctx, 0.0, n_lo);
  mms_density(ctx, ctx->Lz, n_up);
  fout[0] = n_lo[0] + (n_up[0] - n_lo[0]) * xn[0] / ctx->Lz;
}

static void
eval_neut_cold_weight(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx
)
{
  double w[3];
  mms_weight(vctx, xn[0], w);
  fout[0] = w[0];
}

static void
eval_neut_temp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  struct mms_ctx *ctx = vctx;
  double w[3];
  mms_weight(ctx, xn[0], w);
  fout[0] = w[0] * ctx->Tn_cold + (1.0 - w[0]) * ctx->Ti;
}

// Manufactured source S = nu_iz n_m - (D' q' + D q''), q = n_m s^g, D = s^(1-g)/(n0 R(V)).
static void
eval_mms_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  struct mms_ctx *ctx = vctx;
  double z = xn[0], g = ctx->g, mn = ctx->mi;
  double n[3], w[3];
  mms_density(ctx, z, n);
  mms_weight(ctx, z, w);
  // s = T_n/m_n and its derivatives.
  double dT = (ctx->Tn_cold - ctx->Ti) / mn;
  double s = ctx->Ti / mn + w[0] * dT, s1 = w[1] * dT, s2 = w[2] * dT;
  // P = s^g.
  double P = pow(s, g), P1 = g * pow(s, g - 1.0) * s1;
  double P2 = g * (g - 1.0) * pow(s, g - 2.0) * s1 * s1 + g * pow(s, g - 1.0) * s2;
  double q1 = n[1] * P + n[0] * P1;
  double q2 = n[2] * P + 2.0 * n[1] * P1 + n[0] * P2;
  // CX rate coefficient R(V) = (a - b ln V) V.
  double c = 8.0 / M_PI;
  double V = sqrt(c * (ctx->Ti / ctx->mi + s)), V1 = c * s1 / (2.0 * V);
  double R = (ctx->a_cx - ctx->b_cx * log(V)) * V;
  double R1 = (ctx->a_cx - ctx->b_cx * log(V) - ctx->b_cx) * V1;
  double D = pow(s, 1.0 - g) / (ctx->n0 * R);
  double D1 = ((1.0 - g) * pow(s, -g) * s1 * R - pow(s, 1.0 - g) * R1) / (ctx->n0 * R * R);
  fout[0] = ctx->nu_iz * n[0] - (D1 * q1 + D * q2);
}

static void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *vctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

static void
bfield_func(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = ((struct mms_ctx *)vctx)->B0;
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

  struct mms_ctx ctx = create_ctx();
  if (strlen(app_args.opt_args)) {
    sscanf(
      app_args.opt_args, "nu_iz=%lf,closure=%d,implicit=%d,cfl_frac=%lf,t_end=%lf", &ctx.nu_iz,
      &ctx.closure, &ctx.is_implicit, &ctx.cfl_frac, &ctx.t_end
    );
  }
  ctx.g = ctx.closure == 0 ? 1.0 : 0.76;
  const int Nz = APP_ARGS_CHOOSE(app_args.xcells[0], 32);
  const int Nvpar = APP_ARGS_CHOOSE(app_args.vcells[0], 4);
  const int Nmu = APP_ARGS_CHOOSE(app_args.vcells[1], 2);

  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = 2,
    .lower = {-ctx.vpar_max_elc, 0.0},
    .upper = {ctx.vpar_max_elc, ctx.mu_max_elc},
    .cells = {Nvpar, Nmu},
    .polarization_density = ctx.n0,
    .is_static = true,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = eval_density,
        .ctx_density = &ctx,
        .upar = eval_zero,
        .ctx_upar = &ctx,
        .temp = eval_temp_elc,
        .ctx_temp = &ctx,
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };

  // T_i enters D through the CX rate, so correct all ion moments to the input values.
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = 2,
    .lower = {-ctx.vpar_max_ion, 0.0},
    .upper = {ctx.vpar_max_ion, ctx.mu_max_ion},
    .cells = {Nvpar, Nmu},
    .polarization_density = ctx.n0,
    .is_static = true,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = eval_density,
        .ctx_density = &ctx,
        .upar = eval_zero,
        .ctx_upar = &ctx,
        .temp = eval_temp_ion,
        .ctx_temp = &ctx,
        .correct_all_moms = true,
        .iter_eps = 1.0e-12,
        .max_iter = 100,
        .use_last_converged = true,
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };

  double n_lo[3], n_up[3];
  mms_density(&ctx, 0.0, n_lo);
  mms_density(&ctx, ctx.Lz, n_up);

  struct gkyl_gyrokinetic_neut_species neut = {
    .name = "D0",
    .mass = ctx.mi,
    .vdim = 0,
    .gas_gamma = 5.0 / 3.0,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = eval_neut_density,
        .ctx_density = &ctx,
        .udrift = eval_zero_udrift,
        .ctx_udrift = &ctx,
        .temp = eval_neut_temp,
        .ctx_temp = &ctx,
      },
    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .density = eval_mms_source,
            .ctx_density = &ctx,
            .udrift = eval_zero_udrift,
            .ctx_udrift = &ctx,
            .temp = eval_neut_temp,
            .ctx_temp = &ctx,
          },
        .diagnostics = {.num_diag_moments = 1, .diag_moments = {GKYL_F_MOMENT_M0}},
      },
    .diffusion =
      {
        .use_reaction_rates = true,
        .closure = ctx.closure == 0 ? GKYL_NEUT_FLUID_DIFFUSION_PRESSURE :
                                      GKYL_NEUT_FLUID_DIFFUSION_HELANDER,
        .is_implicit = ctx.is_implicit,
        .implicit_tol = 1.0e-12,
        .implicit_max_iter = 400,
        .min_collision_frequency = 1.0e3, // Far below nu_cx, so never active.
        .write_diagnostics = true,
        .lower_bc_type = GKYL_NEUT_FLUID_DIFFUSION_DIRICHLET,
        .lower_bc_density = n_lo[0],
        .upper_bc_type = GKYL_NEUT_FLUID_DIFFUSION_DIRICHLET,
        .upper_bc_density = n_up[0],
      },
    .temp_model =
      {
        .temp_cold = ctx.Tn_cold,
        .ion_temp_frac = 1.0,
        .ion_nm = "ion",
        .cold_weight = eval_neut_cold_weight,
        .cold_weight_ctx = &ctx,
      },
    .react_neut =
      {
        .num_react = 2,
        .react_type =
          {
            {
              .react_id = GKYL_REACT_CX,
              .type_self = GKYL_SELF_PARTNER,
              .ion_id = GKYL_ION_D,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .partner_nm = "D0",
              .ion_mass = ctx.mi,
              .partner_mass = ctx.mi,
            },
            {
              .react_id = GKYL_REACT_IZ,
              .type_self = GKYL_SELF_DONOR,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .donor_nm = "D0",
              .charge_state = 0,
              .ion_mass = ctx.mi,
              .elc_mass = ctx.me,
            },
          },
      },
    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_LTE},
  };

  struct gkyl_gk app_inp = {
    .cdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lz},
    .cells = {Nz},
    .poly_order = 1,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .bfield_func = bfield_func,
        .bfield_ctx = &ctx,
      },
    .num_species = 2,
    .species = {elc, ion},
    .num_neut_species = 1,
    .neut_species = {neut},
    .field = {.is_static = true, .zero_init_field = true},
    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_gyrokinetic_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .write_phase_freq = 1.0,
        .int_diag_calc_num = 100,
        .dt_failure_tol = 1.0e-4,
        .num_failures_max = 20,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };

  gkyl_gyrokinetic_run_simulation(&run_inp);
  gkyl_gyrokinetic_comms_release(comm);
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif
  return 0;
}
