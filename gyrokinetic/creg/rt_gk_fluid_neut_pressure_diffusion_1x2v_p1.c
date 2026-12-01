// Fluid-neutral pressure diffusion with a prescribed nonuniform neutral temperature in a
// static, uniform plasma with zero-flux walls. The steady state of
//   Gamma = -(T^(1-g)/nu) grad(rho T^g)
// is rho T^g = const (g = 1 PRESSURE, 0.76 HELANDER), and since ionization is uniform the
// total neutral mass decays at the same rate for both closures.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_util.h>

#include <rt_arg_parse.h>

#ifndef NEUT_DIFFUSION_CLOSURE
#define NEUT_DIFFUSION_CLOSURE GKYL_NEUT_FLUID_DIFFUSION_PRESSURE
#endif

struct pdiff_ctx {
  double me, mi, qe, qi; // Masses and charges.
  double n0, Te, Ti, B0; // Uniform static plasma.
  double n0_neut, Tn_cold; // Initial neutral density, cold neutral temperature.
  double Lz; // Domain length.
  double vpar_max_elc, mu_max_elc, vpar_max_ion, mu_max_ion; // Velocity extents.
  double t_end; // End time.
};

static struct pdiff_ctx
create_ctx(void)
{
  struct pdiff_ctx ctx = {
    .me = GKYL_ELECTRON_MASS,
    .mi = 2.014 * GKYL_PROTON_MASS,
    .qe = -GKYL_ELEMENTARY_CHARGE,
    .qi = GKYL_ELEMENTARY_CHARGE,
    .n0 = 1.0e18,
    .Te = 3.0 * GKYL_ELEMENTARY_CHARGE,
    .Ti = 20.0 * GKYL_ELEMENTARY_CHARGE,
    .B0 = 1.0,
    .n0_neut = 1.0e17,
    .Tn_cold = 2.0 * GKYL_ELEMENTARY_CHARGE,
    .Lz = 1.0,
    .t_end = 5.0e-4,
  };
  double vte = sqrt(ctx.Te / ctx.me), vti = sqrt(ctx.Ti / ctx.mi);
  ctx.vpar_max_elc = 4.0 * vte;
  ctx.mu_max_elc = 0.75 * ctx.me * pow(4.0 * vte, 2) / (2.0 * ctx.B0);
  ctx.vpar_max_ion = 4.0 * vti;
  ctx.mu_max_ion = 0.75 * ctx.mi * pow(4.0 * vti, 2) / (2.0 * ctx.B0);
  return ctx;
}

static void
eval_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct pdiff_ctx *)vctx)->n0;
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
  fout[0] = ((struct pdiff_ctx *)vctx)->Te;
}

static void
eval_temp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct pdiff_ctx *)vctx)->Ti;
}

static void
eval_neut_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct pdiff_ctx *)vctx)->n0_neut;
}

static void
eval_neut_temp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx)
{
  fout[0] = ((struct pdiff_ctx *)vctx)->Tn_cold;
}

// Cold neutrals (T_n = Tn_cold) at the center, CX-heated (T_n = Ti) at the walls.
static void
eval_neut_cold_weight(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *vctx
)
{
  struct pdiff_ctx *ctx = vctx;
  fout[0] = 0.5 * (1.0 + cos(2.0 * M_PI * xn[0] / ctx->Lz));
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
  fout[2] = ((struct pdiff_ctx *)vctx)->B0;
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

  struct pdiff_ctx ctx = create_ctx();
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
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };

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
    .diffusion =
      {
        .use_reaction_rates = true,
        .closure = NEUT_DIFFUSION_CLOSURE,
        .is_implicit = true,
        .implicit_tol = 1.0e-12,
        .implicit_max_iter = 400,
        .min_collision_frequency = 1.0e3,
        .write_diagnostics = true,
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
    .temp_model =
      {
        .temp_cold = ctx.Tn_cold,
        .ion_temp_frac = 1.0,
        .ion_nm = "ion",
        .cold_weight = eval_neut_cold_weight,
        .cold_weight_ctx = &ctx,
      },
    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_LTE},
  };

  struct gkyl_gk app_inp = {
    .cdim = 1,
    .lower = {-0.5 * ctx.Lz},
    .upper = {0.5 * ctx.Lz},
    .cells = {Nz},
    .poly_order = 1,
    .basis_type = app_args.basis_type,
    // Ionization is the only explicit rate; this limits implicit steps to ~2e-5 s.
    .cfl_frac = 5.0e-3,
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
        .num_frames = 4,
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
