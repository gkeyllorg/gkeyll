// Outer-boundary test for the conformal spacetime: an outgoing 1+log lapse pulse on flat space.
//
// Same coupled path as rt_gr_core_collapse_conformal_cart3d (GKYL_MOMENT_MIXED, MP GR-Euler fluid +
// wave-prop conformal Einstein, symmetric fluid 1/2 - spacetime - fluid 1/2 step, spacetime
// equilibrium-aware form, falloff ghosts + NewRad), but the star is replaced by a uniform atmosphere
// and the perturbation is known:
//   alpha = 1 + A exp(-r^2/w^2), K_ij = 0, flat metric, optional constant shift beta^x = beta0.
// This is pure gauge (Minkowski in another slicing), so it satisfies every constraint exactly. In the
// linear regime alpha - 1 obeys d_tt alpha = 2 lap(alpha), an outgoing spherical wave at speed sqrt(2).
//
// The boundary error is measured by running the same problem in a larger box (same dx, same fixed dt)
// and subtracting it on the cells the two boxes share, before the larger box's own boundary signal can
// reach them. No library code is changed; the driver only selects existing paths through env flags.
//
// Parameters (env): GKYL_PULSE_L (box size, 24), GKYL_PULSE_LCMP (compared region, 24),
// GKYL_PULSE_AMP (1e-3), GKYL_PULSE_WIDTH (2), GKYL_PULSE_BETA (beta^x, 0), GKYL_PULSE_COURANT (0.3),
// GKYL_PULSE_DTOUT (0.5), GKYL_PULSE_TEND (20), GKYL_PULSE_OUTDIR (newrad_pulse_runs).
// Boundary/gauge selection uses the existing flags: GKYL_NO_NEWRAD, GKYL_GAMMA_DRIVER(_ETA), GKYL_SLICING.

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_moment.h>
#include <gkyl_moment_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_vacuum_einstein_conformal.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#include <rt_arg_parse.h>

// Run defaults shared with the collapse driver for the spacetime/fluid guards. Existing environment
// values win. The Gamma driver is left off unless GKYL_GAMMA_DRIVER is given.
static void
pulse_run_defaults(void)
{
  const char *defaults[][2] = {
    { "GKYL_EXPERIMENTAL", "1" },
    { "GKYL_PCP", "1" },
    { "GKYL_SPACETIME_CELL_SPD_REPAIR", "1" },
    { "GKYL_GR_EULER_SURFACE_U1_OFF", "1" },
  };
  for (size_t i=0; i<sizeof defaults/sizeof defaults[0]; ++i)
    if (setenv(defaults[i][0], defaults[i][1], 0) != 0) {
      perror(defaults[i][0]);
      exit(EXIT_FAILURE);
    }
}

static bool
pulse_flag_enabled(const char *name)
{
  const char *v = getenv(name);
  return v && strcmp(v, "0") && strcmp(v, "false") && strcmp(v, "False")
    && strcmp(v, "off") && strcmp(v, "OFF");
}

static double
pulse_env(const char *name, double fallback)
{
  const char *v = getenv(name);
  return v ? atof(v) : fallback;
}

struct pulse_ctx
{
  double gas_gamma, K_poly, rho_atm, p_atm;
  struct gkyl_gr_spacetime *spacetime; // Minkowski, used only by the fluid equation object.

  double amp, width, beta0; // Lapse pulse and constant shift beta^x.
  double L, Lcmp; // Box size and the centred region written for comparison.
  double courant, dt_out, t_end;

  enum gkyl_spacetime_slicing slicing;
  enum gkyl_spacetime_evolution evolution;
};

static struct pulse_ctx
create_ctx(void)
{
  // Atmosphere as in the collapse driver: rho_atm = 1e-7 rho_c, p_atm = K rho_atm^Gamma.
  double gas_gamma = 2.0, K_poly = 100.0, rho_atm = 1.0e-7 * 3.15e-3;

  enum gkyl_spacetime_slicing slicing = GKYL_1PLUSLOG_SLICING;
  const char *slc = getenv("GKYL_SLICING");
  if (slc) {
    if (strcmp(slc, "harmonic") == 0) slicing = GKYL_HARMONIC_SLICING;
    else if (strcmp(slc, "geodesic") == 0) slicing = GKYL_GEODESIC_SLICING;
  }
  enum gkyl_spacetime_evolution evolution = GKYL_EINSTEIN_EVOLUTION;
  const char *evo = getenv("GKYL_EVOLUTION");
  if (evo && strcmp(evo, "ricci") == 0) evolution = GKYL_RICCI_EVOLUTION;

  return (struct pulse_ctx) {
    .gas_gamma = gas_gamma,
    .K_poly = K_poly,
    .rho_atm = rho_atm,
    .p_atm = K_poly * pow(rho_atm, gas_gamma),
    .spacetime = gkyl_gr_minkowski_new(false),
    .amp = pulse_env("GKYL_PULSE_AMP", 1.0e-3),
    .width = pulse_env("GKYL_PULSE_WIDTH", 2.0),
    .beta0 = pulse_env("GKYL_PULSE_BETA", 0.0),
    .L = pulse_env("GKYL_PULSE_L", 24.0),
    .Lcmp = pulse_env("GKYL_PULSE_LCMP", 24.0),
    .courant = pulse_env("GKYL_PULSE_COURANT", 0.3),
    .dt_out = pulse_env("GKYL_PULSE_DTOUT", 0.5),
    .t_end = pulse_env("GKYL_PULSE_TEND", 20.0),
    .slicing = slicing,
    .evolution = evolution,
  };
}

// Atmosphere at rest (Eulerian v = 0) on flat space with constant shift. The geometry slots are
// overwritten from the spacetime state once the pulse is added.
void
evalFluidInit(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct pulse_ctx *app = ctx;
  double rho = app->rho_atm, p = app->p_atm, gas_gamma = app->gas_gamma;
  double h = 1.0 + (p / rho) * gas_gamma / (gas_gamma - 1.0);

  for (int i = 0; i < 71; i++) fout[i] = 0.0;
  fout[0] = rho;
  fout[4] = (rho * h) - p - rho;
  fout[5] = 1.0;
  fout[6] = app->beta0;
  fout[9] = 1.0; fout[13] = 1.0; fout[17] = 1.0;
  fout[27] = 1.0;
  fout[68] = xn[0]; fout[69] = xn[1]; fout[70] = xn[2];
}

// Flat conformal state with constant shift: this is the stationary reference e. The pulse is added
// after the reference is captured.
void
evalEinsteinInit(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct pulse_ctx *app = ctx;
  for (int i = 0; i < 77; i++) fout[i] = 0.0;
  fout[0] = 1.0; fout[4] = 1.0; fout[8] = 1.0;
  fout[9] = 1.0;
  fout[52] = app->beta0;
  fout[64] = 1.0;
}

// Add alpha - 1 = A exp(-r^2/w^2) and its A_k = d_k ln(alpha) at cell centres, then refill ghosts and
// copy the new geometry into the fluid metric slots.
static void
add_lapse_pulse(gkyl_moment_app *app, const struct pulse_ctx *ctx)
{
  struct moment_species *fsp = &app->species[0], *esp = &app->species[1];
  // GKYL_PULSE_ALPHA_OFFSET=delta multiplies the lapse by 1 + delta b(r), b a C2 ramp from 0 at r = r1 - 2 to 1 at
  // r1 = GKYL_PULSE_ALPHA_OFFSET_R (default 7), so the outer region starts with a uniform lapse offset; A_k = d_k ln alpha
  // gets the matching term. Applied after the reference state is captured (e stays flat). Unset or 0 = off.
  double off = pulse_env("GKYL_PULSE_ALPHA_OFFSET", 0.0), r1 = pulse_env("GKYL_PULSE_ALPHA_OFFSET_R", 7.0), r0 = r1 - 2.0;
  if (off != 0.0) fprintf(stderr, "[OFFSET] lapse x (1 + %g b(r)), ramp r = %g..%g\n", off, r0, r1);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3];
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    double r2 = xc[0]*xc[0] + xc[1]*xc[1] + xc[2]*xc[2];
    double g = ctx->amp * exp(-r2 / (ctx->width * ctx->width));
    double *q = gkyl_array_fetch(esp->fcurr, gkyl_range_idx(&app->local_ext, iter.idx));
    q[9] = 1.0 + g;
    for (int k = 0; k < 3; k++)
      q[46 + k] = (-2.0 * xc[k] * g / (ctx->width * ctx->width)) / (1.0 + g);
    if (off != 0.0) {
      double r = sqrt(r2), s = (r - r0)/(r1 - r0);
      s = s < 0 ? 0 : s > 1 ? 1 : s;
      double b = s*s*s*(10 - 15*s + 6*s*s), db = 30*s*s*(1 - s)*(1 - s)/(r1 - r0);
      q[9] *= 1.0 + off*b;
      if (r > 0)
        for (int k = 0; k < 3; k++) q[46 + k] += off*db*(xc[k]/r)/(1.0 + off*b);
    }
  }
  moment_species_apply_bc(app, 0.0, esp, esp->fcurr);

  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&app->local_ext, iter.idx);
    sync_fluid_metric_from_einstein(gkyl_array_cfetch(esp->fcurr, loc),
      gkyl_array_fetch(fsp->fcurr, loc), 0.0, true);
  }
  moment_species_apply_bc(app, 0.0, fsp, fsp->fcurr);
}

// Fields written per compared cell: raw slots, plus trK = chi^2 gt^{ij} K_ij (gamma_ij = gt_ij/chi^2).
static const char *dump_names[] = { "gxx", "gxy", "gyy", "gzz", "alpha", "Kxx", "trK", "chi",
  "Ax", "Dxxx", "Vx", "betax", "betay", "betaz", "Bxx" };
static const int dump_slots[] = { 0, 1, 4, 8, 9, 10, -1, 64, 46, 19, 49, 52, 53, 54, 55 };
#define NDUMP ((int) (sizeof dump_slots / sizeof dump_slots[0]))

static bool
in_compare_region(const gkyl_moment_app *app, const struct pulse_ctx *ctx, const int *idx, double *xc)
{
  gkyl_rect_grid_cell_center(&app->grid, idx, xc);
  for (int d = 0; d < 3; d++)
    if (fabs(xc[d]) >= 0.5 * ctx->Lcmp) return false;
  return true;
}

static double
trace_K(const double *q)
{
  double a = q[0], b = 0.5*(q[1] + q[3]), c = 0.5*(q[2] + q[6]);
  double d = q[4], e = 0.5*(q[5] + q[7]), f = q[8];
  double det = a*(d*f - e*e) - b*(b*f - e*c) + c*(b*e - d*c);
  double inv[3][3] = {
    { (d*f - e*e)/det, (c*e - b*f)/det, (b*e - c*d)/det },
    { (c*e - b*f)/det, (a*f - c*c)/det, (b*c - a*e)/det },
    { (b*e - c*d)/det, (b*c - a*e)/det, (a*d - b*b)/det },
  };
  double tr = 0.0;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      tr += inv[i][j] * q[10 + 3*i + j];
  return q[64] * q[64] * tr;
}

// Append one frame: time, then NDUMP fields for every compared cell (field-major).
static void
dump_frame(FILE *fp, gkyl_moment_app *app, const struct pulse_ctx *ctx, double t, long ncmp)
{
  const struct gkyl_array *f = app->species[1].fcurr;
  double *buf = gkyl_malloc(sizeof(double) * NDUMP * ncmp);
  long n = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3];
    if (!in_compare_region(app, ctx, iter.idx, xc)) continue;
    const double *q = gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, iter.idx));
    for (int m = 0; m < NDUMP; m++)
      buf[m*ncmp + n] = dump_slots[m] >= 0 ? q[dump_slots[m]] : trace_K(q);
    n++;
  }
  fwrite(&t, sizeof(double), 1, fp);
  fwrite(buf, sizeof(double), NDUMP * ncmp, fp);
  fflush(fp);
  gkyl_free(buf);
  if (fabs(t/10.0-round(t/10.0)) < 1e-10)
    gkyl_moment_app_write(app, t, (int)llround(t/10.0));
}

int
main(int argc, char **argv)
{
  pulse_run_defaults();
  setvbuf(stdout, NULL, _IOLBF, 0);
  struct gkyl_app_args app_args = parse_app_args(argc, argv);
  struct pulse_ctx ctx = create_ctx();

  int N = APP_ARGS_CHOOSE(app_args.xcells[0], 32);
  if ((app_args.xcells[1] && app_args.xcells[1] != N) || (app_args.xcells[2] && app_args.xcells[2] != N)) {
    fprintf(stderr, "Use the same cell count in x, y and z.\n");
    return 1;
  }
  double dx = ctx.L / N;

  // Fixed dt, identical across box sizes and shift cases at the same dx and Courant number, and an
  // exact divisor of the output interval. 1.75 bounds sqrt(2 alpha) + |beta| for |beta| <= 0.3.
  // With an MP species present the app CFL is 0.4*cfl_frac = 0.32 for both sectors, so C <= 0.3.
  int steps_per_frame = (int) ceil(ctx.dt_out / (ctx.courant * dx / 1.75) - 1.0e-12);
  double dt = ctx.dt_out / steps_per_frame;
  int nframes = (int) llround(ctx.t_end / ctx.dt_out);

  bool newrad = getenv("GKYL_NO_NEWRAD") == NULL;
  bool driver = pulse_flag_enabled("GKYL_EXPERIMENTAL") && pulse_flag_enabled("GKYL_GAMMA_DRIVER");

  char tag[256];
  snprintf(tag, sizeof tag, "pulse_L%g_N%d_C%g_b%g_drv%d_nr%d_T%g",
    ctx.L, N, ctx.courant, ctx.beta0, (int) driver, (int) newrad, ctx.t_end);
  const char *outdir = getenv("GKYL_PULSE_OUTDIR") ? getenv("GKYL_PULSE_OUTDIR") : "newrad_pulse_runs";
  mkdir(outdir, 0755);

  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp) {
    .gas_gamma = ctx.gas_gamma,
    .spacetime_gauge = GKYL_STATIC_GAUGE,
    .reinit_freq = 100,
    .spacetime = ctx.spacetime,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = false,
    .tov_eq = NULL,
    .disable_well_balanced = true,
    .p_atm = ctx.p_atm,
    .rho_atm = ctx.rho_atm,
  });
  struct gkyl_wv_eqn *einstein_eqn = gkyl_wv_vacuum_einstein_conformal_inew(
    &(struct gkyl_wv_vacuum_einstein_conformal_inp) {
      .excision_threshold = 0.0,
      .spacetime_slicing = ctx.slicing,
      .spacetime_evolution = ctx.evolution,
      .rp_type = WV_VACUUM_EINSTEIN_CONFORMAL_RP_HLL,
      .use_gpu = false,
    });

  struct gkyl_moment_species fluid = {
    .name = "gr_euler",
    .equation = gr_euler,
    .init = evalFluidInit,
    .ctx = &ctx,
    .scheme_type = GKYL_MOMENT_MP,
    .has_gr_euler = true,
    .gr_euler_gas_gamma = ctx.gas_gamma,
    .bcx = { GKYL_SPECIES_COPY, GKYL_SPECIES_COPY },
    .bcy = { GKYL_SPECIES_COPY, GKYL_SPECIES_COPY },
    .bcz = { GKYL_SPECIES_COPY, GKYL_SPECIES_COPY },
  };
  struct gkyl_moment_species einstein = {
    .name = "vacuum_einstein",
    .equation = einstein_eqn,
    .init = evalEinsteinInit,
    .ctx = &ctx,
    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .limiter = GKYL_MONOTONIZED_CENTERED,
    .has_vacuum_einstein_conformal = true,
    .vacuum_einstein_conformal_excision_threshold = 0.0,
    .vacuum_einstein_conformal_spacetime_slicing = ctx.slicing,
    .vacuum_einstein_conformal_spacetime_evolution = ctx.evolution,
    .bcx = { GKYL_SPECIES_RADIAL_FALLOFF, GKYL_SPECIES_RADIAL_FALLOFF },
    .bcy = { GKYL_SPECIES_RADIAL_FALLOFF, GKYL_SPECIES_RADIAL_FALLOFF },
    .bcz = { GKYL_SPECIES_RADIAL_FALLOFF, GKYL_SPECIES_RADIAL_FALLOFF },
  };

  struct gkyl_comm *comm = gkyl_null_comm_inew( &(struct gkyl_null_comm_inp) { .use_gpu = false } );
  struct gkyl_moment app_inp = {
    .ndim = 3,
    .lower = { -0.5 * ctx.L, -0.5 * ctx.L, -0.5 * ctx.L },
    .upper = {  0.5 * ctx.L,  0.5 * ctx.L,  0.5 * ctx.L },
    .cells = { N, N, N },
    .scheme_type = GKYL_MOMENT_MIXED,
    .mp_recon = app_args.mp_recon,
    .cfl_frac = 0.8, // as in the collapse run; the requested fixed dt stays below this limit
    .num_species = 2,
    .species = { fluid, einstein },
    .parallelism = { .use_gpu = false, .cuts = { 1, 1, 1 }, .comm = comm },
  };
  snprintf(app_inp.name, sizeof app_inp.name, "%s/pulse", outdir);
  gkyl_moment_app *app = gkyl_moment_app_new(&app_inp);

  gkyl_moment_app_apply_ic(app, 0.0);
  if (!moment_spacetime_set_equilibrium(app, &app->species[1], app->species[0].fcurr, ctx.gas_gamma)) {
    fprintf(stderr, "Flat spacetime reference rejected.\n");
    return 1;
  }
  add_lapse_pulse(app, &ctx);

  // The fluid takes half steps; the spacetime takes the full step.
  double dt_lim_fluid = 2.0 * moment_species_max_dt(app, &app->species[0]);
  double dt_lim_st = moment_species_max_dt(app, &app->species[1]);
  if (dt > fmin(dt_lim_fluid, dt_lim_st)) {
    fprintf(stderr, "[PULSE] dt=%g exceeds the stable step (spacetime %g, fluid %g); lower GKYL_PULSE_COURANT.\n",
      dt, dt_lim_st, dt_lim_fluid);
    return 1;
  }

  long ncmp = 0;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s_xyz.bin", outdir, tag);
  FILE *fxyz = fopen(path, "wb");
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3];
    if (!in_compare_region(app, &ctx, iter.idx, xc)) continue;
    fwrite(xc, sizeof(double), 3, fxyz);
    ncmp++;
  }
  fclose(fxyz);

  snprintf(path, sizeof path, "%s/%s.txt", outdir, tag);
  FILE *fmeta = fopen(path, "w");
  fprintf(fmeta, "tag=%s\nN=%d\nL=%.17g\ndx=%.17g\ndt=%.17g\nsteps_per_frame=%d\ndt_out=%.17g\n"
    "nframes=%d\nt_end=%.17g\ncourant=%.17g\namp=%.17g\nwidth=%.17g\nbeta0=%.17g\nLcmp=%.17g\n"
    "ncmp=%ld\nnewrad=%d\ngamma_driver=%d\nmu=%s\neta=%s\nslicing=%d\nevolution=%d\nfields=",
    tag, N, ctx.L, dx, dt, steps_per_frame, ctx.dt_out, nframes, ctx.t_end, ctx.courant, ctx.amp,
    ctx.width, ctx.beta0, ctx.Lcmp, ncmp, (int) newrad, (int) driver,
    getenv("GKYL_GAMMA_DRIVER") ? getenv("GKYL_GAMMA_DRIVER") : "off",
    getenv("GKYL_GAMMA_DRIVER_ETA") ? getenv("GKYL_GAMMA_DRIVER_ETA") : "off",
    (int) ctx.slicing, (int) ctx.evolution);
  for (int m = 0; m < NDUMP; m++) fprintf(fmeta, "%s%s", m ? "," : "", dump_names[m]);
  fprintf(fmeta, "\n");
  fclose(fmeta);

  snprintf(path, sizeof path, "%s/%s.bin", outdir, tag);
  FILE *fbin = fopen(path, "wb");

  printf("[PULSE] %s: dx=%g dt=%g (stable %g) (%d steps/frame, %d frames) A=%g w=%g beta^x=%g NewRad=%d driver=%d\n",
    tag, dx, dt, fmin(dt_lim_fluid, dt_lim_st), steps_per_frame, nframes, ctx.amp, ctx.width, ctx.beta0,
    (int) newrad, (int) driver);

  double t = 0.0;
  dump_frame(fbin, app, &ctx, t, ncmp);
  int status_code = 0;
  for (int frame = 1; frame <= nframes && status_code == 0; frame++) {
    for (int s = 0; s < steps_per_frame; s++) {
      struct gkyl_update_status st = gkyl_moment_update(app, dt);
      // Any rejection or shortened step invalidates the fixed-dt comparison.
      if (!st.success || fabs(st.dt_actual - dt) > 1.0e-12 * dt) {
        fprintf(stderr, "[PULSE] step at t=%.17g: success=%d dt_actual=%.17g (requested %.17g); stopping\n",
          t, (int) st.success, st.dt_actual, dt);
        status_code = 2;
        break;
      }
      t += dt;
    }
    if (status_code == 0) {
      t = frame * ctx.dt_out;
      dump_frame(fbin, app, &ctx, t, ncmp);
      printf("[PULSE] frame %d t=%g\n", frame, t);
    }
  }
  fclose(fbin);
  printf("[PULSE] done: %s/%s.bin (exit %d)\n", outdir, tag, status_code);

  gkyl_moment_app_release(app);
  gkyl_wv_eqn_release(gr_euler);
  gkyl_wv_eqn_release(einstein_eqn);
  gkyl_gr_spacetime_release(ctx.spacetime);
  gkyl_comm_release(comm);
  return status_code;
}
