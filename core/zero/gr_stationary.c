#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_stationary.h>
#include <gkyl_math.h>

// Gas at a point of an adiabat.
struct stationary_thermo {
  double dens; // Rest-mass density; e^(1 / gas_gamma) for the ultra-relativistic gas.
  double pres; // Pressure.
  double energy; // Energy density.
  double theta; // Temperature over the mass of a particle, p / rho.
  double enth; // Specific enthalpy, (e + p) / dens.
  double cs_sq; // Square of the sound speed.
};

// Gas and four-velocity of a state at a point.
struct stationary_state {
  struct stationary_thermo thermo; // Gas in its rest frame.
  double ucon[3]; // U^i along the directions of the caller.
};

// Geometry of a point: the metric along the directions of the caller and the derivatives that
// take components in the Cartesian-like coordinates of the spacetime to those directions.
struct stationary_point {
  struct gkyl_gr_metric_point mp; // Metric along the directions of the caller.
  double inv[3][3]; // gamma^ij.
  double sqrt_det; // sqrt(det gamma_ij).
  double cart[3]; // Cartesian-like coordinates X^a of the point.
  double jac[3][3]; // jac[a][i] = d X^a / d x^i, x^i the coordinate of direction i.
  double jac_inv[3][3]; // jac_inv[i][a] = d x^i / d X^a.
};

typedef void (*stationary_adiabat_t)(
  const struct gkyl_gr_stationary *stationary, double par, struct stationary_thermo *thermo
);
typedef double (*stationary_par_from_enth_t)(
  const struct gkyl_gr_stationary *stationary, double enth
);
typedef void (*stationary_state_t)(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
);
typedef void (*stationary_fluid_t)(const struct stationary_state *state, double *fout);
typedef double (*stationary_distf_t)(
  const struct gkyl_gr_stationary *stationary, double energy, double ang_mom
);

struct gkyl_gr_stationary {
  struct gkyl_gr_stationary_inp inp; // Input parameters.

  double hole_mass; // Mass of the hole of the spacetime.
  double hole_mspin; // a = M spin of the hole of the spacetime.

  double entropy; // K of the adiabat p = K rho^gas_gamma of the ideal gas.
  double dens_scale; // Density of the adiabat of the Juttner gas over stationary_synge_shape.
  double par_ref; // Parameter of the adiabat at the reference state.
  double mdot; // Flux of dens: sqrt(-g) dens U^x = -mdot, or r^2 dens U^r = -mdot.
  double bern; // enth sqrt(-g_tt) of the gas at rest, or -enth u_t of the flow.
  bool is_supersonic; // Branch of the slab inflow.
  double sonic_radius; // Sonic radius of the Michel flow.

  double theta_inf; // Tolman: T sqrt(-g_tt) over the mass of a particle.
  double tolman_scale; // Tolman: rest-mass density over theta exp(z) K_2(z) exp(-z), z = 1 / theta.
  double tolman_arg; // Tolman: z of the reference point.
  double tolman_amp; // Tolman: amplitude of the distribution times exp(-tolman_arg).

  double psi_t; // Petrich, Shapiro and Teukolsky: 2 sqrt(e) far from the hole.
  double rad_inner; // Petrich, Shapiro and Teukolsky: radius of the inner horizon.

  double ring_ang_mom; // Ring orbits: specific angular momentum of the central orbit.

  stationary_adiabat_t adiabat_func; // Gas on the adiabat at a value of its parameter.
  stationary_par_from_enth_t par_from_enth_func; // Parameter of the adiabat at an enthalpy.
  stationary_state_t state_func; // Gas and four-velocity of the state at a point.
  stationary_fluid_t fluid_func; // Values of gkyl_gr_stationary_eval_fluid from a state.
  stationary_distf_t distf_func; // Distribution at the constants of the motion of a particle.
  int num_fluid; // Number of values of gkyl_gr_stationary_eval_fluid.
};

// Root of a function that increases through it, between lo (negative) and hi (positive).
static double
stationary_bisect(double (*func)(double, const void *), const void *ctx, double lo, double hi)
{
  for (int i = 0; i < 128; ++i) {
    double mid = 0.5 * (lo + hi);
    if (func(mid, ctx) < 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

// Bracket of the root of an increasing function of a positive argument, by factors of 2 from a
// starting value.
static void
stationary_bracket(
  double (*func)(double, const void *), const void *ctx, double start, double *lo, double *hi
)
{
  *lo = start;
  *hi = start;
  while (func(*hi, ctx) < 0.0) {
    *hi = 2.0 * *hi;
  }
  while (func(*lo, ctx) > 0.0) {
    *lo = 0.5 * *lo;
  }
}

// Ideal gas on the adiabat p = K rho^gas_gamma; the parameter is rho.
static void
stationary_ideal_adiabat(
  const struct gkyl_gr_stationary *stationary, double par, struct stationary_thermo *thermo
)
{
  double gas_gamma = stationary->inp.gas_gamma;
  thermo->dens = par;
  thermo->theta = stationary->entropy * pow(par, gas_gamma - 1.0);
  thermo->pres = thermo->theta * par;
  thermo->energy = par + thermo->pres / (gas_gamma - 1.0);
  thermo->enth = 1.0 + gas_gamma / (gas_gamma - 1.0) * thermo->theta;
  thermo->cs_sq = gas_gamma * thermo->theta / thermo->enth;
}

static double
stationary_ideal_par_from_enth(const struct gkyl_gr_stationary *stationary, double enth)
{
  double gas_gamma = stationary->inp.gas_gamma;
  return pow(
    (enth - 1.0) * (gas_gamma - 1.0) / (gas_gamma * stationary->entropy), 1.0 / (gas_gamma - 1.0)
  );
}

// Ultra-relativistic gas: the parameter is n = e^(1 / gas_gamma), which isentropic flow conserves
// as a density, with the enthalpy n^(gas_gamma - 1) per unit n up to a constant factor.
static void
stationary_ultra_rel_adiabat(
  const struct gkyl_gr_stationary *stationary, double par, struct stationary_thermo *thermo
)
{
  double gas_gamma = stationary->inp.gas_gamma;
  thermo->dens = par;
  thermo->theta = 0.0;
  thermo->energy = pow(par, gas_gamma);
  thermo->pres = (gas_gamma - 1.0) * thermo->energy;
  thermo->enth = pow(par, gas_gamma - 1.0);
  thermo->cs_sq = gas_gamma - 1.0;
}

static double
stationary_ultra_rel_par_from_enth(const struct gkyl_gr_stationary *stationary, double enth)
{
  return pow(enth, 1.0 / (stationary->inp.gas_gamma - 1.0));
}

// Rest-mass density of the Juttner gas along an adiabat, up to a constant factor:
// theta exp(z) K_2(z) exp(z (K_3(z) / K_2(z) - 1)), z = 1 / theta.
static double
stationary_synge_shape(double theta)
{
  double arg = 1.0 / theta;
  double bessel2 = gkyl_math_bessel_k_scaled(2.0, arg);
  double ratio = gkyl_math_bessel_k_scaled(3.0, arg) / bessel2;
  return theta * bessel2 * exp(arg * (ratio - 1.0));
}

// Juttner gas on an adiabat; the parameter is theta = T / m. With G = K_3(z) / K_2(z), z = 1 /
// theta: h = G, dG/dz = G^2 - 5 G / z - 1, d ln(rho) / dz = 1 / z + z dG/dz and
// c_s^2 = d ln(h) / d ln(rho).
static void
stationary_synge_adiabat(
  const struct gkyl_gr_stationary *stationary, double par, struct stationary_thermo *thermo
)
{
  double arg = 1.0 / par;
  double bessel2 = gkyl_math_bessel_k_scaled(2.0, arg);
  double ratio = gkyl_math_bessel_k_scaled(3.0, arg) / bessel2;
  double dratio = ratio * ratio - 5.0 * ratio / arg - 1.0;
  thermo->dens = stationary->dens_scale * par * bessel2 * exp(arg * (ratio - 1.0));
  thermo->theta = par;
  thermo->pres = thermo->dens * par;
  thermo->energy = thermo->dens * (ratio - par);
  thermo->enth = ratio;
  thermo->cs_sq = (dratio / ratio) / (1.0 / arg + arg * dratio);
}

// Context of the roots along the adiabat of the Juttner gas: a target value.
struct stationary_target {
  const struct gkyl_gr_stationary *stationary; // Stationary state.
  double target; // Value to reach.
};

static double
stationary_enth_diff(double par, const void *ctx)
{
  const struct stationary_target *target = ctx;
  struct stationary_thermo thermo;
  target->stationary->adiabat_func(target->stationary, par, &thermo);
  return thermo.enth - target->target;
}

static double
stationary_cs_sq_diff(double par, const void *ctx)
{
  const struct stationary_target *target = ctx;
  struct stationary_thermo thermo;
  target->stationary->adiabat_func(target->stationary, par, &thermo);
  return thermo.cs_sq - target->target;
}

static double
stationary_synge_par_from_enth(const struct gkyl_gr_stationary *stationary, double enth)
{
  struct stationary_target target = {.stationary = stationary, .target = enth};
  double lo, hi;
  stationary_bracket(stationary_enth_diff, &target, stationary->par_ref, &lo, &hi);
  return stationary_bisect(stationary_enth_diff, &target, lo, hi);
}

// Adiabat through a state of given rest-mass density (energy density for the ultra-relativistic
// gas) and pressure, which becomes the reference state.
static void
stationary_adiabat_from_state(struct gkyl_gr_stationary *stationary, double dens, double pres)
{
  double gas_gamma = stationary->inp.gas_gamma;
  switch (stationary->inp.eos) {
    case GKYL_GR_STATIONARY_EOS_IDEAL:
      stationary->entropy = pres / pow(dens, gas_gamma);
      stationary->par_ref = dens;
      break;

    case GKYL_GR_STATIONARY_EOS_ULTRA_REL:
      stationary->par_ref = pow(dens, 1.0 / gas_gamma);
      break;

    case GKYL_GR_STATIONARY_EOS_SYNGE:
      stationary->par_ref = pres / dens;
      stationary->dens_scale = dens / stationary_synge_shape(stationary->par_ref);
      break;
  }
}

// Adiabat through a state of given rest-mass density (energy density for the ultra-relativistic
// gas, whose sound speed is fixed) and sound speed, which becomes the reference state.
static void
stationary_adiabat_from_sound(struct gkyl_gr_stationary *stationary, double dens, double cs_sq)
{
  double gas_gamma = stationary->inp.gas_gamma;
  switch (stationary->inp.eos) {
    case GKYL_GR_STATIONARY_EOS_IDEAL:
      stationary->entropy =
        cs_sq / (gas_gamma - cs_sq * gas_gamma / (gas_gamma - 1.0)) / pow(dens, gas_gamma - 1.0);
      stationary->par_ref = dens;
      break;

    case GKYL_GR_STATIONARY_EOS_ULTRA_REL:
      stationary->par_ref = pow(dens, 1.0 / gas_gamma);
      break;

    case GKYL_GR_STATIONARY_EOS_SYNGE: {
      struct stationary_target target = {.stationary = stationary, .target = cs_sq};
      double lo, hi;
      stationary->dens_scale = 1.0;
      stationary_bracket(stationary_cs_sq_diff, &target, 1.0, &lo, &hi);
      stationary->par_ref = stationary_bisect(stationary_cs_sq_diff, &target, lo, hi);
      stationary->dens_scale = dens / stationary_synge_shape(stationary->par_ref);
      break;
    }
  }
}

// Context of the roots of a flow: with n the density and h the enthalpy on the adiabat,
// n U A = -mdot and h u_t = -bern with u_t^2 = potential + U^2 at one station of the flow.
struct stationary_flow {
  const struct gkyl_gr_stationary *stationary; // Stationary state.
  double area; // A.
  double potential; // -g_tt.
};

// (bern / h)^2 - (mdot / (A n))^2 - potential: zero on the flow, largest at the sonic value of
// the parameter of the adiabat.
static double
stationary_flow_func(double par, const void *ctx)
{
  const struct stationary_flow *flow = ctx;
  const struct gkyl_gr_stationary *stationary = flow->stationary;
  struct stationary_thermo thermo;
  stationary->adiabat_func(stationary, par, &thermo);
  double ut = stationary->bern / thermo.enth, vel = stationary->mdot / (flow->area * thermo.dens);
  return ut * ut - vel * vel - flow->potential;
}

static double
stationary_flow_func_neg(double par, const void *ctx)
{
  return -stationary_flow_func(par, ctx);
}

// c_s^2 (bern / h)^2 - (mdot / (A n))^2, which increases through the sonic value of the parameter.
static double
stationary_sonic_func(double par, const void *ctx)
{
  const struct stationary_flow *flow = ctx;
  const struct gkyl_gr_stationary *stationary = flow->stationary;
  struct stationary_thermo thermo;
  stationary->adiabat_func(stationary, par, &thermo);
  double ut = stationary->bern / thermo.enth, vel = stationary->mdot / (flow->area * thermo.dens);
  return thermo.cs_sq * ut * ut - vel * vel;
}

static double
stationary_sonic_par(const struct stationary_flow *flow)
{
  double lo, hi;
  stationary_bracket(stationary_sonic_func, flow, flow->stationary->par_ref, &lo, &hi);
  return stationary_bisect(stationary_sonic_func, flow, lo, hi);
}

// Parameter of the adiabat at a station of a flow: the root below the sonic value on the
// supersonic branch, above it on the subsonic one.
static double
stationary_flow_par(
  const struct gkyl_gr_stationary *stationary, double area, double potential, bool is_supersonic
)
{
  struct stationary_flow flow = {.stationary = stationary, .area = area, .potential = potential};
  double par_sonic = stationary_sonic_par(&flow);
  if (is_supersonic) {
    return stationary_bisect(stationary_flow_func, &flow, 1.0e-14 * par_sonic, par_sonic);
  }
  double par_up = par_sonic;
  while (stationary_flow_func(par_up, &flow) > 0.0) {
    par_up = 2.0 * par_up;
  }
  return stationary_bisect(stationary_flow_func_neg, &flow, par_sonic, par_up);
}

static void
stationary_point_init(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_point *pt
)
{
  const struct gkyl_chart_metric_ctx *chart_ctx = &stationary->inp.chart_ctx;
  double chart_pos[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_chart_coords(chart_ctx, xn, chart_pos);
  gkyl_chart_to_cart(
    chart_ctx->chart, chart_ctx->chart_param, chart_pos, pt->cart, jac, jac_inv, hess
  );
  int dirs[3];
  gkyl_chart_dirs(chart_ctx->coords, dirs);
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < 3; ++i) {
      pt->jac[a][i] = jac[a][dirs[i]];
      pt->jac_inv[i][a] = jac_inv[dirs[i]][a];
    }
  }
  gkyl_chart_metric_point_dirs(chart_ctx, t, xn, &pt->mp);
  if (!gkyl_gr_metric_point_is_regular(&pt->mp)) {
    gkyl_exit("gkyl_gr_stationary: a state is evaluated at a point where the lapse of the "
              "spacetime is not positive. Boyer-Lindquist and quasi-isotropic coordinates end on "
              "the horizon: keep the grid, and the ghost layer of an edge that holds the state, "
              "outside of it.");
  }
  pt->sqrt_det = sqrt(gkyl_gr_metric_point_inv(&pt->mp, pt->inv));
}

// Spatial components along the directions of the caller of the covector
// w = w_time dt + w_rad dr in the ingoing Kerr coordinates of the hole; its time component is
// w_time.
static void
stationary_hole_covector(
  const struct stationary_point *pt, const struct gkyl_gr_hole_point *hole, double w_time,
  double w_rad, double *wcov
)
{
  for (int i = 0; i < 3; ++i) {
    wcov[i] = 0.0;
    for (int a = 0; a < 3; ++a) {
      wcov[i] += (w_time * hole->jac[0][a + 1] + w_rad * hole->jac[1][a + 1]) * pt->jac[a][i];
    }
  }
}

static void
stationary_hydrostatic_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  double enth = stationary->bern / sqrt(-gkyl_gr_metric_point_gtt(&pt.mp));
  double par = stationary->par_from_enth_func(stationary, enth);
  stationary->adiabat_func(stationary, par, &state->thermo);
  for (int i = 0; i < 3; ++i) {
    state->ucon[i] = 0.0;
  }
}

static void
stationary_tolman_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  double theta = stationary->theta_inf / sqrt(-gkyl_gr_metric_point_gtt(&pt.mp));
  double arg = 1.0 / theta;
  double bessel2 = gkyl_math_bessel_k_scaled(2.0, arg);
  double ratio = gkyl_math_bessel_k_scaled(3.0, arg) / bessel2;
  struct stationary_thermo *thermo = &state->thermo;
  thermo->dens = stationary->tolman_scale * theta * bessel2 * exp(stationary->tolman_arg - arg);
  thermo->theta = theta;
  thermo->pres = thermo->dens * theta;
  thermo->energy = thermo->dens * (ratio - theta);
  thermo->enth = ratio;
  thermo->cs_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    state->ucon[i] = 0.0;
  }
}

// Area and potential of a station of the flow along the first direction of the caller, and
// sqrt(-g): with only U^t and U^x, u_t^2 = -g_tt + (g_tx^2 - g_tt g_xx) (U^x)^2, so the flow is
// that of stationary_flow with the area sqrt(-g) / sqrt(g_tx^2 - g_tt g_xx).
static void
stationary_slab_station(
  const struct stationary_point *pt, double *area, double *potential, double *sqrt_g
)
{
  double gtt = gkyl_gr_metric_point_gtt(&pt->mp), gtx = 0.0, gxx = pt->mp.metric[0][0];
  for (int j = 0; j < 3; ++j) {
    gtx += pt->mp.metric[0][j] * pt->mp.shift[j];
  }
  *sqrt_g = pt->mp.lapse * pt->sqrt_det;
  *area = *sqrt_g / sqrt(gtx * gtx - gtt * gxx);
  *potential = -gtt;
}

static void
stationary_slab_inflow_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  double area, potential, sqrt_g;
  stationary_slab_station(&pt, &area, &potential, &sqrt_g);
  double par = stationary_flow_par(stationary, area, potential, stationary->is_supersonic);
  stationary->adiabat_func(stationary, par, &state->thermo);
  state->ucon[0] = -stationary->mdot / (sqrt_g * state->thermo.dens);
  state->ucon[1] = 0.0;
  state->ucon[2] = 0.0;
}

// With f = 1 - 2 M / r, U = U^r and u_t = -bern / h: in ingoing Kerr coordinates
// U = (1 - f) u_t + f u_r, and with u_t^2 = f + U^2 the form of u_r that stays finite at f = 0 for
// an inflow is (U^2 (2 - f) - (1 - f)^2) / (U + (1 - f) u_t).
static void
stationary_michel_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  struct gkyl_gr_hole_point hole;
  gkyl_gr_spacetime_hole_point(
    stationary->inp.chart_ctx.spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &hole
  );

  double rad = hole.rad;
  double potential = 1.0 - 2.0 * hole.mass / rad;
  double par =
    stationary_flow_par(stationary, rad * rad, potential, rad < stationary->sonic_radius);
  stationary->adiabat_func(stationary, par, &state->thermo);

  double vel_rad = -stationary->mdot / (rad * rad * state->thermo.dens);
  double w_time = -stationary->bern / state->thermo.enth;
  double w_rad = (vel_rad * vel_rad * (2.0 - potential) - (1.0 - potential) * (1.0 - potential)) /
                 (vel_rad + (1.0 - potential) * w_time);
  double wcov[3];
  stationary_hole_covector(&pt, &hole, w_time, w_rad, wcov);
  gkyl_gr_metric_point_raise(&pt.mp, pt.inv, w_time, wcov, state->ucon);
}

// The gas of Michel's flow of the hole without spin on a hole with spin: at the Boyer-Lindquist
// radius its density and pressure and its energy h u_t = -bern, with u_phi = u_theta = 0, falling
// in. With E = -u_t, Sigma = r^2 + a^2 cos^2(theta), Delta = r^2 - 2 M r + a^2 and
// K = Sigma + a^2 sin^2(theta) E^2, the unit norm in the coordinates (v = t + r, r, theta, phi)
// is Delta u_r^2 - 2 (r^2 + a^2) E u_r + K = 0, whose root finite at the horizon is
// K / ((r^2 + a^2) E + sqrt((r^2 + a^2)^2 E^2 - Delta K)); the covector is -E dt + (u_r - E) dr in
// ingoing Kerr coordinates. Without spin it is Michel's flow.
static void
stationary_michel_relax_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  struct gkyl_gr_hole_point hole;
  gkyl_gr_spacetime_hole_point(
    stationary->inp.chart_ctx.spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &hole
  );

  double rad = hole.rad, mspin = hole.mspin;
  double potential = 1.0 - 2.0 * hole.mass / rad;
  double par =
    stationary_flow_par(stationary, rad * rad, potential, rad < stationary->sonic_radius);
  stationary->adiabat_func(stationary, par, &state->thermo);

  double energy = stationary->bern / state->thermo.enth;
  double sin_th = sin(hole.theta), cos_th = cos(hole.theta);
  double sigma = rad * rad + mspin * mspin * cos_th * cos_th;
  double delta = rad * rad - 2.0 * hole.mass * rad + mspin * mspin;
  double norm = sigma + mspin * mspin * sin_th * sin_th * energy * energy;
  double fall = (rad * rad + mspin * mspin) * energy;
  double w_time = -energy;
  double w_rad = norm / (fall + sqrt(fall * fall - delta * norm)) - energy;
  double wcov[3];
  stationary_hole_covector(&pt, &hole, w_time, w_rad, wcov);
  gkyl_gr_metric_point_raise(&pt.mp, pt.inv, w_time, wcov, state->ucon);
}

// The gradient of the potential is -psi_t dt + G' dr in ingoing Kerr coordinates, and
// 4 e = -g^(mu nu) d_mu psi d_nu psi.
static void
stationary_pst_state(
  const struct gkyl_gr_stationary *stationary, double t, const double *xn,
  struct stationary_state *state
)
{
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  struct gkyl_gr_hole_point hole;
  gkyl_gr_spacetime_hole_point(
    stationary->inp.chart_ctx.spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &hole
  );

  double w_time = -stationary->psi_t;
  double w_rad = 2.0 * hole.mass * stationary->psi_t / (hole.rad - stationary->rad_inner);
  double wcov[3], grad[3];
  stationary_hole_covector(&pt, &hole, w_time, w_rad, wcov);
  double grad_time = gkyl_gr_metric_point_raise(&pt.mp, pt.inv, w_time, wcov, grad);
  double norm_sq = w_time * grad_time;
  for (int i = 0; i < 3; ++i) {
    norm_sq += wcov[i] * grad[i];
  }

  struct stationary_thermo *thermo = &state->thermo;
  thermo->energy = -0.25 * norm_sq;
  thermo->pres = thermo->energy;
  thermo->dens = sqrt(thermo->energy);
  thermo->theta = 0.0;
  thermo->enth = 2.0 * thermo->dens;
  thermo->cs_sq = 1.0;
  for (int i = 0; i < 3; ++i) {
    state->ucon[i] = grad[i] / (2.0 * sqrt(thermo->energy));
  }
}

static void
stationary_fluid_rest_mass(const struct stationary_state *state, double *fout)
{
  fout[0] = state->thermo.dens;
  for (int i = 0; i < 3; ++i) {
    fout[1 + i] = state->ucon[i];
  }
  fout[4] = state->thermo.pres;
}

static void
stationary_fluid_ultra_rel(const struct stationary_state *state, double *fout)
{
  fout[0] = state->thermo.energy;
  for (int i = 0; i < 3; ++i) {
    fout[1 + i] = state->ucon[i];
  }
}

// Specific energy and angular momentum of the circular equatorial orbit of radius rad around a
// hole of mass `mass` whose spin parameter along the orbital angular momentum is mspin (Bardeen,
// Press and Teukolsky 1972).
static void
stationary_circular_orbit(double mass, double mspin, double rad, double *energy, double *ang_mom)
{
  double root = sqrt(mass / rad) / rad;
  double denom = sqrt(1.0 - 3.0 * mass / rad + 2.0 * mspin * root);
  *energy = (1.0 - 2.0 * mass / rad + mspin * root) / denom;
  *ang_mom = sqrt(mass * rad) * (1.0 - 2.0 * mspin * root + mspin * mspin / (rad * rad)) / denom;
}

// Context of the radius of the circular orbit of a given specific angular momentum.
struct stationary_orbit {
  double mass; // Mass of the hole.
  double mspin; // Spin parameter of the hole along the orbital angular momentum.
  double ang_mom; // Specific angular momentum of the orbit.
};

static double
stationary_orbit_func(double rad, const void *ctx)
{
  const struct stationary_orbit *orbit = ctx;
  double energy, ang_mom;
  stationary_circular_orbit(orbit->mass, orbit->mspin, rad, &energy, &ang_mom);
  return ang_mom - orbit->ang_mom;
}

// Radius of the innermost stable circular orbit (Bardeen, Press and Teukolsky 1972).
static double
stationary_isco_radius(double mass, double mspin)
{
  double spin = mspin / mass;
  double z1 = 1.0 + cbrt(1.0 - spin * spin) * (cbrt(1.0 + spin) + cbrt(1.0 - spin));
  double z2 = sqrt(3.0 * spin * spin + z1 * z1);
  double sign = spin >= 0.0 ? 1.0 : -1.0;
  return mass * (3.0 + z2 - sign * sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
}

static double
stationary_tolman_distf(const struct gkyl_gr_stationary *stationary, double energy, double ang_mom)
{
  double arg = energy / (stationary->inp.mass * stationary->theta_inf);
  return stationary->tolman_amp * exp(stationary->tolman_arg - arg);
}

static double
stationary_ring_distf(const struct gkyl_gr_stationary *stationary, double energy, double ang_mom)
{
  const struct gkyl_gr_stationary_inp *inp = &stationary->inp;
  double mass = stationary->hole_mass;
  double spec_ang_mom = ang_mom / inp->mass;
  // Spin parameter along the orbital angular momentum: negative for a retrograde orbit.
  struct stationary_orbit orbit = {
    .mass = mass,
    .mspin = spec_ang_mom >= 0.0 ? stationary->hole_mspin : -stationary->hole_mspin,
    .ang_mom = fabs(spec_ang_mom),
  };

  // The angular momentum of the circular orbits increases outwards from the innermost stable one.
  double rad_lo = stationary_isco_radius(mass, orbit.mspin);
  if (stationary_orbit_func(rad_lo, &orbit) > 0.0) {
    return 0.0;
  }
  double rad_hi = 2.0 * rad_lo;
  while (stationary_orbit_func(rad_hi, &orbit) < 0.0) {
    rad_hi = 2.0 * rad_hi;
  }
  double rad = stationary_bisect(stationary_orbit_func, &orbit, rad_lo, rad_hi);
  double energy_circ, ang_mom_circ;
  stationary_circular_orbit(mass, orbit.mspin, rad, &energy_circ, &ang_mom_circ);

  double dev = (spec_ang_mom - stationary->ring_ang_mom) / inp->ring_width;
  return inp->ring_dens * exp(-(energy - inp->mass * energy_circ) / inp->ring_temp) *
         exp(-0.5 * dev * dev);
}

static void
stationary_hole_consts(struct gkyl_gr_stationary *stationary)
{
  const struct gkyl_gr_spacetime *spacetime = stationary->inp.chart_ctx.spacetime;
  assert(spacetime && spacetime->hole_point_func);
  struct gkyl_gr_hole_point hole;
  gkyl_gr_spacetime_hole_point(spacetime, 0.0, 0.0, 0.0, 1.0, &hole);
  stationary->hole_mass = hole.mass;
  stationary->hole_mspin = hole.mspin;
}

struct gkyl_gr_stationary *
gkyl_gr_stationary_new(const struct gkyl_gr_stationary_inp *inp)
{
  assert(inp->chart_ctx.frame_rotation == 0.0);

  struct gkyl_gr_stationary *stationary = gkyl_malloc(sizeof(struct gkyl_gr_stationary));
  *stationary = (struct gkyl_gr_stationary){.inp = *inp};
  if (inp->chart_ctx.spacetime) {
    gkyl_gr_spacetime_acquire(inp->chart_ctx.spacetime);
  }

  switch (inp->eos) {
    case GKYL_GR_STATIONARY_EOS_IDEAL:
      stationary->adiabat_func = stationary_ideal_adiabat;
      stationary->par_from_enth_func = stationary_ideal_par_from_enth;
      stationary->fluid_func = stationary_fluid_rest_mass;
      stationary->num_fluid = 5;
      break;

    case GKYL_GR_STATIONARY_EOS_ULTRA_REL:
      stationary->adiabat_func = stationary_ultra_rel_adiabat;
      stationary->par_from_enth_func = stationary_ultra_rel_par_from_enth;
      stationary->fluid_func = stationary_fluid_ultra_rel;
      stationary->num_fluid = 4;
      break;

    case GKYL_GR_STATIONARY_EOS_SYNGE:
      stationary->adiabat_func = stationary_synge_adiabat;
      stationary->par_from_enth_func = stationary_synge_par_from_enth;
      stationary->fluid_func = stationary_fluid_rest_mass;
      stationary->num_fluid = 5;
      break;
  }

  switch (inp->id) {
    case GKYL_GR_STATIONARY_HYDROSTATIC: {
      stationary_adiabat_from_state(stationary, inp->ref_dens, inp->ref_pres);
      struct stationary_point pt;
      struct stationary_thermo thermo;
      stationary_point_init(stationary, 0.0, inp->ref_point, &pt);
      stationary->adiabat_func(stationary, stationary->par_ref, &thermo);
      stationary->bern = thermo.enth * sqrt(-gkyl_gr_metric_point_gtt(&pt.mp));
      stationary->state_func = stationary_hydrostatic_state;
      break;
    }

    case GKYL_GR_STATIONARY_TOLMAN: {
      assert(inp->eos == GKYL_GR_STATIONARY_EOS_SYNGE);
      struct stationary_point pt;
      stationary_point_init(stationary, 0.0, inp->ref_point, &pt);
      double theta = inp->ref_pres / inp->ref_dens, arg = 1.0 / theta;
      double bessel2 = gkyl_math_bessel_k_scaled(2.0, arg);
      stationary->theta_inf = theta * sqrt(-gkyl_gr_metric_point_gtt(&pt.mp));
      stationary->tolman_arg = arg;
      stationary->tolman_scale = inp->ref_dens / (theta * bessel2);
      // The integral of exp(-E / T) over the momenta is 4 pi m^3 theta K_2(1 / theta).
      stationary->tolman_amp = inp->ref_dens / (4.0 * M_PI * pow(inp->mass, 4.0) * theta * bessel2);
      stationary->state_func = stationary_tolman_state;
      stationary->distf_func = stationary_tolman_distf;
      break;
    }

    case GKYL_GR_STATIONARY_SLAB_INFLOW: {
      stationary_adiabat_from_state(stationary, inp->ref_dens, inp->ref_pres);
      struct stationary_point pt;
      struct stationary_thermo thermo;
      stationary_point_init(stationary, 0.0, inp->ref_point, &pt);
      stationary->adiabat_func(stationary, stationary->par_ref, &thermo);
      double area, potential, sqrt_g;
      stationary_slab_station(&pt, &area, &potential, &sqrt_g);
      double vel = sqrt_g * inp->ref_vel / area;
      stationary->mdot = -sqrt_g * thermo.dens * inp->ref_vel;
      stationary->bern = thermo.enth * sqrt(potential + vel * vel);
      struct stationary_flow flow = {.stationary = stationary, .area = area, .potential = potential};
      stationary->is_supersonic = stationary->par_ref < stationary_sonic_par(&flow);
      stationary->state_func = stationary_slab_inflow_state;
      break;
    }

    case GKYL_GR_STATIONARY_MICHEL: {
      stationary_hole_consts(stationary);
      assert(stationary->hole_mspin == 0.0 || inp->michel_relax_spin);
      double mass = stationary->hole_mass, gas_gamma = inp->gas_gamma;
      // At the sonic radius (U^r)^2 = M / (2 r) and c_s^2 = (U^r)^2 / (1 - 3 (U^r)^2).
      double vel_sq = inp->eos == GKYL_GR_STATIONARY_EOS_ULTRA_REL ?
                        (gas_gamma - 1.0) / (3.0 * gas_gamma - 2.0) :
                        mass / (2.0 * inp->sonic_radius);
      stationary->sonic_radius = mass / (2.0 * vel_sq);
      stationary_adiabat_from_sound(stationary, inp->ref_dens, vel_sq / (1.0 - 3.0 * vel_sq));
      struct stationary_thermo thermo;
      stationary->adiabat_func(stationary, stationary->par_ref, &thermo);
      stationary->mdot =
        stationary->sonic_radius * stationary->sonic_radius * thermo.dens * sqrt(vel_sq);
      stationary->bern = thermo.enth * sqrt(1.0 - 3.0 * vel_sq);
      stationary->state_func = inp->michel_relax_spin ? stationary_michel_relax_state :
                                                        stationary_michel_state;
      break;
    }

    case GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY: {
      assert(inp->eos == GKYL_GR_STATIONARY_EOS_ULTRA_REL && inp->gas_gamma == 2.0);
      stationary_hole_consts(stationary);
      double mass = stationary->hole_mass, mspin = stationary->hole_mspin;
      stationary->psi_t = 2.0 * sqrt(inp->energy_inf);
      stationary->rad_inner = mass - sqrt(mass * mass - mspin * mspin);
      stationary->state_func = stationary_pst_state;
      break;
    }

    case GKYL_GR_STATIONARY_WALD:
      stationary_hole_consts(stationary);
      break;

    case GKYL_GR_STATIONARY_RING_ORBITS: {
      stationary_hole_consts(stationary);
      double energy;
      stationary_circular_orbit(
        stationary->hole_mass, stationary->hole_mspin, inp->ring_radius, &energy,
        &stationary->ring_ang_mom
      );
      stationary->distf_func = stationary_ring_distf;
      break;
    }
  }

  return stationary;
}

int
gkyl_gr_stationary_num_fluid(const struct gkyl_gr_stationary *stationary)
{
  return stationary->num_fluid;
}

void
gkyl_gr_stationary_eval_fluid(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary *stationary = ctx;
  assert(stationary->state_func);
  struct stationary_state state;
  stationary->state_func(stationary, t, xn, &state);
  stationary->fluid_func(&state, fout);
}

void
gkyl_gr_stationary_eval_lte(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary *stationary = ctx;
  assert(stationary->state_func && stationary->inp.eos != GKYL_GR_STATIONARY_EOS_ULTRA_REL);
  struct stationary_state state;
  stationary->state_func(stationary, t, xn, &state);
  fout[0] = state.thermo.dens / stationary->inp.mass;
  for (int i = 0; i < 3; ++i) {
    fout[1 + i] = state.ucon[i];
  }
  fout[4] = stationary->inp.mass * state.thermo.theta;
}

// In the Cartesian-like coordinates of the spacetime the generator of the rotations is
// psi^k = hole.rot, with constant derivatives, and that of the time translations is d/dt. Lowered,
// psi_t = beta_k psi^k, psi_j = gamma_jk psi^k, eta_t = g_tt and eta_j = beta_j. The field is
// F = dA: E_k = F_kt = d_k A_t and F_kj = d_k A_j - d_j A_k, taken to the directions of the caller
// as covariant tensors. There B^i = eps^ijk F_jk / (2 sqrt(gamma)), eps^123 = 1 in the order of the
// directions of the caller, and D^i = gamma^ij (E_j + beta^k F_kj) / alpha.
void
gkyl_gr_stationary_eval_field(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary *stationary = ctx;
  assert(stationary->inp.id == GKYL_GR_STATIONARY_WALD);
  const struct gkyl_gr_spacetime *spacetime = stationary->inp.chart_ctx.spacetime;
  double half_field = 0.5 * stationary->inp.field_inf, mspin = stationary->hole_mspin;

  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  struct gkyl_gr_hole_point hole;
  struct gkyl_gr_metric_point mc;
  gkyl_gr_spacetime_hole_point(spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &hole);
  gkyl_gr_spacetime_metric_point(spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &mc);
  double drot[3][3] = {{0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

  double shift_cov[3] = {0.0};
  for (int j = 0; j < 3; ++j) {
    for (int l = 0; l < 3; ++l) {
      shift_cov[j] += mc.metric[j][l] * mc.shift[l];
    }
  }
  // dpot_time[k] = d_k A_t and dpot[k][j] = d_k A_j.
  double dpot_time[3], dpot[3][3];
  for (int k = 0; k < 3; ++k) {
    double dshift_cov[3], drot_cov[3];
    for (int j = 0; j < 3; ++j) {
      dshift_cov[j] = 0.0;
      drot_cov[j] = 0.0;
      for (int l = 0; l < 3; ++l) {
        dshift_cov[j] += mc.dmetric[k][j][l] * mc.shift[l] + mc.metric[j][l] * mc.dshift[k][l];
        drot_cov[j] += mc.dmetric[k][j][l] * hole.rot[l] + mc.metric[j][l] * drot[k][l];
      }
    }
    double dgtt = -2.0 * mc.lapse * mc.dlapse[k], drot_time = 0.0;
    for (int l = 0; l < 3; ++l) {
      dgtt += dshift_cov[l] * mc.shift[l] + shift_cov[l] * mc.dshift[k][l];
      drot_time += dshift_cov[l] * hole.rot[l] + shift_cov[l] * drot[k][l];
    }
    dpot_time[k] = half_field * (drot_time + 2.0 * mspin * dgtt);
    for (int j = 0; j < 3; ++j) {
      dpot[k][j] = half_field * (drot_cov[j] + 2.0 * mspin * dshift_cov[j]);
    }
  }

  double elc[3] = {0.0}, mag[3][3] = {{0.0}};
  for (int i = 0; i < 3; ++i) {
    for (int a = 0; a < 3; ++a) {
      elc[i] += pt.jac[a][i] * dpot_time[a];
      for (int j = 0; j < 3; ++j) {
        for (int b = 0; b < 3; ++b) {
          mag[i][j] += pt.jac[a][i] * pt.jac[b][j] * (dpot[a][b] - dpot[b][a]);
        }
      }
    }
  }

  for (int i = 0; i < 3; ++i) {
    fout[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      double elc_normal = elc[j];
      for (int k = 0; k < 3; ++k) {
        elc_normal += pt.mp.shift[k] * mag[k][j];
      }
      fout[i] += pt.inv[i][j] * elc_normal / pt.mp.lapse;
    }
  }
  fout[3] = mag[1][2] / pt.sqrt_det;
  fout[4] = mag[2][0] / pt.sqrt_det;
  fout[5] = mag[0][1] / pt.sqrt_det;
}

void
gkyl_gr_stationary_eval_rot(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary *stationary = ctx;
  const struct gkyl_gr_spacetime *spacetime = stationary->inp.chart_ctx.spacetime;
  assert(spacetime && spacetime->hole_point_func);
  struct stationary_point pt;
  stationary_point_init(stationary, t, xn, &pt);
  struct gkyl_gr_hole_point hole;
  gkyl_gr_spacetime_hole_point(spacetime, t, pt.cart[0], pt.cart[1], pt.cart[2], &hole);
  for (int i = 0; i < 3; ++i) {
    fout[i] = 0.0;
    for (int a = 0; a < 3; ++a) {
      fout[i] += pt.jac_inv[i][a] * hole.rot[a];
    }
  }
}

bool
gkyl_gr_stationary_is_distf(const struct gkyl_gr_stationary *stationary)
{
  return stationary->distf_func != 0;
}

double
gkyl_gr_stationary_distf(const struct gkyl_gr_stationary *stationary, double energy, double ang_mom)
{
  assert(stationary->distf_func);
  return stationary->distf_func(stationary, energy, ang_mom);
}

void
gkyl_gr_stationary_release(struct gkyl_gr_stationary *stationary)
{
  if (stationary->inp.chart_ctx.spacetime) {
    gkyl_gr_spacetime_release(stationary->inp.chart_ctx.spacetime);
  }
  gkyl_free(stationary);
}
