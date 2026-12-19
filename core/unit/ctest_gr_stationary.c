#include <acutest.h>
#include <math.h>

#include <gkyl_chart.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_stationary.h>
#include <gkyl_math.h>

// Reference values below marked "input" are the initial states that the regression inputs of the
// same name typed in closed form in Kerr-Schild coordinates, printed with 17 digits; those inputs
// now take their states from this module.

// Input of a state on a chart of a spacetime, without the parameters of the state.
static struct gkyl_gr_stationary_inp
chart_inp(
  enum gkyl_gr_stationary_id id, enum gkyl_chart_kind chart, double chart_param, int ndim,
  const struct gkyl_gr_spacetime *spacetime
)
{
  return (struct gkyl_gr_stationary_inp){
    .id = id,
    .chart_ctx = {.chart = chart, .chart_param = chart_param, .ndim = ndim, .spacetime = spacetime},
    .mass = 1.0,
  };
}

// The three coordinate systems of a hole of mass `mass` and spin `spin`: Kerr-Schild,
// Boyer-Lindquist and quasi-isotropic, with the charts in which the first coordinate is the
// radius of each: spheroidal, spheroidal and spherical.
struct hole_set {
  struct gkyl_gr_spacetime *spacetime[3]; // Spacetimes.
  enum gkyl_chart_kind chart[3]; // Charts.
  double chart_param[3]; // Parameters of the charts.
  double mass, mspin; // M and a.
};

static struct hole_set
hole_set_new(double mass, double spin)
{
  return (struct hole_set){
    .spacetime =
      {gkyl_gr_blackhole_new(false, mass, spin, 0.0, 0.0, 0.0),
       gkyl_gr_boyer_lindquist_new(false, mass, spin, 0.0, 0.0, 0.0),
       gkyl_gr_blackhole_isotropic_new(false, mass, spin, 0.0, 0.0, 0.0)},
    .chart = {GKYL_CHART_SPHEROIDAL, GKYL_CHART_SPHEROIDAL, GKYL_CHART_SPH},
    .chart_param = {mass * spin, mass * spin, 0.0},
    .mass = mass,
    .mspin = mass * spin,
  };
}

static void
hole_set_release(struct hole_set *set)
{
  for (int c = 0; c < 3; ++c) {
    gkyl_gr_spacetime_release(set->spacetime[c]);
  }
}

// Radial coordinate of system c of a hole set at the Boyer-Lindquist radius rad, and dr / d(that
// coordinate): the quasi-isotropic radius has r = rho + M + (M^2 - a^2) / (4 rho).
static double
hole_set_rad(const struct hole_set *set, int c, double rad, double *drad)
{
  *drad = 1.0;
  if (c < 2) {
    return rad;
  }
  double horizon_sq = 0.25 * (set->mass * set->mass - set->mspin * set->mspin);
  double iso_rad =
    0.5 * (rad - set->mass + sqrt((rad - set->mass) * (rad - set->mass) - 4.0 * horizon_sq));
  *drad = 1.0 - horizon_sq / (iso_rad * iso_rad);
  return iso_rad;
}

// Conserved state sqrt(gamma) [D, S_i, tau] of the GR Euler equations of an ideal gas from
// [rho, U^i, p] at a point of the chart of a state.
static void
euler_cons(
  const struct gkyl_gr_stationary_inp *inp, const double *xn, const double *prim, double *cons
)
{
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point_dirs(&inp->chart_ctx, 0.0, xn, &mp);
  double inv[3][3], vel[3];
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  double lorentz = gkyl_gr_metric_point_eulerian_vel(&mp, &prim[1], vel);
  double rho = prim[0], pres = prim[4];
  double rhw2 = (rho + inp->gas_gamma / (inp->gas_gamma - 1.0) * pres) * lorentz * lorentz;
  cons[0] = sqrt_det * rho * lorentz;
  for (int i = 0; i < 3; ++i) {
    cons[1 + i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      cons[1 + i] += sqrt_det * rhw2 * mp.metric[i][j] * vel[j];
    }
  }
  cons[4] = sqrt_det * (rhw2 - pres - rho * lorentz);
}

// Conserved state sqrt(gamma) [E, S_i] of the GR Euler equations of an ultra-relativistic gas
// from [e, U^i] at a point of the chart of a state.
static void
ultra_rel_cons(
  const struct gkyl_gr_stationary_inp *inp, const double *xn, const double *prim, double *cons
)
{
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point_dirs(&inp->chart_ctx, 0.0, xn, &mp);
  double inv[3][3], vel[3];
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  double lorentz = gkyl_gr_metric_point_eulerian_vel(&mp, &prim[1], vel);
  double pres = (inp->gas_gamma - 1.0) * prim[0];
  double ew2 = (prim[0] + pres) * lorentz * lorentz;
  cons[0] = sqrt_det * (ew2 - pres);
  for (int i = 0; i < 3; ++i) {
    cons[1 + i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      cons[1 + i] += sqrt_det * ew2 * mp.metric[i][j] * vel[j];
    }
  }
}

// Largest difference of the conserved state of a fluid state from reference rows
// [coordinates (ndim), values (num_fluid)], relative to the largest value of each row.
static double
cons_diff(const struct gkyl_gr_stationary_inp *inp, int num_rows, const double *rows)
{
  struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(inp);
  int ndim = inp->chart_ctx.ndim, num = gkyl_gr_stationary_num_fluid(stationary);
  double worst = 0.0;
  for (int n = 0; n < num_rows; ++n) {
    const double *row = &rows[n * (ndim + num)];
    double prim[5], cons[5];
    gkyl_gr_stationary_eval_fluid(0.0, row, prim, stationary);
    if (num == 5) {
      euler_cons(inp, row, prim, cons);
    } else {
      ultra_rel_cons(inp, row, prim, cons);
    }
    double scale = 0.0;
    for (int k = 0; k < num; ++k) {
      scale = fmax(scale, fabs(row[ndim + k]));
    }
    for (int k = 0; k < num; ++k) {
      worst = fmax(worst, fabs(cons[k] - row[ndim + k]) / scale);
    }
  }
  gkyl_gr_stationary_release(stationary);
  return worst;
}

// Fluid of a state at the Boyer-Lindquist (r, theta) in the three coordinate systems of a hole
// set: prim[c] holds [density or energy density, U^r, U^theta, U^phi, pressure], with U^r taken
// to the Boyer-Lindquist radius. inp gives the parameters; its reference point is the
// Boyer-Lindquist radius ref_rad on the equator.
static void
hole_set_fluid(
  const struct hole_set *set, const struct gkyl_gr_stationary_inp *inp, int ndim, double ref_rad,
  double rad, double theta, double prim[3][5]
)
{
  for (int c = 0; c < 3; ++c) {
    struct gkyl_gr_stationary_inp inp_c = *inp;
    inp_c.chart_ctx = (struct gkyl_chart_metric_ctx){
      .chart = set->chart[c],
      .chart_param = set->chart_param[c],
      .ndim = ndim,
      .spacetime = set->spacetime[c],
    };
    double drad;
    inp_c.ref_point[0] = hole_set_rad(set, c, ref_rad, &drad);
    inp_c.ref_point[1] = 0.5 * M_PI;
    struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(&inp_c);
    double xn[3] = {hole_set_rad(set, c, rad, &drad), theta, 0.3};
    prim[c][4] = 0.0;
    gkyl_gr_stationary_eval_fluid(0.0, xn, prim[c], stationary);
    prim[c][1] *= drad;
    gkyl_gr_stationary_release(stationary);
  }
}

// Largest difference of the fluids of hole_set_fluid in the Boyer-Lindquist and quasi-isotropic
// systems from that in Kerr-Schild coordinates, relative to the density and the pressure and,
// for U^r and U^theta, absolute; num_vel components of the velocity are compared.
static double
hole_set_fluid_diff(double prim[3][5], int num_vel)
{
  double worst = 0.0;
  for (int c = 1; c < 3; ++c) {
    worst = fmax(worst, fabs(prim[c][0] / prim[0][0] - 1.0));
    worst = fmax(worst, fabs(prim[c][4] - prim[0][4]) / fmax(prim[0][4], 1.0e-300));
    for (int i = 0; i < num_vel; ++i) {
      worst = fmax(worst, fabs(prim[c][1 + i] - prim[0][1 + i]));
    }
  }
  return worst;
}

// Hydrostatic gas: the inputs of the Kerr-Schild slab, the same gas in the three coordinate
// systems of a hole with and without spin at the same (r, theta), and the Cartesian chart
// against the spherical one.
static void
test_hydrostatic(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);

  // Input rt_dg_gr_euler_coord_ks_atmosphere_1x.
  double rows_ideal[3][6] = {
    {3.5, 7.2772508175347168, 10.848285011549029, 0.0, 0.0, 6.1762622757577965},
    {6.0, 2.1989525417899203, 1.2292518406845518, 0.0, 0.0, 0.6884801488249388},
    {9.5, 1.1820129687308454, 0.35240817978246708, 0.0, 0.0, 0.22002759444221803}
  };
  struct gkyl_gr_stationary_inp inp =
    chart_inp(GKYL_GR_STATIONARY_HYDROSTATIC, GKYL_CHART_CART, 0.0, 1, spacetime);
  inp.eos = GKYL_GR_STATIONARY_EOS_IDEAL;
  inp.gas_gamma = 5.0 / 3.0;
  inp.ref_point[0] = 10.0;
  inp.ref_dens = 1.0;
  inp.ref_pres = 0.1;
  double diff = cons_diff(&inp, 3, rows_ideal[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("ideal gas against rt_dg_gr_euler_coord_ks_atmosphere_1x: %g", diff);

  // Input rt_dg_gr_ultra_rel_euler_coord_ks_atmosphere_1x.
  double rows_ultra_rel[3][5] = {
    {3.5, 7.191728388607431, 6.1945679012345654, 0.0, 0.0},
    {6.0, 1.9398969044771412, 0.9599999999999993, 0.0, 0.0},
    {9.5, 1.1996349720800825, 0.36510024691358017, 0.0, 0.0}
  };
  inp.eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL;
  inp.gas_gamma = 4.0 / 3.0;
  diff = cons_diff(&inp, 3, rows_ultra_rel[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG(
    "ultra-relativistic gas against rt_dg_gr_ultra_rel_euler_coord_ks_atmosphere_1x: %g", diff
  );

  // The Cartesian chart against the spherical one at the same point.
  inp = chart_inp(GKYL_GR_STATIONARY_HYDROSTATIC, GKYL_CHART_CART, 0.0, 3, spacetime);
  inp.eos = GKYL_GR_STATIONARY_EOS_IDEAL;
  inp.gas_gamma = 5.0 / 3.0;
  inp.ref_point[0] = 10.0;
  inp.ref_dens = 1.0;
  inp.ref_pres = 0.1;
  struct gkyl_gr_stationary_inp inp_sph = inp;
  inp_sph.chart_ctx.chart = GKYL_CHART_SPH;
  inp_sph.ref_point[1] = 0.5 * M_PI;
  struct gkyl_gr_stationary *cart = gkyl_gr_stationary_new(&inp);
  struct gkyl_gr_stationary *sph = gkyl_gr_stationary_new(&inp_sph);
  double x_sph[3] = {4.3, 0.8, 2.1}, x_cart[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  double prim_cart[5], prim_sph[5];
  gkyl_chart_to_cart(GKYL_CHART_SPH, 0.0, x_sph, x_cart, jac, jac_inv, hess);
  gkyl_gr_stationary_eval_fluid(0.0, x_cart, prim_cart, cart);
  gkyl_gr_stationary_eval_fluid(0.0, x_sph, prim_sph, sph);
  TEST_CHECK(fabs(prim_cart[0] / prim_sph[0] - 1.0) < 1.0e-14);
  TEST_CHECK(fabs(prim_cart[4] / prim_sph[4] - 1.0) < 1.0e-14);
  TEST_MSG("Cartesian against spherical: %g", prim_cart[0] / prim_sph[0] - 1.0);
  gkyl_gr_stationary_release(cart);
  gkyl_gr_stationary_release(sph);
  gkyl_gr_spacetime_release(spacetime);

  // The three equations of state in the three coordinate systems of a hole.
  double spins[2] = {0.0, 0.9}, gammas[3] = {5.0 / 3.0, 4.0 / 3.0, 0.0};
  for (int s = 0; s < 2; ++s) {
    struct hole_set set = hole_set_new(1.0, spins[s]);
    for (int e = 0; e < 3; ++e) {
      struct gkyl_gr_stationary_inp inp_eos = {
        .id = GKYL_GR_STATIONARY_HYDROSTATIC,
        .eos = e,
        .gas_gamma = gammas[e],
        .mass = 1.0,
        .ref_dens = 1.0,
        .ref_pres = 0.1,
      };
      double worst = 0.0;
      for (int n = 0; n < 40; ++n) {
        double rad = 3.0 + 7.0 * fmod(n * 0.6180339887, 1.0);
        double theta = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
        double prim[3][5];
        hole_set_fluid(&set, &inp_eos, 2, 10.0, rad, theta, prim);
        worst = fmax(worst, hole_set_fluid_diff(prim, 3));
      }
      TEST_CHECK(worst < 1.0e-13);
      TEST_MSG("spin %g, equation of state %d, across coordinate systems: %g", spins[s], e, worst);
    }
    hole_set_release(&set);
  }
}

// Tolman gas around a hole without spin: T sqrt(-g_tt) uniform, the same gas in the three
// coordinate systems, and the density as the integral of the distribution over the momenta of a
// static observer, 4 pi int p^2 dp F(sqrt(-g_tt) sqrt(m^2 + p^2)).
static void
test_tolman(void)
{
  struct hole_set set = hole_set_new(1.0, 0.0);
  double mass = 0.7;
  struct gkyl_gr_stationary_inp inp = {
    .id = GKYL_GR_STATIONARY_TOLMAN,
    .eos = GKYL_GR_STATIONARY_EOS_SYNGE,
    .mass = mass,
    .ref_dens = 1.3,
    .ref_pres = 0.26,
  };
  double worst = 0.0, worst_temp = 0.0, worst_dens = 0.0;
  for (int n = 0; n < 20; ++n) {
    double rad = 2.5 + 9.0 * fmod(n * 0.6180339887, 1.0);
    double prim[3][5];
    hole_set_fluid(&set, &inp, 1, 8.0, rad, 0.5 * M_PI, prim);
    worst = fmax(worst, hole_set_fluid_diff(prim, 3));

    // Boyer-Lindquist coordinates: the static observers are the normal ones.
    struct gkyl_gr_stationary_inp inp_bl = inp;
    inp_bl.chart_ctx = (struct gkyl_chart_metric_ctx){
      .chart = GKYL_CHART_SPH,
      .ndim = 1,
      .spacetime = set.spacetime[1],
    };
    inp_bl.ref_point[0] = 8.0;
    struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(&inp_bl);
    double lte[5], lapse = sqrt(1.0 - 2.0 / rad), lapse_ref = sqrt(1.0 - 2.0 / 8.0);
    gkyl_gr_stationary_eval_lte(0.0, &rad, lte, stationary);
    double temp_ref = mass * inp.ref_pres / inp.ref_dens;
    worst_temp = fmax(worst_temp, fabs(lte[4] * lapse / (temp_ref * lapse_ref) - 1.0));

    // p = m sinh(s): the trapezoidal rule converges geometrically.
    double step = 0.02, dens = 0.0;
    for (int k = 1; k < 2000; ++k) {
      double mom = mass * sinh(k * step), energy = mass * cosh(k * step);
      dens += step * 4.0 * M_PI * mom * mom * energy *
              gkyl_gr_stationary_distf(stationary, lapse * energy, 0.0);
    }
    worst_dens = fmax(worst_dens, fabs(dens / lte[0] - 1.0));
    gkyl_gr_stationary_release(stationary);
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("across coordinate systems: %g", worst);
  TEST_CHECK(worst_temp < 1.0e-14);
  TEST_MSG("T sqrt(-g_tt) against its reference value: %g", worst_temp);
  TEST_CHECK(worst_dens < 1.0e-13);
  TEST_MSG("density against the integral of the distribution: %g", worst_dens);
  hole_set_release(&set);
}

// Slab inflow: the inputs of the Kerr-Schild slab through the horizon, and the same flow on the
// Boyer-Lindquist slab outside it.
static void
test_slab_inflow(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *spacetime_bl =
    gkyl_gr_boyer_lindquist_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);

  // Input rt_dg_gr_euler_coord_ks_inflow_1x.
  double rows_ideal[4][6] = {
    {1.2, 0.52745107091268639, -0.34618234048680285, 0.0, 0.0, 0.057547926362421759},
    {2.0, 0.58718760745024079, -0.34435147152595458, 0.0, 0.0, 0.070123178553193194},
    {5.0, 0.77101191877463626, -0.34342944919860563, 0.0, 0.0, 0.092079521302367004},
    {9.0, 1.0308597741427366, -0.33145580120009249, 0.0, 0.0, 0.11215012737693474}
  };
  struct gkyl_gr_stationary_inp inp =
    chart_inp(GKYL_GR_STATIONARY_SLAB_INFLOW, GKYL_CHART_CART, 0.0, 1, spacetime);
  inp.eos = GKYL_GR_STATIONARY_EOS_IDEAL;
  inp.gas_gamma = 5.0 / 3.0;
  inp.ref_point[0] = 10.0;
  inp.ref_dens = 1.0;
  inp.ref_pres = 0.05;
  inp.ref_vel = -0.4;
  double diff = cons_diff(&inp, 4, rows_ideal[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("ideal gas against rt_dg_gr_euler_coord_ks_inflow_1x: %g", diff);

  // Boyer-Lindquist slab: the same rho, p and U^x at the same x outside the horizon.
  struct gkyl_gr_stationary_inp inp_bl = inp;
  inp_bl.chart_ctx.spacetime = spacetime_bl;
  struct gkyl_gr_stationary *ks = gkyl_gr_stationary_new(&inp);
  struct gkyl_gr_stationary *bl = gkyl_gr_stationary_new(&inp_bl);
  double worst = 0.0;
  for (int n = 0; n < 20; ++n) {
    double x = 2.2 + 7.8 * fmod(n * 0.6180339887, 1.0), prim_ks[5], prim_bl[5];
    gkyl_gr_stationary_eval_fluid(0.0, &x, prim_ks, ks);
    gkyl_gr_stationary_eval_fluid(0.0, &x, prim_bl, bl);
    for (int k = 0; k < 5; ++k) {
      worst = fmax(worst, fabs(prim_bl[k] - prim_ks[k]));
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("Boyer-Lindquist slab against the Kerr-Schild one: %g", worst);
  gkyl_gr_stationary_release(ks);
  gkyl_gr_stationary_release(bl);

  // Input rt_dg_gr_ultra_rel_euler_coord_ks_inflow_1x.
  double rows_ultra_rel[4][5] = {
    {1.2, 1.0225449656368406, -1.2097723051046885, 0.0, 0.0},
    {2.0, 1.1631082077591395, -1.2114128943758571, 0.0, 0.0},
    {5.0, 1.4253823986063914, -1.2172130366957199, 0.0, 0.0},
    {9.0, 1.6349250072499169, -1.216172741203859, 0.0, 0.0}
  };
  inp.eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL;
  inp.gas_gamma = 4.0 / 3.0;
  inp.ref_vel = -0.8;
  diff = cons_diff(&inp, 4, rows_ultra_rel[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("ultra-relativistic gas against rt_dg_gr_ultra_rel_euler_coord_ks_inflow_1x: %g", diff);

  gkyl_gr_spacetime_release(spacetime);
  gkyl_gr_spacetime_release(spacetime_bl);
}

// Michel flow: the inputs in the spherical chart of Kerr-Schild coordinates, the table of the
// kinetic input for the Juttner gas, the three coordinate systems, the Cartesian chart, and the
// two constants of the flow.
static void
test_michel(void)
{
  struct hole_set set = hole_set_new(1.0, 0.0);

  // Input rt_dg_gr_euler_coord_ks_sph_michel_1x.
  double rows_ideal[4][6] = {
    {1.2, 98.224838581816158, -12.199130951258429, 0.0, 0.0, 30.167293717496808},
    {2.0, 118.05978257208176, -15.776548286276183, 0.0, 0.0, 23.08701265087436},
    {5.0, 181.36540288903694, -21.685455463688371, 0.0, 0.0, 16.212643287398599},
    {9.0, 252.83368216551668, -25.397831497399963, 0.0, 0.0, 13.765458994606167}
  };
  struct gkyl_gr_stationary_inp inp =
    chart_inp(GKYL_GR_STATIONARY_MICHEL, GKYL_CHART_SPH, 0.0, 1, set.spacetime[0]);
  inp.eos = GKYL_GR_STATIONARY_EOS_IDEAL;
  inp.gas_gamma = 5.0 / 3.0;
  inp.ref_dens = 1.0;
  inp.sonic_radius = 20.0;
  double diff = cons_diff(&inp, 4, rows_ideal[0]);
  TEST_CHECK(diff < 1.0e-13);
  TEST_MSG("ideal gas against rt_dg_gr_euler_coord_ks_sph_michel_1x: %g", diff);

  // Input rt_dg_gr_ultra_rel_euler_coord_ks_sph_michel_1x; its sonic radius is 3 M, the last row,
  // where
  // the two branches meet in a double root that bisection finds to the square root of round-off.
  double rows_ultra_rel[5][5] = {
    {1.2, 8.7391613311248797, 1.9319295166960326, 0.0, 0.0},
    {2.5, 10.765093177500956, 2.6713264894312791, 0.0, 0.0},
    {6.0, 22.134169247614761, 4.8179240822295748, 0.0, 0.0},
    {9.5, 39.940547178589526, 7.066005903559998, 0.0, 0.0},
    {3.0, 11.952631270767592, 2.9666790032091965, 0.0, 0.0}
  };
  struct gkyl_gr_stationary_inp inp_ultra_rel = inp;
  inp_ultra_rel.eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL;
  inp_ultra_rel.gas_gamma = 4.0 / 3.0;
  diff = cons_diff(&inp_ultra_rel, 4, rows_ultra_rel[0]);
  TEST_CHECK(diff < 1.0e-13);
  TEST_MSG(
    "ultra-relativistic gas against rt_dg_gr_ultra_rel_euler_coord_ks_sph_michel_1x: %g", diff
  );
  diff = cons_diff(&inp_ultra_rel, 1, rows_ultra_rel[4]);
  TEST_CHECK(diff < 1.0e-6);
  TEST_MSG("the same at the sonic radius: %g", diff);

  // Rows [r, n, T, W v^r] of an independent table of Michel's flow (7 digits): Juttner gas, sonic
  // radius 8 M with unit density there; v^r is the component along the unit radial vector,
  // sqrt(gamma_rr) times the coordinate one.
  double rows_synge[5][4] = {
    {1.8, 6.164246e+00, 1.512292e-01, -5.141481e-02},
    {5.0, 1.716494e+00, 7.566677e-02, -4.083238e-02},
    {8.0, 1.000000e+00, 5.527834e-02, -2.940047e-02},
    {12.0, 6.477272e-01, 4.261795e-02, -1.858890e-02},
    {15.0, 5.177441e-01, 3.717951e-02, -1.287373e-02}
  };
  struct gkyl_gr_stationary_inp inp_synge = inp;
  inp_synge.eos = GKYL_GR_STATIONARY_EOS_SYNGE;
  inp_synge.sonic_radius = 8.0;
  struct gkyl_gr_stationary *synge = gkyl_gr_stationary_new(&inp_synge);
  double worst = 0.0;
  for (int n = 0; n < 5; ++n) {
    double lte[5], vel[3];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_stationary_eval_lte(0.0, rows_synge[n], lte, synge);
    gkyl_chart_metric_point_dirs(&inp_synge.chart_ctx, 0.0, rows_synge[n], &mp);
    double lorentz = gkyl_gr_metric_point_eulerian_vel(&mp, &lte[1], vel);
    worst = fmax(worst, fabs(lte[0] / rows_synge[n][1] - 1.0));
    worst = fmax(worst, fabs(lte[4] / rows_synge[n][2] - 1.0));
    worst = fmax(worst, fabs(lorentz * vel[0] * sqrt(mp.metric[0][0]) / rows_synge[n][3] - 1.0));
  }
  TEST_CHECK(worst < 1.0e-6);
  TEST_MSG("Juttner gas against the table of Michel's flow: %g", worst);
  gkyl_gr_stationary_release(synge);

  // The three equations of state in the three coordinate systems, on both branches.
  struct gkyl_gr_stationary_inp inps[3] = {inp, inp_ultra_rel, inp_synge};
  for (int e = 0; e < 3; ++e) {
    worst = 0.0;
    for (int n = 0; n < 40; ++n) {
      double rad = 2.3 + 20.0 * fmod(n * 0.6180339887, 1.0);
      double prim[3][5];
      hole_set_fluid(&set, &inps[e], 1, 10.0, rad, 0.5 * M_PI, prim);
      worst = fmax(worst, hole_set_fluid_diff(prim, 3));
    }
    TEST_CHECK(worst < 1.0e-10);
    TEST_MSG("equation of state %d, across coordinate systems: %g", e, worst);
  }

  // The constants of the flow, r^2 rho U^r and h u_t, through the horizon and the sonic radius,
  // with u_t = g_tt U^t + beta_i U^i.
  struct gkyl_gr_stationary *ideal = gkyl_gr_stationary_new(&inp);
  double mdot = 20.0 * 20.0 * sqrt(1.0 / 40.0), worst_mdot = 0.0, worst_bern = 0.0, bern = 0.0;
  for (int n = 0; n < 60; ++n) {
    double rad = 1.1 + 0.6 * n, prim[5];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_stationary_eval_fluid(0.0, &rad, prim, ideal);
    gkyl_chart_metric_point_dirs(&inp.chart_ctx, 0.0, &rad, &mp);
    double ut = gkyl_gr_metric_point_four_vel_time(&mp, &prim[1]);
    double ut_cov = gkyl_gr_metric_point_gtt(&mp) * ut + mp.metric[0][0] * mp.shift[0] * prim[1];
    double enth = 1.0 + 2.5 * prim[4] / prim[0];
    bern = n == 0 ? enth * ut_cov : bern;
    worst_mdot = fmax(worst_mdot, fabs(rad * rad * prim[0] * prim[1] / mdot + 1.0));
    worst_bern = fmax(worst_bern, fabs(enth * ut_cov / bern - 1.0));
  }
  TEST_CHECK(worst_mdot < 1.0e-13);
  TEST_MSG("r^2 rho U^r against -Mdot: %g", worst_mdot);
  TEST_CHECK(worst_bern < 1.0e-13);
  TEST_MSG("h u_t against its value at the first radius: %g", worst_bern);

  // The Cartesian chart against the spherical one: the same scalars, U^i = (d X^i / d r) U^r.
  struct gkyl_gr_stationary_inp inp_cart = inp;
  inp_cart.chart_ctx.chart = GKYL_CHART_CART;
  inp_cart.chart_ctx.ndim = 3;
  struct gkyl_gr_stationary *cart = gkyl_gr_stationary_new(&inp_cart);
  double x_sph[3] = {1.7, 0.8, 2.1}, x_cart[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  double prim_cart[5], prim_sph[5];
  inp.chart_ctx.ndim = 3;
  struct gkyl_gr_stationary *sph = gkyl_gr_stationary_new(&inp);
  gkyl_chart_to_cart(GKYL_CHART_SPH, 0.0, x_sph, x_cart, jac, jac_inv, hess);
  gkyl_gr_stationary_eval_fluid(0.0, x_cart, prim_cart, cart);
  gkyl_gr_stationary_eval_fluid(0.0, x_sph, prim_sph, sph);
  worst = fmax(fabs(prim_cart[0] / prim_sph[0] - 1.0), fabs(prim_cart[4] / prim_sph[4] - 1.0));
  for (int i = 0; i < 3; ++i) {
    worst = fmax(worst, fabs(prim_cart[1 + i] - jac[i][0] * prim_sph[1]));
  }
  TEST_CHECK(worst < 1.0e-13 && fabs(prim_sph[2]) < 1.0e-15 && fabs(prim_sph[3]) < 1.0e-15);
  TEST_MSG("Cartesian against spherical inside the horizon: %g", worst);
  gkyl_gr_stationary_release(ideal);
  gkyl_gr_stationary_release(cart);
  gkyl_gr_stationary_release(sph);

  // On a hole with spin, with the relaxation option: the same gas in the three coordinate
  // systems.
  struct hole_set set_kerr = hole_set_new(1.0, 0.7);
  struct gkyl_gr_stationary_inp inp_relax = inp;
  inp_relax.michel_relax_spin = true;
  worst = 0.0;
  for (int n = 0; n < 40; ++n) {
    double rad = 2.3 + 8.0 * fmod(n * 0.6180339887, 1.0);
    double theta = 0.3 + 2.5 * fmod(n * 0.3819660113, 1.0);
    double prim[3][5];
    hole_set_fluid(&set_kerr, &inp_relax, 3, 10.0, rad, theta, prim);
    worst = fmax(worst, hole_set_fluid_diff(prim, 2));
  }
  TEST_CHECK(worst < 1.0e-10);
  TEST_MSG("relaxation option, across coordinate systems: %g", worst);

  // In Kerr-Schild coordinates, through the horizon: no angular momentum, no polar velocity, and
  // the energy h u_t of Michel's flow at the same radius.
  struct gkyl_gr_stationary_inp inp_kerr = inp_relax, inp_sph = inp;
  inp_kerr.chart_ctx = (struct gkyl_chart_metric_ctx){
    .chart = GKYL_CHART_SPHEROIDAL,
    .chart_param = 0.7,
    .ndim = 3,
    .spacetime = set_kerr.spacetime[0],
  };
  inp_sph.chart_ctx.ndim = 3;
  struct gkyl_gr_stationary *relax = gkyl_gr_stationary_new(&inp_kerr);
  struct gkyl_gr_stationary *michel = gkyl_gr_stationary_new(&inp_sph);
  double worst_ang = 0.0, worst_energy = 0.0;
  for (int n = 0; n < 40; ++n) {
    double xn[3] = {
      1.2 + 9.0 * fmod(n * 0.6180339887, 1.0), 0.3 + 2.5 * fmod(n * 0.3819660113, 1.0), 0.4
    };
    double enth_ut[2];
    for (int c = 0; c < 2; ++c) {
      const struct gkyl_gr_stationary_inp *inp_c = c == 0 ? &inp_kerr : &inp_sph;
      double prim[5], ucov[3], u_time = 0.0;
      struct gkyl_gr_metric_point mp;
      gkyl_gr_stationary_eval_fluid(0.0, xn, prim, c == 0 ? relax : michel);
      gkyl_chart_metric_point_dirs(&inp_c->chart_ctx, 0.0, xn, &mp);
      double ut_con = gkyl_gr_metric_point_four_vel_time(&mp, &prim[1]);
      for (int i = 0; i < 3; ++i) {
        ucov[i] = 0.0;
        for (int k = 0; k < 3; ++k) {
          ucov[i] += mp.metric[i][k] * (prim[1 + k] + mp.shift[k] * ut_con);
        }
        u_time += mp.shift[i] * ucov[i];
      }
      u_time -= mp.lapse * mp.lapse * ut_con;
      enth_ut[c] = (1.0 + inp.gas_gamma / (inp.gas_gamma - 1.0) * prim[4] / prim[0]) * u_time;
      if (c == 0) {
        worst_ang = fmax(worst_ang, fmax(fabs(ucov[1]), fabs(ucov[2])));
      }
    }
    worst_energy = fmax(worst_energy, fabs(enth_ut[0] / enth_ut[1] - 1.0));
  }
  TEST_CHECK(worst_ang < 1.0e-12 && worst_energy < 1.0e-12);
  TEST_MSG("relaxation option: u_theta, u_phi %g, h u_t %g", worst_ang, worst_energy);
  gkyl_gr_stationary_release(relax);

  // Without spin the relaxation option gives Michel's flow.
  inp_sph.michel_relax_spin = true;
  relax = gkyl_gr_stationary_new(&inp_sph);
  worst = 0.0;
  for (int n = 0; n < 40; ++n) {
    double xn[3] = {1.2 + 20.0 * fmod(n * 0.6180339887, 1.0), 1.1, 0.4}, prim[2][5];
    gkyl_gr_stationary_eval_fluid(0.0, xn, prim[0], relax);
    gkyl_gr_stationary_eval_fluid(0.0, xn, prim[1], michel);
    for (int k = 0; k < 5; ++k) {
      worst = fmax(worst, fabs(prim[0][k] - prim[1][k]) / fmax(fabs(prim[1][k]), 1.0));
    }
  }
  TEST_CHECK(worst < 1.0e-12);
  TEST_MSG("relaxation option without spin against Michel: %g", worst);
  gkyl_gr_stationary_release(relax);
  gkyl_gr_stationary_release(michel);
  hole_set_release(&set_kerr);
  hole_set_release(&set);
}

// Petrich, Shapiro and Teukolsky: the input in the spheroidal chart of Kerr-Schild coordinates
// through the horizon, and the three coordinate systems outside it.
static void
test_petrich_shapiro_teukolsky(void)
{
  struct hole_set set = hole_set_new(1.0, 0.9);

  // Input rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_2x.
  double rows[4][6] = {
    {1.2, 0.69999999999999996, 42.889133361674979, 48.07066201320923, 0.0, 0.0},
    {1.5, 1.3, 49.522936637922179, 48.261703147701496, 0.0, 0.0},
    {4.0, 2.5, 28.134743374843229, 20.328227942187301, 0.0, 0.0},
    {9.0, 1.5700000000000001, 123.25624338481022, 48.965764173206608, 0.0, 0.0}
  };
  struct gkyl_gr_stationary_inp inp = chart_inp(
    GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY, GKYL_CHART_SPHEROIDAL, 0.9, 2, set.spacetime[0]
  );
  inp.eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL;
  inp.gas_gamma = 2.0;
  inp.energy_inf = 1.0;
  double diff = cons_diff(&inp, 4, rows[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("against rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_2x: %g", diff);

  double worst = 0.0;
  for (int n = 0; n < 40; ++n) {
    double rad = 1.7 + 8.0 * fmod(n * 0.6180339887, 1.0);
    double theta = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
    double prim[3][5];
    hole_set_fluid(&set, &inp, 2, 10.0, rad, theta, prim);
    // U^phi differs between Kerr-Schild and the other two: U^r and U^theta are compared.
    worst = fmax(worst, hole_set_fluid_diff(prim, 2));
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("across coordinate systems: %g", worst);
  hole_set_release(&set);
}

// D_i D^i - B_i B^i and D_i B^i of a field [D^i, B^i] at a point of the chart of a state.
static void
field_invariants(
  const struct gkyl_gr_stationary_inp *inp, const double *xn, const double *field, double *inv
)
{
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point_dirs(&inp->chart_ctx, 0.0, xn, &mp);
  inv[0] = 0.0;
  inv[1] = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      inv[0] += mp.metric[i][j] * (field[i] * field[j] - field[3 + i] * field[3 + j]);
      inv[1] += mp.metric[i][j] * field[i] * field[3 + j];
    }
  }
}

// Wald field: the inputs in the spheroidal chart of Kerr-Schild coordinates, the invariants
// F_mu nu F^mu nu and F_mu nu *F^mu nu in the three coordinate systems, and the divergence of B.
static void
test_wald(void)
{
  // Input rt_dg_gr_maxwell_coord_ks_wald_kerr_2x: rows [r, theta, D^r, D^theta, D^phi, B^r,
  // B^theta,
  // B^phi].
  double rows_kerr[3][8] = {
    {1.0, 0.59999999999999998, -0.030539764771777455, 0.21325847127672534, 0.41987197980904412,
     0.015297192211464195, -0.28610102289862849, 0.34880398520413752},
    {2.5, 1.2, 0.053789674401033279, 0.004746208653141004, 0.2125356275824653, 0.29247009549069808,
     -0.29075204657409376, 0.067127622526504366},
    {4.5, 2.3999999999999999, -0.023293903392052458, -0.00055533510127662132, 0.07604513418551713,
     -0.61501867454445613, -0.12412491034513401, -0.039622646040774867}
  };
  // Input rt_dg_gr_maxwell_coord_ks_wald_2x.
  double rows_static[2][8] = {
    {2.5, 0.59999999999999998, 0.0, 0.0, 0.23851391759997759, 0.61516884639654323,
     -0.16834386046598873, 0.0},
    {4.5, 2.3999999999999999, 0.0, 0.0, 0.0821778068481821, -0.61354865805896941,
     -0.12489318626488027, 0.0}
  };
  double spins[2] = {0.95, 0.0};
  const double *rows[2] = {rows_kerr[0], rows_static[0]};
  int num_rows[2] = {3, 2};
  for (int s = 0; s < 2; ++s) {
    struct hole_set set = hole_set_new(1.0, spins[s]);
    struct gkyl_gr_stationary *stationary[3];
    struct gkyl_gr_stationary_inp inp[3];
    for (int c = 0; c < 3; ++c) {
      inp[c] =
        chart_inp(GKYL_GR_STATIONARY_WALD, set.chart[c], set.chart_param[c], 2, set.spacetime[c]);
      inp[c].field_inf = 1.0;
      stationary[c] = gkyl_gr_stationary_new(&inp[c]);
    }

    double worst = 0.0;
    for (int n = 0; n < num_rows[s]; ++n) {
      double field[6];
      gkyl_gr_stationary_eval_field(0.0, &rows[s][8 * n], field, stationary[0]);
      for (int k = 0; k < 6; ++k) {
        worst = fmax(worst, fabs(field[k] - rows[s][8 * n + 2 + k]));
      }
    }
    TEST_CHECK(worst < 1.0e-14);
    TEST_MSG("spin %g, against the input: %g", spins[s], worst);

    double worst_inv = 0.0, worst_div = 0.0;
    for (int n = 0; n < 40; ++n) {
      double rad =
        1.1 * (1.0 + sqrt(1.0 - spins[s] * spins[s])) + 6.0 * fmod(n * 0.6180339887, 1.0);
      double theta = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
      double inv[3][2];
      for (int c = 0; c < 3; ++c) {
        double drad, field[6];
        double xn[2] = {hole_set_rad(&set, c, rad, &drad), theta};
        gkyl_gr_stationary_eval_field(0.0, xn, field, stationary[c]);
        field_invariants(&inp[c], xn, field, inv[c]);

        // d_i (sqrt(gamma) B^i) by central differences along r and theta (phi is a symmetry).
        double div = 0.0, step = 1.0e-4;
        for (int d = 0; d < 2; ++d) {
          for (int sgn = -1; sgn <= 1; sgn += 2) {
            double xs[2] = {xn[0], xn[1]}, fs[6], met_inv[3][3];
            xs[d] += sgn * step;
            struct gkyl_gr_metric_point mp;
            gkyl_gr_stationary_eval_field(0.0, xs, fs, stationary[c]);
            gkyl_chart_metric_point_dirs(&inp[c].chart_ctx, 0.0, xs, &mp);
            div += sgn * sqrt(gkyl_gr_metric_point_inv(&mp, met_inv)) * fs[3 + d] / (2.0 * step);
          }
        }
        struct gkyl_gr_metric_point mp;
        double met_inv[3][3];
        gkyl_chart_metric_point_dirs(&inp[c].chart_ctx, 0.0, xn, &mp);
        worst_div = fmax(worst_div, fabs(div) / sqrt(gkyl_gr_metric_point_inv(&mp, met_inv)));
      }
      for (int c = 1; c < 3; ++c) {
        worst_inv = fmax(worst_inv, fabs(inv[c][0] - inv[0][0]));
        worst_inv = fmax(worst_inv, fabs(inv[c][1] - inv[0][1]));
      }
    }
    TEST_CHECK(worst_inv < 1.0e-13);
    TEST_MSG("spin %g, invariants across coordinate systems: %g", spins[s], worst_inv);
    TEST_CHECK(worst_div < 1.0e-7);
    TEST_MSG("spin %g, divergence of B: %g", spins[s], worst_div);

    for (int c = 0; c < 3; ++c) {
      gkyl_gr_stationary_release(stationary[c]);
    }
    hole_set_release(&set);
  }
}

// Ring orbits: the distribution of the input for a hole without spin, the circular orbits of a
// hole with spin in both senses, and the generator of the rotations.
static void
test_ring_orbits(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_gr_stationary_inp inp =
    chart_inp(GKYL_GR_STATIONARY_RING_ORBITS, GKYL_CHART_SPHEROIDAL, 0.0, 1, spacetime);
  inp.ring_dens = 1.0;
  inp.ring_radius = 10.0;
  inp.ring_temp = 1.0e-3;
  inp.ring_width = 0.1;
  struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(&inp);

  // Input rt_triad_gr_coord_ks_ring_orbits_1x2v: rows [r, p_r, p_phi, f], with the momenta in the
  // triad
  // and f = sqrt(h) F, sqrt(h) = r sqrt(1 + 2 M / r).
  double rows[4][4] = {
    {10.0, 0.10000000000000001, 0.35999999999999999, 0.0029541879010086896},
    {8.0, 0.29999999999999999, 0.45000000000000001, 1.5649819262754354},
    {13.0, 0.050000000000000003, 0.28000000000000003, 0.00041930390146848953},
    {6.0, 0.02, 0.5, 0.0}
  };
  double worst = 0.0;
  for (int n = 0; n < 4; ++n) {
    double rad = rows[n][0], mom_rad = rows[n][1], mom_phi = rows[n][2];
    double lapse = 1.0 / sqrt(1.0 + 2.0 / rad);
    double energy =
      lapse * (sqrt(1.0 + mom_rad * mom_rad + mom_phi * mom_phi) - (2.0 / rad) * mom_rad);
    double distf = gkyl_gr_stationary_distf(stationary, energy, rad * mom_phi);
    double ref = rows[n][3] / (rad * sqrt(1.0 + 2.0 / rad));
    worst = fmax(worst, fabs(distf - ref) / fmax(ref, 1.0e-300));
  }
  TEST_CHECK(worst < 1.0e-11);
  TEST_MSG("against rt_triad_gr_coord_ks_ring_orbits_1x2v: %g", worst);

  // In the spheroidal chart the generator of the rotations is d/dphi.
  double rot[3], xn = 7.0;
  gkyl_gr_stationary_eval_rot(0.0, &xn, rot, stationary);
  TEST_CHECK(fabs(rot[0]) < 1.0e-15 && fabs(rot[1]) < 1.0e-15 && fabs(rot[2] - 1.0) < 1.0e-15);
  gkyl_gr_stationary_release(stationary);
  gkyl_gr_spacetime_release(spacetime);

  // Hole with spin 0.9: on the circular orbit of radius r in either sense the first exponential
  // is 1, with the energy and angular momentum of Bardeen, Press and Teukolsky (1972); the
  // innermost stable orbits are at 2.3208830 M and 8.7173522 M.
  double mspin = 0.9, mass = 0.5;
  spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.2, -0.1, 0.4);
  inp = chart_inp(GKYL_GR_STATIONARY_RING_ORBITS, GKYL_CHART_CART, 0.0, 3, spacetime);
  inp.mass = mass;
  inp.ring_dens = 2.0;
  inp.ring_radius = 9.0;
  inp.ring_temp = 1.0e-3;
  inp.ring_width = 0.3;
  stationary = gkyl_gr_stationary_new(&inp);
  double root_c = sqrt(1.0 / 9.0) / 9.0;
  double ang_mom_c = 3.0 * (1.0 - 2.0 * mspin * root_c + mspin * mspin / 81.0) /
                     sqrt(1.0 - 3.0 / 9.0 + 2.0 * mspin * root_c);
  worst = 0.0;
  for (int n = 0; n < 40; ++n) {
    double sense = n % 2 == 0 ? 1.0 : -1.0, spin_orb = sense * mspin;
    double rad = (sense > 0.0 ? 2.4 : 8.8) + 10.0 * fmod(n * 0.6180339887, 1.0);
    double root = sqrt(1.0 / rad) / rad;
    double denom = sqrt(1.0 - 3.0 / rad + 2.0 * spin_orb * root);
    double energy = (1.0 - 2.0 / rad + spin_orb * root) / denom;
    double ang_mom =
      sense * sqrt(rad) * (1.0 - 2.0 * spin_orb * root + mspin * mspin / (rad * rad)) / denom;
    double dev = (ang_mom - ang_mom_c) / inp.ring_width;
    double distf = gkyl_gr_stationary_distf(stationary, mass * energy, mass * ang_mom);
    worst = fmax(worst, fabs(distf / (inp.ring_dens * exp(-0.5 * dev * dev)) - 1.0));
  }
  TEST_CHECK(worst < 1.0e-11);
  TEST_MSG("circular orbits of a hole with spin: %g", worst);

  // Inside the innermost stable orbits there is no ring: angular momenta just below theirs.
  double isco[2] = {2.3208830, 8.7173522};
  for (int k = 0; k < 2; ++k) {
    double sense = k == 0 ? 1.0 : -1.0, spin_orb = sense * mspin, rad = isco[k];
    double root = sqrt(1.0 / rad) / rad;
    double denom = sqrt(1.0 - 3.0 / rad + 2.0 * spin_orb * root);
    double ang_mom =
      sense * sqrt(rad) * (1.0 - 2.0 * spin_orb * root + mspin * mspin / (rad * rad)) / denom;
    TEST_CHECK(gkyl_gr_stationary_distf(stationary, mass, mass * ang_mom * (1.0 - 1.0e-6)) == 0.0);
    TEST_CHECK(gkyl_gr_stationary_distf(stationary, mass, mass * ang_mom * (1.0 + 1.0e-6)) > 0.0);
  }

  // In the Cartesian chart the generator of the rotations is (-(y - y_0), x - x_0, 0).
  double x_cart[3] = {3.0, 4.0, 5.0};
  gkyl_gr_stationary_eval_rot(0.0, x_cart, rot, stationary);
  TEST_CHECK(rot[0] == -(4.0 + 0.1) && rot[1] == 3.0 - 0.2 && rot[2] == 0.0);
  gkyl_gr_stationary_release(stationary);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"hydrostatic", test_hydrostatic},
  {"tolman", test_tolman},
  {"slab_inflow", test_slab_inflow},
  {"michel", test_michel},
  {"petrich_shapiro_teukolsky", test_petrich_shapiro_teukolsky},
  {"wald", test_wald},
  {"ring_orbits", test_ring_orbits},
  {NULL, NULL}
};
