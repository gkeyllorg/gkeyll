#include <acutest.h>
#include <math.h>

#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_stationary_cons.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_maxwell.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>

// Reference rows are the initial states that the regression inputs named with them typed in closed
// form in Kerr-Schild coordinates, printed with 17 digits (those inputs now take their states from
// gkyl_gr_stationary): the coordinates, then the conserved state.

// Largest difference of the conserved state of a stationary state from reference rows, relative
// to the largest value of each row.
static double
rows_diff(
  const struct gkyl_gr_stationary_inp *inp, const struct gkyl_wv_eqn *eqn, int num_rows,
  const double *rows
)
{
  struct gkyl_gr_stationary_cons *cons = gkyl_gr_stationary_cons_new(inp, eqn);
  int ndim = inp->chart_ctx.ndim, num = eqn->num_equations;
  double worst = 0.0;
  for (int n = 0; n < num_rows; ++n) {
    const double *row = &rows[n * (ndim + num)];
    double state[5], scale = 0.0;
    gkyl_gr_stationary_cons_eval(0.0, row, state, cons);
    for (int k = 0; k < num; ++k) {
      scale = fmax(scale, fabs(row[ndim + k]));
    }
    for (int k = 0; k < num; ++k) {
      worst = fmax(worst, fabs(state[k] - row[ndim + k]) / scale);
    }
  }
  gkyl_gr_stationary_cons_release(cons);
  return worst;
}

// Ideal gas: the hydrostatic gas, the slab inflow and the Michel flow of the inputs. The equation
// of state and adiabatic index given to the state are wrong on purpose: those of the equation
// object replace them.
static void
test_gr_euler(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){.gas_gamma = 5.0 / 3.0});

  // rt_dg_gr_euler_coord_ks_atmosphere_1x.
  double rows_hydrostatic[3][6] = {
    {3.5, 7.2772508175347168, 10.848285011549029, 0.0, 0.0, 6.1762622757577965},
    {6.0, 2.1989525417899203, 1.2292518406845518, 0.0, 0.0, 0.6884801488249388},
    {9.5, 1.1820129687308454, 0.35240817978246708, 0.0, 0.0, 0.22002759444221803}
  };
  struct gkyl_gr_stationary_inp inp = {
    .id = GKYL_GR_STATIONARY_HYDROSTATIC,
    .chart_ctx = {.chart = GKYL_CHART_CART, .ndim = 1, .spacetime = spacetime},
    .eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL,
    .gas_gamma = 1.1,
    .ref_point = {10.0},
    .ref_dens = 1.0,
    .ref_pres = 0.1,
  };
  double diff = rows_diff(&inp, eqn, 3, rows_hydrostatic[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("hydrostatic against rt_dg_gr_euler_coord_ks_atmosphere_1x: %g", diff);

  // rt_dg_gr_euler_coord_ks_inflow_1x.
  double rows_inflow[4][6] = {
    {1.2, 0.52745107091268639, -0.34618234048680285, 0.0, 0.0, 0.057547926362421759},
    {2.0, 0.58718760745024079, -0.34435147152595458, 0.0, 0.0, 0.070123178553193194},
    {5.0, 0.77101191877463626, -0.34342944919860563, 0.0, 0.0, 0.092079521302367004},
    {9.0, 1.0308597741427366, -0.33145580120009249, 0.0, 0.0, 0.11215012737693474}
  };
  inp.id = GKYL_GR_STATIONARY_SLAB_INFLOW;
  inp.ref_pres = 0.05;
  inp.ref_vel = -0.4;
  diff = rows_diff(&inp, eqn, 4, rows_inflow[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("slab inflow against rt_dg_gr_euler_coord_ks_inflow_1x: %g", diff);

  // rt_dg_gr_euler_coord_ks_sph_michel_1x.
  double rows_michel[4][6] = {
    {1.2, 98.224838581816158, -12.199130951258429, 0.0, 0.0, 30.167293717496808},
    {2.0, 118.05978257208176, -15.776548286276183, 0.0, 0.0, 23.08701265087436},
    {5.0, 181.36540288903694, -21.685455463688371, 0.0, 0.0, 16.212643287398599},
    {9.0, 252.83368216551668, -25.397831497399963, 0.0, 0.0, 13.765458994606167}
  };
  inp.id = GKYL_GR_STATIONARY_MICHEL;
  inp.chart_ctx.chart = GKYL_CHART_SPH;
  inp.sonic_radius = 20.0;
  diff = rows_diff(&inp, eqn, 4, rows_michel[0]);
  TEST_CHECK(diff < 1.0e-13);
  TEST_MSG("Michel against rt_dg_gr_euler_coord_ks_sph_michel_1x: %g", diff);

  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

// Ultra-relativistic gas: the slab inflow of the input and the accretion of Petrich, Shapiro and
// Teukolsky onto a hole of spin 0.9.
static void
test_gr_ultra_rel_euler(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = 4.0 / 3.0,
    });

  // rt_dg_gr_ultra_rel_euler_coord_ks_inflow_1x.
  double rows_inflow[4][5] = {
    {1.2, 1.0225449656368406, -1.2097723051046885, 0.0, 0.0},
    {2.0, 1.1631082077591395, -1.2114128943758571, 0.0, 0.0},
    {5.0, 1.4253823986063914, -1.2172130366957199, 0.0, 0.0},
    {9.0, 1.6349250072499169, -1.216172741203859, 0.0, 0.0}
  };
  struct gkyl_gr_stationary_inp inp = {
    .id = GKYL_GR_STATIONARY_SLAB_INFLOW,
    .chart_ctx = {.chart = GKYL_CHART_CART, .ndim = 1, .spacetime = spacetime},
    .ref_point = {10.0},
    .ref_dens = 1.0,
    .ref_vel = -0.8,
  };
  double diff = rows_diff(&inp, eqn, 4, rows_inflow[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("slab inflow against rt_dg_gr_ultra_rel_euler_coord_ks_inflow_1x: %g", diff);
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);

  // rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_2x.
  double rows_accretion[4][6] = {
    {1.2, 0.69999999999999996, 42.889133361674979, 48.07066201320923, 0.0, 0.0},
    {1.5, 1.3, 49.522936637922179, 48.261703147701496, 0.0, 0.0},
    {4.0, 2.5, 28.134743374843229, 20.328227942187301, 0.0, 0.0},
    {9.0, 1.5700000000000001, 123.25624338481022, 48.965764173206608, 0.0, 0.0}
  };
  spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  eqn = gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){.gas_gamma = 2.0});
  inp = (struct gkyl_gr_stationary_inp){
    .id = GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY,
    .chart_ctx =
      {.chart = GKYL_CHART_SPHEROIDAL, .chart_param = 0.9, .ndim = 2, .spacetime = spacetime},
    .energy_inf = 1.0,
  };
  diff = rows_diff(&inp, eqn, 4, rows_accretion[0]);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("accretion against rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_2x: %g", diff);
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

// Juttner gas: the state takes the equation of state of the equation object, whose primitive
// variables of the conserved state are the density and pressure of the state.
static void
test_gr_euler_synge(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 3});
  struct gkyl_gr_stationary_inp inp = {
    .id = GKYL_GR_STATIONARY_MICHEL,
    .chart_ctx = {.chart = GKYL_CHART_SPH, .ndim = 1, .spacetime = spacetime},
    .mass = 1.0,
    .ref_dens = 1.0,
    .sonic_radius = 8.0,
  };
  struct gkyl_gr_stationary_cons *cons = gkyl_gr_stationary_cons_new(&inp, eqn);
  inp.eos = GKYL_GR_STATIONARY_EOS_SYNGE;
  struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(&inp);
  double worst = 0.0;
  for (int n = 0; n < 20; ++n) {
    double rad = 1.8 + 0.7 * n, state[5], prim[5], ref[5];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_stationary_cons_eval(0.0, &rad, state, cons);
    gkyl_gr_stationary_eval_fluid(0.0, &rad, ref, stationary);
    gkyl_chart_metric_point_dirs(&inp.chart_ctx, 0.0, &rad, &mp);
    gkyl_wv_gr_euler_prim_vars(eqn, &mp, state, prim);
    worst = fmax(worst, fabs(prim[0] / ref[0] - 1.0));
    worst = fmax(worst, fabs(prim[4] / ref[4] - 1.0));
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("density and pressure back from the conserved state: %g", worst);
  gkyl_gr_stationary_release(stationary);
  gkyl_gr_stationary_cons_release(cons);
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

// GR Maxwell: sqrt(gamma) times the Wald field of the input, with zero correction potentials.
static void
test_gr_maxwell(void)
{
  // rt_dg_gr_maxwell_coord_ks_wald_kerr_2x: rows [r, theta, D^r, D^theta, D^phi, B^r, B^theta,
  // B^phi].
  double rows[3][8] = {
    {1.0, 0.59999999999999998, -0.030539764771777455, 0.21325847127672534, 0.41987197980904412,
     0.015297192211464195, -0.28610102289862849, 0.34880398520413752},
    {2.5, 1.2, 0.053789674401033279, 0.004746208653141004, 0.2125356275824653, 0.29247009549069808,
     -0.29075204657409376, 0.067127622526504366},
    {4.5, 2.3999999999999999, -0.023293903392052458, -0.00055533510127662132, 0.07604513418551713,
     -0.61501867454445613, -0.12412491034513401, -0.039622646040774867}
  };
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.95, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){.e_fact = 0.0});
  struct gkyl_gr_stationary_inp inp = {
    .id = GKYL_GR_STATIONARY_WALD,
    .chart_ctx =
      {.chart = GKYL_CHART_SPHEROIDAL, .chart_param = 0.95, .ndim = 2, .spacetime = spacetime},
    .field_inf = 1.0,
  };
  struct gkyl_gr_stationary_cons *cons = gkyl_gr_stationary_cons_new(&inp, eqn);
  double worst = 0.0;
  for (int n = 0; n < 3; ++n) {
    double state[8], inv[3][3];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_stationary_cons_eval(0.0, rows[n], state, cons);
    gkyl_chart_metric_point_dirs(&inp.chart_ctx, 0.0, rows[n], &mp);
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
    for (int k = 0; k < 6; ++k) {
      worst = fmax(worst, fabs(state[k] / sqrt_det - rows[n][2 + k]));
    }
    TEST_CHECK(state[6] == 0.0 && state[7] == 0.0);
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("field over sqrt(gamma) against rt_dg_gr_maxwell_coord_ks_wald_kerr_2x: %g", worst);
  gkyl_gr_stationary_cons_release(cons);
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

// GR MHD: the fluid of the state, with the field along the flow sqrt(gamma) B^i = k sqrt(-g) rho U^i
// and psi = 0. Without field (k = 0) the fluid part is the GR Euler state. With a field, the
// primitive variables back from the conserved state are the density and pressure of the state and
// B^i = k alpha rho U^i; on the slab through the axis of the hole in Kerr-Schild coordinates
// (sqrt(-g) = 1), sqrt(gamma) B^x = k rho U^x is uniform, k times the flux of rest mass.
static void
test_gr_mhd(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 5.0 / 3.0,
  });
  struct gkyl_wv_eqn *euler =
    gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){.gas_gamma = 5.0 / 3.0});
  struct gkyl_gr_stationary_inp inps[2] = {
    {
      .id = GKYL_GR_STATIONARY_SLAB_INFLOW,
      .chart_ctx = {.chart = GKYL_CHART_CART, .ndim = 1, .spacetime = spacetime},
      .ref_point = {10.0},
      .ref_dens = 1.0,
      .ref_pres = 0.05,
      .ref_vel = -0.4,
    },
    {
      .id = GKYL_GR_STATIONARY_MICHEL,
      .chart_ctx = {.chart = GKYL_CHART_SPH, .ndim = 1, .spacetime = spacetime},
      .ref_dens = 1.0,
      .sonic_radius = 20.0,
    },
  };
  const double k = 0.7;
  double worst_euler = 0.0, worst_empty = 0.0, worst_prim = 0.0, worst_field = 0.0;
  double worst_flux = 0.0;
  for (int s = 0; s < 2; ++s) {
    struct gkyl_gr_stationary_inp inp = inps[s];
    struct gkyl_gr_stationary_cons *cons_euler = gkyl_gr_stationary_cons_new(&inp, euler);
    struct gkyl_gr_stationary_cons *cons_none = gkyl_gr_stationary_cons_new(&inp, mhd);
    inp.flow_field = k;
    struct gkyl_gr_stationary_cons *cons_field = gkyl_gr_stationary_cons_new(&inp, mhd);
    inp.eos = GKYL_GR_STATIONARY_EOS_IDEAL;
    inp.gas_gamma = 5.0 / 3.0;
    struct gkyl_gr_stationary *stationary = gkyl_gr_stationary_new(&inp);
    for (int n = 0; n < 12; ++n) {
      double x = 1.2 + 0.7 * n, q_euler[5], q_none[9], q_field[9], fluid[5], prim[9];
      gkyl_gr_stationary_cons_eval(0.0, &x, q_euler, cons_euler);
      gkyl_gr_stationary_cons_eval(0.0, &x, q_none, cons_none);
      gkyl_gr_stationary_cons_eval(0.0, &x, q_field, cons_field);
      gkyl_gr_stationary_eval_fluid(0.0, &x, fluid, stationary);
      struct gkyl_gr_metric_point mp;
      gkyl_chart_metric_point_dirs(&inp.chart_ctx, 0.0, &x, &mp);
      double scale = fabs(q_euler[0]) + fabs(q_euler[4]);
      for (int c = 0; c < 5; ++c) {
        worst_euler = fmax(worst_euler, fabs(q_none[c] - q_euler[c]) / scale);
      }
      for (int c = 5; c < 9; ++c) {
        worst_empty = fmax(worst_empty, fabs(q_none[c]));
      }
      TEST_CHECK(q_field[8] == 0.0);
      TEST_CHECK(gkyl_wv_gr_mhd_prim_vars(mhd, &mp, q_field, prim));
      worst_prim = fmax(worst_prim, fabs(prim[0] / fluid[0] - 1.0));
      worst_prim = fmax(worst_prim, fabs(prim[1] / fluid[4] - 1.0));
      for (int i = 0; i < 3; ++i) {
        double ref = k * mp.lapse * fluid[0] * fluid[1 + i];
        worst_field = fmax(worst_field, fabs(prim[5 + i] - ref) / (k * fluid[0]));
      }
      if (s == 0) {
        worst_flux = fmax(worst_flux, fabs(q_field[5] / (k * 1.0 * -0.4) - 1.0));
      }
    }
    gkyl_gr_stationary_release(stationary);
    gkyl_gr_stationary_cons_release(cons_field);
    gkyl_gr_stationary_cons_release(cons_none);
    gkyl_gr_stationary_cons_release(cons_euler);
  }
  TEST_CHECK(worst_euler < 1.0e-14);
  TEST_MSG("fluid without field against GR Euler: %g", worst_euler);
  TEST_CHECK(worst_empty == 0.0);
  TEST_MSG("field and psi without field: %g", worst_empty);
  TEST_CHECK(worst_prim < 1.0e-12);
  TEST_MSG("density and pressure back from the conserved state: %g", worst_prim);
  TEST_CHECK(worst_field < 1.0e-14);
  TEST_MSG("field against k alpha rho U^i: %g", worst_field);
  TEST_CHECK(worst_flux < 1.0e-13);
  TEST_MSG("slab: sqrt(gamma) B^x against k rho U^x at the reference point: %g", worst_flux);
  gkyl_wv_eqn_release(euler);
  gkyl_wv_eqn_release(mhd);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"gr_euler", test_gr_euler},
  {"gr_ultra_rel_euler", test_gr_ultra_rel_euler},
  {"gr_euler_synge", test_gr_euler_synge},
  {"gr_maxwell", test_gr_maxwell},
  {"gr_mhd", test_gr_mhd},
  {NULL, NULL}
};
