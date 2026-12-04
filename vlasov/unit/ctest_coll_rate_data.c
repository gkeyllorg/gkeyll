// Tests of the stored rate coefficients of collisions with neutrals (gkyl_coll_rate_data):
//   * the electron fits of Schunk and Nagy at 1000 K, as collision frequencies per neutral;
//   * the polarization interaction of NO+, O2+ and O+ with N2, O2 and O against the coefficients
//     Ieda (2020, Table B1) computes with the same formula and polarizabilities, and against
//     those of Schunk and Nagy (Table 4.4, which differ by the mass unit, by less than 0.6%);
//   * resonant charge exchange of O+ with O and of O2+ with O2 at 1000 K, and the polarization
//     interaction where it is the larger (continuous in the temperature);
//   * the default temperatures.
#include <math.h>

#include <acutest.h>
#include <gkyl_coll_rate_data.h>
#include <gkyl_const.h>

// Unified atomic mass unit [kg].
static const double test_amu = 1.660539e-27;

// Collision frequency of the charged species per neutral [cm^3/s] at the temperature temp_K [K],
// for the masses in atomic mass units and a single charge.
static double
test_freq(enum gkyl_coll_rate_data_id id, double temp_K, double mass_chg, double mass_neut)
{
  double coef = gkyl_coll_rate_data_eval(
    id, temp_K * GKYL_BOLTZMANN_CONSTANT, mass_chg * test_amu, GKYL_ELEMENTARY_CHARGE,
    mass_neut * test_amu
  );
  return 1.0e6 * coef * mass_neut / (mass_chg + mass_neut);
}

static void
test_electrons(void)
{
  double mass_elc = GKYL_ELECTRON_MASS / test_amu;
  // 2.33e-11 (1 - 0.121) 1000, 1.82e-10 (1 + 0.036 sqrt(1000)) sqrt(1000) and
  // 8.9e-11 (1 + 0.57) sqrt(1000)
  TEST_CHECK(
    fabs(test_freq(GKYL_COLL_RATE_SN_ELC_N2, 1000.0, mass_elc, 28.0) / 2.04807e-8 - 1.0) < 1.0e-5
  );
  TEST_CHECK(
    fabs(test_freq(GKYL_COLL_RATE_SN_ELC_O2, 1000.0, mass_elc, 32.0) / 1.23073e-8 - 1.0) < 1.0e-5
  );
  TEST_CHECK(
    fabs(test_freq(GKYL_COLL_RATE_SN_ELC_O, 1000.0, mass_elc, 16.0) / 4.41868e-9 - 1.0) < 1.0e-5
  );
}

static void
test_polarization(void)
{
  enum gkyl_coll_rate_data_id id[3] = {
    GKYL_COLL_RATE_SN_ION_N2, GKYL_COLL_RATE_SN_ION_O2, GKYL_COLL_RATE_SN_ION_O
  };
  double mass_neut[3] = {28.0, 32.0, 16.0};
  double mass_ion[3] = {30.0, 32.0, 16.0}; // NO+, O2+, O+
  // coefficients [1e-10 cm^3/s] of Ieda (2020), Table B1, with N2, O2 and O
  double ref[3][3] = {{4.36, 4.28, 2.45}, {4.15, 4.08, 2.32}, {6.85, 6.66, 4.01}};
  // those Schunk and Nagy list (Table 4.4); 0 where they list none
  double ref_sn[3][3] = {{4.34, 4.27, 2.44}, {4.13, 0.0, 2.31}, {6.82, 6.64, 0.0}};
  for (int i = 0; i < 3; ++i) {
    for (int n = 0; n < 3; ++n) {
      double freq = 1.0e10 * test_freq(id[n], 1000.0, mass_ion[i], mass_neut[n]);
      TEST_CHECK(fabs(freq - ref[i][n]) < 0.006);
      TEST_MSG("ion %d neutral %d: %.4f, reference %.2f", i, n, freq, ref[i][n]);
      TEST_CHECK(ref_sn[i][n] == 0.0 || fabs(freq / ref_sn[i][n] - 1.0) < 6.0e-3);
      // no dependence on the temperature
      TEST_CHECK(freq == 1.0e10 * test_freq(id[n], 300.0, mass_ion[i], mass_neut[n]));
    }
  }
}

static void
test_resonant(void)
{
  // 3.67e-11 sqrt(1000) (1 - 0.064 x 3)^2 and 2.59e-11 sqrt(1000) (1 - 0.073 x 3)^2
  TEST_CHECK(
    fabs(test_freq(GKYL_COLL_RATE_SN_OP_O, 1000.0, 16.0, 16.0) / 7.5769e-10 - 1.0) < 1.0e-4
  );
  TEST_CHECK(
    fabs(test_freq(GKYL_COLL_RATE_SN_O2P_O2, 1000.0, 32.0, 32.0) / 4.9958e-10 - 1.0) < 1.0e-4
  );
  // the polarization interaction at low temperatures, and its crossing with the resonant fit
  // (near 235 K for O+ with O)
  double pol_o = test_freq(GKYL_COLL_RATE_SN_ION_O, 1000.0, 16.0, 16.0);
  TEST_CHECK(test_freq(GKYL_COLL_RATE_SN_OP_O, 150.0, 16.0, 16.0) == pol_o);
  TEST_CHECK(test_freq(GKYL_COLL_RATE_SN_OP_O, 225.0, 16.0, 16.0) == pol_o);
  TEST_CHECK(test_freq(GKYL_COLL_RATE_SN_OP_O, 245.0, 16.0, 16.0) > pol_o);
  double pol_o2 = test_freq(GKYL_COLL_RATE_SN_ION_O2, 1000.0, 32.0, 32.0);
  TEST_CHECK(test_freq(GKYL_COLL_RATE_SN_O2P_O2, 300.0, 32.0, 32.0) == pol_o2);
  TEST_CHECK(test_freq(GKYL_COLL_RATE_SN_O2P_O2, 900.0, 32.0, 32.0) > pol_o2);
}

static void
test_temp_range(void)
{
  double temp_lower = 0.0, temp_upper = 0.0;
  gkyl_coll_rate_data_temp_range(GKYL_COLL_RATE_SN_ELC_N2, &temp_lower, &temp_upper);
  TEST_CHECK(fabs(temp_lower / (100.0 * GKYL_BOLTZMANN_CONSTANT) - 1.0) < 1.0e-14);
  TEST_CHECK(fabs(temp_upper / (5000.0 * GKYL_BOLTZMANN_CONSTANT) - 1.0) < 1.0e-14);
  // every rate coefficient is positive over its default temperatures
  for (int id = GKYL_COLL_RATE_SN_ELC_N2; id <= GKYL_COLL_RATE_SN_O2P_O2; ++id) {
    gkyl_coll_rate_data_temp_range(id, &temp_lower, &temp_upper);
    for (int i = 0; i <= 64; ++i) {
      double temp = temp_lower * pow(temp_upper / temp_lower, i / 64.0);
      double coef = gkyl_coll_rate_data_eval(
        id, temp, id <= GKYL_COLL_RATE_SN_ELC_O ? GKYL_ELECTRON_MASS : 16.0 * test_amu,
        GKYL_ELEMENTARY_CHARGE, 28.0 * test_amu
      );
      TEST_CHECK(coef > 0.0);
    }
  }
}

TEST_LIST = {
  {"electrons", test_electrons},
  {"polarization", test_polarization},
  {"resonant", test_resonant},
  {"temp_range", test_temp_range},
  {NULL, NULL}
};
