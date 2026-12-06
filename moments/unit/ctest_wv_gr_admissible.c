#include <acutest.h>
#include <math.h>

#include <gkyl_wv_gr_admissible_priv.h>

// Kerr-Schild form of a spatial metric, gamma_ij = delta_ij + 2 H l_i l_j with |l| = 1.
static void
make_metric(double ks_scalar, double *metric)
{
  double ks_vec[3] = {2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      metric[3 * i + j] = (i == j ? 1.0 : 0.0) + 2.0 * ks_scalar * ks_vec[i] * ks_vec[j];
    }
  }
}

// Conserved state (D, S^i, tau) of an ideal gas from the density, the velocity v^i and the
// pressure: D = rho W, S^i = rho h W^2 v^i, tau = rho h W^2 - p - D.
static void
make_euler_state(
  double gas_gamma, const double *metric, double rho, const double *vel, double pr, double *state
)
{
  double cov_vel[3], vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    cov_vel[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      cov_vel[i] += metric[3 * i + j] * vel[j];
    }
    vel_sq += cov_vel[i] * vel[i];
  }
  double lorentz = 1.0 / sqrt(1.0 - vel_sq);
  double enth = 1.0 + gas_gamma / (gas_gamma - 1.0) * pr / rho;
  state[0] = rho * lorentz;
  for (int i = 0; i < 3; ++i) {
    state[1 + i] = rho * enth * lorentz * lorentz * vel[i];
  }
  state[4] = rho * enth * lorentz * lorentz - pr - state[0];
}

// States with positive pressure are in the domain and states with negative pressure are not, at
// rest and in motion, in flat and in curved metrics, with and without the factor sqrt(gamma).
void
test_euler(void)
{
  double gas_gamma = 5.0 / 3.0;
  double ks_scalars[3] = {0.0, 0.5, 3.3};
  double vels[4][3] = {{0.0, 0.0, 0.0}, {0.1, -0.2, 0.05}, {0.3, 0.2, -0.25}, {1.0e-6, 0.0, 0.0}};
  double pressures[3] = {1.0e-8, 1.0e-2, 30.0};
  for (int m = 0; m < 3; ++m) {
    double metric[9];
    make_metric(ks_scalars[m], metric);
    double sqrt_det = sqrt(1.0 + 2.0 * ks_scalars[m]);
    for (int n = 0; n < 4; ++n) {
      for (int k = 0; k < 3; ++k) {
        double state[5], dens_state[5];
        make_euler_state(gas_gamma, metric, 0.7, vels[n], pressures[k], state);
        TEST_CHECK(gkyl_wv_gr_admissible_euler_con(state, metric));
        for (int i = 0; i < 5; ++i) {
          dens_state[i] = sqrt_det * state[i];
        }
        TEST_CHECK(gkyl_wv_gr_admissible_euler_con(dens_state, metric));

        make_euler_state(gas_gamma, metric, 0.7, vels[n], -pressures[k], state);
        TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(state, metric));
      }
    }
  }
}

// States outside the domain: no density, no energy above the rest mass, momentum beyond the cold
// limit, a NaN, and a metric that is not positive definite.
void
test_euler_outside(void)
{
  double metric[9];
  make_metric(0.5, metric);
  double vel[3] = {0.1, -0.2, 0.05};
  double state[5], bad[5];
  make_euler_state(5.0 / 3.0, metric, 0.7, vel, 0.3, state);
  TEST_CHECK(gkyl_wv_gr_admissible_euler_con(state, metric));

  for (int i = 0; i < 5; ++i) {
    bad[i] = state[i];
  }
  bad[0] = 0.0;
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));
  bad[0] = -state[0];
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));

  bad[0] = state[0];
  bad[4] = 0.0;
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));
  bad[4] = -state[4];
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));

  bad[4] = state[4];
  for (int i = 1; i < 4; ++i) {
    bad[i] = 100.0 * state[i];
  }
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));

  for (int c = 0; c < 5; ++c) {
    for (int i = 0; i < 5; ++i) {
      bad[i] = state[i];
    }
    bad[c] = NAN;
    TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(bad, metric));
  }

  double bad_metric[9];
  for (int i = 0; i < 9; ++i) {
    bad_metric[i] = -metric[i];
  }
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(state, bad_metric));
  bad_metric[0] = NAN;
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(state, bad_metric));
}

// Ultra-relativistic states, E = (rho + p) W^2 - p and S_i = (rho + p) W^2 gamma_ij v^j with
// p = (gas_gamma - 1) rho: inside the domain for subluminal velocities, outside when the momentum
// exceeds the energy.
void
test_ultra_rel_euler(void)
{
  double gas_gamma = 4.0 / 3.0;
  double metric[9];
  make_metric(1.2, metric);
  double vels[3][3] = {{0.0, 0.0, 0.0}, {0.2, -0.1, 0.1}, {0.25, 0.3, -0.2}};
  for (int n = 0; n < 3; ++n) {
    double cov_vel[3], vel_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      cov_vel[i] = 0.0;
      for (int j = 0; j < 3; ++j) {
        cov_vel[i] += metric[3 * i + j] * vels[n][j];
      }
      vel_sq += cov_vel[i] * vels[n][i];
    }
    TEST_CHECK(vel_sq < 1.0);
    double rho = 0.4, pr = (gas_gamma - 1.0) * rho;
    double lorentz_sq = 1.0 / (1.0 - vel_sq);
    double state[4] = {
      (rho + pr) * lorentz_sq - pr, (rho + pr) * lorentz_sq * cov_vel[0],
      (rho + pr) * lorentz_sq * cov_vel[1], (rho + pr) * lorentz_sq * cov_vel[2]
    };
    TEST_CHECK(gkyl_wv_gr_admissible_ultra_rel_euler(state, metric));

    double bad[4] = {state[0], 50.0 * state[1] + 1.0, state[2], state[3]};
    TEST_CHECK(!gkyl_wv_gr_admissible_ultra_rel_euler(bad, metric));
    bad[1] = state[1];
    bad[0] = -state[0];
    TEST_CHECK(!gkyl_wv_gr_admissible_ultra_rel_euler(bad, metric));
    bad[0] = NAN;
    TEST_CHECK(!gkyl_wv_gr_admissible_ultra_rel_euler(bad, metric));
  }
}

// A step that would leave the domain is scaled back to a state inside it; a step that stays
// inside is unchanged; the direction of the step is kept.
void
test_limit_step(void)
{
  double metric[9];
  make_metric(0.96, metric);
  double vel[3] = {0.3, 0.2, -0.25};
  double state_old[5];
  make_euler_state(5.0 / 3.0, metric, 0.7, vel, 1.0e-3, state_old);

  // A step that removes more energy than the gas has above the cold limit.
  double step[5] = {0.0, 0.02, -0.01, 0.03, -0.5};
  double state_new[5];
  for (int i = 0; i < 5; ++i) {
    state_new[i] = state_old[i] + step[i];
  }
  TEST_CHECK(!gkyl_wv_gr_admissible_euler_con(state_new, metric));
  gkyl_wv_gr_admissible_euler_con_limit_step(state_old, state_new, metric);
  TEST_CHECK(gkyl_wv_gr_admissible_euler_con(state_new, metric));
  double theta = (state_new[4] - state_old[4]) / step[4];
  TEST_CHECK(theta > 0.0 && theta < 1.0);
  for (int i = 1; i < 4; ++i) {
    TEST_CHECK(fabs(state_new[i] - state_old[i] - theta * step[i]) < 1.0e-14);
  }
  TEST_CHECK(state_new[0] == state_old[0]);

  // A small step stays as it is.
  double small_new[5], small_ref[5];
  for (int i = 0; i < 5; ++i) {
    small_new[i] = state_old[i] + 1.0e-6 * step[i];
    small_ref[i] = small_new[i];
  }
  gkyl_wv_gr_admissible_euler_con_limit_step(state_old, small_new, metric);
  for (int i = 0; i < 5; ++i) {
    TEST_CHECK(small_new[i] == small_ref[i]);
  }

  // Ultra-relativistic state: a momentum kick beyond the energy is scaled back.
  double ur_old[4] = {1.0, 0.2, 0.1, -0.1};
  TEST_CHECK(gkyl_wv_gr_admissible_ultra_rel_euler(ur_old, metric));
  double ur_new[4] = {0.9, 3.0, 0.1, -0.1};
  TEST_CHECK(!gkyl_wv_gr_admissible_ultra_rel_euler(ur_new, metric));
  gkyl_wv_gr_admissible_ultra_rel_euler_limit_step(ur_old, ur_new, metric);
  TEST_CHECK(gkyl_wv_gr_admissible_ultra_rel_euler(ur_new, metric));
  TEST_CHECK(ur_new[1] > ur_old[1]);
}

TEST_LIST = {
  {"euler", test_euler},
  {"euler_outside", test_euler_outside},
  {"ultra_rel_euler", test_ultra_rel_euler},
  {"limit_step", test_limit_step},
  {NULL, NULL}
};
