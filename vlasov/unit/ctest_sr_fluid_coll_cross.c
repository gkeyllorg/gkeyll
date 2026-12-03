// Tests of the Coulomb collisions between special relativistic Euler fluids
// (gkyl_sr_fluid_coll_cross: the pair matrix of the Beliaev-Budker operator between drifting
// Maxwell-Juttner fluids, and the backward-Euler node solve of the four-momentum exchange):
//   * the pair matrix read from the table against the rapidity integrals of the collision kernel
//     at four states (cold, warm, hot and mixed, relative Lorentz factors 1.01 to 9), and its
//     symmetry under the exchange of the two species;
//   * slow drifts of cold species: the Newtonian exchange with the Spitzer frequencies, R_a =
//     K (u_b - u_a) and Q_a = u_a . R_a + K [3 (T_b - T_a) + m_b |u_b - u_a|^2]/(m_a + m_b);
//   * cold beams: the drag of the collision kernel at the relative four-velocity of the beams;
//   * the node solve for two and three species, nu dt from 1e-6 to 1e8: total momentum and energy
//     to round-off, the backward-Euler equations with the pair matrices of the old state, no
//     decrease of the total entropy, a common flow and temperature (to 1e-3) for nu dt = 1e8, and
//     the explicit exchange rate for nu dt = 1e-6;
//   * the updater (1x and 2x), on states times a Jacobian that differs from cell to cell: the node
//     solve of the states at every node of every cell, times the Jacobian;
//   * the updater on the device against the host (three species, the Synge gas and RC, 1x, 2x
//     and 3x).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_sr_fluid_coll_cross.h>
#include <gkyl_sr_fluid_coll_cross_priv.h>
#include <gkyl_wv_sr_euler.h>

// Deterministic pseudo-random number in (0, 1).
static double
test_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return ((*seed >> 8) + 0.5) / 16777216.0;
}

static void
test_four_vel(const double u[3], double four_vel[4])
{
  four_vel[0] = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  for (int i = 0; i < 3; ++i) {
    four_vel[i + 1] = u[i];
  }
}

// Exchange four-vector of species a per unit kappa n_a n_b, -l (U_a/T_a - U_b/T_b), [energy,
// momentum (3)].
static void
test_exchange(
  double mass_a, double theta_a, const double ua[4], double mass_b, double theta_b,
  const double ub[4], double exch[4]
)
{
  double lmat[4][4];
  sr_fluid_coll_cross_pair_matrix(theta_a, ua, theta_b, ub, lmat);
  double temp_a = mass_a * theta_a, temp_b = mass_b * theta_b;
  for (int i = 0; i < 4; ++i) {
    exch[i] = 0.0;
    for (int k = 0; k < 4; ++k) {
      double sign = k == 0 ? -1.0 : 1.0; // covariant components
      exch[i] -= lmat[i][k] * sign * (ua[k] / temp_a - ub[k] / temp_b);
    }
  }
}

// The table against the rapidity integrals of the collision kernel (ref_values.py of the
// generator): the upper triangle of l^{nu mu}.
static void
test_pair_matrix(void)
{
  struct {
    double theta_a, ua[3], theta_b, ub[3], ref[10];
  } cases[4] = {
    {0.3,
     {0.4, -0.2, 0.1},
     2.0,
     {-0.3, 0.5, 0.2},
     {5.159750240196e-01, 2.261432117210e-01, 1.056005783911e-01, 2.283496619851e-01,
      1.085733619879e+00, 3.041174068031e-01, 6.565159859656e-02, 1.075355850476e+00,
      -2.445832745381e-02, 1.378295305523e+00}},
    {0.02,
     {0.05, 0.0, 0.1},
     0.004,
     {-0.1, 0.02, 0.0},
     {4.529801799481e-02, -1.998348620155e-01, 4.759745548610e-02, 7.630483083000e-02,
      2.600649458507e+00, 6.724209648937e-02, -3.557213870037e-01, 3.106067380333e+00,
      4.795165175429e-02, 2.882794377991e+00}},
    {5.0,
     {1.5, 0.3, -0.8},
     0.05,
     {0.2, -0.4, 0.6},
     {8.532955205364e-01, 1.245511038872e+00, -5.791026945389e-01, 6.658747132866e-01,
      2.530043908105e+00, -6.557008291265e-01, 1.079286070648e+00, 2.391235613690e+00,
      5.603243567185e-01, 1.524660475156e+00}},
    {0.001,
     {0.9, 0.1, 0.0},
     40.0,
     {-2.0, 0.5, 1.0},
     {3.923958823838e-01, 5.083354975864e-01, 6.687656544976e-01, 8.477777527526e-01,
      7.178852016962e-01, 4.367961338206e-01, 1.268291823254e+00, 5.080991581176e+00,
      2.550224708302e-03, 4.839026109865e+00}}
  };
  for (int n = 0; n < 4; ++n) {
    double ua[4], ub[4], lmat[4][4], lswap[4][4];
    test_four_vel(cases[n].ua, ua);
    test_four_vel(cases[n].ub, ub);
    sr_fluid_coll_cross_pair_matrix(cases[n].theta_a, ua, cases[n].theta_b, ub, lmat);
    sr_fluid_coll_cross_pair_matrix(cases[n].theta_b, ub, cases[n].theta_a, ua, lswap);
    double norm = 0.0;
    for (int k = 0; k < 10; ++k) {
      norm = fmax(norm, fabs(cases[n].ref[k]));
    }
    int k = 0;
    for (int i = 0; i < 4; ++i) {
      for (int j = i; j < 4; ++j, ++k) {
        TEST_CHECK(fabs(lmat[i][j] - cases[n].ref[k]) <= 2.0e-4 * norm);
        TEST_MSG("case %d (%d,%d): %.10e, reference %.10e", n, i, j, lmat[i][j], cases[n].ref[k]);
        TEST_CHECK(lmat[i][j] == lmat[j][i]);
        TEST_CHECK(fabs(lmat[i][j] - lswap[i][j]) <= 1.0e-11 * norm);
      }
    }
  }
}

// Cold species drifting slowly: R_a = K (u_b - u_a) and the energy exchange
// u_a . R_a + K [3 (T_b - T_a) + m_b |u_b - u_a|^2]/(m_a + m_b),
// K = 2 sqrt(2/pi) (m_a + m_b)/(3 m_a m_b sigma^3) per kappa n_a n_b, sigma^2 = Theta_a + Theta_b.
static void
test_newtonian_limit(void)
{
  double mass[3][2] = {{1.0, 1.0}, {1.0, 4.0}, {1.0, 1836.0}};
  for (int n = 0; n < 3; ++n) {
    double mass_a = mass[n][0], mass_b = mass[n][1];
    double temp_a = 3.0e-7, temp_b = 5.0e-7;
    double theta_a = temp_a / mass_a, theta_b = temp_b / mass_b;
    double sigma = sqrt(theta_a + theta_b);
    double vel_a[3] = {2.0e-3 * sigma, -1.0e-3 * sigma, 0.5e-3 * sigma};
    double vel_b[3] = {-1.0e-3 * sigma, 1.5e-3 * sigma, 1.0e-3 * sigma};
    double ua[4], ub[4], exch[4];
    test_four_vel(vel_a, ua);
    test_four_vel(vel_b, ub);
    test_exchange(mass_a, theta_a, ua, mass_b, theta_b, ub, exch);
    double coef =
      2.0 * sqrt(2.0 / M_PI) * (mass_a + mass_b) / (3.0 * mass_a * mass_b * sigma * sigma * sigma);
    double fric = 0.0;
    for (int i = 0; i < 3; ++i) {
      fric = fmax(fric, fabs(coef * (vel_b[i] - vel_a[i])));
    }
    for (int i = 0; i < 3; ++i) {
      TEST_CHECK(fabs(exch[i + 1] - coef * (vel_b[i] - vel_a[i])) <= 2.0e-4 * fric);
      TEST_MSG(
        "masses %d, friction %d: %.8e, Newtonian %.8e", n, i, exch[i + 1],
        coef * (vel_b[i] - vel_a[i])
      );
    }
    double work = 0.0, du2 = 0.0;
    for (int i = 0; i < 3; ++i) {
      work += vel_a[i] * coef * (vel_b[i] - vel_a[i]);
      du2 += (vel_b[i] - vel_a[i]) * (vel_b[i] - vel_a[i]);
    }
    double heat = work + coef * (3.0 * (temp_b - temp_a) + mass_b * du2) / (mass_a + mass_b);
    TEST_CHECK(fabs(exch[0] - heat) <= 2.0e-4 * fabs(heat));
    TEST_MSG("masses %d, energy: %.8e, Newtonian %.8e", n, exch[0], heat);
  }
}

// Cold beams: R_a = 2 (r^2/w^3) [(r U_b - U_a)/m_a - (r U_a - U_b)/m_b] per kappa n_a n_b, r the
// relative Lorentz factor of the beams and w^2 = r^2 - 1.
static void
test_cold_beams(void)
{
  double mass_a = 1.0, mass_b = 3.0;
  double vel[3][2][3] = {
    {{0.05, 0.0, 0.0}, {-0.03, 0.02, 0.0}},
    {{0.6, 0.1, 0.0}, {-0.4, 0.3, 0.2}},
    {{3.0, -1.0, 0.5}, {-2.0, 0.5, 1.0}}
  };
  for (int n = 0; n < 3; ++n) {
    double theta_a = 1.0e-9, theta_b = 3.0e-10;
    double ua[4], ub[4], exch[4];
    test_four_vel(vel[n][0], ua);
    test_four_vel(vel[n][1], ub);
    test_exchange(mass_a, theta_a, ua, mass_b, theta_b, ub, exch);
    double rel = ua[0] * ub[0] - ua[1] * ub[1] - ua[2] * ub[2] - ua[3] * ub[3];
    double w2 = rel * rel - 1.0, fac = 2.0 * rel * rel / (w2 * sqrt(w2));
    double norm = 0.0, drag[4];
    for (int i = 0; i < 4; ++i) {
      drag[i] = fac * ((rel * ub[i] - ua[i]) / mass_a - (rel * ua[i] - ub[i]) / mass_b);
      norm = fmax(norm, fabs(drag[i]));
    }
    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(fabs(exch[i] - drag[i]) <= 5.0e-3 * norm);
      TEST_MSG("beams %d, component %d: %.8e, cold drag %.8e", n, i, exch[i], drag[i]);
    }
  }
}

// An updater of num_species species that all collide with each other.
static struct gkyl_sr_fluid_coll_cross *
test_updater_new(
  int cdim, int num_species, const double mass[], const double coef[][GKYL_MAX_SPECIES],
  struct gkyl_wv_eqn *eqn[], bool use_gpu
)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  struct gkyl_sr_fluid_coll_cross_species species[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    eqn[s] = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = s % 2 == 0 ? WV_SR_EULER_EOS_SYNGE : WV_SR_EULER_EOS_RC,
      .gas_gamma = 5.0 / 3.0,
      .vdim = 3,
      .rp_type = WV_SR_EULER_RP_HLLC,
      .use_gpu = use_gpu,
    });
    species[s] =
      (struct gkyl_sr_fluid_coll_cross_species){.mass = mass[s], .eqn = eqn[s], .num_partners = 0};
    for (int r = 0; r < num_species; ++r) {
      if (r != s) {
        species[s].partner[species[s].num_partners] = r;
        species[s].coef[species[s].num_partners++] = coef[s][r];
      }
    }
  }
  return gkyl_sr_fluid_coll_cross_inew(&(struct gkyl_sr_fluid_coll_cross_inp){
    .conf_basis = &basis,
    .num_species = num_species,
    .species = species,
    .use_gpu = use_gpu,
  });
}

// A random admissible state [D, S (3), tau] of the species s of the updater.
static void
test_random_state(
  const struct gkyl_sr_fluid_coll_cross *up, int s, unsigned *seed, double umax, double state[5]
)
{
  double rho = up->mass[s] * pow(10.0, 2.0 * test_rand(seed) - 1.0);
  double theta = pow(10.0, 6.0 * test_rand(seed) - 4.0);
  double umag = umax * pow(10.0, -3.0 * test_rand(seed)), u[3], norm = 0.0;
  for (int i = 0; i < 3; ++i) {
    u[i] = 2.0 * test_rand(seed) - 1.0;
    norm += u[i] * u[i];
  }
  for (int i = 0; i < 3; ++i) {
    u[i] *= umag / sqrt(norm);
  }
  sr_euler_cons_vars(&up->eos[s], rho, theta, u, state);
}

// The node solve over random states of num_species species: conservation, the backward-Euler
// equations, the entropy, and the limits of large and small nu dt.
static void
test_node_solve_species(int num_species)
{
  double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 25.0};
  double coef[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      coef[s][r] = 1.0 + 0.5 * (s + r);
    }
  }
  struct gkyl_wv_eqn *eqn[GKYL_MAX_SPECIES];
  struct gkyl_sr_fluid_coll_cross *up = test_updater_new(1, num_species, mass, coef, eqn, false);

  double nu_dt[6] = {1.0e-6, 1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e8};
  unsigned seed = 2026u + num_species;
  int max_iter = 0, sum_iter[6] = {0}, top_iter[6] = {0};
  for (int n = 0; n < 3000; ++n) {
    double target = nu_dt[n % 6];
    double state0[GKYL_MAX_SPECIES][5], state[GKYL_MAX_SPECIES][5];
    struct sr_euler_prim prim0[GKYL_MAX_SPECIES], prim[GKYL_MAX_SPECIES];
    double four_vel0[GKYL_MAX_SPECIES][4];
    for (int s = 0; s < num_species; ++s) {
      test_random_state(up, s, &seed, 3.0, state0[s]);
      sr_euler_prim_vars(&up->eos[s], state0[s], &prim0[s]);
      test_four_vel(prim0[s].u, four_vel0[s]);
      memcpy(state[s], state0[s], sizeof(state[s]));
    }
    // Pair matrices of the old state, and bounds of the relaxation rates of the species: the
    // entries of the diagonal of l over the temperature and the inertia D h W (slowest) or the
    // thermal energy density D Theta (fastest).
    double lmat[SR_FLUID_COLL_CROSS_MAX_PAIRS][4][4], rate_min = DBL_MAX, rate_max = 0.0;
    double stiff = 0.0;
    for (int p = 0; p < up->num_pairs; ++p) {
      int s = up->pair[p][0], r = up->pair[p][1];
      sr_fluid_coll_cross_pair_matrix(
        prim0[s].theta, four_vel0[s], prim0[r].theta, four_vel0[r], lmat[p]
      );
      double fac = up->coef[p] * prim0[s].rho / mass[s] * prim0[r].rho / mass[r];
      double lmin = DBL_MAX, lmax = 0.0;
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          lmat[p][i][j] *= fac;
          lmax = fmax(lmax, fabs(lmat[p][i][j]));
        }
        lmin = fmin(lmin, fabs(lmat[p][i][i]));
      }
      for (int e = 0; e < 2; ++e) {
        int sp = up->pair[p][e];
        double temp = mass[sp] * prim0[sp].theta,
               inertia = state0[sp][0] * prim0[sp].h * prim0[sp].w;
        rate_min = fmin(rate_min, lmin / (temp * inertia));
        rate_max = fmax(rate_max, lmax / (temp * state0[sp][0] * fmin(prim0[sp].theta, 1.0)));
        stiff = fmax(stiff, lmax * prim0[sp].w / temp);
      }
    }
    double dt = target <= 1.0 ? target / rate_max : target / rate_min;
    int iter = sr_fluid_coll_cross_node_solve(up, dt, state);
    max_iter = iter > max_iter ? iter : max_iter;
    sum_iter[n % 6] += iter;
    top_iter[n % 6] = iter > top_iter[n % 6] ? iter : top_iter[n % 6];
    TEST_CHECK(iter < SR_FLUID_COLL_CROSS_MAX_ITER);
    TEST_MSG("state %d (nu dt = %g): %d Newton steps", n, target, iter);

    // Totals to round-off, admissible states, and the entropy.
    double entropy = 0.0, entropy_scale = 0.0;
    double exch_ref[GKYL_MAX_SPECIES][4] = {{0.0}};
    double beta[GKYL_MAX_SPECIES][4];
    for (int c = 1; c < 5; ++c) {
      double sum0 = 0.0, sum = 0.0, mag = 0.0;
      for (int s = 0; s < num_species; ++s) {
        sum0 += state0[s][c];
        sum += state[s][c];
        mag += fabs(state0[s][c]);
      }
      TEST_CHECK(fabs(sum - sum0) <= 8.0 * DBL_EPSILON * mag);
      TEST_MSG("state %d component %d: total %.16e -> %.16e", n, c, sum0, sum);
    }
    for (int s = 0; s < num_species; ++s) {
      TEST_CHECK(state[s][0] == state0[s][0] && sr_euler_q(state[s]) > 0.0);
      sr_euler_prim_vars(&up->eos[s], state[s], &prim[s]);
      double num = state[s][0] / mass[s];
      double dphi = sr_euler_eos_dphi(
        &up->eos[s], prim0[s].theta, log(prim[s].theta / prim0[s].theta), prim[s].theta,
        prim[s].theta - prim0[s].theta
      );
      entropy += num * (dphi + log(prim[s].w / prim0[s].w));
      entropy_scale += num;
      double rtemp = 1.0 / (mass[s] * prim[s].theta);
      beta[s][0] = -prim[s].w * rtemp;
      for (int i = 0; i < 3; ++i) {
        beta[s][i + 1] = prim[s].u[i] * rtemp;
      }
    }
    // The conserved state holds Theta to round-off times W^2 h/Theta, and the entropy with it.
    double entropy_tol = 0.0;
    for (int s = 0; s < num_species; ++s) {
      double hold = prim[s].w * prim[s].w * prim[s].h / prim[s].theta;
      double hold0 = prim0[s].w * prim0[s].w * prim0[s].h / prim0[s].theta;
      entropy_tol += 64.0 * DBL_EPSILON * (hold + hold0) * state[s][0] / mass[s];
    }
    TEST_CHECK(entropy >= -entropy_tol - 1.0e-9 * entropy_scale);
    TEST_MSG("state %d (nu dt = %g): entropy change %.3e", n, target, entropy);

    // Backward-Euler equations with the pair matrices of the old state.
    for (int p = 0; p < up->num_pairs; ++p) {
      int s = up->pair[p][0], r = up->pair[p][1];
      for (int i = 0; i < 4; ++i) {
        double flux = 0.0;
        for (int k = 0; k < 4; ++k) {
          flux -= dt * lmat[p][i][k] * (beta[s][k] - beta[r][k]);
        }
        exch_ref[s][i] += flux;
        exch_ref[r][i] -= flux;
      }
    }
    // The conserved states hold Theta, and so U/T, to round-off times W^2 h/Theta.
    double scale_all = 0.0, hold_max = 0.0;
    for (int s = 0; s < num_species; ++s) {
      scale_all += state0[s][4] + fabs(state0[s][1]) + fabs(state0[s][2]) + fabs(state0[s][3]);
      hold_max = fmax(hold_max, prim[s].w * prim[s].w * prim[s].h / prim[s].theta);
    }
    for (int s = 0; s < num_species; ++s) {
      for (int i = 0; i < 4; ++i) {
        int c = i == 0 ? 4 : i;
        double incr = state[s][c] - state0[s][c];
        double tol = 1.0e-8 * scale_all + 1.0e3 * DBL_EPSILON * hold_max * dt * stiff;
        TEST_CHECK(fabs(incr - exch_ref[s][i]) <= tol);
        TEST_MSG(
          "state %d (nu dt = %g) species %d component %d: change %.10e, exchange %.10e", n, target,
          s, i, incr, exch_ref[s][i]
        );
      }
    }
    // A common flow and temperature when the rates are far above 1/dt (the estimate of the
    // slowest rate is that of the smallest entry of the diagonal of l, not of its smallest
    // eigenvalue, so the bound is loose).
    if (target == 1.0e8) {
      for (int s = 1; s < num_species; ++s) {
        double temp = mass[s] * prim[s].theta, temp0 = mass[0] * prim[0].theta;
        TEST_CHECK(fabs(temp - temp0) <= 1.0e-3 * temp0);
        TEST_MSG("state %d species %d: T %.10e against %.10e", n, s, temp, temp0);
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(fabs(prim[s].u[i] - prim[0].u[i]) <= 1.0e-3 * prim[0].w);
        }
      }
    }
    // The explicit rate when every rate is far below 1/dt.
    if (target == 1.0e-6) {
      for (int s = 0; s < num_species; ++s) {
        double exch0[4] = {0.0, 0.0, 0.0, 0.0}, norm = 0.0;
        for (int p = 0; p < up->num_pairs; ++p) {
          int sa = up->pair[p][0], sb = up->pair[p][1];
          if (sa != s && sb != s) {
            continue;
          }
          double sign = sa == s ? 1.0 : -1.0;
          double rta = 1.0 / (mass[sa] * prim0[sa].theta), rtb = 1.0 / (mass[sb] * prim0[sb].theta);
          for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 4; ++k) {
              double metric = k == 0 ? -1.0 : 1.0;
              exch0[i] -= sign * dt * lmat[p][i][k] * metric *
                          (four_vel0[sa][k] * rta - four_vel0[sb][k] * rtb);
            }
          }
        }
        for (int i = 0; i < 4; ++i) {
          norm = fmax(norm, fabs(exch0[i]));
        }
        for (int i = 0; i < 4; ++i) {
          int c = i == 0 ? 4 : i;
          double incr = state[s][c] - state0[s][c];
          TEST_CHECK(fabs(incr - exch0[i]) <= 1.0e-4 * norm + 64.0 * DBL_EPSILON * scale_all);
          TEST_MSG(
            "state %d species %d component %d: change %.10e, explicit %.10e", n, s, i, incr,
            exch0[i]
          );
        }
      }
    }
  }
  if (getenv("SR_FLUID_COLL_CROSS_TEST_VERBOSE")) {
    for (int k = 0; k < 6; ++k) {
      printf(
        "%d species, nu dt = %g: mean %.2f, largest %d Newton steps\n", num_species, nu_dt[k],
        sum_iter[k] / 500.0, top_iter[k]
      );
    }
  }

  gkyl_sr_fluid_coll_cross_release(up);
  for (int s = 0; s < num_species; ++s) {
    gkyl_wv_eqn_release(eqn[s]);
  }
}

static void
test_node_solve_pair(void)
{
  test_node_solve_species(2);
}

static void
test_node_solve_three(void)
{
  test_node_solve_species(3);
}

// The updater: at every node of every cell the result of the node solve of the state without the
// Jacobian, times the Jacobian.
static void
test_updater(int cdim)
{
  int num_species = 2, cells[3] = {3, 2, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 4.0};
  double coef[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0, 2.5}, {2.5, 0.0}};
  struct gkyl_wv_eqn *eqn[GKYL_MAX_SPECIES];
  struct gkyl_sr_fluid_coll_cross *up = test_updater_new(cdim, num_species, mass, coef, eqn, false);

  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int nn = up->num_nodes;
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid0[GKYL_MAX_SPECIES];
  unsigned seed = 77u + cdim;
  // A Jacobian that differs from cell to cell; the states are the random ones times it.
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(jacob, 1.0);
  {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      double *jacob_d = gkyl_array_fetch(jacob, gkyl_range_idx(&local, iter.idx));
      jacob_d[0] = 0.5 + 2.0 * test_rand(&seed);
    }
  }
  for (int s = 0; s < num_species; ++s) {
    fluid[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid0[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(fluid[s], 0.0);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *fluid_d = gkyl_array_fetch(fluid[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob, loc);
      double nodal[5][SR_FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double state[5];
        test_random_state(up, s, &seed, 1.0, state);
        for (int c = 0; c < 5; ++c) {
          nodal[c][q] = jacob_d[0] * state[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        up->conf_to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    gkyl_array_copy(fluid0[s], fluid[s]);
  }

  double dt = 0.7;
  gkyl_sr_fluid_coll_cross_advance(up, &local, dt, jacob, fluid);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    double nodal0[GKYL_MAX_SPECIES][5][SR_FLUID_COLL_CROSS_MAX_NODES];
    double nodal[GKYL_MAX_SPECIES][5][SR_FLUID_COLL_CROSS_MAX_NODES];
    for (int s = 0; s < num_species; ++s) {
      const double *fluid0_d = gkyl_array_cfetch(fluid0[s], loc);
      const double *fluid_d = gkyl_array_cfetch(fluid[s], loc);
      for (int c = 0; c < 5; ++c) {
        up->conf_to_nodal(&fluid0_d[c * nn], nodal0[s][c]);
        up->conf_to_nodal(&fluid_d[c * nn], nodal[s][c]);
      }
    }
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    for (int q = 0; q < nn; ++q) {
      double state[GKYL_MAX_SPECIES][5];
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < 5; ++c) {
          state[s][c] = nodal0[s][c][q] / jacob_d[0];
        }
      }
      sr_fluid_coll_cross_node_solve(up, dt, state);
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < 5; ++c) {
          double mag = 0.0;
          for (int k = 0; k < 5; ++k) {
            mag += fabs(nodal0[0][k][q]) + fabs(nodal0[1][k][q]);
          }
          state[s][c] *= jacob_d[0];
          TEST_CHECK(fabs(nodal[s][c][q] - state[s][c]) <= 1.0e-13 * mag);
          TEST_MSG(
            "cell %ld node %d species %d component %d: %.16e, node solve %.16e", loc, q, s, c,
            nodal[s][c][q], state[s][c]
          );
        }
      }
    }
  }

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid0[s]);
    gkyl_wv_eqn_release(eqn[s]);
  }
  gkyl_array_release(jacob);
  gkyl_sr_fluid_coll_cross_release(up);
}

static void
test_updater_1x(void)
{
  test_updater(1);
}

static void
test_updater_2x(void)
{
  test_updater(2);
}

#ifdef GKYL_HAVE_CUDA

// The updater on the device against the host: three species that all collide with each other
// (the Synge gas, RC, the Synge gas), random states times a Jacobian that differs from cell to
// cell. The node solve stops at a relative tolerance of 1e-11 on the thermal energy density, and
// the two results can stop one Newton step apart.
static void
test_device(int cdim)
{
  int num_species = 3, cells[3] = {4, 3, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 4.0, 0.5};
  double coef[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {
    {0.0, 2.5, 0.8}, {2.5, 0.0, 1.7}, {0.8, 1.7, 0.0}
  };
  struct gkyl_wv_eqn *eqn_ho[GKYL_MAX_SPECIES], *eqn_dev[GKYL_MAX_SPECIES];
  struct gkyl_sr_fluid_coll_cross *up_ho =
    test_updater_new(cdim, num_species, mass, coef, eqn_ho, false);
  struct gkyl_sr_fluid_coll_cross *up_dev =
    test_updater_new(cdim, num_species, mass, coef, eqn_dev, true);

  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int nn = up_ho->num_nodes;
  unsigned seed = 4711u + cdim;
  struct gkyl_array *jacob_ho = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  struct gkyl_array *jacob_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(jacob_ho, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *jacob_d = gkyl_array_fetch(jacob_ho, gkyl_range_idx(&local, iter.idx));
    jacob_d[0] = 0.5 + 2.0 * test_rand(&seed);
  }
  gkyl_array_copy(jacob_dev, jacob_ho);

  struct gkyl_array *fluid_ho[GKYL_MAX_SPECIES], *fluid_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *fluid_back[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    fluid_ho[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_back[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_dev[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(fluid_ho[s], 0.0);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *fluid_d = gkyl_array_fetch(fluid_ho[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob_ho, loc);
      double nodal[5][SR_FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double state[5];
        test_random_state(up_ho, s, &seed, 1.0, state);
        for (int c = 0; c < 5; ++c) {
          nodal[c][q] = jacob_d[0] * state[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        up_ho->conf_to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    gkyl_array_copy(fluid_dev[s], fluid_ho[s]);
  }

  double dt = 0.7;
  gkyl_sr_fluid_coll_cross_advance(up_ho, &local, dt, jacob_ho, fluid_ho);
  gkyl_sr_fluid_coll_cross_advance(up_dev, &local, dt, jacob_dev, fluid_dev);

  double max_diff = 0.0;
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_copy(fluid_back[s], fluid_dev[s]);
  }
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    // in units of the largest coefficient of the cell over the species
    double mag = 0.0;
    for (int s = 0; s < num_species; ++s) {
      const double *ho_d = gkyl_array_cfetch(fluid_ho[s], loc);
      for (int k = 0; k < 5 * nn; ++k) {
        mag = fmax(mag, fabs(ho_d[k]));
      }
    }
    for (int s = 0; s < num_species; ++s) {
      const double *ho_d = gkyl_array_cfetch(fluid_ho[s], loc);
      const double *back_d = gkyl_array_cfetch(fluid_back[s], loc);
      for (int k = 0; k < 5 * nn; ++k) {
        max_diff = fmax(max_diff, fabs(ho_d[k] - back_d[k]) / mag);
      }
    }
  }
  TEST_CHECK(max_diff < 1.0e-10);
  TEST_MSG("device against host %.3e of the largest coefficient of a cell", max_diff);

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid_ho[s]);
    gkyl_array_release(fluid_back[s]);
    gkyl_array_release(fluid_dev[s]);
    gkyl_wv_eqn_release(eqn_ho[s]);
    gkyl_wv_eqn_release(eqn_dev[s]);
  }
  gkyl_array_release(jacob_ho);
  gkyl_array_release(jacob_dev);
  gkyl_sr_fluid_coll_cross_release(up_ho);
  gkyl_sr_fluid_coll_cross_release(up_dev);
}

static void
test_device_1x(void)
{
  test_device(1);
}

static void
test_device_2x(void)
{
  test_device(2);
}

static void
test_device_3x(void)
{
  test_device(3);
}

#endif

TEST_LIST = {
  {"pair_matrix", test_pair_matrix},
  {"newtonian_limit", test_newtonian_limit},
  {"cold_beams", test_cold_beams},
  {"node_solve_pair", test_node_solve_pair},
  {"node_solve_three", test_node_solve_three},
  {"updater_1x", test_updater_1x},
  {"updater_2x", test_updater_2x},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
