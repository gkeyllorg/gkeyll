// Tests of the momentum and energy exchange between species with a fluid state
// (gkyl_fluid_coll_cross: the pair matrices of the Greene closure and of Coulomb collisions, and
// the backward-Euler node solve of the exchange):
//   * the Greene matrix of a pair of Newtonian species: the exchange R_a = K (u_b - u_a),
//     Q_a = u_a . R_a + K [3 (T_b - T_a) + m_b |u_b - u_a|^2]/(m_a + m_b), to round-off;
//   * the Coulomb matrix (Beliaev-Budker operator between drifting Maxwell-Juttner fluids) read
//     from the table against the rapidity integrals of the collision kernel at four states (cold,
//     warm, hot and mixed, relative Lorentz factors 1.01 to 9), and its symmetry under the
//     exchange of the two species;
//   * the Coulomb matrix for slow drifts of cold species: the Greene exchange with the Spitzer
//     frequencies; for cold beams: the drag of the collision kernel at the relative four-velocity;
//   * the node solve for two and three species, Newtonian (Greene) and special relativistic
//     (Coulomb), rate times dt from 1e-6 to 1e8: total momentum and energy to round-off, the
//     backward-Euler equations with the pair matrices of the old state, no decrease of the total
//     entropy, the temperature ratios, a common flow and temperature (to 1e-3) for the largest dt,
//     and the explicit exchange rate for the smallest;
//   * the updater with special relativistic species (1x and 2x; the Newton step), on states times
//     a Jacobian that differs from node to node: the node solve of the states at every node of
//     every cell, times the Jacobian, and the temperature ratios; a further iteration of the step
//     with the pair matrices at the states before the step (the step itself) and at the states
//     the step gave (the node solve with these matrices);
//   * the exchange at given states (gkyl_fluid_coll_cross_exchange; two and three species,
//     Newtonian and special relativistic, 1x and 2x, on states times a Jacobian that differs from
//     node to node): the closure of the pair matrices at every node (and the Greene exchange), the
//     opposite gains of a pair, Q = R^0 - v . R, the production of the entropy, and the step over
//     a small dt, whose change per unit time it is;
//   * the updater with special relativistic species on the device against the host (three
//     species, the Synge gas and RC, 1x, 2x and 3x): the step, the temperature ratios and a
//     further iteration;
//   * the solves of the linear step (the closed forms for two and three species, the elimination
//     without subtraction for more) on systems with a known solution and a right-hand side that
//     is exact in double precision (flows after the step that differ by multiples of 2^-s, with
//     couplings up to 63 2^s times the diagonal, s to 32: rate times dt to 2.7e11): the
//     solutions to round-off of the largest flow before the step at every stiffness, where the
//     factorization of the matrix (pivots as differences) loses the digits of the stiffness;
//   * the updater with Newtonian species (two, three and four that all collide, the linear step
//     with each of its solves, 1x and 2x, on states times a Jacobian that differs from node to
//     node): the backward-Euler equations, the total momentum and energy at every node, the
//     temperature ratios, and for a large dt a common flow and temperature; the momentum and
//     energy each species gained from each partner (gkyl_fluid_coll_cross_transfer), at the first
//     dt: opposite for the two species of a pair, and summing to the change of every species.
// The linear step is also tested in ctest_pkpm_coll_cross.c, with the exchange coefficients of
// gkyl_pkpm_coll_cross, on the host and on the device.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_cross_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_sr_euler.h>

// Deterministic pseudo-random number in (0, 1).
static double
test_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return ((*seed >> 8) + 0.5) / 16777216.0;
}

// A species before a step with unit rest-frame number density (so that the Coulomb matrix is per
// unit kappa n_a n_b): mass, Theta and the four-velocity [W, u] of the flow u.
static struct fluid_coll_cross_node_species
test_node_species(double mass, double theta, const double u[3], bool is_sr)
{
  struct fluid_coll_cross_node_species sp = {.mass = mass, .theta0 = theta};
  sp.four_vel[0] = is_sr ? sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) : 1.0;
  for (int i = 0; i < 3; ++i) {
    sp.four_vel[i + 1] = u[i];
  }
  sp.num_dens = sp.four_vel[0];
  sp.dens = mass * sp.num_dens;
  return sp;
}

// Exchange [energy, momentum (3)] of species a of a pair, -L (beta_a - beta_b).
static void
test_exchange(
  const struct fluid_coll_cross_node_species *sa, const struct fluid_coll_cross_node_species *sb,
  double lmat[4][4], double exch[4]
)
{
  double temp_a = sa->mass * sa->theta0, temp_b = sb->mass * sb->theta0;
  for (int i = 0; i < 4; ++i) {
    exch[i] = 0.0;
    for (int k = 0; k < 4; ++k) {
      double sign = k == 0 ? -1.0 : 1.0; // covariant components
      exch[i] -= lmat[i][k] * sign * (sa->four_vel[k] / temp_a - sb->four_vel[k] / temp_b);
    }
  }
}

// The Greene exchange of species a of a Newtonian pair with the coefficient coef.
static void
test_greene(
  double coef, const struct fluid_coll_cross_node_species *sa,
  const struct fluid_coll_cross_node_species *sb, double exch[4]
)
{
  double work = 0.0, du2 = 0.0;
  for (int i = 0; i < 3; ++i) {
    double du = sb->four_vel[i + 1] - sa->four_vel[i + 1];
    exch[i + 1] = coef * du;
    work += sa->four_vel[i + 1] * coef * du;
    du2 += du * du;
  }
  double temp_a = sa->mass * sa->theta0, temp_b = sb->mass * sb->theta0;
  exch[0] = work + coef * (3.0 * (temp_b - temp_a) + sb->mass * du2) / (sa->mass + sb->mass);
}

// The Greene matrix of random Newtonian pairs against the exchange of the closure.
static void
test_greene_matrix(void)
{
  unsigned seed = 11u;
  for (int n = 0; n < 200; ++n) {
    double mass_a = pow(10.0, 2.0 * test_rand(&seed) - 1.0),
           mass_b = pow(10.0, 4.0 * test_rand(&seed));
    double ua[3], ub[3];
    for (int i = 0; i < 3; ++i) {
      ua[i] = 4.0 * test_rand(&seed) - 2.0;
      ub[i] = 4.0 * test_rand(&seed) - 2.0;
    }
    struct fluid_coll_cross_node_species sa =
      test_node_species(mass_a, pow(10.0, 4.0 * test_rand(&seed) - 3.0), ua, false);
    struct fluid_coll_cross_node_species sb =
      test_node_species(mass_b, pow(10.0, 4.0 * test_rand(&seed) - 3.0), ub, false);
    double coef = 0.1 + test_rand(&seed), lmat[4][4], exch[4], ref[4];
    fluid_coll_cross_matrix_greene(coef, &sa, &sb, lmat);
    test_exchange(&sa, &sb, lmat, exch);
    test_greene(coef, &sa, &sb, ref);
    double heat = coef * (sa.mass * sa.theta0 + sb.mass * sb.theta0) / (sa.mass + sb.mass);
    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(
        fabs(exch[i] - ref[i]) <= 1.0e-12 * (i == 0 ? 3.0 * heat + 8.0 * coef : coef * 4.0)
      );
      TEST_MSG("pair %d component %d: %.14e, Greene %.14e", n, i, exch[i], ref[i]);
      for (int j = 0; j < 4; ++j) {
        TEST_CHECK(lmat[i][j] == lmat[j][i]);
      }
    }
  }
}

// The Coulomb table against the rapidity integrals of the collision kernel (ref_values.py of the
// generator): the upper triangle of l^{nu mu}.
static void
test_coulomb_matrix(void)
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
    struct fluid_coll_cross_node_species sa =
      test_node_species(1.0, cases[n].theta_a, cases[n].ua, true);
    struct fluid_coll_cross_node_species sb =
      test_node_species(1.0, cases[n].theta_b, cases[n].ub, true);
    double lmat[4][4], lswap[4][4];
    fluid_coll_cross_matrix_coulomb(1.0, &sa, &sb, lmat);
    fluid_coll_cross_matrix_coulomb(1.0, &sb, &sa, lswap);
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

// Coulomb collisions of cold species drifting slowly: the Greene exchange with
// K = 2 sqrt(2/pi) (m_a + m_b)/(3 m_a m_b sigma^3) per kappa n_a n_b, sigma^2 = Theta_a + Theta_b.
static void
test_coulomb_newtonian_limit(void)
{
  double mass[3][2] = {{1.0, 1.0}, {1.0, 4.0}, {1.0, 1836.0}};
  for (int n = 0; n < 3; ++n) {
    double mass_a = mass[n][0], mass_b = mass[n][1];
    double theta_a = 3.0e-7 / mass_a, theta_b = 5.0e-7 / mass_b;
    double sigma = sqrt(theta_a + theta_b);
    double vel_a[3] = {2.0e-3 * sigma, -1.0e-3 * sigma, 0.5e-3 * sigma};
    double vel_b[3] = {-1.0e-3 * sigma, 1.5e-3 * sigma, 1.0e-3 * sigma};
    struct fluid_coll_cross_node_species sa = test_node_species(mass_a, theta_a, vel_a, true);
    struct fluid_coll_cross_node_species sb = test_node_species(mass_b, theta_b, vel_b, true);
    double lmat[4][4], exch[4], ref[4];
    fluid_coll_cross_matrix_coulomb(1.0, &sa, &sb, lmat);
    test_exchange(&sa, &sb, lmat, exch);
    double coef =
      2.0 * sqrt(2.0 / M_PI) * (mass_a + mass_b) / (3.0 * mass_a * mass_b * sigma * sigma * sigma);
    test_greene(coef, &sa, &sb, ref);
    double fric = fmax(fabs(ref[1]), fmax(fabs(ref[2]), fabs(ref[3])));
    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(fabs(exch[i] - ref[i]) <= 2.0e-4 * (i == 0 ? fabs(ref[0]) : fric));
      TEST_MSG("masses %d component %d: %.8e, Greene %.8e", n, i, exch[i], ref[i]);
    }
  }
}

// Coulomb collisions of cold beams: R_a = 2 (r^2/w^3) [(r U_b - U_a)/m_a - (r U_a - U_b)/m_b] per
// kappa n_a n_b, r the relative Lorentz factor of the beams and w^2 = r^2 - 1.
static void
test_coulomb_cold_beams(void)
{
  double mass_a = 1.0, mass_b = 3.0;
  double vel[3][2][3] = {
    {{0.05, 0.0, 0.0}, {-0.03, 0.02, 0.0}},
    {{0.6, 0.1, 0.0}, {-0.4, 0.3, 0.2}},
    {{3.0, -1.0, 0.5}, {-2.0, 0.5, 1.0}}
  };
  for (int n = 0; n < 3; ++n) {
    struct fluid_coll_cross_node_species sa = test_node_species(mass_a, 1.0e-9, vel[n][0], true);
    struct fluid_coll_cross_node_species sb = test_node_species(mass_b, 3.0e-10, vel[n][1], true);
    const double *ua = sa.four_vel, *ub = sb.four_vel;
    double lmat[4][4], exch[4];
    fluid_coll_cross_matrix_coulomb(1.0, &sa, &sb, lmat);
    test_exchange(&sa, &sb, lmat, exch);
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

// A new array on the host or on the device.
static struct gkyl_array *
test_array_new(bool use_gpu, size_t ncomp, size_t size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// An updater of num_species species that all collide with each other, Newtonian with the Greene
// closure or special relativistic with Coulomb collisions, with the coefficient coef[s][r] of
// each pair (uniform) and arrays over the range, on the host or on the device.
struct test_setup {
  struct gkyl_fluid_coll_cross *up;
  int num_species;
  bool is_sr;
  struct gkyl_wv_eqn *eqn[GKYL_MAX_SPECIES];
  struct gkyl_array *temp_ratio[GKYL_MAX_SPECIES];
  struct gkyl_array *prim[GKYL_MAX_SPECIES];
  struct gkyl_array *coef[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
};

static struct test_setup
test_setup_new(
  int cdim, int num_species, bool is_sr, const double mass[], const double coef[][GKYL_MAX_SPECIES],
  long volume, bool use_gpu
)
{
  struct test_setup set = {.num_species = num_species, .is_sr = is_sr};
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  struct gkyl_fluid_coll_cross_species species[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    set.eqn[s] = 0;
    if (is_sr) {
      set.eqn[s] = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
        .eos = s % 2 == 0 ? WV_SR_EULER_EOS_SYNGE : WV_SR_EULER_EOS_RC,
        .gas_gamma = 5.0 / 3.0,
        .vdim = 3,
        .rp_type = WV_SR_EULER_RP_HLLC,
        .use_gpu = use_gpu,
      });
    }
    set.temp_ratio[s] = test_array_new(use_gpu, basis.num_basis, volume);
    set.prim[s] = is_sr ? 0 : test_array_new(use_gpu, 5 * basis.num_basis, volume);
    species[s] = (struct gkyl_fluid_coll_cross_species){
      .mass = mass[s],
      .sr_eqn = set.eqn[s],
      .prim = set.prim[s],
      .temp_ratio = set.temp_ratio[s],
      .num_partners = 0,
    };
    for (int r = 0; r < num_species; ++r) {
      if (r != s) {
        set.coef[s][r] = test_array_new(use_gpu, basis.num_basis, volume);
        gkyl_array_clear(set.coef[s][r], coef[s][r]);
        species[s].partner[species[s].num_partners] = r;
        species[s].model[species[s].num_partners] = is_sr ? GKYL_FLUID_COLL_CROSS_COULOMB :
                                                            GKYL_FLUID_COLL_CROSS_GREENE;
        species[s].coef[species[s].num_partners++] = set.coef[s][r];
      }
    }
  }
  set.up = gkyl_fluid_coll_cross_inew(&(struct gkyl_fluid_coll_cross_inp){
    .conf_basis = &basis,
    .num_species = num_species,
    .species = species,
    .use_gpu = use_gpu,
  });
  return set;
}

static void
test_setup_release(struct test_setup *set)
{
  gkyl_fluid_coll_cross_release(set->up);
  for (int s = 0; s < set->num_species; ++s) {
    gkyl_array_release(set->temp_ratio[s]);
    if (set->prim[s]) {
      gkyl_array_release(set->prim[s]);
    }
    if (set->eqn[s]) {
      gkyl_wv_eqn_release(set->eqn[s]);
    }
    for (int r = 0; r < set->num_species; ++r) {
      if (r != s) {
        gkyl_array_release(set->coef[s][r]);
      }
    }
  }
}

// A random admissible state of the species s of the updater: [D, S (3), tau] of a special
// relativistic species, [rho, M (3), E] of a Newtonian one.
static void
test_random_state(
  const struct gkyl_fluid_coll_cross *up, int s, unsigned *seed, double umax, double state[5]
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
  if (up->is_sr[s]) {
    sr_euler_cons_vars(&up->eos[s], rho, theta, u, state);
  } else {
    state[0] = rho;
    for (int i = 0; i < 3; ++i) {
      state[i + 1] = rho * u[i];
    }
    state[4] = rho * (1.5 * theta + 0.5 * umag * umag);
  }
}

// The species s at a state, as the node solve sees it, and its inertia per unit density (h W, or 1)
// and entropy per particle relative to the state before (theta0, lor0).
static struct fluid_coll_cross_node_species
test_species_at(const struct gkyl_fluid_coll_cross *up, int s, const double state[5])
{
  struct fluid_coll_cross_node_species sp = {.mass = up->mass[s], .dens = state[0]};
  sp.num_dens = state[0] / up->mass[s];
  up->prim[s](&up->eos[s], state, &sp);
  return sp;
}

static double
test_inertia(
  const struct gkyl_fluid_coll_cross *up, int s, const struct fluid_coll_cross_node_species *sp
)
{
  double hm1 = 0.0, dh;
  if (up->is_sr[s]) {
    sr_euler_eos_hm1_dh(&up->eos[s], sp->theta0, &hm1, &dh);
  }
  return (1.0 + hm1) * sp->four_vel[0];
}

static double
test_entropy_change(
  const struct gkyl_fluid_coll_cross *up, int s, const struct fluid_coll_cross_node_species *sp0,
  const struct fluid_coll_cross_node_species *sp
)
{
  double del = log(sp->theta0 / sp0->theta0);
  if (up->is_sr[s]) {
    return sr_euler_eos_dphi(&up->eos[s], sp0->theta0, del, sp->theta0, sp->theta0 - sp0->theta0) +
           log(sp->four_vel[0] / sp0->four_vel[0]);
  }
  return 1.5 * del;
}

// The node solve over random states of num_species species: conservation, the backward-Euler
// equations, the entropy, the temperature ratios, and the limits of large and small dt.
static void
test_node_solve_species(int num_species, bool is_sr)
{
  double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 25.0};
  double coef_all[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      coef_all[s][r] = 1.0 + 0.5 * (s + r);
    }
  }
  struct test_setup set = test_setup_new(1, num_species, is_sr, mass, coef_all, 1, false);
  const struct gkyl_fluid_coll_cross *up = set.up;
  double coef[FLUID_COLL_CROSS_MAX_PAIRS];
  for (int p = 0; p < up->num_pairs; ++p) {
    coef[p] = coef_all[up->pair[p][0]][up->pair[p][1]];
  }

  double rate_dt[6] = {1.0e-6, 1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e8};
  unsigned seed = 2026u + num_species;
  int sum_iter[6] = {0}, top_iter[6] = {0};
  for (int n = 0; n < 3000; ++n) {
    double target = rate_dt[n % 6];
    double state0[GKYL_MAX_SPECIES][5], state[GKYL_MAX_SPECIES][5], ratio[GKYL_MAX_SPECIES];
    struct fluid_coll_cross_node_species sp0[GKYL_MAX_SPECIES], sp[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      test_random_state(up, s, &seed, is_sr ? 3.0 : 1.0, state0[s]);
      sp0[s] = test_species_at(up, s, state0[s]);
      memcpy(state[s], state0[s], sizeof(state[s]));
    }
    // Pair matrices of the old state, and bounds of the relaxation rates of the species: the
    // entries of the diagonal of L over the temperature and the inertia (slowest) or the thermal
    // energy density (fastest).
    double lmat[FLUID_COLL_CROSS_MAX_PAIRS][4][4], rate_min = DBL_MAX, rate_max = 0.0;
    double stiff = 0.0;
    for (int p = 0; p < up->num_pairs; ++p) {
      int s = up->pair[p][0], r = up->pair[p][1];
      up->matrix[p](coef[p], &sp0[s], &sp0[r], lmat[p]);
      double lmin = DBL_MAX, lmax = 0.0;
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          lmax = fmax(lmax, fabs(lmat[p][i][j]));
        }
        lmin = fmin(lmin, fabs(lmat[p][i][i]));
      }
      for (int e = 0; e < 2; ++e) {
        int k = up->pair[p][e];
        double temp = mass[k] * sp0[k].theta0,
               inertia = state0[k][0] * test_inertia(up, k, &sp0[k]);
        rate_min = fmin(rate_min, lmin / (temp * inertia));
        rate_max = fmax(rate_max, lmax / (temp * state0[k][0] * fmin(sp0[k].theta0, 1.0)));
        stiff += lmax * (sp0[k].four_vel[0] + sp0[k].vel_ref) / temp;
      }
    }
    double dt = target <= 1.0 ? target / rate_max : target / rate_min;
    int iter = fluid_coll_cross_node_solve(up, dt, coef, state, ratio);
    sum_iter[n % 6] += iter;
    top_iter[n % 6] = iter > top_iter[n % 6] ? iter : top_iter[n % 6];
    TEST_CHECK(iter < FLUID_COLL_CROSS_MAX_ITER);
    TEST_MSG("state %d (rate dt = %g): %d Newton steps", n, target, iter);

    // Totals to round-off, positive temperatures, the temperature ratios and the entropy.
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
    // The conserved state holds Theta to round-off times hold = W^2 h/Theta (1 + u^2/Theta).
    double entropy = 0.0, entropy_scale = 0.0, entropy_tol = 0.0, hold_max = 0.0, scale_all = 0.0;
    double beta[GKYL_MAX_SPECIES][4];
    for (int s = 0; s < num_species; ++s) {
      sp[s] = test_species_at(up, s, state[s]);
      TEST_CHECK(state[s][0] == state0[s][0] && sp[s].theta0 > 0.0);
      double num = state[s][0] / mass[s], hold[2];
      const struct fluid_coll_cross_node_species *both[2] = {&sp0[s], &sp[s]};
      for (int e = 0; e < 2; ++e) {
        double u2 = both[e]->four_vel[1] * both[e]->four_vel[1] +
                    both[e]->four_vel[2] * both[e]->four_vel[2] +
                    both[e]->four_vel[3] * both[e]->four_vel[3];
        hold[e] = is_sr ? both[e]->four_vel[0] * test_inertia(up, s, both[e]) / both[e]->theta0 :
                          1.0 + u2 / both[e]->theta0;
      }
      hold_max = fmax(hold_max, hold[1]);
      // The species that closes the totals differs from the solution by the residuals.
      TEST_CHECK(
        fabs(ratio[s] * sp[s].theta0 / sp0[s].theta0 - 1.0) <= 1.0e-5 + 64.0 * DBL_EPSILON * hold[1]
      );
      TEST_MSG(
        "state %d species %d: temperature ratio %.12e, states %.12e", n, s, ratio[s],
        sp0[s].theta0 / sp[s].theta0
      );
      entropy += num * test_entropy_change(up, s, &sp0[s], &sp[s]);
      entropy_scale += num;
      entropy_tol += 64.0 * DBL_EPSILON * (hold[0] + hold[1]) * num;
      scale_all += state0[s][4] + fabs(state0[s][1]) + fabs(state0[s][2]) + fabs(state0[s][3]);
      double rtemp = 1.0 / (mass[s] * sp[s].theta0);
      beta[s][0] = -sp[s].four_vel[0] * rtemp;
      for (int i = 0; i < 3; ++i) {
        beta[s][i + 1] = sp[s].four_vel[i + 1] * rtemp;
      }
    }
    TEST_CHECK(entropy >= -entropy_tol - 1.0e-9 * entropy_scale);
    TEST_MSG("state %d (rate dt = %g): entropy change %.3e", n, target, entropy);

    // Backward-Euler equations with the pair matrices of the old state, where the round-off of the
    // exchange recomputed from the new states (that of beta times the fastest rate times dt) leaves
    // digits.
    double exch_ref[GKYL_MAX_SPECIES][4] = {{0.0}};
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
    if (rate_max * dt <= 1.0e10) {
      for (int s = 0; s < num_species; ++s) {
        for (int i = 0; i < 4; ++i) {
          int c = i == 0 ? 4 : i;
          double incr = state[s][c] - state0[s][c];
          double tol = 1.0e-8 * scale_all + 1.0e4 * DBL_EPSILON * hold_max * dt * stiff;
          TEST_CHECK(fabs(incr - exch_ref[s][i]) <= tol);
          TEST_MSG(
            "state %d (rate dt = %g) species %d component %d: change %.10e, exchange %.10e", n,
            target, s, i, incr, exch_ref[s][i]
          );
        }
      }
    }
    // A common flow and temperature when the rates are far above 1/dt (the estimate of the
    // slowest rate is that of the smallest entry of the diagonal of L, not of its smallest
    // eigenvalue, so the bound is loose).
    if (target == 1.0e8) {
      for (int s = 1; s < num_species; ++s) {
        double temp = mass[s] * sp[s].theta0, temp0 = mass[0] * sp[0].theta0;
        TEST_CHECK(fabs(temp - temp0) <= 1.0e-3 * temp0);
        TEST_MSG("state %d species %d: T %.10e against %.10e", n, s, temp, temp0);
        for (int i = 1; i < 4; ++i) {
          TEST_CHECK(
            fabs(sp[s].four_vel[i] - sp[0].four_vel[i]) <=
            1.0e-3 * (sp[0].four_vel[0] - 1.0 + sqrt(sp[0].theta0) + fabs(sp[0].four_vel[i]))
          );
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
          double part[4];
          test_exchange(&sp0[sa], &sp0[sb], lmat[p], part);
          for (int i = 0; i < 4; ++i) {
            exch0[i] += (sa == s ? dt : -dt) * part[i];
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
  if (getenv("FLUID_COLL_CROSS_TEST_VERBOSE")) {
    for (int k = 0; k < 6; ++k) {
      printf(
        "%d %s species, rate dt = %g: mean %.2f, largest %d Newton steps\n", num_species,
        is_sr ? "relativistic" : "Newtonian", rate_dt[k], sum_iter[k] / 500.0, top_iter[k]
      );
    }
  }
  test_setup_release(&set);
}

static void
test_node_solve_newtonian_pair(void)
{
  test_node_solve_species(2, false);
}

static void
test_node_solve_newtonian_three(void)
{
  test_node_solve_species(3, false);
}

static void
test_node_solve_sr_pair(void)
{
  test_node_solve_species(2, true);
}

static void
test_node_solve_sr_three(void)
{
  test_node_solve_species(3, true);
}

// The updater with special relativistic species (the Newton step): at every node of every cell
// the result of the node solve of the state without the Jacobian, times the Jacobian, and the
// temperature ratios.
static void
test_updater(int cdim)
{
  bool is_sr = true;
  int num_species = 2, cells[3] = {3, 2, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 4.0};
  double coef_all[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0, 2.5}, {2.5, 0.0}};
  double coef[FLUID_COLL_CROSS_MAX_PAIRS] = {2.5};

  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_setup set =
    test_setup_new(cdim, num_species, is_sr, mass, coef_all, local_ext.volume, false);
  const struct gkyl_fluid_coll_cross *up = set.up;
  int nn = up->num_nodes;
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid0[GKYL_MAX_SPECIES];
  unsigned seed = 77u + cdim;
  // A Jacobian that differs from node to node; the states are the random ones times it.
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, nn, local_ext.volume);
  gkyl_array_clear(jacob, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *jacob_d = gkyl_array_fetch(jacob, gkyl_range_idx(&local, iter.idx));
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = 0.5 + 2.0 * test_rand(&seed);
    }
  }
  for (int s = 0; s < num_species; ++s) {
    fluid[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid0[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(fluid[s], 0.0);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *fluid_d = gkyl_array_fetch(fluid[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob, loc);
      double nodal[5][FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double state[5];
        test_random_state(up, s, &seed, 1.0, state);
        for (int c = 0; c < 5; ++c) {
          nodal[c][q] = jacob_d[q] * state[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        up->conf_to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    gkyl_array_copy(fluid0[s], fluid[s]);
  }

  double dt = 0.7;
  gkyl_fluid_coll_cross_advance(up, &local, dt, jacob, fluid);

  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    double nodal0[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    double nodal[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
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
      double state[GKYL_MAX_SPECIES][5], ratio[GKYL_MAX_SPECIES];
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < 5; ++c) {
          state[s][c] = nodal0[s][c][q] / jacob_d[q];
        }
      }
      fluid_coll_cross_node_solve(up, dt, coef, state, ratio);
      for (int s = 0; s < num_species; ++s) {
        const double *ratio_d = gkyl_array_cfetch(set.temp_ratio[s], loc);
        TEST_CHECK(fabs(ratio_d[q] - ratio[s]) <= 1.0e-10 * ratio[s]);
        for (int c = 0; c < 5; ++c) {
          double mag = 0.0;
          for (int k = 0; k < 5; ++k) {
            mag += fabs(nodal0[0][k][q]) + fabs(nodal0[1][k][q]);
          }
          state[s][c] *= jacob_d[q];
          TEST_CHECK(fabs(nodal[s][c][q] - state[s][c]) <= 1.0e-13 * mag);
          TEST_MSG(
            "cell %ld node %d species %d component %d: %.16e, node solve %.16e", loc, q, s, c,
            nodal[s][c][q], state[s][c]
          );
        }
      }
    }
  }

  // A further iteration of the step (gkyl_fluid_coll_cross_advance_at): with the pair matrices at
  // the states before the step it is the step itself, and with those of the states the step gave
  // it is the node solve with these matrices.
  struct gkyl_array *fluid_same[GKYL_MAX_SPECIES], *fluid_iter[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    fluid_same[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_iter[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_copy(fluid_same[s], fluid0[s]);
    gkyl_array_copy(fluid_iter[s], fluid0[s]);
  }
  gkyl_fluid_coll_cross_advance_at(up, &local, dt, jacob, fluid0, fluid_same);
  gkyl_fluid_coll_cross_advance_at(up, &local, dt, jacob, fluid, fluid_iter);
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    double nodal0[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    double nodal_rate[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    double nodal_iter[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    for (int s = 0; s < num_species; ++s) {
      const double *step_d = gkyl_array_cfetch(fluid[s], loc);
      const double *same_d = gkyl_array_cfetch(fluid_same[s], loc);
      for (int i = 0; i < 5 * nn; ++i) {
        TEST_CHECK(
          fabs(same_d[i] - step_d[i]) <= 1.0e-13 * (fabs(step_d[i]) + fabs(step_d[4 * nn]))
        );
      }
      for (int c = 0; c < 5; ++c) {
        up->conf_to_nodal(
          &((const double *)gkyl_array_cfetch(fluid0[s], loc))[c * nn], nodal0[s][c]
        );
        up->conf_to_nodal(&step_d[c * nn], nodal_rate[s][c]);
        up->conf_to_nodal(
          &((const double *)gkyl_array_cfetch(fluid_iter[s], loc))[c * nn], nodal_iter[s][c]
        );
      }
    }
    for (int q = 0; q < nn; ++q) {
      double state[GKYL_MAX_SPECIES][5], state_rate[GKYL_MAX_SPECIES][5], ratio[GKYL_MAX_SPECIES];
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < 5; ++c) {
          state[s][c] = nodal0[s][c][q] / jacob_d[q];
          state_rate[s][c] = nodal_rate[s][c][q] / jacob_d[q];
        }
      }
      struct fluid_coll_cross_node_species species[GKYL_MAX_SPECIES];
      struct fluid_coll_cross_node_species species_rate[GKYL_MAX_SPECIES];
      fluid_coll_cross_node_species_init(up, state, species);
      fluid_coll_cross_node_species_init(up, state_rate, species_rate);
      fluid_coll_cross_node_solve_at(up, dt, coef, species, species_rate, state, ratio);
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < 5; ++c) {
          double mag = 0.0, diff = fabs(nodal_iter[s][c][q] - nodal_rate[s][c][q]);
          for (int k = 0; k < 5; ++k) {
            mag += fabs(nodal0[0][k][q]) + fabs(nodal0[1][k][q]);
          }
          TEST_CHECK(fabs(nodal_iter[s][c][q] - jacob_d[q] * state[s][c]) <= 1.0e-13 * mag);
          TEST_MSG(
            "cell %ld node %d species %d component %d: iteration %.16e, node solve %.16e "
            "(differs from the first step by %.1e)",
            loc, q, s, c, nodal_iter[s][c][q], jacob_d[q] * state[s][c], diff
          );
        }
      }
    }
  }

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid0[s]);
    gkyl_array_release(fluid_same[s]);
    gkyl_array_release(fluid_iter[s]);
  }
  gkyl_array_release(jacob);
  test_setup_release(&set);
}

static void
test_updater_sr_1x(void)
{
  test_updater(1);
}

static void
test_updater_sr_2x(void)
{
  test_updater(2);
}

// The exchange at given states (gkyl_fluid_coll_cross_exchange) of num_species species that all
// collide, Newtonian or special relativistic, on random states times a Jacobian that differs from
// node to node: at every node the closure of the pair matrices of the states (and the Greene
// exchange of Newtonian pairs), the opposite gains of the pairs (the total momentum and energy),
// Q = R^0 - v . R, the production of the entropy, and the steps of gkyl_fluid_coll_cross_advance
// over dt and 2 dt, whose changes per unit time extrapolate to the exchange: the states span six
// decades of the temperature, and with them the rates, so dt is small against the fastest rate
// (1e5 here) and the extrapolation is checked to its error (dt rate)^2 and to the round-off of
// the difference of the states over dt.
static void
test_exchange_fields(int cdim, int num_species, bool is_sr)
{
  int cells[3] = {3, 2, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 4.0, 1.5};
  double coef_all[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {
    {0.0, 2.5, 0.8}, {2.5, 0.0, 1.7}, {0.8, 1.7, 0.0}
  };
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_setup set =
    test_setup_new(cdim, num_species, is_sr, mass, coef_all, local_ext.volume, false);
  const struct gkyl_fluid_coll_cross *up = set.up;
  int nn = up->num_nodes;
  unsigned seed = 91u + 7u * cdim + 3u * num_species + (is_sr ? 1u : 0u);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, nn, local_ext.volume);
  gkyl_array_clear(jacob, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *jacob_d = gkyl_array_fetch(jacob, gkyl_range_idx(&local, iter.idx));
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = 0.5 + 2.0 * test_rand(&seed);
    }
  }
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid_step[2][GKYL_MAX_SPECIES];
  struct gkyl_array *exch[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    fluid[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_step[0][s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_step[1][s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    exch[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(fluid[s], 0.0);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *fluid_d = gkyl_array_fetch(fluid[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob, loc);
      double nodal[5][FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double state[5];
        test_random_state(up, s, &seed, is_sr ? 1.0 : 0.3, state);
        for (int c = 0; c < 5; ++c) {
          nodal[c][q] = jacob_d[q] * state[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        up->conf_to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    gkyl_array_copy(fluid_step[0][s], fluid[s]);
    gkyl_array_copy(fluid_step[1][s], fluid[s]);
  }
  gkyl_fluid_coll_cross_exchange(
    up, &local, jacob, (const struct gkyl_array *const *)fluid, (struct gkyl_array *const *)exch
  );
  // the steps over dt and 2 dt, small against every rate of the states
  double dt = 1.0e-9;
  gkyl_fluid_coll_cross_advance(up, &local, dt, jacob, fluid_step[0]);
  gkyl_fluid_coll_cross_advance(up, &local, 2.0 * dt, jacob, fluid_step[1]);

  double err_closure = 0.0, err_cons = 0.0, err_heat = 0.0, err_step = 0.0, min_prod = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    double nodal[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    double nodal_step[2][GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    double nodal_exch[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
    for (int s = 0; s < num_species; ++s) {
      const double *fluid_d = gkyl_array_cfetch(fluid[s], loc);
      const double *exch_d = gkyl_array_cfetch(exch[s], loc);
      for (int c = 0; c < 5; ++c) {
        up->conf_to_nodal(&fluid_d[c * nn], nodal[s][c]);
        up->conf_to_nodal(&exch_d[c * nn], nodal_exch[s][c]);
        for (int k = 0; k < 2; ++k) {
          const double *step_d = gkyl_array_cfetch(fluid_step[k][s], loc);
          up->conf_to_nodal(&step_d[c * nn], nodal_step[k][s][c]);
        }
      }
    }
    // The exchange of the closure at every node of the cell, the largest gain of a pair and the
    // largest state (physical) in the cell: the round-off of the modal coefficients is of their
    // order at every node.
    struct fluid_coll_cross_node_species sp_all[FLUID_COLL_CROSS_MAX_NODES][GKYL_MAX_SPECIES];
    double ref_all[FLUID_COLL_CROSS_MAX_NODES][GKYL_MAX_SPECIES][4], scale = 0.0;
    double state_mag = 0.0;
    for (int q = 0; q < nn; ++q) {
      struct fluid_coll_cross_node_species *sp = sp_all[q];
      double(*ref)[4] = ref_all[q];
      for (int s = 0; s < num_species; ++s) {
        double state[5];
        for (int c = 0; c < 5; ++c) {
          state[c] = nodal[s][c][q] / jacob_d[q];
          state_mag = fmax(state_mag, fabs(nodal[s][c][q]));
        }
        sp[s] = test_species_at(up, s, state);
        for (int i = 0; i < 4; ++i) {
          ref[s][i] = 0.0;
        }
      }
      for (int a = 0; a < num_species; ++a) {
        for (int b = a + 1; b < num_species; ++b) {
          double lmat[4][4], gain[4];
          if (is_sr) {
            fluid_coll_cross_matrix_coulomb(coef_all[a][b], &sp[a], &sp[b], lmat);
            test_exchange(&sp[a], &sp[b], lmat, gain);
          } else {
            test_greene(coef_all[a][b], &sp[a], &sp[b], gain);
          }
          for (int i = 0; i < 4; ++i) {
            ref[a][i] += gain[i];
            ref[b][i] -= gain[i];
            scale = fmax(scale, fabs(gain[i]));
          }
        }
      }
    }
    for (int q = 0; q < nn; ++q) {
      const struct fluid_coll_cross_node_species *sp = sp_all[q];
      double(*ref)[4] = ref_all[q];
      double sum[4] = {0.0}, prod = 0.0, prod_scale = 0.0;
      for (int s = 0; s < num_species; ++s) {
        const double R[3] = {nodal_exch[s][0][q], nodal_exch[s][1][q], nodal_exch[s][2][q]};
        const double R0 = nodal_exch[s][3][q], Q = nodal_exch[s][4][q];
        err_closure = fmax(err_closure, fabs(R0 - ref[s][0]) / scale);
        double heat = R0;
        for (int i = 0; i < 3; ++i) {
          err_closure = fmax(err_closure, fabs(R[i] - ref[s][i + 1]) / scale);
          heat -= sp[s].four_vel[i + 1] / sp[s].four_vel[0] * R[i];
          sum[i + 1] += R[i];
        }
        sum[0] += R0;
        err_heat = fmax(err_heat, fabs(Q - heat) / scale);
        // the entropy production sum_s W_s Q_s/T_s
        prod += sp[s].four_vel[0] * Q / (sp[s].mass * sp[s].theta0);
        prod_scale += fabs(sp[s].four_vel[0] * Q / (sp[s].mass * sp[s].theta0));
        // the changes of the steps per unit time, extrapolated: [E or tau, M or S (3)], to the
        // error of the extrapolation and the round-off of the differences
        double allowed = 1.0e-6 * scale + 64.0 * DBL_EPSILON * state_mag / (jacob_d[q] * dt);
        for (int i = 0; i < 4; ++i) {
          int c = i == 0 ? 4 : i;
          double rate_dt = (nodal_step[0][s][c][q] - nodal[s][c][q]) / (jacob_d[q] * dt);
          double rate_2dt = (nodal_step[1][s][c][q] - nodal[s][c][q]) / (jacob_d[q] * 2.0 * dt);
          double rate = 2.0 * rate_dt - rate_2dt;
          double exch_i = i == 0 ? R0 : R[i - 1];
          err_step = fmax(err_step, fabs(rate - exch_i) / allowed);
        }
      }
      for (int i = 0; i < 4; ++i) {
        err_cons = fmax(err_cons, fabs(sum[i]) / scale);
      }
      min_prod = fmin(min_prod, prod / fmax(prod_scale, DBL_MIN));
    }
  }
  TEST_CHECK(err_closure < 1.0e-12);
  TEST_MSG("closure: largest error %.3e of the largest gain of a pair", err_closure);
  TEST_CHECK(err_cons < 1.0e-13);
  TEST_MSG("conservation: largest sum %.3e of the largest gain of a pair", err_cons);
  TEST_CHECK(err_heat < 1.0e-13);
  TEST_MSG("heat: largest error of Q %.3e", err_heat);
  TEST_CHECK(min_prod > -1.0e-12);
  TEST_MSG("entropy production: smallest %.3e of its magnitude", min_prod);
  TEST_CHECK(err_step < 1.0);
  TEST_MSG("steps over dt = %.1e and 2 dt: largest error %.3e of the allowed", dt, err_step);

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid_step[0][s]);
    gkyl_array_release(fluid_step[1][s]);
    gkyl_array_release(exch[s]);
  }
  gkyl_array_release(jacob);
  test_setup_release(&set);
}

static void
test_exchange_fields_newtonian_pair_1x(void)
{
  test_exchange_fields(1, 2, false);
}

static void
test_exchange_fields_newtonian_three_2x(void)
{
  test_exchange_fields(2, 3, false);
}

static void
test_exchange_fields_sr_pair_1x(void)
{
  test_exchange_fields(1, 2, true);
}

static void
test_exchange_fields_sr_three_2x(void)
{
  test_exchange_fields(2, 3, true);
}

// The solves of the linear step on systems with a known solution. The flows after the step are
// x_a = X + m_a 2^-s with integers X and m_a, the diagonal d_a and the couplings k_ab 2^(s_ab),
// s_ab <= s, have odd integers d_a and k_ab below 64: every term of the right-hand side
// d_a x_a + sum_b off_ab (x_a - x_b) and every sum of them is a multiple of 2^-s below 2^15, so
// the right-hand side is exact for s <= 32, and so are the flows before the step, rhs_a / d_a,
// to round-off. They are of order one at every stiffness, as in a step (a stiff step brings the
// flows together). The difference of a computed solution from x_a is its error, in units of the
// largest flow before the step. The factorization of the matrix itself is the comparison.
static void
test_greene_solve(void)
{
  unsigned seed = 4242u;
  for (int num = 2; num <= 6; ++num) {
    fluid_coll_cross_greene_solve_t solve = fluid_coll_cross_greene_solve(num);
    TEST_CHECK(
      solve == (num == 2 ? fluid_coll_cross_greene_solve_2 :
                num == 3 ? fluid_coll_cross_greene_solve_3 :
                           fluid_coll_cross_greene_solve_factor)
    );
    double err_max = 0.0, err_lu_max = 0.0;
    for (int trial = 0; trial < 330; ++trial) {
      int shift = trial % 33; // s
      double diag[GKYL_MAX_SPECIES], off[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
      double sol[GKYL_MAX_SPECIES], rhs[1][GKYL_MAX_SPECIES], flow_max = 0.0;
      double centre = floor(63.0 * test_rand(&seed)) - 31.0;
      for (int a = 0; a < num; ++a) {
        diag[a] = 1.0 + 2.0 * floor(32.0 * test_rand(&seed));
        sol[a] = centre + (floor(31.0 * test_rand(&seed)) - 15.0) * ldexp(1.0, -shift);
        off[a][a] = 0.0;
        for (int b = 0; b < a; ++b) {
          // a pair in five does not collide (every species keeps its diagonal)
          bool has_pair = test_rand(&seed) > 0.2;
          int pair_shift = (int)floor((shift + 1) * test_rand(&seed));
          double val = (1.0 + 2.0 * floor(32.0 * test_rand(&seed))) * ldexp(1.0, pair_shift);
          off[a][b] = has_pair ? val : 0.0;
          off[b][a] = off[a][b];
        }
      }
      for (int a = 0; a < num; ++a) {
        rhs[0][a] = diag[a] * sol[a];
        for (int b = 0; b < num; ++b) {
          rhs[0][a] += off[a][b] * (sol[a] - sol[b]);
        }
        flow_max = fmax(flow_max, fabs(rhs[0][a] / diag[a]));
      }
      // the factorization of the matrix, for comparison
      double mat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], lu[GKYL_MAX_SPECIES];
      for (int a = 0; a < num; ++a) {
        lu[a] = rhs[0][a];
        mat[a][a] = diag[a];
        for (int b = 0; b < num; ++b) {
          mat[a][a] += a != b ? off[a][b] : 0.0;
        }
        for (int b = 0; b < num; ++b) {
          mat[a][b] = a != b ? -off[a][b] : mat[a][a];
        }
      }
      for (int k = 0; k < num; ++k) {
        for (int i = k + 1; i < num; ++i) {
          mat[i][k] /= mat[k][k];
          for (int j = k + 1; j < num; ++j) {
            mat[i][j] -= mat[i][k] * mat[k][j];
          }
          lu[i] -= mat[i][k] * lu[k];
        }
      }
      for (int i = num - 1; i >= 0; --i) {
        for (int j = i + 1; j < num; ++j) {
          lu[i] -= mat[i][j] * lu[j];
        }
        lu[i] /= mat[i][i];
      }

      solve(num, diag, off, 1, rhs);
      for (int a = 0; a < num; ++a) {
        err_max = fmax(err_max, fabs(rhs[0][a] - sol[a]) / fmax(flow_max, 1.0));
        err_lu_max = fmax(err_lu_max, fabs(lu[a] - sol[a]) / fmax(flow_max, 1.0));
      }
    }
    // every solution is a mean of the flows before the step with non-negative weights: its error
    // is round-off of the largest of them, at every stiffness
    TEST_CHECK(err_max < 5.0e-15);
    TEST_MSG("%d species: largest error of the solve %g", num, err_max);
    // the factorization loses the digits of the stiffness
    TEST_CHECK(err_lu_max > 1.0e3 * err_max);
    TEST_MSG("%d species: largest error of the factorization %g", num, err_lu_max);
  }
}

// The updater with Newtonian species that all collide (the linear step).
static void
test_updater_greene(int cdim, int num_species)
{
  int cells[3] = {3, 2, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 16.0, 28.0, 44.0};
  double coef_all[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {
    {0.0, 2.5, 0.8, 1.3}, {2.5, 0.0, 40.0, 0.2}, {0.8, 40.0, 0.0, 7.0}, {1.3, 0.2, 7.0, 0.0}
  };

  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_setup set =
    test_setup_new(cdim, num_species, false, mass, coef_all, local_ext.volume, false);
  const struct gkyl_fluid_coll_cross *up = set.up;
  int nn = up->num_nodes;
  unsigned seed = 311u + cdim + 10u * num_species;
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, nn, local_ext.volume);
  gkyl_array_clear(jacob, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *jacob_d = gkyl_array_fetch(jacob, gkyl_range_idx(&local, iter.idx));
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = 0.5 + 2.0 * test_rand(&seed);
    }
  }
  // Random node values [n, u (3), vtsq] of every species, and the states times the Jacobian.
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid0[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    fluid[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid0[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(fluid[s], 0.0);
    gkyl_array_clear(set.prim[s], 0.0);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *fluid_d = gkyl_array_fetch(fluid[s], loc);
      double *prim_d = gkyl_array_fetch(set.prim[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob, loc);
      double nodal[5][FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double dens = 0.5 + test_rand(&seed);
        double vtsq = (0.2 + test_rand(&seed)) / mass[s];
        double flow_sq = 0.0;
        prim_d[q] = dens;
        prim_d[4 * nn + q] = vtsq;
        nodal[0][q] = jacob_d[q] * mass[s] * dens;
        for (int k = 0; k < 3; ++k) {
          double flow = test_rand(&seed) - 0.5;
          flow_sq += flow * flow;
          prim_d[(1 + k) * nn + q] = flow;
          nodal[1 + k][q] = jacob_d[q] * mass[s] * dens * flow;
        }
        nodal[4][q] = jacob_d[q] * mass[s] * dens * (0.5 * flow_sq + 1.5 * vtsq);
      }
      for (int c = 0; c < 5; ++c) {
        up->conf_to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    gkyl_array_copy(fluid0[s], fluid[s]);
  }

  // dt[0]: the backward-Euler equations; dt[1]: a common flow and temperature.
  double dt[2] = {0.7, 1.0e12};
  for (int trial = 0; trial < 2; ++trial) {
    for (int s = 0; s < num_species; ++s) {
      gkyl_array_copy(fluid[s], fluid0[s]);
    }
    gkyl_fluid_coll_cross_advance(up, &local, dt[trial], jacob, fluid);

    double err_eqn = 0.0, err_ratio = 0.0, err_relax = 0.0, err_total = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      const double *jacob_d = gkyl_array_cfetch(jacob, loc);
      for (int q = 0; q < nn; ++q) {
        // node values before and after the step, and the totals of [M (3), E] over the species
        double dens[GKYL_MAX_SPECIES], flow0[GKYL_MAX_SPECIES][3], flow[GKYL_MAX_SPECIES][3];
        double temp0[GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
        double total[4] = {0.0}, total_mag[4] = {0.0};
        for (int s = 0; s < num_species; ++s) {
          const double *prim_d = gkyl_array_cfetch(set.prim[s], loc);
          const double *fluid_d = gkyl_array_cfetch(fluid[s], loc);
          const double *fluid0_d = gkyl_array_cfetch(fluid0[s], loc);
          double nodal[5][FLUID_COLL_CROSS_MAX_NODES], nodal0[5][FLUID_COLL_CROSS_MAX_NODES];
          for (int c = 0; c < 5; ++c) {
            up->conf_to_nodal(&fluid_d[c * nn], nodal[c]);
            up->conf_to_nodal(&fluid0_d[c * nn], nodal0[c]);
          }
          dens[s] = prim_d[q];
          temp0[s] = mass[s] * prim_d[4 * nn + q];
          double rho = mass[s] * dens[s], flow_sq = 0.0;
          for (int k = 0; k < 3; ++k) {
            flow0[s][k] = prim_d[(1 + k) * nn + q];
            flow[s][k] = nodal[1 + k][q] / (jacob_d[q] * rho);
            flow_sq += flow[s][k] * flow[s][k];
          }
          temp[s] = (nodal[4][q] / jacob_d[q] - 0.5 * rho * flow_sq) / (1.5 * dens[s]);
          for (int c = 0; c < 4; ++c) {
            total[c] += nodal[1 + c][q] - nodal0[1 + c][q];
            total_mag[c] += fabs(nodal0[1 + c][q]);
          }
        }
        for (int c = 0; c < 4; ++c) {
          err_total = fmax(err_total, fabs(total[c]) / total_mag[c]);
        }
        for (int s = 0; s < num_species; ++s) {
          const double *ratio_d = gkyl_array_cfetch(set.temp_ratio[s], loc);
          err_ratio = fmax(err_ratio, fabs(ratio_d[q] * temp[s] / temp0[s] - 1.0));
          // the equations of the species, in units of the largest of their terms
          double rho = mass[s] * dens[s], step_sq = 0.0;
          double heat_res = 1.5 * dens[s] * (temp[s] - temp0[s]);
          double heat_mag = 1.5 * dens[s] * (temp[s] + temp0[s]);
          for (int k = 0; k < 3; ++k) {
            double step = flow[s][k] - flow0[s][k];
            step_sq += step * step;
            double mom_res = rho * step, mom_mag = rho * (fabs(flow[s][k]) + fabs(flow0[s][k]));
            for (int r = 0; r < num_species; ++r) {
              if (r != s) {
                double rate = dt[trial] * coef_all[s][r];
                mom_res -= rate * (flow[r][k] - flow[s][k]);
                mom_mag += rate * (fabs(flow[r][k]) + fabs(flow[s][k]));
              }
            }
            err_eqn = fmax(err_eqn, fabs(mom_res) / mom_mag);
            err_relax = fmax(err_relax, fabs(flow[s][k] - flow[0][k]));
          }
          heat_res -= 0.5 * rho * step_sq;
          for (int r = 0; r < num_species; ++r) {
            if (r != s) {
              double rate = dt[trial] * coef_all[s][r] / (mass[s] + mass[r]);
              double du_sq = 0.0;
              for (int k = 0; k < 3; ++k) {
                du_sq += (flow[r][k] - flow[s][k]) * (flow[r][k] - flow[s][k]);
              }
              heat_res -= rate * (3.0 * (temp[r] - temp[s]) + mass[r] * du_sq);
              heat_mag += rate * (3.0 * (temp[r] + temp[s]) + mass[r] * du_sq);
            }
          }
          err_eqn = fmax(err_eqn, fabs(heat_res) / heat_mag);
          err_relax = fmax(err_relax, fabs(temp[s] - temp[0]) / temp[0]);
        }
      }
    }
    TEST_CHECK(err_eqn < 1.0e-12);
    TEST_MSG("dt = %g: largest residual of the backward-Euler equations %g", dt[trial], err_eqn);
    TEST_CHECK(err_total < 1.0e-13);
    TEST_MSG("dt = %g: largest change of a total over the species %g", dt[trial], err_total);

    // The gains of each species from each partner, from the node values after the step.
    struct gkyl_array *prim_new[GKYL_MAX_SPECIES], *transfer[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      prim_new[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
      transfer[s] = gkyl_array_new(GKYL_DOUBLE, 4 * (num_species - 1), local_ext.volume);
      gkyl_array_clear(prim_new[s], 0.0);
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local, iter.idx);
        const double *jacob_d = gkyl_array_cfetch(jacob, loc);
        const double *fluid_d = gkyl_array_cfetch(fluid[s], loc);
        double *prim_d = gkyl_array_fetch(prim_new[s], loc);
        double nodal[5][FLUID_COLL_CROSS_MAX_NODES];
        for (int c = 0; c < 5; ++c) {
          up->conf_to_nodal(&fluid_d[c * nn], nodal[c]);
        }
        for (int q = 0; q < nn; ++q) {
          double rho = nodal[0][q] / jacob_d[q], flow_sq = 0.0;
          prim_d[q] = rho / mass[s];
          for (int k = 0; k < 3; ++k) {
            prim_d[(1 + k) * nn + q] = nodal[1 + k][q] / nodal[0][q];
            flow_sq += prim_d[(1 + k) * nn + q] * prim_d[(1 + k) * nn + q];
          }
          prim_d[4 * nn + q] = (nodal[4][q] / jacob_d[q] - 0.5 * rho * flow_sq) / (1.5 * rho);
        }
      }
    }
    gkyl_fluid_coll_cross_transfer(
      up, &local, dt[trial], jacob, (const struct gkyl_array *const *)prim_new, transfer
    );
    double err_pair = 0.0, err_sum = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      for (int s = 0; s < num_species; ++s) {
        const double *transfer_d = gkyl_array_cfetch(transfer[s], loc);
        const double *fluid_d = gkyl_array_cfetch(fluid[s], loc);
        const double *fluid0_d = gkyl_array_cfetch(fluid0[s], loc);
        for (int c = 0; c < 4; ++c) {
          // the cell average of the change of the species: the mean of its node values
          double nodal[FLUID_COLL_CROSS_MAX_NODES], nodal0[FLUID_COLL_CROSS_MAX_NODES];
          up->conf_to_nodal(&fluid_d[(1 + c) * nn], nodal);
          up->conf_to_nodal(&fluid0_d[(1 + c) * nn], nodal0);
          double change = 0.0, sum = 0.0, mag = 0.0;
          for (int q = 0; q < nn; ++q) {
            change += (nodal[q] - nodal0[q]) / nn;
          }
          for (int i = 0; i < num_species - 1; ++i) {
            // the partners of s are the other species in order; s is partner back of r
            int r = i < s ? i : i + 1, back = s < r ? s : s - 1;
            const double *other_d = gkyl_array_cfetch(transfer[r], loc);
            sum += transfer_d[4 * i + c];
            mag += fabs(transfer_d[4 * i + c]);
            err_pair = fmax(
              err_pair, fabs(transfer_d[4 * i + c] + other_d[4 * back + c]) /
                          fmax(fabs(transfer_d[4 * i + c]), DBL_MIN)
            );
          }
          err_sum = fmax(err_sum, fabs(sum - change) / mag);
        }
      }
    }
    // The gains from the averages of the source solve of the fluid-EM coupling are the same for the
    // flows and temperatures after the step as averages and no variance.
    struct gkyl_array *avg[GKYL_MAX_SPECIES], *transfer_avg[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      avg[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
      transfer_avg[s] = gkyl_array_new(GKYL_DOUBLE, 4 * (num_species - 1), local_ext.volume);
      gkyl_array_clear(avg[s], 0.0);
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local, iter.idx);
        const double *prim_d = gkyl_array_cfetch(prim_new[s], loc);
        double *avg_d = gkyl_array_fetch(avg[s], loc);
        for (int q = 0; q < nn; ++q) {
          for (int k = 0; k < 3; ++k) {
            avg_d[5 * q + k] = prim_d[(1 + k) * nn + q];
          }
          avg_d[5 * q + 4] = 1.5 * prim_d[q] * mass[s] * prim_d[4 * nn + q];
        }
      }
    }
    gkyl_fluid_coll_cross_transfer_avg(
      up, &local, dt[trial], jacob, (const struct gkyl_array *const *)prim_new,
      (const struct gkyl_array *const *)avg, transfer_avg
    );
    double err_avg = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      for (int s = 0; s < num_species; ++s) {
        const double *transfer_d = gkyl_array_cfetch(transfer[s], loc);
        const double *transfer_avg_d = gkyl_array_cfetch(transfer_avg[s], loc);
        for (int i = 0; i < num_species - 1; ++i) {
          double mag = 0.0, diff = 0.0;
          for (int c = 0; c < 4; ++c) {
            mag = fmax(mag, fabs(transfer_d[4 * i + c]));
            diff = fmax(diff, fabs(transfer_avg_d[4 * i + c] - transfer_d[4 * i + c]));
          }
          err_avg = fmax(err_avg, diff / mag);
        }
      }
    }
    TEST_CHECK(trial == 1 || err_avg < 1.0e-12);
    TEST_MSG("dt = %g: largest difference of the gains from the averages %g", dt[trial], err_avg);
    for (int s = 0; s < num_species; ++s) {
      gkyl_array_release(avg[s]);
      gkyl_array_release(transfer_avg[s]);
    }

    // The gains are formed from the differences of the flows and of the temperatures after the
    // step, whose relative round-off grows with dt times the exchange rates: checked at the
    // first dt.
    TEST_CHECK(trial == 1 || err_pair < 1.0e-13);
    TEST_MSG("dt = %g: largest sum of the two gains of a pair %g", dt[trial], err_pair);
    TEST_CHECK(trial == 1 || err_sum < 1.0e-11);
    TEST_MSG("dt = %g: largest difference of the gains and the change %g", dt[trial], err_sum);
    for (int s = 0; s < num_species; ++s) {
      gkyl_array_release(prim_new[s]);
      gkyl_array_release(transfer[s]);
    }
    TEST_CHECK(err_ratio < 1.0e-10);
    TEST_MSG("dt = %g: largest error of the temperature ratios %g", dt[trial], err_ratio);
    if (trial == 1) {
      TEST_CHECK(err_relax < 1.0e-9);
      TEST_MSG("largest spread of the flows and temperatures at a large dt %g", err_relax);
    }
  }

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid0[s]);
  }
  gkyl_array_release(jacob);
  test_setup_release(&set);
}

static void
test_updater_greene_two_1x(void)
{
  test_updater_greene(1, 2);
}

static void
test_updater_greene_three_2x(void)
{
  test_updater_greene(2, 3);
}

static void
test_updater_greene_four_1x(void)
{
  test_updater_greene(1, 4);
}

#ifdef GKYL_HAVE_CUDA

// The largest difference between the states of the species on the host and on the device, in
// units of the largest coefficient of the cell over the species.
static double
test_device_diff(
  int num_species, const struct gkyl_range *range, struct gkyl_array *const fluid_ho[],
  struct gkyl_array *const fluid_dev[]
)
{
  struct gkyl_array *fluid_back[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    fluid_back[s] = gkyl_array_new(GKYL_DOUBLE, fluid_ho[s]->ncomp, fluid_ho[s]->size);
    gkyl_array_copy(fluid_back[s], fluid_dev[s]);
  }
  double max_diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    double mag = 0.0;
    for (int s = 0; s < num_species; ++s) {
      const double *ho_d = gkyl_array_cfetch(fluid_ho[s], loc);
      for (int k = 0; k < fluid_ho[s]->ncomp; ++k) {
        mag = fmax(mag, fabs(ho_d[k]));
      }
    }
    for (int s = 0; s < num_species; ++s) {
      const double *ho_d = gkyl_array_cfetch(fluid_ho[s], loc);
      const double *back_d = gkyl_array_cfetch(fluid_back[s], loc);
      for (int k = 0; k < fluid_ho[s]->ncomp; ++k) {
        max_diff = fmax(max_diff, fabs(ho_d[k] - back_d[k]) / mag);
      }
    }
  }
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(fluid_back[s]);
  }
  return max_diff;
}

// The updater on the device against the host: three special relativistic species that all
// collide with each other (the Synge gas, RC, the Synge gas; the Newton step), random states
// times a Jacobian that differs from node to node; the step, its temperature ratios, and a
// further iteration of the step with the pair matrices at the states the step gave. The node
// solve stops at a relative tolerance of 1e-9 on the thermal energy density, and the two results
// can stop one Newton step apart. The linear step of the Greene closure on the device is tested
// in ctest_pkpm_coll_cross.c.
static void
test_device(int cdim)
{
  bool is_sr = true;
  int num_species = 3, cells[3] = {4, 3, 2};
  double mass[GKYL_MAX_SPECIES] = {1.0, 4.0, 0.5};
  double coef[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {
    {0.0, 2.5, 0.8}, {2.5, 0.0, 1.7}, {0.8, 1.7, 0.0}
  };

  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_setup set_ho =
    test_setup_new(cdim, num_species, is_sr, mass, coef, local_ext.volume, false);
  struct test_setup set_dev =
    test_setup_new(cdim, num_species, is_sr, mass, coef, local_ext.volume, true);
  struct gkyl_fluid_coll_cross *up_ho = set_ho.up, *up_dev = set_dev.up;

  int nn = up_ho->num_nodes;
  unsigned seed = 4711u + cdim;
  struct gkyl_array *jacob_ho = gkyl_array_new(GKYL_DOUBLE, nn, local_ext.volume);
  struct gkyl_array *jacob_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, nn, local_ext.volume);
  gkyl_array_clear(jacob_ho, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *jacob_d = gkyl_array_fetch(jacob_ho, gkyl_range_idx(&local, iter.idx));
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = 0.5 + 2.0 * test_rand(&seed);
    }
  }
  gkyl_array_copy(jacob_dev, jacob_ho);

  // States before the step (old), after it (fluid) and after a further iteration (iter).
  struct gkyl_array *old_ho[GKYL_MAX_SPECIES], *old_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *fluid_ho[GKYL_MAX_SPECIES], *fluid_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *iter_ho[GKYL_MAX_SPECIES], *iter_dev[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    old_ho[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_ho[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    iter_ho[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    old_dev[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    fluid_dev[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    iter_dev[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nn, local_ext.volume);
    gkyl_array_clear(old_ho[s], 0.0);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      double *old_d = gkyl_array_fetch(old_ho[s], loc);
      const double *jacob_d = gkyl_array_cfetch(jacob_ho, loc);
      double nodal[5][FLUID_COLL_CROSS_MAX_NODES];
      for (int q = 0; q < nn; ++q) {
        double state[5];
        test_random_state(up_ho, s, &seed, 1.0, state);
        for (int c = 0; c < 5; ++c) {
          nodal[c][q] = jacob_d[q] * state[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        up_ho->conf_to_modal(nodal[c], &old_d[c * nn]);
      }
    }
    gkyl_array_copy(old_dev[s], old_ho[s]);
    gkyl_array_copy(fluid_ho[s], old_ho[s]);
    gkyl_array_copy(fluid_dev[s], old_dev[s]);
    gkyl_array_copy(iter_ho[s], old_ho[s]);
    gkyl_array_copy(iter_dev[s], old_dev[s]);
  }

  double dt = 0.7;
  gkyl_fluid_coll_cross_advance(up_ho, &local, dt, jacob_ho, fluid_ho);
  gkyl_fluid_coll_cross_advance(up_dev, &local, dt, jacob_dev, fluid_dev);
  double diff = test_device_diff(num_species, &local, fluid_ho, fluid_dev);
  TEST_CHECK(diff < 1.0e-8);
  TEST_MSG("step: device against host %.3e of the largest coefficient of a cell", diff);
  diff = test_device_diff(num_species, &local, set_ho.temp_ratio, set_dev.temp_ratio);
  TEST_CHECK(diff < 1.0e-8);
  TEST_MSG("temperature ratios: device against host %.3e", diff);

  // A further iteration, both with the pair matrices at the states of the host step.
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_copy(fluid_dev[s], fluid_ho[s]);
  }
  gkyl_fluid_coll_cross_advance_at(up_ho, &local, dt, jacob_ho, fluid_ho, iter_ho);
  gkyl_fluid_coll_cross_advance_at(up_dev, &local, dt, jacob_dev, fluid_dev, iter_dev);
  diff = test_device_diff(num_species, &local, iter_ho, iter_dev);
  TEST_CHECK(diff < 1.0e-8);
  TEST_MSG("further iteration: device against host %.3e of the largest coefficient", diff);

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(old_ho[s]);
    gkyl_array_release(old_dev[s]);
    gkyl_array_release(fluid_ho[s]);
    gkyl_array_release(fluid_dev[s]);
    gkyl_array_release(iter_ho[s]);
    gkyl_array_release(iter_dev[s]);
  }
  gkyl_array_release(jacob_ho);
  gkyl_array_release(jacob_dev);
  test_setup_release(&set_ho);
  test_setup_release(&set_dev);
}

static void
test_device_sr_1x(void)
{
  test_device(1);
}

static void
test_device_sr_2x(void)
{
  test_device(2);
}

static void
test_device_sr_3x(void)
{
  test_device(3);
}

#endif

TEST_LIST = {
  {"greene_matrix", test_greene_matrix},
  {"coulomb_matrix", test_coulomb_matrix},
  {"coulomb_newtonian_limit", test_coulomb_newtonian_limit},
  {"coulomb_cold_beams", test_coulomb_cold_beams},
  {"node_solve_newtonian_pair", test_node_solve_newtonian_pair},
  {"node_solve_newtonian_three", test_node_solve_newtonian_three},
  {"node_solve_sr_pair", test_node_solve_sr_pair},
  {"node_solve_sr_three", test_node_solve_sr_three},
  {"updater_sr_1x", test_updater_sr_1x},
  {"updater_sr_2x", test_updater_sr_2x},
  {"exchange_fields_newtonian_pair_1x", test_exchange_fields_newtonian_pair_1x},
  {"exchange_fields_newtonian_three_2x", test_exchange_fields_newtonian_three_2x},
  {"exchange_fields_sr_pair_1x", test_exchange_fields_sr_pair_1x},
  {"exchange_fields_sr_three_2x", test_exchange_fields_sr_three_2x},
  {"greene_solve", test_greene_solve},
  {"updater_greene_two_1x", test_updater_greene_two_1x},
  {"updater_greene_three_2x", test_updater_greene_three_2x},
  {"updater_greene_four_1x", test_updater_greene_four_1x},
#ifdef GKYL_HAVE_CUDA
  {"device_sr_1x", test_device_sr_1x},
  {"device_sr_2x", test_device_sr_2x},
  {"device_sr_3x", test_device_sr_3x},
#endif
  {NULL, NULL}
};
