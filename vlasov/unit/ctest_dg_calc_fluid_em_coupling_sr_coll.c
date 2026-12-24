// Tests of the locally implicit fluid-Maxwell source update with Coulomb collisions among special
// relativistic species (fluid_em_coupling_sr_coll_node_solve and _node_split_step, the kernels
// fluid_em_coupling_sr_coll_<c>x_ser_p1 and their steps; the RC and Synge gases; two to four
// species, relativistic or with a Newtonian one outside the pairs):
//   * the species energies and eps0 |E|^2/2 exchange to round-off of the total energy from
//     nu dt = 1e-2 to 1e3, with and without a magnetic field, and every new state is a state; with
//     B = 0 and a neutral plasma the total momentum is kept to round-off;
//   * without a field the entropy of a drifting pair of unequal temperatures never falls, and stiff
//     steps take the pair to its equilibrium (one velocity, one temperature) also when it moves,
//     each step of 1e3 times its slowest rate leaving at most 0.4 of the departure (about v^2/2);
//   * closed steps with a dynamic field keep the energy and never lower the entropy beyond
//     round-off, from omega_p dt ~ 0.4 to 40 and nu dt = 1e-2 to 1e3 (and the two steps of the
//     review of the solve that lowered it);
//   * the solve does not depend on the order of the species or of the pairs, also where rates are
//     equal (the two orders of the four identical species of the review give one field);
//   * the step is time centred: the difference of one step dt and two of dt/2 falls as dt^3;
//   * the source step of the split: the start (dt_old = 0) without a force is the solve, and with
//     one it differs from the solve of the run by dt^2; equal steps with the share of the run differ
//     from the solve of the run by h^3; forced equilibria (one four-velocity and temperature of the
//     pairs) go from X* offset by the step before to X* offset by the step after for any steps and
//     stiffness, with the work of the kicks the change of the energy of the offsets, the share of
//     the kick after the projector of the step times F (whose columns sum to 0: the friction keeps
//     the momentum), and the step of the output has X* as its mean and writes no projector;
//   * the kernels (1x, 2x, 3x) return at every node the result of the node solve (and of the node
//     step), keep D and B, and give the states of a mapped grid the result times the Jacobian.
//   * cold boosted pairs (W^2/Theta to 1e12) converge to the precision of their states, keep the
//     energy and leave states; the kernel counts the nodes whose solve fails, which keep their
//     states;
//   * the time mean of E over the solve that the step returns gives the work of a known current
//     to round-off of the total energy, also where the solve takes the step in parts.
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_fluid_em_coupling_sr_coll_kernels.h>
#include <gkyl_fluid_em_coupling_sr_coll_node.h>
#include <gkyl_wv_sr_euler.h>

// Deterministic pseudo-random number in (-1, 1).
static double
node_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return 2.0 * ((*seed >> 8) / 16777216.0) - 1.0;
}

// The equations of state of the tests: RC, and the Synge gas in three velocity dimensions.
static struct sr_euler_eos
sr_coll_test_eos(int i)
{
  return i == 0 ? sr_euler_eos_init(WV_SR_EULER_EOS_RC, 5.0 / 3.0, 3) :
                  sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 5.0 / 3.0, 3);
}

// A node of the tests: the species, their pairs (every pair of relativistic species) and the
// field.
struct sr_coll_test_node {
  int ns, np;
  double mass[4], qbym[4], rho[4], energy[4], M[12], E[3], B[3];
  bool is_sr[4];
  struct sr_euler_eos eos[4];
  int pair[6][2];
  double coef[6];
  double wshare; // the work of the share of the last split step (sr_coll_test_split_step)
};

// Temperature and four-velocity of a relativistic state [D, S, tau] (Theta 0: not a state).
static double
sr_coll_test_theta(
  const struct sr_euler_eos *eos, double rho, const double *M, double tau, double u[3]
)
{
  double q[5] = {rho, M[0], M[1], M[2], tau};
  struct sr_euler_prim prim;
  sr_euler_prim_vars(eos, q, &prim);
  for (int c = 0; c < 3; ++c) {
    u[c] = prim.u[c];
  }
  return prim.theta;
}

// Random species: rest-frame densities and temperatures (Theta from 1e-3 to 3), four-velocities up
// to 1.5 c; the Newtonian species (mixed) is the last. With is_neutral the charge of the last
// species neutralizes the others.
static void
sr_coll_test_species(
  struct sr_coll_test_node *nd, int ns, bool mixed, bool is_neutral, struct sr_euler_eos eos,
  unsigned *seed
)
{
  nd->ns = ns;
  nd->np = 0;
  double qD = 0.0;
  for (int s = 0; s < ns; ++s) {
    nd->is_sr[s] = !(mixed && s == ns - 1);
    nd->eos[s] = eos;
    nd->mass[s] = s % 2 == 0 ? 1.0 : 1.0 + 3.0 * (1.0 + node_rand(seed));
    nd->qbym[s] = (s % 2 == 0 ? -1.0 : 1.0) / nd->mass[s];
    double u[3] = {1.5 * node_rand(seed), 1.5 * node_rand(seed), 1.5 * node_rand(seed)};
    double n0 = 1.0 + 0.5 * node_rand(seed);
    if (nd->is_sr[s]) {
      double theta = pow(10.0, -3.0 + 1.75 * (1.0 + node_rand(seed)));
      double q[5];
      sr_euler_cons_vars(&eos, n0 * nd->mass[s], theta, u, q);
      nd->rho[s] = q[0];
      nd->energy[s] = q[4];
      for (int c = 0; c < 3; ++c) {
        nd->M[3 * s + c] = q[1 + c];
      }
    } else {
      nd->rho[s] = n0 * nd->mass[s];
      nd->energy[s] = 0.0;
      for (int c = 0; c < 3; ++c) {
        nd->M[3 * s + c] = nd->rho[s] * 0.3 * u[c];
      }
    }
    if (s < ns - 1) {
      qD += nd->qbym[s] * nd->rho[s];
    }
  }
  if (is_neutral) {
    nd->qbym[ns - 1] = -qD / nd->rho[ns - 1];
  }
  for (int a = 0; a < ns; ++a) {
    for (int b = a + 1; b < ns; ++b) {
      if (nd->is_sr[a] && nd->is_sr[b]) {
        nd->pair[nd->np][0] = a;
        nd->pair[nd->np][1] = b;
        nd->coef[nd->np++] = 1.0;
      }
    }
  }
}

// The coefficients kappa of the pairs for the largest rate (of a motion or an equilibration) rate
// at the start of the node, or with is_slowest for the smallest: the heating of a cold species
// may be faster than its friction by orders of magnitude.
static void
sr_coll_test_scale(struct sr_coll_test_node *nd, double rate, bool is_slowest)
{
  struct fluid_em_coupling_sr_coll_node node;
  double w0[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER], accel[12] = {0.0}, force[12] = {0.0};
  node.dt_share = 1.0;
  node.sigma = 0.0;
  double rate_ref = fluid_em_coupling_sr_coll_node_init(
    &node, nd->ns, nd->mass, nd->qbym, nd->is_sr, nd->eos, nd->rho, nd->energy, accel, nd->np,
    (const int(*)[2])nd->pair, nd->coef, force, NULL, nd->M, nd->E, w0
  );
  if (is_slowest) {
    // (the motion of the centre of mass, and those of species that do not collide, have rate 0)
    for (int k = 0; k < node.sm.mot.num; ++k) {
      rate_ref = node.sm.mot.rate[k] > 1.0e-12 * rate_ref ? fmin(rate_ref, node.sm.mot.rate[k]) :
                                                            rate_ref;
    }
    for (int s = 0; s < nd->ns; ++s) {
      rate_ref = node.sp[s].is_coll ? fmin(rate_ref, node.sp[s].rate_T) : rate_ref;
    }
  }
  for (int p = 0; p < nd->np; ++p) {
    nd->coef[p] *= rate / rate_ref;
  }
}

// One step of a node (no applied acceleration, force, current or layer); returns the result of
// the solve. denergy: the energy change of each species.
static int
sr_coll_test_step(
  struct sr_coll_test_node *nd, double eps0, bool is_field_static, double dt, double *denergy
)
{
  double accel[12] = {0.0}, force[12] = {0.0}, zero[3] = {0.0, 0.0, 0.0};
  double share[4][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  int it = fluid_em_coupling_sr_coll_node_solve(
    nd->ns, nd->mass, nd->qbym, nd->is_sr, nd->eos, eps0, is_field_static, dt, dt, 0.0, nd->rho,
    nd->energy, accel, nd->np, (const int(*)[2])nd->pair, nd->coef, force, zero, nd->B, zero, nd->M,
    nd->E, denergy, share
  );
  for (int s = 0; s < nd->ns; ++s) {
    nd->energy[s] += nd->is_sr[s] ? denergy[s] : 0.0;
  }
  return it;
}

// The node solve from nu dt = 1e-2 to 1e3: energy exchange with the field, admissibility, and
// the total momentum of a neutral plasma without a magnetic field.
static void
test_sr_coll_node_solve(void)
{
  double rate_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3}, gyro_dt[3] = {0.0, 1.0, 30.0};
  double eps0 = 1.3, dt = 0.37;
  unsigned seed = 2029u;
  double max_energy = 0.0, max_mom = 0.0;
  int num_fail = 0, num_bad = 0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int ns = 2; ns <= 4; ++ns) {
      for (int ir = 0; ir < 4; ++ir) {
        for (int ig = 0; ig < 3; ++ig) {
          for (int mixed = 0; mixed < (ns > 2 ? 2 : 1); ++mixed) {
            struct sr_coll_test_node nd;
            sr_coll_test_species(&nd, ns, mixed, ig == 0, sr_coll_test_eos(ie), &seed);
            for (int c = 0; c < 3; ++c) {
              nd.E[c] = 0.7 * node_rand(&seed);
              nd.B[c] = gyro_dt[ig] / dt * node_rand(&seed);
            }
            sr_coll_test_scale(&nd, rate_dt[ir] / dt, false);
            double E_old[3], M_old[12], etot = 0.0, ptot = 0.0;
            for (int c = 0; c < 3; ++c) {
              E_old[c] = nd.E[c];
              etot += 0.5 * eps0 * nd.E[c] * nd.E[c];
            }
            for (int s = 0; s < ns; ++s) {
              for (int c = 0; c < 3; ++c) {
                M_old[3 * s + c] = nd.M[3 * s + c];
                ptot += fabs(nd.M[3 * s + c]);
                etot += nd.is_sr[s] ? 0.0 : 0.5 * nd.M[3 * s + c] * nd.M[3 * s + c] / nd.rho[s];
              }
              etot += nd.is_sr[s] ? nd.energy[s] : 0.0;
            }
            double den[4];
            num_fail += sr_coll_test_step(&nd, eps0, false, dt, den) < 0;
            double de = 0.0, dp[3] = {0.0, 0.0, 0.0};
            for (int c = 0; c < 3; ++c) {
              de += 0.5 * eps0 * (nd.E[c] + E_old[c]) * (nd.E[c] - E_old[c]);
            }
            for (int s = 0; s < ns; ++s) {
              de += den[s];
              for (int c = 0; c < 3; ++c) {
                dp[c] += nd.M[3 * s + c] - M_old[3 * s + c];
              }
              double u[3];
              num_bad +=
                nd.is_sr[s] &&
                !(sr_coll_test_theta(&nd.eos[s], nd.rho[s], &nd.M[3 * s], nd.energy[s], u) > 0.0);
            }
            max_energy = fmax(max_energy, fabs(de) / etot);
            for (int c = 0; ig == 0 && c < 3; ++c) {
              max_mom = fmax(max_mom, fabs(dp[c]) / ptot);
            }
          }
        }
      }
    }
  }
  TEST_CHECK(num_fail == 0);
  TEST_MSG("solves that did not take the whole step: %d", num_fail);
  TEST_CHECK(num_bad == 0);
  TEST_MSG("new states that are not states: %d", num_bad);
  TEST_CHECK(max_energy < 1.0e-11);
  TEST_MSG("energy exchange error %.3e of the total energy", max_energy);
  TEST_CHECK(max_mom < 1.0e-13);
  TEST_MSG("change of the total momentum of a neutral plasma without B %.3e", max_mom);
}

// The relative four-velocity, the Theta (temperatures in units of the rest-mass energy of each
// species), the largest |u| and the entropy
// sum_s N_s (phi(Theta_s) + ln W_s) (up to a constant at fixed D) of a pair without a field.
static double
sr_coll_test_pair(const struct sr_coll_test_node *nd, double *du, double th[2], double *umax)
{
  double u[2][3], ent = 0.0;
  *umax = 0.0;
  for (int s = 0; s < 2; ++s) {
    th[s] = sr_coll_test_theta(&nd->eos[s], nd->rho[s], &nd->M[3 * s], nd->energy[s], u[s]);
    double u2 = u[s][0] * u[s][0] + u[s][1] * u[s][1] + u[s][2] * u[s][2];
    double dphi = sr_euler_eos_dphi(&nd->eos[s], 1.0, log(th[s]), th[s], th[s] - 1.0);
    ent += nd->rho[s] / nd->mass[s] * (dphi + 0.5 * log1p(u2));
    *umax = fmax(*umax, sqrt(u2));
  }
  *du = 0.0;
  for (int c = 0; c < 3; ++c) {
    *du += (u[0][c] - u[1][c]) * (u[0][c] - u[1][c]);
  }
  *du = sqrt(*du);
  return ent;
}

// Relaxation of a drifting pair of unequal temperatures without a field: the entropy never falls
// (to round-off), and steps of 1e3 times the slowest rate of the pair take it to its equilibrium of
// one velocity and one temperature geometrically. The first comes within 0.7 of it from the far
// start (u up to 2.6, T ratios up to 300); each next one leaves at most 0.4 of the departure. That
// is the part of order v^2 of a pair that moves at v, about v^2/2 of it: the velocities of a stiff
// step are those of its end to second order but for the heat at fixed momentum. Eight steps come
// within 1e-3. The equilibrium itself is kept exactly (test_sr_coll_split_eq).
static void
test_sr_coll_relax(void)
{
  double rate_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3};
  unsigned seed = 31u;
  const int num_steps = 8;
  double min_prod = DBL_MAX, max_first = 0.0, max_ratio = 0.0, max_last = 0.0, max_energy = 0.0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int ir = 0; ir < 4; ++ir) {
      for (int k = 0; k < 4; ++k) {
        struct sr_coll_test_node nd;
        sr_coll_test_species(&nd, 2, false, false, sr_coll_test_eos(ie), &seed);
        for (int s = 0; s < 2; ++s) {
          nd.qbym[s] = 0.0;
        }
        for (int c = 0; c < 3; ++c) {
          nd.E[c] = nd.B[c] = 0.0;
        }
        // the slowest rate of the node: every motion and equilibration is stiff at the largest step
        sr_coll_test_scale(&nd, rate_dt[ir], true);
        double du, th[2], umax, etot = nd.energy[0] + nd.energy[1];
        double ent = sr_coll_test_pair(&nd, &du, th, &umax);
        // the scales of the entropy production of a step: round-off of the entropy
        double ent_scale = 1.0e-12 * (nd.rho[0] / nd.mass[0] + nd.rho[1] / nd.mass[1]);
        const double u_scale = fmax(1.0, umax);
        double left_prev = 0.0;
        for (int step = 0; step < num_steps; ++step) {
          double den[2];
          sr_coll_test_step(&nd, 1.0, true, 1.0, den);
          double ent_new = sr_coll_test_pair(&nd, &du, th, &umax);
          max_energy = fmax(max_energy, fabs(den[0] + den[1]) / etot);
          min_prod = fmin(min_prod, (ent_new - ent) / ent_scale);
          if (ir == 3) {
            double T[2] = {nd.mass[0] * th[0], nd.mass[1] * th[1]};
            const double left = fmax(du / u_scale, fabs(T[0] - T[1]) / fmax(T[0], T[1]));
            if (step == 0) {
              max_first = fmax(max_first, left);
            } else if (left_prev > 1.0e-10) {
              max_ratio = fmax(max_ratio, left / left_prev);
            }
            if (step == num_steps - 1) {
              max_last = fmax(max_last, left);
            }
            left_prev = left;
          }
          ent = ent_new;
        }
      }
    }
  }
  TEST_CHECK(min_prod > -1.0);
  TEST_MSG("smallest entropy production of a step %.3e of round-off", min_prod);
  TEST_CHECK(max_first < 0.7 && max_ratio < 0.4 && max_last < 1.0e-3);
  TEST_MSG(
    "relative velocity (of max(1, |u|)) and temperature difference (relative) after one step of "
    "1e3 times the slowest rate %.3e, largest ratio of the next steps %.3e, after %d steps %.3e",
    max_first, max_ratio, num_steps, max_last
  );
  TEST_CHECK(max_energy < 1.0e-12);
  TEST_MSG("energy exchange error %.3e", max_energy);
}

// The entropy sum_s (D_s/m_s) (phi(Theta_s) + ln W_s) of the relativistic species of a node (up to a
// constant at fixed D), and the scale of its round-off: the sum of D_s/m_s (1 + W_s^2/Theta_s).
static double
sr_coll_test_entropy(const struct sr_coll_test_node *nd, double *scale)
{
  double ent = 0.0;
  *scale = 0.0;
  for (int s = 0; s < nd->ns; ++s) {
    if (nd->is_sr[s]) {
      double u[3];
      const double th =
        sr_coll_test_theta(&nd->eos[s], nd->rho[s], &nd->M[3 * s], nd->energy[s], u);
      const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
      const double dphi = sr_euler_eos_dphi(&nd->eos[s], 1.0, log(th), th, th - 1.0);
      ent += nd->rho[s] / nd->mass[s] * (dphi + 0.5 * log1p(u2));
      *scale += nd->rho[s] / nd->mass[s] * (2.0 + u2 / th);
    }
  }
  return ent;
}

// The total energy of a node: the species (the kinetic energy of a Newtonian one) and the field.
static double
sr_coll_test_energy(const struct sr_coll_test_node *nd, double eps0)
{
  double etot = 0.5 * eps0 * (nd->E[0] * nd->E[0] + nd->E[1] * nd->E[1] + nd->E[2] * nd->E[2]);
  for (int s = 0; s < nd->ns; ++s) {
    for (int c = 0; c < 3; ++c) {
      etot += nd->is_sr[s] ? 0.0 : 0.5 * nd->M[3 * s + c] * nd->M[3 * s + c] / nd->rho[s];
    }
    etot += nd->is_sr[s] ? nd->energy[s] : 0.0;
  }
  return etot;
}

// The entropy of closed steps with a dynamic field (no applied terms) never falls beyond its
// round-off, for steps that do and do not resolve the field and the collisions, and the energy is
// kept. The two steps of the review of the solve: a unit pair of charges -1 and +1 (Synge gases, D
// = m = eps0 = kappa = 1) from rest at Theta = 0.1 with E_x = 5 and B_z = 10, one step of 10, and
// drifting at u_x = +-0.5 at Theta = 1 with E_x = 10 and B_z = 1, one step of 100; then random
// nodes of two to four species, neutral or not, from omega_p dt ~ 0.4 to 40 and nu dt = 1e-2 to
// 1e3, with gyro-frequencies times the step up to 30, in steps of 0.37 and 37.
static void
test_sr_coll_entropy(void)
{
  int num_fail = 0, num_bad = 0;
  double min_prod = DBL_MAX, max_energy = 0.0;
  for (int ic = 0; ic < 2; ++ic) {
    struct sr_coll_test_node nd;
    nd.ns = 2;
    nd.np = 1;
    nd.pair[0][0] = 0;
    nd.pair[0][1] = 1;
    nd.coef[0] = 1.0;
    const double th = ic == 0 ? 0.1 : 1.0, ux = ic == 0 ? 0.0 : 0.5;
    for (int s = 0; s < 2; ++s) {
      nd.is_sr[s] = true;
      nd.eos[s] = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 5.0 / 3.0, 3);
      nd.mass[s] = 1.0;
      nd.qbym[s] = s == 0 ? -1.0 : 1.0;
      double u[3] = {s == 0 ? ux : -ux, 0.0, 0.0}, q[5];
      sr_euler_cons_vars(&nd.eos[s], 1.0 / sqrt(1.0 + ux * ux), th, u, q);
      nd.rho[s] = q[0];
      nd.energy[s] = q[4];
      for (int c = 0; c < 3; ++c) {
        nd.M[3 * s + c] = q[1 + c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      nd.E[c] = nd.B[c] = 0.0;
    }
    nd.E[0] = ic == 0 ? 5.0 : 10.0;
    nd.B[2] = ic == 0 ? 10.0 : 1.0;
    double scale, ent = sr_coll_test_entropy(&nd, &scale), etot = sr_coll_test_energy(&nd, 1.0);
    double den[2];
    num_fail += sr_coll_test_step(&nd, 1.0, false, ic == 0 ? 10.0 : 100.0, den) < 0;
    double scale1, ent1 = sr_coll_test_entropy(&nd, &scale1);
    min_prod = fmin(min_prod, (ent1 - ent) / (DBL_EPSILON * fmax(scale, scale1)));
    max_energy = fmax(max_energy, fabs(sr_coll_test_energy(&nd, 1.0) - etot) / etot);
    TEST_CHECK(ent1 > ent);
    TEST_MSG("step %d of the review: entropy change %.6e", ic, ent1 - ent);
  }
  double rate_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3}, gyro_dt[3] = {0.0, 1.0, 30.0};
  double eps0s[3] = {1.3, 1.3e-2, 1.3e-4}, dts[2] = {0.37, 37.0};
  unsigned seed = 4093u;
  for (int ie = 0; ie < 2; ++ie) {
    for (int ns = 2; ns <= 4; ++ns) {
      for (int ir = 0; ir < 4; ++ir) {
        for (int ig = 0; ig < 3; ++ig) {
          for (int ip = 0; ip < 3; ++ip) {
            for (int idt = 0; idt < 2; ++idt) {
              for (int neutral = 0; neutral < 2; ++neutral) {
                const double dt = dts[idt], eps0 = eps0s[ip];
                struct sr_coll_test_node nd;
                sr_coll_test_species(&nd, ns, false, neutral, sr_coll_test_eos(ie), &seed);
                for (int c = 0; c < 3; ++c) {
                  nd.E[c] = 0.7 * node_rand(&seed);
                  nd.B[c] = gyro_dt[ig] / dt * node_rand(&seed);
                }
                sr_coll_test_scale(&nd, rate_dt[ir] / dt, false);
                double scale, ent = sr_coll_test_entropy(&nd, &scale);
                const double etot = sr_coll_test_energy(&nd, eps0);
                double den[4];
                num_fail += sr_coll_test_step(&nd, eps0, false, dt, den) < 0;
                for (int s = 0; s < ns; ++s) {
                  double u[3];
                  num_bad +=
                    !(sr_coll_test_theta(&nd.eos[s], nd.rho[s], &nd.M[3 * s], nd.energy[s], u) > 0.0
                    );
                }
                double scale1, ent1 = sr_coll_test_entropy(&nd, &scale1);
                min_prod = fmin(min_prod, (ent1 - ent) / (DBL_EPSILON * fmax(scale, scale1)));
                max_energy = fmax(max_energy, fabs(sr_coll_test_energy(&nd, eps0) - etot) / etot);
              }
            }
          }
        }
      }
    }
  }
  TEST_CHECK(num_fail == 0);
  TEST_MSG("solves that did not take the whole step: %d", num_fail);
  TEST_CHECK(num_bad == 0);
  TEST_MSG("new states that are not states: %d", num_bad);
  TEST_CHECK(min_prod > -100.0);
  TEST_MSG("smallest entropy production of a step %.3e of round-off", min_prod);
  TEST_CHECK(max_energy < 1.0e-12);
  TEST_MSG("energy error %.3e of the total energy", max_energy);
}

// A node with its species relabelled (species i of out is species p[i] of in) and its pairs in the
// order ord, each with its two species swapped where swap is set.
static void
sr_coll_test_relabel(
  const struct sr_coll_test_node *in, const int *p, const int *ord, const bool *swap,
  struct sr_coll_test_node *out
)
{
  int q[4];
  *out = *in;
  for (int i = 0; i < in->ns; ++i) {
    const int s = p[i];
    q[s] = i;
    out->mass[i] = in->mass[s];
    out->qbym[i] = in->qbym[s];
    out->rho[i] = in->rho[s];
    out->energy[i] = in->energy[s];
    out->is_sr[i] = in->is_sr[s];
    out->eos[i] = in->eos[s];
    for (int c = 0; c < 3; ++c) {
      out->M[3 * i + c] = in->M[3 * s + c];
    }
  }
  for (int k = 0; k < in->np; ++k) {
    const int *pr = in->pair[ord[k]];
    out->pair[k][0] = q[pr[swap[k] ? 1 : 0]];
    out->pair[k][1] = q[pr[swap[k] ? 0 : 1]];
    out->coef[k] = in->coef[ord[k]];
  }
}

// The solve does not depend on the order of the species nor of the pairs, nor, where rates are
// equal, on the motions that the eigen-solver returns for them:
//  - four identical species at rest (Synge gases, D = m = eps0 = 1, Theta = 0.1, kappa = 0.05) with
//    the charges - - + + and - + - + in E_x = 1e-4, one step of 1 (the two orders of the review,
//    which the grouping of the motions took to fields 7 % apart), give one field, and one momentum
//    to the species of each charge;
//  - random nodes (RC and Synge gases, two to four species, with a Newtonian one or not, nu dt from
//    1e-2 to 1e3, with and without a magnetic field) of separated rates, and of equal ones
//    (identical species at rest, charges +-1 at random, in a random field), with their species and
//    pairs relabelled at random and the two species of each pair in either order, give the same
//    momenta, energies and field to the tolerance of the solve.
static void
test_sr_coll_relabel(void)
{
  int num_fail = 0;
  double E_rev[2], S_rev[2][4];
  for (int io = 0; io < 2; ++io) {
    const double charge[2][4] = {{-1.0, -1.0, 1.0, 1.0}, {-1.0, 1.0, -1.0, 1.0}};
    struct sr_coll_test_node nd;
    nd.ns = 4;
    nd.np = 0;
    for (int s = 0; s < 4; ++s) {
      double u[3] = {0.0, 0.0, 0.0}, q[5];
      nd.is_sr[s] = true;
      nd.eos[s] = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 5.0 / 3.0, 3);
      nd.mass[s] = 1.0;
      nd.qbym[s] = charge[io][s];
      sr_euler_cons_vars(&nd.eos[s], 1.0, 0.1, u, q);
      nd.rho[s] = q[0];
      nd.energy[s] = q[4];
      for (int c = 0; c < 3; ++c) {
        nd.M[3 * s + c] = q[1 + c];
      }
      for (int r = s + 1; r < 4; ++r) {
        nd.pair[nd.np][0] = s;
        nd.pair[nd.np][1] = r;
        nd.coef[nd.np++] = 0.05;
      }
    }
    for (int c = 0; c < 3; ++c) {
      nd.E[c] = nd.B[c] = 0.0;
    }
    nd.E[0] = 1.0e-4;
    double den[4];
    num_fail += sr_coll_test_step(&nd, 1.0, false, 1.0, den) < 0;
    E_rev[io] = nd.E[0];
    // the momenta of the negative species, then of the positive ones
    int k = 0;
    for (int sign = -1; sign <= 1; sign += 2) {
      for (int s = 0; s < 4; ++s) {
        if (nd.qbym[s] * sign > 0.0) {
          S_rev[io][k++] = nd.M[3 * s];
        }
      }
    }
  }
  double err_rev = fabs(E_rev[1] - E_rev[0]);
  for (int k = 0; k < 4; ++k) {
    err_rev = fmax(err_rev, fabs(S_rev[1][k] - S_rev[0][k]));
  }
  err_rev /= 1.0e-4;

  double rate_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3}, eps0 = 1.3, dt = 0.37;
  unsigned seed = 7177u;
  double max_diff = 0.0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int ns = 2; ns <= 4; ++ns) {
      for (int ir = 0; ir < 4; ++ir) {
        for (int ig = 0; ig < 2; ++ig) {
          for (int kind = 0; kind < 3; ++kind) {
            // kind 0: random species; 1: with a Newtonian one; 2: identical species at rest
            if (kind == 1 && ns == 2) {
              continue;
            }
            struct sr_coll_test_node nd, ndp;
            sr_coll_test_species(&nd, ns, kind == 1, false, sr_coll_test_eos(ie), &seed);
            if (kind == 2) {
              for (int s = 0; s < ns; ++s) {
                double u[3] = {0.0, 0.0, 0.0}, q[5];
                nd.mass[s] = 1.0;
                nd.qbym[s] = node_rand(&seed) > 0.0 ? 1.0 : -1.0;
                sr_euler_cons_vars(&nd.eos[s], 1.0, 0.1, u, q);
                nd.rho[s] = q[0];
                nd.energy[s] = q[4];
                for (int c = 0; c < 3; ++c) {
                  nd.M[3 * s + c] = q[1 + c];
                }
              }
            }
            for (int c = 0; c < 3; ++c) {
              nd.E[c] = 0.7 * node_rand(&seed);
              nd.B[c] = ig == 0 ? 0.0 : 30.0 / dt * node_rand(&seed);
            }
            sr_coll_test_scale(&nd, rate_dt[ir] / dt, false);
            int p[4], ord[6];
            bool swap[6];
            for (int i = 0; i < ns; ++i) {
              p[i] = i;
            }
            for (int i = ns - 1; i > 0; --i) {
              const int j = (int)((0.5 + 0.5 * node_rand(&seed)) * (i + 1)) % (i + 1), t = p[i];
              p[i] = p[j];
              p[j] = t;
            }
            for (int k = 0; k < nd.np; ++k) {
              ord[k] = k;
              swap[k] = node_rand(&seed) > 0.0;
            }
            for (int k = nd.np - 1; k > 0; --k) {
              const int j = (int)((0.5 + 0.5 * node_rand(&seed)) * (k + 1)) % (k + 1), t = ord[k];
              ord[k] = ord[j];
              ord[j] = t;
            }
            sr_coll_test_relabel(&nd, p, ord, swap, &ndp);
            double den[4], denp[4];
            num_fail += sr_coll_test_step(&nd, eps0, false, dt, den) < 0;
            num_fail += sr_coll_test_step(&ndp, eps0, false, dt, denp) < 0;
            // momenta relative to the largest, energies to the total, the field to its largest
            double dM = 0.0, mM = 0.0, dE = 0.0, mE = 0.0, de = 0.0, etot = 0.0;
            for (int i = 0; i < ns; ++i) {
              const int s = p[i];
              for (int c = 0; c < 3; ++c) {
                dM = fmax(dM, fabs(ndp.M[3 * i + c] - nd.M[3 * s + c]));
                mM = fmax(mM, fabs(nd.M[3 * s + c]));
              }
              de = fmax(de, nd.is_sr[s] ? fabs(ndp.energy[i] - nd.energy[s]) : 0.0);
              etot += nd.is_sr[s] ? nd.energy[s] : 0.0;
            }
            for (int c = 0; c < 3; ++c) {
              dE = fmax(dE, fabs(ndp.E[c] - nd.E[c]));
              mE = fmax(mE, fabs(nd.E[c]));
            }
            max_diff = fmax(max_diff, fmax(dM / mM, fmax(dE / mE, de / etot)));
          }
        }
      }
    }
  }
  TEST_CHECK(num_fail == 0);
  TEST_MSG("solves that did not take the whole step: %d", num_fail);
  TEST_CHECK(err_rev < 1.0e-12);
  TEST_MSG("the two orders of the review: difference of field and momenta %.3e of E_x", err_rev);
  TEST_CHECK(max_diff < 1.0e-11);
  TEST_MSG("largest difference of a relabelled node %.3e", max_diff);
}

// The difference of the momenta and energies of two nodes, relative to their magnitudes.
static double
sr_coll_test_diff(const struct sr_coll_test_node *a, const struct sr_coll_test_node *b)
{
  double d = 0.0;
  for (int s = 0; s < a->ns; ++s) {
    for (int c = 0; c < 3; ++c) {
      d = fmax(d, fabs(a->M[3 * s + c] - b->M[3 * s + c]) / a->rho[s]);
    }
    d = fmax(d, fabs(a->energy[s] - b->energy[s]) / a->rho[s]);
  }
  for (int c = 0; c < 3; ++c) {
    d = fmax(d, fabs(a->E[c] - b->E[c]));
  }
  return d;
}

// The source step of the split of a node (fluid_em_coupling_sr_coll_node_split_step) from a
// transport step dt_old to dt_new with the force force, the applied field ext_E and current
// app_current (NULL: none) and the share of the step before share_old (NULL: none), with the
// energies of the new state out, the projector of the share of the step after (proj, not written
// by the step of the output) and the share P the kick after takes (proj F, or P_old of the output,
// which needs share_old; the work of its share in nd->wshare); returns the result of the step.
static int
sr_coll_test_split_step(
  struct sr_coll_test_node *nd, double dt_old, double dt_new, bool is_sync, const double *force,
  const double *ext_E, const double *app_current,
  const double share_old[][FLUID_EM_COUPLING_COLL_NUM_SPLIT], double proj[][GKYL_MAX_SPECIES],
  double P[][3], double *rep
)
{
  double accel[12] = {0.0}, zero[3] = {0.0, 0.0, 0.0}, den[4];
  int it = fluid_em_coupling_sr_coll_node_split_step(
    nd->ns, nd->mass, nd->qbym, nd->is_sr, nd->eos, 1.0, false, dt_old, dt_new, is_sync, 0.0,
    nd->rho, nd->energy, accel, nd->np, (const int(*)[2])nd->pair, nd->coef, force, share_old,
    ext_E ? ext_E : zero, nd->B, app_current ? app_current : zero, nd->M, nd->E, den, proj, rep,
    &nd->wshare, NULL
  );
  for (int s = 0; s < nd->ns; ++s) {
    nd->energy[s] += nd->is_sr[s] ? den[s] : 0.0;
    for (int c = 0; c < 3; ++c) {
      P[s][c] = 0.0;
      for (int r = 0; !is_sync && r < nd->ns; ++r) {
        P[s][c] += proj[s][r] * force[3 * r + c];
      }
      P[s][c] = is_sync ? share_old[s][c] : P[s][c];
    }
  }
  return it;
}

// The share of a solve as the share of the transport step before a split step, with no change
// over that step (D = 0).
static void
sr_coll_test_split_share(
  int ns, const double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE],
  double share_old[][FLUID_EM_COUPLING_COLL_NUM_SPLIT]
)
{
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
      share_old[s][c] = c < FLUID_EM_COUPLING_COLL_NUM_SHARE ? share[s][c] : 0.0;
    }
  }
}

// The solve of the run of a node over dt with the force force and the share of dt_share.
static void
sr_coll_test_solve(struct sr_coll_test_node *nd, double dt, double dt_share, const double *force)
{
  double accel[12] = {0.0}, zero[3] = {0.0, 0.0, 0.0}, den[4];
  double share[4][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  fluid_em_coupling_sr_coll_node_solve(
    nd->ns, nd->mass, nd->qbym, nd->is_sr, nd->eos, 1.0, false, dt, dt_share, 0.0, nd->rho,
    nd->energy, accel, nd->np, (const int(*)[2])nd->pair, nd->coef, force, zero, nd->B, zero, nd->M,
    nd->E, den, share
  );
  for (int s = 0; s < nd->ns; ++s) {
    nd->energy[s] += nd->is_sr[s] ? den[s] : 0.0;
  }
}

// Order of the step and consistency of the source step of the split, with the field: one step dt
// against two of dt/2 (a difference of dt^3); the start (dt_old = 0, dt_new = 2 dt) without a force
// against the step dt (the same to round-off), and with one against the solve of the run over dt
// with the share of 2 dt (a difference of dt^2, the start taking all of the force in the solve and
// giving back the rest of it after); and the step of equal steps h with the share of the solve of
// the run against that solve (the kicks the change of variables of the time-centred solve to
// higher order: a difference of h^3, at steps of a tenth of the rates, as at larger ones the h^4
// terms of the relativistic inertia are as large).
static void
test_sr_coll_order(void)
{
  unsigned seed = 4u;
  double min_step = DBL_MAX, max_step = 0.0, min_start = DBL_MAX, max_start = 0.0;
  double min_const = DBL_MAX, max_const = 0.0, max_free = 0.0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int k = 0; k < 3; ++k) {
      struct sr_coll_test_node nd0;
      sr_coll_test_species(&nd0, 2 + k, false, false, sr_coll_test_eos(ie), &seed);
      for (int c = 0; c < 3; ++c) {
        nd0.E[c] = 0.3 * node_rand(&seed);
        nd0.B[c] = 0.5 * node_rand(&seed);
      }
      sr_coll_test_scale(&nd0, 1.0, false);
      double err_step[2], err_start[2], err_const[2];
      for (int l = 0; l < 2; ++l) {
        double dt = 0.2 / (1 << l), den[4], rep;
        double proj[4][GKYL_MAX_SPECIES], P[4][3];
        struct sr_coll_test_node one = nd0, two = nd0;
        sr_coll_test_step(&one, 1.0, false, dt, den);
        sr_coll_test_step(&two, 1.0, false, 0.5 * dt, den);
        sr_coll_test_step(&two, 1.0, false, 0.5 * dt, den);
        err_step[l] = sr_coll_test_diff(&one, &two);
        // the start without a force is the step
        double force[12] = {0.0};
        struct sr_coll_test_node st = nd0;
        sr_coll_test_split_step(&st, 0.0, 2.0 * dt, false, force, NULL, NULL, NULL, proj, P, &rep);
        max_free = fmax(max_free, sr_coll_test_diff(&st, &one));
        // with a force, against the solve of the run with it
        for (int s = 0; s < nd0.ns; ++s) {
          for (int c = 0; c < 3; ++c) {
            force[3 * s + c] = nd0.rho[s] * 0.5 * cos(1.0 + 3.0 * s + c);
          }
        }
        st = nd0;
        sr_coll_test_split_step(&st, 0.0, 2.0 * dt, false, force, NULL, NULL, NULL, proj, P, &rep);
        struct sr_coll_test_node run = nd0;
        sr_coll_test_solve(&run, dt, 2.0 * dt, force);
        err_start[l] = sr_coll_test_diff(&st, &run);
        // equal steps h with the share of the run, against the solve of the run
        double share_run[4][FLUID_EM_COUPLING_COLL_NUM_SHARE], h = 0.5 * dt;
        struct sr_coll_test_node eq = nd0;
        run = nd0;
        {
          double accel[12] = {0.0}, zero[3] = {0.0, 0.0, 0.0};
          fluid_em_coupling_sr_coll_node_solve(
            run.ns, run.mass, run.qbym, run.is_sr, run.eos, 1.0, false, h, h, 0.0, run.rho,
            run.energy, accel, run.np, (const int(*)[2])run.pair, run.coef, force, zero, run.B,
            zero, run.M, run.E, den, share_run
          );
          for (int s = 0; s < run.ns; ++s) {
            run.energy[s] += run.is_sr[s] ? den[s] : 0.0;
          }
        }
        double share_split[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT];
        sr_coll_test_split_share(
          run.ns, (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SHARE])share_run, share_split
        );
        sr_coll_test_split_step(
          &eq, h, h, false, force, NULL, NULL,
          (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_split, proj, P, &rep
        );
        err_const[l] = sr_coll_test_diff(&eq, &run);
      }
      min_step = fmin(min_step, err_step[0] / err_step[1]);
      max_step = fmax(max_step, err_step[0] / err_step[1]);
      min_start = fmin(min_start, err_start[0] / err_start[1]);
      max_start = fmax(max_start, err_start[0] / err_start[1]);
      min_const = fmin(min_const, err_const[0] / err_const[1]);
      max_const = fmax(max_const, err_const[0] / err_const[1]);
    }
  }
  TEST_CHECK(min_step > 6.0 && max_step < 10.0);
  TEST_MSG(
    "ratios of the step differences at dt and dt/2 from %.3f to %.3f (8: time centred)", min_step,
    max_step
  );
  TEST_CHECK(max_free < 1.0e-12);
  TEST_MSG("start without a force against the step %.3e", max_free);
  TEST_CHECK(min_start > 3.0 && max_start < 5.0);
  TEST_MSG(
    "ratios of the differences of the start and the solve at dt and dt/2 from %.3f to %.3f (4: "
    "the same to first order)",
    min_start, max_start
  );
  TEST_CHECK(min_const > 6.0 && max_const < 10.0);
  TEST_MSG(
    "ratios of the differences of the step of equal steps and the solve at h and h/2 from %.3f to "
    "%.3f (8: the same to second order)",
    min_const, max_const
  );
}

// The change D of the share over the stages of the transport step before (share_old[s][4 + c])
// is a force Delta = D (dt_old + dt_new)/(4 dt_old) on each species in the solve of the split step,
// and not in the kicks: with a static field and no magnetic field (a force that does not depend on
// the flows) and collisions that keep the total momentum, the total momentum after the step with D
// exceeds that without it by dt sum_s Delta_s, dt = (dt_old + dt_new)/2, for any stiffness.
static void
test_sr_coll_split_delta(void)
{
  unsigned seed = 9u;
  double max_err = 0.0, min_shift = DBL_MAX;
  int num_failed = 0;
  for (int it = 0; it < 60; ++it) {
    struct sr_coll_test_node nd;
    sr_coll_test_species(&nd, 2 + it % 3, false, false, sr_coll_test_eos(it % 2), &seed);
    for (int c = 0; c < 3; ++c) {
      nd.E[c] = 0.3 * node_rand(&seed);
      nd.B[c] = 0.0;
    }
    const double dt_new = 0.2 * (1.5 + node_rand(&seed));
    const double dt_old = dt_new * pow(10.0, 0.5 * node_rand(&seed));
    const double dt = 0.5 * (dt_old + dt_new), dfac = (dt_old + dt_new) / (4.0 * dt_old);
    sr_coll_test_scale(&nd, pow(10.0, 1.5 * node_rand(&seed)) / dt, false);
    double F[12], share_old[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT] = {{0.0}};
    double share_d[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT], sum_delta[3] = {0.0}, scale = 0.0;
    for (int s = 0; s < nd.ns; ++s) {
      for (int c = 0; c < 3; ++c) {
        F[3 * s + c] = 0.4 * nd.rho[s] * node_rand(&seed);
        share_old[s][c] = 0.5 * (1.0 + node_rand(&seed)) * F[3 * s + c];
        scale += fabs(nd.M[3 * s + c]) + dt * fabs(F[3 * s + c]);
      }
      share_old[s][3] = node_rand(&seed);
    }
    memcpy(share_d, share_old, sizeof(share_d));
    for (int s = 0; s < nd.ns; ++s) {
      for (int c = 0; c < 3; ++c) {
        share_d[s][4 + c] = 0.3 * nd.rho[s] * node_rand(&seed);
        sum_delta[c] += dfac * share_d[s][4 + c];
      }
    }
    struct sr_coll_test_node without = nd, with = nd;
    struct sr_coll_test_node *nds[2] = {&without, &with};
    for (int k = 0; k < 2; ++k) {
      struct sr_coll_test_node *ndk = nds[k];
      double accel[12] = {0.0}, zero[3] = {0.0, 0.0, 0.0}, den[4], rep, wsh;
      double proj[4][GKYL_MAX_SPECIES];
      num_failed +=
        fluid_em_coupling_sr_coll_node_split_step(
          ndk->ns, ndk->mass, ndk->qbym, ndk->is_sr, ndk->eos, 1.0, true, dt_old, dt_new, false,
          0.0, ndk->rho, ndk->energy, accel, ndk->np, (const int(*)[2])ndk->pair, ndk->coef, F,
          (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])(k == 0 ? share_old : share_d), zero,
          ndk->B, zero, ndk->M, ndk->E, den, proj, &rep, &wsh, NULL
        ) < 0;
    }
    for (int c = 0; c < 3; ++c) {
      double shift = 0.0;
      for (int s = 0; s < nd.ns; ++s) {
        shift += with.M[3 * s + c] - without.M[3 * s + c];
      }
      max_err = fmax(max_err, fabs(shift - dt * sum_delta[c]) / scale);
      min_shift = fmin(min_shift, fabs(dt * sum_delta[c]) / scale);
    }
  }
  TEST_CHECK(num_failed == 0);
  TEST_MSG("nodes whose solve failed: %d", num_failed);
  TEST_CHECK(max_err < 1.0e-11 && min_shift > 0.0);
  TEST_MSG(
    "total momentum of D off dt sum Delta by %.3e (smallest shift %.3e), relative", max_err,
    min_shift
  );
}

// Forced equilibria of the source step of the split with relativistic pairs (and a Newtonian
// species outside them): the relativistic species at one four-velocity and one temperature (no
// friction or heat exchange among them), the force of the transport step and the applied current
// in balance with the Lorentz forces and the plasma current. The state offset by the transport step
// before, X* + (dt_old/2)(F - P_old) (at fixed D and entropy), goes to X* - (dt_new/2)(F - P) for
// any steps (dt_old = 0, the start) and stiffness, E unchanged, with rep the change of the energy
// of the offsets, P = proj F of the projector proj the step returns, whose columns sum to 0; the
// output step (is_sync) has X* as the mean of the momenta before and after, kicks with the share it
// was given and writes no projector.
static void
test_sr_coll_split_eq(void)
{
  double rate_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3};
  unsigned seed = 77u;
  double max_eq = 0.0, max_E = 0.0, max_rep = 0.0, max_sync = 0.0, max_col = 0.0;
  int num_fail = 0, num_cases = 0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int ns = 2; ns <= 4; ++ns) {
      for (int mixed = 0; mixed < (ns > 2 ? 2 : 1); ++mixed) {
        for (int ir = 0; ir < 4; ++ir) {
          for (int k = 0; k < 6; ++k) {
            struct sr_euler_eos eos = sr_coll_test_eos(ie);
            struct sr_coll_test_node nd;
            sr_coll_test_species(&nd, ns, mixed, false, eos, &seed);
            // one four-velocity and temperature of the relativistic species
            double u[3] = {node_rand(&seed), node_rand(&seed), node_rand(&seed)};
            double T = pow(10.0, -2.0 + 1.5 * (1.0 + node_rand(&seed)));
            double v[4][3];
            for (int s = 0; s < ns; ++s) {
              if (nd.is_sr[s]) {
                double q[5], n0 = 1.0 + 0.5 * node_rand(&seed);
                sr_euler_cons_vars(&eos, n0 * nd.mass[s], T / nd.mass[s], u, q);
                nd.rho[s] = q[0];
                nd.energy[s] = q[4];
                double W = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                for (int c = 0; c < 3; ++c) {
                  nd.M[3 * s + c] = q[1 + c];
                  v[s][c] = u[c] / W;
                }
              } else {
                for (int c = 0; c < 3; ++c) {
                  v[s][c] = nd.M[3 * s + c] / nd.rho[s];
                }
              }
            }
            double dt_new = 0.3 * (1.5 + node_rand(&seed));
            double dt_old = k == 0 ? 0.0 : (k == 1 ? dt_new : dt_new * pow(10.0, node_rand(&seed)));
            double dt = 0.5 * (dt_old + dt_new);
            double ext_E[3], J[3] = {0.0, 0.0, 0.0}, F[12];
            for (int c = 0; c < 3; ++c) {
              nd.E[c] = 0.3 * node_rand(&seed);
              nd.B[c] = (ir % 2 == 0 ? 0.5 : 30.0) / dt * node_rand(&seed);
              ext_E[c] = 0.2 * node_rand(&seed);
            }
            sr_coll_test_scale(&nd, rate_dt[ir] / dt, false);
            for (int s = 0; s < ns; ++s) {
              for (int c = 0; c < 3; ++c) {
                const int d = (c + 1) % 3, f = (c + 2) % 3;
                const double qn = nd.qbym[s] * nd.rho[s];
                F[3 * s + c] = -qn * (nd.E[c] + ext_E[c] + v[s][d] * nd.B[f] - v[s][f] * nd.B[d]);
                J[c] -= qn * v[s][c];
              }
            }
            // the share of the step before: any part of F
            double share_old[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT] = {{0.0}};
            for (int s = 0; s < ns; ++s) {
              for (int c = 0; c < 3; ++c) {
                share_old[s][c] = 0.5 * (1.0 + node_rand(&seed)) * F[3 * s + c];
              }
              share_old[s][3] = node_rand(&seed);
            }
            const double(*sh_old)[FLUID_EM_COUPLING_COLL_NUM_SPLIT] =
              (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_old;
            // the offset state, at fixed D and entropy
            struct sr_coll_test_node in = nd;
            double e_star[4];
            for (int s = 0; s < ns; ++s) {
              double dM[3];
              for (int c = 0; c < 3; ++c) {
                dM[c] = 0.5 * dt_old * (F[3 * s + c] - share_old[s][c]);
              }
              e_star[s] = nd.is_sr[s] ? nd.energy[s] : 0.0;
              fluid_em_coupling_sr_kick(
                &eos, nd.is_sr[s], in.rho[s], &in.energy[s], &in.M[3 * s], dM
              );
            }
            for (int is_sync = 0; is_sync < (k == 0 ? 1 : 2); ++is_sync) {
              struct sr_coll_test_node out = in;
              double proj[4][GKYL_MAX_SPECIES], share[4][3], rep;
              for (int s = 0; s < ns; ++s) {
                for (int r = 0; r < ns; ++r) {
                  proj[s][r] = 7.0;
                }
              }
              double dt_n = is_sync ? dt_old : dt_new;
              num_fail += sr_coll_test_split_step(
                            &out, dt_old, dt_n, is_sync, F, ext_E, J, k == 0 ? NULL : sh_old, proj,
                            share, &rep
                          ) < 0;
              // the columns of the projector sum to 0 (the output writes none)
              double pmax = 0.0;
              for (int s = 0; s < ns; ++s) {
                for (int r = 0; r < ns; ++r) {
                  pmax = fmax(pmax, fabs(proj[s][r]));
                }
              }
              for (int r = 0; r < ns; ++r) {
                double col = 0.0;
                for (int s = 0; s < ns; ++s) {
                  col += proj[s][r];
                  max_sync = fmax(max_sync, is_sync ? fabs(proj[s][r] - 7.0) : 0.0);
                }
                max_col = fmax(max_col, is_sync ? 0.0 : fabs(col) / fmax(pmax, 1.0e-300));
              }
              num_cases += 1;
              for (int c = 0; c < 3; ++c) {
                max_E = fmax(max_E, fabs(out.E[c] - nd.E[c]) / (fabs(nd.E[c]) + 0.3));
              }
              double rep_want = 0.0, rep_scale = 0.0;
              for (int s = 0; s < ns; ++s) {
                // X* kicked by -(dt_n/2)(F - P), P the share returned
                struct sr_coll_test_node want = nd;
                double dM[3], scale = nd.rho[s] * (1.0 + fabs(u[0]) + fabs(u[1]) + fabs(u[2]));
                for (int c = 0; c < 3; ++c) {
                  dM[c] = -0.5 * dt_n * (F[3 * s + c] - share[s][c]);
                  rep_want += (0.5 * dt_old * (F[3 * s + c] - share_old[s][c]) - dM[c]) * v[s][c];
                }
                double de = fluid_em_coupling_sr_kick(
                  &eos, nd.is_sr[s], want.rho[s], &want.energy[s], &want.M[3 * s], dM
                );
                // the kicks: X* + b to X* and X* to X* - a
                double e_in = in.energy[s], e_eq = e_star[s];
                if (!nd.is_sr[s]) {
                  e_in = e_eq = 0.0;
                  for (int c = 0; c < 3; ++c) {
                    e_in += 0.5 * in.M[3 * s + c] * in.M[3 * s + c] / nd.rho[s];
                    e_eq += 0.5 * nd.M[3 * s + c] * nd.M[3 * s + c] / nd.rho[s];
                  }
                }
                rep_want += de + e_eq - e_in;
                rep_scale += nd.is_sr[s] ? nd.energy[s] : e_eq + nd.rho[s];
                for (int c = 0; c < 3; ++c) {
                  max_eq = fmax(max_eq, fabs(out.M[3 * s + c] - want.M[3 * s + c]) / scale);
                }
                if (nd.is_sr[s]) {
                  max_eq = fmax(max_eq, fabs(out.energy[s] - want.energy[s]) / nd.energy[s]);
                }
                if (is_sync) {
                  for (int c = 0; c < 3; ++c) {
                    max_sync = fmax(
                      max_sync,
                      fabs(0.5 * (out.M[3 * s + c] + in.M[3 * s + c]) - nd.M[3 * s + c]) / scale
                    );
                  }
                }
              }
              max_rep = fmax(max_rep, fabs(rep - rep_want) / rep_scale);
            }
          }
        }
      }
    }
  }
  TEST_CHECK(num_fail == 0);
  TEST_MSG("steps that failed: %d of %d", num_fail, num_cases);
  TEST_CHECK(max_eq < 1.0e-11);
  TEST_MSG("forced equilibria off by %.3e", max_eq);
  TEST_CHECK(max_E < 1.0e-12);
  TEST_MSG("change of E %.3e", max_E);
  TEST_CHECK(max_rep < 1.0e-12);
  TEST_MSG("work of the kicks off the change of the energy of the offsets by %.3e", max_rep);
  TEST_CHECK(max_sync < 1.0e-12);
  TEST_MSG("output step off the forced equilibrium (or wrote a projector) by %.3e", max_sync);
  TEST_CHECK(max_col < 1.0e-13);
  TEST_MSG("column sums of the projector, relative to its largest entry %.3e", max_col);
}

// The kernels and their source steps of the split with a relativistic pair and a Newtonian species:
// every node returns the result of the node solve with its share (or of the node step, from a step
// before of any length with a share of it, with its projector of the share, which the step of the
// output does not write, and the work of its kicks), D and B are unchanged, and the states of a
// mapped grid give the result times the Jacobian.
static void
test_sr_coll_kernel(int cdim)
{
  typedef int (*kernel_t)(
    int num_species, const double mass[GKYL_MAX_SPECIES], const double qbym[GKYL_MAX_SPECIES],
    const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
    const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
    double dt, double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
    const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
    const double *jacob_em, int num_pairs, const int(*pair)[2], const double *const *coef,
    const double *const *force, double *const *share, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
    double *GKYL_RESTRICT em
  );
  typedef int (*step_t)(
    int num_species, const double mass[GKYL_MAX_SPECIES], const double qbym[GKYL_MAX_SPECIES],
    const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
    const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
    double dt_old, double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES],
    const double *ext_em, const double *app_current, const double *curl_current,
    const double *sigma, const double *jacob, const double *jacob_em, int num_pairs,
    const int(*pair)[2], const double *const *coef, const double *const *force,
    const double *const *share_old, double *const *proj, double *rep, double *wshare,
    double *em_mean, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
  );
  typedef void (*transform_t)(const double *in, double *out);
  kernel_t kernels[3] = {
    fluid_em_coupling_sr_coll_1x_ser_p1, fluid_em_coupling_sr_coll_2x_ser_p1,
    fluid_em_coupling_sr_coll_3x_ser_p1
  };
  step_t steps[3] = {
    fluid_em_coupling_sr_coll_step_1x_ser_p1, fluid_em_coupling_sr_coll_step_2x_ser_p1,
    fluid_em_coupling_sr_coll_step_3x_ser_p1
  };
  transform_t to_nodal[3] = {
    fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
    fluid_em_coupling_3x_ser_p1_nodal
  };
  transform_t to_modal[3] = {
    fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
    fluid_em_coupling_3x_ser_p1_modal
  };
  int nn = 1 << cdim, ns = 3, np = 1;
  struct sr_euler_eos eos = sr_coll_test_eos(0);
  double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 20.0}, qbym[GKYL_MAX_SPECIES] = {-1.0, 1.0, 0.05};
  double eps0 = 1.3, dt = 0.4;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true, true}, is_sr[GKYL_MAX_SPECIES] = {true, true};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES] = {eos, eos, eos};
  int pair[1][2] = {{0, 1}};
  unsigned seed = 91u + cdim;
  // node values, then their expansions
  double fq[3][5][8], emq[6][8], Fq[3][3][8], kq[8], fl[3][40], em[64] = {0.0}, frc[3][24];
  double ext_em[48] = {0.0}, app_current[24] = {0.0}, curl_current[24] = {0.0},
         accel[3][24] = {{0.0}};
  for (int n = 0; n < nn; ++n) {
    for (int c = 0; c < 6; ++c) {
      emq[c][n] = (c < 3 ? 0.5 : 3.0) * node_rand(&seed);
    }
    kq[n] = 0.5 * (1.5 + node_rand(&seed));
    for (int s = 0; s < ns; ++s) {
      double u[3] = {node_rand(&seed), node_rand(&seed), node_rand(&seed)};
      double q[5];
      if (s < 2) {
        sr_euler_cons_vars(
          &eos, 1.0 + 0.5 * node_rand(&seed), 0.05 * (1.5 + node_rand(&seed)), u, q
        );
      } else {
        q[0] = 20.0 * (1.5 + node_rand(&seed));
        q[4] = 0.3;
        for (int c = 0; c < 3; ++c) {
          q[1 + c] = q[0] * 0.01 * u[c];
          q[4] += 0.5 * q[1 + c] * q[1 + c] / q[0];
        }
      }
      for (int c = 0; c < 5; ++c) {
        fq[s][c][n] = q[c];
      }
      for (int c = 0; c < 3; ++c) {
        Fq[s][c][n] = 0.2 * node_rand(&seed);
      }
    }
  }
  for (int c = 0; c < 6; ++c) {
    to_modal[cdim - 1](emq[c], &em[c * nn]);
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      to_modal[cdim - 1](fq[s][c], &fl[s][c * nn]);
    }
    for (int c = 0; c < 3; ++c) {
      to_modal[cdim - 1](Fq[s][c], &frc[s][c * nn]);
    }
  }
  const double *app_accel[GKYL_MAX_SPECIES] = {accel[0], accel[1], accel[2]};
  const double *coef[1] = {kq}, *force[GKYL_MAX_SPECIES] = {frc[0], frc[1], frc[2]};
  // the share of the step before at the nodes
  double shoq[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT][8];
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
      for (int n = 0; n < nn; ++n) {
        shoq[s][c][n] = 0.1 * node_rand(&seed);
      }
    }
  }
  double max_node = 0.0, max_fixed = 0.0, max_jac = 0.0, max_b = 0.0;
  int num_failed = 0;
  // the solve, then the steps from a step before of 0 (the start), of the same length and of
  // another, and the step of the output
  const double dt_olds[4] = {0.0, dt, 0.6 * dt, dt};
  for (int kind = 0; kind < 5; ++kind) {
    bool is_step = kind > 0, is_sync = kind == 4;
    double dt_old = is_step ? dt_olds[kind - 1] : 0.0;
    for (int is_mapped = 0; is_mapped < 2; ++is_mapped) {
      // the states of a mapped grid: the fluids, the field, the force and the share times the node
      // values of a Jacobian given to the kernel
      double jac[8], q[8], flk[3][40], emk[64] = {0.0}, frk[3][24], sh[3][32],
                                       sho[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT * 8];
      double repk[8], wshk[8], emmk[24], prk[3][3 * 8];
      for (int s = 0; s < ns; ++s) {
        for (int k = 0; k < ns * nn; ++k) {
          prk[s][k] = 7.0;
        }
      }
      for (int n = 0; n < nn; ++n) {
        jac[n] = is_mapped ? 1.0 + 0.4 * node_rand(&seed) : 1.0;
      }
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < 5; ++c) {
          for (int n = 0; n < nn; ++n) {
            q[n] = jac[n] * fq[s][c][n];
          }
          to_modal[cdim - 1](q, &flk[s][c * nn]);
        }
        for (int c = 0; c < 3; ++c) {
          for (int n = 0; n < nn; ++n) {
            q[n] = jac[n] * Fq[s][c][n];
          }
          to_modal[cdim - 1](q, &frk[s][c * nn]);
        }
        for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
          for (int n = 0; n < nn; ++n) {
            q[n] = jac[n] * shoq[s][c][n];
          }
          to_modal[cdim - 1](q, &sho[s][c * nn]);
        }
      }
      for (int c = 0; c < 6; ++c) {
        for (int n = 0; n < nn; ++n) {
          q[n] = jac[n] * emq[c][n];
        }
        to_modal[cdim - 1](q, &emk[c * nn]);
      }
      double emk_in[64];
      memcpy(emk_in, emk, sizeof(emk));
      double *fluid[GKYL_MAX_SPECIES] = {flk[0], flk[1], flk[2]};
      double *share[GKYL_MAX_SPECIES] = {sh[0], sh[1], sh[2]};
      double *projk[GKYL_MAX_SPECIES] = {prk[0], prk[1], prk[2]};
      const double *forcek[GKYL_MAX_SPECIES] = {frk[0], frk[1], frk[2]};
      const double *share_old[GKYL_MAX_SPECIES] = {sho[0], sho[1], sho[2]};
      const double *jk = is_mapped ? jac : NULL;
      if (is_step) {
        num_failed += steps[cdim - 1](
          ns, mass, qbym, has_energy, is_sr, sr_eos, eps0, false, dt_old, is_sync ? dt_old : dt,
          is_sync, app_accel, ext_em, app_current, curl_current, NULL, jk, jk, np,
          (const int(*)[2])pair, coef, forcek, dt_old > 0.0 ? share_old : NULL, projk, repk, wshk,
          emmk, fluid, emk
        );
      } else {
        num_failed += kernels[cdim - 1](
          ns, mass, qbym, has_energy, is_sr, sr_eos, eps0, false, dt, dt, app_accel, ext_em,
          app_current, curl_current, NULL, jk, jk, np, (const int(*)[2])pair, coef, forcek, share,
          fluid, emk
        );
      }
      double newq[3][5][8], newem[6][8], newsh[3][4][8], newrep[8], newwsh[8], newemm[3][8];
      for (int c = 0; c < 6; ++c) {
        to_nodal[cdim - 1](&emk[c * nn], newem[c]);
      }
      for (int c = 0; is_step && c < 3; ++c) {
        to_nodal[cdim - 1](&emmk[c * nn], newemm[c]);
      }
      to_nodal[cdim - 1](repk, newrep);
      to_nodal[cdim - 1](wshk, newwsh);
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < 5; ++c) {
          to_nodal[cdim - 1](&flk[s][c * nn], newq[s][c]);
        }
        for (int c = 0; !is_step && c < 4; ++c) {
          to_nodal[cdim - 1](&sh[s][c * nn], newsh[s][c]);
        }
      }
      for (int k = 3 * nn; k < 6 * nn; ++k) {
        max_b = fmax(max_b, fabs(emk[k] - emk_in[k]));
      }
      // the node solve (or step) of the physical values of each node
      for (int n = 0; n < nn; ++n) {
        double rho[3], energy[3], M[9], den[3], F[9], zero[3] = {0.0, 0.0, 0.0}, acc[9] = {0.0};
        double E[3] = {emq[0][n], emq[1][n], emq[2][n]}, B[3] = {emq[3][n], emq[4][n], emq[5][n]};
        double shn[3][FLUID_EM_COUPLING_COLL_NUM_SHARE], kn[1] = {kq[n]}, rep_n = 0.0, Em_n[3];
        double shon[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT], prn[3][GKYL_MAX_SPECIES], wsh_n = 0.0;
        for (int s = 0; s < ns; ++s) {
          for (int r = 0; r < ns; ++r) {
            prn[s][r] = 7.0;
          }
        }
        for (int s = 0; s < ns; ++s) {
          rho[s] = fq[s][0][n];
          energy[s] = fq[s][4][n];
          for (int c = 0; c < 3; ++c) {
            M[3 * s + c] = fq[s][1 + c][n];
            F[3 * s + c] = Fq[s][c][n];
          }
          for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
            shon[s][c] = shoq[s][c][n];
          }
        }
        if (is_step) {
          fluid_em_coupling_sr_coll_node_split_step(
            ns, mass, qbym, is_sr, sr_eos, eps0, false, dt_old, is_sync ? dt_old : dt, is_sync, 0.0,
            rho, energy, acc, np, (const int(*)[2])pair, kn, F,
            dt_old > 0.0 ? (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])shon : NULL, zero, B,
            zero, M, E, den, prn, &rep_n, &wsh_n, Em_n
          );
        } else {
          fluid_em_coupling_sr_coll_node_solve(
            ns, mass, qbym, is_sr, sr_eos, eps0, false, dt, dt, 0.0, rho, energy, acc, np,
            (const int(*)[2])pair, kn, F, zero, B, zero, M, E, den, shn
          );
        }
        const double j = jac[n];
        double *err = is_mapped ? &max_jac : &max_node;
        for (int c = 0; c < 3; ++c) {
          *err = fmax(*err, fabs(newem[c][n] - j * E[c]) / (j * (fabs(E[c]) + 1.0)));
        }
        for (int s = 0; s < ns; ++s) {
          max_fixed = fmax(max_fixed, fabs(newq[s][0][n] - j * rho[s]) / (j * rho[s]));
          *err = fmax(*err, fabs(newq[s][4][n] - j * (energy[s] + den[s])) / (j * rho[s]));
          for (int c = 0; c < 3; ++c) {
            *err = fmax(*err, fabs(newq[s][1 + c][n] - j * M[3 * s + c]) / (j * rho[s]));
          }
          for (int c = 0; !is_step && c < 4; ++c) {
            *err = fmax(*err, fabs(newsh[s][c][n] - j * shn[s][c]) / (j * rho[s]));
          }
          for (int r = 0; is_step && r < ns; ++r) {
            *err = fmax(*err, fabs(prk[s][ns * n + r] - prn[s][r]));
          }
        }
        if (is_step) {
          *err = fmax(*err, fabs(newrep[n] - j * rep_n) / (j * (rho[0] + rho[1] + rho[2])));
          *err = fmax(*err, fabs(newwsh[n] - j * wsh_n) / (j * (rho[0] + rho[1] + rho[2])));
          for (int c = 0; c < 3; ++c) {
            *err = fmax(*err, fabs(newemm[c][n] - j * Em_n[c]) / (j * (fabs(Em_n[c]) + 1.0)));
          }
        }
      }
    }
  }
  TEST_CHECK(num_failed == 0);
  TEST_MSG("nodes whose solve failed: %d", num_failed);
  TEST_CHECK(max_node < 1.0e-12);
  TEST_MSG("kernels against the node solve and step %.3e", max_node);
  TEST_CHECK(max_jac < 1.0e-10);
  TEST_MSG("states with the Jacobian against the physical result times it %.3e", max_jac);
  TEST_CHECK(max_fixed < 1.0e-13);
  TEST_MSG("change of D %.3e", max_fixed);
  TEST_CHECK(max_b == 0.0);
  TEST_MSG("change of B %.3e", max_b);
}

void
test_sr_coll_kernel_1x()
{
  test_sr_coll_kernel(1);
}

void
test_sr_coll_kernel_2x()
{
  test_sr_coll_kernel(2);
}

void
test_sr_coll_kernel_3x()
{
  test_sr_coll_kernel(3);
}

// Cold boosted pairs, whose conserved states hold Theta only to round-off times W^2/Theta (the
// review's pair: four-velocities +-10, Theta 1e-4 and 1e-8, Synge gas, h = 0.1, kappa = 1 and
// colder and longer variants), converge (the node holds its residuals to that precision), keep D
// and the energy, and leave states. Nodes whose solve fails (a force that is not a number, which
// the expansion carries to both nodes of a 1x cell) are counted by the kernel and keep their
// states.
static void
test_sr_coll_failure(void)
{
  struct sr_euler_eos eos[2];
  eos[0] = eos[1] = sr_coll_test_eos(1);
  const double ths[3] = {1.0e-8, 1.0e-6, 1.0e-10}, hs[3] = {0.1, 1.0, 10.0};
  int num_failed_node = 0, num_bad = 0;
  double err_energy = 0.0;
  for (int a = 0; a < 3; ++a) {
    for (int k = 0; k < 3; ++k) {
      double u[2][3] = {{10.0, 0.0, 0.0}, {-10.0, 0.0, 0.0}}, th[2] = {1.0e-4, ths[a]}, q[2][5];
      for (int s = 0; s < 2; ++s) {
        sr_euler_cons_vars(&eos[s], 1.0 / sqrt(101.0), th[s], u[s], q[s]);
      }
      double mass[2] = {1.0, 1.0}, qbym[2] = {-1.0, 1.0}, rho[2], energy[2], M[6], den[2];
      double zero[6] = {0.0}, E[3] = {0.0}, B[3] = {0.0}, kappa = 1.0, share[2][4];
      bool is_sr[2] = {true, true};
      int pair[1][2] = {{0, 1}};
      for (int s = 0; s < 2; ++s) {
        rho[s] = q[s][0];
        energy[s] = q[s][4];
        for (int c = 0; c < 3; ++c) {
          M[3 * s + c] = q[s][1 + c];
        }
      }
      int st = fluid_em_coupling_sr_coll_node_solve(
        2, mass, qbym, is_sr, eos, 1.0, false, hs[k], hs[k], 0.0, rho, energy, zero, 1,
        (const int(*)[2])pair, &kappa, zero, zero, B, zero, M, E, den, share
      );
      num_failed_node += st < 0;
      double e0 = energy[0] + energy[1], e1 = 0.5 * (E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
      for (int s = 0; s < 2; ++s) {
        double uu[3];
        e1 += energy[s] + den[s];
        num_bad += !(sr_coll_test_theta(&eos[s], rho[s], &M[3 * s], energy[s] + den[s], uu) > 0.0);
      }
      err_energy = fmax(err_energy, fabs(e1 - e0) / e0);
    }
  }
  TEST_CHECK(num_failed_node == 0);
  TEST_MSG("cold boosted pairs whose solve failed: %d of 9", num_failed_node);
  TEST_CHECK(num_bad == 0);
  TEST_MSG("new states that are not states: %d", num_bad);
  TEST_CHECK(err_energy < 1.0e-13);
  TEST_MSG("energy off by %.3e", err_energy);

  // a cell (1x) whose second node has a force that is not a number
  typedef void (*transform_t)(const double *in, double *out);
  int ns = 2, nn = 2;
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES] = {eos[0], eos[1]};
  double mass[GKYL_MAX_SPECIES] = {1.0, 1.0}, qbym[GKYL_MAX_SPECIES] = {-1.0, 1.0};
  bool has_energy[GKYL_MAX_SPECIES] = {true, true}, is_sr[GKYL_MAX_SPECIES] = {true, true};
  int pair[1][2] = {{0, 1}};
  double fq[2][5][2], Fq[2][3][2], fl[2][10], fl_in[2][10], frc[2][6], em[16] = {0.0}, kq[2];
  for (int n = 0; n < nn; ++n) {
    kq[n] = 1.0;
    for (int s = 0; s < ns; ++s) {
      double u[3] = {s == 0 ? 0.3 : -0.3, 0.1, 0.0}, q[5];
      sr_euler_cons_vars(&sr_eos[s], 1.0, 0.05, u, q);
      for (int c = 0; c < 5; ++c) {
        fq[s][c][n] = q[c];
      }
      for (int c = 0; c < 3; ++c) {
        Fq[s][c][n] = n == 1 && s == 0 && c == 0 ? NAN : 0.1;
      }
    }
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      fluid_em_coupling_1x_ser_p1_modal(fq[s][c], &fl[s][2 * c]);
    }
    for (int c = 0; c < 3; ++c) {
      fluid_em_coupling_1x_ser_p1_modal(Fq[s][c], &frc[s][2 * c]);
    }
  }
  memcpy(fl_in, fl, sizeof(fl));
  double accel[2][6] = {{0.0}}, ext_em[12] = {0.0}, app_current[6] = {0.0}, curl_current[6] = {0.0};
  double sh[2][8];
  const double *app_accel[GKYL_MAX_SPECIES] = {accel[0], accel[1]};
  const double *coef[1] = {kq}, *force[GKYL_MAX_SPECIES] = {frc[0], frc[1]};
  double *fluid[GKYL_MAX_SPECIES] = {fl[0], fl[1]}, *share_k[GKYL_MAX_SPECIES] = {sh[0], sh[1]};
  int num_failed = fluid_em_coupling_sr_coll_1x_ser_p1(
    ns, mass, qbym, has_energy, is_sr, sr_eos, 1.0, false, 0.4, 0.4, app_accel, ext_em, app_current,
    curl_current, NULL, NULL, NULL, 1, (const int(*)[2])pair, coef, force, share_k, fluid, em
  );
  TEST_CHECK(num_failed == 2);
  TEST_MSG("a force that is not a number: %d failed nodes of 2", num_failed);
  double err_kept = 0.0;
  for (int s = 0; s < ns; ++s) {
    for (int k = 0; k < 10; ++k) {
      err_kept = fmax(err_kept, fabs(fl[s][k] - fl_in[s][k]) / (1.0 + fabs(fl_in[s][k])));
    }
  }
  TEST_CHECK(err_kept < 1.0e-14);
  TEST_MSG("failed nodes changed their states by %.3e", err_kept);
}

// The time mean of E over the solve that the source step returns (E_mean): a pair at rest
// (Theta 1e-4, Synge gas, E_x = 1, kappa = 1) with an applied current J_x from h = 0.1 to 1e3,
// which at the larger steps takes the solve in parts. The applied current does the work
// -h J . E_mean, the change of the total energy (the species and eps0 |E|^2/2) to round-off; the
// mean of the fields before and after the step misses it in the steps taken in parts (by 4e3 at
// h = 1e3).
static void
test_sr_coll_mean_field(void)
{
  struct sr_euler_eos eos[2];
  eos[0] = eos[1] = sr_coll_test_eos(1);
  const double hs[5] = {0.1, 1.0, 10.0, 100.0, 1000.0}, js[2] = {1.0e-3, 1.0};
  double err_work = 0.0;
  int num_failed = 0, num_parts = 0;
  for (int k = 0; k < 5; ++k) {
    for (int a = 0; a < 2; ++a) {
      double mass[2] = {1.0, 1.0}, qbym[2] = {-1.0, 1.0}, rho[2], energy[2], M[6], den[2], q[5];
      double zero[6] = {0.0}, E[3] = {1.0, 0.0, 0.0}, B[3] = {0.0}, kappa = 1.0;
      double proj[2][GKYL_MAX_SPECIES];
      double app_current[3] = {js[a], 0.0, 0.0}, rep, wsh, E_mean[3], u[3] = {0.0};
      bool is_sr[2] = {true, true};
      int pair[1][2] = {{0, 1}};
      double e0 = 0.5;
      for (int s = 0; s < 2; ++s) {
        sr_euler_cons_vars(&eos[s], 1.0, 1.0e-4, u, q);
        rho[s] = q[0];
        energy[s] = q[4];
        e0 += q[4];
        for (int c = 0; c < 3; ++c) {
          M[3 * s + c] = q[1 + c];
        }
      }
      int st = fluid_em_coupling_sr_coll_node_split_step(
        2, mass, qbym, is_sr, eos, 1.0, false, hs[k], hs[k], false, 0.0, rho, energy, zero, 1,
        (const int(*)[2])pair, &kappa, zero, NULL, zero, B, app_current, M, E, den, proj, &rep,
        &wsh, E_mean
      );
      num_failed += st < 0;
      double e1 = 0.5 * (E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
      for (int s = 0; s < 2; ++s) {
        e1 += energy[s] + den[s];
      }
      const double work = -hs[k] * js[a] * E_mean[0];
      err_work = fmax(err_work, fabs(e1 - e0 - work) / e0);
      // the steps taken in parts: the mean over them is not the mean of the end fields
      num_parts += fabs(E_mean[0] - 0.5 * (1.0 + E[0])) > 1.0e-6;
    }
  }
  TEST_CHECK(num_failed == 0);
  TEST_MSG("solves that failed: %d of 10", num_failed);
  TEST_CHECK(num_parts >= 3);
  TEST_MSG("solves in parts: %d of 10", num_parts);
  TEST_CHECK(err_work < 1.0e-12);
  TEST_MSG("change of the energy against the work of the applied current %.3e", err_work);
}

TEST_LIST = {
  {"sr_coll_node_solve", test_sr_coll_node_solve},
  {"sr_coll_relax", test_sr_coll_relax},
  {"sr_coll_entropy", test_sr_coll_entropy},
  {"sr_coll_relabel", test_sr_coll_relabel},
  {"sr_coll_order", test_sr_coll_order},
  {"sr_coll_split_eq", test_sr_coll_split_eq},
  {"sr_coll_kernel_1x", test_sr_coll_kernel_1x},
  {"sr_coll_kernel_2x", test_sr_coll_kernel_2x},
  {"sr_coll_kernel_3x", test_sr_coll_kernel_3x},
  {"sr_coll_failure", test_sr_coll_failure},
  {"sr_coll_mean_field", test_sr_coll_mean_field},
  {"sr_coll_split_delta", test_sr_coll_split_delta},
  {NULL, NULL}
};
