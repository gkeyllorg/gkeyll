// Unit tests of the special relativistic Euler equation object (wv_sr_euler): equations of state,
// primitive recovery, fluxes, the Lax, HLL and HLLC Riemann solvers, and the eigensystem of the
// flux Jacobian with the Riemann variables of the object.
#include <acutest.h>

#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

// Equations of state tested: ideal 5/3, ideal 4/3, RC and Synge with vdim 1, 2, 3.
static const struct gkyl_wv_sr_euler_inp eos_inp[] = {
  {.eos = WV_SR_EULER_EOS_IDEAL, .gas_gamma = 5.0 / 3.0},
  {.eos = WV_SR_EULER_EOS_IDEAL, .gas_gamma = 4.0 / 3.0},
  {.eos = WV_SR_EULER_EOS_RC},
  {.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 1},
  {.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 2},
  {.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 3},
};
static const int num_eos = sizeof(eos_inp) / sizeof(eos_inp[0]);

static const enum gkyl_wv_sr_euler_rp rp_types[] = {
  WV_SR_EULER_RP_HLLC, WV_SR_EULER_RP_HLL, WV_SR_EULER_RP_LAX
};

// Uniform deviate in [0, 1) from a 64-bit linear congruential generator.
static double
rnd(uint64_t *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*state >> 11) * 0x1.0p-53;
}

// Random primitive state: Theta in [tmin, tmax] and W in [1, wmax] log-uniform, rho in
// [1e-2, 1e2] log-uniform, random direction of u.
static void
random_prim(
  uint64_t *st, double tmin, double tmax, double wmax, double *rho, double *theta, double u[3]
)
{
  *rho = pow(10.0, -2.0 + 4.0 * rnd(st));
  *theta = tmin * pow(tmax / tmin, rnd(st));
  double w = pow(wmax, rnd(st)), um = sqrt(w * w - 1.0);
  double c = 2.0 * rnd(st) - 1.0, ph = 2.0 * M_PI * rnd(st), sn = sqrt(1.0 - c * c);
  u[0] = um * c;
  u[1] = um * sn * cos(ph);
  u[2] = um * sn * sin(ph);
}

// h - 1 and h' of the Synge gas against 40-digit Bessel ratios (vdim 1, 2, 3).
static const double synge_ref[3][7][3] = {
  {{1e-8, 1.5000000037499999625e-8, 1.5000000074999998875},
   {1e-3, 0.0015003746254913455994, 1.5007488769645423416},
   {0.1, 0.15341725074794522009, 1.565382090143522765},
   {1, 1.6994839355937723439, 1.8112382882524749996},
   {10, 19.246306804975629056, 1.9847626490806640688},
   {1e4, 19999.000932627237166, 1.9999999167372675854},
   {1e9, 1999999999.0000000208, 1.9999999999999999802}},
  {{1e-8, 2.0000000099999999e-8, 2.0000000199999997},
   {1e-3, 0.002000999000999000999, 2.001997003995005993},
   {0.1, 0.20909090909090909091, 2.1735537190082644628},
   {1, 2.5, 2.75},
   {10, 29.090909090909090909, 2.9917355371900826446},
   {1e4, 29999.000099990001, 2.9999999900019997},
   {1e9, 2999999999.000000001, 2.999999999999999999}},
  {{1e-8, 2.5000000187499998125e-8, 2.5000000374999994375},
   {1e-3, 0.0025018731260560865201, 2.5037443792257378913},
   {0.1, 0.2669889403436091893, 2.823349521878290948},
   {1, 3.3704411746314179401, 3.7514498122434414974},
   {10, 39.049391724112085721, 3.9951580873422666397},
   {1e4, 39999.000049999997668, 3.9999999950000006745},
   {1e9, 3999999999.0000000005, 3.9999999999999999995}}
};

void
test_eos_values(void)
{
  for (int d = 1; d <= 3; ++d) {
    struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, d);
    for (int i = 0; i < 7; ++i) {
      double hm1, dh;
      sr_euler_eos_hm1_dh(&eos, synge_ref[d - 1][i][0], &hm1, &dh);
      TEST_CHECK(gkyl_compare_double(hm1, synge_ref[d - 1][i][1], 2e-15));
      TEST_CHECK(gkyl_compare_double(dh, synge_ref[d - 1][i][2], 2e-15));
      TEST_MSG(
        "vdim %d, Theta %g: h - 1 %.17g (ref %.17g), h' %.17g (ref %.17g)", d,
        synge_ref[d - 1][i][0], hm1, synge_ref[d - 1][i][1], dh, synge_ref[d - 1][i][2]
      );
    }
  }
  // Ideal and RC against their closed forms; the limits h'(0) = 1 + k for every equation of state,
  // and a causal sound speed.
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    double hm1, dh;
    sr_euler_eos_hm1_dh(&eos, 0.0, &hm1, &dh);
    TEST_CHECK(hm1 == 0.0 && gkyl_compare_double(dh, 1.0 + eos.k, 1e-15));
    for (double th = 1e-10; th < 1e12; th *= 3.7) {
      sr_euler_eos_hm1_dh(&eos, th, &hm1, &dh);
      double cs2 = sr_euler_cs2(th, 1.0 + hm1, dh);
      TEST_CHECK(cs2 > 0.0 && cs2 <= 1.0);
      TEST_CHECK((hm1 - th) >= eos.k * th * (1.0 - 1e-14)); // eps >= k Theta
      if (eos.type == WV_SR_EULER_EOS_IDEAL) {
        TEST_CHECK(gkyl_compare_double(hm1, eos.gfac * th, 1e-15));
      }
      if (eos.type == WV_SR_EULER_EOS_RC) {
        TEST_CHECK(gkyl_compare_double(
          1.0 + hm1, 2.0 * (6.0 * th * th + 4.0 * th + 1.0) / (3.0 * th + 2.0), 1e-14
        ));
      }
    }
  }
}

void
test_theta_of_eps(void)
{
  // eps(Theta(eps)) = eps: exact forms to round-off, the Synge tables to 2e-11.
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    double tol = (eos.type == WV_SR_EULER_EOS_SYNGE && eos.vdim != 2) ? 2e-11 : 1e-14;
    for (double eps = 1e-12; eps < 1e9; eps *= 2.3) {
      double th = sr_euler_eos_theta_of_eps(&eos, eps), hm1, dh;
      sr_euler_eos_hm1_dh(&eos, th, &hm1, &dh);
      TEST_CHECK(gkyl_compare_double(hm1 - th, eps, tol));
      TEST_MSG("eos %d, eps %g: eps(Theta(eps)) %.17g", e, eps, hm1 - th);
    }
    TEST_CHECK(sr_euler_eos_theta_of_eps(&eos, 0.0) == 0.0);
  }
}

void
test_prim_round_trip(void)
{
  // Recovery error measured against the conditioning of each state: a relative change eps of tau
  // moves Theta by about eps (tau/D)/(Theta f').
  uint64_t st = 7;
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    double worst = 0.0;
    int maxit = 0;
    for (int n = 0; n < 20000; ++n) {
      double rho, th, u[3], q[5];
      random_prim(&st, 1e-8, 1e4, 1e3, &rho, &th, u);
      sr_euler_cons_vars(&eos, rho, th, u, q);
      struct sr_euler_prim prim;
      int it = sr_euler_prim_vars(&eos, q, &prim);
      maxit = it > maxit ? it : maxit;
      double hm1, dh;
      sr_euler_eos_hm1_dh(&eos, th, &hm1, &dh);
      double h = 1.0 + hm1, u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], w = sqrt(1.0 + u2);
      double fp = (dh * (1.0 - u2 / (w * w) * th / h) - 1.0) / w;
      double cond = DBL_EPSILON * (q[4] / q[0]) / (th * fp);
      if (cond < 1e-3) {
        worst = fmax(worst, fabs(prim.theta / th - 1.0) / cond);
        TEST_CHECK(gkyl_compare_double(prim.rho, rho, 1e3 * cond + 1e-14));
        for (int c = 0; c < 3; ++c) {
          TEST_CHECK(fabs(prim.u[c] - u[c]) <= (1e3 * cond + 1e-14) * sqrt(u2 + 1.0));
        }
      }
    }
    TEST_CHECK(worst < 10.0);
    TEST_MSG("eos %d: worst error/conditioning %.2f", e, worst);
    TEST_CHECK(maxit <= (eos.type == WV_SR_EULER_EOS_SYNGE && eos.vdim == 1 ? 30 : 12));
    TEST_MSG("eos %d: most Newton steps %d", e, maxit);
  }
}

void
test_prim_cold(void)
{
  // q = 0 exactly returns the cold state with finite primitives; Theta = 0 round trips.
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 3);
  double S[3] = {3.0, -1.0, 0.5}, D = 2.0, s2 = S[0] * S[0] + S[1] * S[1] + S[2] * S[2];
  double q[5] = {D, S[0], S[1], S[2], s2 / (D + sqrt(D * D + s2))};
  struct sr_euler_prim prim;
  sr_euler_prim_vars(&eos, q, &prim);
  TEST_CHECK(prim.theta == 0.0 && prim.h == 1.0 && prim.cs2 == 0.0);
  TEST_CHECK(gkyl_compare_double(prim.u[0], S[0] / D, 1e-15));
  TEST_CHECK(gkyl_compare_double(prim.rho, D / sqrt(1.0 + s2 / (D * D)), 1e-15));
}

void
test_check_inv(void)
{
  struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eos_inp[0]);
  double S2 = 4.0 + 1.0, D = 1.0, qb = S2 / (D + sqrt(D * D + S2));
  double good[5] = {D, 2.0, 1.0, 0.0, qb * (1.0 + 1e-12)};
  double bad_q[5] = {D, 2.0, 1.0, 0.0, qb * (1.0 - 1e-12)};
  double bad_d[5] = {-1e-10, 0.0, 0.0, 0.0, 1.0};
  TEST_CHECK(gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, good));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, bad_q));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, bad_d));
  gkyl_wv_eqn_release(eqn);
}

void
test_flux_rotation(void)
{
  // Fluxes in each direction (by rotation to the local frame) against the closed form
  // F^j = [D v^j, S^i v^j + p delta^ij, S^j - D v^j].
  struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eos_inp[5]);
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  double rho = 1.3, th = 0.7, u[3] = {0.4, -1.1, 2.0}, q[5];
  sr_euler_cons_vars(&wv->eos, rho, th, u, q);
  double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), p = rho * th;
  double norm[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double tau1[3][3] = {{0, 1, 0}, {1, 0, 0}, {1, 0, 0}};
  double tau2[3][3] = {{0, 0, 1}, {0, 0, -1}, {0, 1, 0}};
  for (int d = 0; d < 3; ++d) {
    double ql[5], fl[5], f[5], qg[5];
    gkyl_wv_eqn_rotate_to_local(eqn, tau1[d], tau2[d], norm[d], q, ql);
    struct sr_euler_prim prim;
    sr_euler_prim_vars(&wv->eos, ql, &prim);
    sr_euler_flux(ql, &prim, fl);
    gkyl_wv_eqn_rotate_to_global(eqn, tau1[d], tau2[d], norm[d], fl, f);
    double vd = u[d] / w;
    double fref[5] = {q[0] * vd, q[1] * vd, q[2] * vd, q[3] * vd, q[1 + d] - q[0] * vd};
    fref[1 + d] += p;
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(gkyl_compare_double(f[m], fref[m], 1e-13));
    }
    gkyl_wv_eqn_rotate_to_global(eqn, tau1[d], tau2[d], norm[d], ql, qg);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(gkyl_compare_double(qg[m], q[m], 1e-15));
    }
  }
  // Public state maps.
  double v[5], q2[5];
  gkyl_wv_sr_euler_prim_vars(eqn, q, v);
  gkyl_wv_sr_euler_cons_vars(eqn, v[0], v[1], &v[2], q2);
  for (int m = 0; m < 5; ++m) {
    TEST_CHECK(gkyl_compare_double(q2[m], q[m], 1e-13));
  }
  gkyl_wv_eqn_release(eqn);
}

// Waves, speeds and fluctuations of a Riemann problem in the local frame.
static double
solve_rp(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double *waves, double *s, double *amdq, double *apdq
)
{
  double delta[5];
  for (int i = 0; i < 5; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  double smax =
    gkyl_wv_eqn_waves(eqn, ctest_wv_geom, ctest_wv_dir, type, delta, ql, qr, 1.0, 1.0, waves, s);
  gkyl_wv_eqn_qfluct(eqn, ctest_wv_geom, ctest_wv_dir, type, ql, qr, 1.0, 1.0, waves, s, amdq, apdq);
  return smax;
}

void
test_riemann_properties(void)
{
  // For random admissible pairs: sum of waves = jump, sum of s W = flux jump, amdq + apdq = flux
  // jump, ordered speeds bounded by the returned maximum, left-right antisymmetry; trivial problems
  // give zero waves.
  uint64_t st = 11;
  for (int e = 0; e < num_eos; ++e) {
    for (int r = 0; r < 3; ++r) {
      struct gkyl_wv_sr_euler_inp inp = eos_inp[e];
      inp.rp_type = rp_types[r];
      struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&inp);
      int nw = eqn->num_waves;
      for (int n = 0; n < 500; ++n) {
        double rl, tl, ul[3], rr, tr, ur[3], ql[5], qr[5];
        random_prim(&st, 1e-4, 1e2, 30.0, &rl, &tl, ul);
        random_prim(&st, 1e-4, 1e2, 30.0, &rr, &tr, ur);
        gkyl_wv_sr_euler_cons_vars(eqn, rl, tl, ul, ql);
        gkyl_wv_sr_euler_cons_vars(eqn, rr, tr, ur, qr);
        double fj[5], waves[15], s[3], amdq[5], apdq[5];
        gkyl_wv_eqn_flux_jump(eqn, ctest_wv_geom, ctest_wv_dir, ql, qr, fj);
        for (int type = 0; type < 2; ++type) {
          double smax = solve_rp(eqn, type, ql, qr, waves, s, amdq, apdq);
          double scale_q = 0.0, scale_f = 0.0;
          for (int i = 0; i < 5; ++i) {
            scale_q = fmax(scale_q, fmax(fabs(ql[i]), fabs(qr[i])));
            scale_f = fmax(scale_f, fabs(fj[i]));
          }
          for (int i = 0; i < 5; ++i) {
            double sw = 0.0, ssw = 0.0;
            for (int k = 0; k < nw; ++k) {
              sw += waves[5 * k + i];
              ssw += s[k] * waves[5 * k + i];
            }
            TEST_CHECK(fabs(sw - (qr[i] - ql[i])) <= 1e-12 * scale_q);
            TEST_CHECK(fabs(ssw - fj[i]) <= 1e-11 * fmax(scale_f, smax * scale_q));
            TEST_CHECK(fabs(amdq[i] + apdq[i] - fj[i]) <= 1e-11 * fmax(scale_f, smax * scale_q));
          }
          for (int k = 0; k + 1 < nw; ++k) {
            TEST_CHECK(s[k] <= s[k + 1] || (type == 1 && k == 1));
          }
          for (int k = 0; k < nw; ++k) {
            TEST_CHECK(fabs(s[k]) <= smax * (1.0 + 1e-15) && smax < 1.0);
          }
        }
        // Antisymmetry under exchange of the states.
        double amdq2[5], apdq2[5];
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, qr, ql, waves, s, amdq2, apdq2);
        for (int i = 0; i < 5; ++i) {
          TEST_CHECK(
            fabs((amdq[i] + apdq[i]) + (amdq2[i] + apdq2[i])) <= 1e-11 * fmax(fabs(fj[i]), 1.0)
          );
        }
        // Trivial problem.
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, ql, waves, s, amdq, apdq);
        double wmax = 0.0, fmx = 0.0;
        for (int i = 0; i < 5; ++i) {
          for (int k = 0; k < nw; ++k) {
            wmax = fmax(wmax, fabs(waves[5 * k + i]) / (ql[0] + ql[4]));
          }
          fmx = fmax(fmx, (fabs(amdq[i]) + fabs(apdq[i])) / (ql[0] + ql[4]));
        }
        // The HLLC star states depend on lambda* through 1/(lambda - lambda*), so their round-off
        // grows in narrow (supersonic, cold) brackets, to about 1e-10 |lambda|/(lambda - lambda*)
        // of the state with the conditioning factor; the fluctuations do not. Fast-math may round
        // the two recoveries of the same state differently, which the conditioning of hot vdim 1
        // Synge states amplifies above round-off.
        TEST_CHECK(wmax <= (rp_types[r] == WV_SR_EULER_RP_HLLC ? 1e-8 : 1e-12) && fmx <= 1e-12);
        TEST_MSG(
          "eos %d, rp %d: trivial problem, largest wave %.1e, fluctuation %.1e (relative to E)", e,
          r, wmax, fmx
        );
      }
      gkyl_wv_eqn_release(eqn);
    }
  }
}

void
test_hllc_contact(void)
{
  // An isolated contact (equal p and u, any tangential velocity) is resolved exactly: zero outer
  // waves, contact speed v_x.
  for (int e = 0; e < num_eos; ++e) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eos_inp[e]);
    double u[3] = {0.3, 0.8, -0.2}, ql[5], qr[5];
    gkyl_wv_sr_euler_cons_vars(eqn, 1.0, 2.0, u, ql);
    gkyl_wv_sr_euler_cons_vars(eqn, 0.125, 16.0, u, qr);
    double waves[15], s[3], amdq[5], apdq[5];
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
    double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    TEST_CHECK(gkyl_compare_double(s[1], u[0] / w, 1e-14));
    for (int i = 0; i < 5; ++i) {
      TEST_CHECK(fabs(waves[i]) <= 1e-14 * qr[4] && fabs(waves[10 + i]) <= 1e-14 * qr[4]);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_degenerate_bracket(void)
{
  // A cold, uniform flow at W = 7e4 (lambda+- within 1e-12 of 1) and two cold beams head on: the
  // fluctuations are finite and the uniform problem has none.
  for (int r = 0; r < 3; ++r) {
    struct gkyl_wv_sr_euler_inp inp = eos_inp[1];
    inp.rp_type = rp_types[r];
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&inp);
    double v = 1.0 - 1.0e-10, w = 1.0 / sqrt((1.0 - v) * (1.0 + v));
    double u[3] = {w * v, 0.0, 0.0}, um[3] = {-w * v, 0.0, 0.0}, q[5], qm[5];
    gkyl_wv_sr_euler_cons_vars(eqn, 1.0, 1.0e-4 / 3.0, u, q);
    gkyl_wv_sr_euler_cons_vars(eqn, 1.0, 1.0e-4 / 3.0, um, qm);
    double waves[15], s[3], amdq[5], apdq[5];
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q, q, waves, s, amdq, apdq);
    double e = q[0] + q[4];
    for (int i = 0; i < 5; ++i) {
      TEST_CHECK(
        isfinite(amdq[i]) && isfinite(apdq[i]) && fabs(amdq[i]) + fabs(apdq[i]) <= 1e-15 * e
      );
      TEST_MSG(
        "rp %d: uniform flow, (|amdq| + |apdq|)/E = %.1e", r, (fabs(amdq[i]) + fabs(apdq[i])) / e
      );
      for (int k = 0; k < eqn->num_waves; ++k) {
        TEST_CHECK(fabs(waves[5 * k + i]) <= 1e-7 * e);
        TEST_MSG("rp %d: uniform flow, |wave %d|/E = %.1e", r, k, fabs(waves[5 * k + i]) / e);
      }
    }
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q, qm, waves, s, amdq, apdq);
    for (int i = 0; i < 5; ++i) {
      TEST_CHECK(isfinite(amdq[i]) && isfinite(apdq[i]));
    }
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_first_order_positivity(void)
{
  // First-order update of random admissible triples, U_i - nu/alpha (A+dQ_{i-1/2} + A-dQ_{i+1/2}),
  // at nu = 2/3 (the sub-updates of p = 1 DG at lambda alpha = 1/3): admissible every time.
  uint64_t st = 5;
  for (int e = 0; e < num_eos; ++e) {
    for (int r = 0; r < 3; ++r) {
      struct gkyl_wv_sr_euler_inp inp = eos_inp[e];
      inp.rp_type = rp_types[r];
      struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&inp);
      int nbad = 0;
      for (int n = 0; n < 2000; ++n) {
        double q[3][5], amax = 0.0;
        for (int c = 0; c < 3; ++c) {
          double rho, th, u[3];
          random_prim(&st, 1e-4, 10.0, 10.0, &rho, &th, u);
          gkyl_wv_sr_euler_cons_vars(eqn, rho, th, u, q[c]);
          amax = fmax(amax, gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q[c]));
        }
        double waves[15], s[3], amdq_l[5], apdq_l[5], amdq_r[5], apdq_r[5], qn[5];
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q[0], q[1], waves, s, amdq_l, apdq_l);
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q[1], q[2], waves, s, amdq_r, apdq_r);
        for (int i = 0; i < 5; ++i) {
          qn[i] = q[1][i] - (2.0 / 3.0) / amax * (apdq_l[i] + amdq_r[i]);
        }
        nbad += !gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qn);
      }
      TEST_CHECK(nbad == 0);
      TEST_MSG("eos %d, rp %d: %d inadmissible updates", e, r, nbad);
      gkyl_wv_eqn_release(eqn);
    }
  }
}

// Units of the eigensystem of a state. Of the amplitudes: [D, D, rho, vu, vu] with vu = c_s/W^2,
// a change of the velocity of the size of the sound speed that keeps |v| < 1. Of the components of
// a jump: the largest component among the jumps of the unit amplitudes. Returns the condition
// number of the eigenvectors in these units, the largest amplitude of a jump of unit components
// (of the order of W^2: the eigenvectors of a fast flow are parallel to within 1/W^2).
static double
eig_units(
  const struct sr_euler_eos *eos, const double *q, const struct sr_euler_eig *eig, double *q_unit,
  double *amp_unit
)
{
  struct sr_euler_prim prim;
  sr_euler_prim_vars(eos, q, &prim);
  amp_unit[0] = amp_unit[1] = q[0];
  amp_unit[2] = prim.rho;
  amp_unit[3] = amp_unit[4] = sqrt(prim.cs2) * eig->winv * eig->winv;
  for (int i = 0; i < 5; ++i) {
    q_unit[i] = 0.0;
  }
  for (int k = 0; k < 5; ++k) {
    double amp[5] = {0.0}, r[5];
    amp[k] = amp_unit[k];
    sr_euler_char_recomp(eig, amp, r);
    for (int i = 0; i < 5; ++i) {
      q_unit[i] = fmax(q_unit[i], fabs(r[i]));
    }
  }
  double amp_sum[5] = {0.0}, cond = 0.0;
  for (int i = 0; i < 5; ++i) {
    double dq[5] = {0.0}, amp[5];
    dq[i] = q_unit[i];
    sr_euler_char_amp(eig, dq, amp);
    for (int k = 0; k < 5; ++k) {
      amp_sum[k] += fabs(amp[k]) / amp_unit[k];
    }
  }
  for (int k = 0; k < 5; ++k) {
    cond = fmax(cond, amp_sum[k]);
  }
  return cond;
}

// A state of the tests of the eigensystem: at rest, a flow along the normal, a flow across it,
// then random states with Theta in [1e-6, 1e2] and W up to wmax, in any direction.
static void
eig_state(const struct sr_euler_eos *eos, uint64_t *st, int n, double wmax, double *q)
{
  const double u_fixed[3][3] = {{0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}, {0.0, -0.9, 1.2}};
  double rho = 1.3, theta = 0.4, u[3];
  if (n < 3) {
    for (int i = 0; i < 3; ++i) {
      u[i] = u_fixed[n][i];
    }
  } else {
    random_prim(st, 1e-6, 1e2, wmax, &rho, &theta, u);
  }
  sr_euler_cons_vars(eos, rho, theta, u, q);
}

void
test_eig_roundtrip(void)
{
  // sr_euler_char_recomp inverts sr_euler_char_amp, and the reverse, for the unit jumps and random
  // jumps (unit amplitudes and random amplitudes) in the units of each state, at Lorentz factors
  // up to 50. The amplitudes of the jump of given amplitudes are compared in the units of the
  // amplitudes, and the jump of the amplitudes of a given jump in the units of the jump plus the
  // sizes of the terms of its recomposition (the amplitudes of a jump of unit components are of
  // the size of the condition number, and cancel): both to round-off times the condition number of
  // the eigenvectors.
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    uint64_t st = 31;
    double worst_dq = 0.0, worst_amp = 0.0, cond_max = 0.0;
    for (int n = 0; n < 300; ++n) {
      double q[5], q_unit[5], amp_unit[5];
      eig_state(&eos, &st, n, 50.0, q);
      struct sr_euler_eig eig;
      sr_euler_eig_state(&eos, q, &eig);
      double cond = eig_units(&eos, q, &eig, q_unit, amp_unit);
      cond_max = fmax(cond_max, cond);
      for (int m = 0; m < 10; ++m) {
        double dq[5], amp[5], dq_back[5], amp_back[5], terms[5] = {0.0};
        for (int i = 0; i < 5; ++i) {
          double coeff = m < 5 ? (i == m ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          dq[i] = coeff * q_unit[i];
        }
        sr_euler_char_amp(&eig, dq, amp);
        sr_euler_char_recomp(&eig, amp, dq_back);
        for (int k = 0; k < 5; ++k) {
          double amp_k[5] = {0.0}, term[5];
          amp_k[k] = amp[k];
          sr_euler_char_recomp(&eig, amp_k, term);
          for (int i = 0; i < 5; ++i) {
            terms[i] += fabs(term[i]);
          }
        }
        for (int i = 0; i < 5; ++i) {
          double scale = (q_unit[i] + terms[i]) * cond;
          worst_dq = fmax(worst_dq, fabs(dq_back[i] - dq[i]) / scale);
        }

        for (int i = 0; i < 5; ++i) {
          double coeff = m < 5 ? (i == m ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          amp[i] = coeff * amp_unit[i];
        }
        sr_euler_char_recomp(&eig, amp, dq);
        sr_euler_char_amp(&eig, dq, amp_back);
        for (int i = 0; i < 5; ++i) {
          worst_amp = fmax(worst_amp, fabs(amp_back[i] - amp[i]) / (amp_unit[i] * cond));
        }
      }
    }
    TEST_CHECK(worst_dq <= 8.0 * DBL_EPSILON && worst_amp <= 8.0 * DBL_EPSILON);
    TEST_MSG(
      "eos %d: recomp(amp(dq)) - dq %.2f, amp(recomp(amp)) - amp %.2f of eps cond (largest "
      "condition number %.3g)",
      e, worst_dq / DBL_EPSILON, worst_amp / DBL_EPSILON, cond_max
    );
  }
}

void
test_eig_eigenvectors(void)
{
  // The jump of each unit amplitude is an eigenvector of the Jacobian of the flux, with the speed
  // of sr_euler_char_speeds: the fourth-order centred difference of the flux along it is the speed
  // times the jump. The steps are 1e-3 of the unit amplitude, shortened to change the
  // admissibility function sr_euler_q by no more than 1e-3 of its value (the flux of a hot or fast
  // gas bends within its distance to the edge of the admissible states). Lorentz factors up to 10.
  // The acoustic speeds are those of sr_euler_speeds, which takes the sound speed of the recovery:
  // that of Theta with h and h' of its last iterate. The sound of the hot Synge gas with vdim 1
  // moves near the speed of light: its recovery is ill-conditioned (wider tolerance of the
  // differences), and its speeds amplify the difference of the two sound speeds.
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    uint64_t st = 41;
    double worst = 0.0, worst_speed = 0.0;
    for (int n = 0; n < 200; ++n) {
      double q[5], q_unit[5], amp_unit[5], s[5], lm, lp;
      eig_state(&eos, &st, n, 10.0, q);
      struct sr_euler_eig eig;
      sr_euler_eig_state(&eos, q, &eig);
      eig_units(&eos, q, &eig, q_unit, amp_unit);
      sr_euler_char_speeds(&eig, s);
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&eos, q, &prim);
      sr_euler_speeds(&prim, &lm, &lp);
      worst_speed = fmax(worst_speed, fmax(fabs(s[0] - lm), fabs(s[1] - lp)));
      for (int k = 0; k < 5; ++k) {
        double amp[5] = {0.0}, r[5], jac_r[5] = {0.0}, q_plus[5], q_minus[5];
        amp[k] = amp_unit[k];
        sr_euler_char_recomp(&eig, amp, r);
        double step = 1.0e-3;
        for (int i = 0; i < 5; ++i) {
          q_plus[i] = q[i] + step * r[i];
          q_minus[i] = q[i] - step * r[i];
        }
        double adm = sr_euler_q(q);
        double adm_change = fmax(fabs(sr_euler_q(q_plus) - adm), fabs(sr_euler_q(q_minus) - adm));
        step *= fmin(1.0, step * adm / adm_change);
        const double weights[2] = {8.0, -1.0};
        for (int o = 0; o < 2; ++o) {
          double f_plus[5], f_minus[5];
          for (int i = 0; i < 5; ++i) {
            q_plus[i] = q[i] + (o + 1) * step * r[i];
            q_minus[i] = q[i] - (o + 1) * step * r[i];
          }
          struct sr_euler_prim prim_plus, prim_minus;
          sr_euler_prim_vars(&eos, q_plus, &prim_plus);
          sr_euler_prim_vars(&eos, q_minus, &prim_minus);
          sr_euler_flux(q_plus, &prim_plus, f_plus);
          sr_euler_flux(q_minus, &prim_minus, f_minus);
          for (int i = 0; i < 5; ++i) {
            jac_r[i] += weights[o] * (f_plus[i] - f_minus[i]) / (12.0 * step);
          }
        }
        for (int i = 0; i < 5; ++i) {
          worst = fmax(worst, fabs(jac_r[i] - s[k] * r[i]) / q_unit[i]);
        }
      }
    }
    bool is_stiff = eos.type == WV_SR_EULER_EOS_SYNGE && eos.vdim == 1;
    TEST_CHECK(
      worst <= (is_stiff ? 5.0e-8 : 2.0e-9) && worst_speed <= (is_stiff ? 1.0e-8 : 1.0e-12)
    );
    TEST_MSG(
      "eos %d: |J r - s r| %.2e in the units of the jumps, acoustic speeds - sr_euler_speeds %.2e",
      e, worst, worst_speed
    );
  }
}

void
test_eig_mirror(void)
{
  // The mirror image along x of a state and of a jump (S_x and its jump change sign) exchanges the
  // two acoustic waves: their speeds change sign, to the last bit, and their amplitudes are
  // exchanged. The speed v_x of the other three waves changes sign, to the last bit, and their
  // amplitudes (changes of rho, v_y and v_z, which the mirror leaves as they are) do not change.
  // The amplitudes are those of jumps of unit and random amplitudes, and agree to round-off times
  // the condition number of the eigenvectors (to the last bit without the contraction of
  // multiply-adds, which rounds the mirror-image formulas of the eigensystem differently).
  for (int e = 0; e < num_eos; ++e) {
    struct sr_euler_eos eos =
      sr_euler_eos_init(eos_inp[e].eos, eos_inp[e].gas_gamma, eos_inp[e].vdim);
    uint64_t st = 43;
    int num_speed_diff = 0;
    double worst_acoustic = 0.0, worst_other = 0.0;
    for (int n = 0; n < 300; ++n) {
      double q[5], q_unit[5], amp_unit[5], s[5], s_mirror[5];
      eig_state(&eos, &st, n, 50.0, q);
      const double q_mirror[5] = {q[0], -q[1], q[2], q[3], q[4]};
      struct sr_euler_eig eig, eig_mirror;
      sr_euler_eig_state(&eos, q, &eig);
      sr_euler_eig_state(&eos, q_mirror, &eig_mirror);
      double cond = eig_units(&eos, q, &eig, q_unit, amp_unit);
      sr_euler_char_speeds(&eig, s);
      sr_euler_char_speeds(&eig_mirror, s_mirror);
      num_speed_diff += !(s_mirror[0] == -s[1] && s_mirror[1] == -s[0] && s_mirror[2] == -s[2]);
      for (int m = 0; m < 10; ++m) {
        double dq[5], dq_mirror[5], amp[5], amp_mirror[5];
        for (int i = 0; i < 5; ++i) {
          double coeff = m < 5 ? (i == m ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          amp[i] = coeff * amp_unit[i];
        }
        sr_euler_char_recomp(&eig, amp, dq);
        for (int i = 0; i < 5; ++i) {
          dq_mirror[i] = i == 1 ? -dq[i] : dq[i];
        }
        sr_euler_char_amp(&eig, dq, amp);
        sr_euler_char_amp(&eig_mirror, dq_mirror, amp_mirror);
        worst_acoustic = fmax(worst_acoustic, fabs(amp_mirror[0] - amp[1]) / (amp_unit[1] * cond));
        worst_acoustic = fmax(worst_acoustic, fabs(amp_mirror[1] - amp[0]) / (amp_unit[0] * cond));
        for (int k = 2; k < 5; ++k) {
          worst_other = fmax(worst_other, fabs(amp_mirror[k] - amp[k]) / (amp_unit[k] * cond));
        }
      }
    }
    TEST_CHECK(num_speed_diff == 0);
    TEST_MSG("eos %d: the speeds of %d mirror images differ", e, num_speed_diff);
    TEST_CHECK(worst_acoustic <= 4.0 * DBL_EPSILON && worst_other <= 4.0 * DBL_EPSILON);
    TEST_MSG(
      "eos %d: amplitudes of the mirror image, acoustic %.2f, others %.2f of eps cond", e,
      worst_acoustic / DBL_EPSILON, worst_other / DBL_EPSILON
    );
  }
}

// The parts of a jump in the characteristic fields of a state are the vectors of its
// characteristic amplitudes at the eigensystem of the state, one amplitude each (sr_euler_char_amp
// and sr_euler_char_recomp), and they add up to the jump, for each equation of state: to round-off
// times the condition number of the eigenvectors, and for the parts of two compiled copies of the
// recovery also times that of the recovery, W^2 (1 + 1/Theta).
void
test_riem(void)
{
  const enum gkyl_wv_sr_euler_eos types[3] = {
    WV_SR_EULER_EOS_IDEAL, WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_SYNGE
  };
  for (int e = 0; e < 3; ++e) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = types[e],
      .gas_gamma = 5.0 / 3.0,
      .vdim = 3,
    });
    struct sr_euler_eos eos = sr_euler_eos_init(types[e], 5.0 / 3.0, 3);
    uint64_t st = 43;
    double worst_part = 0.0, worst_sum = 0.0;
    for (int n = 0; n < 200; ++n) {
      double q[5], q_unit[5], amp_unit[5], dq[5], w_ref[5], parts[25], speeds[5], sum[5] = {0.0};
      eig_state(&eos, &st, n, 10.0, q);
      struct sr_euler_eig eig;
      sr_euler_eig_state(&eos, q, &eig);
      double cond = eig_units(&eos, q, &eig, q_unit, amp_unit);
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&eos, q, &prim);
      double cond_prim = prim.w * prim.w * (1.0 + 1.0 / prim.theta);
      for (int i = 0; i < 5; ++i) {
        dq[i] = (2.0 * rnd(&st) - 1.0) * q_unit[i];
      }
      sr_euler_char_amp(&eig, dq, w_ref);
      eqn->char_parts_func(eqn, ctest_wv_geom, ctest_wv_dir, q, dq, parts, speeds);
      for (int p = 0; p < 5; ++p) {
        double amp[5] = {0.0}, part_ref[5];
        amp[p] = w_ref[p];
        sr_euler_char_recomp(&eig, amp, part_ref);
        for (int i = 0; i < 5; ++i) {
          worst_part =
            fmax(worst_part, fabs(parts[5 * p + i] - part_ref[i]) / (q_unit[i] * cond * cond_prim));
          sum[i] += parts[5 * p + i];
        }
      }
      for (int i = 0; i < 5; ++i) {
        worst_sum = fmax(worst_sum, fabs(sum[i] - dq[i]) / (q_unit[i] * cond));
      }
    }
    TEST_CHECK(worst_part <= 1.0e-12 && worst_sum <= 1.0e-12);
    TEST_MSG(
      "equation of state %d: parts - char_recomp(char_amp) %.2e, sum of the parts - dq %.2e in "
      "units of the conditioning",
      e, worst_part, worst_sum
    );
    gkyl_wv_eqn_release(eqn);
  }
}

// The parts of a vector in the characteristic fields of a state with their speeds are the
// eigen-decomposition of the Jacobian of the flux in the frame of a face: the parts add up to the
// vector, and the eigenvector relation of every part and the product of the Jacobian with the
// vector hold against centred differences of the flux, at random states.
static void
test_char_speeds(void)
{
  double gas_gamma = 5.0 / 3.0;
  const struct gkyl_wv_sr_euler_inp inps[2] = {
    {.eos = WV_SR_EULER_EOS_IDEAL, .gas_gamma = gas_gamma},
    {.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 3},
  };
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&inps[n % 2]);
    double rho = ctest_wv_rand_in(&seed, 0.5, 1.5), pr = ctest_wv_rand_in(&seed, 0.3, 1.3);
    double vel[3], vel_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      vel[i] = ctest_wv_rand_in(&seed, -0.4, 0.4);
      vel_sq += vel[i] * vel[i];
    }
    double lorentz = 1.0 / sqrt(1.0 - vel_sq),
           enth = 1.0 + gas_gamma / (gas_gamma - 1.0) * pr / rho;
    double q[5] = {
      rho * lorentz, 0.0, 0.0, 0.0, rho * enth * lorentz * lorentz - pr - rho * lorentz
    };
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * enth * lorentz * lorentz * vel[i];
    }
    double vec[5];
    for (int i = 0; i < 5; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(ctest_wv_char_parts_sum_diff(eqn, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, 1.0, 0.0, q, vec) < 1.0e-6);
    TEST_CHECK(ctest_wv_face_flux_diff(eqn, 1.7, q, vec) < 1.0e-10);
    for (int p = 0; p < 5; ++p) {
      TEST_CHECK(ctest_wv_char_parts_eig_diff(eqn, 0, 1.0, 0.0, q, vec, p) < 1.0e-6);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

TEST_LIST = {
  {"eos_values", test_eos_values},
  {"theta_of_eps", test_theta_of_eps},
  {"prim_round_trip", test_prim_round_trip},
  {"prim_cold", test_prim_cold},
  {"check_inv", test_check_inv},
  {"flux_rotation", test_flux_rotation},
  {"riemann_properties", test_riemann_properties},
  {"hllc_contact", test_hllc_contact},
  {"degenerate_bracket", test_degenerate_bracket},
  {"first_order_positivity", test_first_order_positivity},
  {"eig_roundtrip", test_eig_roundtrip},
  {"eig_eigenvectors", test_eig_eigenvectors},
  {"eig_mirror", test_eig_mirror},
  {"riem", test_riem},
  {"char_speeds", test_char_speeds},
  {NULL, NULL}
};
