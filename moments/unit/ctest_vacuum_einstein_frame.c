#include <acutest.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_util.h>
#include <gkyl_vacuum_einstein_frame.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_vacuum_einstein.h>

// Uniform numbers in [-1, 1) from a fixed seed (xorshift64).
static double
rand_unit(uint64_t *seed)
{
  *seed ^= *seed << 13;
  *seed ^= *seed >> 7;
  *seed ^= *seed << 17;
  return 2.0 * ((double)(*seed >> 11) / 9007199254740992.0) - 1.0;
}

static double
max_abs(int n, const double *a)
{
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    m = fmax(m, fabs(a[i]));
  }
  return m;
}

// Parameter sets: both slicings, the Einstein and Ricci evolutions (0-15) and the Z4 evolution
// (16-23), the held shift and the Gamma-driver at three values of c.
static struct gkyl_vacuum_einstein_frame_par
par_set(int n)
{
  static const double c_vals[] = {0.375, 0.1, 0.9};
  int shift = n < 16 ? (n / 4) % 4 : ((n - 16) / 2) % 4;
  enum gkyl_spacetime_evolution evolution =
    n >= 16 ? GKYL_Z4_EVOLUTION : (((n / 2) % 2) ? GKYL_RICCI_EVOLUTION : GKYL_EINSTEIN_EVOLUTION);
  return (struct gkyl_vacuum_einstein_frame_par){
    .excision_threshold = 0.0,
    .spacetime_slicing = (n % 2) ? GKYL_HARMONIC_SLICING : GKYL_1PLUSLOG_SLICING,
    .spacetime_evolution = evolution,
    .shift_condition = shift ? GKYL_GAMMA_DRIVER_SHIFT : GKYL_HELD_SHIFT,
    .shift_driver_c = c_vals[(shift + 2) % 3],
    .shift_driver_eta = 1.7,
  };
}
#define NUM_PAR 24
#define MAXQ GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN

// Lapses: generic, shift speed = light speed (1+log, c = 3/8), gauge speed = light speed (1+log),
// small and large.
static const double lapses[] = {0.8, 0.75, 2.0, 0.05, 5.0};
#define NUM_LAPSES ((int)(sizeof(lapses) / sizeof(lapses[0])))

// A state with a random positive definite metric (I + 0.3 M M^T), the given lapse, a random shift
// and random fields with flux (the stored K and D not symmetric when asymmetric is true), meqn
// components (Theta random under the Z4 evolution).
static void
random_state(uint64_t *seed, double lapse, bool asymmetric, int meqn, double *q)
{
  double mat[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      mat[i][j] = rand_unit(seed);
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double mm = 0.0;
      for (int k = 0; k < 3; ++k) {
        mm += mat[i][k] * mat[j][k];
      }
      q[3 * i + j] = (i == j ? 1.0 : 0.0) + 0.3 * mm;
    }
  }
  q[9] = lapse;
  for (int m = 10; m < meqn; ++m) {
    q[m] = rand_unit(seed);
  }
  if (!asymmetric) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < i; ++j) {
        q[10 + 3 * i + j] = q[10 + 3 * j + i];
        for (int k = 0; k < 3; ++k) {
          q[19 + 9 * k + 3 * i + j] = q[19 + 9 * k + 3 * j + i];
        }
      }
    }
  }
}

// The amplitudes of a vector give it back, and the vector of a set of amplitudes gives them back.
static void
test_eig_roundtrip(void)
{
  uint64_t seed = 12345;
  for (int n = 0; n < NUM_PAR; ++n) {
    struct gkyl_vacuum_einstein_frame_par par = par_set(n);
    int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
    for (int l = 0; l < NUM_LAPSES; ++l) {
      double q[MAXQ], dq[MAXQ], amp[MAXQ], back[MAXQ], amp_in[MAXQ], amp_back[MAXQ];
      random_state(&seed, lapses[l], true, meqn, q);
      random_state(&seed, 1.0, true, meqn, dq);
      for (int m = 0; m < meqn; ++m) {
        amp_in[m] = rand_unit(&seed);
      }
      struct gkyl_vacuum_einstein_frame_eig eig;
      gkyl_vacuum_einstein_frame_eig_state(&par, q, &eig);

      gkyl_vacuum_einstein_frame_char_amp(&eig, dq, amp);
      gkyl_vacuum_einstein_frame_char_recomp(&eig, amp, back);
      double err = 0.0;
      for (int m = 0; m < meqn; ++m) {
        err = fmax(err, fabs(back[m] - dq[m]));
      }
      // The amplitudes hold the B terms over alpha, so the recovery loses digits as 1 / alpha.
      double tol = 1.0e-13 * fmax(1.0, 1.0 / lapses[l]) * max_abs(meqn, amp);
      TEST_CHECK(err < tol);
      TEST_MSG("par %d lapse %g: recomp(amp(dq)) - dq = %g", n, lapses[l], err);

      gkyl_vacuum_einstein_frame_char_recomp(&eig, amp_in, back);
      gkyl_vacuum_einstein_frame_char_amp(&eig, back, amp_back);
      err = 0.0;
      for (int m = 0; m < meqn; ++m) {
        err = fmax(err, fabs(amp_back[m] - amp_in[m]));
      }
      tol = 1.0e-13 * fmax(1.0, 1.0 / lapses[l]) * max_abs(meqn, back);
      TEST_CHECK(err < tol);
      TEST_MSG("par %d lapse %g: amp(recomp(a)) - a = %g", n, lapses[l], err);
    }
  }
}

// The vector of each amplitude of a field with flux is a right eigenvector of the Jacobian of the
// flux at frozen metric, lapse and shift, with the speed of the amplitude: the flux is linear in
// the fields with flux there, so F(q + r) - F(q) = s r. The vector of an amplitude of an advected
// field (the metric and the lapse, and the shift under the Gamma-driver) holds advected fields
// only, its speed is -beta^n, and the jump of the fluxes of a face between q and q + r is the
// average of -beta^n of the two states times r in the rows of the advected fields.
static void
test_eig_eigenvectors(void)
{
  uint64_t seed = 777;
  for (int n = 0; n < NUM_PAR; ++n) {
    struct gkyl_vacuum_einstein_frame_par par = par_set(n);
    int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
    bool driver = par.shift_condition == GKYL_GAMMA_DRIVER_SHIFT;
    for (int l = 0; l < NUM_LAPSES; ++l) {
      double q[MAXQ], fq[MAXQ], s[MAXQ];
      random_state(&seed, lapses[l], false, meqn, q);
      struct gkyl_vacuum_einstein_frame_eig eig;
      gkyl_vacuum_einstein_frame_eig_state(&par, q, &eig);
      gkyl_vacuum_einstein_frame_char_speeds(&eig, s);
      gkyl_vacuum_einstein_frame_flux(&par, q, fq);

      for (int m = 0; m < meqn; ++m) {
        int family = gkyl_vacuum_einstein_frame_char_family(driver, meqn > 64, m);
        if (family == 0) {
          continue;
        }
        double unit[MAXQ] = {0.0}, r[MAXQ], qr[MAXQ], fr[MAXQ];
        unit[m] = 1.0;
        gkyl_vacuum_einstein_frame_char_recomp(&eig, unit, r);
        for (int i = 0; i < meqn; ++i) {
          qr[i] = q[i] + r[i];
        }
        if (family == 8 || family == 9) {
          double fl[MAXQ], err = 0.0;
          gkyl_vacuum_einstein_frame_face_fluxes(&par, q, qr, fl, fr);
          for (int i = 0; i < meqn; ++i) {
            bool is_advected = i < 10 || (driver && i >= 52 && i < 55);
            double jump = -0.5 * (q[52] + qr[52]) * r[i];
            err = fmax(err, is_advected ? fabs((fr[i] - fl[i]) - jump) : fabs(r[i]));
          }
          TEST_CHECK(err < 1.0e-13 * fmax(1.0, fabs(q[52])) && s[m] == -q[52]);
          TEST_MSG("par %d lapse %g advected amplitude %d: %g", n, lapses[l], m, err);
          continue;
        }
        gkyl_vacuum_einstein_frame_flux(&par, qr, fr);
        double err = 0.0;
        for (int i = 0; i < meqn; ++i) {
          err = fmax(err, fabs((fr[i] - fq[i]) - s[m] * r[i]));
        }
        double scale = fmax(max_abs(meqn, fq), max_abs(meqn, r) * fmax(1.0, fabs(s[m])));
        TEST_CHECK(err < 1.0e-12 * scale);
        TEST_MSG(
          "par %d lapse %g amplitude %d: |A r - s r| = %g (scale %g)", n, lapses[l], m, err, scale
        );
      }
    }
  }
}

// Copy the upper triangle of the spatial metric of q into its lower triangle.
static void
symmetrize_metric(double *q)
{
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < i; ++j) {
      q[3 * i + j] = q[3 * j + i];
    }
  }
}

// The twelve waves of the Roe flux between two states with different metrics, lapses and shifts
// sum to the jump; their speeds times them sum to the jump of the fluxes of the face, and their
// squared speeds times them to the rate of change of that jump: the frozen Jacobian times the
// jump of the flux (the flux at the average metric, lapse and shift is linear in the fields with
// flux), plus the advection speed times the change of the flux with the advected fields across
// the face and, in the rows of the advected fields, times their own jump of the flux. No speed
// exceeds the largest one returned, and the fluctuations sum to the jump of the flux.
static void
test_roe_moments(void)
{
  uint64_t seed = 4242;
  for (int n = 0; n < NUM_PAR; ++n) {
    struct gkyl_vacuum_einstein_frame_par par = par_set(n);
    int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
    bool driver = par.shift_condition == GKYL_GAMMA_DRIVER_SHIFT;
    for (int l = 0; l < NUM_LAPSES; ++l) {
      double ql[MAXQ], qr[MAXQ], fl[MAXQ], fr[MAXQ];
      random_state(&seed, lapses[l], true, meqn, ql);
      for (int m = 0; m < meqn; ++m) {
        qr[m] = ql[m] + 0.1 * rand_unit(&seed);
      }
      symmetrize_metric(qr);
      qr[9] = 1.1 * ql[9];
      gkyl_vacuum_einstein_frame_face_fluxes(&par, ql, qr, fl, fr);

      double waves[12 * MAXQ], s[12], amdq[MAXQ], apdq[MAXQ];
      double smax = gkyl_vacuum_einstein_frame_roe_waves(&par, ql, qr, waves, s);
      gkyl_vacuum_einstein_frame_roe_qfluct(meqn, waves, s, amdq, apdq);

      // Frozen Jacobian times the jump of the flux, by the flux at the average; the flux at the
      // average of the two states with the advected fields of either side.
      double avg[MAXQ] = {0.0}, df[MAXQ], avg_df[MAXQ], f_avg[MAXQ], f_avg_df[MAXQ];
      double qbl[MAXQ], qbr[MAXQ], fbl[MAXQ], fbr[MAXQ];
      for (int m = 0; m < meqn; ++m) {
        df[m] = fr[m] - fl[m];
      }
      for (int m = 0; m < meqn; ++m) {
        bool is_base = m < 10 || (m >= 52 && m < 55) ||
                       (m >= 55 && m < 64 && par.shift_condition == GKYL_HELD_SHIFT);
        bool is_advected = m < 10 || (driver && m >= 52 && m < 55);
        avg[m] = is_base ? 0.5 * (ql[m] + qr[m]) : 0.0;
        avg_df[m] = avg[m] + (is_base ? 0.0 : df[m]);
        qbl[m] = is_advected ? ql[m] : 0.5 * (ql[m] + qr[m]);
        qbr[m] = is_advected ? qr[m] : 0.5 * (ql[m] + qr[m]);
      }
      gkyl_vacuum_einstein_frame_flux(&par, avg, f_avg);
      gkyl_vacuum_einstein_frame_flux(&par, avg_df, f_avg_df);
      gkyl_vacuum_einstein_frame_flux(&par, qbl, fbl);
      gkyl_vacuum_einstein_frame_flux(&par, qbr, fbr);
      double adv = -0.5 * (ql[52] + qr[52]);

      double err0 = 0.0, err1 = 0.0, err2 = 0.0, errf = 0.0;
      for (int m = 0; m < meqn; ++m) {
        double m0 = 0.0, m1 = 0.0, m2 = 0.0;
        for (int p = 0; p < 12; ++p) {
          m0 += waves[meqn * p + m];
          m1 += s[p] * waves[meqn * p + m];
          m2 += s[p] * s[p] * waves[meqn * p + m];
        }
        bool is_advected = m < 10 || (driver && m >= 52 && m < 55);
        double rate = is_advected ? adv * df[m] :
                                    (f_avg_df[m] - f_avg[m]) + adv * (fbr[m] - fbl[m]);
        err0 = fmax(err0, fabs(m0 - (qr[m] - ql[m])));
        err1 = fmax(err1, fabs(m1 - df[m]));
        err2 = fmax(err2, fabs(m2 - rate));
        errf = fmax(errf, fabs(amdq[m] + apdq[m] - df[m]));
      }
      double wmax = max_abs(12 * meqn, waves);
      double tol = 1.0e-12 * fmax(1.0, 1.0 / lapses[l]);
      TEST_CHECK(err0 < tol * fmax(1.0, wmax));
      TEST_CHECK(err1 < tol * fmax(1.0, wmax * smax));
      TEST_CHECK(err2 < tol * fmax(1.0, wmax * smax * smax));
      TEST_CHECK(errf < tol * fmax(1.0, wmax * smax));
      TEST_MSG(
        "par %d lapse %g: moments 0, 1, 2 and fluctuations off by %g %g %g %g", n, lapses[l], err0,
        err1, err2, errf
      );
      for (int p = 0; p < 12; ++p) {
        TEST_CHECK(fabs(s[p]) <= smax);
      }
    }
  }
}

// With a common metric, lapse and shift the jump is in the fields with flux only: the correction
// waves and the waves of the advected fields vanish, and each wave of the fields with flux times
// its speed is the jump of the flux it carries.
static void
test_roe_common_coefficients(void)
{
  uint64_t seed = 99;
  for (int n = 0; n < NUM_PAR; ++n) {
    struct gkyl_vacuum_einstein_frame_par par = par_set(n);
    int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
    bool driver = par.shift_condition == GKYL_GAMMA_DRIVER_SHIFT;
    for (int l = 0; l < NUM_LAPSES; ++l) {
      double ql[MAXQ], qr[MAXQ];
      random_state(&seed, lapses[l], false, meqn, ql);
      for (int m = 0; m < meqn; ++m) {
        bool is_base = m < 10 || (m >= 52 && m < 55) || (m >= 55 && m < 64 && !driver);
        qr[m] = ql[m] + (is_base ? 0.0 : rand_unit(&seed));
      }
      double waves[12 * MAXQ], s[12];
      double smax = gkyl_vacuum_einstein_frame_roe_waves(&par, ql, qr, waves, s);
      double scale = max_abs(8 * meqn, waves) * fmax(1.0, 1.0 / lapses[l]);
      TEST_CHECK(max_abs(4 * meqn, &waves[8 * meqn]) < 1.0e-13 * scale);
      TEST_CHECK(max_abs(meqn, waves) < 1.0e-13 * scale);
      for (int p = 1; p < 8; ++p) {
        double q0[MAXQ], q1[MAXQ], f0[MAXQ], f1[MAXQ];
        for (int m = 0; m < meqn; ++m) {
          q0[m] = ql[m];
          q1[m] = ql[m] + waves[meqn * p + m];
        }
        gkyl_vacuum_einstein_frame_flux(&par, q0, f0);
        gkyl_vacuum_einstein_frame_flux(&par, q1, f1);
        double err = 0.0;
        for (int m = 0; m < meqn; ++m) {
          err = fmax(err, fabs((f1[m] - f0[m]) - s[p] * waves[meqn * p + m]));
        }
        TEST_CHECK(err < 1.0e-12 * fmax(max_abs(meqn, f0), scale * smax));
        TEST_MSG("par %d lapse %g wave %d: %g", n, lapses[l], p, err);
      }
    }
  }
}

// Two equal states give no waves; a face with an excised state carries no waves.
static void
test_roe_equal_and_excised(void)
{
  uint64_t seed = 31;
  struct gkyl_vacuum_einstein_frame_par par = par_set(4);
  int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
  par.excision_threshold = 0.3;
  double q[MAXQ], qexc[MAXQ] = {0.0}, waves[12 * MAXQ], s[12];
  random_state(&seed, 0.9, true, meqn, q);

  gkyl_vacuum_einstein_frame_roe_waves(&par, q, q, waves, s);
  TEST_CHECK(max_abs(10 * meqn, waves) == 0.0);

  for (int side = 0; side < 2; ++side) {
    double smax = side == 0 ? gkyl_vacuum_einstein_frame_roe_waves(&par, qexc, q, waves, s) :
                              gkyl_vacuum_einstein_frame_roe_waves(&par, q, qexc, waves, s);
    TEST_CHECK(smax == 0.0);
    TEST_CHECK(max_abs(10 * meqn, waves) == 0.0);
    TEST_CHECK(max_abs(10, s) == 0.0);
  }
}

// The parts of a vector in the characteristic fields of a state of the object add up to the
// vector, and the Roe solver through the object conserves the flux (high order) and falls back to
// the Lax waves (low order).
static void
test_wv_vacuum_einstein_roe(void)
{
  uint64_t seed = 2026;
  struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = 0.1,
    .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
    .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
    .shift_condition = GKYL_GAMMA_DRIVER_SHIFT,
    .shift_driver_c = 0.375,
    .shift_driver_eta = 1.0,
    .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
  });
  TEST_CHECK(eqn->num_waves == 12);
  int meqn = eqn->num_equations;

  double ql[MAXQ], qr[MAXQ], back[MAXQ] = {0.0};
  double parts[MAXQ * MAXQ], speeds[MAXQ];
  random_state(&seed, 0.7, true, meqn, ql);
  for (int m = 0; m < meqn; ++m) {
    qr[m] = ql[m] + 0.05 * rand_unit(&seed);
  }
  symmetrize_metric(qr);
  TEST_CHECK(eqn->char_parts_func != 0);
  eqn->char_parts_func(eqn, ql, qr, parts, speeds);
  for (int p = 0; p < meqn; ++p) {
    for (int m = 0; m < meqn; ++m) {
      back[m] += parts[p * meqn + m];
    }
  }
  double err = 0.0;
  for (int m = 0; m < meqn; ++m) {
    err = fmax(err, fabs(back[m] - qr[m]));
  }
  TEST_CHECK(err < 1.0e-13 * max_abs(meqn * meqn, parts));

  double delta[MAXQ], waves[12 * MAXQ], s[12], amdq[MAXQ], apdq[MAXQ], df[MAXQ];
  for (int m = 0; m < meqn; ++m) {
    delta[m] = qr[m] - ql[m];
  }
  gkyl_wv_eqn_flux_jump(eqn, ql, qr, df);
  enum gkyl_wv_flux_type types[2] = {GKYL_WV_HIGH_ORDER_FLUX, GKYL_WV_LOW_ORDER_FLUX};
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < 10 * meqn; ++i) {
      waves[i] = 0.0;
    }
    for (int p = 0; p < 12; ++p) {
      s[p] = 0.0;
    }
    gkyl_wv_eqn_waves(eqn, types[t], delta, ql, qr, 1.0, 1.0, waves, s);
    gkyl_wv_eqn_qfluct(eqn, types[t], ql, qr, 1.0, 1.0, waves, s, amdq, apdq);
    double errf = 0.0;
    for (int m = 0; m < meqn; ++m) {
      errf = fmax(errf, fabs(amdq[m] + apdq[m] - df[m]));
    }
    TEST_CHECK(errf < 1.0e-12 * fmax(1.0, max_abs(meqn, df)));
    TEST_MSG("flux type %d: fluctuations off the jump of the flux by %g", t, errf);
  }
  gkyl_wv_eqn_release(eqn);

  // Geodesic slicing has no characteristic decomposition: the object gives no parts of a vector.
  eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .spacetime_slicing = GKYL_GEODESIC_SLICING,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
  });
  TEST_CHECK(eqn->char_parts_func == 0 && eqn->flux_jac_vec_func == 0);
  gkyl_wv_eqn_release(eqn);
}

static double
minmod_limiter(double r, int type)
{
  return fmax(0.0, fmin(1.0, r));
}

// Joint limiter of the waves: present for the Roe solver with use_joint_limiter only; each
// variable (gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i and, under the Z4 evolution,
// Theta) takes its own factor, on all the waves, from the projections of its waves on those of
// the neighbouring faces, also when its waves sum to zero.
static void
test_wv_vacuum_einstein_roe_limiter(void)
{
  enum gkyl_wv_vacuum_einstein_rp others[2] = {WV_VACUUM_EINSTEIN_RP_HLL, WV_VACUUM_EINSTEIN_RP_LAX};
  for (int r = 0; r < 2; ++r) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .rp_type = others[r],
    });
    TEST_CHECK(eqn->joint_limiter_func == 0);
    gkyl_wv_eqn_release(eqn);
  }
  struct gkyl_wv_eqn *roe_per_wave =
    gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
    });
  TEST_CHECK(roe_per_wave->joint_limiter_func == 0);
  gkyl_wv_eqn_release(roe_per_wave);

  // Factors of the waves of the lower and upper faces relative to those of the face, per variable,
  // and the factor of the minmod limiter that results (zero, the smaller one, at most 1). The
  // waves of the lower face of D_kij also have a part with no projection on those of the face; the
  // waves of alpha sum to zero.
  const int var_start[10] = {0, 9, 10, 19, 46, 49, 52, 55, 64, 65};
  double fac_l[9] = {-0.5, 0.5, 3.0, 0.25, 2.0, 1.0, 0.6, 1.5, 0.3};
  double fac_r[9] = {2.0, 2.0, 2.0, 1.0, 0.75, 0.1, 0.6, 0.4, -1.0};
  double fac[9] = {0.0, 0.5, 1.0, 0.25, 0.75, 0.1, 0.6, 0.4, 0.0};
  enum gkyl_spacetime_evolution evolutions[2] = {GKYL_EINSTEIN_EVOLUTION, GKYL_Z4_EVOLUTION};
  uint64_t seed = 77;
  for (int e = 0; e < 2; ++e) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = evolutions[e],
      .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
      .use_joint_limiter = true,
    });
    TEST_CHECK(eqn->joint_limiter_func != 0);
    int meqn = eqn->num_equations, num_vars = meqn == 65 ? 9 : 8, nw = eqn->num_waves;

    double waves[12 * MAXQ], orth[12 * MAXQ], wavesl[12 * MAXQ], wavesr[12 * MAXQ];
    double out[12 * MAXQ];
    for (int i = 0; i < nw * meqn; ++i) {
      waves[i] = rand_unit(&seed);
      orth[i] = 0.0;
    }
    waves[(nw - 1) * meqn + 9] = 0.0;
    for (int w = 0; w < nw - 1; ++w) {
      waves[(nw - 1) * meqn + 9] -= waves[w * meqn + 9];
    }
    // A part of the waves of D_kij orthogonal to them.
    double dot = 0.0, norm2 = 0.0;
    for (int w = 0; w < nw; ++w) {
      for (int c = 19; c < 46; ++c) {
        orth[w * meqn + c] = rand_unit(&seed);
        dot += orth[w * meqn + c] * waves[w * meqn + c];
        norm2 += waves[w * meqn + c] * waves[w * meqn + c];
      }
    }
    for (int w = 0; w < nw; ++w) {
      for (int c = 19; c < 46; ++c) {
        orth[w * meqn + c] -= dot / norm2 * waves[w * meqn + c];
      }
    }
    for (int b = 0; b < num_vars; ++b) {
      for (int w = 0; w < nw; ++w) {
        for (int c = var_start[b]; c < var_start[b + 1]; ++c) {
          wavesl[w * meqn + c] = fac_l[b] * waves[w * meqn + c] + orth[w * meqn + c];
          wavesr[w * meqn + c] = fac_r[b] * waves[w * meqn + c];
        }
      }
    }
    eqn->joint_limiter_func(eqn, minmod_limiter, 0, wavesl, waves, wavesr, out);
    for (int b = 0; b < num_vars; ++b) {
      double err = 0.0;
      for (int w = 0; w < nw; ++w) {
        for (int c = var_start[b]; c < var_start[b + 1]; ++c) {
          err = fmax(err, fabs(out[w * meqn + c] - fac[b] * waves[w * meqn + c]));
        }
      }
      TEST_CHECK(err < 1.0e-14);
      TEST_MSG("evolution %d, variable %d: off the factor %g by %g", e, b, fac[b], err);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The ghost state of a characteristic edge holds, in the decomposition at the skin state, the
// amplitudes of qout - qskin for the fields that leave through the face, those of qin - qskin for
// the fields that enter and none for the fields of speed 0, at both edges; a wave that leaves
// passes the edge unchanged; an excised skin state is copied.
static void
test_characteristic_ghost(void)
{
  uint64_t seed = 777;
  for (int n = 0; n < NUM_PAR; ++n) {
    struct gkyl_vacuum_einstein_frame_par par = par_set(n);
    int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
    for (int l = 0; l < NUM_LAPSES; ++l) {
      for (int e = 0; e < 2; ++e) {
        double outward = e ? 1.0 : -1.0;
        double qs[MAXQ], qout[MAXQ], qin[MAXQ], qg[MAXQ];
        random_state(&seed, lapses[l], true, meqn, qs);
        for (int m = 0; m < meqn; ++m) {
          qout[m] = qs[m] + 0.1 * rand_unit(&seed);
          qin[m] = qs[m] + 0.1 * rand_unit(&seed);
        }
        symmetrize_metric(qout);
        symmetrize_metric(qin);
        gkyl_vacuum_einstein_frame_characteristic_ghost(&par, outward, qs, qout, qin, qg);

        struct gkyl_vacuum_einstein_frame_eig eig;
        gkyl_vacuum_einstein_frame_eig_state(&par, qs, &eig);
        double dg[MAXQ], dout[MAXQ], din[MAXQ], ag[MAXQ], aout[MAXQ], ain[MAXQ], speeds[MAXQ];
        for (int m = 0; m < meqn; ++m) {
          dg[m] = qg[m] - qs[m];
          dout[m] = qout[m] - qs[m];
          din[m] = qin[m] - qs[m];
        }
        gkyl_vacuum_einstein_frame_char_amp(&eig, dg, ag);
        gkyl_vacuum_einstein_frame_char_amp(&eig, dout, aout);
        gkyl_vacuum_einstein_frame_char_amp(&eig, din, ain);
        gkyl_vacuum_einstein_frame_char_speeds(&eig, speeds);
        double err = 0.0;
        int fastest = 0;
        for (int m = 0; m < meqn; ++m) {
          double out_speed = outward * speeds[m];
          double expected = out_speed > 0.0 ? aout[m] : (out_speed < 0.0 ? ain[m] : 0.0);
          err = fmax(err, fabs(ag[m] - expected));
          fastest = out_speed > outward * speeds[fastest] ? m : fastest;
        }
        double tol =
          1.0e-13 * fmax(1.0, 1.0 / lapses[l]) * fmax(max_abs(meqn, aout), max_abs(meqn, ain));
        TEST_CHECK(err < tol);
        TEST_MSG(
          "par %d lapse %g outward %g: amplitudes off by %g (tol %g)", n, lapses[l], outward, err,
          tol
        );

        // A unit amplitude of the fastest outgoing field, alone in qout, passes unchanged (where a
        // field leaves: with a shift faster than every other speed, none leaves at one edge).
        if (!(outward * speeds[fastest] > 0.0)) {
          continue;
        }
        double unit[MAXQ] = {0.0}, wave[MAXQ];
        unit[fastest] = 1.0;
        gkyl_vacuum_einstein_frame_char_recomp(&eig, unit, wave);
        for (int m = 0; m < meqn; ++m) {
          qout[m] = qs[m] + wave[m];
        }
        gkyl_vacuum_einstein_frame_characteristic_ghost(&par, outward, qs, qout, qs, qg);
        err = 0.0;
        for (int m = 0; m < meqn; ++m) {
          err = fmax(err, fabs(qg[m] - qout[m]));
        }
        TEST_CHECK(err < 1.0e-13 * fmax(1.0, 1.0 / lapses[l]) * fmax(1.0, max_abs(meqn, wave)));
        TEST_MSG("par %d lapse %g outward %g: outgoing wave off by %g", n, lapses[l], outward, err);
      }
    }
  }

  struct gkyl_vacuum_einstein_frame_par par = par_set(0);

  int meqn = gkyl_vacuum_einstein_frame_num_equations(&par);
  par.excision_threshold = 0.1;
  double qs[MAXQ], qout[MAXQ], qin[MAXQ], qg[MAXQ];
  random_state(&seed, 0.05, true, meqn, qs);
  for (int m = 0; m < meqn; ++m) {
    qout[m] = qs[m] + rand_unit(&seed);
    qin[m] = qs[m] + rand_unit(&seed);
  }
  gkyl_vacuum_einstein_frame_characteristic_ghost(&par, 1.0, qs, qout, qin, qg);
  for (int m = 0; m < meqn; ++m) {
    TEST_CHECK(qg[m] == qs[m]);
  }
}

// The object's characteristic edge is the frame's in the frame of the face; the object reports
// the complete set of characteristic fields for 1+log slicing with the Gamma-driver at c = 3/8 and
// not for geodesic slicing.
static void
test_wv_vacuum_einstein_characteristic_ghost(void)
{
  uint64_t seed = 31;
  struct gkyl_vacuum_einstein_frame_par par = {
    .excision_threshold = 0.1,
    .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
    .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
    .shift_condition = GKYL_GAMMA_DRIVER_SHIFT,
    .shift_driver_c = 0.375,
    .shift_driver_eta = 1.0,
  };
  struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = par.excision_threshold,
    .spacetime_slicing = par.spacetime_slicing,
    .spacetime_evolution = par.spacetime_evolution,
    .shift_condition = par.shift_condition,
    .shift_driver_c = par.shift_driver_c,
    .shift_driver_eta = par.shift_driver_eta,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
  });
  TEST_CHECK(gkyl_wv_vacuum_einstein_has_char_decomp(eqn));
  int meqn = eqn->num_equations;

  // The y face: normal e_y, tangents e_z and e_x.
  double norm[3] = {0.0, 1.0, 0.0}, tau1[3] = {0.0, 0.0, 1.0}, tau2[3] = {1.0, 0.0, 0.0};
  double qs[MAXQ], qout[MAXQ], qin[MAXQ], qg[MAXQ];
  random_state(&seed, 0.7, true, meqn, qs);
  for (int m = 0; m < meqn; ++m) {
    qout[m] = qs[m] + 0.1 * rand_unit(&seed);
    qin[m] = qs[m] + 0.1 * rand_unit(&seed);
  }
  symmetrize_metric(qout);
  symmetrize_metric(qin);
  gkyl_wv_vacuum_einstein_characteristic_ghost(eqn, tau1, tau2, norm, -1.0, qs, qout, qin, qg);

  double qs_l[MAXQ], qout_l[MAXQ], qin_l[MAXQ], qg_l[MAXQ], qg_frame[MAXQ];
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qs, qs_l);
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qout, qout_l);
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qin, qin_l);
  gkyl_vacuum_einstein_frame_characteristic_ghost(&par, -1.0, qs_l, qout_l, qin_l, qg_l);
  gkyl_vacuum_einstein_frame_rot_to_global(meqn, tau1, tau2, norm, qg_l, qg_frame);
  double err = 0.0;
  for (int m = 0; m < meqn; ++m) {
    err = fmax(err, fabs(qg[m] - qg_frame[m]));
  }
  TEST_CHECK(err < 1.0e-14 * max_abs(meqn, qg));
  gkyl_wv_eqn_release(eqn);

  struct gkyl_wv_eqn *geodesic = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = 0.1,
    .spacetime_slicing = GKYL_GEODESIC_SLICING,
    .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
  });
  TEST_CHECK(!gkyl_wv_vacuum_einstein_has_char_decomp(geodesic));
  gkyl_wv_eqn_release(geodesic);
}

TEST_LIST = {
  {"eig_roundtrip", test_eig_roundtrip},
  {"eig_eigenvectors", test_eig_eigenvectors},
  {"roe_moments", test_roe_moments},
  {"roe_common_coefficients", test_roe_common_coefficients},
  {"roe_equal_and_excised", test_roe_equal_and_excised},
  {"wv_vacuum_einstein_roe", test_wv_vacuum_einstein_roe},
  {"wv_vacuum_einstein_roe_limiter", test_wv_vacuum_einstein_roe_limiter},
  {"characteristic_ghost", test_characteristic_ghost},
  {"wv_vacuum_einstein_characteristic_ghost", test_wv_vacuum_einstein_characteristic_ghost},
  {NULL, NULL}
};
