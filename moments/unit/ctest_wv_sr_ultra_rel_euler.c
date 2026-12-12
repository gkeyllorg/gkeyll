// Unit tests of the ultra-relativistic special relativistic Euler equation object
// (wv_sr_ultra_rel_euler): primitive recovery, fluxes, characteristic speeds, the HLLC, Roe, HLL
// and Lax Riemann solvers, and the numerical flux of the DG surface terms.
#include <acutest.h>

#include <gkyl_util.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Adiabatic indices tested.
static const double gas_gammas[] = {1.01, 4.0 / 3.0, 5.0 / 3.0, 2.0};
static const int num_gas_gamma = sizeof(gas_gammas) / sizeof(gas_gammas[0]);

static const enum gkyl_wv_sr_ultra_rel_euler_rp rp_types[] = {
  WV_SR_ULTRA_REL_EULER_RP_HLLC, WV_SR_ULTRA_REL_EULER_RP_ROE, WV_SR_ULTRA_REL_EULER_RP_HLL,
  WV_SR_ULTRA_REL_EULER_RP_LAX
};
static const char *rp_names[] = {"HLLC", "Roe", "HLL", "Lax"};
static const int num_rp = sizeof(rp_types) / sizeof(rp_types[0]);

// Orthonormal frames [norm, tau1, tau2] with tau1 x tau2 = norm: x, y and an oblique normal.
static const double frames[3][3][3] = {
  {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}},
  {{2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0},
   {2.0 / 3.0, -2.0 / 3.0, -1.0 / 3.0},
   {1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0}}
};

// Uniform deviate in [0, 1) from a 64-bit linear congruential generator.
static double
rnd(uint64_t *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*state >> 11) * 0x1.0p-53;
}

// Random primitive state: e log-uniform in [1e-3, 1e3], a random direction of v, and a speed that
// is either slow (|v| log-uniform in [1e-14, 1e-2]) or has 1 - |v| log-uniform in [1e-3, 1].
static void
random_prim(uint64_t *st, bool slow, double *e, double v[3])
{
  *e = pow(10.0, -3.0 + 6.0 * rnd(st));
  double vm = slow ? pow(10.0, -14.0 + 12.0 * rnd(st)) : 1.0 - pow(10.0, -3.0 * rnd(st));
  double c = 2.0 * rnd(st) - 1.0, ph = 2.0 * M_PI * rnd(st), sn = sqrt(1.0 - c * c);
  v[0] = vm * c;
  v[1] = vm * sn * cos(ph);
  v[2] = vm * sn * sin(ph);
}

// Conditioning of the pressure, and with it of the velocity and the flux, of a state: a relative
// change eps of the state moves x = 1 - |S|^2/E^2 by about 2 eps, and p/E by
// dp/dx = (gas_gamma - 1)/sqrt((2 - gas_gamma)^2 + 4 (gas_gamma - 1) x) times that. It is bounded
// for gas_gamma < 2 and grows as 1/sqrt(x) at gas_gamma = 2, where p = sqrt(E^2 - |S|^2). Returned
// with 1 added, in units of eps.
static double
press_cond(double gas_gamma, const double *q)
{
  double d = sr_ultra_rel_euler_q(q) / q[0], x = d * (2.0 - d);
  double a = 2.0 - gas_gamma, c2 = gas_gamma - 1.0;
  return 1.0 + 2.0 * c2 / sqrt(a * a + 4.0 * c2 * x);
}

static struct gkyl_wv_eqn *
new_eqn(double gas_gamma, enum gkyl_wv_sr_ultra_rel_euler_rp rp_type)
{
  struct gkyl_wv_sr_ultra_rel_euler_inp inp = {.gas_gamma = gas_gamma, .rp_type = rp_type};
  return gkyl_wv_sr_ultra_rel_euler_inew(&inp);
}

void
test_object(void)
{
  for (int r = 0; r < num_rp; ++r) {
    struct gkyl_wv_eqn *eqn = new_eqn(5.0 / 3.0, rp_types[r]);
    TEST_CHECK(eqn->num_equations == 4);
    bool has_shear_wave = rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_HLLC ||
                          rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_ROE;
    TEST_CHECK(eqn->num_waves == (has_shear_wave ? 3 : 2));
    TEST_CHECK(gkyl_wv_sr_ultra_rel_euler_gas_gamma(eqn) == 5.0 / 3.0);
    TEST_CHECK(gkyl_wv_sr_ultra_rel_euler_rp_type(eqn) == rp_types[r]);
    TEST_CHECK(!gkyl_wv_eqn_is_cu_dev(eqn));

    // Walls: the normal momentum, or all of it, changes sign.
    double skin[4] = {3.0, 1.0, -0.5, 0.25}, ghost[4];
    eqn->wall_bc_func(eqn, 0.0, 4, skin, ghost, 0);
    TEST_CHECK(ghost[0] == 3.0 && ghost[1] == -1.0 && ghost[2] == -0.5 && ghost[3] == 0.25);
    eqn->no_slip_bc_func(eqn, 0.0, 4, skin, ghost, 0);
    TEST_CHECK(ghost[0] == 3.0 && ghost[1] == -1.0 && ghost[2] == 0.5 && ghost[3] == -0.25);

    // The Riemann variables are the conserved variables.
    double riem[4], cons[4];
    eqn->cons_to_riem(eqn, skin, skin, riem);
    eqn->riem_to_cons(eqn, skin, riem, cons);
    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(riem[i] == skin[i] && cons[i] == skin[i]);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_prim_round_trip(void)
{
  // Errors of the recovery against the conditioning of each state: a relative change eps of the
  // state moves E - |S|, and with it e and 1/W^2, by about eps E/(E - |S|), and the velocity by
  // the conditioning of the pressure.
  uint64_t st = 7;
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, WV_SR_ULTRA_REL_EULER_RP_ROE);
    for (int slow = 0; slow < 2; ++slow) {
      double worst_e = 0.0, worst_e_cond = 0.0, worst_v = 0.0, worst_v_cond = 0.0, worst_w = 0.0;
      int num_bad = 0;
      for (int n = 0; n < 20000; ++n) {
        double e, vel[3], q[4], v[4];
        random_prim(&st, slow, &e, vel);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vel, q);
        num_bad += !gkyl_wv_eqn_check_inv(eqn, q);
        gkyl_wv_sr_ultra_rel_euler_prim_vars(eqn, q, v);

        double cond = DBL_EPSILON * q[0] / sr_ultra_rel_euler_q(q);
        double cond_v = DBL_EPSILON * press_cond(gas_gamma, q);
        double vm = sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
        worst_e = fmax(worst_e, fabs(v[0] / e - 1.0));
        worst_e_cond = fmax(worst_e_cond, fabs(v[0] / e - 1.0) / cond);
        for (int i = 0; i < 3; ++i) {
          worst_v = fmax(worst_v, fabs(v[1 + i] - vel[i]) / vm);
          worst_v_cond = fmax(worst_v_cond, fabs(v[1 + i] - vel[i]) / (vm * cond_v));
        }
        struct sr_ultra_rel_euler_prim prim;
        sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
        worst_w = fmax(worst_w, fabs(prim.w2inv / ((1.0 - vm) * (1.0 + vm)) - 1.0) / cond);
        num_bad += prim.p != (gas_gamma - 1.0) * prim.e;
      }
      TEST_CHECK(num_bad == 0 && worst_e_cond <= 8.0 && worst_v_cond <= 8.0 && worst_w <= 8.0);
      TEST_MSG(
        "gas_gamma %g, %s: %d bad states; worst |e'/e - 1| %.2e (%.2f of eps E/(E - |S|)), "
        "|v' - v|/|v| %.2e (%.2f of eps cond), 1/W^2 %.2f of eps E/(E - |S|)",
        gas_gamma, slow ? "slow" : "fast", num_bad, worst_e, worst_e_cond, worst_v, worst_v_cond,
        worst_w
      );
    }

    // A gas at rest is exact, in both directions.
    double rest[3] = {0.0, 0.0, 0.0}, q[4], v[4];
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, 2.5, rest, q);
    gkyl_wv_sr_ultra_rel_euler_prim_vars(eqn, q, v);
    TEST_CHECK(q[0] == 2.5 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0);
    TEST_CHECK(gkyl_compare_double(v[0], 2.5, 1e-15) && v[1] == 0.0 && v[2] == 0.0 && v[3] == 0.0);
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_check_inv(void)
{
  struct gkyl_wv_eqn *eqn = new_eqn(4.0 / 3.0, WV_SR_ULTRA_REL_EULER_RP_ROE);
  // |S| = 13 exactly.
  double good[4] = {13.0 * (1.0 + 1e-12), 3.0, -4.0, 12.0};
  double on_cone[4] = {13.0, 3.0, -4.0, 12.0};
  double outside[4] = {13.0 * (1.0 - 1e-12), 3.0, -4.0, 12.0};
  double negative[4] = {-1.0, 0.0, 0.0, 0.0};
  double zero[4] = {0.0, 0.0, 0.0, 0.0};
  double nan_e[4] = {NAN, 3.0, -4.0, 12.0};
  double nan_s[4] = {13.5, 3.0, NAN, 12.0};
  TEST_CHECK(gkyl_wv_eqn_check_inv(eqn, good));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, on_cone));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, outside));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, negative));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, zero));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, nan_e));
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, nan_s));

  // A state on the cone recovers the pressureless limit, |v| = |S|/E = 1.
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(4.0 / 3.0, on_cone, &prim);
  TEST_CHECK(prim.e == 0.0 && prim.p == 0.0 && prim.w2inv == 0.0);
  TEST_CHECK(gkyl_compare_double(prim.v[2], 12.0 / 13.0, 1e-15));
  gkyl_wv_eqn_release(eqn);
}

void
test_flux(void)
{
  uint64_t st = 3;
  // Scales of the state.
  const double scales[] = {1.0e-100, 1.0e-6, 1.0, 1.0e6, 1.0e100};
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, WV_SR_ULTRA_REL_EULER_RP_ROE);
    double worst_hom = 0.0, worst_hom_cond = 0.0, worst_ref = 0.0, worst_ref_cond = 0.0;
    double worst_rot = 0.0;
    for (int n = 0; n < 4000; ++n) {
      double e, vel[3], q[4];
      random_prim(&st, n % 2, &e, vel);
      sr_ultra_rel_euler_cons_vars(gas_gamma, e, vel, q);
      double p = (gas_gamma - 1.0) * e, cond = DBL_EPSILON * press_cond(gas_gamma, q);

      for (int d = 0; d < 3; ++d) {
        // Flux through each frame against F = [S_n, S v_n + p n], and the rotation back.
        const double *norm = frames[d][0], *tau1 = frames[d][1], *tau2 = frames[d][2];
        double ql[4], fl[4], f[4], qg[4];
        gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, ql);
        struct sr_ultra_rel_euler_prim prim;
        sr_ultra_rel_euler_prim_vars(gas_gamma, ql, &prim);
        sr_ultra_rel_euler_flux(ql, &prim, fl);
        gkyl_wv_eqn_rotate_to_global(eqn, tau1, tau2, norm, fl, f);
        gkyl_wv_eqn_rotate_to_global(eqn, tau1, tau2, norm, ql, qg);
        double vn = vel[0] * norm[0] + vel[1] * norm[1] + vel[2] * norm[2];
        double sn = q[1] * norm[0] + q[2] * norm[1] + q[3] * norm[2];
        double fref[4] = {
          sn, q[1] * vn + p * norm[0], q[2] * vn + p * norm[1], q[3] * vn + p * norm[2]
        };
        for (int m = 0; m < 4; ++m) {
          worst_ref = fmax(worst_ref, fabs(f[m] - fref[m]) / q[0]);
          worst_ref_cond = fmax(worst_ref_cond, fabs(f[m] - fref[m]) / (q[0] * cond));
          worst_rot = fmax(worst_rot, fabs(qg[m] - q[m]) / q[0]);
        }

        // Homogeneity of degree one: F(a q) = a F(q).
        for (int k = 0; k < 5; ++k) {
          double qs[4], fs[4];
          for (int m = 0; m < 4; ++m) {
            qs[m] = scales[k] * ql[m];
          }
          struct sr_ultra_rel_euler_prim prim_s;
          sr_ultra_rel_euler_prim_vars(gas_gamma, qs, &prim_s);
          sr_ultra_rel_euler_flux(qs, &prim_s, fs);
          for (int m = 0; m < 4; ++m) {
            double err = fabs(fs[m] - scales[k] * fl[m]) / (scales[k] * q[0]);
            err = isfinite(err) ? err : 1.0;
            worst_hom = fmax(worst_hom, err);
            worst_hom_cond = fmax(worst_hom_cond, err / cond);
          }
        }
      }
    }
    TEST_CHECK(worst_hom_cond <= 8.0 && worst_ref_cond <= 8.0 && worst_rot <= 1.0e-15);
    TEST_MSG(
      "gas_gamma %g: worst |F(a q) - a F(q)|/(a E) %.2e (%.2f of eps cond), |F - F_ref|/E %.2e "
      "(%.2f of eps cond), rotation %.2e",
      gas_gamma, worst_hom, worst_hom_cond, worst_ref, worst_ref_cond, worst_rot
    );
    gkyl_wv_eqn_release(eqn);
  }
}

// Flux of a conserved state in the x direction.
static void
flux_of(double gas_gamma, const double *q, double *flux)
{
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
  sr_ultra_rel_euler_flux(q, &prim, flux);
}

void
test_speeds(void)
{
  uint64_t st = 13;
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g], cs = sqrt(gas_gamma - 1.0);
    struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, WV_SR_ULTRA_REL_EULER_RP_ROE);

    // A flow along x: the sound speed added to v_x. A flow across x: c/W/sqrt(1 - v^2 c^2).
    for (double vx = -0.99; vx < 1.0; vx += 0.11) {
      double along[3] = {vx, 0.0, 0.0}, across[3] = {0.0, 0.6 * vx, -0.8 * vx}, q[4], lm, lp;
      struct sr_ultra_rel_euler_prim prim;
      sr_ultra_rel_euler_cons_vars(gas_gamma, 1.7, along, q);
      sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
      sr_ultra_rel_euler_speeds(gas_gamma, &prim, &lm, &lp);
      TEST_CHECK(fabs(lm - (vx - cs) / (1.0 - vx * cs)) <= 1e-12);
      TEST_CHECK(fabs(lp - (vx + cs) / (1.0 + vx * cs)) <= 1e-12);
      TEST_CHECK(fabs(gkyl_wv_eqn_max_speed(eqn, q) - fmax(fabs(lm), fabs(lp))) <= 1e-12);

      sr_ultra_rel_euler_cons_vars(gas_gamma, 1.7, across, q);
      sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
      sr_ultra_rel_euler_speeds(gas_gamma, &prim, &lm, &lp);
      double ref = cs * sqrt((1.0 - vx * vx) / (1.0 - vx * vx * cs * cs));
      TEST_CHECK(fabs(lp - ref) <= 1e-12 && fabs(lm + ref) <= 1e-12);
    }

    // The speeds and the eigenvectors of the Roe solver against a centered difference of the
    // flux, at |v| <= 0.9: dF/dq r = lambda r for the two acoustic and the two shear vectors.
    double worst = 0.0;
    int num_unordered = 0;
    for (int n = 0; n < 2000; ++n) {
      double e, vel[3], q[4], lm, lp;
      random_prim(&st, false, &e, vel);
      double scale = 0.9 / sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2] + 1e-300);
      for (int i = 0; i < 3; ++i) {
        vel[i] *= fmin(scale, 1.0);
      }
      sr_ultra_rel_euler_cons_vars(gas_gamma, e, vel, q);
      struct sr_ultra_rel_euler_prim prim;
      sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
      sr_ultra_rel_euler_speeds(gas_gamma, &prim, &lm, &lp);
      num_unordered += !(lm <= prim.v[0] && prim.v[0] <= lp && lm >= -1.0 && lp <= 1.0);

      double vx = prim.v[0], vy = prim.v[1], vz = prim.v[2], dd = 1.0 - vx * vx;
      double lam[4] = {lm, lp, vx, vx};
      double rvec[4][4] = {
        {dd, lm * dd, vy * (1.0 - lm * vx), vz * (1.0 - lm * vx)},
        {dd, lp * dd, vy * (1.0 - lp * vx), vz * (1.0 - lp * vx)},
        {2.0 * vy, 2.0 * vx * vy, dd + vy * vy, vy * vz},
        {2.0 * vz, 2.0 * vx * vz, vy * vz, dd + vz * vz}
      };
      for (int k = 0; k < 4; ++k) {
        double step = 1.0e-5 * sr_ultra_rel_euler_q(q), qp[4], qm[4], fp[4], fm[4];
        for (int i = 0; i < 4; ++i) {
          qp[i] = q[i] + step * rvec[k][i];
          qm[i] = q[i] - step * rvec[k][i];
        }
        flux_of(gas_gamma, qp, fp);
        flux_of(gas_gamma, qm, fm);
        for (int i = 0; i < 4; ++i) {
          worst = fmax(worst, fabs((fp[i] - fm[i]) / (2.0 * step) - lam[k] * rvec[k][i]));
        }
      }
    }
    TEST_CHECK(worst <= 1.0e-6 && num_unordered == 0);
    TEST_MSG(
      "gas_gamma %g: worst |dF/dq r - lambda r| %.2e, %d unordered speeds", gas_gamma, worst,
      num_unordered
    );
    gkyl_wv_eqn_release(eqn);
  }
}

// Waves, speeds and fluctuations of a Riemann problem in the local frame.
static double
solve_rp(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double *waves, double *s, double *amdq, double *apdq
)
{
  double delta[4];
  for (int i = 0; i < 4; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  double smax = gkyl_wv_eqn_waves(eqn, type, delta, ql, qr, 1.0, 1.0, waves, s);
  gkyl_wv_eqn_qfluct(eqn, type, ql, qr, 1.0, 1.0, waves, s, amdq, apdq);
  return smax;
}

void
test_riemann_identities(void)
{
  // For random admissible pairs in three frames, relative to the larger E of the pair: the waves
  // sum to the jump, and the speed-weighted waves and the two fluctuations sum to the flux jump.
  // The flux jump is compared in units of the conditioning of the fluxes of the pair; the Roe
  // waves also carry 1/sqrt(gas_gamma - 1).
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    for (int r = 0; r < num_rp; ++r) {
      struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, rp_types[r]);
      int nw = eqn->num_waves, num_unordered = 0, num_unbounded = 0;
      uint64_t st = 11;
      double worst_sum[2] = {0.0}, worst_sw[2] = {0.0}, worst_fluct[2] = {0.0};
      double worst_sw_cond[2] = {0.0}, worst_fluct_cond[2] = {0.0};
      for (int n = 0; n < 3000; ++n) {
        double el, vl[3], er, vr[3], qgl[4], qgr[4];
        random_prim(&st, n % 4 == 0, &el, vl);
        random_prim(&st, n % 4 == 1, &er, vr);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, el, vl, qgl);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, er, vr, qgr);
        double cond = DBL_EPSILON * fmax(press_cond(gas_gamma, qgl), press_cond(gas_gamma, qgr));
        for (int d = 0; d < 3; ++d) {
          double ql[4], qr[4], fj[4], waves[12], s[3], amdq[4], apdq[4];
          gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], qgl, ql);
          gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], qgr, qr);
          gkyl_wv_eqn_flux_jump(eqn, ql, qr, fj);
          double scale = fmax(ql[0], qr[0]);
          for (int type = 0; type < 2; ++type) {
            double smax = solve_rp(eqn, type, ql, qr, waves, s, amdq, apdq);
            for (int i = 0; i < 4; ++i) {
              double sw = 0.0, ssw = 0.0;
              for (int k = 0; k < nw; ++k) {
                sw += waves[4 * k + i];
                ssw += s[k] * waves[4 * k + i];
              }
              double err_sw = fabs(ssw - fj[i]) / scale;
              double err_fluct = fabs(amdq[i] + apdq[i] - fj[i]) / scale;
              worst_sum[type] = fmax(worst_sum[type], fabs(sw - (qr[i] - ql[i])) / scale);
              worst_sw[type] = fmax(worst_sw[type], err_sw);
              worst_fluct[type] = fmax(worst_fluct[type], err_fluct);
              worst_sw_cond[type] = fmax(worst_sw_cond[type], err_sw / cond);
              worst_fluct_cond[type] = fmax(worst_fluct_cond[type], err_fluct / cond);
            }
            // Ordered speeds (the zero third wave of the low-order Roe waves aside), bounded by
            // the returned maximum and by the speed of light (widened by 1e-8 for HLL).
            for (int k = 0; k + 1 < nw; ++k) {
              num_unordered += !(s[k] <= s[k + 1] || (type == 1 && k == 1));
            }
            for (int k = 0; k < nw; ++k) {
              num_unbounded += !(fabs(s[k]) <= smax && smax <= 1.0 + 2.0e-8);
            }
          }
        }
      }
      // High-order waves, then the low-order (Lax) waves.
      bool is_roe = rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_ROE;
      double amp = is_roe ? 1.0 / sqrt(gas_gamma - 1.0) : 1.0;
      TEST_CHECK(
        worst_sum[0] <= (is_roe ? 64.0 : 8.0) * DBL_EPSILON * amp &&
        worst_sw_cond[0] <= 16.0 * amp && worst_fluct_cond[0] <= 16.0 * amp &&
        worst_sum[1] <= 8.0 * DBL_EPSILON && worst_sw_cond[1] <= 16.0 &&
        worst_fluct_cond[1] <= 16.0 && num_unordered == 0 && num_unbounded == 0
      );
      TEST_MSG(
        "gas_gamma %g, %s: sum W - dq %.2e, sum s W - dF %.2e (%.2f of eps cond), "
        "amdq + apdq - dF %.2e (%.2f); low order: %.2e, %.2e (%.2f), %.2e (%.2f); %d unordered, "
        "%d unbounded",
        gas_gamma, rp_names[r], worst_sum[0], worst_sw[0], worst_sw_cond[0], worst_fluct[0],
        worst_fluct_cond[0], worst_sum[1], worst_sw[1], worst_sw_cond[1], worst_fluct[1],
        worst_fluct_cond[1], num_unordered, num_unbounded
      );
      gkyl_wv_eqn_release(eqn);
    }
  }
}

void
test_roe_consistency(void)
{
  uint64_t st = 17;
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, WV_SR_ULTRA_REL_EULER_RP_ROE);
    double worst_speed = 0.0, worst_rh = 0.0, worst_vx = 0.0;
    double worst_ac = 0.0, worst_ac_cond = 0.0, worst_mid = 0.0, worst_mid_cond = 0.0;
    int num_nonzero = 0;
    for (int n = 0; n < 3000; ++n) {
      double e, vl[3], ql[4], waves[12], s[3], amdq[4], apdq[4];
      random_prim(&st, n % 4 == 0, &e, vl);
      gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vl, ql);

      // Equal states: no waves, at the characteristic speeds of the state.
      solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, ql, waves, s, amdq, apdq);
      for (int i = 0; i < 12; ++i) {
        num_nonzero += waves[i] != 0.0;
      }
      for (int i = 0; i < 4; ++i) {
        num_nonzero += amdq[i] != 0.0 || apdq[i] != 0.0;
      }
      struct sr_ultra_rel_euler_prim prim;
      double lm, lp;
      sr_ultra_rel_euler_prim_vars(gas_gamma, ql, &prim);
      sr_ultra_rel_euler_speeds(gas_gamma, &prim, &lm, &lp);
      double cond_l = DBL_EPSILON * press_cond(gas_gamma, ql);
      worst_speed = fmax(
        worst_speed, fmax(fabs(s[0] - lm), fmax(fabs(s[1] - prim.v[0]), fabs(s[2] - lp))) / cond_l
      );

      // An isolated shear: equal pressure and normal velocity, another tangential velocity. It is
      // a discontinuity that moves at v_x (F(q_r) - F(q_l) = v_x (q_r - q_l)), and v_x is a double
      // characteristic speed with two eigenvectors, which the middle Roe wave carries: the jump is
      // all in the middle wave at speed v_x, and the acoustic waves vanish. The energy density
      // jumps with the tangential velocity (through W), unlike across a Newtonian shear. The
      // split between the middle and the acoustic waves has the conditioning of the eigenvectors,
      // W^2/sqrt(gas_gamma - 1).
      double vt_max = sqrt(0.999 * 0.999 - vl[0] * vl[0]);
      double vt = vt_max * rnd(&st), ph = 2.0 * M_PI * rnd(&st);
      double vr[3] = {vl[0], vt * cos(ph), vt * sin(ph)}, qr[4], fj[4];
      gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vr, qr);
      gkyl_wv_eqn_flux_jump(eqn, ql, qr, fj);
      solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
      double scale = fmax(ql[0], qr[0]);
      double cond = fmax(cond_l, DBL_EPSILON * press_cond(gas_gamma, qr));
      double w2l = 1.0 / (1.0 - vl[0] * vl[0] - vl[1] * vl[1] - vl[2] * vl[2]);
      double w2r = 1.0 / (1.0 - vr[0] * vr[0] - vr[1] * vr[1] - vr[2] * vr[2]);
      double cond_w = cond * fmax(w2l, w2r) / sqrt(gas_gamma - 1.0);
      worst_vx = fmax(worst_vx, fabs(s[1] - vl[0]) / cond);
      for (int i = 0; i < 4; ++i) {
        double err_ac = fmax(fabs(waves[i]), fabs(waves[8 + i])) / scale;
        double err_mid = fabs(waves[4 + i] - (qr[i] - ql[i])) / scale;
        worst_rh = fmax(worst_rh, fabs(fj[i] - vl[0] * (qr[i] - ql[i])) / (scale * cond));
        worst_ac = fmax(worst_ac, err_ac);
        worst_ac_cond = fmax(worst_ac_cond, err_ac / cond_w);
        worst_mid = fmax(worst_mid, err_mid);
        worst_mid_cond = fmax(worst_mid_cond, err_mid / cond_w);
      }
    }
    TEST_CHECK(
      num_nonzero == 0 && worst_speed <= 8.0 && worst_rh <= 8.0 && worst_vx <= 8.0 &&
      worst_ac_cond <= 8.0 && worst_mid_cond <= 8.0
    );
    TEST_MSG(
      "gas_gamma %g: equal states, %d non-zero components, speeds %.2f of eps cond; shear: "
      "|dF - v_x dq|/E %.2f, |s_1 - v_x| %.2f of eps cond, acoustic waves %.2e (%.2f of "
      "eps cond W^2/c_s), middle wave - dq %.2e (%.2f)",
      gas_gamma, num_nonzero, worst_speed, worst_rh, worst_vx, worst_ac, worst_ac_cond, worst_mid,
      worst_mid_cond
    );
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_low_order_lax(void)
{
  // The low-order waves of every solver are the Lax waves (compared with those of the Lax object
  // in units of the conditioning of the fluxes), with a zero third wave for HLLC and Roe.
  uint64_t st = 19;
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    struct gkyl_wv_eqn *lax = new_eqn(gas_gamma, WV_SR_ULTRA_REL_EULER_RP_LAX);
    for (int r = 0; r < num_rp; ++r) {
      struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, rp_types[r]);
      int num_bad = 0, num_bits = 0;
      double worst = 0.0;
      for (int n = 0; n < 500; ++n) {
        double el, vl[3], er, vr[3], ql[4], qr[4];
        random_prim(&st, n % 3 == 0, &el, vl);
        random_prim(&st, n % 3 == 1, &er, vr);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, el, vl, ql);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, er, vr, qr);
        double waves[12], s[3], amdq[4], apdq[4];
        double waves_lax[8], s_lax[2], amdq_lax[4], apdq_lax[4];
        double smax = solve_rp(eqn, GKYL_WV_LOW_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
        double smax_lax =
          solve_rp(lax, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves_lax, s_lax, amdq_lax, apdq_lax);
        double scale = fmax(ql[0], qr[0]);
        double cond = DBL_EPSILON * fmax(press_cond(gas_gamma, ql), press_cond(gas_gamma, qr));
        num_bad += s[0] != -smax || s[1] != smax;
        worst = fmax(worst, fabs(smax - smax_lax) / cond);
        num_bits += smax != smax_lax;
        for (int i = 0; i < 8; ++i) {
          worst = fmax(worst, fabs(waves[i] - waves_lax[i]) / (scale * cond));
          num_bits += waves[i] != waves_lax[i];
        }
        for (int i = 0; i < 4; ++i) {
          worst = fmax(worst, fabs(amdq[i] - amdq_lax[i]) / (scale * cond));
          worst = fmax(worst, fabs(apdq[i] - apdq_lax[i]) / (scale * cond));
          num_bits += amdq[i] != amdq_lax[i] || apdq[i] != apdq_lax[i];
        }
        if (eqn->num_waves == 3) {
          num_bad += s[2] != 0.0;
          for (int i = 0; i < 4; ++i) {
            num_bad += waves[8 + i] != 0.0;
          }
        }
      }
      TEST_CHECK(num_bad == 0 && worst <= 8.0);
      TEST_MSG(
        "gas_gamma %g, %s: %d structural differences from the Lax waves, largest difference "
        "%.2f of eps cond, %d values differ in a bit",
        gas_gamma, rp_names[r], num_bad, worst, num_bits
      );
      gkyl_wv_eqn_release(eqn);
    }
    gkyl_wv_eqn_release(lax);
  }
}

void
test_theta_to_admissible(void)
{
  uint64_t st = 23;
  struct gkyl_wv_eqn *eqn = new_eqn(4.0 / 3.0, WV_SR_ULTRA_REL_EULER_RP_ROE);
  int num_inside = 0, num_unscaled = 0, num_bad = 0, num_changed = 0, num_kept = 0;
  double worst_short = 0.0;
  for (int n = 0; n < 5000; ++n) {
    double ec, vc[3], et, vt[3], uc[4], ua[4], ut[4], un[4];
    random_prim(&st, n % 2, &ec, vc);
    random_prim(&st, false, &et, vt);
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, ec, vc, uc);
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, et, vt, ua);

    // A step to a state outside the domain: |S| is 1.5 to 11.5 times E.
    double over = 1.5 + 10.0 * rnd(&st);
    ut[0] = ua[0];
    for (int i = 1; i < 4; ++i) {
      ut[i] = ua[i] * over * ua[0] / (ua[0] - sr_ultra_rel_euler_q(ua));
    }
    num_inside += gkyl_wv_eqn_check_inv(eqn, ut);
    double theta = sr_ultra_rel_euler_theta_to_admissible(uc, ut);
    num_unscaled += !(theta > 0.0 && theta < 1.0);
    for (int i = 0; i < 4; ++i) {
      un[i] = uc[i] + theta * (ut[i] - uc[i]);
    }
    num_bad += !gkyl_wv_eqn_check_inv(eqn, un);
    // The scaled state keeps 1e-10 of E - |S|, to the round-off of the two states.
    double shortfall = 1.0e-10 * sr_ultra_rel_euler_q(uc) - sr_ultra_rel_euler_q(un);
    worst_short = fmax(worst_short, shortfall / (DBL_EPSILON * fmax(uc[0], un[0])));

    // A step to an admissible state with more than 1e-10 of E - |S| is left as it is.
    if (sr_ultra_rel_euler_q(ua) > 2.0e-10 * sr_ultra_rel_euler_q(uc)) {
      num_kept += 1;
      num_changed += sr_ultra_rel_euler_theta_to_admissible(uc, ua) != 1.0;
    }
  }
  TEST_CHECK(
    num_inside == 0 && num_unscaled == 0 && num_bad == 0 && num_changed == 0 && num_kept > 4000 &&
    worst_short <= 8.0
  );
  TEST_MSG(
    "%d targets inside, %d steps not scaled, %d scaled states inadmissible (shortfall of the "
    "margin %.2f eps E), %d of %d admissible steps changed",
    num_inside, num_unscaled, num_bad, worst_short, num_changed, num_kept
  );
  gkyl_wv_eqn_release(eqn);
}

void
test_numerical_flux(void)
{
  // The numerical flux of the DG surface terms, for random admissible pairs in three frames,
  // relative to the larger E of the pair: it is F(q_l) + amdq and F(q_r) - apdq of the high-order
  // waves of the object, to the conditioning of the fluxes of the pair (times
  // 1/sqrt(gas_gamma - 1) for the Roe waves, as in riemann_identities), with the largest speed of
  // those waves. It is consistent, F(q, q) = F(q) (for HLLC in units of the conditioning
  // 1 + lambda_max/min(lambda - lambda*) of its star states), and for HLLC, Roe and HLL it is F(q_l)
  // when every wave moves to the right (pairs that flow along the normal faster than sound).
  for (int g = 0; g < num_gas_gamma; ++g) {
    double gas_gamma = gas_gammas[g];
    for (int r = 0; r < num_rp; ++r) {
      struct gkyl_wv_eqn *eqn = new_eqn(gas_gamma, rp_types[r]);
      bool is_roe = rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_ROE;
      bool is_lax = rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_LAX;
      bool is_hllc = rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_HLLC;
      double amp = is_roe ? 1.0 / sqrt(gas_gamma - 1.0) : 1.0;
      uint64_t st = 23;
      double worst_left_cond = 0.0, worst_right_cond = 0.0, worst_speed = 0.0, worst_same = 0.0;
      double worst_upwind = 0.0;
      int num_upwind = 0;
      for (int n = 0; n < 3000; ++n) {
        double el, vl[3], er, vr[3], qgl[4], qgr[4];
        random_prim(&st, n % 4 == 0, &el, vl);
        random_prim(&st, n % 4 == 1, &er, vr);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, el, vl, qgl);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, er, vr, qgr);
        double cond = DBL_EPSILON * fmax(press_cond(gas_gamma, qgl), press_cond(gas_gamma, qgr));
        for (int d = 0; d < 3; ++d) {
          double ql[4], qr[4], fl[4], fr[4], waves[12], s[3], amdq[4], apdq[4], flux[4];
          gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], qgl, ql);
          gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], qgr, qr);
          flux_of(gas_gamma, ql, fl);
          flux_of(gas_gamma, qr, fr);
          double smax_ref = solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
          double smax = sr_ultra_rel_euler_numerical_flux(rp_types[r], gas_gamma, ql, qr, flux);
          double scale = fmax(ql[0], qr[0]);
          for (int i = 0; i < 4; ++i) {
            worst_left_cond =
              fmax(worst_left_cond, fabs(flux[i] - (fl[i] + amdq[i])) / (scale * cond));
            worst_right_cond =
              fmax(worst_right_cond, fabs(flux[i] - (fr[i] - apdq[i])) / (scale * cond));
          }
          worst_speed = fmax(worst_speed, fabs(smax - smax_ref));

          double amp_same = 1.0;
          if (is_hllc) {
            solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, ql, waves, s, amdq, apdq);
            amp_same += fmax(fabs(s[0]), fabs(s[2])) / fmin(s[1] - s[0], s[2] - s[1]);
          }
          sr_ultra_rel_euler_numerical_flux(rp_types[r], gas_gamma, ql, ql, flux);
          for (int i = 0; i < 4; ++i) {
            worst_same = fmax(worst_same, fabs(flux[i] - fl[i]) / (ql[0] * amp_same));
          }
        }

        // A pair that flows along x at 0.9 to 0.99 of the speed of light with a small tangential
        // velocity: every wave moves to the right when the sound speed is below the flow speed.
        double vlx[3] = {0.9 + 0.09 * rnd(&st), 0.05 * (2.0 * rnd(&st) - 1.0), 0.0};
        double vrx[3] = {0.9 + 0.09 * rnd(&st), 0.0, 0.05 * (2.0 * rnd(&st) - 1.0)};
        double ql[4], qr[4], fl[4], waves[12], s[3], amdq[4], apdq[4], flux[4];
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, el, vlx, ql);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, er, vrx, qr);
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
        if (s[0] > 0.0 && !is_lax) {
          flux_of(gas_gamma, ql, fl);
          sr_ultra_rel_euler_numerical_flux(rp_types[r], gas_gamma, ql, qr, flux);
          for (int i = 0; i < 4; ++i) {
            worst_upwind = fmax(worst_upwind, fabs(flux[i] - fl[i]) / ql[0]);
          }
          num_upwind += 1;
        }
      }
      TEST_CHECK(
        worst_left_cond <= 16.0 * amp && worst_right_cond <= 16.0 * amp &&
        worst_speed <= 4.0 * DBL_EPSILON && worst_same <= 4.0 * DBL_EPSILON &&
        worst_upwind <= 4.0 * DBL_EPSILON
      );
      TEST_MSG(
        "gas_gamma %g, %s: F - (F_l + amdq) %.2f of eps cond, F - (F_r - apdq) %.2f of eps cond, "
        "speed %.2e, F(q, q) - F(q) %.2e, upwind F - F_l %.2e in %d pairs",
        gas_gamma, rp_names[r], worst_left_cond, worst_right_cond, worst_speed, worst_same,
        worst_upwind, num_upwind
      );
      // No pair is faster than sound at gas_gamma = 2 (sound moves at the speed of light).
      TEST_CHECK(is_lax || gas_gamma == 2.0 || num_upwind > 1000);
      TEST_MSG("gas_gamma %g, %s: %d pairs faster than sound", gas_gamma, rp_names[r], num_upwind);
      gkyl_wv_eqn_release(eqn);
    }
  }
}

void
test_hllc_contact(void)
{
  // An isolated shear wave (equal e and v_x, any tangential velocities) is resolved exactly: zero
  // outer waves, middle speed v_x. A trivial problem has no fluctuations; its waves are the
  // round-off of the star states, which carry 1/(lambda - lambda*) (below about 1e-10 of the state
  // with the conditioning factor of sr_ultra_rel_euler_hllc_waves).
  uint64_t st = 29;
  for (int g = 0; g < num_gas_gamma; ++g) {
    struct gkyl_wv_eqn *eqn = new_eqn(gas_gammas[g], WV_SR_ULTRA_REL_EULER_RP_HLLC);
    double vl[3] = {0.3, 0.6, -0.2}, vr[3] = {0.3, -0.5, 0.7}, ql[4], qr[4];
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, 2.0, vl, ql);
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, 2.0, vr, qr);
    double waves[12], s[3], amdq[4], apdq[4];
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, waves, s, amdq, apdq);
    double scale = fmax(ql[0], qr[0]), worst_outer = 0.0;
    for (int i = 0; i < 4; ++i) {
      worst_outer = fmax(worst_outer, fmax(fabs(waves[i]), fabs(waves[8 + i])) / scale);
    }
    TEST_CHECK(fabs(s[1] - 0.3) <= 1e-14 && worst_outer <= 1e-14);
    TEST_MSG(
      "gas_gamma %g: middle speed - v_x %.1e, largest outer wave %.1e of E", gas_gammas[g],
      s[1] - 0.3, worst_outer
    );

    double worst_wave = 0.0, worst_fluct = 0.0;
    for (int n = 0; n < 1000; ++n) {
      double e, v[3], q[4];
      random_prim(&st, n % 4 == 0, &e, v);
      gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, v, q);
      solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q, q, waves, s, amdq, apdq);
      for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
          worst_wave = fmax(worst_wave, fabs(waves[4 * k + i]) / q[0]);
        }
        worst_fluct = fmax(worst_fluct, (fabs(amdq[i]) + fabs(apdq[i])) / q[0]);
      }
    }
    TEST_CHECK(worst_wave <= 1e-8 && worst_fluct <= 1e-12);
    TEST_MSG(
      "gas_gamma %g: trivial problem, largest wave %.1e, fluctuation %.1e (relative to E)",
      gas_gammas[g], worst_wave, worst_fluct
    );
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_degenerate_bracket(void)
{
  // A uniform flow at W = 7e4 (lambda-+ within 1e-10 of 1) and two such beams head on: the
  // fluctuations are finite and the uniform problem has none.
  for (int r = 0; r < num_rp; ++r) {
    struct gkyl_wv_eqn *eqn = new_eqn(4.0 / 3.0, rp_types[r]);
    double v = 1.0 - 1.0e-10;
    double vp[3] = {v, 0.0, 0.0}, vm[3] = {-v, 0.0, 0.0}, q[4], qm[4];
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, 1.0, vp, q);
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, 1.0, vm, qm);
    double waves[12], s[3], amdq[4], apdq[4];
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q, q, waves, s, amdq, apdq);
    double worst_fluct = 0.0, worst_wave = 0.0;
    int num_inf = 0;
    for (int i = 0; i < 4; ++i) {
      num_inf += !(isfinite(amdq[i]) && isfinite(apdq[i]));
      worst_fluct = fmax(worst_fluct, (fabs(amdq[i]) + fabs(apdq[i])) / q[0]);
      for (int k = 0; k < eqn->num_waves; ++k) {
        worst_wave = fmax(worst_wave, fabs(waves[4 * k + i]) / q[0]);
      }
    }
    solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q, qm, waves, s, amdq, apdq);
    for (int i = 0; i < 4; ++i) {
      num_inf += !(isfinite(amdq[i]) && isfinite(apdq[i]));
    }
    TEST_CHECK(num_inf == 0 && worst_fluct <= 1e-15 && worst_wave <= 1e-7);
    TEST_MSG(
      "%s: %d non-finite fluctuations; uniform flow, (|amdq| + |apdq|)/E %.1e, |wave|/E %.1e",
      rp_names[r], num_inf, worst_fluct, worst_wave
    );
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_first_order_positivity(void)
{
  // First-order update of random admissible triples, U_i - nu/alpha (A+dQ_{i-1/2} + A-dQ_{i+1/2}),
  // at nu = 2/3 (the sub-updates of p = 1 DG at lambda alpha = 1/3): admissible every time for the
  // solvers whose intermediate states are admissible (HLLC, HLL, Lax; the Roe states are not made
  // admissible).
  for (int g = 0; g < num_gas_gamma; ++g) {
    for (int r = 0; r < num_rp; ++r) {
      if (rp_types[r] == WV_SR_ULTRA_REL_EULER_RP_ROE) {
        continue;
      }
      struct gkyl_wv_eqn *eqn = new_eqn(gas_gammas[g], rp_types[r]);
      uint64_t st = 5;
      int num_bad = 0;
      for (int n = 0; n < 3000; ++n) {
        double q[3][4], amax = 0.0;
        for (int c = 0; c < 3; ++c) {
          double e, v[3];
          random_prim(&st, (n + c) % 4 == 0, &e, v);
          gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, v, q[c]);
          amax = fmax(amax, gkyl_wv_eqn_max_speed(eqn, q[c]));
        }
        double waves[12], s[3], amdq_l[4], apdq_l[4], amdq_r[4], apdq_r[4], qn[4];
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q[0], q[1], waves, s, amdq_l, apdq_l);
        solve_rp(eqn, GKYL_WV_HIGH_ORDER_FLUX, q[1], q[2], waves, s, amdq_r, apdq_r);
        for (int i = 0; i < 4; ++i) {
          qn[i] = q[1][i] - (2.0 / 3.0) / amax * (apdq_l[i] + amdq_r[i]);
        }
        num_bad += !gkyl_wv_eqn_check_inv(eqn, qn);
      }
      TEST_CHECK(num_bad == 0);
      TEST_MSG("gas_gamma %g, %s: %d inadmissible updates", gas_gammas[g], rp_names[r], num_bad);
      gkyl_wv_eqn_release(eqn);
    }
  }
}

TEST_LIST = {
  {"object", test_object},
  {"prim_round_trip", test_prim_round_trip},
  {"check_inv", test_check_inv},
  {"flux", test_flux},
  {"speeds", test_speeds},
  {"riemann_identities", test_riemann_identities},
  {"roe_consistency", test_roe_consistency},
  {"low_order_lax", test_low_order_lax},
  {"theta_to_admissible", test_theta_to_admissible},
  {"numerical_flux", test_numerical_flux},
  {"hllc_contact", test_hllc_contact},
  {"degenerate_bracket", test_degenerate_bracket},
  {"first_order_positivity", test_first_order_positivity},
  {NULL, NULL}
};
