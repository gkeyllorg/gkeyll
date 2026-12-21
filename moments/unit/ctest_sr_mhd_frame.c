#include <acutest.h>
#include <float.h>
#include <math.h>

#include <gkyl_sr_mhd_frame.h>

// Uniform random number in [0, 1) (xorshift64*, deterministic).
static double
rnd(unsigned long long *st)
{
  *st ^= *st >> 12;
  *st ^= *st << 25;
  *st ^= *st >> 27;
  return (double)((*st * 2685821657736338717ULL) >> 11) * 0x1.0p-53;
}

// A random state: rho in [0.1, 10], Theta = 10^[-6, 2], |v| up to vmax, |B| = 10^[-3, 1.5].
static void
random_prim(
  unsigned long long *st, const struct sr_euler_eos *eos, double vmax, struct gkyl_sr_mhd_prim *p,
  double *B
)
{
  double rho = 0.1 + 9.9 * rnd(st);
  double theta = pow(10.0, -6.0 + 8.0 * rnd(st));
  double v[3], vn = 0.0;
  for (int i = 0; i < 3; ++i) {
    v[i] = rnd(st) - 0.5;
    vn += v[i] * v[i];
  }
  double vm = vmax * rnd(st) / sqrt(vn);
  double bm = pow(10.0, -3.0 + 4.5 * rnd(st));
  for (int i = 0; i < 3; ++i) {
    v[i] *= vm;
    B[i] = bm * (2.0 * rnd(st) - 1.0);
  }
  double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
  double u[3] = {w * v[0], w * v[1], w * v[2]};
  gkyl_sr_mhd_prim_init(eos, rho, theta, u, B, p);
}

// Conserved state and flux of primitive variables V = (rho, p, v_x, v_y, v_z, B_x, B_y, B_z).
static void
uf_of_v(const struct sr_euler_eos *eos, const double *V, double *q, double *f)
{
  double v2 = V[2] * V[2] + V[3] * V[3] + V[4] * V[4], w = 1.0 / sqrt(1.0 - v2);
  double u[3] = {w * V[2], w * V[3], w * V[4]};
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_prim_init(eos, V[0], V[1] / V[0], u, &V[5], &p);
  gkyl_sr_mhd_frame_cons(&p, &V[5], 0.0, q);
  gkyl_sr_mhd_frame_flux(0.0, q, &p, f);
}

static struct sr_euler_eos
eos_of(int k)
{
  switch (k) {
    case 0:
      return sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 4.0 / 3.0, 3);
    case 1:
      return sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 5.0 / 3.0, 3);
    case 2:
      return sr_euler_eos_init(WV_SR_EULER_EOS_RC, 0.0, 3);
    case 3:
      return sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 3);
    case 4:
      return sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 2);
    default:
      return sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 1);
  }
}

// Number of equations of state of eos_of: ideal (4/3, 5/3), RC and Synge (vdim 3, 2, 1).
#define NUM_EOS 6

// The recovery returns the primitive variables of a state built from them, over a wide range of
// Lorentz factors, temperatures and magnetizations, for every equation of state.
static void
test_c2p_roundtrip(void)
{
  unsigned long long st = 88172645463325252ULL;
  double worst = 0.0;
  int ncorr = 0;
  for (int ke = 0; ke < NUM_EOS; ++ke) {
    struct sr_euler_eos eos = eos_of(ke);
    for (int t = 0; t < 4000; ++t) {
      double vmax = t % 4 == 0 ? 0.9999 : 0.99;
      struct gkyl_sr_mhd_prim p, pr;
      double B[3], q[9];
      random_prim(&st, &eos, vmax, &p, B);
      gkyl_sr_mhd_frame_cons(&p, B, 0.0, q);
      gkyl_sr_mhd_frame_prim(&eos, q, &pr);
      ncorr += pr.corrected;
      // Errors relative to the scales of each variable: the recovery is accurate to round-off of
      // the conserved variables, so Theta is accurate relative to (tau/D + 1) and u relative to W.
      double erho = fabs(pr.rho - p.rho) / p.rho;
      double scale = (q[4] + q[0]) / q[0];
      double eth = fabs(pr.theta - p.theta) / (p.theta + DBL_EPSILON * scale);
      double eu = 0.0;
      for (int i = 0; i < 3; ++i) {
        eu = fmax(eu, fabs(pr.u[i] - p.u[i]) / p.w);
      }
      // Hot or cold, Theta loses digits as tau/D grows against it: compare to that floor.
      double e = fmax(erho, fmax(eu, eth * p.theta / (p.theta + 1e-9 * scale)));
      worst = fmax(worst, e);
    }
  }
  TEST_CHECK(ncorr == 0);
  TEST_MSG("corrected %d physical states", ncorr);
  TEST_CHECK(worst < 1e-6);
  TEST_MSG("worst relative error %g", worst);
}

// Unphysical states are flagged and mapped to admissible primitive variables.
static void
test_c2p_unphysical(void)
{
  struct sr_euler_eos eos = eos_of(0);
  struct gkyl_sr_mhd_prim p;
  double B[3] = {1.0, 0.5, -0.2};
  double u[3] = {0.3, 0.1, 0.0};
  gkyl_sr_mhd_prim_init(&eos, 1.0, 0.1, u, B, &p);
  double q[9];
  gkyl_sr_mhd_frame_cons(&p, B, 0.0, q);
  q[4] *= 0.1; // energy below the magnetic and kinetic energies
  gkyl_sr_mhd_frame_prim(&eos, q, &p);
  TEST_CHECK(p.corrected);
  TEST_CHECK(p.rho > 0.0 && p.theta >= 0.0 && p.w >= 1.0 && isfinite(p.w));
  q[0] = -1.0;
  gkyl_sr_mhd_frame_prim(&eos, q, &p);
  TEST_CHECK(p.corrected && p.rho > 0.0);
}

// The linearized state (gkyl_sr_mhd_frame_dcons) matches finite differences.
static void
test_dcons(void)
{
  unsigned long long st = 1234567ULL;
  struct sr_euler_eos eos = eos_of(2);
  double worst = 0.0, wth = 0.0;
  int wj = -1;
  for (int t = 0; t < 200; ++t) {
    struct gkyl_sr_mhd_prim p;
    double B[3];
    random_prim(&st, &eos, 0.95, &p, B);
    double V[8] = {p.rho, p.rho * p.theta, p.v[0], p.v[1], p.v[2], B[0], B[1], B[2]};
    for (int j = 0; j < 8; ++j) {
      double dv[8] = {0.0}, du[8];
      dv[j] = 1.0;
      gkyl_sr_mhd_frame_dcons(&eos, &p, B, dv, du);
      double h = 1e-4 * fmax(fabs(V[j]), j >= 2 && j <= 4 ? 0.01 : 1e-3);
      if (j == 1) {
        h = 1e-2 * V[1]; // p > 0
      } else if (j >= 5) {
        h = 0.1; // the state is quadratic in B at fixed (rho, p, v): central differences are exact
      }
      // Fourth-order central differences.
      double qs[4][9], f[9];
      const double off[4] = {2.0, 1.0, -1.0, -2.0};
      for (int m = 0; m < 4; ++m) {
        double Vs[8];
        for (int i = 0; i < 8; ++i) {
          Vs[i] = V[i];
        }
        Vs[j] += off[m] * h;
        uf_of_v(&eos, Vs, qs[m], f);
      }
      // Error relative to the derivative, with the round-off of the differences as a floor.
      double nrm = 0.0, err = 0.0, qmax = 0.0;
      for (int i = 0; i < 8; ++i) {
        double fd = (-qs[0][i] + 8.0 * qs[1][i] - 8.0 * qs[2][i] + qs[3][i]) / (12.0 * h);
        nrm = fmax(nrm, fabs(fd));
        err = fmax(err, fabs(fd - du[i]));
        qmax = fmax(qmax, fabs(qs[0][i]));
      }
      double rel = err / fmax(nrm, 1e4 * DBL_EPSILON * qmax / h);
      if (rel > worst) {
        worst = rel;
        wj = j;
        wth = p.theta;
      }
    }
  }
  TEST_CHECK(worst < 1e-6);
  TEST_MSG("worst relative error %g (column %d, Theta %g)", worst, wj, wth);
}

// Residual of the eigenvectors of a state: max_k |N r_k - lambda_k M r_k| / ((|N| + |lambda_k| |M|)
// |r_k|) with M = dU/dV and N = dF/dV (V without B_n) by central differences, and the residual of
// the factorization, |R^-1 R - I|.
static void
eig_residuals(
  const struct sr_euler_eos *eos, const struct gkyl_sr_mhd_prim *p, const double *B,
  double *res_eig, double *res_lu, double *dbn_err
)
{
  struct gkyl_sr_mhd_frame_eig eig;
  gkyl_sr_mhd_frame_eig_init(eos, p, B, &eig);
  double V[8] = {p->rho, p->rho * p->theta, p->v[0], p->v[1], p->v[2], B[0], B[1], B[2]};
  // Columns of M and N for V' = (rho, p, v_x, v_y, v_z, B_y, B_z).
  const int vi[7] = {0, 1, 2, 3, 4, 6, 7};
  const int ui[7] = {0, 1, 2, 3, 4, 6, 7};
  double M[7][7], N[7][7], nm = 0.0, nn = 0.0;
  for (int j = 0; j < 7; ++j) {
    double h = 1e-6 * fmax(fabs(V[vi[j]]), (j >= 2 && j <= 4) ? 0.01 : 1e-3);
    double Vp[8], Vm[8], qp[9], qm[9], fp[9], fm[9];
    for (int i = 0; i < 8; ++i) {
      Vp[i] = Vm[i] = V[i];
    }
    Vp[vi[j]] += h;
    Vm[vi[j]] -= h;
    uf_of_v(eos, Vp, qp, fp);
    uf_of_v(eos, Vm, qm, fm);
    for (int i = 0; i < 7; ++i) {
      M[i][j] = (qp[ui[i]] - qm[ui[i]]) / (2.0 * h);
      N[i][j] = (fp[ui[i]] - fm[ui[i]]) / (2.0 * h);
      nm = fmax(nm, fabs(M[i][j]));
      nn = fmax(nn, fabs(N[i][j]));
    }
  }
  // r_k is in the conserved variables: r_V = M^-1 r_k. Solve with Gaussian elimination.
  *res_eig = 0.0;
  for (int k = 0; k < 7; ++k) {
    double A[7][8];
    for (int i = 0; i < 7; ++i) {
      for (int j = 0; j < 7; ++j) {
        A[i][j] = M[i][j];
      }
      A[i][7] = eig.r[k][i];
    }
    for (int c = 0; c < 7; ++c) {
      int pv = c;
      for (int i = c + 1; i < 7; ++i) {
        pv = fabs(A[i][c]) > fabs(A[pv][c]) ? i : pv;
      }
      for (int j = 0; j < 8; ++j) {
        double t = A[c][j];
        A[c][j] = A[pv][j];
        A[pv][j] = t;
      }
      for (int i = c + 1; i < 7; ++i) {
        double l = A[i][c] / A[c][c];
        for (int j = c; j < 8; ++j) {
          A[i][j] -= l * A[c][j];
        }
      }
    }
    double rv[7];
    for (int i = 6; i >= 0; --i) {
      double s = A[i][7];
      for (int j = i + 1; j < 7; ++j) {
        s -= A[i][j] * rv[j];
      }
      rv[i] = s / A[i][i];
    }
    double rn = 0.0, res = 0.0;
    for (int i = 0; i < 7; ++i) {
      rn = fmax(rn, fabs(rv[i]));
    }
    for (int i = 0; i < 7; ++i) {
      double s = 0.0;
      for (int j = 0; j < 7; ++j) {
        s += (N[i][j] - eig.lam[k] * M[i][j]) * rv[j];
      }
      res = fmax(res, fabs(s));
    }
    *res_eig = fmax(*res_eig, res / ((nn + fabs(eig.lam[k]) * nm) * rn));
  }
  *res_lu = 0.0;
  for (int k = 0; k < 7; ++k) {
    double amp[7];
    gkyl_sr_mhd_frame_mhd_amp(&eig, eig.r[k], amp);
    for (int i = 0; i < 7; ++i) {
      *res_lu = fmax(*res_lu, fabs(amp[i] - (i == k ? 1.0 : 0.0)));
    }
  }
  double dv[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0}, du[8];
  gkyl_sr_mhd_frame_dcons(eos, p, B, dv, du);
  *dbn_err = 0.0;
  for (int i = 0; i < 5; ++i) {
    *dbn_err = fmax(*dbn_err, fabs(du[i] - eig.dbn[i]));
  }
}

// The right eigenvectors satisfy N r = lambda M r and are independent, for random states and
// every equation of state.
static void
test_eigensystem(void)
{
  unsigned long long st = 42ULL;
  double worst_eig = 0.0, worst_lu = 0.0, worst_dbn = 0.0;
  for (int ke = 0; ke < NUM_EOS; ++ke) {
    struct sr_euler_eos eos = eos_of(ke);
    for (int t = 0; t < 300; ++t) {
      struct gkyl_sr_mhd_prim p;
      double B[3];
      random_prim(&st, &eos, 0.95, &p, B);
      if (p.theta < 1e-4) {
        continue; // finite differences lose accuracy for cold states (checked separately)
      }
      double re, rl, rd;
      eig_residuals(&eos, &p, B, &re, &rl, &rd);
      worst_eig = fmax(worst_eig, re);
      worst_lu = fmax(worst_lu, rl);
      worst_dbn = fmax(worst_dbn, rd);
    }
  }
  TEST_CHECK(worst_eig < 1e-6);
  TEST_MSG("worst eigenvector residual %g", worst_eig);
  TEST_CHECK(worst_lu < 1e-8);
  TEST_MSG("worst factorization residual %g", worst_lu);
  TEST_CHECK(worst_dbn == 0.0);
}

// Degenerate and nearly degenerate states: type I (B_n = 0), type II (B along the normal), type
// II' (c_s^2 = b^2/E), zero field, moving or at rest.
static void
test_degenerate(void)
{
  struct sr_euler_eos eos = eos_of(0);
  const double v_mov[3] = {0.3, 0.2, -0.1}, v_rest[3] = {0.0, 0.0, 0.0}, v_x[3] = {0.5, 0.0, 0.0};
  const double v_t[3] = {0.3, 0.4, 0.0};
  struct {
    const double *v;
    double B[3];
  } cases[] = {{v_mov, {0.0, 1.0, 0.5}},      {v_rest, {0.0, 1.0, 0.5}},
               {v_rest, {1.0, 0.0, 0.0}},     {v_x, {1.0, 0.0, 0.0}},
               {v_t, {1.0, 0.0, 0.0}},        {v_mov, {0.0, 0.0, 0.0}},
               {v_rest, {0.0, 0.0, 0.0}},     {v_mov, {1e-7, 1.0, 0.5}},
               {v_rest, {1.0, 1e-7, 0.0}},    {v_mov, {0.8, 1e-9, 5e-10}},
               {v_mov, {8e-12, 1e-11, 5e-12}}};
  int nc = sizeof(cases) / sizeof(cases[0]);
  for (int c = 0; c < nc + 2; ++c) {
    double rho = 1.0, theta = 0.5, B[3];
    const double *v;
    if (c < nc) {
      v = cases[c].v;
      for (int i = 0; i < 3; ++i) {
        B[i] = cases[c].B[i];
      }
    } else {
      // Type II' at rest (c = nc) and perturbed (c = nc + 1): B_x^2/(rho h + B_x^2) = c_s^2.
      double hm1, dh;
      sr_euler_eos_hm1_dh(&eos, theta, &hm1, &dh);
      double h = 1.0 + hm1, cs2 = sr_euler_cs2(theta, h, dh);
      v = v_rest;
      B[0] = sqrt(cs2 * rho * h / (1.0 - cs2));
      B[1] = c == nc ? 0.0 : 1e-6;
      B[2] = 0.0;
    }
    double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    double u[3] = {w * v[0], w * v[1], w * v[2]};
    struct gkyl_sr_mhd_prim p;
    gkyl_sr_mhd_prim_init(&eos, rho, theta, u, B, &p);
    double re, rl, rd;
    eig_residuals(&eos, &p, B, &re, &rl, &rd);
    TEST_CHECK(re < 1e-6);
    TEST_MSG("case %d: eigenvector residual %g", c, re);
    TEST_CHECK(rl < 1e-8);
    TEST_MSG("case %d: factorization residual %g", c, rl);
    // Independence: the inverse is bounded (the eigenvectors are normalized to entries <= 1).
    struct gkyl_sr_mhd_frame_eig eig;
    gkyl_sr_mhd_frame_eig_init(&eos, &p, B, &eig);
    double amax = 0.0;
    for (int i = 0; i < 7; ++i) {
      double e[7] = {0.0}, amp[7];
      e[i] = 1.0;
      gkyl_sr_mhd_frame_mhd_amp(&eig, e, amp);
      for (int k = 0; k < 7; ++k) {
        amax = fmax(amax, fabs(amp[k]));
      }
    }
    TEST_CHECK(amax < 1e3);
    TEST_MSG("case %d: largest entry of R^-1 %g", c, amax);
    // The speeds are ordered.
    for (int k = 0; k < 6; ++k) {
      TEST_CHECK(eig.lam[k] <= eig.lam[k + 1] + 1e-15); // ties (B = 0) to round-off
      TEST_MSG(
        "case %d: lam[%d] = %.17g > lam[%d] = %.17g", c, k, eig.lam[k], k + 1, eig.lam[k + 1]
      );
    }
  }
}

// The characteristic decomposition with the divergence waves is invertible.
static void
test_char_roundtrip(void)
{
  unsigned long long st = 777ULL;
  struct sr_euler_eos eos = eos_of(1);
  for (int t = 0; t < 100; ++t) {
    struct gkyl_sr_mhd_prim p;
    double B[3];
    random_prim(&st, &eos, 0.9, &p, B);
    struct gkyl_sr_mhd_frame_eig eig;
    gkyl_sr_mhd_frame_eig_init(&eos, &p, B, &eig);
    for (int d = 0; d < 2; ++d) {
      enum gkyl_wv_mhd_div_constraint divb = d == 0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
      double dq[9], amp[9], dq2[9];
      for (int i = 0; i < 9; ++i) {
        dq[i] = rnd(&st) - 0.5;
      }
      gkyl_sr_mhd_frame_char_amp(divb, &eig, dq, amp);
      gkyl_sr_mhd_frame_char_recomp(divb, &eig, amp, dq2);
      for (int i = 0; i < 9; ++i) {
        TEST_CHECK(gkyl_compare_double(dq[i], dq2[i], 1e-9 * 1e3));
      }
    }
  }
}

// Waves, speeds and fluctuations of a solver in flat space: every wave obeys the jump conditions,
// and the fluctuations are the speeds times the waves.
static double
riemann_flat(
  enum gkyl_wv_sr_mhd_rp rp, enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos,
  double ch, const double *ql, const double *qr, double *waves, double *s, double *amdq,
  double *apdq
)
{
  double smax = gkyl_sr_mhd_frame_waves(rp, divb, eos, ch, ql, qr, waves, s);
  gkyl_sr_mhd_frame_qfluct_speeds(gkyl_sr_mhd_frame_num_waves(rp), waves, s, amdq, apdq);
  return smax;
}

// Waves, speeds and fluctuations of a solver through a face: with GLM the fluctuations of the two
// divergence waves are jumps of the flux.
static double
riemann_face(
  enum gkyl_wv_sr_mhd_rp rp, enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos,
  double ch, const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves,
  double *s, double *amdq, double *apdq
)
{
  double smax = gkyl_sr_mhd_frame_face_waves(rp, divb, eos, ch, face, ql, qr, waves, s);
  int nw = gkyl_sr_mhd_frame_num_waves(rp);
  double sf[9];
  for (int k = 0; k < nw; ++k) {
    sf[k] = face->lenr * s[k] - face->shift;
  }
  if (divb == GKYL_MHD_DIVB_GLM) {
    gkyl_sr_mhd_frame_face_qfluct_glm(eos, ch, face, nw, ql, qr, waves, sf, amdq, apdq);
  } else {
    gkyl_sr_mhd_frame_qfluct_speeds(nw, waves, sf, amdq, apdq);
  }
  return smax;
}

// Every solver, with every equation of state, in flat space: the fluctuations (the speeds times
// the waves) sum to the jump of the flux, two equal states give no fluctuation, and the waves sum
// to the jump of the state (with GLM for D, B_n and psi: the divergence waves hold the jump of the
// flux over their speed, which is not the jump of the state for the momentum, the energy and the
// transverse field). Through a flat face the waves and the fluctuations of the form of a spacetime
// agree with them, but for the two divergence waves, which are the jumps of the state.
static void
test_riemann(void)
{
  unsigned long long st = 99ULL;
  const struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  const enum gkyl_wv_sr_mhd_rp rps[4] = {
    WV_SR_MHD_RP_HLLD, WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX, WV_SR_MHD_RP_ROE
  };
  for (int t = 0; t < 6 * 100; ++t) {
    struct sr_euler_eos eos = eos_of(t % NUM_EOS);
    struct gkyl_sr_mhd_prim pl, pr;
    double Bl[3], Br[3], ql[9], qr[9];
    random_prim(&st, &eos, 0.9, &pl, Bl);
    random_prim(&st, &eos, 0.9, &pr, Br);
    gkyl_sr_mhd_frame_cons(&pl, Bl, 0.1 * (rnd(&st) - 0.5), ql);
    gkyl_sr_mhd_frame_cons(&pr, Br, 0.1 * (rnd(&st) - 0.5), qr);
    for (int r = 0; r < 4; ++r) {
      for (int d = 0; d < 2; ++d) {
        enum gkyl_wv_mhd_div_constraint divb = d == 0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
        double ch = 0.9;
        int nw = gkyl_sr_mhd_frame_num_waves(rps[r]);
        double waves[9 * 9], s[9], amdq[9], apdq[9];
        riemann_flat(rps[r], divb, &eos, ch, ql, qr, waves, s, amdq, apdq);
        double wavesf[9 * 9], sf[9], amdqf[9], apdqf[9];
        riemann_face(rps[r], divb, &eos, ch, &flat, ql, qr, wavesf, sf, amdqf, apdqf);
        struct gkyl_sr_mhd_prim al, ar;
        gkyl_sr_mhd_frame_prim(&eos, ql, &al);
        gkyl_sr_mhd_frame_prim(&eos, qr, &ar);
        double fl[9], fr[9], chf = d == 0 ? ch : 0.0;
        gkyl_sr_mhd_frame_flux(chf, ql, &al, fl);
        gkyl_sr_mhd_frame_flux(chf, qr, &ar, fr);
        for (int i = 0; i < 9; ++i) {
          double sw = 0.0, swf = 0.0, sc = fabs(ql[i]) + fabs(qr[i]) + 1.0;
          for (int k = 0; k < nw; ++k) {
            sw += waves[9 * k + i];
            swf += wavesf[9 * k + i];
          }
          // The Roe waves are amplitudes of a solve with the eigenvectors: round-off times their
          // condition number, which is large for cold states (slow and entropy waves align).
          double wtol = (rps[r] == WV_SR_MHD_RP_ROE ? 1e-7 : 1e-13) * sc;
          bool is_state_jump = d == 1 || i == 0 || i == 5 || i == 8;
          TEST_CHECK(!is_state_jump || fabs(sw - (qr[i] - ql[i])) < wtol);
          TEST_MSG("rp %d divb %d comp %d: waves %.17g vs %.17g", r, d, i, sw, qr[i] - ql[i]);
          TEST_CHECK(fabs(swf - (qr[i] - ql[i])) < wtol);
          for (int k = 1; k < nw - 1; ++k) {
            TEST_CHECK(wavesf[9 * k + i] == waves[9 * k + i] && sf[k] == s[k]);
          }
          double ftol = 1e-13 * (fabs(fl[i]) + fabs(fr[i]) + 1.0);
          for (int k = 0; k < nw; ++k) {
            ftol += 1e-13 * fabs(s[k] * waves[9 * k + i]);
          }
          TEST_CHECK(fabs(amdqf[i] - amdq[i]) < ftol && fabs(apdqf[i] - apdq[i]) < ftol);
          TEST_MSG(
            "rp %d divb %d comp %d: flat %.17g %.17g, face %.17g %.17g", r, d, i, amdq[i], apdq[i],
            amdqf[i], apdqf[i]
          );
          // Round-off of the sum of the speeds times the waves: the Roe waves of very different
          // states can be much larger than the jump of the state (ill-conditioned eigenvectors),
          // and cancel.
          double fsc = fabs(fl[i]) + fabs(fr[i]) + 1.0;
          for (int k = 0; k < nw; ++k) {
            fsc += fabs(s[k] * waves[9 * k + i]);
          }
          TEST_CHECK(fabs(amdq[i] + apdq[i] - (fr[i] - fl[i])) < 1e-13 * fsc);
          TEST_MSG(
            "rp %d divb %d comp %d: %.17g vs %.17g", r, d, i, amdq[i] + apdq[i], fr[i] - fl[i]
          );
        }
        for (int k = 0; k < nw; ++k) {
          TEST_CHECK(fabs(s[k]) <= 1.0);
        }
        // Consistency.
        riemann_flat(rps[r], divb, &eos, ch, ql, ql, waves, s, amdq, apdq);
        for (int i = 0; i < 9; ++i) {
          TEST_CHECK(fabs(amdq[i]) < 1e-12 * (fabs(fl[i]) + 1.0));
          TEST_CHECK(fabs(apdq[i]) < 1e-12 * (fabs(fl[i]) + 1.0));
        }
      }
    }
  }
}

// A state moving faster than every wave to the right: no left-going fluctuation (HLLD, HLL, Roe).
static void
test_upwind(void)
{
  struct sr_euler_eos eos = eos_of(1);
  const struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  double u[3] = {10.0, 0.5, 0.0}, Bl[3] = {0.1, 0.2, 0.1}, Br[3] = {0.1, 0.25, 0.05};
  struct gkyl_sr_mhd_prim pl, pr;
  gkyl_sr_mhd_prim_init(&eos, 1.0, 0.01, u, Bl, &pl);
  u[1] = 0.6;
  gkyl_sr_mhd_prim_init(&eos, 1.2, 0.012, u, Br, &pr);
  double ql[9], qr[9];
  gkyl_sr_mhd_frame_cons(&pl, Bl, 0.0, ql);
  gkyl_sr_mhd_frame_cons(&pr, Br, 0.0, qr);
  const enum gkyl_wv_sr_mhd_rp rps[3] = {WV_SR_MHD_RP_HLLD, WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_ROE};
  for (int r = 0; r < 3; ++r) {
    double waves[9 * 9], s[9], amdq[9], apdq[9];
    riemann_flat(rps[r], GKYL_MHD_DIVB_NONE, &eos, 0.0, ql, qr, waves, s, amdq, apdq);
    for (int i = 0; i < 9; ++i) {
      TEST_CHECK(fabs(amdq[i]) < 1e-13 * (fabs(apdq[i]) + 1.0));
    }
  }
}

// Conserved state, primitive variables and flux of V = (rho, p, v_x, v_y, v_z, B_x, B_y, B_z).
static void
state_of_v(
  const struct sr_euler_eos *eos, const double *V, double *q, struct gkyl_sr_mhd_prim *p, double *f
)
{
  double v2 = V[2] * V[2] + V[3] * V[3] + V[4] * V[4], w = 1.0 / sqrt(1.0 - v2);
  double u[3] = {w * V[2], w * V[3], w * V[4]};
  gkyl_sr_mhd_prim_init(eos, V[0], V[1] / V[0], u, &V[5], p);
  gkyl_sr_mhd_frame_cons(p, &V[5], 0.0, q);
  gkyl_sr_mhd_frame_flux(0.0, q, p, f);
}

// Largest fluctuation of a solver between two states, relative to the largest flux.
static double
max_fluct(
  enum gkyl_wv_sr_mhd_rp rp, const struct sr_euler_eos *eos, const double *ql, const double *qr,
  const double *fl, double *amdq, double *apdq
)
{
  const struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  double waves[9 * 9], s[9], fm = 0.0, fsc = 0.0;
  riemann_flat(rp, GKYL_MHD_DIVB_NONE, eos, 0.0, ql, qr, waves, s, amdq, apdq);
  for (int i = 0; i < 9; ++i) {
    fm = fmax(fm, fmax(fabs(amdq[i]), fabs(apdq[i])));
    fsc = fmax(fsc, fabs(fl[i]));
  }
  return fm / fmax(fsc, 1.0);
}

// HLLD resolves the isolated discontinuities of the middle of the fan exactly, where HLL diffuses
// them: a stationary contact (Mignone, Ugliano & Bodo 2009, the contact wave of their table 1) and a
// stationary tangential discontinuity without a normal field (the jump of the transverse field and
// velocity at a uniform total pressure), for which the fluctuations vanish.
static void
test_hlld_stationary(void)
{
  struct sr_euler_eos eos = eos_of(1);
  for (int c = 0; c < 2; ++c) {
    double Vl[8], Vr[8];
    if (c == 0) {
      const double vl[8] = {10.0, 1.0, 0.0, 0.7, 0.2, 5.0, 1.0, 0.5};
      const double vr[8] = {1.0, 1.0, 0.0, 0.7, 0.2, 5.0, 1.0, 0.5};
      for (int i = 0; i < 8; ++i) {
        Vl[i] = vl[i];
        Vr[i] = vr[i];
      }
    } else {
      // B_n = 0: the total pressure p + B_t^2/2 (at rest in x, b^2 = B^2 (1 - v^2) + (B.v)^2) is
      // uniform.
      const double vl[8] = {1.0, 1.0, 0.0, 0.3, 0.0, 0.0, 1.0, 0.5};
      const double vr[8] = {0.5, 0.0, 0.0, -0.4, 0.1, 0.0, 0.5, -0.2};
      for (int i = 0; i < 8; ++i) {
        Vl[i] = vl[i];
        Vr[i] = vr[i];
      }
      struct gkyl_sr_mhd_prim p;
      double q[9], f[9];
      state_of_v(&eos, Vl, q, &p, f);
      double ptot_l = p.rho * p.theta + 0.5 * p.b2;
      Vr[1] = 1.0;
      state_of_v(&eos, Vr, q, &p, f);
      Vr[1] = ptot_l - 0.5 * p.b2;
    }
    struct gkyl_sr_mhd_prim pl, pr;
    double ql[9], qr[9], fl[9], fr[9], amdq[9], apdq[9];
    state_of_v(&eos, Vl, ql, &pl, fl);
    state_of_v(&eos, Vr, qr, &pr, fr);
    double e_hlld = max_fluct(WV_SR_MHD_RP_HLLD, &eos, ql, qr, fl, amdq, apdq);
    double e_hll = max_fluct(WV_SR_MHD_RP_HLL, &eos, ql, qr, fl, amdq, apdq);
    TEST_CHECK(e_hlld < 1e-10);
    TEST_CHECK(e_hll > 1e-2);
    TEST_MSG("case %d: largest fluctuation HLLD %g, HLL %g", c, e_hlld, e_hll);
  }
}

// The rotational wave of Mignone, Ugliano & Bodo (2009) (table 1, given to six digits): the HLLD
// fan puts the jump in the Alfven wave (the other waves carry the round-off of the data), and the
// numerical flux is the upwind flux of the isolated wave to that accuracy.
static void
test_hlld_rotational(void)
{
  struct sr_euler_eos eos = eos_of(1);
  const double Vl[8] = {1.0, 1.0, 0.4, -0.3, 0.5, 2.4, 1.0, -1.6};
  const double Vr[8] = {1.0, 1.0, 0.377347, -0.482389, 0.424190, 2.4, -0.1, -2.178213};
  struct gkyl_sr_mhd_prim pl, pr;
  double ql[9], qr[9], fl[9], fr[9];
  state_of_v(&eos, Vl, ql, &pl, fl);
  state_of_v(&eos, Vr, qr, &pr, fr);
  double lml, lpl, lmr, lpr;
  gkyl_sr_mhd_frame_fast_speeds(&pl, &lml, &lpl);
  gkyl_sr_mhd_frame_fast_speeds(&pr, &lmr, &lpr);
  double waves[5 * 9], s[5];
  TEST_CHECK(
    gkyl_sr_mhd_hlld_waves(ql, qr, &pl, &pr, fl, fr, &eos, fmin(lml, lmr), fmax(lpl, lpr), waves, s)
  );
  // Strength of each wave: the largest change of a component.
  double str[5];
  for (int k = 0; k < 5; ++k) {
    str[k] = 0.0;
    for (int i = 0; i < 8; ++i) {
      str[k] = fmax(str[k], fabs(waves[9 * k + i]));
    }
  }
  int ka = str[1] > str[3] ? 1 : 3; // the Alfven wave that carries the jump
  double sa = s[ka], dmax = 0.0;
  for (int i = 0; i < 8; ++i) {
    dmax = fmax(dmax, fabs(qr[i] - ql[i]));
  }
  for (int k = 0; k < 5; ++k) {
    if (k != ka) {
      TEST_CHECK(str[k] < 1e-4 * dmax);
      TEST_MSG("wave %d: strength %g of %g", k, str[k], dmax);
    }
  }
  // Upwind flux of the isolated wave.
  const struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  double fh[9], fhll[9], e_hlld = 0.0, e_hll = 0.0, fsc = 0.0;
  gkyl_sr_mhd_frame_numerical_flux(
    WV_SR_MHD_RP_HLLD, GKYL_MHD_DIVB_NONE, &eos, 0.0, &flat, ql, qr, fh
  );
  gkyl_sr_mhd_frame_numerical_flux(
    WV_SR_MHD_RP_HLL, GKYL_MHD_DIVB_NONE, &eos, 0.0, &flat, ql, qr, fhll
  );
  const double *fup = sa > 0.0 ? fl : fr;
  for (int i = 0; i < 8; ++i) {
    e_hlld = fmax(e_hlld, fabs(fh[i] - fup[i]));
    e_hll = fmax(e_hll, fabs(fhll[i] - fup[i]));
    fsc = fmax(fsc, fabs(fup[i]));
  }
  TEST_CHECK(e_hlld < 1e-4 * fsc);
  TEST_CHECK(e_hll > 1e-2 * fsc);
  TEST_MSG("Alfven speed %g; flux error HLLD %g, HLL %g (of %g)", sa, e_hlld, e_hll, fsc);
}

// Between neighbouring states (a random state and its random perturbation) the HLLD solution is
// accepted: always for perturbations of 1e-3, and almost always for perturbations of 10% (in cold
// magnetized states the function of the total pressure has poles near the solution, and the
// solver takes HLL where its iteration fails). An accepted fan has admissible states (the recovery
// needs no correction) and speeds ordered between the fast speeds. Equal states have no waves.
static void
test_hlld_accept(void)
{
  unsigned long long st = 7ULL;
  for (int m = 0; m < 2; ++m) {
    double eps = m == 0 ? 1e-3 : 0.1;
    int ntot = 0, nacc = 0, nbad = 0;
    for (int t = 0; t < NUM_EOS * 500; ++t) {
      struct sr_euler_eos eos = eos_of(t % NUM_EOS);
      struct gkyl_sr_mhd_prim pl, pr;
      double Bl[3], Br[3], ql[9], qr[9], fl[9], fr[9], u[3];
      random_prim(&st, &eos, 0.95, &pl, Bl);
      for (int i = 0; i < 3; ++i) {
        u[i] = pl.u[i] * (1.0 + eps * (2.0 * rnd(&st) - 1.0)) + 0.1 * eps * (2.0 * rnd(&st) - 1.0);
        Br[i] = Bl[i] * (1.0 + eps * (2.0 * rnd(&st) - 1.0));
      }
      double rho = pl.rho * (1.0 + eps * (2.0 * rnd(&st) - 1.0));
      double theta = pl.theta * (1.0 + eps * (2.0 * rnd(&st) - 1.0));
      // Decoupled states: a common normal field.
      Bl[0] = Br[0] = 0.5 * (Bl[0] + Br[0]);
      gkyl_sr_mhd_prim_set_field(Bl, &pl);
      gkyl_sr_mhd_prim_init(&eos, rho, theta, u, Br, &pr);
      gkyl_sr_mhd_frame_cons(&pl, Bl, 0.0, ql);
      gkyl_sr_mhd_frame_cons(&pr, Br, 0.0, qr);
      gkyl_sr_mhd_frame_flux(0.0, ql, &pl, fl);
      gkyl_sr_mhd_frame_flux(0.0, qr, &pr, fr);
      double lml, lpl, lmr, lpr;
      gkyl_sr_mhd_frame_fast_speeds(&pl, &lml, &lpl);
      gkyl_sr_mhd_frame_fast_speeds(&pr, &lmr, &lpr);
      double waves[5 * 9], s[5];
      if (m == 0) {
        // Equal states.
        TEST_CHECK(gkyl_sr_mhd_hlld_waves(ql, ql, &pl, &pl, fl, fl, &eos, lml, lpl, waves, s));
        for (int i = 0; i < 5 * 9; ++i) {
          TEST_CHECK(waves[i] == 0.0);
        }
      }
      ntot += 1;
      if (!gkyl_sr_mhd_hlld_waves(
            ql, qr, &pl, &pr, fl, fr, &eos, fmin(lml, lmr), fmax(lpl, lpr), waves, s
          )) {
        continue;
      }
      nacc += 1;
      double q[9];
      for (int i = 0; i < 9; ++i) {
        q[i] = ql[i];
      }
      bool good = true;
      for (int k = 0; k < 5; ++k) {
        good = good && s[k] >= fmin(lml, lmr) && s[k] <= fmax(lpl, lpr);
        good = good && (k == 0 || s[k] >= s[k - 1]);
        if (k < 4) {
          struct gkyl_sr_mhd_prim pk;
          for (int i = 0; i < 9; ++i) {
            q[i] += waves[9 * k + i];
          }
          gkyl_sr_mhd_frame_prim(&eos, q, &pk);
          good = good && !pk.corrected;
        }
      }
      nbad += !good;
    }
    TEST_CHECK(nacc >= (m == 0 ? ntot : 0.9 * ntot));
    TEST_CHECK(nbad == 0);
    TEST_MSG(
      "perturbation %g: accepted %d of %d, %d with an inadmissible state or unordered speeds", eps,
      nacc, ntot, nbad
    );
  }
}

// The speed bound holds in every direction, the fast speeds reduce to the Newtonian ones for a
// slow cold flow, and the Alfven speeds to v_x +- B_x/sqrt(rho h + b^2) at rest.
static void
test_speeds(void)
{
  unsigned long long st = 2024ULL;
  struct sr_euler_eos eos = eos_of(1);
  for (int t = 0; t < 500; ++t) {
    struct gkyl_sr_mhd_prim p;
    double B[3];
    random_prim(&st, &eos, 0.99, &p, B);
    double bound = gkyl_sr_mhd_frame_speed_bound(&p);
    for (int k = 0; k < 10; ++k) {
      double th = M_PI * rnd(&st), ph = 2.0 * M_PI * rnd(&st);
      double norm[3] = {sin(th) * cos(ph), sin(th) * sin(ph), cos(th)};
      double tau1[3] = {cos(th) * cos(ph), cos(th) * sin(ph), -sin(th)};
      double tau2[3] = {
        norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
        norm[0] * tau1[1] - norm[1] * tau1[0]
      };
      double q[9], ql[9];
      gkyl_sr_mhd_frame_cons(&p, B, 0.0, q);
      gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q, ql);
      struct gkyl_sr_mhd_prim pl;
      gkyl_sr_mhd_frame_prim(&eos, ql, &pl);
      double lm, lp;
      gkyl_sr_mhd_frame_fast_speeds(&pl, &lm, &lp);
      TEST_CHECK(fmax(fabs(lm), fabs(lp)) <= bound * (1.0 + 1e-10));
    }
  }
  // Newtonian limit: rho = 1, p = 1e-6, B = 1e-3 along x and y, at rest.
  double u0[3] = {0.0, 0.0, 0.0}, B[3] = {1e-3, 1e-3, 0.0};
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_prim_init(&eos, 1.0, 1e-6, u0, B, &p);
  double lam[7];
  gkyl_sr_mhd_frame_speeds(&p, lam);
  double a2 = 5.0 / 3.0 * 1e-6, b2 = 2e-6, bx2 = 1e-6;
  double cf = sqrt(0.5 * (a2 + b2 + sqrt((a2 + b2) * (a2 + b2) - 4.0 * a2 * bx2)));
  double cs = sqrt(0.5 * (a2 + b2 - sqrt((a2 + b2) * (a2 + b2) - 4.0 * a2 * bx2)));
  TEST_CHECK(gkyl_compare_double(lam[6], cf, 1e-5));
  TEST_CHECK(gkyl_compare_double(lam[4], cs, 1e-5));
  TEST_CHECK(gkyl_compare_double(lam[5], 1e-3 / sqrt(p.rho * p.h + p.b2), 1e-12));
  TEST_CHECK(gkyl_compare_double(lam[0], -lam[6], 1e-12));
}

// Through a face of a spacetime (lenr, shift; outside and inside of a horizon, where every speed
// through the face has one sign): the fluctuations sum to the jump of the flux through the face,
// the waves to the jump of the state, and with GLM the fluxes of B_n and psi are those of the exact
// solution of the linear (B_n, psi) problem through the face, fluxes (L psi - sigma B_n,
// L B_n - sigma psi), L = lenr c_h, sigma = shift: B_n -+ psi move at -sigma -+ L.
static void
test_face(void)
{
  unsigned long long st = 7ULL;
  struct sr_euler_eos eos = eos_of(0);
  const enum gkyl_wv_sr_mhd_rp rps[3] = {WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX, WV_SR_MHD_RP_ROE};
  for (int t = 0; t < 200; ++t) {
    struct gkyl_sr_mhd_prim pl, pr;
    double Bl[3], Br[3], ql[9], qr[9];
    random_prim(&st, &eos, 0.9, &pl, Bl);
    random_prim(&st, &eos, 0.9, &pr, Br);
    gkyl_sr_mhd_frame_cons(&pl, Bl, 0.1 * (rnd(&st) - 0.5), ql);
    gkyl_sr_mhd_frame_cons(&pr, Br, 0.1 * (rnd(&st) - 0.5), qr);
    struct gkyl_sr_mhd_face face;
    face.lenr = 0.3 + 1.7 * rnd(&st);
    double inside = t % 4 == 3 ? 3.0 : 0.9; // |shift_n| above lenr in one face of four.
    face.shift = inside * face.lenr * (2.0 * rnd(&st) - 1.0);
    for (int r = 0; r < 3; ++r) {
      for (int d = 0; d < 2; ++d) {
        enum gkyl_wv_mhd_div_constraint divb = d == 0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
        double ch = 0.9, chf = d == 0 ? ch : 0.0;
        int nw = gkyl_sr_mhd_frame_num_waves(rps[r]);
        double waves[9 * 9], s[9], amdq[9], apdq[9];
        riemann_face(rps[r], divb, &eos, ch, &face, ql, qr, waves, s, amdq, apdq);
        struct gkyl_sr_mhd_prim al, ar;
        gkyl_sr_mhd_frame_prim(&eos, ql, &al);
        gkyl_sr_mhd_frame_prim(&eos, qr, &ar);
        double fl[9], fr[9];
        gkyl_sr_mhd_frame_face_flux(&face, chf, ql, &al, fl);
        gkyl_sr_mhd_frame_face_flux(&face, chf, qr, &ar, fr);
        for (int i = 0; i < 9; ++i) {
          double sw = 0.0, sc = fabs(ql[i]) + fabs(qr[i]) + 1.0;
          for (int k = 0; k < nw; ++k) {
            sw += waves[9 * k + i];
          }
          TEST_CHECK(fabs(sw - (qr[i] - ql[i])) < (rps[r] == WV_SR_MHD_RP_ROE ? 1e-7 : 1e-13) * sc);
          // Round-off of the sum of the speeds through the face times the waves: the Roe waves of
          // very different states can be much larger than the jump of the state (ill-conditioned
          // eigenvectors), and cancel.
          double fsc = fabs(fl[i]) + fabs(fr[i]) + 1.0;
          for (int k = 0; k < nw; ++k) {
            fsc += (face.lenr * fabs(s[k]) + fabs(face.shift)) * fabs(waves[9 * k + i]);
          }
          TEST_CHECK(fabs(amdq[i] + apdq[i] - (fr[i] - fl[i])) < 1e-13 * fsc);
          TEST_MSG(
            "t %d rp %d divb %d comp %d: %.17g vs %.17g (scale %.3g)", t, r, d, i,
            amdq[i] + apdq[i], fr[i] - fl[i], fsc
          );
        }
        if (d == 0) {
          // Exact solution of the (B_n, psi) problem: w_-+ = B_n -+ psi upwind of their speeds.
          double ll = face.lenr * ch, sg = face.shift;
          double lam_m = -sg - ll, lam_p = -sg + ll;
          double wm = lam_m > 0.0 ? ql[5] - ql[8] : qr[5] - qr[8];
          double wp = lam_p > 0.0 ? ql[5] + ql[8] : qr[5] + qr[8];
          double fbn = 0.5 * (lam_p * wp + lam_m * wm), fpsi = 0.5 * (lam_p * wp - lam_m * wm);
          double fhat[9];
          gkyl_sr_mhd_frame_numerical_flux(rps[r], divb, &eos, ch, &face, ql, qr, fhat);
          TEST_CHECK(fabs(fhat[5] - fbn) < 1e-13 * (1.0 + fabs(fbn)));
          TEST_CHECK(fabs(fhat[8] - fpsi) < 1e-13 * (1.0 + fabs(fpsi)));
          TEST_MSG(
            "t %d rp %d: flux B_n %.17g vs %.17g, psi %.17g vs %.17g", t, r, fhat[5], fbn, fhat[8],
            fpsi
          );
        }
      }
    }
  }
}

TEST_LIST = {
  {"c2p_roundtrip", test_c2p_roundtrip},
  {"c2p_unphysical", test_c2p_unphysical},
  {"dcons", test_dcons},
  {"eigensystem", test_eigensystem},
  {"degenerate", test_degenerate},
  {"char_roundtrip", test_char_roundtrip},
  {"riemann", test_riemann},
  {"upwind", test_upwind},
  {"hlld_stationary", test_hlld_stationary},
  {"hlld_rotational", test_hlld_rotational},
  {"hlld_accept", test_hlld_accept},
  {"speeds", test_speeds},
  {"face", test_face},
  {NULL, NULL}
};
