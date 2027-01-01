/* -*- c -*- */

#include <stdio.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_util.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_maxwell_priv.h>
int cu_wv_maxwell_test(const struct gkyl_wv_eqn *eqn);
int cu_wv_maxwell_fused_test(const struct gkyl_wv_eqn *eqn);
}

__global__ void
ker_cu_wv_maxwell_test(const struct gkyl_wv_eqn *eqn, int *nfail)
{
  *nfail = 0;

  GKYL_CU_CHECK(eqn->num_equations == 8, nfail);
  GKYL_CU_CHECK(eqn->num_waves == 6, nfail);

  // DO NOT DO THIS IN PRODUCTION! ONLY FOR TESTING
  struct wv_maxwell *maxwell = container_of(eqn, struct wv_maxwell, eqn);

  double c = maxwell->c;
  double c2 = c * c;
  double e_fact = maxwell->e_fact;
  double b_fact = maxwell->b_fact;

  double Ex = 1.0, Ey = 0.1, Ez = 0.2;
  double Bx = 10.0, By = 10.1, Bz = 10.2;
  double phi = 0.01, psi = 0.02;
  double q[8] = {Ex, Ey, Ez, Bx, By, Bz, phi, psi};

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  double fluxes[3][8] = {
    {e_fact * c2 * q[6], c2 * q[5], -c2 * q[4],

     b_fact * q[7], -q[2], q[1],

     e_fact * q[0], b_fact * c2 * q[3]},
    {-c2 * q[5], e_fact * c2 * q[6], c2 * q[3],

     q[2], b_fact * q[7], -q[0],

     e_fact * q[1], b_fact * c2 * q[4]},
    {c2 * q[4], -c2 * q[3], e_fact * c2 * q[6],

     -q[1], q[0], b_fact * q[7],

     e_fact * q[2], b_fact * c2 * q[5]}

  };

  double q_local[8], flux_local[8], flux[8];

  for (int d = 0; d < 3; ++d) {
    eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], q, q_local);
    gkyl_maxwell_flux(c, e_fact, b_fact, q_local, flux_local);
    eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], flux_local, flux);

    for (int m = 0; m < 8; ++m) {
      GKYL_CU_CHECK(fabs(flux[m] - fluxes[d][m]) / flux[m] < 1e-14, nfail);
    }

    // check Riemann transform
    double w1[8], q1[8];
    eqn->cons_to_riem(eqn, q_local, q_local, w1);
    eqn->riem_to_cons(eqn, q_local, w1, q1);

    for (int m = 0; m < 8; ++m) {
      GKYL_CU_CHECK(q_local[m] == q1[m], nfail);
    }
  }
  double q_l[8], q_g[8];
  for (int d = 0; d < 3; ++d) {
    eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], q, q_l);
    eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], q_l, q_g);

    for (int m = 0; m < 8; ++m) {
      GKYL_CU_CHECK(q[m] == q_g[m], nfail);
    }
  }
}

int
cu_wv_maxwell_test(const struct gkyl_wv_eqn *eqn)
{
  int *nfail_dev = (int *)gkyl_cu_malloc(sizeof(int));
  ker_cu_wv_maxwell_test<<<1, 1>>>(eqn, nfail_dev);

  int nfail;
  gkyl_cu_memcpy(&nfail, nfail_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  gkyl_cu_free(nfail_dev);

  return nfail;
}

// Relative difference below which two values of the fused test agree.
#define FUSED_EPS 1e-14

/**
 * Check on the device that the fused function returns the waves, speeds and fluctuations of the
 * separate rotation, wave and fluctuation functions.
 *
 * @param eqn Equation object on the device.
 * @param nfail On output, number of failed checks.
 */
__global__ void
ker_cu_wv_maxwell_fused_test(const struct gkyl_wv_eqn *eqn, int *nfail)
{
  enum { MEQN = 8, MWAVES = 6 };
  *nfail = 0;

  // The fields are in SI units, with E of the size of c B.
  double ql[MEQN] = {0.3, 1.0, -0.2, 1.0e-9, -0.75e-9, 0.4e-9, 0.1, 0.2e-9};
  double qr[MEQN] = {-0.1, -1.0, 0.5, 2.0e-9, 0.75e-9, -0.3e-9, -0.2, 0.1e-9};

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};
  double lenr = 1.3;
  enum gkyl_wv_flux_type types[2] = {GKYL_WV_HIGH_ORDER_FLUX, GKYL_WV_LOW_ORDER_FLUX};

  for (int t = 0; t < 2; ++t) {
    // The low-order flux has two waves.
    int mwaves = t == 0 ? MWAVES : 2;
    for (int d = 0; d < 3; ++d) {
      double ql_local[MEQN], qr_local[MEQN], delta[MEQN];
      eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], ql, ql_local);
      eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], qr, qr_local);
      for (int i = 0; i < MEQN; ++i) {
        delta[i] = qr_local[i] - ql_local[i];
      }

      double s[MWAVES], waves_local[MWAVES * MEQN], amdq_local[MEQN], apdq_local[MEQN];
      double max_speed =
        eqn->waves_func(eqn, types[t], delta, ql_local, qr_local, 1.0, 1.0, waves_local, s);
      for (int mw = 0; mw < mwaves; ++mw) {
        s[mw] *= lenr;
      }
      eqn->qfluct_func(
        eqn, types[t], ql_local, qr_local, 1.0, 1.0, waves_local, s, amdq_local, apdq_local
      );

      double waves[MWAVES * MEQN] = {0.0}, amdq[MEQN], apdq[MEQN];
      for (int mw = 0; mw < mwaves; ++mw) {
        eqn->rotate_to_global_func(
          eqn, tau1[d], tau2[d], norm[d], &waves_local[mw * MEQN], &waves[mw * MEQN]
        );
      }
      eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], amdq_local, amdq);
      eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], apdq_local, apdq);

      double s_fused[MWAVES], waves_fused[MWAVES * MEQN], amdq_fused[MEQN], apdq_fused[MEQN];
      double max_speed_fused = eqn->fuse_waves_qfluct_func(
        eqn, types[t], tau1[d], tau2[d], norm[d], lenr, ql, qr, 1.0, 1.0, waves_fused, s_fused,
        amdq_fused, apdq_fused
      );

      GKYL_CU_CHECK(fabs(max_speed_fused - lenr * max_speed) <= FUSED_EPS * lenr * max_speed, nfail);
      for (int mw = 0; mw < mwaves; ++mw) {
        GKYL_CU_CHECK(fabs(s_fused[mw] - s[mw]) <= FUSED_EPS * fabs(s[mw]), nfail);
      }
      for (int i = 0; i < MWAVES * MEQN; ++i) {
        GKYL_CU_CHECK(fabs(waves_fused[i] - waves[i]) <= FUSED_EPS * fabs(waves[i]), nfail);
      }
      for (int i = 0; i < MEQN; ++i) {
        GKYL_CU_CHECK(fabs(amdq_fused[i] - amdq[i]) <= FUSED_EPS * fabs(amdq[i]), nfail);
        GKYL_CU_CHECK(fabs(apdq_fused[i] - apdq[i]) <= FUSED_EPS * fabs(apdq[i]), nfail);
      }
    }
  }
}

/**
 * Run the check of the fused function on the device.
 *
 * @param eqn Equation object on the device.
 * @return Number of failed checks.
 */
int
cu_wv_maxwell_fused_test(const struct gkyl_wv_eqn *eqn)
{
  int *nfail_dev = (int *)gkyl_cu_malloc(sizeof(int));
  ker_cu_wv_maxwell_fused_test<<<1, 1>>>(eqn, nfail_dev);

  int nfail;
  gkyl_cu_memcpy(&nfail, nfail_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  gkyl_cu_free(nfail_dev);

  return nfail;
}
