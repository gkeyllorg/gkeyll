/* -*- c -*- */

#include <stdio.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>
#include <gkyl_wv_ten_moment_priv.h>
int cu_wv_ten_moment_test(const struct gkyl_wv_eqn *eqn);
int cu_wv_ten_moment_fused_test(const struct gkyl_wv_eqn *eqn);
}

__global__ void
ker_cu_wv_ten_moment_test(const struct gkyl_wv_eqn *eqn, int *nfail)
{
  *nfail = 0;

  GKYL_CU_CHECK(eqn->num_equations == 10, nfail);
  GKYL_CU_CHECK(eqn->num_waves == 5, nfail);

  // DO NOT DO THIS IN PRODUCTION! ONLY FOR TESTING
  struct wv_ten_moment *ten_moment = container_of(eqn, struct wv_ten_moment, eqn);

  GKYL_CU_CHECK(ten_moment->k0 == 1.0, nfail);

  double vl[10] = {1.0, 0.1, 0.2, 0.3, 0.5, 0.0, 0.0, 1.0, 0.0, 1.5};
  double vr[10] = {0.1, 1.0, 2.0, 3.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.3};

  double ql[10], qr[10];
  double ql_local[10], qr_local[10];

  ql[0] = vl[0];
  ql[1] = vl[0] * vl[1];
  ql[2] = vl[0] * vl[2];
  ql[3] = vl[0] * vl[3];
  ql[4] = vl[4] + vl[0] * vl[1] * vl[1];
  ql[5] = vl[5] + vl[0] * vl[1] * vl[2];
  ql[6] = vl[6] + vl[0] * vl[1] * vl[3];
  ql[7] = vl[7] + vl[0] * vl[2] * vl[2];
  ql[8] = vl[8] + vl[0] * vl[2] * vl[3];
  ql[9] = vl[9] + vl[0] * vl[3] * vl[3];

  qr[0] = vr[0];
  qr[1] = vr[0] * vr[1];
  qr[2] = vr[0] * vr[2];
  qr[3] = vr[0] * vr[3];
  qr[4] = vr[4] + vr[0] * vr[1] * vr[1];
  qr[5] = vr[5] + vr[0] * vr[1] * vr[2];
  qr[6] = vr[6] + vr[0] * vr[1] * vr[3];
  qr[7] = vr[7] + vr[0] * vr[2] * vr[2];
  qr[8] = vr[8] + vr[0] * vr[2] * vr[3];
  qr[9] = vr[9] + vr[0] * vr[3] * vr[3];

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 1.0, 0.0}};

  for (int d = 0; d < 3; ++d) {
    double speeds[5], waves[5 * 10], waves_local[5 * 10];
    // rotate to local tangent-normal frame
    eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], ql, ql_local);
    eqn->rotate_to_local_func(eqn, tau1[d], tau2[d], norm[d], qr, qr_local);

    double delta[10];
    for (int i = 0; i < 10; ++i) {
      delta[i] = qr_local[i] - ql_local[i];
    }

    eqn->waves_func(
      eqn, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local, qr_local, 1.0, 1.0, waves_local, speeds
    );

    // rotate waves back to global frame
    for (int mw = 0; mw < 5; ++mw) {
      eqn->rotate_to_global_func(
        eqn, tau1[d], tau2[d], norm[d], &waves_local[mw * 10], &waves[mw * 10]
      );
    }

    double apdq[10], amdq[10];
    eqn->qfluct_func(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, speeds, amdq, apdq);

    // check if sum of left/right going fluctuations sum to jump in flux
    double fl_local[10], fr_local[10];
    gkyl_ten_moment_flux(ql_local, fl_local);
    gkyl_ten_moment_flux(qr_local, fr_local);

    double fl[10], fr[10];
    eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], fl_local, fl);
    eqn->rotate_to_global_func(eqn, tau1[d], tau2[d], norm[d], fr_local, fr);

    for (int i = 0; i < 10; ++i) {
      GKYL_CU_CHECK(fabs((fr[i] - fl[i]) - (amdq[i] + apdq[i])) < 1e-14, nfail);
    }
  }
}

int
cu_wv_ten_moment_test(const struct gkyl_wv_eqn *eqn)
{
  int *nfail_dev = (int *)gkyl_cu_malloc(sizeof(int));
  ker_cu_wv_ten_moment_test<<<1, 1>>>(eqn, nfail_dev);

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
ker_cu_wv_ten_moment_fused_test(const struct gkyl_wv_eqn *eqn, int *nfail)
{
  enum { MEQN = 10, MWAVES = 5 };
  *nfail = 0;

  // Density, velocity and pressure tensor of the two states.
  double v[2][MEQN] = {
    {1.0, 0.1, 0.2, 0.3, 0.5, 0.05, -0.02, 1.0, 0.03, 1.5},
    {0.1, 1.0, 2.0, 3.0, 0.1, 0.01, 0.02, 0.2, -0.01, 0.3}
  };
  double q[2][MEQN];
  for (int k = 0; k < 2; ++k) {
    q[k][0] = v[k][0];
    q[k][1] = v[k][0] * v[k][1];
    q[k][2] = v[k][0] * v[k][2];
    q[k][3] = v[k][0] * v[k][3];
    q[k][4] = v[k][4] + v[k][0] * v[k][1] * v[k][1];
    q[k][5] = v[k][5] + v[k][0] * v[k][1] * v[k][2];
    q[k][6] = v[k][6] + v[k][0] * v[k][1] * v[k][3];
    q[k][7] = v[k][7] + v[k][0] * v[k][2] * v[k][2];
    q[k][8] = v[k][8] + v[k][0] * v[k][2] * v[k][3];
    q[k][9] = v[k][9] + v[k][0] * v[k][3] * v[k][3];
  }
  const double *ql = q[0], *qr = q[1];

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}};
  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 1.0, 0.0}};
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
cu_wv_ten_moment_fused_test(const struct gkyl_wv_eqn *eqn)
{
  int *nfail_dev = (int *)gkyl_cu_malloc(sizeof(int));
  ker_cu_wv_ten_moment_fused_test<<<1, 1>>>(eqn, nfail_dev);

  int nfail;
  gkyl_cu_memcpy(&nfail, nfail_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  gkyl_cu_free(nfail_dev);

  return nfail;
}
