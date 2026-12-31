#include <acutest.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_iso_euler_priv.h>

#include "ctest_wv_char_speeds.h"

void
calcq(const double pv[4], double q[4])
{
  double rho = pv[0], u = pv[1], v = pv[2], w = pv[3];
  q[0] = rho;
  q[1] = rho * u;
  q[2] = rho * v;
  q[3] = rho * w;
}

void
test_iso_euler_basic_ho()
{
  double vt = 1.0;
  struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_new(vt, false);

  TEST_CHECK(iso_euler->num_equations == 4);
  TEST_CHECK(iso_euler->num_waves == 3);

  double rho = 1.0, u = 0.1, v = 0.2, w = 0.3;
  double q[4], q_local[4], pv[4] = {rho, u, v, w};
  calcq(pv, q);

  double fluxes[3][4] = {
    {rho * u, rho * (u * u + vt * vt), rho * u * v, rho * u * w},
    {rho * v, rho * u * v, rho * (v * v + vt * vt), rho * v * w},
    {rho * w, rho * u * w, rho * v * w, rho * (w * w + vt * vt)}
  };

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  double flux[4], flux_local[4];
  for (int d = 1; d < 2; ++d) {
    iso_euler->rotate_to_local_func(iso_euler, tau1[d], tau2[d], norm[d], q, q_local);
    gkyl_iso_euler_frame_flux(vt, q_local, flux_local);
    iso_euler->rotate_to_global_func(iso_euler, tau1[d], tau2[d], norm[d], flux_local, flux);

    for (int m = 0; m < 4; ++m) {
      TEST_CHECK(gkyl_compare(flux[m], fluxes[d][m], 1e-15));
    }

    // check that the characteristic parts of a vector add up to it
    double q1[4];
    ctest_wv_char_parts_sum(iso_euler, q_local, q_local, q1);

    for (int m = 0; m < 4; ++m) {
      TEST_CHECK(gkyl_compare_double(q_local[m], q1[m], 1e-14));
    }
  }

  iso_euler->rotate_to_local_func(iso_euler, tau1[0], tau2[0], norm[0], q, q_local);
  gkyl_iso_euler_frame_flux(vt, q_local, flux_local);
  iso_euler->rotate_to_global_func(iso_euler, tau1[0], tau2[0], norm[0], flux_local, flux);

  TEST_CHECK(flux[0] == rho * u);
  TEST_CHECK(flux[1] == rho * (u * u + vt * vt));
  TEST_CHECK(flux[2] == rho * u * v);
  TEST_CHECK(flux[3] == rho * u * w);

  iso_euler->rotate_to_local_func(iso_euler, tau1[1], tau2[1], norm[1], q, q_local);
  gkyl_iso_euler_frame_flux(vt, q_local, flux_local);
  iso_euler->rotate_to_global_func(iso_euler, tau1[1], tau2[1], norm[1], flux_local, flux);

  TEST_CHECK(flux[0] == rho * v);
  TEST_CHECK(flux[1] == rho * v * u);
  TEST_CHECK(flux[2] == rho * (v * v + vt * vt));
  TEST_CHECK(flux[3] == rho * v * w);

  iso_euler->rotate_to_local_func(iso_euler, tau1[2], tau2[2], norm[2], q, q_local);
  gkyl_iso_euler_frame_flux(vt, q_local, flux_local);
  iso_euler->rotate_to_global_func(iso_euler, tau1[2], tau2[2], norm[2], flux_local, flux);

  TEST_CHECK(flux[0] == rho * w);
  TEST_CHECK(flux[1] == rho * w * u);
  TEST_CHECK(flux[2] == rho * w * v);
  TEST_CHECK(flux[3] == rho * (w * w + vt * vt));

  gkyl_wv_eqn_release(iso_euler);
}

void
test_iso_euler_waves_ho()
{
  double vt = 1.0;
  struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_new(vt, false);

  double vl[4] = {1.0, 0.1, 0.2, 0.3};
  double vr[4] = {0.1, 1.0, 2.0, 3.0};

  double ql[4], qr[4];
  double ql_local[4], qr_local[4];
  calcq(vl, ql);
  calcq(vr, qr);

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  for (int d = 0; d < 3; ++d) {
    double speeds[3], waves[3 * 4], waves_local[3 * 4];
    // rotate to local tangent-normal frame
    gkyl_wv_eqn_rotate_to_local(iso_euler, tau1[d], tau2[d], norm[d], ql, ql_local);
    gkyl_wv_eqn_rotate_to_local(iso_euler, tau1[d], tau2[d], norm[d], qr, qr_local);

    double delta[4];
    for (int i = 0; i < 4; ++i) {
      delta[i] = qr_local[i] - ql_local[i];
    }

    gkyl_wv_eqn_waves(
      iso_euler, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local, qr_local,
      1.0, 1.0, waves_local, speeds
    );

    // rotate waves back to global frame
    for (int mw = 0; mw < 3; ++mw) {
      gkyl_wv_eqn_rotate_to_global(
        iso_euler, tau1[d], tau2[d], norm[d], &waves_local[mw * 4], &waves[mw * 4]
      );
    }

    double apdq[4], amdq[4];
    gkyl_wv_eqn_qfluct(
      iso_euler, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves,
      speeds, amdq, apdq
    );

    // check if sum of left/right going fluctuations sum to jump in flux
    double fl_local[4], fr_local[4];
    gkyl_iso_euler_frame_flux(vt, ql_local, fl_local);
    gkyl_iso_euler_frame_flux(vt, qr_local, fr_local);

    double fl[4], fr[4];
    gkyl_wv_eqn_rotate_to_global(iso_euler, tau1[d], tau2[d], norm[d], fl_local, fl);
    gkyl_wv_eqn_rotate_to_global(iso_euler, tau1[d], tau2[d], norm[d], fr_local, fr);

    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(gkyl_compare(fr[i] - fl[i], amdq[i] + apdq[i], 1e-14));
    }
  }

  gkyl_wv_eqn_release(iso_euler);
}

void
test_iso_euler_waves_2_ho()
{
  double vt = 10.0;
  struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_new(vt, false);

  double vl[4] = {1.0, 0.1, 0.2, 0.3};
  double vr[4] = {0.01, 1.0, 2.0, 3.0};

  double ql[4], qr[4];
  double ql_local[4], qr_local[4];
  calcq(vl, ql);
  calcq(vr, qr);

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  for (int d = 0; d < 3; ++d) {
    double speeds[3], waves[3 * 4], waves_local[3 * 4];
    // rotate to local tangent-normal frame
    gkyl_wv_eqn_rotate_to_local(iso_euler, tau1[d], tau2[d], norm[d], ql, ql_local);
    gkyl_wv_eqn_rotate_to_local(iso_euler, tau1[d], tau2[d], norm[d], qr, qr_local);

    double delta[4];
    for (int i = 0; i < 4; ++i) {
      delta[i] = qr_local[i] - ql_local[i];
    }

    gkyl_wv_eqn_waves(
      iso_euler, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local, qr_local,
      1.0, 1.0, waves_local, speeds
    );

    // rotate waves back to global frame
    for (int mw = 0; mw < 3; ++mw) {
      gkyl_wv_eqn_rotate_to_global(
        iso_euler, tau1[d], tau2[d], norm[d], &waves_local[mw * 4], &waves[mw * 4]
      );
    }

    double apdq[4], amdq[4];
    gkyl_wv_eqn_qfluct(
      iso_euler, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves,
      speeds, amdq, apdq
    );

    // check if sum of left/right going fluctuations sum to jump in flux
    double fl_local[4], fr_local[4];
    gkyl_iso_euler_frame_flux(vt, ql_local, fl_local);
    gkyl_iso_euler_frame_flux(vt, qr_local, fr_local);

    double fl[4], fr[4];
    gkyl_wv_eqn_rotate_to_global(iso_euler, tau1[d], tau2[d], norm[d], fl_local, fl);
    gkyl_wv_eqn_rotate_to_global(iso_euler, tau1[d], tau2[d], norm[d], fr_local, fr);

    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(gkyl_compare(fr[i] - fl[i], amdq[i] + apdq[i], 1e-14));
    }
  }

  gkyl_wv_eqn_release(iso_euler);
}

#ifdef GKYL_HAVE_CUDA
#include <stdlib.h>

#include "ctest_wv_eqn_eval.h"
#include "ctest_wv_face.h"

// The device copy of the object (every solver) gives the wave functions of the host object on the
// faces of a cell with a rotated frame.
void
test_iso_euler_dev()
{
  srand(7);
  // An orthonormal triple for each face.
  double c = cos(0.7), s = sin(0.7);
  struct gkyl_wave_cell_geom cg = {
    .kappa = 1.0,
    .lenr = {1.0, 1.0, 1.0},
    .norm = {{c, s, 0.0}, {0.0, c, s}, {s, 0.0, c}},
    .tau1 = {{-s, c, 0.0}, {0.0, -s, c}, {c, 0.0, -s}},
    .tau2 = {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
  };
  enum gkyl_wv_iso_euler_rp rps[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  enum { NPAIRS = 20 };
  for (int r = 0; r < 2; ++r) {
    struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
      .vt = 0.7,
      .rp_type = rps[r],
      .use_gpu = true,
    });
    TEST_CHECK(gkyl_wv_eqn_is_cu_dev(iso_euler));
    double ql[4 * NPAIRS], qr[4 * NPAIRS];
    for (int p = 0; p < NPAIRS; ++p) {
      double pvl[4], pvr[4];
      pvl[0] = 0.1 + 2.9 * rand() / (double)RAND_MAX;
      pvr[0] = 0.1 + 2.9 * rand() / (double)RAND_MAX;
      for (int i = 1; i < 4; ++i) {
        pvl[i] = -2.0 + 4.0 * rand() / (double)RAND_MAX;
        pvr[i] = -2.0 + 4.0 * rand() / (double)RAND_MAX;
      }
      calcq(pvl, ql + 4 * p);
      calcq(pvr, qr + 4 * p);
    }
    double worst = 0.0;
    for (int dir = 0; dir < 3; ++dir) {
      worst = fmax(worst, wv_eqn_eval_dev_diff(iso_euler, &cg, dir, NPAIRS, ql, qr));
    }
    TEST_CHECK(worst < 1.0e-12);
    TEST_MSG("solver %d: device difference %.3e", r, worst);
    gkyl_wv_eqn_release(iso_euler);
  }
}
#endif

// The parts of a vector in the characteristic fields of a state with their speeds are the
// eigen-decomposition of the Jacobian of the flux in the frame of a face: the parts add up to the
// vector, and the eigenvector relation of every part and the product of the Jacobian with the
// vector hold against centred differences of the flux, at random states.
static void
test_iso_euler_char_speeds(void)
{
  struct gkyl_wv_eqn *eqn = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){.vt = 1.3});
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    double rho = ctest_wv_rand_in(&seed, 0.5, 1.5);
    double q[4] = {rho, 0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * ctest_wv_rand_in(&seed, -0.4, 0.4);
    }
    double vec[4];
    for (int i = 0; i < 4; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(ctest_wv_char_parts_sum_diff(eqn, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, 1.0, 0.0, q, vec) < 1.0e-6);
    TEST_CHECK(ctest_wv_face_flux_diff(eqn, 1.7, q, vec) < 1.0e-10);
    for (int p = 0; p < 4; ++p) {
      TEST_CHECK(ctest_wv_char_parts_eig_diff(eqn, 0, 1.0, 0.0, q, vec, p) < 1.0e-6);
    }
  }
  gkyl_wv_eqn_release(eqn);
}

TEST_LIST = {
  {"iso_euler_basic_ho", test_iso_euler_basic_ho},
  {"iso_euler_waves_ho", test_iso_euler_waves_ho},
  {"iso_euler_waves_2_ho", test_iso_euler_waves_2_ho},
  {"iso_euler_char_speeds", test_iso_euler_char_speeds},
#ifdef GKYL_HAVE_CUDA
  {"iso_euler_dev", test_iso_euler_dev},
#endif
  {NULL, NULL}
};
