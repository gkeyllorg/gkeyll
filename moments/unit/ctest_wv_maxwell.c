#include <acutest.h>
#include <gkyl_maxwell_frame.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_maxwell_priv.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

// Make indexing cleaner with the dir_shuffle
#define EX 0
#define EY 1
#define EZ 2
#define BX 3
#define BY 4
#define BZ 5

void
test_maxwell_basic_ho()
{
  // speed of light in SI units so tests are non-trivial
  double c = 299792458.0;
  double c2 = c * c;
  double e_fact = 2.0;
  double b_fact = 2.5;
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(c, e_fact, b_fact, false);

  TEST_CHECK(maxwell->num_equations == 8);
  TEST_CHECK(maxwell->num_waves == 6);

  double Ex = 1.0, Ey = 0.1, Ez = 0.2;
  double Bx = 10.0, By = 10.1, Bz = 10.2;
  double phi = 0.01, psi = 0.02;
  double q[8] = {Ex, Ey, Ez, Bx, By, Bz, phi, psi};

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  double fluxes[3][8] = {
    {e_fact * c2 * q[6], c2 * q[BZ], -c2 * q[BY],

     b_fact * q[7], -q[EZ], q[EY],

     e_fact * q[EX], b_fact * c2 * q[BX]},
    {-c2 * q[BZ], e_fact * c2 * q[6], c2 * q[BX],

     q[EZ], b_fact * q[7], -q[EX],

     e_fact * q[EY], b_fact * c2 * q[BY]},
    {c2 * q[BY], -c2 * q[BX], e_fact * c2 * q[6],

     -q[EY], q[EX], b_fact * q[7],

     e_fact * q[EZ], b_fact * c2 * q[BZ]}

  };

  double q_local[8], flux_local[8], flux[8];

  for (int d = 0; d < 3; ++d) {
    maxwell->rotate_to_local_func(maxwell, tau1[d], tau2[d], norm[d], q, q_local);
    gkyl_maxwell_flux(c, e_fact, b_fact, q_local, flux_local);
    maxwell->rotate_to_global_func(maxwell, tau1[d], tau2[d], norm[d], flux_local, flux);

    for (int m = 0; m < 8; ++m) {
      TEST_CHECK(gkyl_compare(flux[m], fluxes[d][m], 1e-15));
    }

    // check the characteristic parts of a vector: each is the vector of one characteristic
    // amplitude of gkyl_maxwell_frame_char_amp, and they add up to the vector
    double parts[64], speeds[8], q1[8] = {0.0}, w_ref[8];
    maxwell->char_parts_func(maxwell, ctest_wv_geom, ctest_wv_dir, q_local, q_local, parts, speeds);
    gkyl_maxwell_frame_char_amp(c, q_local, w_ref);
    for (int p = 0; p < 8; ++p) {
      double amp[8] = {0.0}, part_ref[8];
      amp[p] = w_ref[p];
      gkyl_maxwell_frame_char_recomp(c, amp, part_ref);
      for (int m = 0; m < 8; ++m) {
        TEST_CHECK(gkyl_compare_double(part_ref[m], parts[8 * p + m], 1e-14));
        q1[m] += parts[8 * p + m];
      }
    }

    // Each amplitude mixes the two members of one pair, (B_n, psi / c), (E_n, c phi), (E_t1, c B_t2)
    // and (E_t2, c B_t1): the sum of the parts is the vector to round-off in the units of the pair.
    const int pair[8] = {6, 5, 4, 7, 2, 1, 0, 3};
    const double unit[8] = {1.0, 1.0, 1.0, 1.0, c, c, c, 1.0 / c};
    for (int m = 0; m < 8; ++m) {
      double size = fmax(fabs(unit[m] * q_local[m]), fabs(unit[pair[m]] * q_local[pair[m]]));
      TEST_CHECK(unit[m] * fabs(q_local[m] - q1[m]) <= 1e-15 * size);
    }
  }

  gkyl_wv_eqn_release(maxwell);
}

void
test_maxwell_waves_ho()
{
  // speed of light in SI units so tests are non-trivial
  double c = 299792458.0;
  double c2 = c * c;
  double e_fact = 1.0;
  double b_fact = 1.0;
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(c, e_fact, b_fact, false);

  double ql[8] = {0.0, 1.0, 0.0, 1.0, -0.75, 0.0, 0.0, 0.0};
  double qr[8] = {0.0, -1.0, 0.0, 1.0, 0.75, 0.0, 0.0, 0.0};

  double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

  double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

  for (int d = 0; d < 3; ++d) {
    double speeds[6], waves[6 * 8], waves_local[6 * 8];
    double ql_local[8], qr_local[8];

    // rotate to local tangent-normal frame
    gkyl_wv_eqn_rotate_to_local(maxwell, tau1[d], tau2[d], norm[d], ql, ql_local);
    gkyl_wv_eqn_rotate_to_local(maxwell, tau1[d], tau2[d], norm[d], qr, qr_local);

    double delta[8];
    for (int i = 0; i < 8; ++i) {
      delta[i] = qr_local[i] - ql_local[i];
    }

    gkyl_wv_eqn_waves(
      maxwell, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local, qr_local, 1.0,
      1.0, waves_local, speeds
    );

    double apdq_local[8], amdq_local[8];
    gkyl_wv_eqn_qfluct(
      maxwell, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql_local, qr_local, 1.0, 1.0,
      waves_local, speeds, amdq_local, apdq_local
    );

    // rotate waves back to global frame
    for (int mw = 0; mw < 6; ++mw) {
      gkyl_wv_eqn_rotate_to_global(
        maxwell, tau1[d], tau2[d], norm[d], &waves_local[mw * 8], &waves[mw * 8]
      );
    }

    double apdq[8], amdq[8];
    gkyl_wv_eqn_rotate_to_global(maxwell, tau1[d], tau2[d], norm[d], apdq_local, apdq);
    gkyl_wv_eqn_rotate_to_global(maxwell, tau1[d], tau2[d], norm[d], amdq_local, amdq);

    // check if sum of left/right going fluctuations sum to jump in flux
    double fl_local[8], fr_local[8];
    gkyl_maxwell_flux(c, e_fact, b_fact, ql_local, fl_local);
    gkyl_maxwell_flux(c, e_fact, b_fact, qr_local, fr_local);

    double fl[8], fr[8];
    gkyl_wv_eqn_rotate_to_global(maxwell, tau1[d], tau2[d], norm[d], fl_local, fl);
    gkyl_wv_eqn_rotate_to_global(maxwell, tau1[d], tau2[d], norm[d], fr_local, fr);

    for (int i = 0; i < 8; ++i) {
      //printf("%d: %g %g (%g)\n", i, fr[i]-fl[i], amdq[i]+apdq[i], (fr[i]-fl[i])-(amdq[i]+apdq[i]));
      TEST_CHECK(gkyl_compare(fr[i] - fl[i], amdq[i] + apdq[i], 1e-14));
    }
  }

  gkyl_wv_eqn_release(maxwell);
}

void
test_maxwell_absorb_bc_ho()
{
  double c = 299792458.0;
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(c, 2.0, 2.5, false);

  double skin[8] = {1.0, 0.1, 0.2, 1.0e-8, 2.0e-8, -3.0e-8, 0.01, 0.02};
  double ghost[8];

  // Characteristics in local coordinates, s = +1 travelling toward +x, s = -1 toward -x:
  // E_y + s c B_z, E_z - s c B_y, E_x + s c phi, psi + s c B_x.
  for (int edge = 0; edge < 2; ++edge) {
    double s = edge == 0 ? -1.0 : 1.0; // Outward direction.
    if (edge == 0) {
      gkyl_wv_maxwell_absorb_lower_bc(maxwell, ctest_wv_geom, ctest_wv_dir, 0.0, 8, skin, ghost, 0);
    } else {
      gkyl_wv_maxwell_absorb_upper_bc(maxwell, ctest_wv_geom, ctest_wv_dir, 0.0, 8, skin, ghost, 0);
    }

    // Outgoing characteristics are those of the skin cell, incoming ones vanish.
    double out_skin[4] = {
      skin[1] + s * c * skin[5], skin[2] - s * c * skin[4], skin[0] + s * c * skin[6],
      skin[7] + s * c * skin[3]
    };
    double out_ghost[4] = {
      ghost[1] + s * c * ghost[5], ghost[2] - s * c * ghost[4], ghost[0] + s * c * ghost[6],
      ghost[7] + s * c * ghost[3]
    };
    double in_ghost[4] = {
      ghost[1] - s * c * ghost[5], ghost[2] + s * c * ghost[4], ghost[0] - s * c * ghost[6],
      ghost[7] - s * c * ghost[3]
    };
    for (int k = 0; k < 4; ++k) {
      TEST_CHECK(gkyl_compare(out_ghost[k], out_skin[k], 1e-15 * (fabs(out_skin[k]) + 1.0)));
      TEST_CHECK(fabs(in_ghost[k]) < 1e-15 * (fabs(out_skin[k]) + 1.0));
    }

    // A skin cell that holds only outgoing waves is its own ghost (no reflection).
    double wave[8] = {0.3, 0.5, -0.7, 0.4 * s / c, 0.7 * s / c, 0.5 * s / c, 0.3 * s / c, 0.4};
    double wave_ghost[8];
    if (edge == 0) {
      gkyl_wv_maxwell_absorb_lower_bc(
        maxwell, ctest_wv_geom, ctest_wv_dir, 0.0, 8, wave, wave_ghost, 0
      );
    } else {
      gkyl_wv_maxwell_absorb_upper_bc(
        maxwell, ctest_wv_geom, ctest_wv_dir, 0.0, 8, wave, wave_ghost, 0
      );
    }
    for (int k = 0; k < 8; ++k) {
      TEST_CHECK(gkyl_compare(wave_ghost[k], wave[k], 1e-15 * fabs(wave[k])));
      TEST_MSG("edge %d component %d: %g vs %g", edge, k, wave_ghost[k], wave[k]);
    }
  }

  gkyl_wv_eqn_release(maxwell);
}

#ifdef GKYL_HAVE_CUDA

int cu_wv_maxwell_test(const struct gkyl_wv_eqn *eqn);

void
test_wv_maxwell_dev()
{
  double c = 299792458.0;
  double c2 = c * c;
  double e_fact = 2.0;
  double b_fact = 2.5;
  struct gkyl_wv_eqn *eqn = gkyl_wv_maxwell_new(c, e_fact, b_fact, true);

  // call CUDA test
  int nfail = cu_wv_maxwell_test(eqn->on_dev);

  TEST_CHECK(nfail == 0);

  gkyl_wv_eqn_release(eqn);
}

#endif

// The parts of a vector in the characteristic fields of a state with their speeds are the
// eigen-decomposition of the Jacobian of the flux in the frame of a face: the parts add up to the
// vector, and the eigenvector relation of every part and the product of the Jacobian with the
// vector hold against centred differences of the flux, at random states.
static void
test_maxwell_char_speeds(void)
{
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_maxwell_inew(&(struct gkyl_wv_maxwell_inp){.c = 2.0, .e_fact = 1.5, .b_fact = 0.7});
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    double q[8];
    for (int i = 0; i < 8; ++i) {
      q[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    double vec[8];
    for (int i = 0; i < 8; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(ctest_wv_char_parts_sum_diff(eqn, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, 1.0, 0.0, q, vec) < 1.0e-6);
    TEST_CHECK(ctest_wv_face_flux_diff(eqn, 1.7, q, vec) < 1.0e-10);
    for (int p = 0; p < 8; ++p) {
      TEST_CHECK(ctest_wv_char_parts_eig_diff(eqn, 0, 1.0, 0.0, q, vec, p) < 1.0e-6);
    }
  }
  gkyl_wv_eqn_release(eqn);
}

TEST_LIST = {
  {"maxwell_basic_ho", test_maxwell_basic_ho},
  {"maxwell_waves_ho", test_maxwell_waves_ho},
  {"maxwell_absorb_bc_ho", test_maxwell_absorb_bc_ho},
  {"maxwell_char_speeds", test_maxwell_char_speeds},
#ifdef GKYL_HAVE_CUDA
  {"wv_maxwell_dev", test_wv_maxwell_dev},
#endif
  {NULL, NULL}
};
