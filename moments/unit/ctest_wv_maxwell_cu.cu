/* -*- c -*- */

#include <stdio.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_util.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_maxwell_priv.h>
int cu_wv_maxwell_test(const struct gkyl_wv_eqn *eqn);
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

    // check that the characteristic parts of a vector add up to it
    double parts[64], speeds[8], q1[8] = {0.0};
    eqn->char_parts_func(eqn, 0, 0, q_local, q_local, parts, speeds);
    for (int p = 0; p < 8; ++p) {
      for (int m = 0; m < 8; ++m) {
        q1[m] += parts[8 * p + m];
      }
    }

    // Each part mixes the two members of one pair, (B_n, psi / c), (E_n, c phi), (E_t1, c B_t2)
    // and (E_t2, c B_t1): the sum of the parts is the vector to round-off in the units of the pair.
    const int pair[8] = {6, 5, 4, 7, 2, 1, 0, 3};
    const double unit[8] = {1.0, 1.0, 1.0, 1.0, c, c, c, 1.0 / c};
    for (int m = 0; m < 8; ++m) {
      double size = fmax(fabs(unit[m] * q_local[m]), fabs(unit[pair[m]] * q_local[pair[m]]));
      GKYL_CU_CHECK(unit[m] * fabs(q_local[m] - q1[m]) <= 1e-15 * size, nfail);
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
