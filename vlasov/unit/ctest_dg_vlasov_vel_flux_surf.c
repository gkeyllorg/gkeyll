// Tests for the velocity-space surface flux kernels selected by dg_vlasov_vel_flux_surf.
//
#include <acutest.h>

#include <math.h>

#include <gkyl_basis.h>
#include <gkyl_flux_vlasov_kernels.h>

typedef double (*lax_flux_t)(
  const double *dxv, const double *jacob_vel_surf_l, const double *jacob_vel_surf_r,
  const double *alpha_quad, const double *f_l, const double *f_r, double *GKYL_RESTRICT flux
);

// Serendipity hybrid Lax flux on a C^0 velocity map. The map's Jacobian is
// constant per cell and direction; jacob_vel_surf stores it p_vel+2 = 4 times
// per velocity direction. With a constant positive alpha the flux through a
// face normal to v_dir must be the unit-Jacobian flux times the product of the
// transverse Jacobians, and the CFL frequency must scale as 1/min(J_l, J_r)
// of the normal direction.
static void
check_ser_hybrid_lax_c0(int cdim, int vdim, int dir, lax_flux_t ker)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
  int pdim = cdim + vdim, nb = basis.num_basis;

  double dxv[6];
  for (int d = 0; d < pdim; ++d) {
    dxv[d] = 0.5 + 0.1 * d;
  }

  double f_l[160], f_r[160];
  for (int k = 0; k < nb; ++k) {
    f_l[k] = sin(1.0 + k);
    f_r[k] = cos(2.0 + 0.5 * k);
  }

  // Constant alpha on every surface node (more entries than any kernel reads).
  double alpha_quad[512];
  for (int q = 0; q < 512; ++q) {
    alpha_quad[q] = 0.7;
  }

  // Left and right cells share the transverse velocity cells, so only the
  // normal Jacobian differs between them.
  const double jac[3] = {1.3, 0.6, 2.1};
  double jvs_one[12], jvs_l[12], jvs_r[12];
  double trans = 1.0;
  for (int d = 0; d < vdim; ++d) {
    for (int q = 0; q < 4; ++q) {
      jvs_one[4 * d + q] = 1.0;
      jvs_r[4 * d + q] = jac[d];
      jvs_l[4 * d + q] = d == dir ? 0.8 * jac[d] : jac[d];
    }
    if (d != dir) {
      trans *= jac[d];
    }
  }

  // Surface-flux buffer of every velocity direction (each kernel writes the
  // block of its own direction); larger than any layout, zero elsewhere.
  double flux_one[512] = {0.0}, flux_map[512] = {0.0};
  double cfl_one = ker(dxv, jvs_one, jvs_one, alpha_quad, f_l, f_r, flux_one);
  double cfl_map = ker(dxv, jvs_l, jvs_r, alpha_quad, f_l, f_r, flux_map);

  double fmax = 0.0, err = 0.0;
  for (int k = 0; k < 512; ++k) {
    fmax = fmax > fabs(flux_one[k]) ? fmax : fabs(flux_one[k]);
  }
  for (int k = 0; k < 512; ++k) {
    double e = fabs(flux_map[k] - trans * flux_one[k]);
    err = err > e ? err : e;
  }
  TEST_CHECK(fmax > 0.0);
  TEST_CHECK(err <= 1.0e-14 * fmax);
  TEST_MSG("%dx%dv dir %d: flux error %g (max flux %g)", cdim, vdim, dir, err, fmax);

  double jmin = fmin(jvs_l[4 * dir], jvs_r[4 * dir]);
  TEST_CHECK(fabs(cfl_map * jmin - cfl_one) <= 1.0e-14 * cfl_one);
  TEST_MSG("%dx%dv dir %d: cfl %g, expected %g", cdim, vdim, dir, cfl_map, cfl_one / jmin);
}

struct lax_case {
  int cdim, vdim, dir;
  lax_flux_t lo, ho;
};

void
test_ser_hybrid_lax_c0_jacobian(void)
{
  const struct lax_case cases[] = {
    {1, 1, 0, lax_flux_nodal_vx_1x1v_ser_p1, ho_lax_flux_nodal_vx_1x1v_ser_p1},
    {1, 2, 0, lax_flux_nodal_vx_1x2v_ser_p1, ho_lax_flux_nodal_vx_1x2v_ser_p1},
    {1, 2, 1, lax_flux_nodal_vy_1x2v_ser_p1, ho_lax_flux_nodal_vy_1x2v_ser_p1},
    {1, 3, 0, lax_flux_nodal_vx_1x3v_ser_p1, ho_lax_flux_nodal_vx_1x3v_ser_p1},
    {1, 3, 1, lax_flux_nodal_vy_1x3v_ser_p1, ho_lax_flux_nodal_vy_1x3v_ser_p1},
    {1, 3, 2, lax_flux_nodal_vz_1x3v_ser_p1, ho_lax_flux_nodal_vz_1x3v_ser_p1},
    {2, 1, 0, lax_flux_nodal_vx_2x1v_ser_p1, ho_lax_flux_nodal_vx_2x1v_ser_p1},
    {2, 2, 0, lax_flux_nodal_vx_2x2v_ser_p1, ho_lax_flux_nodal_vx_2x2v_ser_p1},
    {2, 2, 1, lax_flux_nodal_vy_2x2v_ser_p1, ho_lax_flux_nodal_vy_2x2v_ser_p1},
    {2, 3, 0, lax_flux_nodal_vx_2x3v_ser_p1, ho_lax_flux_nodal_vx_2x3v_ser_p1},
    {2, 3, 1, lax_flux_nodal_vy_2x3v_ser_p1, ho_lax_flux_nodal_vy_2x3v_ser_p1},
    {2, 3, 2, lax_flux_nodal_vz_2x3v_ser_p1, ho_lax_flux_nodal_vz_2x3v_ser_p1},
    {3, 3, 0, lax_flux_nodal_vx_3x3v_ser_p1, ho_lax_flux_nodal_vx_3x3v_ser_p1},
    {3, 3, 1, lax_flux_nodal_vy_3x3v_ser_p1, ho_lax_flux_nodal_vy_3x3v_ser_p1},
    {3, 3, 2, lax_flux_nodal_vz_3x3v_ser_p1, ho_lax_flux_nodal_vz_3x3v_ser_p1}
  };
  for (int c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    check_ser_hybrid_lax_c0(cases[c].cdim, cases[c].vdim, cases[c].dir, cases[c].lo);
    check_ser_hybrid_lax_c0(cases[c].cdim, cases[c].vdim, cases[c].dir, cases[c].ho);
  }
}

TEST_LIST = {{"ser_hybrid_lax_c0_jacobian", test_ser_hybrid_lax_c0_jacobian}, {NULL, NULL}};
