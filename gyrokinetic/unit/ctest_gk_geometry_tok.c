#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_basis.h>
#include <gkyl_calc_bmag.h>
#include <gkyl_calc_derived_geo.h>
#include <gkyl_calc_metric_priv.h>
#include <gkyl_dg_basis_ops.h>
#include <gkyl_efit.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_tok_geo_priv.h>
#include <gkyl_tok_geo_optional_priv.h>
#include <gkyl_util.h>

void
write_geometry(
  gk_geometry *up, struct gkyl_rect_grid grid, struct gkyl_range local, const char *name
)
{
  const char *fmt = "%s-%s.gkyl";
  int sz = gkyl_calc_strlen(fmt, name, "bmag_inv_corn"); // longest suffix written below
  char fileNm[sz + 1]; // ensure no buffer overflow

  sprintf(fileNm, fmt, name, "mapc2p");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_corn.mc2p, fileNm);
  sprintf(fileNm, fmt, name, "mapc2nu");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_corn.mc2nu_pos, fileNm);
  sprintf(fileNm, fmt, name, "bmag_corn");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_corn.bmag, fileNm);
  sprintf(fileNm, fmt, name, "bmag_inv_corn");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_corn.bmag_inv, fileNm);
  sprintf(fileNm, fmt, name, "bmag");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.bmag, fileNm);
  sprintf(fileNm, fmt, name, "g_ij");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.g_ij, fileNm);
  sprintf(fileNm, fmt, name, "dxdz");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.dxdz, fileNm);
  sprintf(fileNm, fmt, name, "dzdx");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.dzdx, fileNm);
  sprintf(fileNm, fmt, name, "normals");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.normals, fileNm);
  sprintf(fileNm, fmt, name, "jacobgeo");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.jacobgeo, fileNm);
  sprintf(fileNm, fmt, name, "jacobgeo_inv");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.jacobgeo_inv, fileNm);
  sprintf(fileNm, fmt, name, "gij");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.gij, fileNm);
  sprintf(fileNm, fmt, name, "b_i");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.b_i, fileNm);
  sprintf(fileNm, fmt, name, "bcart");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.bcart, fileNm);
  sprintf(fileNm, fmt, name, "cmag");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.cmag, fileNm);
  sprintf(fileNm, fmt, name, "jacobtot");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.jacobtot, fileNm);
  sprintf(fileNm, fmt, name, "jacobtot_inv");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.jacobtot_inv, fileNm);
  sprintf(fileNm, fmt, name, "gxxj");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.gxxj, fileNm);
  sprintf(fileNm, fmt, name, "gxyj");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.gxyj, fileNm);
  sprintf(fileNm, fmt, name, "gyyj");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.gyyj, fileNm);
  sprintf(fileNm, fmt, name, "gxzj");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.gxzj, fileNm);
  sprintf(fileNm, fmt, name, "eps2");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.eps2, fileNm);
  sprintf(fileNm, fmt, name, "qprofile");
  gkyl_grid_sub_array_write(&grid, &local, 0, up->geo_int.qprofile, fileNm);

  // Create Nodal Range and Grid and Write Nodal Coordinates
  struct gkyl_range nrange;
  gkyl_gk_geometry_init_nodal_range(&nrange, &local, up->basis.poly_order);
  struct gkyl_array *mc2p_nodal = gkyl_array_new(GKYL_DOUBLE, 3, nrange.volume);
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&up->basis, &grid, false);
  gkyl_nodal_ops_m2n(
    n2m, &up->basis, &grid, &nrange, &local, 3, mc2p_nodal, up->geo_corn.mc2p, false
  );
  gkyl_nodal_ops_release(n2m);
  struct gkyl_rect_grid ngrid;
  gkyl_gk_geometry_init_nodal_grid(&ngrid, &grid, &nrange);
  sprintf(fileNm, fmt, name, "nodes");
  gkyl_grid_sub_array_write(&ngrid, &nrange, 0, mc2p_nodal, fileNm);
  gkyl_array_release(mc2p_nodal);
}

void
test_tok_elliptical_ho()
{
  clock_t start, end;
  double cpu_time_used;
  start = clock();

  struct gkyl_efit_inp efit_inp = {
    // psiRZ and related inputs
    .filepath = "gyrokinetic/data/eqdsk/elliptical.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };

  double psisep = -4.0;
  double clower[] = {-5.0, -0.01, -M_PI + 1e-14};
  double cupper[] = {psisep, 0.01, M_PI - 1e-14};

  int ccells[] = {2, 1, 2};

  struct gkyl_rect_grid cgrid;
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  struct gkyl_range clocal, clocal_ext;
  int cnghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(&cgrid, cnghost, &clocal_ext, &clocal);
  int cpoly_order = 1;
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 3, cpoly_order);
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  struct gkyl_tok_geo_grid_inp ginp = {
    // elliptical.geqdsk and straight_cylinder.geqdsk are analytic equilibria
    // with no vessel outline in the file, so the absence is declared here.
    // Without this the block is rejected: silence never disables the wall.
    .rmin = 0.0,   .rmax = 5.0,   .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT,
    .rclose = 6.0, .rright = 6.0, .rleft = 0.0,
    .zmin = -3.0,  .zmax = 3.0,
  };

  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = efit_inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = cgrid,
    .local = clocal,
    .local_ext = clocal_ext,
    .global = clocal,
    .global_ext = clocal_ext,
    .basis = cbasis,
    .geo_grid = cgrid,
    .geo_local = clocal,
    .geo_local_ext = clocal_ext,
    .geo_global = clocal,
    .geo_global_ext = clocal_ext,
    .geo_basis = cbasis,
  };

  struct gk_geometry *up = gkyl_gk_geometry_tok_new(&geometry_inp);
  gkyl_gk_geometry_release(up);
  gkyl_position_map_release(pmap);

  end = clock();
  cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Functions for test_3x_straight_cylinder
void
mapc2p(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double psi = xn[0], alpha = xn[1], theta = xn[2];
  fout[0] = sqrt(psi * 4); // Function fed is psi = 0.5/2 * R^2 from the efit file
  fout[1] =
    theta * 1.0 /
    M_PI; // Note that this does not have pi-1e-2 in it because the coordinate zeta is always defined -pi to pi
  fout[2] = alpha; // There is a minus due to conventions
}

void
exact_gij(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double r = xn[0], theta = xn[1], phi = xn[2];
  double psi = r * r / 4;
  fout[0] = 1 / psi; // g_11
  fout[1] = 0.0; // g_12
  fout[2] = 0.0; // g_13
  fout[3] = r * r; // g_22
  fout[4] = 0.0; // g_23
  fout[5] = 1 / (M_PI * M_PI); // g_33
}

void
exact_g_contra_ij(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double r = xn[0], theta = xn[1], phi = xn[2];
  double psi = r * r / 4;
  fout[0] = r * r / 4; // g_11
  fout[1] = 0.0; // g_12
  fout[2] = 0.0; // g_13
  fout[3] = 1 / psi / 4; // g_22
  fout[4] = 0.0; // g_23
  fout[5] = (M_PI * M_PI); // g_33
}

void
exact_dual_magnitude(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double r = xn[0], theta = xn[1], phi = xn[2];
  double psi = r * r / 4;
  fout[0] = r / 2;
  fout[1] = 1 / (2 * sqrt(psi));
  fout[2] = M_PI;
}

void
exact_normals(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double psi = xn[0], alpha = xn[1], theta = xn[2];
  // Remember cylindrical angle = - alpha
  fout[0] = cos(alpha);
  fout[1] = sin(alpha);
  fout[2] = 0.0;
  fout[3] = -sin(alpha);
  fout[4] = cos(alpha);
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
  fout[8] = 1.0;
}

void
bmag_func(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.5;
}

void
test_tok_3x_p1_straight_cylinder_ho()
{
  // Very similar to the unit test in ctest_gk_geometry.c
  // The geometry is created to extend from Z = -1 to 1, R = (0.001, 1) in units meters
  // Magnetic field = 0.5 uniform everywhere
  // Psi = 0.5/2 * R^2
  // Check write_efit_straight_cylinder.py for how the efit file is written
  // There are some important differences between how the numerical geometry is calculated compared to mapc2p geometries

  struct gkyl_basis basis;
  int poly_order = 1;
  int cdim = 3;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);

  double psiMax = 0.2;
  double psiMin = 0.1;

  double lower[3] = {psiMin, -1.0, -M_PI + 1e-14};
  double upper[3] = {psiMax, 1.0, M_PI - 1e-14};
  int cells[3] = {8, 2, 8};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_range ext_range, range;
  int nghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  struct gkyl_efit_inp inp = {
    // psiRZ and related inputs
    .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_tok_geo_grid_inp ginp = {
    // elliptical.geqdsk and straight_cylinder.geqdsk are analytic equilibria
    // with no vessel outline in the file, so the absence is declared here.
    // Without this the block is rejected: silence never disables the wall.
    .rclose = 0.5, .zmin = -1., .zmax = 1., .rleft = 0.001, .rmax = 1.0, .rright = 1.0,
  };
  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = grid,
    .local = range,
    .local_ext = ext_range,
    .global = range,
    .global_ext = ext_range,
    .basis = basis,
    .geo_grid = grid,
    .geo_local = range,
    .geo_local_ext = ext_range,
    .geo_global = range,
    .geo_global_ext = ext_range,
    .geo_basis = basis,
  };

  struct gk_geometry *gk_geom = gkyl_gk_geometry_tok_new(&geometry_input);

  //write_geometry(gk_geom, grid, range, "straight_cylinder");

  // Define nodal operations
  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  int cidx[3];
  int nodes[] = {1, 1, 1};
  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = grid.cells[d] + 1;
  }
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);

  int nodes_quad_interior[] = {1, 1, 1};
  int num_quad_points = poly_order + 1;
  for (int d = 0; d < grid.ndim; ++d) {
    nodes_quad_interior[d] = grid.cells[d] * num_quad_points;
  }
  struct gkyl_range nrange_quad_interior;
  gkyl_range_init_from_shape(&nrange_quad_interior, grid.ndim, nodes_quad_interior);

  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, false);

  // Check that |bhat|=1 at nodes
  struct gkyl_array *bhat_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 3, bhat_nodal, gk_geom->geo_int.bcart, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *bhat_n = gkyl_array_fetch(bhat_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double bhat_mag =
          sqrt(bhat_n[0] * bhat_n[0] + bhat_n[1] * bhat_n[1] + bhat_n[2] * bhat_n[2]);
        TEST_CHECK(gkyl_compare(bhat_mag, 1.0, 1e-12));
      }
    }
  }

  // Check that the duals are what they should be
  // There are errors at low psi, so we shift away from the axis by a few cells
  struct gkyl_array *dualmag_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 3, dualmag_nodal, gk_geom->geo_int.dualmag,
    true
  );
  struct gkyl_array *mapc2p_nodal_interior =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 3, mapc2p_nodal_interior,
    gk_geom->geo_int.mc2p, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *dualmag_n =
          gkyl_array_fetch(dualmag_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double xn[3] = {mapc2p_n[0], mapc2p_n[1], mapc2p_n[2]};
        double dualmag_ana[3];
        exact_dual_magnitude(0, xn, dualmag_ana, 0);
        TEST_CHECK(gkyl_compare(dualmag_n[0], dualmag_ana[0], 1e-6));
        TEST_CHECK(gkyl_compare(dualmag_n[1], dualmag_ana[1], 1e-6));
        TEST_CHECK(gkyl_compare(dualmag_n[2], dualmag_ana[2], 1e-6));
      }
    }
  }

  // Check bmag is what it should be
  struct gkyl_array *bmag_nodal = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange, &range, 1, bmag_nodal, gk_geom->geo_corn.bmag, false
  );
  struct gkyl_array *mapc2p_nodal = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange, &range, 3, mapc2p_nodal, gk_geom->geo_corn.mc2p, false
  );
  for (int ia = nrange.lower[AL_IDX]; ia <= nrange.upper[AL_IDX]; ++ia) {
    for (int ip = nrange.lower[PSI_IDX]; ip <= nrange.upper[PSI_IDX]; ++ip) {
      for (int it = nrange.lower[TH_IDX]; it <= nrange.upper[TH_IDX]; ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double psi = grid.lower[PSI_IDX] +
                     ip * (grid.upper[PSI_IDX] - grid.lower[PSI_IDX]) / grid.cells[PSI_IDX];
        double alpha =
          grid.lower[AL_IDX] + ia * (grid.upper[AL_IDX] - grid.lower[AL_IDX]) / grid.cells[AL_IDX];
        double theta =
          grid.lower[TH_IDX] + it * (grid.upper[TH_IDX] - grid.lower[TH_IDX]) / grid.cells[TH_IDX];
        double xn[3] = {psi, alpha, theta};
        double *bmag_n = gkyl_array_fetch(bmag_nodal, gkyl_range_idx(&nrange, cidx));
        double bmag_ana[1];
        bmag_func(0, xn, bmag_ana, 0);
        TEST_CHECK(gkyl_compare(bmag_n[0], bmag_ana[0], 1e-8));
      }
    }
  }

  // Check cmag = 1
  struct gkyl_array *cmag_nodal = gkyl_array_new(GKYL_DOUBLE, 1, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 1, cmag_nodal, gk_geom->geo_int.cmag, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *cmag_n = gkyl_array_fetch(cmag_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        TEST_CHECK(gkyl_compare(cmag_n[0], 1.0, 1e-6));
      }
    }
  }

  // Check g_ij
  struct gkyl_array *gij_nodal = gkyl_array_new(GKYL_DOUBLE, 6, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 6, gij_nodal, gk_geom->geo_int.g_ij, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *gij_n = gkyl_array_fetch(gij_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double r = mapc2p_n[0];
        double xn[3] = {r, 0.0, 0.0};
        double fout[6];
        exact_gij(0.0, xn, fout, 0);
        double tol;
        for (int i = 0; i < 6; ++i) {
          if (i == 4) {
            tol = 1e-3;
          } else {
            tol = 1e-6;
          }
          TEST_CHECK(gkyl_compare(gij_n[i], fout[i], tol));
        }
      }
    }
  }

  // Check g^ij
  struct gkyl_array *gij_contra_nodal = gkyl_array_new(GKYL_DOUBLE, 6, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 6, gij_contra_nodal, gk_geom->geo_int.gij,
    true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *gij_contra_n =
          gkyl_array_fetch(gij_contra_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double r = mapc2p_n[0];
        double xn[3] = {r, 0.0, 0.0};
        double fout[6];
        exact_g_contra_ij(0.0, xn, fout, 0);
        double tol;
        for (int i = 0; i < 6; ++i) {
          if (i == 4) {
            tol = 1e-2;
          } else {
            tol = 1e-6;
          }
          TEST_CHECK(gkyl_compare(gij_contra_n[i], fout[i], tol));
        }
      }
    }
  }

  // Check that Jacobgeo is what it should be. This is the Jacobian for the problem
  struct gkyl_array *jacobgeo_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 1, jacobgeo_nodal, gk_geom->geo_int.jacobgeo,
    true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *jacobgeo_n =
          gkyl_array_fetch(jacobgeo_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double jacobian_anaytic = 2 / M_PI;
        TEST_CHECK(gkyl_compare(jacobgeo_n[0], jacobian_anaytic, 1e-6));
      }
    }
  }

  // Check jacobgeo_inv
  struct gkyl_array *jacobgeo_inv_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 1, jacobgeo_inv_nodal,
    gk_geom->geo_int.jacobgeo_inv, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *jacobgeo_inv_n =
          gkyl_array_fetch(jacobgeo_inv_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double jacobian_anaytic = 2 / M_PI;
        TEST_CHECK(gkyl_compare(jacobgeo_inv_n[0], 1 / jacobian_anaytic, 1e-6));
      }
    }
  }

  // Check jacobtot
  struct gkyl_array *jacobtot_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 1, jacobtot_nodal, gk_geom->geo_int.jacobtot,
    true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *jacobtot_n =
          gkyl_array_fetch(jacobtot_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        // mapc2p_n[0] = x, mapc2p_n[1] = y, mapc2p_n[2] = z
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double jacobian_anaytic = 2 / M_PI;
        double magnetic_field = 0.5;
        double jacobtot_anaytic = jacobian_anaytic * magnetic_field;
        TEST_CHECK(gkyl_compare(jacobtot_n[0], jacobtot_anaytic, 1e-6));
      }
    }
  }

  // Check jacobtot_inv
  struct gkyl_array *jacobtot_inv_nodal =
    gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 1, jacobtot_inv_nodal,
    gk_geom->geo_int.jacobtot_inv, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *jacobtot_inv_n =
          gkyl_array_fetch(jacobtot_inv_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        // mapc2p_n[0] = x, mapc2p_n[1] = y, mapc2p_n[2] = z
        double *mapc2p_n =
          gkyl_array_fetch(mapc2p_nodal_interior, gkyl_range_idx(&nrange_quad_interior, cidx));
        double jacobian_anaytic = 2 / M_PI;
        double magnetic_field = 0.5;
        double jacobtot_anaytic = jacobian_anaytic * magnetic_field;
        TEST_CHECK(gkyl_compare(jacobtot_inv_n[0], 1 / jacobtot_anaytic, 1e-6));
      }
    }
  }

  // Check mapc2p
  for (int ia = nrange.lower[AL_IDX]; ia <= nrange.upper[AL_IDX]; ++ia) {
    for (int ip = nrange.lower[PSI_IDX]; ip <= nrange.upper[PSI_IDX]; ++ip) {
      for (int it = nrange.lower[TH_IDX] + 1; it <= nrange.upper[TH_IDX] - 1; ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double psi = grid.lower[PSI_IDX] +
                     ip * (grid.upper[PSI_IDX] - grid.lower[PSI_IDX]) / grid.cells[PSI_IDX];
        double alpha =
          grid.lower[AL_IDX] + ia * (grid.upper[AL_IDX] - grid.lower[AL_IDX]) / grid.cells[AL_IDX];
        double theta =
          grid.lower[TH_IDX] + it * (grid.upper[TH_IDX] - grid.lower[TH_IDX]) / grid.cells[TH_IDX];
        // mapc2p_n[0] = R, mapc2p_n[1] = Theta, mapc2p_n[2] = Z_cylindrical
        double *mapc2p_n = gkyl_array_fetch(mapc2p_nodal, gkyl_range_idx(&nrange, cidx));
        double xn[3] = {psi, alpha, theta};
        double fout[3];
        mapc2p(0.0, xn, fout, 0);
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(gkyl_compare(mapc2p_n[i], fout[i], 1e-6));
        }
      }
    }
  }

  // Check mc2nu_pos
  struct gkyl_array *mc2nu_pos_nodal = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange, &range, 3, mc2nu_pos_nodal, gk_geom->geo_corn.mc2nu_pos, false
  );
  for (int ia = nrange.lower[AL_IDX]; ia <= nrange.upper[AL_IDX]; ++ia) {
    for (int ip = nrange.lower[PSI_IDX]; ip <= nrange.upper[PSI_IDX]; ++ip) {
      for (int it = nrange.lower[TH_IDX]; it <= nrange.upper[TH_IDX]; ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double psi = grid.lower[PSI_IDX] +
                     ip * (grid.upper[PSI_IDX] - grid.lower[PSI_IDX]) / grid.cells[PSI_IDX];
        double alpha =
          grid.lower[AL_IDX] + ia * (grid.upper[AL_IDX] - grid.lower[AL_IDX]) / grid.cells[AL_IDX];
        double theta =
          grid.lower[TH_IDX] + it * (grid.upper[TH_IDX] - grid.lower[TH_IDX]) / grid.cells[TH_IDX];
        double xn[3] = {psi, alpha, theta};
        double *mc2nu_pos_n = gkyl_array_fetch(mc2nu_pos_nodal, gkyl_range_idx(&nrange, cidx));
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(gkyl_compare(mc2nu_pos_n[i], xn[i], 1e-8));
        }
      }
    }
  }

  // Check normals
  // Plus 3 away from axis to avoid errors
  struct gkyl_array *normals_nodal =
    gkyl_array_new(GKYL_DOUBLE, 9 * basis.num_basis, nrange_quad_interior.volume);
  gkyl_nodal_ops_m2n(
    n2m, &basis, &grid, &nrange_quad_interior, &range, 9 * basis.num_basis, normals_nodal,
    gk_geom->geo_int.normals, true
  );
  for (int ia = nrange_quad_interior.lower[AL_IDX]; ia <= nrange_quad_interior.upper[AL_IDX];
       ++ia) {
    for (int ip = nrange_quad_interior.lower[PSI_IDX]; ip <= nrange_quad_interior.upper[PSI_IDX];
         ++ip) {
      for (int it = nrange_quad_interior.lower[TH_IDX]; it <= nrange_quad_interior.upper[TH_IDX];
           ++it) {
        cidx[PSI_IDX] = ip;
        cidx[AL_IDX] = ia;
        cidx[TH_IDX] = it;
        double *normals_n =
          gkyl_array_fetch(normals_nodal, gkyl_range_idx(&nrange_quad_interior, cidx));
        double psi = gk_geometry_node_coord(
          &grid, &range, &range, &nrange_quad_interior, PSI_IDX, ip, num_quad_points, true
        );
        double alpha = gk_geometry_node_coord(
          &grid, &range, &range, &nrange_quad_interior, AL_IDX, ia, num_quad_points, true
        );
        double theta = gk_geometry_node_coord(
          &grid, &range, &range, &nrange_quad_interior, TH_IDX, it, num_quad_points, true
        );
        double xn[3] = {psi, alpha, theta};
        double fout[9];
        exact_normals(0.0, xn, fout, 0);
        double tol;
        for (int i = 0; i < 9; ++i) {
          TEST_CHECK(gkyl_compare(normals_n[i], fout[i], 1e-3));
        }
      }
    }
  }

  gkyl_array_release(bhat_nodal);
  gkyl_array_release(dualmag_nodal);
  gkyl_array_release(bmag_nodal);
  gkyl_array_release(cmag_nodal);
  gkyl_array_release(gij_nodal);
  gkyl_array_release(gij_contra_nodal);
  gkyl_array_release(jacobgeo_nodal);
  gkyl_array_release(jacobgeo_inv_nodal);
  gkyl_array_release(jacobtot_nodal);
  gkyl_array_release(jacobtot_inv_nodal);
  gkyl_array_release(mapc2p_nodal);
  gkyl_array_release(mapc2p_nodal_interior);
  gkyl_array_release(mc2nu_pos_nodal);
  gkyl_array_release(normals_nodal);
  gkyl_nodal_ops_release(n2m);
  gkyl_position_map_release(pmap);
  gkyl_gk_geometry_release(gk_geom);
}

// Compare signed q against the unwrapped toroidal advance of the complete connection.
static void
tok_check_q_phase(const struct gk_geometry *geo)
{
  const struct gkyl_range *faces = &geo->nrange_surf[2];
  int spsi = geo->geqdsk_sign_convention ? -1 : 1;
  double max_error = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &geo->local);
  while (gkyl_range_iter_next(&iter)) {
    const double *coeff =
      gkyl_array_cfetch(geo->geo_int.qprofile, gkyl_range_idx(&geo->local, iter.idx));
    for (int node = 0; node < 2; ++node) {
      int idx[] = {
        faces->lower[0] + 2 * (iter.idx[0] - geo->local.lower[0]) + node, faces->lower[1],
        faces->lower[2]
      };
      const double *lower =
        gkyl_array_cfetch(geo->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(faces, idx));
      idx[2] = faces->upper[2];
      const double *upper =
        gkyl_array_cfetch(geo->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(faces, idx));
      double eta[] = {(2 * node - 1) / sqrt(3.0), 0, 0};
      double q = geo->basis.eval_expand(eta, coeff);
      TEST_CHECK(gkyl_is_dfinite(q));
      max_error = fmax(max_error, fabs(q - spsi * (upper[2] - lower[2]) / (2 * M_PI)));
    }
  }
  TEST_CHECK(max_error < 2e-4);
  TEST_MSG("q versus full circuit error=%.9g", max_error);
}

void
test_tok_asdex_qprofile_core_ho()
{
  double clower[] = {-0.09, -0.01, -M_PI + 1e-14};
  double cupper[] = {0.14975, 0.01, M_PI - 1e-14};
  int ccells[] = {4, 1, 4};

  int cpoly_order = 1;
  int cnghost[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range clocal, clocal_ext;
  struct gkyl_basis cbasis;
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cnghost, &clocal_ext, &clocal);
  gkyl_cart_modal_serendip(&cbasis, 3, cpoly_order);

  struct gkyl_efit_inp efit_inp = {
    // psiRZ and related inputs
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp ginp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_CORE,
    .rmin = 0.0,
    .rmax = 5.0,
    .rclose = 2.5,
    .rright = 2.5,
    .rleft = 0.7,
    .zmin = -1.3,
    .zmax = 1.0,
    .zmin_left = -1.2,
    .zmin_right = -1.0,
  };
  // Initialize geometry
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = efit_inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = cgrid,
    .local = clocal,
    .local_ext = clocal_ext,
    .global = clocal,
    .global_ext = clocal_ext,
    .basis = cbasis,
    .geo_grid = cgrid,
    .geo_local = clocal,
    .geo_local_ext = clocal_ext,
    .geo_global = clocal,
    .geo_global_ext = clocal_ext,
    .geo_basis = cbasis,
  };

  struct gk_geometry *gk_geom = gkyl_gk_geometry_tok_new(&geometry_input);
  tok_check_q_phase(gk_geom);

  //  // Create Nodal Range and Grid and Write Nodal Coordinates
  //  struct gkyl_range nrange;
  //  gkyl_gk_geometry_init_nodal_range(&nrange, &clocal, cpoly_order);
  //  struct gkyl_array* mc2p_nodal = gkyl_array_new(GKYL_DOUBLE, 3, nrange.volume);
  //  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&cbasis, &cgrid, false);
  //  gkyl_nodal_ops_m2n(n2m, &cbasis, &cgrid, &nrange, &clocal, 3, mc2p_nodal, gk_geom->geo_int.mc2p, true);
  //  gkyl_nodal_ops_release(n2m);
  //  struct gkyl_rect_grid ngrid;
  //  gkyl_gk_geometry_init_nodal_grid(&ngrid, &cgrid, &nrange);
  //
  //  gkyl_grid_sub_array_write(&ngrid, &nrange, 0,  mc2p_nodal, "asdex_core_nodes.gkyl");
  //  gkyl_array_release(mc2p_nodal);

  gkyl_gk_geometry_release(gk_geom);
  gkyl_position_map_release(pmap);
}

// Main preservation fixture; wall-enforced coverage is tested separately below.

void
test_tok_asdex_qprofile_sol_ho()
{
  double clower[] = {0.16, -0.01, -M_PI + 1e-14};
  double cupper[] = {0.17501, 0.01, M_PI - 1e-14};
  int ccells[] = {4, 1, 4};

  int cpoly_order = 1;
  int cnghost[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range clocal, clocal_ext;
  struct gkyl_basis cbasis;
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cnghost, &clocal_ext, &clocal);
  gkyl_cart_modal_serendip(&cbasis, 3, cpoly_order);

  // Exclude the X-point. The full plate-to-plate trace uses the supplied endpoints.
  const double R[] = {1.5, 1.55, 1.55, 1.5}, Z[] = {-0.1, -0.1, -0.05, -0.05};
  struct gkyl_efit_inp efit_inp = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .xpt_bound_n = 4,
    .xpt_bound_R = R,
    .xpt_bound_Z = Z,
  };

  struct gkyl_tok_geo_grid_inp ginp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL,
    .rmin = 0.0,
    .rmax = 5.0,
    .rclose = 2.5,
    .rright = 2.5,
    .rleft = 0.7,
    .zmin = -1.3,
    .zmax = 1.0,
    .zmin_left = -1.2,
    .zmin_right = -1.0,
  };

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = efit_inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = cgrid,
    .local = clocal,
    .local_ext = clocal_ext,
    .global = clocal,
    .global_ext = clocal_ext,
    .basis = cbasis,
    .geo_grid = cgrid,
    .geo_local = clocal,
    .geo_local_ext = clocal_ext,
    .geo_global = clocal,
    .geo_global_ext = clocal_ext,
    .geo_basis = cbasis,
  };

  struct gk_geometry *gk_geom = gkyl_gk_geometry_tok_new(&geometry_inp);
  write_geometry(gk_geom, cgrid, clocal, "asdex_sol");
  // q is the signed toroidal advance over the complete plate-to-plate path.
  tok_check_q_phase(gk_geom);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_position_map_release(pmap);
}

// A wall-contained ASDEX LSN_SOL block, so ASDEX SOL coverage is a POSITIVE test
// rather than only a rejection. Every number here was derived by sweeping the
// declaration against the actual EQDSK outline, not chosen by hand:
//
//   * psi in [0.1500, 0.1520] (psisep ~ 0.14975). Contained up to 0.1535 and
//     refused from 0.1540, so this leaves margin.
//   * zmin_left = -1.0, zmin_right = -0.9. With the historical -1.2 / -1.0 even
//     a 0.5 mPsi band is refused: BOTH the cuts and the width had to change.
//   * ntheta = 16. Contained at 8, 16, 32, 64 and 128; refused at 4, where the
//     straight chord between nodes 90 degrees apart cuts outside the concave
//     inboard bend. Refinement fixes that, which is what distinguishes it from
//     test_tok_asdex_qprofile_sol_ho below.
//
// See research/nstxu/pr_gates_20260909/gate2/asdex_sol_refusal_findings.json.
void
test_tok_asdex_qprofile_sol_contained_ho()
{
  double clower[] = {0.1500, -0.01, -M_PI + 1e-14};
  double cupper[] = {0.1520, 0.01, M_PI - 1e-14};
  int ccells[] = {4, 1, 16};

  int cpoly_order = 1;
  int cnghost[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range clocal, clocal_ext;
  struct gkyl_basis cbasis;
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cnghost, &clocal_ext, &clocal);
  gkyl_cart_modal_serendip(&cbasis, 3, cpoly_order);

  struct gkyl_efit_inp efit_inp = {
    // psiRZ and related inputs
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };

  struct gkyl_tok_geo_grid_inp ginp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL,
    .enforce_wall = true,
    .rmin = 0.0,
    .rmax = 5.0,
    .rclose = 2.5,
    .rright = 2.5,
    .rleft = 0.7,
    .zmin = -1.3,
    .zmax = 1.0,
    .zmin_left = -1.0,
    .zmin_right = -0.9,
  };

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = efit_inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = cgrid,
    .local = clocal,
    .local_ext = clocal_ext,
    .global = clocal,
    .global_ext = clocal_ext,
    .basis = cbasis,
    .geo_grid = cgrid,
    .geo_local = clocal,
    .geo_local_ext = clocal_ext,
    .geo_global = clocal,
    .geo_global_ext = clocal_ext,
    .geo_basis = cbasis,
  };

  struct gk_geometry *gk_geom = gkyl_gk_geometry_tok_new(&geometry_inp);
  tok_check_q_phase(gk_geom);
  write_geometry(gk_geom, cgrid, clocal, "asdex_sol_contained");

  // A -> B -> A in one process: changing the active equilibrium representation
  // must not leave a cached trace that changes the subsequent construction.
  struct gkyl_array *reference = gkyl_array_new(
    GKYL_DOUBLE, gk_geom->geo_int.mc2p_nodal_fd->ncomp, gk_geom->geo_int.mc2p_nodal_fd->size
  );
  gkyl_array_copy(reference, gk_geom->geo_int.mc2p_nodal_fd);
  gkyl_gk_geometry_release(gk_geom);

  geometry_inp.tok_grid_info.use_cubics = true;
  gk_geom = gkyl_gk_geometry_tok_new(&geometry_inp);
  tok_check_q_phase(gk_geom);
  gkyl_gk_geometry_release(gk_geom);

  geometry_inp.tok_grid_info.use_cubics = false;
  gk_geom = gkyl_gk_geometry_tok_new(&geometry_inp);
  const struct gkyl_array *repeated = gk_geom->geo_int.mc2p_nodal_fd;
  TEST_ASSERT(reference->size == repeated->size && reference->ncomp == repeated->ncomp);
  for (size_t i = 0; i < reference->size; ++i) {
    const double *a = gkyl_array_cfetch(reference, i);
    const double *b = gkyl_array_cfetch(repeated, i);
    for (size_t k = 0; k < reference->ncomp; ++k) {
      TEST_CHECK(a[k] == b[k]);
    }
  }
  gkyl_array_release(reference);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_position_map_release(pmap);
}

struct quadratic_map_ctx {
  double shift, scale, curvature;
};

static void
quadratic_map(double t, const double *xn, double *out, void *ctx)
{
  const struct quadratic_map_ctx *map = ctx;
  out[0] = map->shift + xn[0] * (map->scale + map->curvature * xn[0]);
}

static void
quadratic_map_deriv(double t, const double *xn, double *out, void *ctx)
{
  const struct quadratic_map_ctx *map = ctx;
  out[0] = map->scale + 2.0 * map->curvature * xn[0];
}

// Independent global-index construction of P1 corners and Gauss nodes.
static double
node_coordinate(double lower, double dx, int node, bool quadrature)
{
  return lower +
         dx * (quadrature ? node / 2 + 0.5 * (1.0 + (node % 2 ? 1.0 : -1.0) / sqrt(3.0)) : node);
}

// Check the numerical radial slope and COCOS 3 field on both orientations of the cylinder.
static void
test_tok_radial_map_slope_ho(void)
{
  for (int sign = 1; sign >= -1; sign -= 2) {
    struct gkyl_gk_geometry_inp inp = {
      .geometry_id = GKYL_GEOMETRY_TOKAMAK,
      .efit_info =
        {
          .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .reflect = true,
          // Reading the same numbers as COCOS 1 reverses psi in internal COCOS 3.
          .eqdsk_cocos_index = sign > 0 ? 3 : 1,
        },
      .tok_grid_info =
        {.rclose = 0.5, .zmin = -1, .zmax = 1, .rleft = 0.001, .rmax = 1, .rright = 1},
    };
    gkyl_rect_grid_init(
      &inp.grid, 3, (double[]){sign * 0.1, -0.4, -1}, (double[]){sign * 0.2, 0.4, 1},
      (int[]){2, 1, 2}
    );
    gkyl_cart_modal_serendip(&inp.basis, 3, 1);
    gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
    inp.global = inp.geo_local = inp.geo_global = inp.local;
    inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
    inp.geo_basis = inp.basis;
    inp.geo_grid = inp.grid;

    // The quadratic map gives an analytic slope at every radial node.
    struct quadratic_map_ctx radial = {0, 0.8, 0.2};
    struct gkyl_position_map_inp map = {
      .id = GKYL_PMAP_USER_INPUT,
      .maps = {quadratic_map},
      .ctxs = {&radial},
    };
    inp.position_map = gkyl_position_map_new(
      map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
    );
    struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

    // Radial faces include both endpoints; interior nodes use Gauss points.
    for (int face = 0; face <= 1; ++face) {
      const struct gkyl_range *nodes = face ? &geo->nrange_surf[0] : &geo->nrange_int;
      const struct gkyl_array *slope = face ? geo->geo_surf[0].ddpsi_nodal :
                                              geo->geo_int.ddpsi_nodal;
      const struct gkyl_array *pos = face ? geo->geo_surf[0].mc2p_nodal_fd :
                                            geo->geo_int.mc2p_nodal;
      const struct gkyl_array *bhat = face ? geo->geo_surf[0].bcart_nodal :
                                             geo->geo_int.bcart_nodal;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, nodes);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(nodes, iter.idx);
        double x =
          node_coordinate(inp.grid.lower[0], inp.grid.dx[0], iter.idx[0] - nodes->lower[0], !face);
        const double *dpsi = gkyl_array_cfetch(slope, loc);
        const double *rzphi = gkyl_array_cfetch(pos, loc);
        const double *b = gkyl_array_cfetch(bhat, loc);

        TEST_CHECK(fabs(dpsi[0] - (radial.scale + 2 * radial.curvature * x)) < 1e-11);
        TEST_CHECK(
          fabs(sign * rzphi[0] * rzphi[0] / 4 - x * (radial.scale + radial.curvature * x)) < 1e-8
        );
        // The metric uses a finite-difference radial tangent on this coarse grid.
        TEST_CHECK(fabs(b[2] - sign) < 1e-5);
        TEST_MSG("orientation %d face %d x %.17g b_z %.17g", sign, face, x, b[2]);
      }
    }

    gkyl_gk_geometry_release(geo);
    gkyl_position_map_release(inp.position_map);
  }
}

// Compare matching nodes, optionally allowing identical unavailable FD offsets.
static void
compare_nodes_impl(
  const struct gkyl_array *actual, const struct gkyl_array *expected,
  const struct gkyl_range *nodes, const struct gkyl_range *full_nodes, int split_dim,
  int node_offset, double *error, const char *name, bool fd_storage
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, nodes);
  while (gkyl_range_iter_next(&iter)) {
    int index[3] = {iter.idx[0], iter.idx[1], iter.idx[2]};
    index[split_dim] += node_offset;
    const double *value = gkyl_array_cfetch(actual, gkyl_range_idx(nodes, iter.idx));
    const double *ref = gkyl_array_cfetch(expected, gkyl_range_idx(full_nodes, index));
    for (int comp = 0; comp < actual->ncomp; ++comp) {
      // Unused FD slots are explicitly unavailable. Base positions and all
      // ordinary geometry fields must still be finite; availability must match.
      if (fd_storage && comp >= 3) {
        uint64_t actual_bits, expected_bits;
        memcpy(&actual_bits, &value[comp], sizeof actual_bits);
        memcpy(&expected_bits, &ref[comp], sizeof expected_bits);
        if (actual_bits == expected_bits &&
            (actual_bits & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000)) {
          continue;
        }
      }
      bool finite = gkyl_is_dfinite(value[comp]) && gkyl_is_dfinite(ref[comp]);
      TEST_CHECK(finite);
      TEST_MSG(
        "%s at %d %d %d component %d: actual %g reference %g", name, iter.idx[0], iter.idx[1],
        iter.idx[2], comp, value[comp], ref[comp]
      );
      if (!finite) {
        return;
      }
      *error = fmax(*error, fabs(value[comp] - ref[comp]) / fmax(1.0, fabs(ref[comp])));
    }
  }
}

// Compare ordinary geometry fields, all of which must be finite.
static void
compare_nodes(
  const struct gkyl_array *actual, const struct gkyl_array *expected,
  const struct gkyl_range *nodes, const struct gkyl_range *full_nodes, int split_dim,
  int node_offset, double *error, const char *name
)
{
  compare_nodes_impl(
    actual, expected, nodes, full_nodes, split_dim, node_offset, error, name, false
  );
}

struct node_field_comparison {
  const struct gkyl_array *actual, *expected;
  const char *name;
};

static void
compare_interior_geometry(
  const struct gk_geometry *geom, const struct gk_geometry *full, int split_dim, int offset,
  double *error
)
{
  const struct node_field_comparison fields[] = {
    {geom->geo_int.mc2p_nodal, full->geo_int.mc2p_nodal, "interior mc2p_nodal"},
    {geom->geo_int.jacobgeo_nodal, full->geo_int.jacobgeo_nodal, "interior jacobgeo_nodal"},
    {geom->geo_int.g_ij_nodal, full->geo_int.g_ij_nodal, "interior g_ij_nodal"},
    {geom->geo_int.dxdz_nodal, full->geo_int.dxdz_nodal, "interior dxdz_nodal"},
    {geom->geo_int.dzdx_nodal, full->geo_int.dzdx_nodal, "interior dzdx_nodal"},
    {geom->geo_int.bmag_nodal, full->geo_int.bmag_nodal, "interior bmag_nodal"},
    {geom->geo_int.curlbhat_nodal, full->geo_int.curlbhat_nodal, "interior curlbhat_nodal"},
    {geom->geo_int.B3_nodal, full->geo_int.B3_nodal, "interior B3_nodal"}
  };
  for (int i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
    compare_nodes(
      fields[i].actual, fields[i].expected, &geom->nrange_int, &full->nrange_int, split_dim,
      2 * offset, error, fields[i].name
    );
  }
}

static void
compare_surface_geometry(
  const struct gk_geometry *geom, const struct gk_geometry *full, int dir, int split_dim,
  int offset, double *error
)
{
  const struct node_field_comparison fields[] = {
    {geom->geo_surf[dir].jacobgeo_nodal, full->geo_surf[dir].jacobgeo_nodal,
     "surface jacobgeo_nodal"},
    {geom->geo_surf[dir].g_ij_nodal, full->geo_surf[dir].g_ij_nodal, "surface g_ij_nodal"},
    {geom->geo_surf[dir].dxdz_nodal, full->geo_surf[dir].dxdz_nodal, "surface dxdz_nodal"},
    {geom->geo_surf[dir].dzdx_nodal, full->geo_surf[dir].dzdx_nodal, "surface dzdx_nodal"},
    {geom->geo_surf[dir].bmag_nodal, full->geo_surf[dir].bmag_nodal, "surface bmag_nodal"},
    {geom->geo_surf[dir].curlbhat_nodal, full->geo_surf[dir].curlbhat_nodal,
     "surface curlbhat_nodal"},
    {geom->geo_surf[dir].B3_nodal, full->geo_surf[dir].B3_nodal, "surface B3_nodal"},
    {geom->geo_surf[dir].lenr_nodal, full->geo_surf[dir].lenr_nodal, "surface lenr_nodal"}
  };
  int node_offset = (dir == split_dim ? 1 : 2) * offset;
  for (int i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
    compare_nodes(
      fields[i].actual, fields[i].expected, &geom->nrange_surf[dir], &full->nrange_surf[dir],
      split_dim, node_offset, error, fields[i].name
    );
  }
}

static void
check_tokamak_partitions(bool analytic)
{
  struct gkyl_rect_grid grid;
  double pi = M_PI;
  gkyl_rect_grid_init(
    &grid, 3, (double[]){0.1, -0.4, -pi + 1e-14}, (double[]){0.2, 0.4, pi - 1e-14},
    (int[]){4, 2, 16}
  );
  struct gkyl_range global, global_ext;
  gkyl_create_grid_ranges(&grid, (int[]){1, 1, 1}, &global_ext, &global);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, 1);
  struct quadratic_map_ctx maps[] = {{0.02, 0.8, 0.2}, {0.05, 0.8, 0.2}, {0.0, 0.7, 0.03}};
  struct gkyl_position_map_inp map_inp = {
    .id = analytic ? GKYL_PMAP_USER_INPUT_W_DERIVATIVE : GKYL_PMAP_USER_INPUT,
    .maps = {quadratic_map, 0, quadratic_map},
    .map_derivs = {quadratic_map_deriv, quadratic_map_deriv, quadratic_map_deriv},
    .ctxs = {&maps[0], &maps[1], &maps[2]},
  };
  struct gkyl_position_map *pmap =
    gkyl_position_map_new(map_inp, grid, global, global_ext, global, global_ext, basis);
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .position_map = pmap,
    .efit_info =
      {
        .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
        .rz_poly_order = 2,
        .flux_poly_order = 1,
        .reflect = true,
      },
    .tok_grid_info =
      {.rclose = 0.5, .zmin = -1.0, .zmax = 1.0, .rleft = 0.001, .rmax = 1.0, .rright = 1.0},
    .grid = grid,
    .basis = basis,
    .global = global,
    .global_ext = global_ext,
    .geo_grid = grid,
    .geo_basis = basis,
    .geo_global = global,
    .geo_global_ext = global_ext,
    .local = global,
    .local_ext = global_ext,
    .geo_local = global,
    .geo_local_ext = global_ext,
  };
  struct gk_geometry *full = gkyl_gk_geometry_tok_new(&inp);
  double error = 0.0, slope_error = 0.0, curl_error = 0.0;
  for (int split_dim = 0; split_dim < 3; ++split_dim) {
    for (int cuts = 2; cuts <= grid.cells[split_dim] && cuts <= 8; cuts *= 2) {
      for (int rank = 0; rank < cuts; ++rank) {
        int lower[3], upper[3], elo[3], eup[3];
        for (int dim = 0; dim < 3; ++dim) {
          lower[dim] = global.lower[dim];
          upper[dim] = global.upper[dim];
          if (dim == split_dim) {
            lower[dim] += rank * grid.cells[dim] / cuts;
            upper[dim] = lower[dim] + grid.cells[dim] / cuts - 1;
          }
          elo[dim] = lower[dim] - 1;
          eup[dim] = upper[dim] + 1;
        }
        struct gkyl_range local, ext;
        gkyl_range_init(&ext, 3, elo, eup);
        gkyl_sub_range_init(&local, &ext, lower, upper);
        inp.local = inp.geo_local = local;
        inp.local_ext = inp.geo_local_ext = ext;
        struct gk_geometry *geom = gkyl_gk_geometry_tok_new(&inp);
        int offset = rank * grid.cells[split_dim] / cuts;
        compare_nodes(
          geom->geo_corn.mc2p_nodal, full->geo_corn.mc2p_nodal, &geom->nrange_corn,
          &full->nrange_corn, split_dim, offset, &error, "corners"
        );
        compare_nodes(
          geom->geo_corn.mc2nu_pos_nodal, full->geo_corn.mc2nu_pos_nodal, &geom->nrange_corn,
          &full->nrange_corn, split_dim, offset, &error, "corners"
        );
        compare_interior_geometry(geom, full, split_dim, offset, &error);
        compare_nodes(
          geom->geo_int.bcart, full->geo_int.bcart, &geom->local, &full->local, split_dim, 0,
          &error, "modal Cartesian b"
        );
        for (int dir = 0; dir < 3; ++dir) {
          compare_surface_geometry(geom, full, dir, split_dim, offset, &error);
          // Independent axial derivative and vanishing curl in a straight cylinder.
          struct gkyl_range_iter iter;
          gkyl_range_iter_init(&iter, &geom->nrange_surf[dir]);
          while (gkyl_range_iter_next(&iter)) {
            int znode = iter.idx[2] + (dir == 2 ? 1 : 2) * (lower[2] - global.lower[2]);
            double zcomp = node_coordinate(grid.lower[2], grid.dx[2], znode, dir != 2), slope;
            quadratic_map_deriv(0.0, &zcomp, &slope, &maps[2]);
            const double *tangent = gkyl_array_cfetch(
              geom->geo_surf[dir].dxdz_nodal, gkyl_range_idx(&geom->nrange_surf[dir], iter.idx)
            );
            slope_error = fmax(slope_error, fabs(tangent[8] - slope / pi));
            const double *curl = gkyl_array_cfetch(
              geom->geo_surf[dir].curlbhat_nodal, gkyl_range_idx(&geom->nrange_surf[dir], iter.idx)
            );
            for (int dim = 0; dim < 3; ++dim) {
              curl_error = fmax(curl_error, fabs(curl[dim]));
            }
          }
        }
        gkyl_gk_geometry_release(geom);
      }
    }
  }
  TEST_CHECK(curl_error < 2e-6);
  TEST_MSG("analytic curl error %.17g", curl_error);
  TEST_CHECK(error < 2e-10);
  TEST_MSG("partition error %.17g", error);
  TEST_CHECK(slope_error < 2e-10);
  TEST_MSG("axial tangent error %.17g", slope_error);
  gkyl_gk_geometry_release(full);
  gkyl_position_map_release(pmap);
}

static void
test_tok_partitions_numeric_ho(void)
{
  check_tokamak_partitions(false);
}
static void
test_tok_partitions_analytic_ho(void)
{
  check_tokamak_partitions(true);
}

/**
 * Check 1D/2D tokamak world slices for COCOS 3 metadata and field direction,
 * tangent consistency after modal reconstruction, and axisymmetric angular derivatives.
 */
static void
test_tok_world_slice_ho(void)
{
  for (int ndim = 1; ndim <= 2; ++ndim) {
    struct gkyl_gk_geometry_inp inp = {
      .geometry_id = GKYL_GEOMETRY_TOKAMAK,
      .efit_info =
        {
          .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .reflect = true,
        },
      .tok_grid_info =
        {.rclose = 0.5, .zmin = -1., .zmax = 1., .rleft = 0.001, .rmax = 1.0, .rright = 1.0},
    };

    double lower[] = {0.1, -0.8}, upper[] = {0.2, 0.8};
    int cells[] = {2, 4}, ghost[] = {1, 1, 1};

    gkyl_rect_grid_init(&inp.grid, ndim, lower + 2 - ndim, upper + 2 - ndim, cells + 2 - ndim);
    gkyl_cart_modal_serendip(&inp.basis, ndim, 1);
    gkyl_create_grid_ranges(&inp.grid, ghost, &inp.local_ext, &inp.local);

    inp.global = inp.local;
    inp.global_ext = inp.local_ext;
    inp.world[0] = ndim == 1 ? 0.15 : 0.3;
    inp.world[1] = 0.3;
    inp.geo_grid = gkyl_gk_geometry_augment_grid(inp.grid, inp);

    gkyl_cart_modal_serendip(&inp.geo_basis, 3, 1);
    gkyl_create_grid_ranges(&inp.geo_grid, ghost, &inp.geo_local_ext, &inp.geo_local);

    inp.geo_global = inp.geo_local;
    inp.geo_global_ext = inp.geo_local_ext;
    inp.position_map = gkyl_position_map_null_new();
    struct gk_geometry *full = gkyl_gk_geometry_tok_new(&inp);
    // Give each source face a distinct signed diagnostic to check its direction after deflation.
    for (int dir = 0; dir < 3; ++dir) {
      gkyl_array_scale(full->geo_surf[dir].jacobgeo_signed_nodal, -(dir + 1.0));
    }
    struct gk_geometry *geo = gkyl_gk_geometry_deflate(full, &inp);
    for (int dir = 0; dir < ndim; ++dir) {
      int source_dir = dir == ndim - 1 ? 2 : 0; // Keep theta in 1D and radial/theta in 2D.
      for (long loc = 0; loc < geo->nrange_surf[dir].volume; ++loc) {
        const double *jac = gkyl_array_cfetch(geo->geo_surf[dir].jacobgeo_nodal, loc);
        const double *signed_jac = gkyl_array_cfetch(geo->geo_surf[dir].jacobgeo_signed_nodal, loc);
        TEST_CHECK(jac[0] > 0.0);
        TEST_CHECK(gkyl_compare(signed_jac[0], -(source_dir + 1.0) * jac[0], 1e-14));
      }
    }

    TEST_CHECK(
      gkyl_msgpack_map_elem_get_uint(
        geo->io_meta_basic_len, geo->io_meta_basic, "equilibrium_cocos"
      ) == 3
    );

    struct gkyl_array *saved = gkyl_array_new(GKYL_DOUBLE, 9, geo->nrange_int.volume);
    gkyl_array_copy(saved, geo->geo_int.dxdz_nodal);

    gkyl_gk_geometry_populate_nodal(geo);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &geo->nrange_int);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&geo->nrange_int, iter.idx);

      const double *before = gkyl_array_cfetch(saved, loc);
      const double *after = gkyl_array_cfetch(geo->geo_int.dxdz_nodal, loc);
      const double *b = gkyl_array_cfetch(geo->geo_int.bcart_nodal, loc);
      const double *grad = gkyl_array_cfetch(geo->geo_int.dxdz_grad_nodal, loc);

      // COCOS 3 gives B_Z > 0 for this increasing radial flux.
      TEST_CHECK(b[2] > 0.0);
      double norm = sqrt(after[6] * after[6] + after[7] * after[7] + after[8] * after[8]);
      for (int k = 0; k < 9; ++k) {
        TEST_CHECK(fabs(before[k] - after[k]) < 1e-10);
      }
      for (int k = 0; k < 3; ++k) {
        TEST_CHECK(fabs(b[k] - after[6 + k] / norm) < 1e-10);
        // Axisymmetry: d/dalpha rotates each Cartesian tangent about Z.
        TEST_CHECK(fabs(grad[9 + 3 * k] + after[3 * k + 1]) < 2e-5);
        TEST_CHECK(fabs(grad[10 + 3 * k] - after[3 * k]) < 2e-5);
        TEST_CHECK(fabs(grad[11 + 3 * k]) < 2e-5);
      }
    }

    gkyl_array_release(saved);
    gkyl_gk_geometry_release(geo);
    gkyl_gk_geometry_release(full);
    gkyl_position_map_release(inp.position_map);
  }
}

/**
 * Check radial compression on the outboard SOL and its separatrix endpoints.
 *
 * @param split True for the middle block between the X-points, false for the full plate-to-plate block.
 */
static void
tok_check_compressed_xpts(bool split)
{
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info =
      {
        .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
        .rz_poly_order = 2,
        .flux_poly_order = 1,
        .reflect = true,
      },
    .tok_grid_info =
      {
        .ftype = split ? GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID : GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT,
        .use_cubics = true,
        .use_hyperbolic_numbers = true,
        .quad_param = {.max_levels = 3, .eps = 1e-7},
        .rmin = 0.1,
        .rmax = 2.0,
        .rright = 1.5,
        .rclose = 1.5,
        .zmin = -1.4,
        .zmax = 1.4,
      },
  };
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
  TEST_ASSERT(tok->efit->num_xpts_cubic == 2);
  double sep = tok->efit->psisep_cubic;
  double lower[] = {sep, -0.01, 0}, upper[] = {sep + 0.001, 0.01, 0};
  gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);
  gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 1});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
  inp.global = inp.geo_local = inp.geo_global = inp.local;
  inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
  inp.geo_grid = inp.grid;
  inp.geo_basis = inp.basis;
  struct gkyl_position_map_inp map = {
    .id = GKYL_PMAP_XPT_COMPRESSION,
    .radial_compression_factor = 0.5,
  };
  inp.position_map = gkyl_position_map_new(
    map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
  );

  struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);
  double mapped;
  inp.position_map->maps[0](0, &sep, &mapped, inp.position_map->ctxs[0]);
  TEST_CHECK(mapped == sep);
  const struct gkyl_range *corners = &geo->nrange_corn;
  for (int end = 0; end < 2; ++end) {
    int n = tok->theta_orientation > 0 ? end : 1 - end;
    int theta = end == 0 ? corners->lower[2] : corners->upper[2];
    int idx[] = {corners->lower[0], corners->lower[1], theta};
    const double *rz = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corners, idx));
    if (split) {
      TEST_CHECK(fabs(rz[0] - tok->efit->Rxpt_cubic[n]) < 1e-12);
      TEST_CHECK(fabs(rz[1] - tok->efit->Zxpt_cubic[n]) < 1e-12);
    } else {
      TEST_CHECK(fabs(rz[1] - (n ? inp.tok_grid_info.zmax : inp.tok_grid_info.zmin)) < 1e-12);
    }
  }
  gkyl_gk_geometry_release(geo);
  gkyl_position_map_release(inp.position_map);

  if (!split) {
    // Radial-only compression above is valid. Poloidal compression needs a supported topology.
    fflush(NULL);
    pid_t child = fork();
    TEST_ASSERT(child >= 0);
    if (child == 0) {
      map.compression_factor = 0.4;
      inp.position_map = gkyl_position_map_new(
        map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
      );
      gkyl_gk_geometry_release(gkyl_gk_geometry_tok_new(&inp));
      gkyl_position_map_release(inp.position_map);
      _exit(EXIT_SUCCESS);
    }
    int status;
    TEST_ASSERT(waitpid(child, &status, 0) == child);
    TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
  }
  gkyl_tok_geo_release(tok);
}

static void
test_tok_compressed_xpts_ho(void)
{
  tok_check_compressed_xpts(true);
}

static void
test_tok_unsupported_xpt_compression_ho(void)
{
  tok_check_compressed_xpts(false);
}

// Prescribe separate outer and inner divertor targets on the lower horizontal cut.
static void
tok_outer_plate(double s, double *rz)
{
  rz[0] = 0.5 + 0.4 * s;
  rz[1] = -1.4;
}

// Cover only the inboard flux crossing with the inner divertor plate.
static void
tok_inner_plate(double s, double *rz)
{
  rz[0] = 0.11 + 0.29 * s;
  rz[1] = -1.4;
}

// Evaluate the flux and its physical gradient independently at a stored node.
static void
tok_test_flux_gradient(const struct gkyl_tok_geo *tok, const double *rz, double *flux)
{
  if (tok->use_cubics) {
    tok->efit->evf->eval_cubic_wgrad(0, rz, flux, tok->efit->evf->ctx);
    return;
  }
  int idx[2];
  gkyl_rect_grid_coord_idx(&tok->rzgrid, rz, idx);
  double center[2], eta[2];
  gkyl_rect_grid_cell_center(&tok->rzgrid, idx, center);
  for (int d = 0; d < 2; ++d) {
    eta[d] = 2 * (rz[d] - center[d]) / tok->rzgrid.dx[d];
  }
  const double *coeff = gkyl_array_cfetch(tok->psiRZ, gkyl_range_idx(&tok->rzlocal, idx));
  flux[0] = tok->rzbasis.eval_expand(eta, coeff);
  for (int d = 0; d < 2; ++d) {
    flux[1 + d] = 2 * tok->rzbasis.eval_grad_expand(d, eta, coeff) / tok->rzgrid.dx[d];
  }
}

/**
 * Check compression against the physical endpoints of a half-domain separatrix segment.
 *
 * @param inp Fully sized block input, copied so its original position map can be tested separately.
 * @param rx Major radius of the lower X-point [m].
 * @param zx Height of the lower X-point [m].
 * @param compress_plate Whether to compress the divertor plate as well as the X-point.
 */
static void
tok_check_half_block_compression(
  struct gkyl_gk_geometry_inp inp, double rx, double zx, bool compress_plate
)
{
  struct gkyl_position_map_inp map = {
    .id = GKYL_PMAP_XPT_COMPRESSION,
    .compression_factor = 0.4,
    .compress_divertor = compress_plate,
  };
  inp.position_map = gkyl_position_map_new(
    map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
  );
  struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

  // Identify the X-point from its R-Z coordinates, independent of theta ordering.
  const struct gkyl_range *corners = &geo->nrange_corn;
  int nxpt = 0;
  for (int end = 0; end < 2; ++end) {
    int idx[] = {corners->lower[0], corners->lower[1], end ? corners->upper[2] : corners->lower[2]};
    const double *rz = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corners, idx));
    bool at_xpt = hypot(rz[0] - rx, rz[1] - zx) < 1e-12;
    nxpt += at_xpt;
    double theta = end ? inp.grid.upper[2] : inp.grid.lower[2], slope;
    inp.position_map->map_derivs[2](0, &theta, &slope, inp.position_map->ctxs[2]);
    double expected = at_xpt || compress_plate ? map.compression_factor :
                                                 2.0 - map.compression_factor;
    TEST_CHECK(fabs(slope - expected) < 1e-12);
    TEST_MSG("theta=%g, R=%g, Z=%g, slope=%g, expected=%g", theta, rz[0], rz[1], slope, expected);
  }
  TEST_CHECK(nxpt == 1);

  gkyl_gk_geometry_release(geo);
  gkyl_position_map_release(inp.position_map);
}

// Check the physical ends, flux and field direction of a stored half-domain separatrix row.
static void
test_tok_half_domain_sep_trace_ho(void)
{
  // Expected fixed end, side, and reference ordering for each physical segment.
  const struct {
    enum gkyl_tok_geo_type type;
    bool midplane, outboard, fixed_first, inside_sep, use_dg;
  } cases[] = {
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, true, true, false, false},
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, true, false, true, false},
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO, false, true, true, false},
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO, false, false, false, false},
    {GKYL_GEOMETRY_TOKAMAK_CORE_R, true, true, false, true},
    {GKYL_GEOMETRY_TOKAMAK_CORE_L, true, false, true, true},
    {GKYL_GEOMETRY_TOKAMAK_PF_LO_R, false, true, true, true},
    {GKYL_GEOMETRY_TOKAMAK_PF_LO_L, false, false, false, true},
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, true, true, false, false, true}
  };

  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; ++c) {
    double lo_ref = 0, hi_ref = 0;
    for (int cocos = 3; cocos >= 1; cocos -= 2) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .reflect = true,
            .eqdsk_cocos_index = cocos,
          },
        .tok_grid_info =
          {
            .ftype = cases[c].type,
            .use_cubics = !cases[c].use_dg,
            .plate_spec = cases[c].inside_sep && !cases[c].midplane,
            .plate_func_lower = tok_outer_plate,
            .plate_func_upper = tok_inner_plate,
            .half_domain = true,
            .rleft = 0.2,
            .quad_param = {.max_levels = 3, .eps = 1e-7},
            .rmin = 0.1,
            .rmax = 2.0,
            .rright = 1.5,
            .rclose = 1.5,
            .zmin = -1.4,
            .zmax = cases[c].midplane && cases[c].inside_sep ? 0 : 1.4,
            .zmin_left = -1.4,
            .zmin_right = -1.4,
          },
      };
      TEST_CASE_("block %d cocos %d", cases[c].type, cocos);

      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
      TEST_ASSERT((tok->use_cubics ? tok->efit->num_xpts_cubic : tok->efit->num_xpts) == 2);
      double rx = tok->use_cubics ? tok->efit->Rxpt_cubic[0] : tok->efit->Rxpt[0];
      double zx = tok->use_cubics ? tok->efit->Zxpt_cubic[0] : tok->efit->Zxpt[0];
      double sep = tok->psisep;

      double lower[] = {sep, -0.01, 0},
             upper[] = {
               sep + tok->theta_orientation * (cases[c].inside_sep ? -0.001 : 0.001), 0.01, 0
             };
      gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);
      gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 8});
      gkyl_cart_modal_serendip(&inp.basis, 3, 1);
      gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
      inp.global = inp.geo_local = inp.geo_global = inp.local;
      inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      inp.geo_basis = inp.basis;

      // Reversing the flux exchanges the signed theta bounds of the same block.
      if (cocos == 3) {
        lo_ref = lower[2];
        hi_ref = upper[2];
      } else {
        TEST_CHECK(fabs(lower[2] + hi_ref) < 1e-10 && fabs(upper[2] + lo_ref) < 1e-10);
      }

      tok_check_half_block_compression(inp, rx, zx, false);
      if (cases[c].type == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO) {
        tok_check_half_block_compression(inp, rx, zx, true);
      }

      inp.position_map = gkyl_position_map_null_new();
      struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

      // Follow the corner nodes from one physical end of the separatrix segment to the other.
      const struct gkyl_range *corners = &geo->nrange_corn;
      const double *prev = NULL;
      for (int it = corners->lower[2]; it <= corners->upper[2]; ++it) {
        int idx[] = {corners->lower[0], corners->lower[1], it};
        const double *rz =
          gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corners, idx));
        double flux[4];
        tok_test_flux_gradient(tok, rz, flux);
        TEST_CHECK(fabs(flux[0] - sep) < 1e-9);

        bool at_low = it == corners->lower[2], at_up = it == corners->upper[2];
        bool fixed_first = tok->theta_orientation > 0 ? cases[c].fixed_first :
                                                        !cases[c].fixed_first;
        if (fixed_first ? at_up : at_low) {
          TEST_CHECK(fabs(rz[0] - rx) < 1e-12);
          TEST_CHECK(fabs(rz[1] - zx) < 1e-12);
        }
        if (fixed_first ? at_low : at_up) {
          TEST_CHECK(fabs(rz[1] - (cases[c].midplane ? tok->zmaxis : -1.4)) < 1e-12);
          if (cases[c].midplane) {
            TEST_CHECK(cases[c].outboard == (rz[0] > tok->efit->rmaxis));
          } else if (inp.tok_grid_info.plate_spec) {
            TEST_CHECK(
              cases[c].outboard ? rz[0] >= 0.5 && rz[0] <= 0.9 : rz[0] >= 0.11 && rz[0] <= 0.4
            );
          }
        }

        // Each chord should point along the poloidal field evaluated at its midpoint.
        if (prev) {
          double mid[] = {0.5 * (prev[0] + rz[0]), 0.5 * (prev[1] + rz[1])};
          tok_test_flux_gradient(tok, mid, flux);
          double dr = rz[0] - prev[0], dz = rz[1] - prev[1];
          TEST_CHECK(-dr * flux[2] + dz * flux[1] > 0.98 * hypot(dr, dz) * hypot(flux[1], flux[2]));
        }
        prev = rz;
      }

      // Radial-face Gauss nodes sample the tangent away from the singular X-point.
      const struct gkyl_range *face = &geo->nrange_surf[0];
      for (int it = face->lower[2]; it <= face->upper[2]; ++it) {
        int idx[] = {face->lower[0], face->lower[1], it};
        long loc = gkyl_range_idx(face, idx);
        const double *rz = gkyl_array_cfetch(geo->geo_surf[0].mc2p_nodal_fd, loc);
        const double *tan = gkyl_array_cfetch(geo->geo_surf[0].ddtheta_nodal, loc);
        double flux[4];
        tok_test_flux_gradient(tok, rz, flux);
        TEST_CHECK(fabs(flux[0] - sep) < 1e-9);
        TEST_CHECK(fabs(rz[1] - zx) > 1e-6);
        TEST_CHECK(
          -tan[0] * flux[2] + tan[1] * flux[1] >
          0.999999 * hypot(tan[0], tan[1]) * hypot(flux[1], flux[2])
        );
      }

      if (c == 0) {
        // Crop both theta ends while preserving the original cell spacing.
        // The remaining corners must keep their physical positions.
        double dx = inp.grid.dx[2];
        lower[2] += 2 * dx;
        upper[2] -= 2 * dx;
        gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 4});
        gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
        inp.global = inp.geo_local = inp.geo_global = inp.local;
        inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
        inp.geo_grid = inp.grid;
        struct gk_geometry *cropped = gkyl_gk_geometry_tok_new(&inp);
        for (int k = 0; k <= 4; ++k) {
          int i[] = {corners->lower[0], corners->lower[1], corners->lower[2] + k + 2};
          const struct gkyl_range *cr = &cropped->nrange_corn;
          int j[] = {cr->lower[0], cr->lower[1], cr->lower[2] + k};
          const double *a = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corners, i));
          const double *b = gkyl_array_cfetch(cropped->geo_corn.mc2p_nodal, gkyl_range_idx(cr, j));
          TEST_CHECK(hypot(a[0] - b[0], a[1] - b[1]) < 1e-12);
        }
        gkyl_gk_geometry_release(cropped);
      }

      gkyl_gk_geometry_release(geo);
      gkyl_position_map_release(inp.position_map);
      gkyl_tok_geo_release(tok);
    }
  }
}

// Use the reflected lower plate as the upper boundary of the full SOL contour.
static void
tok_outer_upper_plate(double s, double *rz)
{
  tok_outer_plate(s, rz);
  rz[1] = -rz[1];
}

static void
tok_inner_upper_plate(double s, double *rz)
{
  tok_inner_plate(s, rz);
  rz[1] = -rz[1];
}

// Give the inboard upper PF plate a sloped face so that its strike height varies with flux.
static void
tok_upper_pf_inner_plate(double s, double *rz)
{
  tok_inner_upper_plate(s, rz);
  rz[1] = 1.38 + 0.05 * s;
}

// Evaluate the toroidal field function for an independent phase integral along the stored map.
static double
tok_test_fpol(const struct gkyl_tok_geo *tok, double psi)
{
  if (psi < tok->fgrid.lower[0] || psi > tok->fgrid.upper[0]) {
    psi = tok->sibry;
  }
  int fi = get_idx(0, psi, &tok->fgrid, &tok->frange);
  double center;
  gkyl_rect_grid_cell_center(&tok->fgrid, &fi, &center);
  double eta = 2 * (psi - center) / tok->fgrid.dx[0];
  return tok->fbasis.eval_expand(
    &eta, gkyl_array_cfetch(tok->fpoldg, gkyl_range_idx(&tok->frange, &fi))
  );
}

// Independently integrate a regular cell on evenly spaced R or Z lines using the other
// coordinate's flux derivative. The two endpoints are ordered along the poloidal field.
static double
tok_test_cell_phase(
  const struct gkyl_tok_geo *tok, double psi, double fpol, const double *a, const double *b
)
{
  double dr = b[0] - a[0], dz = b[1] - a[1];
  int solve = fabs(dr) > fabs(dz) ? 1 : 0;
  // DG cell faces can introduce a jump in the gradient sampled by the midpoint rule.
  int count = tok->use_cubics ? 1024 : 16384;
  double sum = 0, max_residual = 0;
  for (int i = 0; i < count; ++i) {
    double t = (i + 0.5) / count, rz[] = {a[0] + t * dr, a[1] + t * dz}, flux[4];
    for (int iter = 0; iter < 8; ++iter) {
      tok_test_flux_gradient(tok, rz, flux);
      if (fabs(flux[0] - psi) < 1e-14) {
        break;
      }
      rz[solve] -= (flux[0] - psi) / flux[1 + solve];
    }
    max_residual = fmax(max_residual, fabs(flux[0] - psi));
    sum += 1 / (rz[0] * fabs(flux[1 + solve]));
  }
  TEST_CHECK(max_residual < 1e-14);
  return fpol * fabs(solve ? dr : dz) * sum / count;
}

/**
 * Recover the field-line label from two consecutive nodes spanning the magnetic-axis midplane.
 *
 * @param tok Equilibrium used to find the crossing and integrate the phase.
 * @param psi Flux of the test row.
 * @param alpha Expected field-line label [rad].
 * @param prev First node in the poloidal field direction, in (R,Z,phi).
 * @param next Second node in the poloidal field direction, in (R,Z,phi).
 */
static void
tok_check_midplane_phase(
  const struct gkyl_tok_geo *tok, double psi, double alpha, const double *prev, const double *next
)
{
  double roots[16], slopes[16], gr[16], gz[16];
  int nr = gkyl_tok_geo_R_psiZ(tok, psi, tok->zmaxis, 16, roots, slopes, gr, gz);
  TEST_ASSERT(nr > 0);
  double radius = choose_closest(0.5 * (prev[0] + next[0]), roots, roots, nr);
  double mid[] = {radius, tok->zmaxis};
  double phase = prev[2] + tok_test_cell_phase(tok, psi, tok_test_fpol(tok, psi), prev, mid);
  TEST_CHECK(fabs(phase - alpha) < 2e-5);
  TEST_MSG("midplane phase %.12g, field-line label %.12g", phase, alpha);
}

// Reproduce a short quadrature interval on the outboard branch of a regular STEP core row.
static void
test_tok_step_midplane_phase_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/step.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &(struct gkyl_tok_geo_grid_inp){0});
  double psi = 1.5145896635326983;
  double a[] = {5.6188895146739153, 0}, b[] = {5.6188895146739357, -3.1600402587846187e-10};

  // Over this short interval dphi = |dZ|/(R |psi_R|) to leading order for F=1.
  double mid[] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])}, flux[4], angle;
  tok_test_flux_gradient(tok, mid, flux);
  double expected = fabs(b[1] - a[1]) / (mid[0] * fabs(flux[1]));
  TEST_ASSERT(tok_phi_integral(tok, psi, 1., a, b, &angle));
  TEST_CHECK(fabs(angle - expected) < 1e-6 * expected);
  TEST_MSG("angle %.16g, local field predicts %.16g", angle, expected);

  // The same short normal cannot reach a genuinely different flux surface.
  TEST_CHECK(!tok_phi_integral(tok, psi + 1e-5, 1., a, b, &angle));
  gkyl_tok_geo_release(tok);
}

static double tok_test_cell_arc(
  const struct gkyl_tok_geo *tok, double psi, const double *start, const double *end, int count
);

// Check a pair of adjacent leg blocks from their shared null to the far surface.
static void
tok_check_leg_ray_pair(enum gkyl_tok_geo_type first, enum gkyl_tok_geo_type second, bool half)
{
  bool upper_pf = first == GKYL_GEOMETRY_TOKAMAK_PF_UP_L;
  bool pf = upper_pf || first == GKYL_GEOMETRY_TOKAMAK_PF_LO_L,
       outer = first == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID;
  double plate_z = upper_pf ? 1.4 : -1.4;
  for (int cocos = 1; cocos <= 3; cocos += 2) {
    enum { npsi = 2 };
    double xptcut[npsi + 1][2], face_xptcut[2 * npsi][2], length[2][npsi + 1] = {0};
    double width[2], shared_theta = 0;
    for (int leg = 0; leg <= 1; ++leg) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .reflect = true,
            .eqdsk_cocos_index = cocos,
          },
        .tok_grid_info =
          {
            .ftype = leg ? second : first,
            .zmin_left = -1.4,
            .zmin_right = -1.4,
            .zmax_left = 1.37,
            .zmax_right = 1.4,
            .rmin = 0.1,
            .rmax = 2.,
            .rleft = 0.2,
            .rright = 1.5,
            .rclose = outer ? 1.5 : 0.2,
            .zmin = cocos == 3 ? -0.2 : -1.4,
            .zmax = !pf && cocos == 1 ? 1.35 : 1.4,
            .half_domain = half,
            .use_cubics = cocos == 3,
            .straight_xpt_ray = true,
            .plate_spec = cocos == 3,
            .plate_func_lower = pf || outer ? tok_outer_plate : tok_inner_plate,
            .plate_func_upper = pf ? tok_inner_plate :
                                     (outer ? tok_outer_upper_plate : tok_inner_upper_plate),
            .quad_param = {.max_levels = 3, .eps = 1e-7},
          },
      };
      if (upper_pf) {
        inp.tok_grid_info.plate_func_lower = tok_upper_pf_inner_plate;
        // Use production Z quadrature on the upper private-flux separatrix.
        inp.tok_grid_info.quad_param.max_levels = 0;
        inp.tok_grid_info.quad_param.eps = 0;
        inp.tok_grid_info.plate_func_upper = tok_outer_upper_plate;
      }
      const double bound_r[] = {0.58, 0.60, 0.60, 0.58}, bound_z[] = {-1.12, -1.12, -1.08, -1.08};
      // On a full grid, supply only the lower null to the PF construction.
      if (first == GKYL_GEOMETRY_TOKAMAK_PF_LO_L && !half) {
        inp.efit_info.reflect = false;
        inp.efit_info.xpt_bound_n = 4;
        inp.efit_info.xpt_bound_R = bound_r;
        inp.efit_info.xpt_bound_Z = bound_z;
      }
      TEST_CASE_("block %d, half %d, COCOS %d", inp.tok_grid_info.ftype, half, cocos);
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
      if (first == GKYL_GEOMETRY_TOKAMAK_PF_LO_L && !half) {
        TEST_ASSERT((tok->use_cubics ? tok->efit->num_xpts_cubic : tok->efit->num_xpts) == 1);
      }
      double sep = tok->psisep, far = sep + tok->theta_orientation * (pf ? -0.002 : 0.002);
      double far_fpol = tok_test_fpol(tok, far);
      double lower[] = {sep, -0.01, 0}, upper[] = {far, 0.01, 0};
      gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);

      // Both legs must report the same theta at the cut. The other end is a plate or the SOL midplane.
      bool xptcut_first = (pf ? (upper_pf == (bool)leg) : (outer != leg)) ==
                          (tok->theta_orientation > 0);
      width[leg] = upper[2] - lower[2];
      double cut = xptcut_first ? lower[2] : upper[2], fixed = xptcut_first ? upper[2] : lower[2];
      if (!leg) {
        shared_theta = cut;
      } else {
        TEST_CHECK(cut == shared_theta);
      }
      if (!pf && !leg) {
        TEST_CHECK(fixed == 0);
      } else {
        TEST_CHECK(fabs(fixed - (xptcut_first ? M_PI : -M_PI)) < 2e-14);
      }

      gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){npsi, 1, pf ? 32 : 8});
      gkyl_cart_modal_serendip(&inp.basis, 3, 1);
      gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
      inp.global = inp.geo_local = inp.geo_global = inp.local;
      inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      inp.geo_basis = inp.basis;
      inp.position_map = gkyl_position_map_null_new();
      struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

      // Check flux, traversal and both endpoints on each stored radial row.
      const struct gkyl_range *range = &geo->nrange_corn;
      for (int row = 0; row <= 2; ++row) {
        // Resolve DG cell-face crossings more finely for the measured separatrix width.
        int subdivisions = tok->use_cubics ? 256 : (row == 0 ? 65536 : 4096);
        const double *prev = NULL;
        double phase = 0, phi_start = 0;
        for (int it = range->lower[2]; it <= range->upper[2]; ++it) {
          int idx[] = {range->lower[0] + row, range->lower[1], it};
          const double *rz =
            gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(range, idx));
          double flux[4];
          tok_test_flux_gradient(tok, rz, flux);
          TEST_CHECK(fabs(flux[0] - (sep + 0.5 * row * (far - sep))) < 1e-9);
          if (prev) {
            double mid[] = {0.5 * (rz[0] + prev[0]), 0.5 * (rz[1] + prev[1])};
            tok_test_flux_gradient(tok, mid, flux);
            double psi = sep + 0.5 * row * (far - sep);
            // Independently resolve the DG cell faces when measuring the two leg arcs.
            length[leg][row] += tok_test_cell_arc(tok, psi, prev, rz, subdivisions);
            if (row == 2) {
              phase += tok_test_cell_phase(tok, far, far_fpol, prev, rz);
              TEST_CHECK(fabs(rz[2] - phi_start - phase) < 2e-5);
              TEST_MSG("theta node %d, phase %g, expected %g", it, rz[2] - phi_start, phase);
            }
            TEST_CHECK(-(rz[0] - prev[0]) * flux[2] + (rz[1] - prev[1]) * flux[1] > 0);
          } else {
            phi_start = rz[2];
          }
          prev = rz;
          if (it == (xptcut_first ? range->lower[2] : range->upper[2])) {
            if (!leg) {
              memcpy(xptcut[row], rz, sizeof xptcut[row]);
            } else {
              TEST_CHECK(hypot(xptcut[row][0] - rz[0], xptcut[row][1] - rz[1]) < 1e-12);
            }
          }
          if (it == (xptcut_first ? range->upper[2] : range->lower[2])) {
            double end_z = (pf || leg) ? plate_z : tok->zmaxis;
            if (upper_pf && !leg) {
              end_z = inp.tok_grid_info.zmax_left;
              if (inp.tok_grid_info.plate_spec) {
                TEST_CHECK(rz[0] >= 0.11 && rz[0] <= 0.40);
                double plate[2];
                tok_upper_pf_inner_plate((rz[0] - 0.11) / 0.29, plate);
                end_z = plate[1];
              }
            }
            TEST_CHECK(fabs(rz[1] - end_z) < 1e-12);
            if (row == 2 || upper_pf) {
              TEST_CHECK(fabs(rz[2] - lower[1]) < 1e-11);
            }
          }
        }
      }

      // Compare the public length in metres with the independently integrated separatrix.
      double arc = gkyl_tok_geo_separatrix_arc(&inp.tok_grid_info, tok);
      TEST_CHECK(fabs(arc - length[leg][0]) < 2e-6);
      TEST_MSG("queried arc %.12g m, measured %.12g m", arc, length[leg][0]);

      // Both legs meet at the physical X-point on the separatrix.
      const double *rx = tok->use_cubics ? tok->efit->Rxpt_cubic : tok->efit->Rxpt;
      const double *zx = tok->use_cubics ? tok->efit->Zxpt_cubic : tok->efit->Zxpt;
      int null = upper_pf ? 1 : 0;
      TEST_CHECK(hypot(xptcut[0][0] - rx[null], xptcut[0][1] - zx[null]) < 1e-12);
      if (pf) {
        TEST_CHECK(upper_pf ? xptcut[2][1] > zx[null] : xptcut[2][1] < zx[null]);
      } else {
        TEST_CHECK(outer == (xptcut[2][0] > rx[null]));
      }

      // Theta-face quadrature uses intermediate flux levels distinct from all three corner rows.
      const struct gkyl_range *face = &geo->nrange_surf[2];
      for (int ip = face->lower[0]; ip <= face->upper[0]; ++ip) {
        int idx[] = {ip, face->lower[1], xptcut_first ? face->lower[2] : face->upper[2]};
        const double *rz =
          gkyl_array_cfetch(geo->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(face, idx));
        double flux[4], psi = node_coordinate(sep, inp.grid.dx[0], ip - face->lower[0], true);
        tok_test_flux_gradient(tok, rz, flux);
        TEST_CHECK(fabs(flux[0] - psi) < 1e-9);
        int k = ip - face->lower[0];
        TEST_ASSERT(k < 2 * npsi);
        if (!leg) {
          memcpy(face_xptcut[k], rz, sizeof face_xptcut[k]);
        } else {
          TEST_CHECK(hypot(rz[0] - face_xptcut[k][0], rz[1] - face_xptcut[k][1]) < 1e-11);
        }
      }

      gkyl_gk_geometry_release(geo);
      gkyl_position_map_release(inp.position_map);
      gkyl_tok_geo_release(tok);
    }

    // Each regular flux surface gives the plate leg the same share as the separatrix.
    double fraction = length[1][0] / (length[0][0] + length[1][0]);
    double theta_share = width[1] / (width[0] + width[1]);
    TEST_CHECK(fabs(theta_share - fraction) < (cocos == 3 ? 5e-9 : 5e-8));
    TEST_MSG("leg theta share %.12g, measured separatrix share %.12g", theta_share, fraction);
    for (int row = 1; row <= 2; ++row) {
      double actual = length[1][row] / (length[0][row] + length[1][row]);
      TEST_CHECK(fabs(actual - fraction) < 2e-6);
      TEST_MSG("row %d leg fraction %.12g, separatrix %.12g", row, actual, fraction);
    }
  }
}

static void
test_tok_sol_ray_placement_ho(void)
{
  tok_check_leg_ray_pair(
    GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO, true
  );
  tok_check_leg_ray_pair(
    GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO, true
  );
}

// On each branch, compare both ends of the middle block with the adjacent divertor legs.
static void
test_tok_full_dn_sol_rays_ho(void)
{
  const enum gkyl_tok_geo_type blocks[2][3] = {
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
     GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP},
    {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
     GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP}
  };
  for (int outer = 0; outer <= 1; ++outer) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      double xptcut[2][3][2], face_xptcut[2][4][2], length[3][3] = {0};
      double width[3], middle_cut[2];
      for (int block = 0; block < 3; ++block) {
        struct gkyl_gk_geometry_inp inp = {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .efit_info =
            {
              .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
              .reflect = true,
              .rz_poly_order = 2,
              .flux_poly_order = 1,
              .eqdsk_cocos_index = cocos,
            },
          .tok_grid_info =
            {
              .ftype = blocks[outer][block],
              .straight_xpt_ray = true,
              .rmin = 0.1,
              .rmax = 2.,
              .rleft = 0.2,
              .rright = 1.5,
              .rclose = outer ? 1.5 : 0.2,
              .zmin = cocos == 3 ? -1.4 : -1.35,
              .zmax = 1.4,
              .use_cubics = cocos == 3,
              .plate_spec = cocos == 3,
              .plate_func_lower = outer ? tok_outer_plate : tok_inner_plate,
              .plate_func_upper = outer ? tok_outer_upper_plate : tok_upper_pf_inner_plate,
            },
        };
        TEST_CASE_("block %d, COCOS %d", blocks[outer][block], cocos);
        struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
        double sep = tok->psisep, far = sep + tok->theta_orientation * 0.002;
        double far_fpol = tok_test_fpol(tok, far);
        double lower[] = {sep, -0.01, 0}, upper[] = {far, 0.01, 0};
        gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);
        // Each independently queried leg meets the middle block at the same theta.
        bool upward = outer == (tok->theta_orientation > 0);
        width[block] = upper[2] - lower[2];
        if (block == 0) {
          middle_cut[0] = upward ? lower[2] : upper[2];
          middle_cut[1] = upward ? upper[2] : lower[2];
        } else {
          bool cut_at_end = (block == 1) == upward;
          TEST_CHECK((cut_at_end ? upper[2] : lower[2]) == middle_cut[block - 1]);
          TEST_CHECK(fabs(fabs(cut_at_end ? lower[2] : upper[2]) - M_PI) < 2e-14);
        }
        gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 12});
        gkyl_cart_modal_serendip(&inp.basis, 3, 1);
        gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
        inp.global = inp.geo_local = inp.geo_global = inp.local;
        inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
        inp.geo_grid = inp.grid;
        inp.geo_basis = inp.basis;
        inp.position_map = gkyl_position_map_null_new();
        struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

        // Walk each physical row in increasing theta and check traversal against the COCOS 3 field.
        const struct gkyl_range *range = &geo->nrange_corn;
        for (int row = 0; row <= 2; ++row) {
          int subdivisions = tok->use_cubics ? 256 : (row == 0 ? 65536 : 4096);
          const double *prev = NULL;
          bool crossed_midplane = false;
          for (int it = range->lower[2]; it <= range->upper[2]; ++it) {
            int idx[] = {range->lower[0] + row, range->lower[1], it};
            const double *rz =
              gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(range, idx));
            double flux[4];
            tok_test_flux_gradient(tok, rz, flux);
            TEST_CHECK(fabs(flux[0] - (sep + 0.5 * row * (far - sep))) < 1e-9);
            if (prev) {
              double psi = sep + 0.5 * row * (far - sep);
              length[block][row] += tok_test_cell_arc(tok, psi, prev, rz, subdivisions);
              double mid[] = {0.5 * (rz[0] + prev[0]), 0.5 * (rz[1] + prev[1])};
              tok_test_flux_gradient(tok, mid, flux);
              TEST_CHECK(-(rz[0] - prev[0]) * flux[2] + (rz[1] - prev[1]) * flux[1] > 0);
              if (row == 2) {
                // Compare the phase between consecutive nodes on all three SOL blocks.
                double phase = tok_test_cell_phase(tok, far, far_fpol, prev, rz);
                TEST_CHECK(fabs((rz[2] - prev[2]) - phase) < 2e-5);
                TEST_MSG(
                  "theta node %d, angle increment %.12g, expected %.12g", it, rz[2] - prev[2], phase
                );
              }
              if ((rz[1] - tok->zmaxis) * (prev[1] - tok->zmaxis) <= 0) {
                crossed_midplane = true;
                TEST_CHECK(outer == (mid[0] > tok->efit->rmaxis));
                if (row == 2) {
                  tok_check_midplane_phase(tok, far, lower[1], prev, rz);
                }
              }
            }
            prev = rz;
            if (it != range->lower[2] && it != range->upper[2]) {
              continue;
            }

            // The middle block supplies the two reference cuts. Compare the legs at the same flux.
            bool high = (it == range->upper[2]) == upward;
            if (block == 0) {
              memcpy(xptcut[high][row], rz, sizeof xptcut[high][row]);
            } else if (high == (block == 1)) {
              const double *cut = xptcut[block - 1][row];
              TEST_CHECK(hypot(rz[0] - cut[0], rz[1] - cut[1]) < 1e-12);
            } else {
              double plate_z = high ? inp.tok_grid_info.zmax : inp.tok_grid_info.zmin;
              if (high && !outer && inp.tok_grid_info.plate_spec) {
                double plate[2];
                tok_upper_pf_inner_plate((rz[0] - 0.11) / 0.29, plate);
                plate_z = plate[1];
              }
              TEST_CHECK(fabs(rz[1] - plate_z) < 1e-12);
              TEST_CHECK(fabs(rz[2] - lower[1]) < 1e-10);
            }
          }
          TEST_CHECK(crossed_midplane == (block == 0));
        }

        double arc = gkyl_tok_geo_separatrix_arc(&inp.tok_grid_info, tok);
        TEST_CHECK(fabs(arc - length[block][0]) < 2e-6);
        TEST_MSG("queried arc %.12g m, measured %.12g m", arc, length[block][0]);

        // Each pair of blocks must agree at the X-point and at intermediate face fluxes.
        for (int side = 0; side < 2; ++side) {
          if (block && side != block - 1) {
            continue;
          }
          double *x = xptcut[side][0];
          const double *rx = tok->use_cubics ? tok->efit->Rxpt_cubic : tok->efit->Rxpt;
          const double *zx = tok->use_cubics ? tok->efit->Zxpt_cubic : tok->efit->Zxpt;
          TEST_CHECK(hypot(x[0] - rx[side], x[1] - zx[side]) < 1e-12);
          const struct gkyl_range *face = &geo->nrange_surf[2];
          bool last = (block ? !side : side) == upward;
          for (int ip = face->lower[0]; ip <= face->upper[0]; ++ip) {
            int idx[] = {ip, face->lower[1], last ? face->upper[2] : face->lower[2]};
            const double *rz =
              gkyl_array_cfetch(geo->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(face, idx));
            double flux[4], psi = node_coordinate(sep, inp.grid.dx[0], ip - face->lower[0], true);
            tok_test_flux_gradient(tok, rz, flux);
            TEST_CHECK(fabs(flux[0] - psi) < 1e-9);
            int k = ip - face->lower[0];
            TEST_ASSERT(k < 4);
            if (block == 0) {
              memcpy(face_xptcut[side][k], rz, sizeof face_xptcut[side][k]);
            } else {
              const double *cut = face_xptcut[side][k];
              TEST_CHECK(hypot(rz[0] - cut[0], rz[1] - cut[1]) < 1e-11);
            }
          }
        }

        gkyl_gk_geometry_release(geo);
        gkyl_position_map_release(inp.position_map);
        gkyl_tok_geo_release(tok);
      }

      // Check both leg shares against independent integrals along the entire plate-to-plate chain.
      double sep_total = length[0][0] + length[1][0] + length[2][0];
      double span = width[0] + width[1] + width[2];
      for (int block = 0; block < 3; ++block) {
        double theta_share = width[block] / span, measured = length[block][0] / sep_total;
        TEST_CHECK(fabs(theta_share - measured) < (cocos == 3 ? 5e-9 : 5e-8));
        TEST_MSG(
          "block %d theta share %.12g, measured separatrix share %.12g", block, theta_share,
          measured
        );
      }
      for (int row = 1; row <= 2; ++row) {
        double total = length[0][row] + length[1][row] + length[2][row];
        for (int leg = 1; leg <= 2; ++leg) {
          double ref = length[leg][0] / sep_total, actual = length[leg][row] / total;
          TEST_CHECK(fabs(actual - ref) < 2e-6);
          TEST_MSG(
            "outer %d COCOS %d leg %d row %d fraction %.12g, expected %.12g", outer, cocos, leg,
            row, actual, ref
          );
        }
      }
    }
  }
}

// Compare the ordered upper-turn route with a full ASDEX plate-to-plate simulation grid.
static void
test_tok_lsn_upper_trace_ho(void)
{
  enum { n = 513, ntheta = 16 };
  const double bound_r[] = {1.5, 1.55, 1.55, 1.5}, bound_z[] = {-0.1, -0.1, -0.05, -0.05};
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      // Both radial edges lie in the SOL. Also exclude the saddle from the EFIT search.
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .eqdsk_cocos_index = cocos,
            .xpt_bound_n = 4,
            .xpt_bound_R = bound_r,
            .xpt_bound_Z = bound_z,
          },
        .tok_grid_info =
          {
            .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL,
            .use_cubics = cubic,
            .rmin = 0.75,
            .rmax = 2.65,
            .rleft = 0.8,
            .rright = 2.5,
            .rclose = 2.5,
            .zmin_left = -1.2,
            .zmin_right = -1.0,
            .zmax = 1.0,
          },
      };
      TEST_CASE_("cubic %d, COCOS %d", cubic, cocos);
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
      TEST_ASSERT((cubic ? tok->efit->num_xpts_cubic : tok->efit->num_xpts) == 0);
      double lo[] = {0.16 * tok->theta_orientation, -0.01, 0},
             hi[] = {0.175 * tok->theta_orientation, 0.01, 0};
      gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lo[2], &hi[2]);
      gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){2, 1, ntheta});
      gkyl_cart_modal_serendip(&inp.basis, 3, 1);
      gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
      inp.global = inp.geo_local = inp.geo_global = inp.local;
      inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      inp.geo_basis = inp.basis;
      inp.position_map = gkyl_position_map_null_new();
      struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

      const struct gkyl_range *corn = &geo->nrange_corn;
      for (int ip = corn->lower[0]; ip <= corn->upper[0]; ++ip) {
        double psi = lo[0] + (ip - corn->lower[0]) * inp.grid.dx[0], r[n], z[n], ends[2][2];
        double zup = inp.tok_grid_info.zmax, zlo = inp.tok_grid_info.zmin_left;
        tok_core_turning_points(tok, psi, &zlo, &zup);
        for (int side = 0; side < 2; ++side) {
          double roots[16], slopes[16], gr[16], gz[16];
          ends[side][1] = side ? inp.tok_grid_info.zmin_left : inp.tok_grid_info.zmin_right;
          int nr = gkyl_tok_geo_R_psiZ(tok, psi, ends[side][1], 16, roots, slopes, gr, gz);
          TEST_ASSERT(nr > 0);
          ends[side][0] = choose_closest(side ? tok->rleft : tok->rright, roots, roots, nr);
        }
        TEST_ASSERT(tok_build_lsn_upper_trace(tok, psi, zup, n, ends[0], ends[1], r, z));
        double max_error = 0, max_z = -DBL_MAX;
        const double *previous = NULL;
        bool found_reference = false;
        for (int i = 0; i < n; ++i) {
          double flux[4];
          tok_test_flux_gradient(tok, (double[]){r[i], z[i]}, flux);
          TEST_CHECK(fabs(flux[0] - psi) < 1e-9);
          max_z = fmax(z[i], max_z);
          if (i > 0) {
            double dr = r[i] - r[i - 1], dz = z[i] - z[i - 1];
            tok_test_flux_gradient(tok, (double[]){r[i] - dr / 2, z[i] - dz / 2}, flux);
            TEST_CHECK(-dr * flux[2] + dz * flux[1] > 0);
          }
          // Compare the independent upper-turn trace with the production corner nodes.
          if (i % ((n - 1) / ntheta) == 0) {
            int idx[] = {ip, corn->lower[1], corn->lower[2] + i / ((n - 1) / ntheta)};
            const double *rz =
              gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
            max_error = fmax(max_error, hypot(rz[0] - r[i], rz[1] - z[i]));
            if (previous) {
              double dr = rz[0] - previous[0], dz = rz[1] - previous[1];
              tok_test_flux_gradient(tok, (double[]){rz[0] - dr / 2, rz[1] - dz / 2}, flux);
              TEST_CHECK(
                -dr * flux[2] + dz * flux[1] > 0.95 * hypot(dr, dz) * hypot(flux[1], flux[2])
              );
              if (rz[0] > tok->efit->rmaxis &&
                  (rz[1] - tok->zmaxis) * (previous[1] - tok->zmaxis) <= 0) {
                tok_check_midplane_phase(tok, psi, lo[1], previous, rz);
                found_reference = true;
              }
            }
            previous = rz;
          }
        }
        TEST_CHECK(found_reference);
        TEST_CHECK(fabs(max_z - zup) < 1e-4);
        TEST_CHECK(max_error < 5e-5);
        TEST_MSG("maximum distance from production corners %g m", max_error);

        // A horizontal cut through separated branches must fail the upper-turn check.
        TEST_CHECK(
          !tok_build_lsn_upper_trace(tok, psi, (zup + tok->zmaxis) / 2, n, ends[0], ends[1], r, z)
        );
      }
      tok_check_q_phase(geo);
      gkyl_gk_geometry_release(geo);
      gkyl_position_map_release(inp.position_map);
      gkyl_tok_geo_release(tok);
    }
  }
}

// The lower PF legs share an arc-fraction cut on both full-domain and half-domain grids.
static void
test_tok_pf_ray_placement_ho(void)
{
  tok_check_leg_ray_pair(GKYL_GEOMETRY_TOKAMAK_PF_LO_L, GKYL_GEOMETRY_TOKAMAK_PF_LO_R, true);
  tok_check_leg_ray_pair(GKYL_GEOMETRY_TOKAMAK_PF_LO_L, GKYL_GEOMETRY_TOKAMAK_PF_LO_R, false);
}

// Both upper legs share the cut above the upper X-point and keep their own plate as phase origin.
static void
test_tok_upper_pf_ray_placement_ho(void)
{
  tok_check_leg_ray_pair(GKYL_GEOMETRY_TOKAMAK_PF_UP_L, GKYL_GEOMETRY_TOKAMAK_PF_UP_R, false);
  tok_check_leg_ray_pair(GKYL_GEOMETRY_TOKAMAK_PF_UP_L, GKYL_GEOMETRY_TOKAMAK_PF_UP_R, true);
}

// Measure the arc between two regular neighbors by integrating many short chords.
// Hold the better-resolved coordinate fixed and solve for the other one.
static double
tok_test_cell_arc(
  const struct gkyl_tok_geo *tok, double psi, const double *start, const double *end, int count
)
{
  double dr = end[0] - start[0], dz = end[1] - start[1];
  int solve = fabs(dr) > fabs(dz) ? 1 : 0;
  double prev[2] = {start[0], start[1]}, even[2] = {start[0], start[1]};
  double fine = 0, coarse = 0;
  for (int i = 1; i <= count; ++i) {
    double f = i / (double)count, point[2] = {start[0] + f * dr, start[1] + f * dz};
    double flux[4];
    for (int iter = 0; iter < 8; ++iter) {
      tok_test_flux_gradient(tok, point, flux);
      // Near a saddle, a small flux residual can still give a large position error.
      // Keep the supplied endpoint when it is on the surface to flux tolerance.
      double dx_tol = 4 * DBL_EPSILON * fmax(1., fabs(point[solve]));
      double flux_tol = i == count ? 1e-14 : dx_tol * fabs(flux[1 + solve]);
      if (fabs(flux[0] - psi) <= flux_tol) {
        break;
      }
      point[solve] -= (flux[0] - psi) / flux[1 + solve];
    }
    TEST_CHECK(fabs(flux[0] - psi) < 1e-14);
    fine += hypot(point[0] - prev[0], point[1] - prev[1]);
    memcpy(prev, point, sizeof prev);
    if (i % 2 == 0) {
      coarse += hypot(point[0] - even[0], point[1] - even[1]);
      memcpy(even, point, sizeof even);
    }
  }
  // Remove the leading chord error from the independently sampled cell.
  return fine + (fine - coarse) / 3;
}

// Compare the separatrix cuts and the arc per radian on the three legacy LSN SOL blocks.
static void
test_tok_lsn_sol_arc_ho(void)
{
  const enum gkyl_tok_geo_type blocks[] = {
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO, GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID,
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP
  };
  enum { ntheta = 32 };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .eqdsk_cocos_index = cocos,
          },
        .tok_grid_info =
          {
            .use_cubics = cubic,
            .ftype = blocks[0],
            .rmin = .75,
            .rmax = 2.65,
            .rleft = .8,
            .rright = 2.5,
            .rclose = 2.5,
            .zmin_left = -1.2,
            .zmin_right = -1.0,
            .zmax = 1.0,
          },
      };
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
      double sep = tok->psisep, far = sep + tok->theta_orientation * 0.015;
      double rx = (cubic ? tok->efit->Rxpt_cubic : tok->efit->Rxpt)[0];
      double zx = (cubic ? tok->efit->Zxpt_cubic : tok->efit->Zxpt)[0];
      double min_speed = DBL_MAX, max_speed = 0, previous_end[2] = {0};

      for (int block = 0; block < 3; ++block) {
        TEST_CASE_("block %d cubic %d COCOS %d", block, cubic, cocos);
        inp.tok_grid_info.ftype = blocks[block];
        double lo[] = {sep, -.01, 0}, hi[] = {far, .01, 0};
        gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lo[2], &hi[2]);
        gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){1, 1, ntheta});
        gkyl_cart_modal_serendip(&inp.basis, 3, 1);
        gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
        inp.global = inp.geo_local = inp.geo_global = inp.local;
        inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
        inp.geo_grid = inp.grid;
        inp.geo_basis = inp.basis;
        inp.position_map = gkyl_position_map_null_new();
        struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

        // Walk each block from the outer towards the inner strike, including for reversed flux.
        const struct gkyl_range *corn = &geo->nrange_corn;
        // The long cells in the middle DG block cross several changes in contour slope.
        int subdivisions = block == 1 && !cubic ? 4096 : 128;
        const double *prev = NULL, *prev_sep = NULL;
        double fpol = tok_test_fpol(tok, far), fsep = tok_test_fpol(tok, sep);
        double sep_length = 0;
        bool midplane_checked = false;
        for (int i = 0; i <= ntheta; ++i) {
          int it = tok->theta_orientation > 0 ? corn->lower[2] + i : corn->upper[2] - i;
          int idx[] = {corn->upper[0], corn->lower[1], it};
          const double *rz = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
          if (prev) {
            double speed = tok_test_cell_arc(tok, far, prev, rz, subdivisions) / inp.grid.dx[2];
            min_speed = fmin(min_speed, speed);
            max_speed = fmax(max_speed, speed);
          }
          // The field-line label is fixed at the plate on a leg and at the outboard midplane in MID.
          if ((block == 0 && i == 0) || (block == 2 && i == ntheta)) {
            TEST_CHECK(fabs(rz[2] - lo[1]) < 1e-10);
          }
          if (prev) {
            const double *first = tok->theta_orientation > 0 ? prev : rz,
                         *last = first == prev ? rz : prev;
            double delta = tok_test_cell_phase(tok, far, fpol, first, last);
            TEST_CHECK(fabs(last[2] - first[2] - delta) < 2e-5);
            TEST_MSG("regular LSN phase error %.12g", last[2] - first[2] - delta);
            if (block == 1 && first[0] > tok->efit->rmaxis &&
                (first[1] - tok->zmaxis) * (last[1] - tok->zmaxis) <= 0) {
              tok_check_midplane_phase(tok, far, lo[1], first, last);
              midplane_checked = true;
            }
          }

          // Compare finite phase increments between regular nodes next to each separatrix cut.
          int sep_idx[] = {corn->lower[0], idx[1], idx[2]};
          const double *node_sep =
            gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, sep_idx));
          if (prev_sep) {
            sep_length += tok_test_cell_arc(tok, sep, prev_sep, node_sep, cubic ? 256 : 4096);
          }
          if ((block != 0 && i == 2) || (block != 2 && i == ntheta - 1)) {
            double delta =
              tok_test_cell_phase(tok, sep, fsep, prev_sep, node_sep) * tok->theta_orientation;
            TEST_CHECK(fabs(node_sep[2] - prev_sep[2] - delta) < 2e-4);
            TEST_MSG("separatrix LSN phase error %.12g", node_sep[2] - prev_sep[2] - delta);
          }
          prev_sep = node_sep;
          if (i == 0 && block > 0) {
            TEST_CHECK(hypot(rz[0] - previous_end[0], rz[1] - previous_end[1]) < 1e-10);
          }
          if (i == ntheta) {
            memcpy(previous_end, rz, sizeof previous_end);
          }
          prev = rz;

          // The two internal cuts meet the active X-point only on the separatrix.
          if ((i == 0 && block > 0) || (i == ntheta && block < 2)) {
            idx[0] = corn->lower[0];
            const double *cut =
              gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
            TEST_CHECK(hypot(cut[0] - rx, cut[1] - zx) < 1e-10);
          }
        }
        TEST_CHECK(block != 1 || midplane_checked);

        struct gkyl_tok_geo_grid_inp query = inp.tok_grid_info;
        query.straight_xpt_ray = true;
        double arc = gkyl_tok_geo_separatrix_arc(&query, tok);
        TEST_CHECK(fabs(arc - sep_length) < 2e-6);
        TEST_MSG("queried LSN arc %.12g m, measured %.12g m", arc, sep_length);
        if (block == 1) {
          query.ftype = GKYL_GEOMETRY_TOKAMAK_CORE;
          double core_arc = gkyl_gk_geometry_tok_separatrix_arc(inp.efit_info, &query);
          TEST_CHECK(fabs(core_arc - arc) < 2e-9);
          TEST_MSG("closed core %.12g m, middle SOL %.12g m", core_arc, arc);
        }

        gkyl_gk_geometry_release(geo);
        gkyl_position_map_release(inp.position_map);
      }

      // Every regular block uses the same total plate-to-plate arc to normalize theta.
      TEST_CASE_("all three blocks, cubic %d COCOS %d", cubic, cocos);
      TEST_CHECK(max_speed - min_speed < 5e-8);
      TEST_MSG("spread in poloidal arc per radian %.12g m/rad", max_speed - min_speed);
      gkyl_tok_geo_release(tok);
    }
  }
}

// Build the two sides of a radial separatrix independently and compare their common physical row.
static void
tok_check_shared_separatrix(
  const struct gkyl_gk_geometry_inp inputs[2], double flux_width, int nradial, int ntheta
)
{
  struct gk_geometry *blocks[2];
  double width[2];
  struct gkyl_position_map *position_map = gkyl_position_map_null_new();
  for (int side = 0; side < 2; ++side) {
    struct gkyl_gk_geometry_inp inp = inputs[side];
    inp.position_map = position_map;
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
    double sep = tok->psisep, gap = flux_width * tok->theta_orientation;
    double lo[] = {side ? sep : sep - gap, -.01, 0}, hi[] = {side ? sep + gap : sep, .01, 0};
    gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lo[2], &hi[2]);
    width[side] = hi[2] - lo[2];
    gkyl_tok_geo_release(tok);
    gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){nradial, 1, ntheta});
    gkyl_cart_modal_serendip(&inp.basis, 3, 1);
    gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
    inp.global = inp.geo_local = inp.geo_global = inp.local;
    inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
    inp.geo_grid = inp.grid;
    inp.geo_basis = inp.basis;
    blocks[side] = gkyl_gk_geometry_tok_new(&inp);
  }

  // At equal fractions of each block, compare the endpoints, corners and radial-face quadrature nodes.
  for (int face = 0; face < 2; ++face) {
    const struct gkyl_range *inside = face ? &blocks[0]->nrange_surf[0] : &blocks[0]->nrange_corn;
    const struct gkyl_range *sol = face ? &blocks[1]->nrange_surf[0] : &blocks[1]->nrange_corn;
    const struct gkyl_array *pos[2];
    for (int side = 0; side < 2; ++side) {
      pos[side] = face ? blocks[side]->geo_surf[0].mc2p_nodal_fd :
                         blocks[side]->geo_corn.mc2p_nodal;
    }
    TEST_ASSERT(gkyl_range_shape(inside, 2) == gkyl_range_shape(sol, 2));
    bool independent_trace = inputs[0].tok_grid_info.relaxed_xptcut ||
                             inputs[1].tok_grid_info.relaxed_xptcut;
    double max_rz = 0, max_phi = 0;
    for (int it = 0; it < gkyl_range_shape(inside, 2); ++it) {
      int ic[] = {inside->upper[0], inside->lower[1], inside->lower[2] + it};
      int is[] = {sol->lower[0], sol->lower[1], sol->lower[2] + it};
      long lc = gkyl_range_idx(inside, ic), ls = gkyl_range_idx(sol, is);
      const double *a = gkyl_array_cfetch(pos[0], lc), *b = gkyl_array_cfetch(pos[1], ls);
      for (int k = 0; k < 3; ++k) {
        TEST_ASSERT(gkyl_is_dfinite(a[k]) && gkyl_is_dfinite(b[k]));
      }
      max_rz = fmax(max_rz, hypot(a[0] - b[0], a[1] - b[1]));
      // Phase is singular at the exact saddle. Independent traces need only
      // agree at regular nodes; positions at the saddle are still checked.
      bool singular_endpoint = independent_trace &&
                               inputs[0].tok_grid_info.ftype == GKYL_GEOMETRY_TOKAMAK_CORE &&
                               !face && (it == 0 || it == gkyl_range_shape(inside, 2) - 1);
      if (!singular_endpoint) {
        max_phi = fmax(max_phi, fabs(a[2] - b[2]));
      }

      // Each block has its own theta span. Compare the signed tangent per unit block fraction.
      if (face) {
        const double *tc = gkyl_array_cfetch(blocks[0]->geo_surf[0].ddtheta_nodal, lc);
        const double *ts = gkyl_array_cfetch(blocks[1]->geo_surf[0].ddtheta_nodal, ls);
        double inner_speed = hypot(tc[0], tc[1]), sol_speed = hypot(ts[0], ts[1]);
        TEST_ASSERT(inner_speed > 0 && sol_speed > 0);
        // Position and tangent magnitude must use the same measured arc law.
        TEST_CHECK(fabs(inner_speed * width[0] / (sol_speed * width[1]) - 1) < 1e-7);
        TEST_MSG("arc speed ratio error %.12g", inner_speed * width[0] / (sol_speed * width[1]) - 1);
        // Small position differences between independent DG traces are
        // amplified in the toroidal tangent near the saddle.
        double tangent_tol = independent_trace && !inputs[0].tok_grid_info.use_cubics ? 1e-9 :
                                                                                        1e-10;
        for (int k = 0; k < 3; ++k) {
          double component = tc[k] / inner_speed, other = ts[k] / sol_speed;
          TEST_CHECK(fabs(component - other) < tangent_tol * fmax(1., fabs(component)));
          TEST_MSG(
            "theta station %d, component %d per unit arc: %.12g and %.12g", it, k, component, other
          );
        }
      }
    }
    // Independent optional and ordinary traces agree within their contour
    // quadrature accuracy; identical tracing paths retain the tighter check.
    TEST_CHECK(max_rz < (independent_trace ? 1e-10 : 1e-12));
    TEST_MSG("face %d: largest R-Z gap %.12g m", face, max_rz);
    TEST_CHECK(max_phi < (independent_trace ? 1e-9 : 1e-10));
    TEST_MSG("face %d: largest unwrapped phase gap %.12g rad", face, max_phi);
  }
  for (int side = 0; side < 2; ++side) {
    gkyl_gk_geometry_release(blocks[side]);
  }
  gkyl_position_map_release(position_map);
}

// Compare the two independently constructed sides of the radial core/middle-SOL interface.
static void
test_tok_lsn_shared_separatrix_ho(void)
{
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .eqdsk_cocos_index = cocos,
          },
        .tok_grid_info =
          {
            .use_cubics = cubic,
            .rmin = .75,
            .rmax = 2.65,
            .rleft = .8,
            .rright = 2.5,
            .rclose = 2.5,
            .zmin_right = -1.0,
            .zmin_left = -1.2,
          },
      };
      TEST_CASE_("cubic %d COCOS %d", cubic, cocos);
      struct gkyl_gk_geometry_inp pair[] = {inp, inp};
      pair[0].tok_grid_info.ftype = GKYL_GEOMETRY_TOKAMAK_CORE;
      pair[0].tok_grid_info.straight_xpt_ray = true;
      pair[1].tok_grid_info.ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID;
      // Each block can bracket the same upper turn at a different height.
      pair[0].tok_grid_info.zmax = 1.0;
      pair[1].tok_grid_info.zmax = 1.04;
      tok_check_shared_separatrix(pair, .015, 1, 24);

      // Optional redistribution must also agree between its logical stations,
      // including radial-face Gauss nodes at two parallel resolutions. Test
      // both cubic flux and DG flux with cell-face derivative discontinuities.
      pair[0].tok_grid_info.relaxed_xptcut = true;
      for (int nt = 8; nt <= 16; nt *= 2) {
        tok_check_shared_separatrix(pair, .015, 1, nt);
      }
    }
  }
}

// Compare the shared core/SOL and private-flux/SOL segments on each branch.
static void
tok_check_dn_shared_separatrices(bool half)
{
  const enum gkyl_tok_geo_type interfaces[][2] = {
    {GKYL_GEOMETRY_TOKAMAK_CORE_R, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID},
    {GKYL_GEOMETRY_TOKAMAK_CORE_L, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID},
    {GKYL_GEOMETRY_TOKAMAK_PF_LO_R, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO},
    {GKYL_GEOMETRY_TOKAMAK_PF_LO_L, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO},
    {GKYL_GEOMETRY_TOKAMAK_PF_UP_R, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP},
    {GKYL_GEOMETRY_TOKAMAK_PF_UP_L, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP}
  };
  for (int pair_idx = 0; pair_idx < (half ? 4 : 6); ++pair_idx) {
    bool middle = pair_idx < 2, outer = pair_idx % 2 == 0;
    for (int cubic = 0; cubic <= 1; ++cubic) {
      for (int cocos = 1; cocos <= 3; cocos += 2) {
        struct gkyl_gk_geometry_inp inp = {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .efit_info =
            {
              .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
              .reflect = true,
              .rz_poly_order = 2,
              .flux_poly_order = 1,
              .eqdsk_cocos_index = cocos,
            },
          .tok_grid_info =
            {
              .half_domain = half,
              .use_cubics = cubic,
              .rmin = .1,
              .rmax = 2.,
              .rleft = .2,
              .rright = 1.5,
              .rclose = outer ? 1.5 : .2,
              .zmin = -1.4,
              .zmax = 1.4,
              .zmin_left = -1.4,
              .zmin_right = -1.4,
              .zmax_left = 1.4,
              .zmax_right = 1.4,
            },
        };
        TEST_CASE_(
          "blocks %d/%d, cubic %d COCOS %d", interfaces[pair_idx][0], interfaces[pair_idx][1],
          cubic, cocos
        );
        struct gkyl_gk_geometry_inp pair[] = {inp, inp};
        pair[0].tok_grid_info.ftype = interfaces[pair_idx][0];
        pair[1].tok_grid_info.ftype = interfaces[pair_idx][1];
        if (middle) {
          pair[0].tok_grid_info.zmax = 0.;
        }
        // Use prescribed strike points for the cubic divertor legs, including a sloped upper plate.
        if (!half && !middle && cubic) {
          bool upper = pair_idx >= 4;
          pair[0].tok_grid_info.plate_spec = pair[1].tok_grid_info.plate_spec = true;
          pair[0].tok_grid_info.plate_func_lower = upper ? tok_upper_pf_inner_plate :
                                                           tok_outer_plate;
          pair[0].tok_grid_info.plate_func_upper = upper ? tok_outer_upper_plate : tok_inner_plate;
          pair[1].tok_grid_info.plate_func_lower = outer ? tok_outer_plate : tok_inner_plate;
          pair[1].tok_grid_info.plate_func_upper = outer ? tok_outer_upper_plate :
                                                           tok_upper_pf_inner_plate;
        }
        // Swap which neighbor uses straight rays when reversing the flux.
        pair[0].tok_grid_info.straight_xpt_ray = cocos == 1;
        pair[1].tok_grid_info.straight_xpt_ray = cocos == 3;
        tok_check_shared_separatrix(pair, half ? .001 : .002, 1, 8);
        // Refining this narrow upper inboard DG block samples the radial-face arc regression.
        if (pair[1].tok_grid_info.ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP && !cubic) {
          tok_check_shared_separatrix(pair, .001, 4, 8);
        }
      }
    }
  }
}

static void
test_tok_half_dn_shared_separatrix_ho(void)
{
  tok_check_dn_shared_separatrices(true);
}

static void
test_tok_full_dn_shared_separatrix_ho(void)
{
  tok_check_dn_shared_separatrices(false);
}

// Follow a complete core circuit and compare its two copies of the straight-ray X-point cut.
static void
test_tok_lsn_core_xptcut_ho(void)
{
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .eqdsk_cocos_index = cocos,
          },
        .tok_grid_info =
          {
            .ftype = GKYL_GEOMETRY_TOKAMAK_CORE,
            .straight_xpt_ray = true,
            .use_cubics = cubic,
            .rmin = 0.75,
            .rmax = 2.65,
            .rleft = 0.8,
            .rright = 2.5,
            .rclose = 2.5,
            .zmax = 1.0,
          },
      };
      TEST_CASE_("cubic %d, COCOS %d", cubic, cocos);
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
      TEST_ASSERT((cubic ? tok->efit->num_xpts_cubic : tok->efit->num_xpts) == 1);
      double far = tok->efit->simag + 0.65 * (tok->psisep - tok->efit->simag);
      double lo[] = {far, -0.01, 0}, hi[] = {tok->psisep, 0.01, 0};
      gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lo[2], &hi[2]);
      gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){2, 1, 64});
      gkyl_cart_modal_serendip(&inp.basis, 3, 1);
      gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
      inp.global = inp.geo_local = inp.geo_global = inp.local;
      inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      inp.geo_basis = inp.basis;
      inp.position_map = gkyl_position_map_null_new();
      struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

      // The lower ray fixes both ends of every row, including the saddle on the separatrix.
      double zlo = (cubic ? tok->efit->Zxpt_cubic : tok->efit->Zxpt)[0],
             zup = inp.tok_grid_info.zmax;
      tok_core_turning_points(tok, far, &zlo, &zup);
      struct tok_core_ray ray;
      TEST_ASSERT(tok_init_core_ray(tok, false, far, zlo, zup, &ray));
      const struct gkyl_range *corn = &geo->nrange_corn;
      for (int ip = corn->lower[0]; ip <= corn->upper[0]; ++ip) {
        bool regular = ip < corn->upper[0];
        double psi = regular ? far + (ip - corn->lower[0]) * inp.grid.dx[0] : tok->psisep;
        double end[2], winding = 0, phase = 0, phi0 = 0;
        TEST_ASSERT(tok_core_ray_endpoint(tok, &ray, psi, end));
        const double *prev = NULL;
        bool found_reference = false;
        double min_arc = DBL_MAX, max_arc = 0;
        for (int it = corn->lower[2]; it <= corn->upper[2]; ++it) {
          int idx[] = {ip, corn->lower[1], it};
          const double *rz = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
          double flux[4];
          tok_test_flux_gradient(tok, rz, flux);
          TEST_CHECK(fabs(flux[0] - psi) < 1e-9);
          if (!prev || it == corn->upper[2]) {
            TEST_CHECK(hypot(rz[0] - end[0], rz[1] - end[1]) < 1e-10);
          }
          if (prev) {
            double dr = rz[0] - prev[0], dz = rz[1] - prev[1];
            double x = prev[0] - tok->efit->rmaxis, y = prev[1] - tok->zmaxis;
            winding += atan2(x * dz - y * dr, x * (x + dr) + y * (y + dz));
            double mid[] = {rz[0] - dr / 2, rz[1] - dz / 2};
            tok_test_flux_gradient(tok, mid, flux);
            TEST_CHECK(-dr * flux[2] + dz * flux[1] > 0);
            if (regular) {
              double arc = tok_test_cell_arc(tok, psi, prev, rz, 128);
              min_arc = fmin(min_arc, arc);
              max_arc = fmax(max_arc, arc);
              // Integrate through both turns and recover the label at the outboard crossing.
              phase += tok_test_cell_phase(tok, psi, tok_test_fpol(tok, psi), prev, rz);
              TEST_CHECK(fabs(rz[2] - phi0 - phase) < 2e-5);
              TEST_MSG(
                "row %d station %d: phase %.12g, expected %.12g", ip, it, rz[2] - phi0, phase
              );
              if (mid[0] > tok->efit->rmaxis && y * (y + dz) <= 0) {
                tok_check_midplane_phase(tok, psi, lo[1], prev, rz);
                found_reference = true;
              }
            }
          } else {
            phi0 = rz[2];
          }
          prev = rz;
        }
        TEST_CHECK(fabs(winding - tok->theta_orientation * 2 * M_PI) < 1e-10);
        TEST_CHECK(!regular || found_reference);
        if (regular) {
          // Uniform theta cells cover equal poloidal arcs even across the two turns.
          TEST_CHECK(max_arc - min_arc < 1e-8);
          TEST_MSG("row %d, spread in poloidal cell length %.12g m", ip, max_arc - min_arc);
        }
      }

      // The X-point cut winding at the face quadrature fluxes must reproduce the signed safety factor.
      tok_check_q_phase(geo);
      if (cubic && cocos == 1) {
        // Cropping theta must preserve the phase on the overlapping part of each full circuit.
        int trim = 8;
        lo[2] += trim * inp.grid.dx[2];
        hi[2] -= trim * inp.grid.dx[2];
        gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){2, 1, 64 - 2 * trim});
        gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
        inp.global = inp.geo_local = inp.geo_global = inp.local;
        inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
        inp.geo_grid = inp.grid;
        struct gk_geometry *crop = gkyl_gk_geometry_tok_new(&inp);
        double error = 0;
        compare_nodes(
          crop->geo_corn.mc2p_nodal, geo->geo_corn.mc2p_nodal, &crop->nrange_corn, corn, 2, trim,
          &error, "cropped closed-core corners"
        );
        TEST_CHECK(error < 1e-9);
        gkyl_gk_geometry_release(crop);
      }

      gkyl_gk_geometry_release(geo);
      gkyl_position_map_release(inp.position_map);
      gkyl_tok_geo_release(tok);
    }
  }
}

// Check split-core arc shares, the periodic cuts, and the local COCOS 3 field.
static void
test_tok_core_ray_placement_ho(void)
{
  for (int c = 0; c < 5; ++c) {
    bool right = c % 2 == 0, half = c >= 2;
    struct gkyl_gk_geometry_inp inp = {
      .geometry_id = GKYL_GEOMETRY_TOKAMAK,
      .efit_info =
        {
          .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .reflect = true,
          .eqdsk_cocos_index = (c == 1 || c == 2) ? 1 : 3,
        },
      .tok_grid_info =
        {
          .ftype = right ? GKYL_GEOMETRY_TOKAMAK_CORE_R : GKYL_GEOMETRY_TOKAMAK_CORE_L,
          .half_domain = half,
          .use_cubics = c != 3,
          .rmin = 0.1,
          .rmax = 2.,
          .rleft = 0.2,
          .rright = 1.5,
          .rclose = right ? 1.5 : 0.2,
          .straight_core_xpt_ray = c != 2,
          .straight_xpt_ray = c == 2,
        },
    };
    // The lower half of an unreflected single-null core has a different share from the full loop.
    if (c == 4) {
      strcpy(inp.efit_info.filepath, "gyrokinetic/data/eqdsk/asdex.geqdsk");
      inp.efit_info.reflect = false;
      inp.tok_grid_info.rmin = inp.tok_grid_info.rleft = 0.8;
      inp.tok_grid_info.rmax = inp.tok_grid_info.rright = inp.tok_grid_info.rclose = 2.5;
      inp.tok_grid_info.zmax = 1.0;
    }
    TEST_CASE_(
      "%s CORE_%s, half domain %d, COCOS %d", inp.efit_info.filepath, right ? "R" : "L", half,
      inp.efit_info.eqdsk_cocos_index
    );
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
    double lower[] = {0, -0.01, 0}, upper[] = {1, 0.01, 0};
    gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);
    gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 16});
    gkyl_cart_modal_serendip(&inp.basis, 3, 1);
    gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
    inp.global = inp.geo_local = inp.geo_global = inp.local;
    inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
    inp.geo_grid = inp.grid;
    inp.geo_basis = inp.basis;

    // Map the logical radial edges to physical flux, exchanging the far edge between cases.
    double span = tok->psisep - tok->efit->simag, far = tok->efit->simag + 0.5 * span;
    double near = c == 0 ? tok->efit->simag + 0.95 * span : tok->psisep;
    struct quadratic_map_ctx radial = {fmin(near, far), fabs(near - far), 0};
    struct gkyl_position_map_inp map = {
      .id = GKYL_PMAP_USER_INPUT,
      .maps = {quadratic_map},
      .ctxs = {&radial},
    };
    inp.position_map = gkyl_position_map_new(
      map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
    );
    struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

    const double *zx = tok->use_cubics ? tok->efit->Zxpt_cubic : tok->efit->Zxpt;
    double zl = zx[0], zu = inp.tok_grid_info.zmax ? inp.tok_grid_info.zmax : zx[1];
    tok_core_turning_points(tok, far, &zl, &zu);
    struct tok_core_ray rays[2];
    TEST_ASSERT(tok_init_core_ray(tok, false, far, zl, zu, &rays[0]));
    if (!half) {
      TEST_ASSERT(tok_init_core_ray(tok, true, far, zl, zu, &rays[1]));
    }

    // Build the other branch independently with the same mapped radial grid.
    struct gkyl_gk_geometry_inp peer = inp;
    peer.tok_grid_info.ftype = right ? GKYL_GEOMETRY_TOKAMAK_CORE_L : GKYL_GEOMETRY_TOKAMAK_CORE_R;
    peer.tok_grid_info.rclose = right ? peer.tok_grid_info.rleft : peer.tok_grid_info.rright;
    double plo[] = {0, lower[1], 0}, phi[] = {1, upper[1], 0};
    gkyl_tok_geo_set_extent(&peer.tok_grid_info, tok, &plo[2], &phi[2]);
    gkyl_rect_grid_init(&peer.grid, 3, plo, phi, inp.grid.cells);
    peer.geo_grid = peer.grid;
    struct gk_geometry *neighbor = gkyl_gk_geometry_tok_new(&peer);

    if (!half) {
      // Independent polar-angle integration on the represented cubic field,
      // split at all equilibrium cell faces (checkpoint 6.3). Rows correspond
      // to this test's two radial cells and their two Gauss nodes.
      const double reference_q[2][4] = {
        {-2.184135287873901, -2.7642961433791347, -3.479344762299166, -5.510326948709451},
        {6.99268461516957, 3.802084562444309, 2.8855869213383953, 2.2022261788738557}
      };
      const struct gk_geometry *blocks[] = {geo, neighbor};
      for (int cell = 0; cell < 2; ++cell) {
        for (int node = 0; node < 2; ++node) {
          double phase = 0, qvalues[2];
          for (int block = 0; block < 2; ++block) {
            const struct gk_geometry *geometry = blocks[block];
            const struct gkyl_range *faces = &geometry->nrange_surf[2];
            int idx[] = {faces->lower[0] + 2 * cell + node, faces->lower[1], faces->lower[2]};
            const double *low =
              gkyl_array_cfetch(geometry->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(faces, idx));
            idx[2] = faces->upper[2];
            const double *high =
              gkyl_array_cfetch(geometry->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(faces, idx));
            phase += high[2] - low[2];

            int cell_idx[] = {
              geometry->local.lower[0] + cell, geometry->local.lower[1], geometry->local.lower[2]
            };
            const double *coeff = gkyl_array_cfetch(
              geometry->geo_int.qprofile, gkyl_range_idx(&geometry->local, cell_idx)
            );
            double eta[] = {(2 * node - 1) / sqrt(3.0), 0, 0};
            qvalues[block] = geometry->basis.eval_expand(eta, coeff);
            TEST_CHECK(fabs(qvalues[block] - reference_q[c][2 * cell + node]) < 1e-8);
          }
          double winding_q = tok->theta_orientation * phase / (2 * M_PI);
          TEST_CHECK(fabs(qvalues[0] - qvalues[1]) < 1e-12);
          TEST_CHECK(fabs(qvalues[0] - winding_q) < 1e-8);
          TEST_MSG("stored q %.12g, full-loop winding %.12g", qvalues[0], winding_q);
        }
      }
    }

    // Both branches share one poloidal scale. The lower X-point stays at the periodic wrap.
    double width = upper[2] - lower[2], span_theta = width + (phi[2] - plo[2]);
    bool starts_at_wrap = right == (tok->theta_orientation > 0);
    TEST_CHECK(fabs(span_theta - (half ? M_PI : 2 * M_PI)) < 5e-14);
    TEST_CHECK(
      fabs((starts_at_wrap ? lower[2] : upper[2]) - (starts_at_wrap ? -M_PI : M_PI)) < 2e-14
    );
    if (!half) {
      TEST_CHECK((starts_at_wrap ? upper[2] : phi[2]) == (starts_at_wrap ? plo[2] : lower[2]));
    }

    const struct gkyl_range *corn = &geo->nrange_corn;
    double fraction[3];
    for (int row = 0; row < 3; ++row) {
      int ip = corn->lower[0] + row;
      double x = row * inp.grid.dx[0], psi;
      quadratic_map(0, &x, &psi, &radial);
      double length[2] = {0}, slide[2] = {0};
      // Sum the signed phase changes from both midplane origins around a regular full loop.
      bool circuit = !half && psi != tok->psisep;
      double winding = 0, integral = 0, fpol = tok_test_fpol(tok, psi);
      const struct gk_geometry *blocks[] = {geo, neighbor};
      for (int block = 0; block < 2; ++block) {
        const struct gkyl_array *nodes = blocks[block]->geo_corn.mc2p_nodal;
        const double *prev = NULL;
        for (int it = corn->lower[2]; it <= corn->upper[2]; ++it) {
          int idx[] = {ip, corn->lower[1], it};
          const double *pos = gkyl_array_cfetch(nodes, gkyl_range_idx(corn, idx));
          if (prev) {
            length[block] += tok_test_cell_arc(tok, psi, prev, pos, tok->use_cubics ? 256 : 4096);
            if (circuit) {
              winding += pos[2] - prev[2];
              integral += tok_test_cell_phase(tok, psi, fpol, prev, pos);
            }
          }
          prev = pos;
        }
      }
      if (psi == tok->psisep) {
        double arc = gkyl_tok_geo_separatrix_arc(&inp.tok_grid_info, tok);
        TEST_CHECK(fabs(arc - length[0]) < 2e-6);
        TEST_MSG("queried core arc %.12g m, measured %.12g m", arc, length[0]);
      }
      if (circuit) {
        TEST_CHECK(fabs(winding - integral) < 2e-5);
        TEST_MSG("full split-core winding %.12g, contour integral %.12g", winding, integral);
      }
      fraction[row] = length[0] / (length[0] + length[1]);
      TEST_CHECK(fabs(width / span_theta - fraction[row]) < 5e-9);
      TEST_MSG(
        "row %d theta share %.12g, measured arc share %.12g", row, width / span_theta, fraction[row]
      );

      // On a full loop the two cuts move equal arc distances in opposite directions.
      for (int e = 0; e < 2; ++e) {
        int idx[] = {ip, corn->lower[1], e ? corn->upper[2] : corn->lower[2]};
        const double *pos = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
        bool lower_ray = (e == 0) == (right == (tok->theta_orientation > 0));
        if (half && !lower_ray) {
          TEST_CHECK(fabs(pos[1] - tok->zmaxis) < 1e-12);
          continue;
        }
        idx[2] = e ? corn->lower[2] : corn->upper[2];
        const double *match =
          gkyl_array_cfetch(neighbor->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
        TEST_CHECK(hypot(pos[0] - match[0], pos[1] - match[1]) < 1e-10);
        double end[2];
        TEST_ASSERT(tok_core_ray_endpoint(tok, &rays[!lower_ray], psi, end));
        if (psi == tok->psisep) {
          TEST_CHECK(hypot(pos[0] - end[0], pos[1] - end[1]) < 1e-10);
        } else if (!half) {
          double grad[4];
          tok_test_flux_gradient(tok, end, grad);
          double direction = -(pos[0] - end[0]) * grad[2] + (pos[1] - end[1]) * grad[1];
          slide[e] = copysign(tok_test_cell_arc(tok, psi, end, pos, 1024), direction);
        }
      }
      TEST_CHECK(fabs(slide[0] + slide[1]) < 2e-6);
    }
    // Even the cropped radial case, which excludes the separatrix, has a constant block share.
    for (int row = 1; row < 3; ++row) {
      TEST_CHECK(fabs(fraction[row] - fraction[0]) < 2e-6);
      TEST_MSG("row %d fraction %.12g, first row %.12g", row, fraction[row], fraction[0]);
    }
    // The two mappings must meet at the intermediate fluxes used by the theta-face quadrature.
    const struct gkyl_range *face = &geo->nrange_surf[2];
    for (int e = 0; e < 2; ++e) {
      if (half && ((e == 0) != (right == (tok->theta_orientation > 0)))) {
        continue;
      }
      for (int ip = face->lower[0]; ip <= face->upper[0]; ++ip) {
        int idx[] = {ip, face->lower[1], e ? face->upper[2] : face->lower[2]};
        const double *pos =
          gkyl_array_cfetch(geo->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(face, idx));
        idx[2] = e ? face->lower[2] : face->upper[2];
        const double *match =
          gkyl_array_cfetch(neighbor->geo_surf[2].mc2p_nodal_fd, gkyl_range_idx(face, idx));
        TEST_CHECK(hypot(pos[0] - match[0], pos[1] - match[1]) < 1e-10);
      }
    }
    gkyl_gk_geometry_release(neighbor);

    // Check each far-row angle against an independent integral through the two ray cuts.
    double fpol = tok_test_fpol(tok, far);
    int idx[] = {far < near ? corn->lower[0] : corn->upper[0], corn->lower[1], corn->lower[2]};
    const double *prev = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
    bool found_reference = false;
    for (++idx[2]; idx[2] <= corn->upper[2]; ++idx[2]) {
      const double *node = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
      double mid[] = {0.5 * (prev[0] + node[0]), 0.5 * (prev[1] + node[1])}, flux[4];
      tok_test_flux_gradient(tok, mid, flux);
      double dr = node[0] - prev[0], dz = node[1] - prev[1];
      TEST_CHECK(-dr * flux[2] + dz * flux[1] > 0.98 * hypot(dr, dz) * hypot(flux[1], flux[2]));
      double phase = tok_test_cell_phase(tok, far, fpol, prev, node);
      TEST_CHECK(fabs((node[2] - prev[2]) - phase) < 2e-5);
      TEST_MSG("theta %d: phase increment %.12g, expected %.12g", idx[2], node[2] - prev[2], phase);
      if ((node[1] - tok->zmaxis) * (prev[1] - tok->zmaxis) <= 0) {
        tok_check_midplane_phase(tok, far, lower[1], prev, node);
        found_reference = true;
      }
      prev = node;
    }
    TEST_CHECK(found_reference);

    // Volume and all three face orientations must use the same mapped flux and field direction.
    for (int dir = -1; dir < 3; ++dir) {
      const struct gkyl_range *range = dir < 0 ? &geo->nrange_int : &geo->nrange_surf[dir];
      const struct gkyl_array *pos = dir < 0 ? geo->geo_int.mc2p_nodal :
                                               geo->geo_surf[dir].mc2p_nodal_fd;
      const struct gkyl_array *tan = dir < 0 ? geo->geo_int.ddtheta_nodal :
                                               geo->geo_surf[dir].ddtheta_nodal;
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, range);
      while (gkyl_range_iter_next(&it)) {
        long loc = gkyl_range_idx(range, it.idx);
        const double *rz = gkyl_array_cfetch(pos, loc), *t = gkyl_array_cfetch(tan, loc);
        double flux[4], psi,
          x = node_coordinate(0, inp.grid.dx[0], it.idx[0] - range->lower[0], dir != 0);
        quadratic_map(0, &x, &psi, &radial);
        tok_test_flux_gradient(tok, rz, flux);
        // On both radial ends, compare the stored J and pitch with the independent EFIT field.
        if (dir == 0 && (it.idx[0] == range->lower[0] || it.idx[0] == range->upper[0])) {
          double grad = hypot(flux[1], flux[2]), fpol = tok_test_fpol(tok, psi);
          double speed = hypot(t[0], t[1]), pitch = speed * fpol / (rz[0] * grad);
          double bmag = hypot(grad, fpol) / rz[0];
          const double *jac = gkyl_array_cfetch(geo->geo_surf[dir].jacobgeo_nodal, loc);
          const double *g = gkyl_array_cfetch(geo->geo_surf[dir].g_ij_nodal, loc);
          TEST_CHECK(fabs(jac[0] * bmag / (radial.scale * hypot(speed, rz[0] * pitch)) - 1) < 1e-9);
          TEST_CHECK(fabs(g[4] / (rz[0] * rz[0]) - pitch) < 1e-9 * fmax(1., fabs(pitch)));
        }
        if (it.idx[0] == range->lower[0] + 1 && it.idx[1] == range->lower[1] &&
            it.idx[2] == range->lower[2] + 2) {
          // Check arc spacing at the actual Gauss or face abscissae on this flux surface.
          int idx[] = {it.idx[0], it.idx[1], it.idx[2] - 1};
          const double *before = gkyl_array_cfetch(pos, gkyl_range_idx(range, idx));
          idx[2] += 2;
          const double *after = gkyl_array_cfetch(pos, gkyl_range_idx(range, idx));
          double a = tok_test_cell_arc(tok, psi, before, rz, 1024);
          double b = tok_test_cell_arc(tok, psi, rz, after, 1024);
          double t0 = node_coordinate(0, 1, 1, dir != 2), t1 = node_coordinate(0, 1, 2, dir != 2);
          double t2 = node_coordinate(0, 1, 3, dir != 2);
          TEST_CHECK(fabs(a / (a + b) - (t1 - t0) / (t2 - t0)) < 2e-5);
        }
        TEST_CHECK(fabs(flux[0] - psi) < 1e-9);
        TEST_CHECK(gkyl_is_dfinite(rz[2]) && gkyl_is_dfinite(t[2]));
        TEST_CHECK(
          -t[0] * flux[2] + t[1] * flux[1] > 0.99999 * hypot(t[0], t[1]) * hypot(flux[1], flux[2])
        );
      }
    }

    if (c == 1) {
      // Cropping a full-domain block must retain the coincident physical nodes, including on the LCFS.
      lower[2] += 4 * inp.grid.dx[2];
      upper[2] -= 4 * inp.grid.dx[2];
      gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 8});
      gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
      inp.global = inp.geo_local = inp.geo_global = inp.local;
      inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      struct gk_geometry *crop = gkyl_gk_geometry_tok_new(&inp);
      double error = 0;
      compare_nodes(
        crop->geo_corn.mc2p_nodal, geo->geo_corn.mc2p_nodal, &crop->nrange_corn, corn, 2, 4, &error,
        "cropped split-core corners"
      );
      TEST_CHECK(error < 1e-10);
      gkyl_gk_geometry_release(crop);
    }

    gkyl_gk_geometry_release(geo);
    gkyl_position_map_release(inp.position_map);
    gkyl_tok_geo_release(tok);
  }
}

/**
 * Compare physical nodes and tangents after theta relabeling and cropping.
 *
 * @param optional Exercise the optional legacy SOL map instead of main's block cases.
 */
static void
tok_check_block_relative_theta(bool optional)
{
  // Optional maps cover full and half SOL blocks, with and without straight rays.
  // Ordered traces use cubic flux; the legacy path also retains DG coverage.
  for (int block = 0; block < (optional ? 2 : 5); ++block) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      for (int ray = 0; ray <= 1; ++ray) {
        TEST_CASE_("block %d, COCOS %d, straight ray %d", block, cocos, ray);
        struct gkyl_gk_geometry_inp inp = {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .efit_info =
            {
              .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
              .rz_poly_order = 2,
              .flux_poly_order = 1,
              .reflect = true,
              .eqdsk_cocos_index = cocos,
            },
          .tok_grid_info =
            {
              .ftype = optional || block == 0 ?
                         GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID :
                         (block % 2 ? GKYL_GEOMETRY_TOKAMAK_CORE_R : GKYL_GEOMETRY_TOKAMAK_CORE_L),
              .half_domain = optional ? block == 1 : block > 2,
              .straight_xpt_ray = ray,
              .extend_to_limiter = optional,
              .rmin = 0.1,
              .rmax = 2.,
              .rleft = 0.2,
              .rright = 1.5,
              .rclose = 1.5,
              .zmin = -1.4,
              .zmax = 1.4,
              .use_cubics = cocos == 3 || (optional && ray),
            },
        };
        struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
        double lo[] = {tok->psisep, -0.01, 0},
               hi[] = {tok->psisep + tok->theta_orientation * 0.002, 0.01, 0};
        // Keep core rows inside the separatrix so the phase is finite at every sampled node.
        if (block && !optional) {
          lo[0] = tok->psisep - tok->theta_orientation * 0.004;
          hi[0] = tok->psisep - tok->theta_orientation * 0.002;
          inp.tok_grid_info.zmin = inp.tok_grid_info.zmax = 0;
        }
        gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lo[2], &hi[2]);
        gkyl_tok_geo_release(tok);
        gkyl_cart_modal_serendip(&inp.basis, 3, 1);

        // Give the same physical arc half as much computational theta, with a shifted origin.
        double width = hi[2] - lo[2];
        struct gk_geometry *geom[3];
        struct gkyl_position_map_inp map = {
          .id = cocos == 1 ? GKYL_PMAP_USER_INPUT_W_DERIVATIVE : GKYL_PMAP_XPT_COMPRESSION,
          .compression_factor = 0.8,
        };
        for (int i = 0; i < 3; ++i) {
          if (i == 1) {
            lo[2] += 2 * width;
            hi[2] = lo[2] + width / 2;
            inp.tok_grid_info.block_theta_lo = lo[2];
            inp.tok_grid_info.block_theta_up = hi[2];
          } else if (i == 2) {
            // Crop one cell from each end of the relabeled grid, keeping its full-block bounds.
            lo[2] += inp.grid.dx[2];
            hi[2] -= inp.grid.dx[2];
          }
          // Odd cell counts keep optional DG face samples off the reflected midplane,
          // where the two one-sided DG gradients need not coincide.
          int ntheta = (optional ? 7 : 6) - (i == 2 ? 2 : 0);
          gkyl_rect_grid_init(&inp.grid, 3, lo, hi, (int[]){1, 1, ntheta});
          gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
          inp.global = inp.geo_local = inp.geo_global = inp.local;
          inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
          inp.geo_grid = inp.grid;
          inp.geo_basis = inp.basis;
          // Exercise the position-map chain rule as well as uniform theta.
          inp.position_map = gkyl_position_map_new(
            map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
          );
          geom[i] = gkyl_gk_geometry_tok_new(&inp);
          gkyl_position_map_release(inp.position_map);
        }

        // Near a DG turning point, the 1e-10 m arc inversion tolerance is amplified
        // in the toroidal phase and tangent. Allow that accuracy in the core comparison.
        bool legacy_half_core = block > 2 && cocos == 1 && !ray;
        double tolerance = !optional && block && !inp.tok_grid_info.use_cubics ? 1e-6 : 1e-8;
        double tangent_tol = legacy_half_core ? 4e-6 : tolerance;
        double phase_tol = legacy_half_core ? 1e-4 : tolerance;
        // Corners, volume nodes and all face directions must retain R, Z and unwrapped phase.
        double error = 0;
        compare_nodes(
          geom[1]->geo_corn.mc2p_nodal, geom[0]->geo_corn.mc2p_nodal, &geom[1]->nrange_corn,
          &geom[0]->nrange_corn, 2, 0, &error, "relabeled corners"
        );
        compare_nodes(
          geom[2]->geo_corn.mc2p_nodal, geom[1]->geo_corn.mc2p_nodal, &geom[2]->nrange_corn,
          &geom[1]->nrange_corn, 2, 1, &error, "cropped relabeled corners"
        );
        TEST_CHECK(error < 1e-8);
        TEST_MSG("Maximum relative corner error %.12g", error);
        for (int dir = -1; dir < 3; ++dir) {
          const struct gkyl_range *range = dir < 0 ? &geom[0]->nrange_int :
                                                     &geom[0]->nrange_surf[dir];
          const struct gkyl_array *pos[2], *tan[2];
          for (int i = 0; i < 2; ++i) {
            pos[i] = dir < 0 ? geom[i]->geo_int.mc2p_nodal : geom[i]->geo_surf[dir].mc2p_nodal_fd;
            tan[i] = dir < 0 ? geom[i]->geo_int.ddtheta_nodal :
                               geom[i]->geo_surf[dir].ddtheta_nodal;
          }
          // Cropping retains the same cell size, so all quadrature positions must coincide.
          const struct gkyl_range *cropped = dir < 0 ? &geom[2]->nrange_int :
                                                       &geom[2]->nrange_surf[dir];
          const struct gkyl_range *relabeled = dir < 0 ? &geom[1]->nrange_int :
                                                         &geom[1]->nrange_surf[dir];
          const struct gkyl_array *crop_pos = dir < 0 ? geom[2]->geo_int.mc2p_nodal :
                                                        geom[2]->geo_surf[dir].mc2p_nodal_fd;
          double crop_error = 0;
          // The surface FD array also contains radial stencil positions.
          compare_nodes_impl(
            crop_pos, pos[1], cropped, relabeled, 2, dir == 2 ? 1 : 2, &crop_error,
            "cropped quadrature positions", dir >= 0
          );
          TEST_CHECK(crop_error < 1e-8);
          TEST_MSG("direction %d crop error %.12g", dir, crop_error);
          if (optional) {
            const struct gkyl_array *crop_tan = dir < 0 ? geom[2]->geo_int.ddtheta_nodal :
                                                          geom[2]->geo_surf[dir].ddtheta_nodal;
            double tangent_error = 0;
            compare_nodes(
              crop_tan, tan[1], cropped, relabeled, 2, dir == 2 ? 1 : 2, &tangent_error,
              "cropped theta derivatives"
            );
            TEST_CHECK(tangent_error < 1e-8);
          }

          struct gkyl_range_iter iter;
          gkyl_range_iter_init(&iter, range);
          while (gkyl_range_iter_next(&iter)) {
            long loc = gkyl_range_idx(range, iter.idx);
            const double *a = gkyl_array_cfetch(pos[0], loc), *b = gkyl_array_cfetch(pos[1], loc);
            const double *da = gkyl_array_cfetch(tan[0], loc), *db = gkyl_array_cfetch(tan[1], loc);
            for (int k = 0; k < 3; ++k) {
              double position_tol = k == 2 ? phase_tol : tolerance;
              if (optional && !ray && k == 2 && fabs(da[1]) > 0) {
                // Two legacy Ridders solves can differ by their 1e-10 m height
                // tolerance. Near a saddle, dphi/dZ amplifies that uncertainty.
                position_tol = fmax(position_tol, 2e-10 * fabs(da[2] / da[1]));
              }
              TEST_CHECK(fabs(a[k] - b[k]) < position_tol);
              TEST_MSG(
                "direction %d, node %ld, component %d: positions %.17g and %.17g", dir, loc, k,
                a[k], b[k]
              );
              // Halving the theta width doubles each component of the physical tangent.
              TEST_CHECK(fabs(db[k] / 2 - da[k]) < tangent_tol * fmax(1., fabs(da[k])));
              TEST_MSG(
                "direction %d, node %ld, component %d: %.15g and %.15g; heights %.17g %.17g", dir,
                loc, k, da[k], db[k] / 2, a[1], b[1]
              );
            }
          }
        }
        gkyl_gk_geometry_release(geom[2]);
        gkyl_gk_geometry_release(geom[1]);
        gkyl_gk_geometry_release(geom[0]);
      }
    }
  }
}

static void
test_tok_block_relative_theta_ho(void)
{
  tok_check_block_relative_theta(false);
}

static void
test_tok_optional_relative_theta_ho(void)
{
  tok_check_block_relative_theta(true);
}

// Build the optional closed core through its separatrix in both field orientations.
static void
test_tok_optional_closed_core_ho(void)
{
  struct gk_geometry *reference = NULL;
  for (int cocos = 3; cocos >= 1; cocos -= 2) {
    TEST_CASE_("ASDEX closed core, COCOS %d", cocos);
    struct gkyl_gk_geometry_inp inp = {
      .geometry_id = GKYL_GEOMETRY_TOKAMAK,
      .efit_info =
        {
          .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .eqdsk_cocos_index = cocos,
        },
      .tok_grid_info =
        {
          .ftype = GKYL_GEOMETRY_TOKAMAK_CORE,
          .use_cubics = true,
          .straight_xpt_ray = true,
          .redistribute_theta = true,
          .rclose = 2.,
          .rleft = .8,
          .rright = 2.5,
          .rmin = .8,
          .rmax = 2.5,
          .zmin = -1.3,
          .zmax = 1.,
        },
    };
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
    double lower[] = {tok->psisep - tok->theta_orientation * .02, -.01, 0};
    double upper[] = {tok->psisep, .01, 0};
    gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &lower[2], &upper[2]);
    gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 8});
    gkyl_cart_modal_serendip(&inp.basis, 3, 1);
    gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
    inp.global = inp.geo_local = inp.geo_global = inp.local;
    inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
    inp.geo_grid = inp.grid;
    inp.geo_basis = inp.basis;
    inp.position_map = gkyl_position_map_null_new();
    struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

    // Both ends of the separatrix row must meet at the active cubic X-point.
    const struct gkyl_range *corn = &geo->nrange_corn;
    for (int end = 0; end < 2; ++end) {
      int idx[] = {corn->upper[0], corn->lower[1], end ? corn->upper[2] : corn->lower[2]};
      const double *rz = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, idx));
      TEST_CHECK(hypot(rz[0] - tok->efit->Rxpt_cubic[0], rz[1] - tok->efit->Zxpt_cubic[0]) < 1e-9);
    }

    // Reversing poloidal flux reverses traversal of the same poloidal rows.
    if (reference) {
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, corn);
      while (gkyl_range_iter_next(&it)) {
        int idx[] = {it.idx[0], it.idx[1], corn->lower[2] + corn->upper[2] - it.idx[2]};
        const double *actual =
          gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(corn, it.idx));
        const double *expected = gkyl_array_cfetch(
          reference->geo_corn.mc2p_nodal, gkyl_range_idx(&reference->nrange_corn, idx)
        );
        TEST_CHECK(hypot(actual[0] - expected[0], actual[1] - expected[1]) < 1e-8);
      }
    }

    // Interior tangents must follow B_p; accepted volume and face metrics remain positive.
    for (int dir = -1; dir < 3; ++dir) {
      const struct gkyl_range *range = dir < 0 ? &geo->nrange_int : &geo->nrange_surf[dir];
      const struct gkyl_array *pos = dir < 0 ? geo->geo_int.mc2p_nodal :
                                               geo->geo_surf[dir].mc2p_nodal_fd;
      const struct gkyl_array *tan = dir < 0 ? geo->geo_int.ddtheta_nodal :
                                               geo->geo_surf[dir].ddtheta_nodal;
      const struct gkyl_array *jac = dir < 0 ? geo->geo_int.jacobgeo_nodal :
                                               geo->geo_surf[dir].jacobgeo_nodal;
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, range);
      while (gkyl_range_iter_next(&it)) {
        long loc = gkyl_range_idx(range, it.idx);
        const double *rz = gkyl_array_cfetch(pos, loc), *tangent = gkyl_array_cfetch(tan, loc);
        const double *j = gkyl_array_cfetch(jac, loc);
        double flux[3];
        tok_test_flux_gradient(tok, rz, flux);
        TEST_CHECK(gkyl_is_dfinite(j[0]) && j[0] > 0);
        TEST_CHECK(
          -tangent[0] * flux[2] + tangent[1] * flux[1] >
          .99999 * hypot(tangent[0], tangent[1]) * hypot(flux[1], flux[2])
        );
      }
    }

    gkyl_position_map_release(inp.position_map);
    gkyl_tok_geo_release(tok);
    if (reference) {
      gkyl_gk_geometry_release(geo);
    } else {
      reference = geo;
    }
  }
  gkyl_gk_geometry_release(reference);
}

// Short target wholly inside the NSTX-U separatrix at the magnetic-axis midplane.
static void
tok_interior_plate(double s, double *rz)
{
  rz[0] = 1.0 + 0.01 * s;
  rz[1] = 0;
}

// A tilted plate makes the strike height depend on the flux surface.
static void
tok_sloped_outer_plate(double s, double *rz)
{
  tok_outer_plate(s, rz);
  rz[1] += 0.05 * s;
}

static void
tok_sloped_upper_plate(double s, double *rz)
{
  tok_sloped_outer_plate(s, rz);
  rz[1] = -rz[1];
}

// Compare half-domain sizing and construction with an explicit pair and each single plate.
static void
test_tok_half_sol_plates_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info =
      {
        .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
        .reflect = true,
        .rz_poly_order = 2,
        .flux_poly_order = 1,
      },
    .tok_grid_info =
      {
        .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
        .half_domain = true,
        .plate_spec = true,
        .rmin = 0.1,
        .rmax = 2.,
        .rleft = 0.2,
        .rright = 1.5,
        .rclose = 1.5,
        .zmin = -1.4,
        .zmax = 1.4,
      },
  };
  struct gkyl_tok_geo_grid_inp *block = &inp.tok_grid_info;
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  inp.geo_basis = inp.basis;
  inp.position_map = gkyl_position_map_null_new();

  for (int optional = 0; optional <= 1; ++optional) {
    block->extend_to_limiter = optional;
    for (int cubic = 0; cubic <= 1; ++cubic) {
      block->use_cubics = cubic;
      inp.efit_info.eqdsk_cocos_index = cubic ? 1 : 3;
      for (int ray = 0; ray <= 1; ++ray) {
        block->straight_xpt_ray = ray;
        // Keep the sloped outboard plate for both construction paths. Near the
        // X-point, the DG arc refinement must tolerate modal-sum roundoff.
        block->ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO;
        block->rclose = 1.5;
        struct gk_geometry *reference = NULL;
        double ref_arc, ref_lo, ref_hi;
        for (int omit = 0; omit < 3; ++omit) {
          TEST_CASE_(
            "optional=%d cubic=%d straight ray=%d omit lower=%d upper=%d", optional, cubic, ray,
            omit == 1, omit == 2
          );
          block->plate_func_lower = omit == 1 ? NULL : tok_sloped_outer_plate;
          block->plate_func_upper = omit == 2 ? NULL : tok_sloped_upper_plate;
          struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, block);
          TEST_CHECK(gkyl_tok_geo_check_plate_coverage(tok, block, tok->psisep));
          double lower[] = {tok->psisep, -0.01, 0},
                 upper[] = {tok->psisep + tok->theta_orientation * 0.001, 0.01, 0};
          if (ray) {
            double arc = gkyl_tok_geo_separatrix_arc(block, tok);
            TEST_ASSERT(arc > 0);
            if (!omit) {
              ref_arc = arc;
            } else {
              TEST_CHECK(fabs(arc - ref_arc) < 1e-12);
            }
          }
          gkyl_tok_geo_set_extent(block, tok, &lower[2], &upper[2]);
          gkyl_tok_geo_release(tok);

          // Build the entire block, including the far ray and the height-based integrals.
          gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 8});
          gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
          inp.global = inp.geo_local = inp.geo_global = inp.local;
          inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
          inp.geo_grid = inp.grid;
          struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);
          if (!omit) {
            reference = geo;
            ref_lo = lower[2];
            ref_hi = upper[2];
          } else {
            TEST_CHECK(fabs(lower[2] - ref_lo) < 1e-12 && fabs(upper[2] - ref_hi) < 1e-12);
            double error = 0;
            compare_nodes(
              geo->geo_corn.mc2p_nodal, reference->geo_corn.mc2p_nodal, &geo->nrange_corn,
              &reference->nrange_corn, 0, 0, &error, "half SOL plate corners"
            );
            TEST_CHECK(error < 1e-11);
            error = 0;
            compare_interior_geometry(geo, reference, 0, 0, &error);
            // Derivatives amplify endpoint roundoff by the finite-difference step.
            TEST_CHECK(error < 1e-9);
            TEST_MSG("half SOL metric error %.17g", error);
            gkyl_gk_geometry_release(geo);
          }
        }
        gkyl_gk_geometry_release(reference);
      }
    }
  }
  gkyl_position_map_release(inp.position_map);

  // On the original asymmetric equilibrium, solve for the flux on each plate curve
  // separately. The reflected strike generally has a different plate parameter.
  inp.efit_info.reflect = false;
  block->ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO;
  block->rclose = 1.5;
  block->plate_func_lower = NULL;
  block->plate_func_upper = tok_sloped_upper_plate;
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, block);
  tok->rmin = block->rmin;
  tok->rmax = block->rmax;
  struct arc_length_ctx row = {.psi = tok->psisep, .rclose = block->rright};
  TEST_ASSERT(tok->zmaxis != 0);
  TEST_ASSERT(tok_try_set_sol_strikes(block, tok, &row));
  double lower_rz[] = {row.rplate, row.zmin}, upper_rz[] = {row.rplate_upper, row.zmax};
  double plate[2], flux[4];
  tok_sloped_upper_plate((lower_rz[0] - 0.5) / 0.4, plate);
  TEST_CHECK(fabs(lower_rz[1] - (2 * tok->zmaxis - plate[1])) < 1e-12);
  tok_test_flux_gradient(tok, lower_rz, flux);
  TEST_CHECK(fabs(flux[0] - row.psi) < 1e-10);
  tok_test_flux_gradient(tok, upper_rz, flux);
  TEST_CHECK(fabs(flux[0] - row.psi) < 1e-10);
  gkyl_tok_geo_release(tok);
}

// Check queries before grid setup, including a failed trace between two successful queries.
static void
test_tok_separatrix_arc_ho(void)
{
  struct gkyl_efit_inp efit = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp inp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
    .half_domain = true,
    .straight_xpt_ray = true,
    .rmin = 0.1,
    .rmax = 2.,
    .rleft = 0.2,
    .rright = 1.5,
    .zmin = -1.4,
    .zmax = 1.4,
  };
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&efit, &inp);
  double arc = gkyl_tok_geo_separatrix_arc(&inp, tok);
  TEST_CHECK(arc > 0);
  TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(efit, &inp) == arc);

  // Neither a different theta label nor a cropped computational grid changes the complete block arc.
  inp.block_theta_lo = -0.5;
  inp.block_theta_up = 0.5;
  inp.cgrid.lower[2] = -0.25;
  inp.cgrid.upper[2] = 0.25;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&inp, tok) == arc);

  // Exclude the separatrix crossings from the radial search, then request an unspecified plate.
  struct gkyl_tok_geo_grid_inp bad = inp;
  bad.rmin = 1.8;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad = inp;
  bad.plate_spec = true;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad = inp;
  bad.plate_spec = true;
  bad.plate_func_lower = tok_interior_plate;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad.plate_func_lower = tok_outer_plate;
  bad.plate_func_upper = tok_interior_plate;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad.half_domain = false;
  bad.plate_func_upper = NULL;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad = inp;
  bad.ftype = GKYL_GEOMETRY_TOKAMAK_IWL;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  bad = inp;
  bad.straight_xpt_ray = false;
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) < 0);
  // Interleave distinct equilibria and compare both with independent constructions.
  struct gkyl_efit_inp asdex = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp core = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_CORE,
    .straight_xpt_ray = true,
    .rmin = .75,
    .rmax = 2.65,
    .rleft = .8,
    .rright = 2.5,
    .zmax = 1.,
  };
  double closed = gkyl_gk_geometry_tok_separatrix_arc(asdex, &core);
  TEST_CHECK(closed > arc);
  struct gkyl_tok_geo *second = gkyl_tok_geo_new(&asdex, &core);
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&core, second) == closed);
  gkyl_tok_geo_release(second);
  TEST_CHECK(gkyl_tok_geo_separatrix_arc(&inp, tok) == arc);
  gkyl_tok_geo_release(tok);
}

// Extent assignment terminates on invalid geometry. Run it in a child to check its exit status.
static void
tok_check_extent_rejected(struct gkyl_tok_geo_grid_inp *block, struct gkyl_tok_geo *tok)
{
  fflush(NULL);
  pid_t child = fork();
  TEST_ASSERT(child >= 0);
  if (child == 0) {
    double lo, hi;
    gkyl_tok_geo_set_extent(block, tok, &lo, &hi);
    _exit(EXIT_SUCCESS);
  }
  int status;
  TEST_ASSERT(waitpid(child, &status, 0) == child);
  TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}

// A required chain must not leave usable legacy extents after its X-point is unavailable.
static void
test_tok_optional_extent_chain_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .eqdsk_cocos_index = 3,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
    .half_domain = true,
    .straight_xpt_ray = true,
    .extend_to_limiter = true,
    .plate_spec = true,
    .plate_func_lower = tok_sloped_outer_plate,
    .plate_func_upper = tok_sloped_upper_plate,
    .rmin = 0.1,
    .rmax = 2.,
    .rleft = 0.2,
    .rright = 1.5,
    .rclose = 1.5,
    .zmin = -1.4,
    .zmax = 1.4,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    TEST_CASE_("cubic=%d", cubic);
    block.use_cubics = cubic;
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    double lo, hi;
    double arc = gkyl_tok_geo_separatrix_arc(&block, tok);
    TEST_ASSERT(arc > 0);
    gkyl_tok_geo_set_extent(&block, tok, &lo, &hi);
    TEST_CHECK(hi > lo);

    // Preserve the legacy coordinates but remove the active reconstruction's
    // detected saddle. Plate lookup succeeds; required chain measurement fails.
    int *count = cubic ? &tok->efit->num_xpts_cubic : &tok->efit->num_xpts;
    int saved = *count;
    *count = 0;
    TEST_CHECK(gkyl_tok_geo_check_plate_coverage(tok, &block, tok->psisep));
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
    tok_check_extent_rejected(&block, tok);

    // A failed query must not poison a later valid construction.
    *count = saved;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == arc);
    gkyl_tok_geo_set_extent(&block, tok, &lo, &hi);
    TEST_CHECK(hi > lo);
    gkyl_tok_geo_release(tok);
  }
}

// Check that block sizing and extent assignment agree on a one-X-point equilibrium.
static void
test_tok_one_xpt_sizing_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    struct gkyl_tok_geo_grid_inp block = {
      .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
      .half_domain = true,
      .straight_xpt_ray = true,
      .use_cubics = cubic,
      .rleft = 0.8,
      .rright = 2.5,
      .rmin = 0.75,
      .rmax = 2.65,
      .zmin = -1.0,
      .zmax = 1.0,
    };
    TEST_CASE_("cubic=%d", cubic);
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    TEST_ASSERT((cubic ? tok->efit->num_xpts_cubic : tok->efit->num_xpts) == 1);

    // The lower leg can be traced, but construction requires both nulls for a split DN SOL.
    double arc = gkyl_tok_geo_separatrix_arc(&block, tok);
    TEST_CHECK(arc == -1);
    TEST_MSG("one-null DN SOL arc %.9g", arc);
    TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &block) == -1);

    tok_check_extent_rejected(&block, tok);

    // A half core can use the same lower null when its upper turning bracket is supplied.
    block.ftype = GKYL_GEOMETRY_TOKAMAK_CORE_R;
    double lo, hi;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) > 0);
    gkyl_tok_geo_set_extent(&block, tok, &lo, &hi);
    TEST_CHECK(hi > lo);
    block.zmax = 0;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
    gkyl_tok_geo_release(tok);
  }
}

// A radial search window may exclude a strike, but cannot move a SOL block to the other leg.
static void
test_tok_sol_strike_window_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    struct gkyl_tok_geo_grid_inp block = {
      .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
      .straight_xpt_ray = true,
      .use_cubics = cubic,
      .rleft = 0.2,
      .rright = 1.5,
      .rmin = 0.1,
      .rmax = 2.0,
      .zmin = -1.4,
      .zmax = 1.4,
    };
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    for (int half = 0; half <= 1; ++half) {
      TEST_CASE_("cubic=%d half_domain=%d", cubic, half);
      block.half_domain = half;
      block.rmin = 0.1;
      double inner = gkyl_tok_geo_separatrix_arc(&block, tok);
      block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO;
      double outer = gkyl_tok_geo_separatrix_arc(&block, tok);
      TEST_CHECK(inner > 0 && outer > 0 && inner != outer);

      // At Z=-1.4 m the inboard strike is near R=0.23 m and the outboard one near R=0.68 m.
      // Both midplane crossings and the X-point remain available when the inner strike is clipped.
      block.rmin = 0.28;
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == outer);
      block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO;
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);

      // Production extent assignment must also reject the clipped leg with either mapping.
      for (int ray = 0; ray <= 1; ++ray) {
        struct gkyl_tok_geo_grid_inp clipped = block;
        clipped.straight_xpt_ray = ray;
        tok_check_extent_rejected(&clipped, tok);
      }

      // Restore the inner strike while still excluding the innermost part of the EFIT grid.
      block.rmin = 0.2;
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == inner);
    }

    // Only the full chain needs the upper strike. At these unequal heights the lower strike
    // remains inside the window while the upper one is clipped.
    block.zmin = -1.32;
    block.rmin = 0.24;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) > 0);
    block.half_domain = false;
    block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
    block.rmin = 0.1;
    TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) > 0);

    gkyl_tok_geo_release(tok);
  }
}

// Callback plates obey the radial window and cannot move a SOL block onto the opposite leg.
static void
test_tok_sol_callback_window_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int outer = 0; outer <= 1; ++outer) {
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = outer ? GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO : GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
        .straight_xpt_ray = true,
        .use_cubics = cubic,
        .rleft = 0.2,
        .rright = 1.5,
        .rmin = 0.1,
        .rmax = 2.0,
        .zmin = -1.4,
        .zmax = 1.4,
      };
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      for (int half = 0; half <= 1; ++half) {
        block.half_domain = half;
        block.plate_spec = false;
        double fixed = gkyl_tok_geo_separatrix_arc(&block, tok);
        TEST_ASSERT(fixed > 0);
        block.plate_spec = true;

        // On half domains, also supply just the lower or upper callback and reflect the other.
        for (int omit = 0; omit < (half ? 3 : 1); ++omit) {
          TEST_CASE_("cubic=%d outer=%d half=%d omit=%d", cubic, outer, half, omit);
          block.plate_func_lower = omit == 1 ? NULL : (outer ? tok_outer_plate : tok_inner_plate);
          block.plate_func_upper =
            omit == 2 ? NULL : (outer ? tok_outer_upper_plate : tok_inner_upper_plate);
          double arc = gkyl_tok_geo_separatrix_arc(&block, tok);
          TEST_CHECK(fabs(arc - fixed) < 1e-8);

          // Check both radial bounds at strike selection, before any later trace can reject them.
          struct gkyl_tok_geo bounded = *tok;
          bounded.rmin = block.rmin;
          bounded.rmax = block.rmax;
          bounded.plate_spec = true;
          bounded.plate_func_lower = block.plate_func_lower;
          bounded.plate_func_upper = block.plate_func_upper;
          struct arc_length_ctx row = {.psi = tok->psisep, .rclose = outer ? 1.5 : 0.2};
          TEST_ASSERT(tok_try_set_sol_strikes(&block, &bounded, &row));
          double strike = row.rplate;
          bounded.rmin = strike;
          TEST_CHECK(!tok_try_set_sol_strikes(&block, &bounded, &row));
          bounded.rmin = block.rmin;
          bounded.rmax = strike;
          TEST_CHECK(!tok_try_set_sol_strikes(&block, &bounded, &row));
          bounded.rmax = block.rmax;

          // Full DN blocks and all three split segments must enforce the same divertor-leg convention.
          const enum gkyl_tok_geo_type types[2][4] = {
            {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP},
            {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP}
          };
          for (int b = 0; b < 4; ++b) {
            struct gkyl_tok_geo_grid_inp variant = block;
            variant.ftype = types[outer][b];
            TEST_CHECK(tok_try_set_sol_strikes(&variant, &bounded, &row));
            struct gkyl_tok_geo wrong = bounded;
            if (omit != 1) {
              wrong.plate_func_lower = outer ? tok_inner_plate : tok_outer_plate;
            } else {
              wrong.plate_func_upper = outer ? tok_inner_upper_plate : tok_outer_upper_plate;
            }
            TEST_CHECK(!tok_try_set_sol_strikes(&variant, &wrong, &row));
          }

          // Exclude the inner strike while keeping the X-point and both midplane crossings.
          if (!outer) {
            struct gkyl_tok_geo_grid_inp clipped = block;
            clipped.rmin = 0.28;
            TEST_CHECK(gkyl_tok_geo_separatrix_arc(&clipped, tok) == -1);
            TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &clipped) == -1);
            for (int ray = 0; ray <= 1; ++ray) {
              clipped.straight_xpt_ray = ray;
              tok_check_extent_rejected(&clipped, &bounded);
            }
          }

          // Swap each supplied plate independently. A valid intersection on the other leg
          // must fail sizing and extent assignment, even if reflection supplies its partner.
          for (int side = 0; side < 2; ++side) {
            if ((side == 0 && omit == 1) || (side == 1 && omit == 2)) {
              continue;
            }
            struct gkyl_tok_geo_grid_inp wrong = block;
            if (side == 0) {
              wrong.plate_func_lower = outer ? tok_inner_plate : tok_outer_plate;
            } else {
              wrong.plate_func_upper = outer ? tok_inner_upper_plate : tok_outer_upper_plate;
            }
            TEST_CHECK(gkyl_tok_geo_separatrix_arc(&wrong, tok) == -1);
            TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &wrong) == -1);
            struct gkyl_tok_geo wrong_geo = bounded;
            wrong_geo.plate_func_lower = wrong.plate_func_lower;
            wrong_geo.plate_func_upper = wrong.plate_func_upper;
            for (int ray = 0; ray <= 1; ++ray) {
              wrong.straight_xpt_ray = ray;
              tok_check_extent_rejected(&wrong, &wrong_geo);
            }
          }

          // Invalid queries must not modify the valid callback configuration.
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == arc);
        }
      }
      gkyl_tok_geo_release(tok);
    }
  }
}

// Optional height maps must reject an opposite-leg plate or a clipped strike,
// even when no wall enforcement is requested. Positive controls check the actual face.
static void
test_tok_optional_plate_window_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      eq.eqdsk_cocos_index = cocos;
      for (int bad = 0; bad < 4; ++bad) {
        TEST_CASE_("cubic=%d cocos=%d invalid=%d", cubic, cocos, bad);
        struct gkyl_gk_geometry_inp inp = {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .efit_info = eq,
          .tok_grid_info =
            {
              .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
              .extend_to_limiter = true,
              .use_cubics = cubic,
              .plate_spec = true,
              .rmin = bad == 2 ? 0.28 : 0.1,
              .rmax = 2.,
              .rleft = 0.2,
              .rright = 1.5,
              .rclose = 0.2,
              .zmin = -1.4,
              .zmax = 1.4,
              .plate_func_lower = bad == 1 ? tok_outer_plate : tok_inner_plate,
              .plate_func_upper = bad == 3 ? NULL : tok_inner_upper_plate,
            },
        };
        struct gkyl_tok_geo_grid_inp *block = &inp.tok_grid_info;
        struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, block);
        if (bad) {
          // The query fails without aborting; extent assignment must reject,
          // not return bounds that later trace onto a different plate/leg.
          block->straight_xpt_ray = true;
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(block, tok) == -1);
          block->straight_xpt_ray = false;
          fflush(NULL);
          pid_t child = fork();
          TEST_ASSERT(child >= 0);
          if (!child) {
            double lo, hi;
            gkyl_tok_geo_set_extent(block, tok, &lo, &hi);
            _exit(EXIT_SUCCESS);
          }
          int status;
          TEST_ASSERT(waitpid(child, &status, 0) == child);
          TEST_CHECK(
            (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) ||
            (WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE)
          );
        } else {
          double lower[] = {tok->psisep, -0.01, 0};
          double upper[] = {tok->psisep + tok->theta_orientation * 0.001, 0.01, 0};
          gkyl_tok_geo_set_extent(block, tok, &lower[2], &upper[2]);
          gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 8});
          gkyl_cart_modal_serendip(&inp.basis, 3, 1);
          inp.geo_basis = inp.basis;
          gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
          inp.global = inp.geo_local = inp.geo_global = inp.local;
          inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
          inp.geo_grid = inp.grid;
          inp.position_map = gkyl_position_map_null_new();
          struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

          // Both radial face nodes must actually lie on the declared lower plate.
          for (int ip = geo->nrange_corn.lower[0]; ip <= geo->nrange_corn.upper[0]; ++ip) {
            int idx[] = {
              ip, geo->nrange_corn.lower[1],
              tok->theta_orientation > 0 ? geo->nrange_corn.upper[2] : geo->nrange_corn.lower[2]
            };
            const double *rz =
              gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(&geo->nrange_corn, idx));
            TEST_CHECK(rz[0] >= 0.11 && rz[0] <= 0.4);
            TEST_CHECK(fabs(rz[1] + 1.4) < 1e-8);
          }
          gkyl_gk_geometry_release(geo);
          gkyl_position_map_release(inp.position_map);
        }
        gkyl_tok_geo_release(tok);
      }
    }
  }
}

// Cross both lower legs while traversing the floor from outboard to inboard.
static void
tok_floor_plate(double s, double *rz)
{
  rz[0] = 0.9 - 0.8 * s;
  rz[1] = -1.4;
}

// Reverse the same floor curve; physical strike selection must not depend on parameter direction.
static void
tok_floor_plate_reversed(double s, double *rz)
{
  tok_floor_plate(1 - s, rz);
}

// Coverage must reject wrong-leg and clipped strikes identically for supplied
// callbacks and either reflected half-domain partner.
static void
test_tok_plate_coverage_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      eq.eqdsk_cocos_index = cocos;
      for (int outer = 0; outer <= 1; ++outer) {
        for (int bad = 0; bad < 3; ++bad) {
          for (int omit = 0; omit < 3; ++omit) {
            TEST_CASE_(
              "cubic=%d cocos=%d outer=%d invalid=%d omit=%d", cubic, cocos, outer, bad, omit
            );

            // Keep the physical plate unchanged when omitting either callback.
            bool plate_outer = bad == 1 ? !outer : outer;
            struct gkyl_tok_geo_grid_inp block = {
              .ftype = outer ? GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO :
                               GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
              .half_domain = true,
              .extend_to_limiter = true,
              .use_cubics = cubic,
              .plate_spec = true,
              .rmin = 0.1,
              .rmax = 2.,
              .rleft = 0.2,
              .rright = 1.5,
              .rclose = outer ? 1.5 : 0.2,
              .zmin = -1.4,
              .zmax = 1.4,
              .plate_func_lower = omit == 1 ? NULL :
                                              (plate_outer ? tok_outer_plate : tok_inner_plate),
              .plate_func_upper =
                omit == 2 ? NULL : (plate_outer ? tok_outer_upper_plate : tok_inner_upper_plate),
            };
            struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);

            // Exclude a previously admissible strike, testing both radial bounds.
            if (bad == 2) {
              double rz[2];
              TEST_ASSERT(tok_optional_plate_point(&block, tok, true, tok->psisep, rz));
              if (outer) {
                block.rmax = rz[0] - 1e-4;
              } else {
                block.rmin = rz[0] + 1e-4;
              }
            }

            // Original callback failures retain status 2; only explicit-target
            // failures are eligible for the radial-adjustment retry (status 1).
            TEST_CHECK(tok_plate_coverage_status(tok, &block, tok->psisep) == (bad ? 2 : 0));
            TEST_CHECK(gkyl_tok_geo_check_plate_coverage(tok, &block, tok->psisep) == !bad);
            gkyl_tok_geo_release(tok);
          }
        }
      }
    }
  }
}

// Traverse the inner plate twice, giving same-sign endpoint residuals and two interior roots.
static void
tok_retraced_inner_plate(double s, double *rz)
{
  tok_inner_plate(4 * s * (1 - s), rz);
}

// Supply the explicit reflected partner of the retraced inner plate.
static void
tok_retraced_inner_upper_plate(double s, double *rz)
{
  tok_retraced_inner_plate(s, rz);
  rz[1] = -rz[1];
}

/**
 * Check optional sizing and the actual inner material face, saving or comparing its map.
 *
 * @param eq Equilibrium used by the NSTX fixtures.
 * @param block Block declaration, copied before setting its extent.
 * @param private_flux Whether the radial interval runs toward the magnetic axis.
 * @param reference Saved corner map; initially NULL to establish a reference.
 * @return Measured separatrix arc (zero for height-based construction without an arc query).
 */
static double
tok_check_optional_inner_plate_grid(
  struct gkyl_efit_inp eq, struct gkyl_tok_geo_grid_inp block, bool private_flux,
  struct gkyl_array **reference
)
{
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
  TEST_ASSERT(gkyl_tok_geo_check_plate_coverage(tok, &block, tok->psisep));
  double arc = block.straight_xpt_ray ? gkyl_tok_geo_separatrix_arc(&block, tok) : 0;
  TEST_ASSERT(!block.straight_xpt_ray || arc > 0);

  // Size and construct the complete block, not just the callback intersection.
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_TOKAMAK, .efit_info = eq};
  double lower[] = {tok->psisep, -0.01, 0};
  double upper[] = {tok->psisep + (private_flux ? -1 : 1) * tok->theta_orientation * 0.001, 0.01, 0};
  gkyl_tok_geo_set_extent(&block, tok, &lower[2], &upper[2]);
  inp.tok_grid_info = block;
  gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 8});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  inp.geo_basis = inp.basis;
  gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
  inp.global = inp.geo_local = inp.geo_global = inp.local;
  inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
  inp.geo_grid = inp.grid;
  inp.position_map = gkyl_position_map_null_new();
  struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

  // The material face stays on the inner leg at both radial nodes.
  for (int ip = geo->nrange_corn.lower[0]; ip <= geo->nrange_corn.upper[0]; ++ip) {
    int idx[] = {
      ip, geo->nrange_corn.lower[1],
      tok->theta_orientation > 0 ? geo->nrange_corn.upper[2] : geo->nrange_corn.lower[2]
    };
    const double *rz =
      gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, gkyl_range_idx(&geo->nrange_corn, idx));
    TEST_CHECK(rz[0] > block.rmin && rz[0] < 0.4);
    TEST_CHECK(fabs(rz[1] + 1.4) < 1e-10);
  }
  if (*reference) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &geo->nrange_corn);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&geo->nrange_corn, iter.idx);
      const double *actual = gkyl_array_cfetch(geo->geo_corn.mc2p_nodal, loc);
      const double *expected = gkyl_array_cfetch(*reference, loc);
      int xpt_index = tok->theta_orientation > 0 ? geo->nrange_corn.lower[2] :
                                                   geo->nrange_corn.upper[2];
      for (int comp = 0; comp < 3; ++comp) {
        // The separatrix phase is singular at the X-point. Its contour
        // integration stops at sqrt(DBL_EPSILON) relative accuracy.
        bool xpt_phase = private_flux && comp == 2 && iter.idx[0] == geo->nrange_corn.lower[0] &&
                         iter.idx[2] == xpt_index;
        double tol = xpt_phase ? 4 * sqrt(DBL_EPSILON) : 1e-10;
        TEST_CHECK(
          gkyl_is_dfinite(actual[comp]) && gkyl_is_dfinite(expected[comp]) &&
          fabs(actual[comp] - expected[comp]) < tol * fmax(1., fabs(expected[comp]))
        );
        TEST_MSG(
          "optional plate reference at %d %d %d component %d: actual %.17g reference %.17g",
          iter.idx[0], iter.idx[1], iter.idx[2], comp, actual[comp], expected[comp]
        );
      }
    }
  } else {
    *reference = gkyl_array_clone(geo->geo_corn.mc2p_nodal);
  }

  gkyl_gk_geometry_release(geo);
  gkyl_position_map_release(inp.position_map);
  gkyl_tok_geo_release(tok);
  return arc;
}

// A horizontal limiter callback crossing both radial branches of an LTX flux surface.
static void
tok_iwl_wide_plate(double s, double *rz)
{
  rz[0] = 0.2 + 0.4 * s;
  rz[1] = -0.05;
}

// Traverse the same limiter callback in the opposite direction.
static void
tok_iwl_wide_plate_reversed(double s, double *rz)
{
  tok_iwl_wide_plate(1 - s, rz);
}

// Retain only the inboard crossing as a reference for the wide callback.
static void
tok_iwl_short_plate(double s, double *rz)
{
  rz[0] = 0.2 + 0.15 * s;
  rz[1] = -0.05;
}

// Multiple limiter crossings must preserve the requested IWL branch without requiring an X-point.
static void
test_tok_optional_iwl_multi_plate_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/LTX_103955_04.eqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      TEST_CASE_("cubic=%d cocos=%d", cubic, cocos);
      eq.eqdsk_cocos_index = cocos;
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_IWL,
        .use_cubics = cubic,
        .plate_spec = true,
        .plate_func_lower = tok_iwl_short_plate,
        .rleft = 0.1,
        .rright = 0.7,
        .rmin = 0.09,
        .rmax = 0.75,
      };
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      tok->rmin = block.rmin;
      tok->rmax = block.rmax;
      const double *rx, *zx;
      TEST_CHECK(tok_geo_xpts(tok, &rx, &zx) == 0);
      double psi = 0.5 * (tok->efit->simag + tok->psisep);

      // Verify that the full callback crosses both branches and the reference only the inner one.
      double radius[16], slope[16], dr[16], dz[16];
      int nr = gkyl_tok_geo_R_psiZ(tok, psi, -0.05, 16, radius, slope, dr, dz);
      TEST_ASSERT(nr >= 2);
      TEST_CHECK(0.2 < radius[0] && radius[0] < 0.35);
      TEST_CHECK(0.35 < radius[nr - 1] && radius[nr - 1] < 0.6);
      double reference[2];
      TEST_ASSERT(tok_optional_plate_point(&block, tok, true, psi, reference));

      for (int reverse = 0; reverse <= 1; ++reverse) {
        block.plate_func_lower = reverse ? tok_iwl_wide_plate_reversed : tok_iwl_wide_plate;
        tok->plate_func_lower = block.plate_func_lower;
        double actual[2];
        bool found = tok_optional_plate_point(&block, tok, true, psi, actual);
        TEST_CHECK(found);
        if (found) {
          TEST_CHECK(fabs(actual[0] - reference[0]) < 1e-8);
          TEST_CHECK(fabs(actual[1] - reference[1]) < 1e-8);
        }

        // Clipping the inner crossing must not make the outer branch an acceptable replacement.
        struct gkyl_tok_geo_grid_inp clipped = block;
        clipped.rmin = 0.35;
        TEST_CHECK(!tok_optional_plate_point(&clipped, tok, true, psi, actual));
      }
      gkyl_tok_geo_release(tok);
    }
  }
}

// A floor callback reaching both legs must select the PF leg in either parameter direction.
static void
test_tok_optional_pf_multi_plate_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      eq.eqdsk_cocos_index = cocos;
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_PF_LO_L,
        .half_domain = true,
        .extend_to_limiter = true,
        .straight_xpt_ray = true,
        .use_cubics = cubic,
        .plate_spec = true,
        .plate_func_lower = tok_outer_plate,
        .plate_func_upper = tok_inner_plate,
        .rmin = 0.1,
        .rmax = 2.,
        .rleft = 0.2,
        .rright = 1.5,
        .rclose = 0.2,
        .zmin_left = -1.4,
        .zmin_right = -1.4,
      };
      struct gkyl_array *reference = NULL;
      double arc = tok_check_optional_inner_plate_grid(eq, block, true, &reference);
      for (int reverse = 0; reverse <= 1; ++reverse) {
        TEST_CASE_("cubic=%d cocos=%d reverse=%d", cubic, cocos, reverse);
        block.plate_func_upper = reverse ? tok_floor_plate_reversed : tok_floor_plate;
        double actual = tok_check_optional_inner_plate_grid(eq, block, true, &reference);
        TEST_CHECK(fabs(actual - arc) < 1e-10);

        // Removing the required inner strike must not select the still-available outer one.
        struct gkyl_tok_geo_grid_inp clipped = block;
        clipped.rmin = 0.28;
        struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &clipped);
        TEST_CHECK(gkyl_tok_geo_separatrix_arc(&clipped, tok) == -1);
        tok_check_extent_rejected(&clipped, tok);
        gkyl_tok_geo_release(tok);
      }
      gkyl_array_release(reference);
    }
  }
}

// Missing half-domain partners use the same multi-root scan as explicit callbacks.
// Retraced segments must also retain a consistent traversal when projecting
// adjacent strikes; roundoff must not manufacture a fold between the copies.
static void
test_tok_optional_reflected_multi_plate_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int ray = 0; ray <= 1; ++ray) {
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
        .half_domain = true,
        .extend_to_limiter = true,
        .straight_xpt_ray = ray,
        .use_cubics = cubic,
        .plate_spec = true,
        .rmin = 0.1,
        .rmax = 2.,
        .rleft = 0.2,
        .rright = 1.5,
        .rclose = 0.2,
        .zmin = -1.4,
        .zmax = 1.4,
      };
      struct gkyl_array *reference = NULL;
      double arc = 0;
      for (int omit = 0; omit < 3; ++omit) {
        TEST_CASE_("cubic=%d ray=%d omit=%d", cubic, ray, omit);
        block.plate_func_lower = omit == 1 ? NULL : tok_retraced_inner_plate;
        block.plate_func_upper = omit == 2 ? NULL : tok_retraced_inner_upper_plate;
        double actual = tok_check_optional_inner_plate_grid(eq, block, false, &reference);
        if (!omit) {
          arc = actual;
        } else {
          TEST_CHECK(fabs(actual - arc) < 1e-12);
        }
      }
      gkyl_array_release(reference);
    }
  }
}

// Callback data for a truncated portion of the NSTX lower inboard wall segment.
static struct {
  double a[2], b[2], stop;
  bool reversed;
} tok_target_plate;

// Follow the selected wall segment up to stop, optionally reversing its parameter.
static void
tok_target_lower_plate(double s, double *rz)
{
  double t = tok_target_plate.stop * (tok_target_plate.reversed ? 1 - s : s);
  for (int d = 0; d < 2; ++d) {
    rz[d] = tok_target_plate.a[d] + t * (tok_target_plate.b[d] - tok_target_plate.a[d]);
  }
}

// Provide the reflected partner of the lower wall callback.
static void
tok_target_upper_plate(double s, double *rz)
{
  tok_target_lower_plate(s, rz);
  rz[1] = -rz[1];
}

/**
 * Construct a complete NSTX SOL leg block for target-description comparisons.
 *
 * @param eq Equilibrium and flux reconstruction.
 * @param block Physical block declaration; the helper sets a local copy's theta extent.
 * @return Owned geometry, to be released by the caller.
 */
static struct gk_geometry *
tok_build_target_grid(struct gkyl_efit_inp eq, struct gkyl_tok_geo_grid_inp block)
{
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
  double lower[] = {tok->psisep, -0.01, 0};
  double upper[] = {tok->psisep + tok->theta_orientation * 0.001, 0.01, 0};
  TEST_ASSERT(gkyl_tok_geo_check_plate_coverage(tok, &block, lower[0]));
  TEST_ASSERT(gkyl_tok_geo_check_plate_coverage(tok, &block, upper[0]));
  TEST_ASSERT(gkyl_tok_geo_separatrix_arc(&block, tok) > 0);
  gkyl_tok_geo_set_extent(&block, tok, &lower[2], &upper[2]);

  // Build the full radial and parallel interval, including its material face.
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = eq,
    .tok_grid_info = block,
  };
  gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){1, 1, 8});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  inp.geo_basis = inp.basis;
  gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
  inp.global = inp.geo_local = inp.geo_global = inp.local;
  inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
  inp.geo_grid = inp.grid;
  inp.position_map = gkyl_position_map_null_new();
  struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

  // All production interior Jacobians must remain positive and finite.
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &geo->nrange_int);
  while (gkyl_range_iter_next(&it)) {
    const double *jac =
      gkyl_array_cfetch(geo->geo_int.jacobgeo_nodal, gkyl_range_idx(&geo->nrange_int, it.idx));
    TEST_CHECK(gkyl_is_dfinite(jac[0]) && jac[0] > 0);
  }
  gkyl_position_map_release(inp.position_map);
  gkyl_tok_geo_release(tok);
  return geo;
}

/**
 * Shift the inboard plate vertically without retaining callback state.
 *
 * @param s Plate parameter in [0,1].
 * @param height Vertical shift [m].
 * @param rz Output physical R,Z coordinates [m].
 */
static void
tok_shift_inner_plate(double s, double height, double *rz)
{
  tok_inner_plate(s, rz);
  rz[1] += height;
}

// The plate callback API has no context argument; use a fixed shifted fixture.
static void
tok_cache_lower_plate(double s, double *rz)
{
  tok_shift_inner_plate(s, 0.03, rz);
}

// Reflect the same fixed shifted fixture for its upper partner.
static void
tok_cache_upper_plate(double s, double *rz)
{
  tok_cache_lower_plate(s, rz);
  rz[1] = -rz[1];
}

/**
 * Write a toroidal-field or poloidal-shape variant on the identical physical grid.
 *
 * @param source Original EQDSK filename.
 * @param target Output filename, owned by the test.
 * @param nr Number of radial EQDSK samples.
 * @param nz Number of vertical EQDSK samples.
 * @param poloidal Perturb poloidal flux instead of scaling the toroidal field.
 */
static void
tok_write_field_variant(const char *source, const char *target, int nr, int nz, bool poloidal)
{
  FILE *input = fopen(source, "r"), *output = fopen(target, "w");
  char header[256];
  TEST_ASSERT(input && output && fgets(header, sizeof header, input));
  fputs(header, output);

  // Both variants retain the grid, vessel and declared axis/separatrix fluxes.
  int psi_start = 20 + 4 * nr, q_start = psi_start + nr * nz;
  double simag = 0, sibry = 0;
  for (int k = 0; k < q_start + nr; ++k) {
    double value;
    TEST_ASSERT(fscanf(input, "%lf", &value) == 1);
    if (k == 7) {
      simag = value;
    } else if (k == 8) {
      sibry = value;
    }
    if (poloidal && k >= psi_start && k < q_start) {
      // The bounded R factor changes contour shapes, not just their labels.
      // Before interpolation it vanishes on the named axis and separatrix contours.
      double radial = 2. * ((k - psi_start) % nr) / (nr - 1) - 1.;
      value += 1e-3 * radial * (value - simag) * (value - sibry) / (sibry - simag);
    } else if (!poloidal && (k == 9 || (k >= 20 && k < 20 + nr) || k >= q_start)) {
      // Scale B_axis, F, q and FF' consistently without changing COCOS signs.
      value *= 1.1;
    } else if (!poloidal && k >= 20 + 2 * nr && k < 20 + 3 * nr) {
      value *= 1.1 * 1.1;
    }
    fprintf(output, "%.17e\n", value);
  }
  int ch;
  while ((ch = fgetc(input)) != EOF) {
    fputc(ch, output);
  }
  TEST_CHECK(fclose(input) == 0);
  TEST_CHECK(fclose(output) == 0);
}

// Compare independently built maps and metric arrays after another construction.
static void
tok_check_repeated_grid(const struct gk_geometry *actual, const struct gk_geometry *reference)
{
  double error = 0;
  compare_nodes(
    actual->geo_corn.mc2p_nodal, reference->geo_corn.mc2p_nodal, &actual->nrange_corn,
    &reference->nrange_corn, 0, 0, &error, "repeated construction"
  );
  TEST_CHECK(error == 0);
  error = 0;
  compare_interior_geometry(actual, reference, 0, 0, &error);
  TEST_CHECK(error == 0);
}

// Independently owned workspaces must survive interleaved use and release.
static void
test_tok_optional_workspace_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .eqdsk_cocos_index = 3,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
    .half_domain = true,
    .straight_xpt_ray = true,
    .extend_to_limiter = true,
    .plate_spec = true,
    .plate_func_lower = tok_inner_plate,
    .plate_func_upper = tok_inner_upper_plate,
    .rmin = 0.1,
    .rmax = 2.0,
    .rleft = 0.2,
    .rright = 1.5,
    .rclose = 0.2,
    .zmin = -1.4,
    .zmax = 1.4,
  };

  for (int cubic = 0; cubic <= 1; ++cubic) {
    TEST_CASE_("cubic=%d", cubic);
    block.use_cubics = cubic;
    struct gkyl_tok_geo_grid_inp other = block;
    other.plate_func_lower = tok_cache_lower_plate;
    other.plate_func_upper = tok_cache_upper_plate;
    struct gkyl_tok_geo *geo_a = gkyl_tok_geo_new(&eq, &block);
    struct gkyl_tok_geo *geo_b = gkyl_tok_geo_new(&eq, &other);

    // Public sizing obtains fresh workspaces and provides independent references.
    double expected_a = gkyl_tok_geo_separatrix_arc(&block, geo_a);
    double expected_b = gkyl_tok_geo_separatrix_arc(&other, geo_b);
    TEST_ASSERT(expected_a > 0 && expected_b > 0);
    TEST_CHECK(fabs(expected_a - expected_b) > 1e-6);
    struct tok_optional_workspace *work_a = tok_optional_workspace_new(NULL);
    struct tok_optional_workspace *work_b = tok_optional_workspace_new(NULL);
    TEST_CHECK(tok_optional_separatrix_arc(&block, geo_a, work_a) == expected_a);
    TEST_CHECK(tok_optional_separatrix_arc(&other, geo_b, work_b) == expected_b);

    // Releasing B must not free A's retained trace buffers; A remains reusable.
    tok_optional_workspace_release(work_b);
    TEST_CHECK(tok_optional_separatrix_arc(&block, geo_a, work_a) == expected_a);
    tok_optional_workspace_release(work_a);
    gkyl_tok_geo_release(geo_b);
    gkyl_tok_geo_release(geo_a);
  }

  // An operation that never populates its caches still has a valid release path.
  tok_optional_workspace_release(tok_optional_workspace_new(NULL));
}

// Different equilibria, plate callbacks and wall targets must not reuse stale
// construction caches. Compare both directions with independently constructed references.
static void
test_tok_optional_cache_lifetime_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .eqdsk_cocos_index = 3,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
    .half_domain = true,
    .straight_xpt_ray = true,
    .extend_to_limiter = true,
    .plate_spec = true,
    .plate_func_lower = tok_inner_plate,
    .plate_func_upper = tok_inner_upper_plate,
    .rmin = 0.1,
    .rmax = 2.0,
    .rleft = 0.2,
    .rright = 1.5,
    .rclose = 0.2,
    .zmin = -1.4,
    .zmax = 1.4,
  };
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
  char path[] = "/tmp/gkyl-cache-field-XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  close(fd);
  tok_write_field_variant(eq.filepath, path, tok->efit->nr, tok->efit->nz, false);
  char poloidal_path[] = "/tmp/gkyl-cache-poloidal-XXXXXX";
  fd = mkstemp(poloidal_path);
  TEST_ASSERT(fd >= 0);
  close(fd);
  tok_write_field_variant(eq.filepath, poloidal_path, tok->efit->nr, tok->efit->nz, true);
  struct gkyl_efit_inp field_eq = eq;
  snprintf(field_eq.filepath, sizeof field_eq.filepath, "%s", path);
  struct gkyl_tok_geo *field_tok = gkyl_tok_geo_new(&field_eq, &block);
  TEST_CHECK(field_tok->efit->nr == tok->efit->nr && field_tok->efit->nz == tok->efit->nz);
  TEST_CHECK(field_tok->psisep == tok->psisep && field_tok->efit->simag == tok->efit->simag);
  gkyl_tok_geo_release(field_tok);

  // Change source flux data without changing physical grid or declared flux bounds.
  snprintf(field_eq.filepath, sizeof field_eq.filepath, "%s", poloidal_path);
  field_tok = gkyl_tok_geo_new(&field_eq, &block);
  TEST_CHECK(field_tok->efit->nr == tok->efit->nr && field_tok->efit->nz == tok->efit->nz);
  TEST_CHECK(
    field_tok->efit->simag == tok->efit->simag && field_tok->efit->sibry == tok->efit->sibry
  );
  for (int d = 0; d < 2; ++d) {
    TEST_CHECK(field_tok->rzgrid.lower[d] == tok->rzgrid.lower[d]);
    TEST_CHECK(field_tok->rzgrid.upper[d] == tok->rzgrid.upper[d]);
  }
  TEST_CHECK(
    memcmp(
      field_tok->efit->psizr_cubic->data, tok->efit->psizr_cubic->data,
      tok->efit->psizr_cubic->size * tok->efit->psizr_cubic->esznc
    ) != 0
  );
  gkyl_tok_geo_release(field_tok);
  gkyl_tok_geo_release(tok);

  for (int cubic = 0; cubic <= 1; ++cubic) {
    block.use_cubics = cubic;
    for (int variant = 0; variant < 5; ++variant) {
      TEST_CASE_("cubic=%d variant=%d", cubic, variant);
      struct gkyl_efit_inp other_eq = eq;
      struct gkyl_tok_geo_grid_inp other = block;
      int lower_segments[] = {30, 31}, upper_segments[] = {0, 1};
      if (variant == 0) {
        snprintf(other_eq.filepath, sizeof other_eq.filepath, "%s", path);
      }
      if (variant == 4) {
        snprintf(other_eq.filepath, sizeof other_eq.filepath, "%s", poloidal_path);
      }
      if (variant == 1) {
        other.plate_func_lower = tok_cache_lower_plate;
        other.plate_func_upper = tok_cache_upper_plate;
      }
      if (variant == 2 || variant == 3) {
        other.divertor_wall[0] =
          (struct gkyl_tok_geo_wall_target){variant == 2 ? 1 : 2, lower_segments};
        other.divertor_wall[1] = (struct gkyl_tok_geo_wall_target){1, upper_segments + 1};
      }

      // Fresh references; every public construction owns an independent workspace.
      struct gk_geometry *reference = tok_build_target_grid(eq, block);
      struct gk_geometry *other_reference = tok_build_target_grid(other_eq, other);
      double difference = 0;
      compare_nodes(
        reference->geo_corn.mc2p_nodal, other_reference->geo_corn.mc2p_nodal,
        &reference->nrange_corn, &other_reference->nrange_corn, 0, 0, &difference, "distinct inputs"
      );
      TEST_CHECK(difference > 1e-6);

      // A -> B -> A, without a test-side cache reset between calls.
      struct gk_geometry *actual = tok_build_target_grid(eq, block);
      tok_check_repeated_grid(actual, reference);
      gkyl_gk_geometry_release(actual);
      actual = tok_build_target_grid(other_eq, other);
      tok_check_repeated_grid(actual, other_reference);
      gkyl_gk_geometry_release(actual);

      // A failed query with a different explicit target must not poison A.
      struct gkyl_tok_geo_grid_inp rejected = block;
      int invalid_target = 0;
      rejected.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){1, &invalid_target};
      tok = gkyl_tok_geo_new(&eq, &rejected);
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&rejected, tok) == -1);
      gkyl_tok_geo_release(tok);
      actual = tok_build_target_grid(eq, block);
      tok_check_repeated_grid(actual, reference);
      gkyl_gk_geometry_release(actual);
      gkyl_gk_geometry_release(other_reference);
      gkyl_gk_geometry_release(reference);
    }
  }
  TEST_CHECK(unlink(path) == 0);
  TEST_CHECK(unlink(poloidal_path) == 0);
}

// Compare full maps from callback continuation and active explicit wall targets.
static void
test_tok_optional_target_maps_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
    .half_domain = true,
    .straight_xpt_ray = true,
    .extend_to_limiter = true,
    .plate_spec = true,
    .plate_func_lower = tok_target_lower_plate,
    .plate_func_upper = tok_target_upper_plate,
    .rmin = 0.1,
    .rmax = 2.,
    .rleft = 0.2,
    .rright = 1.5,
    .rclose = 0.2,
    .zmin = -1.4,
    .zmax = 1.4,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    block.use_cubics = cubic;
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      eq.eqdsk_cocos_index = cocos;
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      int segment = 30;
      TEST_ASSERT(tok->efit->limiter_n > segment + 1);
      for (int d = 0; d < 2; ++d) {
        const double *v = d ? tok->efit->limiter_Z : tok->efit->limiter_R;
        tok_target_plate.a[d] = v[segment];
        tok_target_plate.b[d] = v[segment + 1];
      }
      // End the callback halfway through the requested radial flux interval.
      // The last radial nodes therefore require a connected wall continuation.
      double midpoint = tok->psisep + tok->theta_orientation * 0.0005, rz[2];
      struct gkyl_tok_geo target = *tok;
      target.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){1, &segment};
      TEST_ASSERT(tok_divertor_wall_intersection(&target, 0, midpoint, &rz[0], &rz[1]));
      double dr = tok_target_plate.b[0] - tok_target_plate.a[0];
      double dz = tok_target_plate.b[1] - tok_target_plate.a[1];
      tok_target_plate.stop =
        ((rz[0] - tok_target_plate.a[0]) * dr + (rz[1] - tok_target_plate.a[1]) * dz) /
        (dr * dr + dz * dz);
      TEST_ASSERT(tok_target_plate.stop > 0 && tok_target_plate.stop < 1);
      double outer = tok->psisep + tok->theta_orientation * 0.001;
      gkyl_tok_geo_release(tok);

      for (int side = 0; side < 2; ++side) {
        block.half_domain = side == 0;
        block.ftype = side ? GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP :
                             GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO;
        for (int enforce = 0; enforce <= 1; ++enforce) {
          block.enforce_wall = enforce;
          tok_target_plate.reversed = false;
          struct gk_geometry *reference = tok_build_target_grid(eq, block);
          for (int variant = 0; variant < (side ? 3 : 5); ++variant) {
            TEST_CASE_(
              "cubic=%d cocos=%d side=%d enforce=%d variant=%d", cubic, cocos, side, enforce,
              variant
            );
            struct gkyl_tok_geo_grid_inp candidate = block;
            tok_target_plate.reversed = variant == 0;
            int lo[] = {30, 31}, up[] = {0, 1};
            if (variant == 1 || variant == 2) {
              // Adjacent segments may be listed in either traversal direction.
              if (variant == 2) {
                lo[0] = 31;
                lo[1] = 30;
                up[0] = 1;
                up[1] = 0;
              }
              candidate.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){2, lo};
              candidate.divertor_wall[1] = (struct gkyl_tok_geo_wall_target){2, up};
            } else if (variant == 3) {
              candidate.plate_func_lower = NULL;
            } else if (variant == 4) {
              candidate.plate_func_upper = NULL;
            }
            if (variant == 1) {
              // The equilibrium owns copies of both caller-provided segment arrays.
              struct gkyl_tok_geo *owned = gkyl_tok_geo_new(&eq, &candidate);
              lo[0] = -1;
              up[1] = -1;
              TEST_CHECK(owned->divertor_wall[0].segments[0] == 30);
              TEST_CHECK(owned->divertor_wall[1].segments[1] == 1);
              TEST_CHECK(tok_optional_plate_point(&candidate, owned, side == 0, outer, rz));
              lo[0] = 30;
              up[1] = 1;
              gkyl_tok_geo_release(owned);
            }
            struct gk_geometry *actual = tok_build_target_grid(eq, candidate);
            double error = 0;
            compare_nodes(
              actual->geo_corn.mc2p_nodal, reference->geo_corn.mc2p_nodal, &actual->nrange_corn,
              &reference->nrange_corn, 0, 0, &error, "active wall target map"
            );
            TEST_CHECK(error < 1e-7);
            TEST_MSG("corner-map error %.17g", error);
            error = 0;
            compare_interior_geometry(actual, reference, 0, 0, &error);
            TEST_CHECK(error < 1e-5);
            TEST_MSG("interior metric error %.17g", error);
            gkyl_gk_geometry_release(actual);
          }
          gkyl_gk_geometry_release(reference);

          // Wall enforcement alone must not enable continuation or explicit targets.
          tok_target_plate.reversed = false;
          struct gkyl_tok_geo_grid_inp disabled = block;
          disabled.extend_to_limiter = false;
          int upper_segment = 1;
          disabled.divertor_wall[1] = (struct gkyl_tok_geo_wall_target){1, &upper_segment};
          disabled.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){1, &segment};
          tok = gkyl_tok_geo_new(&eq, &disabled);
          TEST_CHECK(!gkyl_tok_geo_check_plate_coverage(tok, &disabled, outer));
          TEST_CHECK(!tok_optional_plate_point(&disabled, tok, side == 0, outer, rz));
          gkyl_tok_geo_release(tok);
        }
      }
    }
  }
}

// An unusable inactive target may use its auxiliary callback; an active target may not.
static void
test_tok_optional_inactive_target_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    TEST_CASE_("cubic=%d", cubic);
    struct gkyl_tok_geo_grid_inp block = {
      .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
      .half_domain = true,
      .extend_to_limiter = true,
      .straight_xpt_ray = true,
      .use_cubics = cubic,
      .plate_spec = true,
      .plate_func_lower = tok_inner_plate,
      .plate_func_upper = tok_inner_upper_plate,
      .rmin = 0.1,
      .rmax = 2.,
      .rleft = 0.2,
      .rright = 1.5,
      .rclose = 0.2,
      .zmin = -1.4,
      .zmax = 1.4,
    };
    struct gkyl_array *reference = NULL;
    double arc = tok_check_optional_inner_plate_grid(eq, block, false, &reference);

    // The inactive upper target may be unreachable or intersect the opposite leg.
    int segments[] = {0, 5};
    for (int kind = 0; kind < 2; ++kind) {
      TEST_CASE_("cubic=%d target=%s", cubic, kind ? "wrong leg" : "no root");
      block.divertor_wall[1] = (struct gkyl_tok_geo_wall_target){1, &segments[kind]};
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      double rz[2];
      bool found = tok_divertor_wall_intersection(tok, 1, tok->psisep, &rz[0], &rz[1]);
      TEST_ASSERT(found == (kind == 1));
      TEST_CHECK(tok_plate_coverage_status(tok, &block, tok->psisep) == 0);
      if (found) {
        struct gkyl_tok_geo bounded = *tok;
        bounded.rmin = block.rmin;
        bounded.rmax = block.rmax;
        TEST_ASSERT(!tok_plate_on_expected_leg(&bounded, rz, true));
      }
      gkyl_tok_geo_release(tok);
      double actual = tok_check_optional_inner_plate_grid(eq, block, false, &reference);
      TEST_CHECK(fabs(actual - arc) < 1e-12);

      // The identical target must reject when the upper block owns that material face,
      // even though the callback still supplies a valid strike.
      block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP;
      tok = gkyl_tok_geo_new(&eq, &block);
      TEST_CHECK(!tok_optional_plate_point(&block, tok, false, tok->psisep, rz));
      TEST_CHECK(tok_plate_coverage_status(tok, &block, tok->psisep) == 1);
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
      tok_check_extent_rejected(&block, tok);
      gkyl_tok_geo_release(tok);
      block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO;
    }
    gkyl_array_release(reference);

    // Isolate window validation in the endpoint resolver: segment one intersects
    // the correct leg at R~0.378, outside a window that still contains the callback
    // strike at R~0.229. This narrow window is not a full X-point block grid.
    TEST_CASE_("cubic=%d target=outside window", cubic);
    int segment = 1;
    block.divertor_wall[1] = (struct gkyl_tok_geo_wall_target){1, &segment};
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    double rz[2];
    TEST_ASSERT(tok_divertor_wall_intersection(tok, 1, tok->psisep, &rz[0], &rz[1]));
    struct gkyl_tok_geo bounded = *tok;
    bounded.rmin = block.rmin;
    bounded.rmax = block.rmax;
    TEST_ASSERT(tok_plate_on_expected_leg(&bounded, rz, true));
    // A valid active target is retained before the window excludes it.
    double target_r = rz[0], target_z = rz[1];
    block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP;
    TEST_CHECK(tok_optional_plate_point(&block, tok, false, tok->psisep, rz));
    TEST_CHECK(tok_plate_coverage_status(tok, &block, tok->psisep) == 0);
    TEST_CHECK(fabs(rz[0] - target_r) < 1e-12 && fabs(rz[1] - target_z) < 1e-12);
    block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO;
    block.rmax = 0.3;
    TEST_ASSERT(rz[0] > block.rmax);
    TEST_CHECK(tok_optional_plate_point(&block, tok, false, tok->psisep, rz));
    TEST_CHECK(rz[0] > block.rmin && rz[0] < block.rmax && fabs(rz[1] - 1.4) < 1e-12);
    block.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP;
    TEST_CHECK(!tok_optional_plate_point(&block, tok, false, tok->psisep, rz));
    TEST_CHECK(tok_plate_coverage_status(tok, &block, tok->psisep) == 1);
    gkyl_tok_geo_release(tok);
  }
}

// Horizontal ASDEX targets bracket the two separatrix strikes below the lower X-point.
static void
tok_asdex_outer_plate(double s, double *rz)
{
  rz[0] = 1.4 + 0.6 * s;
  rz[1] = -1.0;
}

static void
tok_asdex_inner_plate(double s, double *rz)
{
  rz[0] = 0.8 + 0.6 * s;
  rz[1] = -1.0;
}

// Check the common plate selection for both PF pairs and the full/split LSN SOL contour.
static void
tok_check_pair_callback_window(bool lsn)
{
  const enum gkyl_tok_geo_type pf_types[] = {
    GKYL_GEOMETRY_TOKAMAK_PF_LO_L, GKYL_GEOMETRY_TOKAMAK_PF_LO_R, GKYL_GEOMETRY_TOKAMAK_PF_UP_L,
    GKYL_GEOMETRY_TOKAMAK_PF_UP_R
  };
  const enum gkyl_tok_geo_type sol_types[] = {
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO, GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID,
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP, GKYL_GEOMETRY_TOKAMAK_LSN_SOL
  };
  struct gkyl_efit_inp eq = {.reflect = !lsn, .rz_poly_order = 2, .flux_poly_order = 1};
  strcpy(
    eq.filepath,
    lsn ? "gyrokinetic/data/eqdsk/asdex.geqdsk" : "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk"
  );
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int b = 0; b < 4; ++b) {
      bool upper = !lsn && b >= 2, full = lsn && b == 3;
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = lsn ? sol_types[b] : pf_types[b],
        .straight_xpt_ray = true,
        .use_cubics = cubic,
        .rleft = lsn ? 0.8 : 0.2,
        .rright = lsn ? 2.5 : 1.5,
        .rmin = lsn ? 0.75 : 0.1,
        .rmax = lsn ? 2.65 : 2.0,
        .zmax = lsn ? 1.0 : 1.4,
        .zmin_left = lsn ? -1.0 : -1.4,
        .zmin_right = lsn ? -1.0 : -1.4,
        .zmax_left = 1.4,
        .zmax_right = 1.4,
        .plate_func_lower = lsn ? tok_asdex_outer_plate :
                                  (upper ? tok_inner_upper_plate : tok_outer_plate),
        .plate_func_upper = lsn ? tok_asdex_inner_plate :
                                  (upper ? tok_outer_upper_plate : tok_inner_plate),
      };
      TEST_CASE_("lsn=%d cubic=%d block=%d", lsn, cubic, b);
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      double fixed = full ? 0 : gkyl_tok_geo_separatrix_arc(&block, tok);
      TEST_ASSERT(full || fixed > 0);
      block.plate_spec = true;
      double arc = full ? 0 : gkyl_tok_geo_separatrix_arc(&block, tok);
      TEST_CHECK(full || fabs(arc - fixed) < 1e-8);

      // Read actual strikes to clip each boundary independently of the equilibrium's scale.
      struct gkyl_tok_geo bounded = *tok;
      bounded.rmin = block.rmin;
      bounded.rmax = block.rmax;
      bounded.plate_spec = true;
      bounded.plate_func_lower = block.plate_func_lower;
      bounded.plate_func_upper = block.plate_func_upper;
      struct plate_ctx pctx = {.geo = &bounded};
      struct arc_length_ctx row = {0};
      TEST_ASSERT(tok_try_set_pf_plates(&block, &row, &pctx, tok->psisep, upper));
      double inner = fmin(row.rplate, row.rplate_upper), outer = fmax(row.rplate, row.rplate_upper);

      // Optional setup applies the same leg/window checks to both SOL and PF slots.
      struct gkyl_tok_geo_grid_inp optional = block;
      optional.extend_to_limiter = true;
      double rz[2];
      TEST_CHECK(tok_optional_plate_point(&optional, &bounded, true, tok->psisep, rz));
      TEST_CHECK(tok_optional_plate_point(&optional, &bounded, false, tok->psisep, rz));
      double theta_lo, theta_up;
      optional.straight_xpt_ray = false;
      gkyl_tok_geo_set_extent(&optional, &bounded, &theta_lo, &theta_up);
      TEST_CHECK(gkyl_is_dfinite(theta_lo) && gkyl_is_dfinite(theta_up) && theta_up > theta_lo);

      // Reject clipped strikes, either duplicated plate, and reversed callback ordering.
      for (int bad = 0; bad < 5; ++bad) {
        TEST_CASE_("lsn=%d cubic=%d block=%d invalid=%d", lsn, cubic, b, bad);
        struct gkyl_tok_geo_grid_inp invalid = block;
        if (bad == 0) {
          invalid.rmin = inner + 1e-5;
        }
        if (bad == 1) {
          invalid.rmax = outer - 1e-5;
        }
        if (bad == 2 || bad == 4) {
          invalid.plate_func_lower = block.plate_func_upper;
        }
        if (bad == 3 || bad == 4) {
          invalid.plate_func_upper = block.plate_func_lower;
        }
        bounded.rmin = invalid.rmin;
        bounded.rmax = invalid.rmax;
        bounded.plate_func_lower = invalid.plate_func_lower;
        bounded.plate_func_upper = invalid.plate_func_upper;
        TEST_CHECK(!tok_try_set_pf_plates(&invalid, &row, &pctx, tok->psisep, upper));

        optional = invalid;
        optional.extend_to_limiter = true;
        TEST_CHECK(
          !tok_optional_plate_point(&optional, &bounded, true, tok->psisep, rz) ||
          !tok_optional_plate_point(&optional, &bounded, false, tok->psisep, rz)
        );
        TEST_CHECK(gkyl_tok_geo_separatrix_arc(&optional, &bounded) == -1);
        optional.straight_xpt_ray = false;
        tok_check_extent_rejected(&optional, &bounded);

        // Full LSN extents are fixed labels; it validates the plates while preparing each row.
        if (!full) {
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&invalid, tok) == -1);
          TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &invalid) == -1);
          for (int ray = 0; ray <= 1; ++ray) {
            invalid.straight_xpt_ray = ray;
            tok_check_extent_rejected(&invalid, &bounded);
          }
        }
      }

      // A rejected query must not alter the equilibrium or a subsequent valid query.
      TEST_CHECK(full || gkyl_tok_geo_separatrix_arc(&block, tok) == arc);
      gkyl_tok_geo_release(tok);
    }
  }
}

static void
test_tok_pf_callback_window_ho(void)
{
  tok_check_pair_callback_window(false);
}

static void
test_tok_lsn_callback_window_ho(void)
{
  tok_check_pair_callback_window(true);
}

// The lower inner target used by the multiblock STEP regression.
static void
tok_step_inner_plate(double s, double *rz)
{
  rz[0] = 1.651 + (1.8 - 1.651) * s;
  rz[1] = -(6.331 + (6.777 - 6.331) * s);
}

// Nearby roots across a DG cell face belong to the same divertor leg.
static void
test_tok_sol_callback_dg_jump_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/step.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO,
    .half_domain = true,
    .plate_spec = true,
    .plate_func_lower = tok_step_inner_plate,
    .rleft = 2.0,
    .rright = 5.2,
    .rmin = 0.0,
    .rmax = 6.2,
  };
  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
  tok->rmin = block.rmin;
  tok->rmax = block.rmax;

  // This regular flux row has two inner roots separated by about 2.3 mm at the strike height.
  struct arc_length_ctx row = {.psi = 1.4593065418975686, .rclose = block.rleft};
  TEST_ASSERT(tok_try_set_sol_strikes(&block, tok, &row));
  double radius[16], slope[16], dr[16], dz[16];
  int nr = gkyl_tok_geo_R_psiZ(tok, row.psi, row.zmin, 16, radius, slope, dr, dz);
  TEST_ASSERT(nr > 1);
  double nearest = radius[0];
  for (int root = 1; root < nr; ++root) {
    if (fabs(radius[root] - block.rleft) < fabs(nearest - block.rleft)) {
      nearest = radius[root];
    }
  }
  TEST_CHECK(fabs(nearest - row.rplate) > 1e-3);

  // Retain the actual plate intersection, including when its upper partner is reflected.
  double flux[4];
  tok_test_flux_gradient(tok, (double[]){row.rplate, row.zmin}, flux);
  TEST_CHECK(fabs(flux[0] - row.psi) < 1e-10);
  TEST_CHECK(fabs(row.rplate_upper - row.rplate) < 1e-10);
  TEST_CHECK(fabs(row.zmax + row.zmin) < 1e-10);

  // The window constrains the actual strike, not the neighboring root used to identify the expected divertor leg.
  TEST_ASSERT(nearest > row.rplate);
  tok->rmax = 0.5 * (nearest + row.rplate);
  TEST_CHECK(tok_try_set_sol_strikes(&block, tok, &row));
  gkyl_tok_geo_release(tok);
}

// Follow both legs of a private-flux surface away from the X-point. Neither a crossing of the same
// surface behind the inner wall nor the absence of a second crossing may change the leg.
static void
test_tok_strike_leg_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_shot203877_ms655.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_PF_LO_R,
    .half_domain = true,
    .rleft = 0.3,
    .rright = 1.6,
    .rmin = 0.1, // Includes the crossings behind the wall.
    .rmax = 1.6,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    block.use_cubics = cubic;
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    tok->rmin = block.rmin;
    tok->rmax = block.rmax;
    const double *zx = cubic ? tok->efit->Zxpt_cubic : tok->efit->Zxpt;
    double psi = tok->psisep - 0.01 * (tok->psisep - tok->efit->simag);
    for (int upper = 0; upper <= 1; ++upper) {
      TEST_CASE_("cubic=%d upper=%d", cubic, upper);
      int behind_wall = 0, single = 0;
      for (int inboard = 0; inboard <= 1; ++inboard) {
        // Start 0.12 m beyond the X-point, where the legs are near R = 0.48 and 0.68 m. The inboard
        // leg meets the wall soon after, the outboard leg continues to the floor.
        double strike[] = {inboard ? 0.48 : 0.68, 0};
        for (double drop = 0.12; drop < (inboard ? 0.16 : 0.45); drop += 0.005) {
          double depth = fabs(zx[0] - tok->zmaxis) + drop;
          strike[1] = tok->zmaxis + (upper ? depth : -depth);
          double radius[16], slope[16], dr[16], dz[16];
          int nr = gkyl_tok_geo_R_psiZ(tok, psi, strike[1], 16, radius, slope, dr, dz);
          TEST_ASSERT(nr > 0);
          double next = radius[0], innermost = radius[0];
          for (int root = 1; root < nr; ++root) {
            if (fabs(radius[root] - strike[0]) < fabs(next - strike[0])) {
              next = radius[root];
            }
            innermost = fmin(innermost, radius[root]);
          }
          TEST_CHECK(fabs(next - strike[0]) < 0.02);
          strike[0] = next;
          TEST_CHECK(tok_plate_on_expected_leg(tok, strike, inboard));
          TEST_CHECK(!tok_plate_on_expected_leg(tok, strike, !inboard));
          TEST_MSG("strike (%g, %g) inboard=%d", strike[0], strike[1], inboard);
          behind_wall += inboard && innermost < 0.2;
          single += nr == 1;
        }
      }
      // Both situations must occur for this test to mean anything.
      TEST_CHECK(behind_wall > 0);
      TEST_CHECK(single > 0);
      TEST_MSG("crossings behind the wall %d, single crossings %d", behind_wall, single);
    }
    gkyl_tok_geo_release(tok);
  }
}

// A separatrix strike faces the magnetic axis whichever side of the separatrix roundoff puts its flux,
// so it needs no X-point. A strike beyond the accepted flux residual is in the private flux and still
// faces the X-point.
static void
test_tok_strike_separatrix_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_shot203877_ms655.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_PF_LO_R,
    .half_domain = true,
    .rleft = 0.3,
    .rright = 1.6,
    .rmin = 0.1,
    .rmax = 1.6,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    block.use_cubics = cubic;
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    tok->rmin = block.rmin;
    tok->rmax = block.rmax;
    const double *rx = cubic ? tok->efit->Rxpt_cubic : tok->efit->Rxpt;
    const double *zx = cubic ? tok->efit->Zxpt_cubic : tok->efit->Zxpt;
    int *num_xpts = cubic ? &tok->efit->num_xpts_cubic : &tok->efit->num_xpts;
    int saved = *num_xpts;
    double to_sol = tok->psisep > tok->efit->simag ? 1 : -1;
    double accepted = 1e-9 * fmax(1., fabs(tok->psisep));
    for (int upper = 0; upper <= 1; ++upper) {
      for (int inboard = 0; inboard <= 1; ++inboard) {
        TEST_CASE_("cubic=%d upper=%d inboard=%d", cubic, upper, inboard);
        // The inboard leg meets the crossing behind the wall about 0.27 m beyond the X-point; stop
        // short of that turning point, where the two legs cannot be told apart.
        for (double drop = 0.04; drop < (inboard ? 0.24 : 0.48); drop += 0.02) {
          double depth = fabs(zx[0] - tok->zmaxis) + drop;
          double strike[] = {0, tok->zmaxis + (upper ? depth : -depth)};
          double radius[16], slope[16], dr[16], dz[16];
          int nr = gkyl_tok_geo_R_psiZ(tok, tok->psisep, strike[1], 16, radius, slope, dr, dz);
          // Each leg is the separatrix crossing nearest the X-point on its side.
          bool found = false;
          for (int root = 0; root < nr; ++root) {
            if ((inboard ? radius[root] < rx[0] : radius[root] > rx[0]) &&
                (!found || fabs(radius[root] - rx[0]) < fabs(strike[0] - rx[0]))) {
              strike[0] = radius[root];
              found = true;
            }
          }
          TEST_ASSERT(found);

          // Move the strike into the private flux by half and by twice the accepted residual.
          double flux[3];
          tok_test_flux_gradient(tok, strike, flux);
          double grad2 = flux[1] * flux[1] + flux[2] * flux[2];
          for (int beyond = 0; beyond <= 1; ++beyond) {
            double shift = (beyond ? 2 : 0.5) * accepted;
            double moved[] = {
              strike[0] - to_sol * shift * flux[1] / grad2,
              strike[1] - to_sol * shift * flux[2] / grad2
            };
            double offset = to_sol * (tok_eval_psi_rz(tok, moved[0], moved[1]) - tok->psisep);
            TEST_CHECK(fabs(offset + shift) < 0.1 * accepted);
            TEST_CHECK(tok_plate_on_expected_leg(tok, moved, inboard));
            TEST_CHECK(!tok_plate_on_expected_leg(tok, moved, !inboard));
            *num_xpts = 0;
            TEST_CHECK(tok_plate_on_expected_leg(tok, moved, inboard) == !beyond);
            TEST_CHECK(!tok_plate_on_expected_leg(tok, moved, !inboard));
            *num_xpts = saved;
            TEST_MSG("strike (%g, %g) flux offset %g", moved[0], moved[1], offset);
          }
        }
      }
    }
    gkyl_tok_geo_release(tok);
  }
}

// Wide SOL rows can strike tall plates beside or above the X-point, where the leg no longer leads
// toward it.
static void
test_tok_strike_beside_xpt_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO,
    .rleft = 0.8,
    .rright = 2.5,
    .rmin = 0.8,
    .rmax = 2.5,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    TEST_CASE_("cubic=%d", cubic);
    block.use_cubics = cubic;
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    tok->rmin = block.rmin;
    tok->rmax = block.rmax;
    double zx = cubic ? tok->efit->Zxpt_cubic[0] : tok->efit->Zxpt[0];
    double psi = tok->psisep + 0.08 * (tok->psisep - tok->efit->simag);
    for (double dz = -0.1; dz < 0.16; dz += 0.01) {
      double radius[16], slope[16], dr[16], dz_root[16];
      int nr = gkyl_tok_geo_R_psiZ(tok, psi, zx + dz, 16, radius, slope, dr, dz_root);
      TEST_ASSERT(nr >= 2);
      for (int inboard = 0; inboard <= 1; ++inboard) {
        // The plates meet this row near R = 1.2 and 1.7 m.
        double strike[] = {radius[0], zx + dz}, near = inboard ? 1.2 : 1.7;
        for (int root = 1; root < nr; ++root) {
          if (fabs(radius[root] - near) < fabs(strike[0] - near)) {
            strike[0] = radius[root];
          }
        }
        TEST_CHECK(fabs(strike[0] - near) < 0.1);
        TEST_CHECK(tok_plate_on_expected_leg(tok, strike, inboard));
        TEST_CHECK(!tok_plate_on_expected_leg(tok, strike, !inboard));
        TEST_MSG("strike (%g, %g) inboard=%d", strike[0], strike[1], inboard);
      }
    }
    gkyl_tok_geo_release(tok);
  }
}

// Fixed plates outside the active EFIT grid must fail sizing without indexing an invalid cell.
static void
test_tok_fixed_plate_bounds_ho(void)
{
  const enum gkyl_tok_geo_type blocks[] = {
    GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO, GKYL_GEOMETRY_TOKAMAK_PF_LO_L,
    GKYL_GEOMETRY_TOKAMAK_PF_UP_L, GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int b = 0; b < 4; ++b) {
      bool lsn = b == 3;
      struct gkyl_efit_inp eq = {.reflect = !lsn, .rz_poly_order = 2, .flux_poly_order = 1};
      strcpy(
        eq.filepath,
        lsn ? "gyrokinetic/data/eqdsk/asdex.geqdsk" : "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk"
      );
      struct gkyl_tok_geo_grid_inp block = {
        .ftype = blocks[b],
        .straight_xpt_ray = true,
        .use_cubics = cubic,
        .rmin = lsn ? .75 : .1,
        .rmax = lsn ? 2.65 : 2.,
        .rleft = lsn ? .8 : .2,
        .rright = lsn ? 2.5 : 1.5,
        .zmin = -1.4,
        .zmax = lsn ? 1. : 1.4,
        .zmin_left = lsn ? -1.2 : -1.4,
        .zmin_right = lsn ? -1.0 : -1.4,
        .zmax_left = 1.4,
        .zmax_right = 1.4,
      };
      struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
      const struct gkyl_rect_grid *grid = cubic ? &tok->rzgrid_cubic : &tok->rzgrid;
      double arc = gkyl_tok_geo_separatrix_arc(&block, tok);
      TEST_CHECK(arc > 0);

      // Check each required strike separately, including the far-below-grid crash reproducer.
      double invalid[] = {
        grid->lower[1] - grid->dx[1], grid->upper[1] + grid->dx[1], -139.7,
        strtod("nan", NULL),          strtod("-inf", NULL),         strtod("inf", NULL)
      };
      for (int side = 0; side < 2; ++side) {
        struct gkyl_tok_geo_grid_inp bad = block;
        double *plate = b == 0 ? (side ? &bad.zmax : &bad.zmin) :
                        b == 2 ? (side ? &bad.zmax_right : &bad.zmax_left) :
                                 (side ? &bad.zmin_right : &bad.zmin_left);
        for (int i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
          TEST_CASE_("cubic=%d block=%d side=%d invalid=%d", cubic, b, side, i);
          *plate = invalid[i];
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&bad, tok) == -1);
        }

        // The wrapper that constructs its own equilibrium must return the same failure status.
        *plate = -139.7;
        TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &bad) == -1);
      }

      // Rejected queries do not change a later valid query on the same equilibrium.
      TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == arc);
      gkyl_tok_geo_release(tok);
    }
  }
}

// A split core needs both midplane crossings, and each private-flux pair needs both strikes.
static void
test_tok_core_pf_window_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  const enum gkyl_tok_geo_type pairs[][2] = {
    {GKYL_GEOMETRY_TOKAMAK_CORE_L, GKYL_GEOMETRY_TOKAMAK_CORE_R},
    {GKYL_GEOMETRY_TOKAMAK_PF_LO_L, GKYL_GEOMETRY_TOKAMAK_PF_LO_R},
    {GKYL_GEOMETRY_TOKAMAK_PF_UP_L, GKYL_GEOMETRY_TOKAMAK_PF_UP_R}
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    struct gkyl_tok_geo_grid_inp block = {
      .ftype = GKYL_GEOMETRY_TOKAMAK_CORE_L,
      .straight_xpt_ray = true,
      .use_cubics = cubic,
      .rleft = 0.2,
      .rright = 1.5,
      .rmin = 0.1,
      .rmax = 2.0,
      .zmin_left = -1.4,
      .zmin_right = -1.4,
      .zmax_left = 1.32,
      .zmax_right = 1.32,
    };
    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&eq, &block);
    for (int half = 0; half <= 1; ++half) {
      block.half_domain = half;
      for (int pair = 0; pair < 3; ++pair) {
        double arc[2];
        for (int side = 0; side < 2; ++side) {
          block.ftype = pairs[pair][side];
          TEST_CASE_("cubic=%d half_domain=%d pair=%d side=%d", cubic, half, pair, side);
          block.rmin = 0.1;
          block.rmax = 2.0;
          arc[side] = gkyl_tok_geo_separatrix_arc(&block, tok);
          TEST_CHECK(arc[side] > 0);

          // R=0.24 m clips just the lower inboard strike. The upper plates are closer to the axis in Z.
          block.rmin = 0.24;
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == (pair == 1 ? -1 : arc[side]));

          // Clip one of the required crossings while leaving its opposite branch available.
          block.rmin = pair == 0 ? 0.45 : 0.28;
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
          if (!half && side == 0) {
            TEST_CHECK(gkyl_gk_geometry_tok_separatrix_arc(eq, &block) == -1);
            tok_check_extent_rejected(&block, tok);
          }

          // Clip the outboard crossing instead. Neither side can be sized from the inboard one alone.
          block.rmin = 0.1;
          block.rmax = pair == 0 ? 1.4 : 0.6;
          TEST_CHECK(gkyl_tok_geo_separatrix_arc(&block, tok) == -1);
        }
        TEST_CHECK(arc[0] != arc[1]);
      }
    }
    gkyl_tok_geo_release(tok);
  }
}

// Exercise the R-Z metric with two almost parallel, but linearly independent, tangents.
static void
test_tok_sheared_jacobian_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P};
  gkyl_rect_grid_init(&inp.grid, 3, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){1, 1, 1});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
  inp.global = inp.local;
  inp.global_ext = inp.local_ext;
  struct gk_geometry *geo = gkyl_gk_geometry_new(NULL, &inp, false);
  gkyl_calc_metric *metric = gkyl_calc_metric_new(
    &inp.basis, &inp.grid, &inp.global, &inp.global_ext, &inp.local, &inp.local_ext, true, false
  );

  // At R=2 the tangents s*(1,1) and s*(1,1+gap) give exactly J=2*gap for either flux sign s.
  // Use binary fractions so even the one-sided radial stencil recovers its tangent exactly.
  const double gap = 0x1p-27, dr = 0x1p-10;
  geo->dzc[0] = dr;
  for (int sign = -1; sign <= 1; sign += 2) {
    for (int dir = -1; dir < 3; ++dir) {
      const struct gkyl_range *range = dir < 0 ? &geo->nrange_int : &geo->nrange_surf[dir];
      struct gkyl_array *fd = dir < 0 ? geo->geo_int.mc2p_nodal_fd :
                                        geo->geo_surf[dir].mc2p_nodal_fd;
      struct gkyl_array *theta = dir < 0 ? geo->geo_int.ddtheta_nodal :
                                           geo->geo_surf[dir].ddtheta_nodal;
      struct gkyl_array *slope = dir < 0 ? geo->geo_int.ddpsi_nodal :
                                           geo->geo_surf[dir].ddpsi_nodal;
      struct gkyl_array *bmag = dir < 0 ? geo->geo_int.bmag_nodal : geo->geo_surf[dir].bmag_nodal;
      gkyl_array_clear(slope, gap);
      // Choose R*dphi/dtheta=1 and |B| consistent with the prescribed tangents.
      gkyl_array_clear(bmag, sqrt(2 + (1 + gap) * (1 + gap)) / 2);
      for (long loc = 0; loc < range->volume; ++loc) {
        double *rzphi = gkyl_array_fetch(fd, loc), *t = gkyl_array_fetch(theta, loc);
        const int offset[] = {0, -1, 1, -2, 2};
        for (int i = 0; i < 5; ++i) {
          rzphi[3 * i] = 2 + sign * offset[i] * dr;
          rzphi[3 * i + 1] = sign * offset[i] * dr;
          rzphi[3 * i + 2] = 0.; // This synthetic map is evaluated at phi=0.
        }
        t[0] = sign;
        t[1] = sign * (1 + gap);
        t[2] = 0.5;
      }

      // Check the production volume and face updaters, including the neutral inverse metric.
      if (dir < 0) {
        gkyl_calc_metric_advance_rz_interior(metric, geo);
        gkyl_calc_metric_advance_rz_neut_interior(metric, geo);
        const double *gij = gkyl_array_cfetch(geo->geo_int.gij_neut_nodal, 0);
        TEST_CHECK(gij[5] == 2 / (gap * gap));
      } else {
        gkyl_calc_metric_advance_rz_surface(metric, dir, geo);
      }
      const struct gkyl_array *jac = dir < 0 ? geo->geo_int.jacobgeo_nodal :
                                               geo->geo_surf[dir].jacobgeo_nodal;
      for (long loc = 0; loc < range->volume; ++loc) {
        const double *j = gkyl_array_cfetch(jac, loc);
        if (dir >= 0) {
          const double *signed_jac =
            gkyl_array_cfetch(geo->geo_surf[dir].jacobgeo_signed_nodal, loc);
          TEST_CHECK(signed_jac[0] == 2 * gap);
        }
        TEST_CHECK(j[0] == 2 * gap);
        TEST_MSG("sign %d, face %d, J %.17g, expected %.17g", sign, dir, j[0], 2 * gap);
      }
    }
  }
  gkyl_calc_metric_release(metric);
  gkyl_gk_geometry_release(geo);
}

// Disposable trials obey the production sign and finite-value checks without aborting.
// Only production-consumed stencil samples must be finite; unavailable slots remain NaN.
static void
test_tok_trial_stencil_ho(void)
{
  for (int side = -1; side <= 1; ++side) {
    TEST_CASE_("radial side %d", side);
    double map[39];
    for (int n = 0; n < 39; ++n) {
      map[n] = gkyl_get_dnan();
    }
    int offsets[] = {0, side < 0 ? 6 : 3, side < 0 ? 12 : side > 0 ? 9 : 6};

    // Populate exactly the central point and the two radial samples the stencil needs.
    for (int k = 0; k < 3; ++k) {
      for (int c = 0; c < 3; ++c) {
        map[offsets[k] + c] = c == 0 ? 2.0 : 0.0;
      }
    }
    TEST_CHECK(calc_metric_rz_map_finite(map, side));

    // Every consumed coordinate, including toroidal phase, must reject NaN and infinity.
    for (int k = 0; k < 3; ++k) {
      for (int c = 0; c < 3; ++c) {
        int slot = offsets[k] + c;
        double saved = map[slot];
        for (int inf = 0; inf < 2; ++inf) {
          uint64_t bits = inf ? UINT64_C(0x7ff0000000000000) : UINT64_C(0x7ff8000000000001);
          memcpy(&map[slot], &bits, sizeof bits);
          TEST_CHECK(!calc_metric_rz_map_finite(map, side));
        }
        map[slot] = saved;
      }
    }
  }
}

static void
test_tok_trial_jacobian_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P};
  gkyl_rect_grid_init(&inp.grid, 3, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){1, 1, 1});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){0, 0, 0}, &inp.global_ext, &inp.global);
  inp.local = inp.global;
  inp.local_ext = inp.global_ext;
  struct gk_geometry *geo = gkyl_gk_geometry_new(NULL, &inp, false);
  const double dr = 0x1p-10;
  geo->dzc[0] = dr;

  // Construct valid, reversed, NaN and infinite determinants in both metric paths.
  for (int dir = -1; dir <= 1; dir += 2) {
    const struct gkyl_range *range = dir < 0 ? &geo->nrange_int : &geo->nrange_surf[dir];
    struct gkyl_array *map = dir < 0 ? geo->geo_int.mc2p_nodal_fd :
                                       geo->geo_surf[dir].mc2p_nodal_fd;
    struct gkyl_array *tangent = dir < 0 ? geo->geo_int.ddtheta_nodal :
                                           geo->geo_surf[dir].ddtheta_nodal;
    struct gkyl_array *bmag = dir < 0 ? geo->geo_int.bmag_nodal : geo->geo_surf[dir].bmag_nodal;
    struct gkyl_array *dpsi = dir < 0 ? geo->geo_int.ddpsi_nodal : geo->geo_surf[dir].ddpsi_nodal;
    gkyl_array_clear(bmag, 1);
    gkyl_array_clear(dpsi, 1);
    for (int kind = 0; kind < 4; ++kind) {
      TEST_CASE_("direction %d, determinant case %d", dir, kind);
      gkyl_array_clear(map, 0);
      gkyl_array_clear(tangent, 0);
      for (long loc = 0; loc < range->volume; ++loc) {
        double *p = gkyl_array_fetch(map, loc), *t = gkyl_array_fetch(tangent, loc);
        const int offset[] = {0, -1, 1, -2, 2};
        for (int k = 0; k < 5; ++k) {
          p[3 * k] = 2 + (kind == 1 ? -1 : 1) * offset[k] * dr;
        }
        t[1] = 1;
        t[2] = 0.5;
        if (kind >= 2) {
          // Preserve the nonfinite payload even under the production fast-math flags.
          uint64_t bits = kind == 2 ? UINT64_C(0x7ff8000000000001) : UINT64_C(0x7ff0000000000000);
          memcpy(&t[1], &bits, sizeof bits);
        }
      }
      gkyl_calc_metric *metric = gkyl_calc_metric_new(
        &inp.basis, &inp.grid, &inp.global, &inp.global_ext, &inp.local, &inp.local_ext, false,
        false
      );
      gkyl_calc_metric_set_signed_jacobian_guard_nonfatal(metric, true);
      if (dir < 0) {
        gkyl_calc_metric_advance_rz_interior(metric, geo);
      } else {
        gkyl_calc_metric_advance_rz_surface(metric, dir, geo);
      }
      TEST_CHECK(gkyl_calc_metric_signed_jacobian_valid(metric) == (kind == 0));
      gkyl_calc_metric_release(metric);
    }
  }
  gkyl_gk_geometry_release(geo);
}

// Check the normal correction on both physical radial ends and both copies of a partition face.
static void
test_tok_radial_face_metric_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P};
  gkyl_rect_grid_init(&inp.grid, 3, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){2, 1, 1});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){0, 0, 0}, &inp.global_ext, &inp.global);

  for (int part = 0; part < 2; ++part) {
    int cell[] = {inp.global.lower[0] + part, inp.global.lower[1], inp.global.lower[2]};
    gkyl_range_init(&inp.local, 3, cell, cell);
    inp.local_ext = inp.local;
    struct gk_geometry *geo = gkyl_gk_geometry_new(NULL, &inp, false);
    gkyl_calc_metric *metric = gkyl_calc_metric_new(
      &inp.basis, &inp.grid, &inp.global, &inp.global_ext, &inp.local, &inp.local_ext, true, false
    );
    const struct gkyl_range *range = &geo->nrange_surf[0];
    const double dr = 0x1p-10;
    geo->dzc[0] = dr;

    // At R=2 choose |grad psi|=1, F=±3/4, dpsi/dx=5, and poloidal theta tangent ±(3,4).
    // The equilibrium then gives |B|=5/8, dphi/dtheta=±15/8 and the physical face J=50.
    gkyl_array_clear(geo->geo_surf[0].bmag_nodal, 5. / 8);
    gkyl_array_clear(geo->geo_surf[0].ddpsi_nodal, 5.);
    for (int sign = -1; sign <= 1; sign += 2) {
      TEST_CASE_("radial partition %d, field sign %d", part, sign);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, range);
      while (gkyl_range_iter_next(&it)) {
        long loc = gkyl_range_idx(range, it.idx);
        bool boundary = it.idx[0] == (part == 0 ? range->lower[0] : range->upper[0]);
        // Give the physical stencil a reversed normal and the internal stencil twice the true normal.
        // Both have the same projection along the poloidal tangent.
        double k = boundary ? -1. : 2.;
        double *pos = gkyl_array_fetch(geo->geo_surf[0].mc2p_nodal_fd, loc);
        const int offset[] = {0, -1, 1, -2, 2};
        for (int i = 0; i < 5; ++i) {
          pos[3 * i] = 2 + offset[i] * dr * sign * (3 + 4 * k);
          pos[3 * i + 1] = offset[i] * dr * sign * (4 - 3 * k);
          pos[3 * i + 2] = 0.0; // Explicit toroidal angle for every synthetic stencil point.
        }
        double *t = gkyl_array_fetch(geo->geo_surf[0].ddtheta_nodal, loc);
        t[0] = 3 * sign;
        t[1] = 4 * sign;
        t[2] = sign * 15. / 8;
      }
      gkyl_calc_metric_advance_rz_surface(metric, 0, geo);

      gkyl_range_iter_init(&it, range);
      while (gkyl_range_iter_next(&it)) {
        long loc = gkyl_range_idx(range, it.idx);
        bool boundary = it.idx[0] == (part == 0 ? range->lower[0] : range->upper[0]);
        const double *jac = gkyl_array_cfetch(geo->geo_surf[0].jacobgeo_nodal, loc);
        const double *basis = gkyl_array_cfetch(geo->geo_surf[0].dxdz_nodal, loc);
        const double *signed_jac = gkyl_array_cfetch(geo->geo_surf[0].jacobgeo_signed_nodal, loc);
        TEST_CHECK(signed_jac[0] == jac[0]);
        TEST_CHECK(fabs(jac[0] - (boundary ? 50. : 100.)) < 1e-12);
        TEST_CHECK(fabs(basis[0] - sign * (boundary ? 7. : 11.)) < 1e-13);
        TEST_CHECK(fabs(basis[2] - sign * (boundary ? 1. : -2.)) < 1e-13);
        if (boundary) {
          TEST_CHECK(fabs(basis[7] - sign * 15. / 4) < 1e-13);
        }
      }
    }
    gkyl_calc_metric_release(metric);
    gkyl_gk_geometry_release(geo);
  }
}

// Check the local roundoff criterion for well-conditioned and nearly parallel tangents.
static void
test_tok_metric_duality_ho(void)
{
  const double cart[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double dual[9], product;
  int pair[2];

  // On an orthogonal unit grid a wrong scale or shear is visible in every entry.
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      memcpy(dual, cart, sizeof dual);
      dual[3 * j + i] += 0x1p-30;
      TEST_CHECK(gkyl_calc_metric_duality_residual(cart, dual, 1.0, pair, &product) > 1.0);
      TEST_CHECK(pair[0] == i && pair[1] == j && product == dual[3 * j + i]);
    }
  }

  // Almost parallel unit-scale tangents have duals of order 2^34. Perturb one dual
  // component by one ulp: an absolute tolerance of 1e-6 would reject this basis.
  const double large = 0x1p34, jac = 1.0 / large;
  const double tan[9] = {1, 1, 0, 1, 1 + jac, 0, 0, 0, 1};
  double sheared_dual[9] = {large + 1, -large, 0, -large, large, 0, 0, 0, 1};
  TEST_CHECK(gkyl_calc_metric_duality_residual(tan, sheared_dual, jac, pair, &product) == 0.0);
  sheared_dual[4] = nextafter(large, 2.0 * large);
  double residual = gkyl_calc_metric_duality_residual(tan, sheared_dual, jac, pair, &product);
  TEST_CHECK(residual > 0.0 && residual < 1.0);
  TEST_CHECK(fabs(product - (pair[0] == pair[1])) > 1e-6);

  // Invalid bases still fail under the production fast-math flags.
  memcpy(dual, cart, sizeof dual);
  dual[0] = -1.0;
  TEST_CHECK(gkyl_calc_metric_duality_residual(cart, dual, 1.0, pair, &product) < 0.0);
  const uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
  memcpy(dual, &nan_bits, sizeof nan_bits);
  TEST_CHECK(gkyl_calc_metric_duality_residual(cart, dual, 1.0, pair, &product) < 0.0);
  TEST_CHECK(gkyl_calc_metric_duality_residual(cart, cart, 0.0, pair, &product) < 0.0);
}

#ifdef GKYL_HAVE_CUDA
// Verify the signed face array is copied and attached to the device geometry in each direction.
static void
test_tok_signed_face_jacobian_dev(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P};
  gkyl_rect_grid_init(&inp.grid, 3, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){1, 1, 1});
  gkyl_cart_modal_serendip(&inp.basis, 3, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);
  inp.global = inp.local;
  inp.global_ext = inp.local_ext;
  struct gk_geometry *host = gkyl_gk_geometry_new(NULL, &inp, false);

  // Distinct signed values detect either a swapped face or a copy from the volume-factor array.
  for (int dir = 0; dir < 3; ++dir) {
    gkyl_array_clear(host->geo_surf[dir].jacobgeo_signed_nodal, -(dir + 1.0));
  }
  struct gk_geometry *dev = gkyl_gk_geometry_new(host, &inp, true);
  struct gk_geometry device_header;
  gkyl_cu_memcpy(&device_header, dev->on_dev, sizeof device_header, GKYL_CU_MEMCPY_D2H);
  for (int dir = 0; dir < 3; ++dir) {
    struct gkyl_array *src = dev->geo_surf[dir].jacobgeo_signed_nodal;
    struct gkyl_array *dst = host->geo_surf[dir].jacobgeo_signed_nodal;
    TEST_CHECK(device_header.geo_surf[dir].jacobgeo_signed_nodal == src->on_dev);
    gkyl_array_clear(dst, 0.0);
    gkyl_array_copy(dst, src);
    for (long loc = 0; loc < host->nrange_surf[dir].volume; ++loc) {
      const double *jac = gkyl_array_cfetch(dst, loc);
      TEST_CHECK(jac[0] == -(dir + 1.0));
    }
  }
  gkyl_gk_geometry_release(dev);
  gkyl_gk_geometry_release(host);
}
#endif

TEST_LIST = {
  {"gk_geo_tok_optional_workspace_ho", test_tok_optional_workspace_ho},
  {"gk_geo_tok_optional_cache_lifetime_ho", test_tok_optional_cache_lifetime_ho},
  {"gk_geo_tok_plate_coverage_ho", test_tok_plate_coverage_ho},
  {"gk_geo_tok_optional_closed_core_ho", test_tok_optional_closed_core_ho},
  {"gk_geo_tok_optional_relative_theta_ho", test_tok_optional_relative_theta_ho},
  {"gk_geo_tok_trial_stencil_ho", test_tok_trial_stencil_ho},
  {"gk_geo_tok_trial_jacobian_ho", test_tok_trial_jacobian_ho},
#ifdef GKYL_HAVE_CUDA
  {"gk_geo_tok_signed_face_jacobian_dev", test_tok_signed_face_jacobian_dev},
#endif
  {"gk_geo_tok_metric_duality_ho", test_tok_metric_duality_ho},
  {"gk_geo_tok_radial_face_metric_ho", test_tok_radial_face_metric_ho},
  {"gk_geo_tok_sheared_jacobian_ho", test_tok_sheared_jacobian_ho},
  {"gk_geo_tok_separatrix_arc_ho", test_tok_separatrix_arc_ho},
  {"gk_geo_tok_one_xpt_sizing_ho", test_tok_one_xpt_sizing_ho},
  {"gk_geo_tok_half_sol_plates_ho", test_tok_half_sol_plates_ho},
  {"gk_geo_tok_optional_plate_window_ho", test_tok_optional_plate_window_ho},
  {"gk_geo_tok_optional_iwl_multi_plate_ho", test_tok_optional_iwl_multi_plate_ho},
  {"gk_geo_tok_optional_pf_multi_plate_ho", test_tok_optional_pf_multi_plate_ho},
  {"gk_geo_tok_optional_reflected_multi_plate_ho", test_tok_optional_reflected_multi_plate_ho},
  {"gk_geo_tok_optional_extent_chain_ho", test_tok_optional_extent_chain_ho},
  {"gk_geo_tok_optional_target_maps_ho", test_tok_optional_target_maps_ho},
  {"gk_geo_tok_optional_inactive_target_ho", test_tok_optional_inactive_target_ho},
  {"gk_geo_tok_sol_strike_window_ho", test_tok_sol_strike_window_ho},
  {"gk_geo_tok_sol_callback_window_ho", test_tok_sol_callback_window_ho},
  {"gk_geo_tok_pf_callback_window_ho", test_tok_pf_callback_window_ho},
  {"gk_geo_tok_lsn_callback_window_ho", test_tok_lsn_callback_window_ho},
  {"gk_geo_tok_sol_callback_dg_jump_ho", test_tok_sol_callback_dg_jump_ho},
  {"gk_geo_tok_strike_leg_ho", test_tok_strike_leg_ho},
  {"gk_geo_tok_strike_separatrix_ho", test_tok_strike_separatrix_ho},
  {"gk_geo_tok_strike_beside_xpt_ho", test_tok_strike_beside_xpt_ho},
  {"gk_geo_tok_fixed_plate_bounds_ho", test_tok_fixed_plate_bounds_ho},
  {"gk_geo_tok_core_pf_window_ho", test_tok_core_pf_window_ho},
  {"gk_geo_tok_block_relative_theta_ho", test_tok_block_relative_theta_ho},
  {"gk_geo_tok_lsn_sol_arc_ho", test_tok_lsn_sol_arc_ho},
  {"gk_geo_tok_lsn_shared_separatrix_ho", test_tok_lsn_shared_separatrix_ho},
  {"gk_geo_tok_half_dn_shared_separatrix_ho", test_tok_half_dn_shared_separatrix_ho},
  {"gk_geo_tok_full_dn_shared_separatrix_ho", test_tok_full_dn_shared_separatrix_ho},
  {"gk_geo_tok_lsn_core_xptcut_ho", test_tok_lsn_core_xptcut_ho},
  {"gk_geo_tok_upper_pf_ray_placement_ho", test_tok_upper_pf_ray_placement_ho},
  {"gk_geo_tok_pf_ray_placement_ho", test_tok_pf_ray_placement_ho},
  {"gk_geo_tok_lsn_upper_trace_ho", test_tok_lsn_upper_trace_ho},
  {"gk_geo_tok_full_dn_sol_rays_ho", test_tok_full_dn_sol_rays_ho},
  {"gk_geo_tok_sol_ray_placement_ho", test_tok_sol_ray_placement_ho},
  {"gk_geo_tok_step_midplane_phase_ho", test_tok_step_midplane_phase_ho},
  {"gk_geo_tok_core_ray_placement_ho", test_tok_core_ray_placement_ho},
  {"gk_geo_tok_half_domain_sep_trace_ho", test_tok_half_domain_sep_trace_ho},
  {"gk_geo_tok_radial_map_slope_ho", test_tok_radial_map_slope_ho},
  {"gk_geo_tok_compressed_xpts_ho", test_tok_compressed_xpts_ho},
  {"gk_geo_tok_unsupported_xpt_compression_ho", test_tok_unsupported_xpt_compression_ho},
  {"gk_geo_tok_world_slice_ho", test_tok_world_slice_ho},
  {"gk_geo_tok_partitions_numeric_ho", test_tok_partitions_numeric_ho},
  {"gk_geo_tok_partitions_analytic_ho", test_tok_partitions_analytic_ho},
  {"gk_geo_tok_elliptical_ho", test_tok_elliptical_ho},
  {"gk_geo_tok_3x_p1_straight_cylinder_ho", test_tok_3x_p1_straight_cylinder_ho},
  {"gk_geo_tok_asdex_qprofile_core_ho", test_tok_asdex_qprofile_core_ho},
  {"gk_geo_tok_asdex_qprofile_sol_contained_ho", test_tok_asdex_qprofile_sol_contained_ho},
  {"gk_geo_tok_asdex_qprofile_sol_ho", test_tok_asdex_qprofile_sol_ho},
  {NULL, NULL}
};
