#include <acutest.h>

#include <gkyl_dg_geom.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_geom_priv.h>

#include <math.h>

static void
my_nomapc2p(double t, const double *xc, double *xp, void *ctx)
{
  int *ndim = ctx;
  for (int i = 0; i < (*ndim); ++i) {
    xp[i] = xc[i];
  }
}

void
test_wv_geom_1d_1_ho()
{
  int ndim = 1;
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {10};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &arr_range, my_nomapc2p, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &arr_range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, 1.0, 1e-15));
    TEST_CHECK(cg->lenr[0] == 1.0);

    TEST_CHECK(cg->norm[0][0] == 1.0);
    TEST_CHECK(cg->tau1[0][1] == 1.0);
    TEST_CHECK(cg->tau2[0][2] == 1.0);
  }

  gkyl_wave_geom_release(wg);
}

static void
mapc2p(double t, const double *xc, double *xp, void *ctx)
{
  // quadratic mapping
  int *ndim = ctx;
  for (int i = 0; i < (*ndim); ++i) {
    xp[i] = xc[i] * xc[i];
  }
}

void
test_wv_geom_1d_2_ho()
{
  int ndim = 1;
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, mapc2p, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  // cell 1
  do {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, (int[]){range.lower[0] + 0});
    TEST_CHECK(gkyl_compare_double(cg->kappa, 0.5 * 0.5 / 0.5, 1e-15));
    TEST_CHECK(cg->lenr[0] == 1.0);
    TEST_CHECK(cg->norm[0][0] == 1.0);
    TEST_CHECK(cg->tau1[0][1] == 1.0);
    TEST_CHECK(cg->tau2[0][2] == 1.0);
  } while (0);

  // cell 2
  do {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, (int[]){range.lower[0] + 1});
    TEST_CHECK(gkyl_compare_double(cg->kappa, (1 - 0.5 * 0.5) / 0.5, 1e-15));
    TEST_CHECK(cg->lenr[0] == 1.0);
    TEST_CHECK(cg->norm[0][0] == 1.0);
    TEST_CHECK(cg->tau1[0][1] == 1.0);
    TEST_CHECK(cg->tau2[0][2] == 1.0);
  } while (0);

  gkyl_wave_geom_release(wg);
}

void
test_wv_geom_2d_1_ho()
{
  int ndim = 2;
  double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
  int cells[] = {2, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, my_nomapc2p, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[1], 1.0, 1e-15));

    // normal to left face is ex
    TEST_CHECK(gkyl_compare_double(cg->norm[0][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][2], 0.0, 1e-15));

    // tangent1 to left face is ey
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][2], 0.0, 1e-15));

    // tangent2 to left face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][2], 1.0, 1e-15));

    // normal to bottom face is ey
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));

    // tangent1 to bottom face is ex
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][2], 0.0, 1e-15));

    // tangent2 to bottom face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][2], -1.0, 1e-15));
  }

  gkyl_wave_geom_release(wg);
}

static void
mapc2p_2d(double t, const double *xc, double *xp, void *ctx)
{
  double x = xc[0], y = xc[1];

  xp[0] = 0.375 * ((x + 1.0) * y + x + 1.0) - 0.25 * ((x + 1.0) * y - 1.0 * x - 1.0) -
          0.125 * ((x - 1.0) * y + x - 1.0);
  xp[1] = 0.25 * ((x + 1.0) * y + x + 1.0) - 0.25 * ((x - 1.0) * y + x - 1.0);
}

void
test_wv_geom_2d_2_ho()
{
  int ndim = 2;
  double lower[] = {-1.0, -1.0}, upper[] = {1.0, 1.0};
  int cells[] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, mapc2p_2d, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, 1.0 / 4.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[0], 1.118033988749895 / 2.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[1], 1.0 / 2.0, 1e-15));

    // normal to left face is ex
    TEST_CHECK(gkyl_compare_double(cg->norm[0][0], 0.8944271909999159, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][1], -0.4472135954999579, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][2], 0.0, 1e-15));

    // tangent1 to left face
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][0], 0.4472135954999579, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][1], 0.8944271909999159, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][2], 0.0, 1e-15));

    // tangent2 to left face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][2], 1.0, 1e-15));

    // normal to bottom face is ey
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));

    // tangent1 to bottom face is ex
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][2], 0.0, 1e-15));

    // tangent2 to bottom face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][2], -1.0, 1e-15));
  }

  gkyl_wave_geom_release(wg);
}

// map (r,theta) -> (x,y)
void
mapc2p_polar(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = xc[0], th = xc[1];
  xp[0] = r * cos(th);
  xp[1] = r * sin(th);
}

void
test_wv_geom_2d_3_ho()
{
  int ndim = 2;
  double r_inn = 0.25, r_out = 1.25;
  double phi_max = M_PI / 2.;
  double lower[] = {r_inn, 0}, upper[] = {r_out, phi_max};
  int cells[] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  double area = 0.5 * (r_out * r_out - r_inn * r_inn);
  double edge_inn = sqrt(2) * r_inn;
  double area_c = (r_out - r_inn) * phi_max;

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, mapc2p_polar, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, area / area_c, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[0], edge_inn / phi_max, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[1], 1, 1e-15));

    // normal to left face has phi angle 45 deg
    TEST_CHECK(gkyl_compare_double(cg->norm[0][0], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][1], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][2], 0.0, 1e-15));

    // tangent1 to left face has phi angle 135 deg
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][0], -1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][1], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][2], 0.0, 1e-15));

    // tangent2 to left face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][2], 1.0, 1e-15));

    // normal to bottom face is ey
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));

    // tangent1 to bottom face is ex
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][2], 0.0, 1e-15));

    // tangent2 to bottom face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][2], -1.0, 1e-15));
  }

  gkyl_wave_geom_release(wg);
}

void
test_wv_geom_3d_1_ho()
{
  int ndim = 3;
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, my_nomapc2p, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[2], 1.0, 1e-15));

    // normal to lower-x face is ex
    TEST_CHECK(gkyl_compare_double(cg->norm[0][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][2], 0.0, 1e-15));

    // tangent1 to lower-x face is ey
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][2], 0.0, 1e-15));

    // tangent2 to lower-x face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][2], 1.0, 1e-15));

    // normal to lower-y face is ey
    TEST_CHECK(gkyl_compare_double(cg->norm[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[1][2], 0.0, 1e-15));

    // tangent1 to lower-y face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[1][2], 1.0, 1e-15));

    // tangent2 to lower-y face is ex
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[1][2], 0.0, 1e-15));

    // normal to lower-z face is ez
    TEST_CHECK(gkyl_compare_double(cg->norm[2][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[2][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[2][2], 1.0, 1e-15));

    // tangent1 to lower-z face is ex
    TEST_CHECK(gkyl_compare_double(cg->tau1[2][0], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[2][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[2][2], 0.0, 1e-15));

    // tangent2 to lower-z face is ey
    TEST_CHECK(gkyl_compare_double(cg->tau2[2][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[2][1], 1.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[2][2], 0.0, 1e-15));
  }

  gkyl_wave_geom_release(wg);
}

// map (r,theta) -> (x,y)
void
mapc2p_cylind(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = xc[0], th = xc[1], z = xc[2];
  xp[0] = r * cos(th);
  xp[1] = r * sin(th);
  xp[2] = z;
}

void
test_wv_geom_3d_2_ho()
{
  int ndim = 3;
  double z_min = 0, z_max = 1;
  double r_inn = 0.25, r_out = 1.25;
  double phi_max = M_PI / 2.;
  double lower[] = {r_inn, 0, z_min}, upper[] = {r_out, phi_max, z_max};
  int cells[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  double area = 0.5 * (r_out * r_out - r_inn * r_inn);
  double edge_inn = sqrt(2) * r_inn;
  double area_c = (r_out - r_inn) * phi_max;

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, mapc2p_cylind, &ndim, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);

  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);

    TEST_CHECK(gkyl_compare_double(cg->kappa, area / area_c, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[0], edge_inn / phi_max, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[1], 1, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->lenr[2], area / area_c, 1e-15));

    // normal to left face has phi angle 45 deg
    TEST_CHECK(gkyl_compare_double(cg->norm[0][0], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][1], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->norm[0][2], 0.0, 1e-15));

    // tangent1 to left face has phi angle 135 deg
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][0], -1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][1], 1 / sqrt(2), 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau1[0][2], 0.0, 1e-15));

    // tangent2 to left face is ez
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][0], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][1], 0.0, 1e-15));
    TEST_CHECK(gkyl_compare_double(cg->tau2[0][2], 1.0, 1e-15));

    /* // normal to bottom face is ey */
    /* TEST_CHECK( gkyl_compare_double( cg->norm[1][0], 0.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->norm[1][1], 1.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->norm[1][0], 0.0, 1e-15) ); */
    /*  */
    /* // tangent1 to bottom face is ex */
    /* TEST_CHECK( gkyl_compare_double( cg->tau1[1][0], 1.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->tau1[1][1], 0.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->tau1[1][2], 0.0, 1e-15) ); */
    /*  */
    /* // tangent2 to bottom face is ez */
    /* TEST_CHECK( gkyl_compare_double( cg->tau2[1][0], 0.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->tau2[1][1], 0.0, 1e-15) ); */
    /* TEST_CHECK( gkyl_compare_double( cg->tau2[1][2], -1.0, 1e-15) ); */
  }

  gkyl_wave_geom_release(wg);
}

#ifdef GKYL_HAVE_CUDA

int cu_wave_geom_test(const struct gkyl_wave_geom *wg);

void
test_wv_geom_3d_dev()
{
  int ndim = 3;
  double z_min = 0, z_max = 1;
  double r_inn = 0.25, r_out = 1.25;
  double phi_max = M_PI / 2.;
  double lower[] = {r_inn, 0, z_min}, upper[] = {r_out, phi_max, z_max};
  int cells[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  double area = 0.5 * (r_out * r_out - r_inn * r_inn);
  double edge_inn = sqrt(2) * r_inn;
  double area_c = (r_out - r_inn) * phi_max;

  // create range
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, mapc2p_cylind, &ndim, true);

  cu_wave_geom_test(wg->on_dev);

  gkyl_wave_geom_release(wg);
}
#endif

// Geometry with the frames of a spacetime, on a uniform grid of ndim dimensions.
static struct gkyl_wave_geom *
new_spacetime_geom(
  int ndim, const struct gkyl_gr_spacetime *spacetime, struct gkyl_rect_grid *grid,
  struct gkyl_range *range
)
{
  double lower[] = {0.6, -1.0, 0.3}, upper[] = {2.6, 1.0, 1.3};
  int cells[] = {8, 6, 4};
  gkyl_rect_grid_init(grid, ndim, lower, upper, cells);
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range ext_range;
  gkyl_create_grid_ranges(grid, nghost, &ext_range, range);
  return gkyl_wave_geom_inew(&(struct gkyl_wave_geom_inp){
    .grid = grid,
    .range = range,
    .spacetime = spacetime,
  });
}

// Minkowski: the geometry of flat space, to the last bit.
void
test_wv_geom_spacetime_flat()
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  for (int ndim = 1; ndim <= 3; ++ndim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range range;
    struct gkyl_wave_geom *wg = new_spacetime_geom(ndim, spacetime, &grid, &range);
    struct gkyl_wave_geom *wg_flat = gkyl_wave_geom_new(&grid, &range, 0, 0, false);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);
      const struct gkyl_wave_cell_geom *cg_flat = gkyl_wave_geom_get(wg_flat, iter.idx);
      TEST_CHECK(cg->kappa == cg_flat->kappa);
      for (int d = 0; d < ndim; ++d) {
        TEST_CHECK(cg->lenr[d] == cg_flat->lenr[d]);
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(cg->norm[d][i] == cg_flat->norm[d][i]);
          TEST_CHECK(cg->tau1[d][i] == cg_flat->tau1[d][i]);
          TEST_CHECK(cg->tau2[d][i] == cg_flat->tau2[d][i]);
          TEST_CHECK(cg->shift[d][i] == 0.0);
          TEST_CHECK(cg_flat->shift[d][i] == 0.0);
        }
      }
    }
    gkyl_wave_geom_release(wg);
    gkyl_wave_geom_release(wg_flat);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// Kerr in Kerr-Schild coordinates: frames from the metric at the centre of each lower face.
void
test_wv_geom_spacetime_kerr()
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.0, 0.0, 0.0);
  for (int ndim = 1; ndim <= 3; ++ndim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range range;
    struct gkyl_wave_geom *wg = new_spacetime_geom(ndim, spacetime, &grid, &range);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);
      double xc[GKYL_MAX_CDIM];
      gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
      // The state is densitised, so the cell volume ratio stays that of flat space.
      TEST_CHECK(gkyl_compare(cg->kappa, 1.0, 1.0e-14));

      for (int d = 0; d < ndim; ++d) {
        double xface[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < ndim; ++i) {
          xface[i] = xc[i];
        }
        xface[d] -= 0.5 * grid.dx[d];
        struct gkyl_gr_metric_point mp;
        gkyl_gr_spacetime_metric_point(spacetime, 0.0, xface[0], xface[1], xface[2], &mp);
        double inv[3][3];
        gkyl_gr_metric_point_inv(&mp, inv);

        // Coordinate speeds: lenr = alpha sqrt(gamma^{dd}), shift[d][0] = beta^d.
        TEST_CHECK(gkyl_compare(cg->lenr[d], mp.lapse * sqrt(inv[d][d]), 1.0e-14));
        TEST_CHECK(gkyl_compare(cg->shift[d][0], mp.shift[d], 1.0e-14));

        // Normal along gamma^{di}, triple orthonormal in the metric.
        const double *legs[3] = {cg->norm[d], cg->tau1[d], cg->tau2[d]};
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(gkyl_compare(cg->norm[d][i] * sqrt(inv[d][d]), inv[d][i], 1.0e-14));
        }
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            double prod = 0.0;
            for (int i = 0; i < 3; ++i) {
              for (int j = 0; j < 3; ++j) {
                prod += mp.metric[i][j] * legs[a][i] * legs[b][j];
              }
            }
            TEST_CHECK(fabs(prod - (a == b ? 1.0 : 0.0)) < 1.0e-14);
          }
        }

        // The shift rebuilt from its frame components.
        for (int i = 0; i < 3; ++i) {
          double beta = 0.0;
          for (int a = 0; a < 3; ++a) {
            beta += cg->shift[d][a] * legs[a][i];
          }
          beta *= mp.lapse / cg->lenr[d];
          TEST_CHECK(fabs(beta - mp.shift[i]) < 1.0e-14);
        }
      }
    }
    gkyl_wave_geom_release(wg);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// Non-orthogonal affine map: its faces are parallelograms, on which the wave geometry is exact.
static void
affine_mapc2p(double t, const double *xc, double *xp, void *ctx)
{
  const double aff[3][3] = {{1.2, 0.3, -0.2}, {-0.4, 0.9, 0.25}, {0.1, -0.3, 1.1}};
  int ndim = *(const int *)ctx;
  for (int c = 0; c < ndim; ++c) {
    xp[c] = 0.5 + c;
    for (int k = 0; k < ndim; ++k) {
      xp[c] += aff[c][k] * xc[k];
    }
  }
}

// The DG geometry (gkyl_dg_geom) against the wave geometry on an affine map, where both are
// exact: at each node of the DG geometry, the Jacobian is kappa, and on a face the area element
// and the frame (norm, tau1, tau2) are lenr and the frame of the face in the wave geometry.
void
test_wv_geom_dg_geom_frames()
{
  for (int ndim = 1; ndim <= 3; ++ndim) {
    double lower[] = {0.6, -1.0, 0.3}, upper[] = {2.6, 1.0, 1.3};
    int cells[] = {8, 6, 4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
    int nghost[GKYL_MAX_DIM] = {0};
    struct gkyl_range range, ext_range;
    gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);
    struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &range, affine_mapc2p, &ndim, false);
    struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &grid,
      .range = &range,
      .nquad = 3,
      .mapc2p = affine_mapc2p,
      .ctx = &ndim,
    });

    double err = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, iter.idx);
      const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
      for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
        err = fmax(err, fabs(vg[q].Jc - cg->kappa));
      }
      for (int d = 0; d < ndim; ++d) {
        const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
        for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
          err = fmax(err, fabs(sg[q].area_elem - cg->lenr[d]));
          for (int i = 0; i < 3; ++i) {
            err = fmax(err, fabs(sg[q].norm.x[i] - cg->norm[d][i]));
            err = fmax(err, fabs(sg[q].tau1.x[i] - cg->tau1[d][i]));
            err = fmax(err, fabs(sg[q].tau2.x[i] - cg->tau2[d][i]));
          }
        }
      }
    }
    TEST_CHECK(err < 1.0e-12);
    TEST_MSG("%dD affine map: largest difference %.3e", ndim, err);
    gkyl_dg_geom_release(dgg);
    gkyl_wave_geom_release(wg);
  }
}

TEST_LIST = {
  {"wv_geom_1d_1_ho", test_wv_geom_1d_1_ho},
  {"wv_geom_1d_2_ho", test_wv_geom_1d_2_ho},
  {"wv_geom_2d_1_ho", test_wv_geom_2d_1_ho},
  {"wv_geom_2d_2_ho", test_wv_geom_2d_2_ho},
  {"wv_geom_2d_3_ho", test_wv_geom_2d_3_ho},
  {"wv_geom_3d_1_ho", test_wv_geom_3d_1_ho},
  {"wv_geom_3d_2_ho", test_wv_geom_3d_2_ho},
  {"wv_geom_spacetime_flat", test_wv_geom_spacetime_flat},
  {"wv_geom_spacetime_kerr", test_wv_geom_spacetime_kerr},
  {"wv_geom_dg_geom_frames", test_wv_geom_dg_geom_frames},
#ifdef GKYL_HAVE_CUDA
  {"wv_geom_3d_dev", test_wv_geom_3d_dev},
#endif
  {NULL, NULL}
};
