#include <acutest.h>

#include <gkyl_dg_geom.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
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

// Sample points of the frame tests, outside the horizons of their spacetimes.
static const double frame_sample_points[][3] =
  {{1.3, 0.4, 0.7}, {-0.9, 1.1, -0.3}, {0.8, 0.0, 0.0}, {0.2, -0.7, 1.5}, {-1.6, -0.5, 0.4}};
#define NUM_FRAME_SAMPLE_POINTS \
  ((int)(sizeof(frame_sample_points) / sizeof(frame_sample_points[0])))

// Frame of the lower faces of a cell of a uniform grid in each direction.
static void
check_face_frames(const struct gkyl_gr_spacetime *spacetime, int ndim, bool is_flat)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, ndim, cells);
  struct gkyl_wave_geom *wave_geom = gkyl_wave_geom_new(&grid, &range, 0, 0, false);
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);

  for (int p = 0; p < NUM_FRAME_SAMPLE_POINTS; ++p) {
    const double *xc = frame_sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    double inv[3][3];
    gkyl_gr_metric_point_inv(&mp, inv);

    for (int d = 0; d < ndim; ++d) {
      struct gkyl_gr_face_frame frame;
      gkyl_gr_metric_point_face_frame(
        &mp, cell_geom->norm[d], cell_geom->tau1[d], cell_geom->tau2[d], &frame
      );
      const double *legs[3] = {frame.norm, frame.tau1, frame.tau2};

      if (is_flat) {
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(frame.norm[i] == cell_geom->norm[d][i]);
          TEST_CHECK(frame.tau1[i] == cell_geom->tau1[d][i]);
          TEST_CHECK(frame.tau2[i] == cell_geom->tau2[d][i]);
        }
        TEST_CHECK(frame.lenr == 1.0);
        TEST_CHECK(frame.shift[0] == 0.0 && frame.shift[1] == 0.0 && frame.shift[2] == 0.0);
      }

      // Orthonormal in the metric.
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

      // The second tangent keeps the direction of the second flat tangent.
      const double *t2 = cell_geom->tau2[d];
      double cross[3] = {
        frame.tau2[1] * t2[2] - frame.tau2[2] * t2[1],
        frame.tau2[2] * t2[0] - frame.tau2[0] * t2[2], frame.tau2[0] * t2[1] - frame.tau2[1] * t2[0]
      };
      double t2_dot = frame.tau2[0] * t2[0] + frame.tau2[1] * t2[1] + frame.tau2[2] * t2[2];
      TEST_CHECK(t2_dot > 0.0);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(cross[i]) < 1.0e-14 * t2_dot);
        TEST_MSG("direction %d: tau2 x flat tau2 component %d: %g", d, i, cross[i]);
      }

      // The grid is uniform, so the covector of face d is dx^d: the normal is
      // gamma^{di}/sqrt(gamma^{dd}), lenr is alpha sqrt(gamma^{dd}), shift[0] is beta^d.
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(gkyl_compare(frame.norm[i] * sqrt(inv[d][d]), inv[d][i], 1.0e-14));
      }
      TEST_CHECK(gkyl_compare(frame.lenr, mp.lapse * sqrt(inv[d][d]), 1.0e-14));
      TEST_CHECK(frame.shift[0] == mp.shift[d]);

      // The shift rebuilt from its frame components.
      for (int i = 0; i < 3; ++i) {
        double beta = 0.0;
        for (int a = 0; a < 3; ++a) {
          beta += frame.shift[a] * legs[a][i];
        }
        beta *= mp.lapse / frame.lenr;
        TEST_CHECK(fabs(beta - mp.shift[i]) < 1.0e-14);
      }

      // Reciprocal triple against the legs with the index lowered.
      double conorm[3], cotau1[3], cotau2[3];
      gkyl_gr_metric_point_recip_triple(frame.norm, frame.tau1, frame.tau2, conorm, cotau1, cotau2);
      const double *colegs[3] = {conorm, cotau1, cotau2};
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          double low = 0.0;
          for (int j = 0; j < 3; ++j) {
            low += mp.metric[i][j] * legs[a][j];
          }
          TEST_CHECK(fabs(low - colegs[a][i]) < 1.0e-14);
        }
      }
    }
  }
  gkyl_wave_geom_release(wave_geom);
}

static void
test_wv_geom_face_frame(void)
{
  struct gkyl_gr_spacetime *mink = gkyl_gr_minkowski_new(false);
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  for (int ndim = 1; ndim <= 3; ++ndim) {
    check_face_frames(mink, ndim, true);
    check_face_frames(kerr, ndim, false);
  }
  gkyl_gr_spacetime_release(mink);
  gkyl_gr_spacetime_release(kerr);
}

// Frames of the faces of a uniform grid in each direction at two metric points, and the frame of
// the first carried to the second.
struct carry_case {
  struct gkyl_gr_face_frame frame, frame_to, carried;
};

static void
carry_case_init(
  const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_metric_point *mp_to,
  const struct gkyl_wave_cell_geom *cg, int d, struct carry_case *cc
)
{
  gkyl_gr_metric_point_face_frame(mp, cg->norm[d], cg->tau1[d], cg->tau2[d], &cc->frame);
  gkyl_gr_metric_point_face_frame(mp_to, cg->norm[d], cg->tau1[d], cg->tau2[d], &cc->frame_to);
  gkyl_gr_metric_point_carry_frame(&cc->frame, &cc->frame_to, &cc->carried);
}

// Metric point with the lapse 1, no shift and a diagonal spatial metric.
static struct gkyl_gr_metric_point
diag_metric_point(double gxx, double gyy, double gzz)
{
  struct gkyl_gr_metric_point mp = {0};
  mp.lapse = 1.0;
  mp.metric[0][0] = gxx;
  mp.metric[1][1] = gyy;
  mp.metric[2][2] = gzz;
  return mp;
}

static void
test_wv_geom_carry_frame(void)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 3, cells);
  struct gkyl_wave_geom *wave_geom = gkyl_wave_geom_new(&grid, &range, 0, 0, false);
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wave_geom, (int[]){1, 2, 3});

  // The identity metric: the frames of the coordinate directions are the coordinate directions,
  // and the carried legs are those of the frame, exactly.
  struct gkyl_gr_metric_point flat = diag_metric_point(1.0, 1.0, 1.0);
  for (int d = 0; d < 3; ++d) {
    struct carry_case cc;
    carry_case_init(&flat, &flat, cg, d, &cc);
    struct gkyl_gr_face_frame coord;
    gkyl_gr_metric_point_coord_frame(&cc.frame, &coord);
    for (int i = 0; i < 3; ++i) {
      TEST_CHECK(coord.norm[i] == (i == 0 ? 1.0 : 0.0));
      TEST_CHECK(coord.tau1[i] == (i == 1 ? 1.0 : 0.0));
      TEST_CHECK(coord.tau2[i] == (i == 2 ? 1.0 : 0.0));
      TEST_CHECK(cc.carried.norm[i] == cc.frame.norm[i]);
      TEST_CHECK(cc.carried.tau1[i] == cc.frame.tau1[i]);
      TEST_CHECK(cc.carried.tau2[i] == cc.frame.tau2[i]);
    }
  }

  // Diagonal metrics: the frame of the coordinate directions is e_a / sqrt(gamma_aa), so a carried
  // leg has the components of the leg times sqrt(gamma_aa / gamma'_aa). Cylindrical coordinates
  // (r, phi, z) from r = 0.2 to r = 0.25, and spherical coordinates (r, theta, phi) from
  // (0.2, 0.3) to (0.25, 0.45).
  struct gkyl_gr_metric_point diag[2][2] = {
    {diag_metric_point(1.0, 0.2 * 0.2, 1.0), diag_metric_point(1.0, 0.25 * 0.25, 1.0)},
    {diag_metric_point(1.0, 0.2 * 0.2, pow(0.2 * sin(0.3), 2)),
     diag_metric_point(1.0, 0.25 * 0.25, pow(0.25 * sin(0.45), 2))}
  };
  for (int c = 0; c < 2; ++c) {
    for (int d = 0; d < 3; ++d) {
      struct carry_case cc;
      carry_case_init(&diag[c][0], &diag[c][1], cg, d, &cc);
      const double *legs[3] = {cc.frame.norm, cc.frame.tau1, cc.frame.tau2};
      const double *carried[3] = {cc.carried.norm, cc.carried.tau1, cc.carried.tau2};
      for (int k = 0; k < 3; ++k) {
        for (int a = 0; a < 3; ++a) {
          double expect = legs[k][a] * sqrt(diag[c][0].metric[a][a] / diag[c][1].metric[a][a]);
          TEST_CHECK(fabs(carried[k][a] - expect) < 1.0e-14 * fmax(1.0, fabs(expect)));
        }
      }
    }
  }

  // The Kerr spacetime in Kerr-Schild coordinates (non-orthogonal), between pairs of sample
  // points. A covector at the second point with the components v in the frame of the coordinate
  // directions there has along the carried legs the components that a covector at the first point
  // with the same v has along the legs of the frame. The frames of the coordinate directions are
  // built here from the metric of the spacetime, not from the legs.
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  const double v[3] = {0.37, -1.21, 0.58};
  for (int p = 0; p < NUM_FRAME_SAMPLE_POINTS; ++p) {
    const double *x0 = frame_sample_points[p],
                 *x1 = frame_sample_points[(p + 1) % NUM_FRAME_SAMPLE_POINTS];
    struct gkyl_gr_metric_point mp[2];
    gkyl_gr_spacetime_metric_point(kerr, 0.0, x0[0], x0[1], x0[2], &mp[0]);
    gkyl_gr_spacetime_metric_point(kerr, 0.0, x1[0], x1[1], x1[2], &mp[1]);
    // Covectors s[n]_i = gamma_ij sum_a v_a c_a^j at each point.
    double s[2][3];
    struct gkyl_gr_face_frame coord[2];
    for (int n = 0; n < 2; ++n) {
      gkyl_gr_metric_point_face_frame(&mp[n], ex, ey, ez, &coord[n]);
      const double *c[3] = {coord[n].norm, coord[n].tau1, coord[n].tau2};
      for (int i = 0; i < 3; ++i) {
        s[n][i] = 0.0;
        for (int j = 0; j < 3; ++j) {
          s[n][i] += mp[n].metric[i][j] * (v[0] * c[0][j] + v[1] * c[1][j] + v[2] * c[2][j]);
        }
      }
    }
    for (int d = 0; d < 3; ++d) {
      struct carry_case cc;
      carry_case_init(&mp[0], &mp[1], cg, d, &cc);
      // The frame of the coordinate directions from the legs against that from the metric.
      struct gkyl_gr_face_frame coord_legs;
      gkyl_gr_metric_point_coord_frame(&cc.frame_to, &coord_legs);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(coord_legs.norm[i] - coord[1].norm[i]) < 1.0e-13);
        TEST_CHECK(fabs(coord_legs.tau1[i] - coord[1].tau1[i]) < 1.0e-13);
        TEST_CHECK(fabs(coord_legs.tau2[i] - coord[1].tau2[i]) < 1.0e-13);
      }
      const double *legs[3] = {cc.frame.norm, cc.frame.tau1, cc.frame.tau2};
      const double *carried[3] = {cc.carried.norm, cc.carried.tau1, cc.carried.tau2};
      for (int k = 0; k < 3; ++k) {
        double comp = 0.0, comp_to = 0.0;
        for (int i = 0; i < 3; ++i) {
          comp += legs[k][i] * s[0][i];
          comp_to += carried[k][i] * s[1][i];
        }
        TEST_CHECK(fabs(comp_to - comp) < 1.0e-13);
        TEST_MSG("point %d dir %d leg %d: %.17g vs %.17g", p, d, k, comp_to, comp);
      }
      // The carried legs are orthonormal in the metric of the second point.
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          double prod = 0.0;
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              prod += mp[1].metric[i][j] * carried[a][i] * carried[b][j];
            }
          }
          TEST_CHECK(fabs(prod - (a == b ? 1.0 : 0.0)) < 1.0e-13);
        }
      }
      // Carried to its own point, a frame keeps its legs.
      struct gkyl_gr_face_frame same;
      gkyl_gr_metric_point_carry_frame(&cc.frame, &cc.frame, &same);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(same.norm[i] - cc.frame.norm[i]) < 1.0e-14);
        TEST_CHECK(fabs(same.tau1[i] - cc.frame.tau1[i]) < 1.0e-14);
        TEST_CHECK(fabs(same.tau2[i] - cc.frame.tau2[i]) < 1.0e-14);
      }
    }
  }
  gkyl_gr_spacetime_release(kerr);
  gkyl_wave_geom_release(wave_geom);
}

// Gnomonic pencil about the x axis: radius e^s along (1, u, v) / sqrt(1 + u^2 + v^2). The edges of
// u and of v map to planes through the origin, which are not orthogonal to each other.
static void
gnomonic_mapc2p(double t, const double *xc, double *xp, void *ctx)
{
  double rad = exp(xc[0]) / sqrt(1.0 + (xc[1] * xc[1]) + (xc[2] * xc[2]));
  xp[0] = rad;
  xp[1] = rad * xc[1];
  xp[2] = rad * xc[2];
}

// The geometry beyond the mirror edges of two directions whose planes are not orthogonal: the
// records of the cells that are images of each other under u -> -u, or under v -> -v, hold the
// same volume factor and the same area factors of the radial faces and of the faces of the other
// angular direction, over the layers of cells beyond the edges of u and v too. With three cells
// along u and v the nodes on the upper edges are not at the edge to the last bit: a node on an
// edge is not beyond it, and takes no mirror image across the plane of that edge.
static void
test_wv_geom_mirror_planes(void)
{
  int num_cells[2] = {3, 4};
  for (int n = 0; n < 2; ++n) {
    int nu = num_cells[n];
    double ds = 0.1, delta = 0.5 * nu * ds;
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(
      &grid, 3, (double[]){log(0.25), -delta, -delta},
      (double[]){log(0.25) + (4 * ds), delta, delta}, (int[]){4, nu, nu}
    );
    struct gkyl_range range, range_ext, range_geom;
    gkyl_create_grid_ranges(&grid, (int[]){2, 2, 2}, &range_ext, &range);
    gkyl_range_init(
      &range_geom, 3, range_ext.lower,
      (int[]){range_ext.upper[0] + 1, range_ext.upper[1] + 1, range_ext.upper[2] + 1}
    );
    struct gkyl_wave_geom_inp inp = {
      .grid = &grid,
      .range = &range_geom,
      .mapc2p = gnomonic_mapc2p,
      .is_mirror_edge = {{false, false}, {true, true}, {true, true}},
    };
    struct gkyl_wave_geom *geom = gkyl_wave_geom_inew(&inp);

    double asym = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range_geom);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[0] < range.lower[0] || iter.idx[0] > range.upper[0]) {
        continue;
      }
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(geom, iter.idx);
      for (int d = 1; d < 3; ++d) {
        int image[3] = {iter.idx[0], iter.idx[1], iter.idx[2]};
        image[d] = nu + 1 - iter.idx[d];
        if (image[d] < range_geom.lower[d]) {
          continue;
        }
        const struct gkyl_wave_cell_geom *cg_image = gkyl_wave_geom_get(geom, image);
        int other = 3 - d;
        asym = fmax(asym, fabs(cg->kappa - cg_image->kappa) / cg->kappa);
        asym = fmax(asym, fabs(cg->lenr[0] - cg_image->lenr[0]) / cg->lenr[0]);
        asym = fmax(asym, fabs(cg->lenr[other] - cg_image->lenr[other]) / cg->lenr[other]);
      }
    }
    TEST_CHECK(asym < 1.0e-13);
    TEST_MSG("%d cells: records of image cells differ by %g", nu, asym);
    gkyl_wave_geom_release(geom);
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
  {"wv_geom_face_frame", test_wv_geom_face_frame},
  {"wv_geom_carry_frame", test_wv_geom_carry_frame},
  {"wv_geom_mirror_planes", test_wv_geom_mirror_planes},
#ifdef GKYL_HAVE_CUDA
  {"wv_geom_3d_dev", test_wv_geom_3d_dev},
#endif
  {NULL, NULL}
};
