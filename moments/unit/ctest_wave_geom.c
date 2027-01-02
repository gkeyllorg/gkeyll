#include <acutest.h>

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

  TEST_CHECK(cu_wave_geom_test(wg->on_dev) == 0);

  gkyl_wave_geom_release(wg);
}

// The device object of gkyl_wave_geom_dir_new holds the geometry of the host object by direction.
void
test_wv_geom_dir_dev()
{
  int ndim = 2;
  double lower[] = {0.25, 0.0}, upper[] = {1.25, M_PI / 2.0};
  int cells[] = {6, 5};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  int nghost[GKYL_MAX_DIM] = {2, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg_ho =
    gkyl_wave_geom_dir_new(&grid, &ext_range, mapc2p_polar, &ndim, false);
  struct gkyl_wave_geom *wg = gkyl_wave_geom_dir_new(&grid, &ext_range, mapc2p_polar, &ndim, true);
  TEST_CHECK(wg_ho->geom && !wg_ho->dir_geom[0]);
  TEST_CHECK(!wg->geom && wg->dir_geom[0] && wg->dir_geom[1] && !wg->dir_geom[2]);

  for (int dir = 0; dir < ndim; ++dir) {
    struct gkyl_array *dir_geom =
      gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_dir_geom), ext_range.volume);
    gkyl_array_copy(dir_geom, wg->dir_geom[dir]);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &ext_range);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg_ho, iter.idx);
      const struct gkyl_wave_dir_geom *dg =
        gkyl_array_cfetch(dir_geom, gkyl_range_idx(&ext_range, iter.idx));
      // The lowest cell along the direction has no cell below.
      int idx_lo[GKYL_MAX_DIM] = {iter.idx[0], iter.idx[1]};
      idx_lo[dir] -= iter.idx[dir] > ext_range.lower[dir] ? 1 : 0;

      TEST_CHECK(dg->kappa == cg->kappa);
      TEST_CHECK(dg->kappa_lo == gkyl_wave_geom_get(wg_ho, idx_lo)->kappa);
      TEST_CHECK(dg->lenr == cg->lenr[dir]);
      for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
        TEST_CHECK(dg->norm[d] == cg->norm[dir][d]);
        TEST_CHECK(dg->tau1[d] == cg->tau1[dir][d]);
        TEST_CHECK(dg->tau2[d] == cg->tau2[dir][d]);
      }
    }
    gkyl_array_release(dir_geom);
  }

  gkyl_wave_geom_release(wg_ho);
  gkyl_wave_geom_release(wg);
}
#endif

TEST_LIST = {
  {"wv_geom_1d_1_ho", test_wv_geom_1d_1_ho},
  {"wv_geom_1d_2_ho", test_wv_geom_1d_2_ho},
  {"wv_geom_2d_1_ho", test_wv_geom_2d_1_ho},
  {"wv_geom_2d_2_ho", test_wv_geom_2d_2_ho},
  {"wv_geom_2d_3_ho", test_wv_geom_2d_3_ho},
  {"wv_geom_3d_1_ho", test_wv_geom_3d_1_ho},
  {"wv_geom_3d_2_ho", test_wv_geom_3d_2_ho},
#ifdef GKYL_HAVE_CUDA
  {"wv_geom_3d_dev", test_wv_geom_3d_dev},
  {"wv_geom_dir_dev", test_wv_geom_dir_dev},
#endif
  {NULL, NULL}
};
