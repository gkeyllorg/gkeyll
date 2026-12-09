#include <acutest.h>

#include <gkyl_array_ops.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

void
evalFunc(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = x * x;
}

void
test_proj_on_basis_1_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalFunc, NULL);

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = 3,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_2d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0}, upper[] = {2.0, 2.0};
  int cells[] = {2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[2]);
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  // right cell
  double *dfr = gkyl_array_fetch(distf, 2);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[2]);
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 4);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
evalFuncP(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2];
  fout[0] = z * z;
}

void
test_proj_on_basis_3_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFuncP,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

static void
eval_three_ho(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 1.0 + 0.5 * xn[0] - 0.3 * xn[1] * xn[2];
  fout[1] = sin(xn[0] + 0.7 * xn[1]) + 0.2 * xn[2];
  fout[2] = cos(xn[1] - 0.4 * xn[2]) + xn[0] * xn[0];
}

void
test_proj_on_basis_batched_ho(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, (double[]){-1, 0, -2}, (double[]){1, 2, 1}, (int[]){6, 5, 5});
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 3, 2);
  struct gkyl_range loc, ext, sub;
  gkyl_create_grid_ranges(&grid, (int[]){1, 1, 1}, &ext, &loc);
  gkyl_sub_range_init(&sub, &ext, (int[]){1, 2, 1}, (int[]){6, 5, 5});

  int nc = 3 * b.num_basis;
  gkyl_proj_on_basis *p = gkyl_proj_on_basis_new(&grid, &b, 3, 3, eval_three_ho, 0);
  int nq = gkyl_proj_on_basis_get_tot_quad(p);
  struct gkyl_array *wide = gkyl_array_new(GKYL_DOUBLE, nc + 4, ext.volume),
                    *narrow = gkyl_array_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                    *fq = gkyl_array_new(GKYL_DOUBLE, 3, nq);
  gkyl_array_clear(wide, -9.0);
  gkyl_proj_on_basis_advance(p, 0.0, &sub, wide);
  gkyl_proj_on_basis_advance(p, 0.0, &sub, narrow);

  double ref[nc], xc[3], xq[3];
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &ext);
  while (gkyl_range_iter_next(&it)) {
    long idx = gkyl_range_idx(&ext, it.idx);
    const double *w = gkyl_array_cfetch(wide, idx), *n = gkyl_array_cfetch(narrow, idx);
    bool in = gkyl_range_contains_idx(&sub, it.idx);
    for (int k = in ? nc : 0; k < nc + 4; ++k) {
      TEST_CHECK(w[k] == -9.0);
    }
    if (!in) {
      continue;
    }
    gkyl_rect_grid_cell_center(&grid, it.idx, xc);
    for (int q = 0; q < nq; ++q) {
      const double *eta = gkyl_proj_on_basis_fetch_ordinate(p, q);
      for (int d = 0; d < 3; ++d) {
        xq[d] = xc[d] + 0.5 * grid.dx[d] * eta[d];
      }
      eval_three_ho(0.0, xq, gkyl_array_fetch(fq, q), 0);
    }
    gkyl_proj_on_basis_quad(p, fq, ref);
    for (int k = 0; k < nc; ++k) {
      TEST_CHECK(
        fabs(w[k] - ref[k]) <= 1e-13 * fmax(1.0, fabs(ref[k])) && (k >= b.num_basis || w[k] == n[k])
      );
    }
  }
  gkyl_array_release(fq);
  gkyl_array_release(narrow);
  gkyl_array_release(wide);
  gkyl_proj_on_basis_release(p);
}

TEST_LIST = {
  {"test_proj_on_basis_1_ho", test_proj_on_basis_1_ho},
  {"test_proj_on_basis_2_ho", test_proj_on_basis_2_ho},
  {"test_proj_on_basis_2_2d_ho", test_proj_on_basis_2_2d_ho},
  {"test_proj_on_basis_2_3d_ho", test_proj_on_basis_2_3d_ho},
  {"test_proj_on_basis_3_3d_ho", test_proj_on_basis_3_3d_ho},
  {"test_proj_on_basis_batched_ho", test_proj_on_basis_batched_ho},
  {NULL, NULL}
};
