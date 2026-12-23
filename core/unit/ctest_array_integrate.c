// Test integration of a gkyl_array over a range.
//

#include <acutest.h>
#include <gkyl_rect_grid.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_array_integrate.h>
#include <math.h>
#include <assert.h>

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size, bool use_gpu)
{
  struct gkyl_array *a = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                                   gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

void
evalFunc_1x_nc1_op_none(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {-6.0}, upper[] = {6.0}; // Has to match the test below.
  fout[0] = 1. / (upper[0] - lower[0]);
}

void
evalFunc_1x_nc1_op_sq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {-6.0}, upper[] = {6.0}; // Has to match the test below.
  fout[0] = 1. / sqrt(upper[0] - lower[0]);
}

void
test_1x_nc1_op(enum gkyl_array_integrate_op integ_op, int poly_order, bool use_gpu)
{
  double lower[] = {-6.0}, upper[] = {6.0};
  int cells[] = {16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 1;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf;
  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ) {
    projf = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_1x_nc1_op_sq, NULL);
  } else {
    projf =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_1x_nc1_op_none, NULL);
  }

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_ABS) {
    gkyl_array_scale(distf, -1.);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, integ_op, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  TEST_CHECK(gkyl_compare(1.0, fint_ho[0], 1e-12));

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
evalFunc_1x_nc3_op_none(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {-6.0}, upper[] = {6.0}; // Has to match the test below.
  fout[0] = 1. / (upper[0] - lower[0]);
  fout[1] = 1.5 / (upper[0] - lower[0]);
  fout[2] = 2.5 / (upper[0] - lower[0]);
}

void
evalFunc_1x_nc3_op_sq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {-6.0}, upper[] = {6.0}; // Has to match the test below.
  fout[0] = 1. / sqrt(upper[0] - lower[0]);
  fout[1] = 1.5 / sqrt(upper[0] - lower[0]);
  fout[2] = 2.5 / sqrt(upper[0] - lower[0]);
}

void
test_1x_nc3_op(enum gkyl_array_integrate_op integ_op, int poly_order, bool use_gpu)
{
  double lower[] = {-6.0}, upper[] = {6.0};
  int cells[] = {16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 3;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf;
  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ) {
    projf = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_1x_nc3_op_sq, NULL);
  } else {
    projf =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_1x_nc3_op_none, NULL);
  }

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_ABS) {
    gkyl_array_scale(distf, -1.);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, integ_op, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  TEST_CHECK(gkyl_compare(1.0, fint_ho[0], 1e-12));
  TEST_CHECK(
    gkyl_compare(integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ ? 1.5 * 1.5 : 1.5, fint_ho[1], 1e-12)
  );
  TEST_CHECK(
    gkyl_compare(integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ ? 2.5 * 2.5 : 2.5, fint_ho[2], 1e-12)
  );

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
evalFunc_2x_nc1_op_none(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {0., -6.0}, upper[] = {2., 6.0}; // Has to match the test below.
  fout[0] = 1. / ((upper[0] - lower[0]) * (upper[1] - lower[1]));
}

void
evalFunc_2x_nc1_op_sq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {0., -6.0}, upper[] = {2., 6.0}; // Has to match the test below.
  fout[0] = 1. / sqrt((upper[0] - lower[0]) * (upper[1] - lower[1]));
}

void
test_2x_nc1_op(enum gkyl_array_integrate_op integ_op, int poly_order, bool use_gpu)
{
  double lower[] = {0., -6.0}, upper[] = {2., 6.0};
  int cells[] = {6, 16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 1;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1, 0};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf;
  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ) {
    projf = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_2x_nc1_op_sq, NULL);
  } else {
    projf =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_2x_nc1_op_none, NULL);
  }

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_ABS) {
    gkyl_array_scale(distf, -1.);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, integ_op, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  TEST_CHECK(gkyl_compare(1.0, fint_ho[0], 1e-12));

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  if (use_gpu) {
    gkyl_array_release(distf_ho);
  }
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
evalFunc_2x_nc3_op_none(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {0., -6.0}, upper[] = {2., 6.0}; // Has to match the test below.
  fout[0] = 1. / ((upper[0] - lower[0]) * (upper[1] - lower[1]));
  fout[1] = 1.5 / ((upper[0] - lower[0]) * (upper[1] - lower[1]));
  fout[2] = 2.5 / ((upper[0] - lower[0]) * (upper[1] - lower[1]));
}

void
evalFunc_2x_nc3_op_sq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double lower[] = {0., -6.0}, upper[] = {2., 6.0}; // Has to match the test below.
  fout[0] = 1. / sqrt((upper[0] - lower[0]) * (upper[1] - lower[1]));
  fout[1] = 1.5 / sqrt((upper[0] - lower[0]) * (upper[1] - lower[1]));
  fout[2] = 2.5 / sqrt((upper[0] - lower[0]) * (upper[1] - lower[1]));
}

void
test_2x_nc3_op(enum gkyl_array_integrate_op integ_op, int poly_order, bool use_gpu)
{
  double lower[] = {0., -6.0}, upper[] = {2., 6.0};
  int cells[] = {6, 16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 3;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1, 0};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf;
  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ) {
    projf = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_2x_nc3_op_sq, NULL);
  } else {
    projf =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_2x_nc3_op_none, NULL);
  }

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  if (integ_op == GKYL_ARRAY_INTEGRATE_OP_ABS) {
    gkyl_array_scale(distf, -1.);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, integ_op, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  TEST_CHECK(gkyl_compare(1.0, fint_ho[0], 1e-12));
  TEST_CHECK(
    gkyl_compare(integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ ? 1.5 * 1.5 : 1.5, fint_ho[1], 1e-12)
  );
  TEST_CHECK(
    gkyl_compare(integ_op == GKYL_ARRAY_INTEGRATE_OP_SQ ? 2.5 * 2.5 : 2.5, fint_ho[2], 1e-12)
  );

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  if (use_gpu) {
    gkyl_array_release(distf_ho);
  }
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
evalFunc_1x_op_gradsq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 3.1 * x;
}

void
test_1x_op_gradsq(int poly_order, bool use_gpu)
{
  double lower[] = {-6.0}, upper[] = {6.0};
  int cells[] = {16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 1;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_1x_op_gradsq, NULL);

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, GKYL_ARRAY_INTEGRATE_OP_GRAD_SQ, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  double *arr = gkyl_array_fetch(distf_ho, 1);
  double volFac = grid.dx[0] / 2.;
  double dx0Sq = pow(grid.dx[0], 2);
  if (poly_order == 1) {
    TEST_CHECK(gkyl_compare(cells[0] * 12. * pow(arr[1], 2) * volFac / dx0Sq, fint_ho[0], 1e-12));
  } else if (poly_order == 2) {
    TEST_CHECK(gkyl_compare(
      cells[0] * 12. * (5. * pow(arr[2], 2) + pow(arr[1], 2)) * volFac / dx0Sq, fint_ho[0], 1e-12
    ));
  } else {
    assert(false);
  }

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  if (use_gpu) {
    gkyl_array_release(distf_ho);
  }
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
evalFunc_2x_op_gradsq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  fout[0] = 3.1 * x;
}

void
test_2x_op_gradsq(int poly_order, bool use_gpu)
{
  double lower[] = {0., -6.0}, upper[] = {1., 6.0};
  int cells[] = {6, 16};
  int ndim = sizeof(lower) / sizeof(lower[0]);
  int nc = 1;

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  int ghost[] = {1, 1};
  struct gkyl_range local, local_ext; // local, local-ext ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // projection updater for dist-function
  gkyl_proj_on_basis *projf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, nc, evalFunc_2x_op_gradsq, NULL);

  // create distribution function array
  struct gkyl_array *distf = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(nc * basis.num_basis, local_ext.volume, false) :
                                          distf;

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projf, 0.0, &local, distf_ho);
  if (use_gpu) {
    gkyl_array_copy(distf, distf_ho);
  }

  // integrate distribution function.
  struct gkyl_array_integrate *integ_up =
    gkyl_array_integrate_new(&grid, &basis, nc, GKYL_ARRAY_INTEGRATE_OP_GRAD_SQ, use_gpu);

  double *fint = gkyl_calloc_hodev(use_gpu, nc, sizeof(double));
  struct gkyl_array *weight = mkarr(nc * basis.num_basis, local_ext.volume, use_gpu);
  gkyl_array_integrate_advance(integ_up, distf, 1., weight, &local, &local, fint);

  gkyl_array_integrate_release(integ_up);

  double *fint_ho = gkyl_malloc(nc * sizeof(double));
  if (use_gpu) {
    gkyl_cu_memcpy(fint_ho, fint, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(fint_ho, fint, nc * sizeof(double));
  }

  double *fIn = gkyl_array_fetch(distf_ho, cells[1] + 2 + 1);
  double volFac = (grid.dx[0] / 2.) * (grid.dx[1] / 2.);
  double dx0Sq = pow(grid.dx[0], 2), dx1Sq = pow(grid.dx[1], 2);
  if (poly_order == 1) {
    TEST_CHECK(gkyl_compare(
      cells[0] * cells[1] * 12. *
        ((dx1Sq + dx0Sq) * fIn[3] * fIn[3] + dx0Sq * fIn[2] * fIn[2] + dx1Sq * fIn[1] * fIn[1]) *
        volFac / (dx0Sq * dx1Sq),
      fint_ho[0], 1e-12
    ));
  } else if (poly_order == 2) {
    TEST_CHECK(gkyl_compare(
      cells[0] * cells[1] * 12. *
        ((dx1Sq + 5 * dx0Sq) * fIn[7] * fIn[7] + (5 * dx1Sq + dx0Sq) * fIn[6] * fIn[6] +
         5 * dx0Sq * fIn[5] * fIn[5] + 5 * dx1Sq * fIn[4] * fIn[4] +
         (dx1Sq + dx0Sq) * fIn[3] * fIn[3] + dx0Sq * fIn[2] * fIn[2] + dx1Sq * fIn[1] * fIn[1]) *
        volFac / (dx0Sq * dx1Sq),
      fint_ho[0], 1e-12
    ));
  } else {
    assert(false);
  }

  gkyl_array_release(distf);
  gkyl_array_release(weight);
  if (use_gpu) {
    gkyl_array_release(distf_ho);
  }
  gkyl_proj_on_basis_release(projf);
  gkyl_free(fint_ho);
  gkyl_free_hodev(use_gpu, fint);
}

void
test_array_integrate_1x_ho()
{
  // p=1
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, false);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, false);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, false);

  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, false);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, false);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, false);

  // p=2
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, false);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, false);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, false);

  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, false);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, false);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, false);
}

void
test_array_integrate_2x_ho()
{
  // p=1
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, false);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, false);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, false);

  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, false);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, false);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, false);

  // p=2
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, false);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, false);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, false);

  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, false);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, false);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, false);
}

void
test_array_integrate_1x_gradsq_ho()
{
  test_1x_op_gradsq(1, false);
  test_1x_op_gradsq(2, false);
}

void
test_array_integrate_2x_gradsq_ho()
{
  test_2x_op_gradsq(1, false);
  test_2x_op_gradsq(2, false);
}

//void test_2x_gradperpsq_cpu()
//{
//  test_2x_op_gradperpsq(1, false);
//  test_2x_op_gradperpsq(2, false);
//}
//
//void test_3x_gradperpsq_cpu()
//{
//  test_3x_op_gradperpsq(1, false);
//  test_3x_op_gradperpsq(2, false);
//}

#ifdef GKYL_HAVE_CUDA
void
test_array_integrate_1x_dev()
{
  // p=1
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, true);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, true);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, true);

  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, true);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, true);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, true);

  // p=2
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, true);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, true);
  test_1x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, true);

  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, true);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, true);
  test_1x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, true);
}

void
test_array_integrate_2x_dev()
{
  // p=1
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, true);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, true);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, true);

  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 1, true);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 1, true);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 1, true);

  // p=2
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, true);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, true);
  test_2x_nc1_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, true);

  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_NONE, 2, true);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_ABS, 2, true);
  test_2x_nc3_op(GKYL_ARRAY_INTEGRATE_OP_SQ, 2, true);
}

void
test_array_integrate_1x_gradsq_dev()
{
  test_1x_op_gradsq(1, true);
  test_1x_op_gradsq(2, true);
}

void
test_array_integrate_2x_gradsq_dev()
{
  test_2x_op_gradsq(1, true);
  test_2x_op_gradsq(2, true);
}

/**
 * Integrate a 2x array with enough cells for a multi-tile GPU reduction: repeated GPU integrals
 * must agree bitwise and match the CPU integral to rounding.
 */
void
test_array_integrate_deterministic_dev()
{
  double lower[] = {-1.0, -2.0}, upper[] = {1.0, 2.0};
  int cells[] = {300, 260};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);
  int ghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  enum gkyl_array_integrate_op ops[] = {
    GKYL_ARRAY_INTEGRATE_OP_NONE, GKYL_ARRAY_INTEGRATE_OP_ABS, GKYL_ARRAY_INTEGRATE_OP_SQ,
    GKYL_ARRAY_INTEGRATE_OP_SQ_WEIGHTED
  };
  for (int op_idx = 0; op_idx < 4; ++op_idx) {
    int nc = ops[op_idx] == GKYL_ARRAY_INTEGRATE_OP_SQ_WEIGHTED ? 1 : 3;

    // Coefficients of both signs, so that the ABS integral differs from the plain one.
    struct gkyl_array *f_ho = mkarr(nc * basis.num_basis, local_ext.volume, false);
    struct gkyl_array *w_ho = mkarr(basis.num_basis, local_ext.volume, false);
    for (long i = 0; i < local_ext.volume; ++i) {
      double *f = gkyl_array_fetch(f_ho, i), *w = gkyl_array_fetch(w_ho, i);
      for (int k = 0; k < f_ho->ncomp; ++k) {
        f[k] = sin(0.37 * i + 1.3 * k) / (k + 1);
      }
      for (int k = 0; k < w_ho->ncomp; ++k) {
        w[k] = (k == 0 ? 2.0 : 0.1) * (1.0 + 0.5 * cos(0.11 * i + k));
      }
    }
    struct gkyl_array *f_dev = mkarr(f_ho->ncomp, f_ho->size, true);
    struct gkyl_array *w_dev = mkarr(w_ho->ncomp, w_ho->size, true);
    gkyl_array_copy(f_dev, f_ho);
    gkyl_array_copy(w_dev, w_ho);

    struct gkyl_array_integrate *integ_ho =
      gkyl_array_integrate_new(&grid, &basis, nc, ops[op_idx], false);
    struct gkyl_array_integrate *integ_dev =
      gkyl_array_integrate_new(&grid, &basis, nc, ops[op_idx], true);

    double expected[3], first[3], result[3];
    gkyl_array_integrate_advance(integ_ho, f_ho, 1.5, w_ho, &local, &local, expected);
    double *result_dev = gkyl_cu_malloc(nc * sizeof(double));
    for (int rep = 0; rep < 5; ++rep) {
      gkyl_array_integrate_advance(integ_dev, f_dev, 1.5, w_dev, &local, &local, result_dev);
      gkyl_cu_memcpy(result, result_dev, nc * sizeof(double), GKYL_CU_MEMCPY_D2H);
      for (int k = 0; k < nc; ++k) {
        TEST_CHECK(fabs(result[k] - expected[k]) <= 1e-12 * fmax(1.0, fabs(expected[k])));
        TEST_MSG("op=%d comp=%d: %.17g vs CPU %.17g", ops[op_idx], k, result[k], expected[k]);
        if (rep == 0) {
          first[k] = result[k];
        } else {
          TEST_CHECK(memcmp(&result[k], &first[k], sizeof(double)) == 0);
          TEST_MSG("op=%d comp=%d changed on repeat %d", ops[op_idx], k, rep);
        }
      }
    }

    gkyl_cu_free(result_dev);
    gkyl_array_integrate_release(integ_dev);
    gkyl_array_integrate_release(integ_ho);
    gkyl_array_release(w_dev);
    gkyl_array_release(f_dev);
    gkyl_array_release(w_ho);
    gkyl_array_release(f_ho);
  }
}
#endif

TEST_LIST = {
  {"test_array_integrate_1x_ho", test_array_integrate_1x_ho},
  {"test_array_integrate_2x_ho", test_array_integrate_2x_ho},
  {"test_array_integrate_1x_gradsq_ho", test_array_integrate_1x_gradsq_ho},
  {"test_array_integrate_2x_gradsq_ho", test_array_integrate_2x_gradsq_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_array_integrate_1x_dev", test_array_integrate_1x_dev},
  {"test_array_integrate_2x_dev", test_array_integrate_2x_dev},
  {"test_array_integrate_1x_gradsq_dev", test_array_integrate_1x_gradsq_dev},
  {"test_array_integrate_2x_gradsq_dev", test_array_integrate_2x_gradsq_dev},
  {"test_array_integrate_deterministic_dev", test_array_integrate_deterministic_dev},
#endif
  {NULL, NULL}
};
