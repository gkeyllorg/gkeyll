// Tests of the fields without the Jacobian of the map of a mapped grid
// (gkyl_dg_maxwell_divide_map_jac), on non-orthogonal sinusoidal maps with p + 2 nodes per
// direction, for every configuration space of the Maxwell kernels:
//   * they are those of the host projections of the geometry (gkyl_dg_geom_divide_jac), to
//     round-off;
//   * the quotient is symmetric: in every cell, the sum over the coefficients of the quotient of a
//     state a times a state b is that of a times the quotient of b, to round-off;
//   * the quotient of the projection of a uniform field times the Jacobian of the map
//     (gkyl_dg_geom_proj_jac) is the uniform field, to round-off.

#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

// Non-orthogonal sinusoidal maps of [0, 1]^cdim.
static void
wavy_map(double t, const double *xc, double *xp, void *ctx)
{
  int cdim = *(const int *)ctx;
  double u = xc[0], v = cdim > 1 ? xc[1] : 0.0, w = cdim > 2 ? xc[2] : 0.0;
  double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = cdim > 2 ? sin(2 * M_PI * w) : 1.0;
  if (cdim == 1) {
    xp[0] = u + 0.05 * su;
    return;
  }
  double a = cdim == 2 ? 0.05 : 0.03;
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(4 * M_PI * v) * sw;
  if (cdim == 3) {
    xp[2] = w + a * su * sv * sin(4 * M_PI * w);
  }
}

// The uniform field of the eight components in ctx.
static void
uniform_field(double t, const double *xn, double *fout, void *ctx)
{
  const double *q = ctx;
  for (int i = 0; i < 8; ++i) {
    fout[i] = q[i];
  }
}

// A state with a different value in every coefficient of every cell.
static void
fill_state(struct gkyl_array *arr, double a, double b)
{
  for (long loc = 0; loc < arr->size; ++loc) {
    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      d[k] = sin(a + 0.7 * loc + b * k);
    }
  }
}

static void
check_divide(int cdim, int poly_order, bool use_tensor)
{
  struct gkyl_basis basis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  }
  int nb = basis.num_basis;

  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {5, 4, 3}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_geom *dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &grid,
    .range = &local_ext,
    .nquad = poly_order + 2,
    .ncurl = poly_order + 2,
    .mapc2p = wavy_map,
    .ctx = &cdim,
  });
  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .dg_geom = dg_geom,
    });

  struct gkyl_array *qa = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *qb = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *qa_no_J = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *qb_no_J = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *qa_ref = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  fill_state(qa, 1.0, 1.3);
  fill_state(qb, 0.4, 2.1);

  gkyl_dg_maxwell_divide_map_jac(&basis, &local_ext, records, qa, qa_no_J);
  gkyl_dg_maxwell_divide_map_jac(&basis, &local_ext, records, qb, qb_no_J);
  gkyl_dg_geom_divide_jac(dg_geom, &basis, &local_ext, 8, qa, qa_ref);

  double err_ref = 0.0, max_ref = 0.0, err_sym = 0.0, max_sym = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *a = gkyl_array_cfetch(qa, loc), *b = gkyl_array_cfetch(qb, loc);
    const double *a_no_J = gkyl_array_cfetch(qa_no_J, loc);
    const double *b_no_J = gkyl_array_cfetch(qb_no_J, loc);
    const double *a_ref = gkyl_array_cfetch(qa_ref, loc);
    for (int c = 0; c < 8; ++c) {
      double ab = 0.0, ba = 0.0, mag = 0.0;
      for (int k = 0; k < nb; ++k) {
        int i = c * nb + k;
        err_ref = fmax(err_ref, fabs(a_no_J[i] - a_ref[i]));
        max_ref = fmax(max_ref, fabs(a_ref[i]));
        ab += a_no_J[i] * b[i];
        ba += a[i] * b_no_J[i];
        mag += fabs(a_no_J[i] * b[i]);
      }
      err_sym = fmax(err_sym, fabs(ab - ba));
      max_sym = fmax(max_sym, mag);
    }
  }
  TEST_CHECK(err_ref < 1.0e-13 * max_ref);
  TEST_MSG(
    "%dx p%d %s: largest difference from the host projection %.3e of %.3e", cdim, poly_order,
    use_tensor ? "tensor" : "ser", err_ref, max_ref
  );
  TEST_CHECK(err_sym < 1.0e-13 * max_sym);
  TEST_MSG("largest asymmetry %.3e of %.3e", err_sym, max_sym);

  // The quotient of the projection of a uniform field times the Jacobian.
  double q0[8] = {0.7, -0.4, 0.25, 0.3, 0.55, -0.6, 0.2, -0.35};
  gkyl_dg_geom_proj_jac(dg_geom, &basis, &local_ext, 0.0, uniform_field, q0, 8, qa);
  gkyl_dg_maxwell_divide_map_jac(&basis, &local_ext, records, qa, qa_no_J);
  double phi0 = 1.0 / pow(sqrt(2.0), cdim); // the constant basis function
  double err_uni = 0.0;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(qa_no_J, gkyl_range_idx(&local_ext, iter.idx));
    for (int c = 0; c < 8; ++c) {
      for (int k = 0; k < nb; ++k) {
        double expect = k == 0 ? q0[c] / phi0 : 0.0;
        err_uni = fmax(err_uni, fabs(q[c * nb + k] - expect));
      }
    }
  }
  TEST_CHECK(err_uni < 1.0e-13);
  TEST_MSG("uniform field: largest error %.3e", err_uni);

  gkyl_array_release(qa);
  gkyl_array_release(qb);
  gkyl_array_release(qa_no_J);
  gkyl_array_release(qb_no_J);
  gkyl_array_release(qa_ref);
  gkyl_dg_metric_records_release(records);
  gkyl_dg_geom_release(dg_geom);
}

static void
test_divide_map_jac(void)
{
  for (int p = 1; p <= 3; ++p) {
    check_divide(1, p, false);
    check_divide(2, p, false);
  }
  check_divide(2, 2, true);
  check_divide(2, 3, true);
  check_divide(3, 1, false);
  check_divide(3, 2, false);
  check_divide(3, 2, true);
}

TEST_LIST = {
  {"divide_map_jac", test_divide_map_jac},
  {NULL, NULL},
};
