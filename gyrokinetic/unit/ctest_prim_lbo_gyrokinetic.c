// Test construction of the gyrokinetic LBO primitive-moment type object.
// Verifies that the returned gkyl_prim_lbo_type has the expected dimension,
// basis-count and udim fields for a variety of (cdim, vdim, poly_order)
// configurations, and that acquire/release reference counting works.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

static void
check_prim(int cdim, int vdim, int poly_order)
{
  int pdim = cdim + vdim;

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  // Gyrokinetic phase space uses the gkhybrid basis at p=1, serendip otherwise.
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  TEST_CHECK(prim != NULL);
  TEST_CHECK(prim->cdim == cdim);
  TEST_CHECK(prim->pdim == pdim);
  TEST_CHECK(prim->poly_order == poly_order);
  TEST_CHECK(prim->num_config == cbasis.num_basis);
  TEST_CHECK(prim->num_phase == pbasis.num_basis);
  // Gyrokinetic flow has a single (parallel) velocity component.
  TEST_CHECK(prim->udim == 1);
  // Kernels must be wired up.
  TEST_CHECK(prim->self_prim != NULL);
  TEST_CHECK(prim->cross_prim != NULL);

  gkyl_prim_lbo_type_release(prim);
}

void
test_prim_ctor_1x1v_p1()
{
  check_prim(1, 1, 1);
}
void
test_prim_ctor_1x2v_p1()
{
  check_prim(1, 2, 1);
}
void
test_prim_ctor_2x2v_p1()
{
  check_prim(2, 2, 1);
}
void
test_prim_ctor_3x2v_p1()
{
  check_prim(3, 2, 1);
}
void
test_prim_ctor_1x1v_p2()
{
  check_prim(1, 1, 2);
}
void
test_prim_ctor_2x2v_p2()
{
  check_prim(2, 2, 2);
}

void
test_prim_ctor_acquire()
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 1, 2);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  // Acquire a second reference; the underlying object must survive the first
  // release, and report identical fields.
  struct gkyl_prim_lbo_type *prim2 = gkyl_prim_lbo_type_acquire(prim);
  TEST_CHECK(prim2 == prim);

  gkyl_prim_lbo_type_release(prim);

  TEST_CHECK(prim2->cdim == 1);
  TEST_CHECK(prim2->pdim == 3);
  TEST_CHECK(prim2->udim == 1);

  gkyl_prim_lbo_type_release(prim2);
}

#ifdef GKYL_HAVE_CUDA
static void
check_prim_lbo_parity_dev(int cdim, int vdim, int poly_order)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, cdim + vdim, poly_order);
  }
  int nc = cbasis.num_basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range rng, rng_ext;
  gkyl_rect_grid_init(
    &grid, cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){2, 2, 2}
  );
  gkyl_create_grid_ranges(&grid, (int[]){1, 1, 1}, &rng_ext, &rng);

  int ncs[8] = {3 * nc, 3 * nc, 2 * nc, nc, nc, 2 * nc, 2 * nc, 2 * nc};
  struct gkyl_array *ho[8], *dev[8];
  for (int i = 0; i < 8; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], rng_ext.volume);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], rng_ext.volume);
  }
  double s = pow(sqrt(2.0), cdim);
  for (long i = 0; i < rng_ext.volume; ++i) {
    double *m1 = gkyl_array_fetch(ho[0], i), *m2 = gkyl_array_fetch(ho[1], i),
           *bc = gkyl_array_fetch(ho[2], i), *nu = gkyl_array_fetch(ho[3], i),
           *aE = gkyl_array_fetch(ho[4], i);
    for (int k = 0; k < nc; ++k) {
      double p = 0.04 * sin(0.7 * (i + 1) + 0.3 * k);
      m1[k] = (k == 0 ? 1.5 * s : 0.0) + p;
      m1[nc + k] = (k == 0 ? 0.3 * s : 0.0) + 0.5 * p;
      m1[2 * nc + k] = (k == 0 ? 2.2 * s : 0.0) + 0.7 * p;
      m2[k] = (k == 0 ? 1.6 * s : 0.0) - p;
      m2[nc + k] = (k == 0 ? 0.25 * s : 0.0) + 0.4 * p;
      m2[2 * nc + k] = (k == 0 ? 2.4 * s : 0.0) + 0.6 * p;
      bc[k] = 0.02 * cos(0.5 * (i + 1) + 0.4 * k);
      bc[nc + k] = 0.03 * sin(0.4 * (i + 1) + 0.2 * k);
      nu[k] = (k == 0 ? 0.8 * s : 0.0) + 0.02 * p;
      aE[k] = (k == 0 ? 1.1 * s : 0.0) + 0.01 * p;
    }
  }
  for (int i = 0; i < 5; ++i) {
    gkyl_array_copy(dev[i], ho[i]);
  }

  struct gkyl_prim_lbo_calc *s_ho =
    gkyl_prim_lbo_gyrokinetic_calc_new(&grid, &cbasis, &pbasis, &rng, false);
  struct gkyl_prim_lbo_calc *s_dev =
    gkyl_prim_lbo_gyrokinetic_calc_new(&grid, &cbasis, &pbasis, &rng, true);
  struct gkyl_prim_lbo_cross_calc *c_ho =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&grid, &cbasis, &pbasis, &rng, false);
  struct gkyl_prim_lbo_cross_calc *c_dev =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&grid, &cbasis, &pbasis, &rng, true);

  gkyl_prim_lbo_calc_advance(s_ho, &rng, ho[0], ho[2], ho[3], ho[5]);
  gkyl_prim_lbo_calc_advance(s_ho, &rng, ho[1], ho[2], ho[3], ho[6]);
  gkyl_prim_lbo_cross_calc_advance(
    c_ho, &rng, ho[4], 1.0, ho[0], ho[5], 2.5, ho[1], ho[6], ho[2], ho[3], ho[7]
  );
  gkyl_prim_lbo_calc_advance(s_dev, &rng, dev[0], dev[2], dev[3], dev[5]);
  gkyl_prim_lbo_calc_advance(s_dev, &rng, dev[1], dev[2], dev[3], dev[6]);
  gkyl_prim_lbo_cross_calc_advance(
    c_dev, &rng, dev[4], 1.0, dev[0], dev[5], 2.5, dev[1], dev[6], dev[2], dev[3], dev[7]
  );

  struct gkyl_array *tmp = gkyl_array_new(GKYL_DOUBLE, 2 * nc, rng_ext.volume);
  int outs[2] = {5, 7};
  for (int p = 0; p < 2; ++p) {
    gkyl_array_copy(tmp, dev[outs[p]]);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &rng);
    while (gkyl_range_iter_next(&it)) {
      long loc = gkyl_range_idx(&rng, it.idx);
      const double *hv = gkyl_array_cfetch(ho[outs[p]], loc), *dv = gkyl_array_cfetch(tmp, loc);
      for (int k = 0; k < 2 * nc; ++k) {
        TEST_CHECK(fabs(hv[k] - dv[k]) <= 1e-11 * fmax(1.0, fabs(hv[k])));
      }
    }
  }
  gkyl_array_release(tmp);
  gkyl_prim_lbo_calc_release(s_ho);
  gkyl_prim_lbo_calc_release(s_dev);
  gkyl_prim_lbo_cross_calc_release(c_ho);
  gkyl_prim_lbo_cross_calc_release(c_dev);
  for (int i = 0; i < 8; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
}

void
test_prim_lbo_gyrokinetic_parity_dev(void)
{
  const int cases[][3] = {{1, 1, 1}, {1, 2, 1}, {2, 2, 1}, {3, 2, 1},
                          {1, 2, 2}, {2, 2, 2}, {3, 2, 2}};
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    check_prim_lbo_parity_dev(cases[i][0], cases[i][1], cases[i][2]);
  }
}
#endif

TEST_LIST = {
  {"prim_ctor_1x1v_p1", test_prim_ctor_1x1v_p1},
  {"prim_ctor_1x2v_p1", test_prim_ctor_1x2v_p1},
  {"prim_ctor_2x2v_p1", test_prim_ctor_2x2v_p1},
  {"prim_ctor_3x2v_p1", test_prim_ctor_3x2v_p1},
  {"prim_ctor_1x1v_p2", test_prim_ctor_1x1v_p2},
  {"prim_ctor_2x2v_p2", test_prim_ctor_2x2v_p2},
  {"prim_ctor_acquire", test_prim_ctor_acquire},
#ifdef GKYL_HAVE_CUDA
  {"prim_lbo_gyrokinetic_parity_dev", test_prim_lbo_gyrokinetic_parity_dev},
#endif
  {NULL, NULL}
};
