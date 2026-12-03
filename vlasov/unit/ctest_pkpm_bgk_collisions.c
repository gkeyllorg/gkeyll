// Tests for the PKPM BGK operator with its rate at the nodes: the explicit term must equal the
// Galerkin product of the collision frequency and (J f_t - f) block by block, relax only F and G
// toward the target, keep int M0_perp dw = 0, and add the largest node rate to the CFL rate. The
// implicit step must change f by the Galerkin product of (1 - S) and (J f_t - f), with the shape
// factor S = min(1, temp_ratio temp_ratio_other / (1 + (rate + rate_other) dt)).
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_pkpm_bgk_collisions.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

#define NB 8
#define NV 3

static double
rnd(void)
{
  return 2.0 * rand() / (double)RAND_MAX - 1.0;
}

// With implicit set, the node values of rate are the shape factor S, and the product is taken with
// 1 - S.
static void
test_bgk(int cdim, bool implicit)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  int nc = cbasis.num_basis, np = pbasis.num_basis;

  int clo[3] = {1, 1, 1}, cup[3] = {2, 2, 2}, vlo[1] = {1}, vup[1] = {4};
  int plo[4] = {1, 1, 1, 1}, pup[4] = {2, 2, 2, 2};
  pup[cdim] = vup[0];
  struct gkyl_range crange, vrange, prange;
  gkyl_range_init(&crange, cdim, clo, cup);
  gkyl_range_init(&vrange, 1, vlo, vup);
  gkyl_range_init(&prange, cdim + 1, plo, pup);

  struct gkyl_array *rate = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  struct gkyl_array *nu_modal = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  struct gkyl_array *factor = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  struct gkyl_array *f_lte = gkyl_array_new(GKYL_DOUBLE, NV, vrange.volume);
  struct gkyl_array *fin = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *target_nodal = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *target = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *cfl = gkyl_array_new(GKYL_DOUBLE, 1, prange.volume);
  struct gkyl_array *block = gkyl_array_new(GKYL_DOUBLE, np, prange.volume);
  struct gkyl_array *prod = gkyl_array_new(GKYL_DOUBLE, np, prange.volume);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(target_nodal, 0.0);
  gkyl_array_clear(target, 0.0);
  gkyl_array_clear(cfl, 0.0);

  struct gkyl_dg_conf_nodal *conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  });

  double J = 1.7;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&crange, iter.idx);
    double *r = gkyl_array_fetch(rate, loc);
    double *fac = gkyl_array_fetch(factor, loc);
    for (int q = 0; q < nc; ++q) {
      r[q] = implicit ? 0.5 * (1.0 + rnd()) : 1.0 + 0.5 * fabs(rnd());
      fac[q] = implicit ? 1.0 - r[q] : r[q];
    }
    double *j = gkyl_array_fetch(jacob, loc);
    j[0] = J;
  }
  gkyl_dg_conf_nodal_conf_to_modal(conf_nodal, &crange, factor, nu_modal);
  gkyl_range_iter_init(&iter, &vrange);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(f_lte, gkyl_range_idx(&vrange, iter.idx));
    for (int j = 0; j < NV; ++j) {
      d[j] = rnd();
    }
  }
  gkyl_range_iter_init(&iter, &prange);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(fin, gkyl_range_idx(&prange, iter.idx));
    for (int k = 0; k < NB * np; ++k) {
      d[k] = rnd();
    }
  }

  struct gkyl_pkpm_bgk_collisions *up =
    gkyl_pkpm_bgk_collisions_inew(&(struct gkyl_pkpm_bgk_collisions_inp){
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .use_gpu = false,
    });
  if (implicit) {
    // in place on the expansions: the change of f is the right-hand side
    gkyl_array_copy(rhs, fin);
    gkyl_pkpm_bgk_collisions_implicit_advance(
      up, &crange, &vrange, &prange, rate, jacob, f_lte, rhs
    );
    gkyl_array_accumulate(rhs, -1.0, fin);
  } else {
    gkyl_pkpm_bgk_collisions_advance(
      up, &crange, &vrange, &prange, rate, jacob, f_lte, fin, rhs, cfl
    );
  }

  // The modal target [J f_t, J f_t, 0, ...], uniform in configuration space.
  gkyl_range_iter_init(&iter, &prange);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(&prange, iter.idx);
    const double *ft = gkyl_array_cfetch(f_lte, gkyl_range_idx(&vrange, &iter.idx[cdim]));
    double *tn = gkyl_array_fetch(target_nodal, ploc);
    for (int b = 0; b < 2; ++b) {
      for (int q = 0; q < nc; ++q) {
        for (int j = 0; j < NV; ++j) {
          tn[b * np + q * NV + j] = J * ft[j];
        }
      }
    }
  }
  gkyl_dg_conf_nodal_phase_to_modal_accumulate(conf_nodal, &prange, target_nodal, target);

  // The reference: block by block, the Galerkin product of nu (or 1 - S) and (J f_t - f).
  for (int b = 0; b < NB; ++b) {
    gkyl_range_iter_init(&iter, &prange);
    while (gkyl_range_iter_next(&iter)) {
      long ploc = gkyl_range_idx(&prange, iter.idx);
      const double *td = gkyl_array_cfetch(target, ploc);
      const double *fd = gkyl_array_cfetch(fin, ploc);
      double *bd = gkyl_array_fetch(block, ploc);
      for (int k = 0; k < np; ++k) {
        bd[k] = td[b * np + k] - fd[b * np + k];
      }
    }
    gkyl_dg_mul_conf_phase_op_range(&cbasis, &pbasis, prod, nu_modal, block, &crange, &prange);

    gkyl_range_iter_init(&iter, &prange);
    while (gkyl_range_iter_next(&iter)) {
      long ploc = gkyl_range_idx(&prange, iter.idx);
      const double *rd = gkyl_array_cfetch(rhs, ploc), *pd = gkyl_array_cfetch(prod, ploc);
      for (int k = 0; k < np; ++k) {
        TEST_CHECK(fabs(rd[b * np + k] - pd[k]) < 1e-13);
      }
    }
  }

  gkyl_range_iter_init(&iter, &prange);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rate, gkyl_range_idx(&crange, iter.idx));
    double rmax = 0.0;
    for (int q = 0; q < nc; ++q) {
      rmax = fmax(rmax, r[q]);
    }
    const double *c = gkyl_array_cfetch(cfl, gkyl_range_idx(&prange, iter.idx));
    TEST_CHECK(implicit ? c[0] == 0.0 : gkyl_compare_double(c[0], rmax, 1e-15));
  }

  gkyl_pkpm_bgk_collisions_release(up);
  gkyl_dg_conf_nodal_release(conf_nodal);
  gkyl_array_release(factor);
  gkyl_array_release(target_nodal);
  gkyl_array_release(target);
  gkyl_array_release(rate);
  gkyl_array_release(nu_modal);
  gkyl_array_release(jacob);
  gkyl_array_release(f_lte);
  gkyl_array_release(fin);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
  gkyl_array_release(block);
  gkyl_array_release(prod);
}

void
test_explicit_1x()
{
  test_bgk(1, false);
}

void
test_explicit_2x()
{
  test_bgk(2, false);
}

void
test_explicit_3x()
{
  test_bgk(3, false);
}

void
test_implicit_1x()
{
  test_bgk(1, true);
}

void
test_implicit_2x()
{
  test_bgk(2, true);
}

void
test_implicit_3x()
{
  test_bgk(3, true);
}

// Random node values in [lo, hi] on a configuration range.
static struct gkyl_array *
random_nodal(const struct gkyl_range *crange, int nc, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, nc, crange->volume);
  for (long i = 0; i < arr->size; ++i) {
    double *d = gkyl_array_fetch(arr, i);
    for (int q = 0; q < nc; ++q) {
      d[q] = lo + 0.5 * (hi - lo) * (1.0 + rnd());
    }
  }
  return arr;
}

// The shape factor of the implicit step with and without a second frequency and with zero, one
// or two temperature ratios; a negative frequency at the first node of every cell reaches the
// cap when nothing else enters.
static void
test_shape(void)
{
  int cdim = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  int nc = cbasis.num_basis;
  int clo[2] = {1, 1}, cup[2] = {3, 2};
  struct gkyl_range crange;
  gkyl_range_init(&crange, cdim, clo, cup);
  double dt = 0.7;

  struct gkyl_array *rate = random_nodal(&crange, nc, 0.2, 3.0);
  struct gkyl_array *rate_other = random_nodal(&crange, nc, 0.1, 2.0);
  struct gkyl_array *ratio = random_nodal(&crange, nc, 0.5, 4.0);
  struct gkyl_array *ratio_other = random_nodal(&crange, nc, 0.3, 2.0);
  struct gkyl_array *shape = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  for (long i = 0; i < rate->size; ++i) {
    double *rate_d = gkyl_array_fetch(rate, i);
    rate_d[0] = -0.3;
  }
  struct gkyl_pkpm_bgk_collisions *up =
    gkyl_pkpm_bgk_collisions_inew(&(struct gkyl_pkpm_bgk_collisions_inp){
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .use_gpu = false,
    });

  // each optional array present or absent
  for (int mask = 0; mask < 8; ++mask) {
    const struct gkyl_array *rate_o = (mask & 1) ? rate_other : 0;
    const struct gkyl_array *ratio_a = (mask & 2) ? ratio : 0;
    const struct gkyl_array *ratio_o = (mask & 4) ? ratio_other : 0;
    gkyl_pkpm_bgk_collisions_shape(up, &crange, dt, rate, rate_o, ratio_a, ratio_o, shape);
    int num_capped = 0;
    for (long i = 0; i < shape->size; ++i) {
      const double *rate_d = gkyl_array_cfetch(rate, i), *shape_d = gkyl_array_cfetch(shape, i);
      for (int q = 0; q < nc; ++q) {
        double rate_tot = rate_d[q];
        double ratio_tot = 1.0;
        if (rate_o) {
          rate_tot += ((const double *)gkyl_array_cfetch(rate_o, i))[q];
        }
        if (ratio_a) {
          ratio_tot *= ((const double *)gkyl_array_cfetch(ratio_a, i))[q];
        }
        if (ratio_o) {
          ratio_tot *= ((const double *)gkyl_array_cfetch(ratio_o, i))[q];
        }
        double shape_ref = fmin(1.0, ratio_tot / (1.0 + rate_tot * dt));
        TEST_CHECK(gkyl_compare_double(shape_d[q], shape_ref, 1.0e-14));
        TEST_MSG("mask %d node %d: got %g, expected %g", mask, q, shape_d[q], shape_ref);
        TEST_CHECK(shape_d[q] > 0.0 && shape_d[q] <= 1.0);
        num_capped += shape_d[q] == 1.0;
      }
    }
    // alone, the negative frequency takes the factor above 1
    TEST_CHECK(mask != 0 || num_capped > 0);
  }

  gkyl_pkpm_bgk_collisions_release(up);
  gkyl_array_release(rate);
  gkyl_array_release(rate_other);
  gkyl_array_release(ratio);
  gkyl_array_release(ratio_other);
  gkyl_array_release(shape);
}

#ifdef GKYL_HAVE_CUDA

// A new device array with the values of a host array.
static struct gkyl_array *
mkarr_dev(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev, arr_ho);
  return arr_dev;
}

// The largest difference between a host array and a device array, against the largest value.
static void
check_host_dev(
  const char *name, int cdim, const struct gkyl_array *arr_ho, const struct gkyl_array *arr_dev
)
{
  struct gkyl_array *arr_dev_ho = gkyl_array_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev_ho, arr_dev);
  double max_val = 0.0, max_diff = 0.0;
  for (long i = 0; i < arr_ho->size; ++i) {
    const double *ho_d = gkyl_array_cfetch(arr_ho, i), *dev_d = gkyl_array_cfetch(arr_dev_ho, i);
    for (int k = 0; k < arr_ho->ncomp; ++k) {
      max_val = fmax(max_val, fabs(ho_d[k]));
      max_diff = fmax(max_diff, fabs(ho_d[k] - dev_d[k]));
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_MSG("%dx %s: the host array is zero", cdim, name);
  TEST_CHECK(max_diff <= 1e-13 * max_val);
  TEST_MSG(
    "%dx %s: device differs from host by %g (largest value %g)", cdim, name, max_diff, max_val
  );
  gkyl_array_release(arr_dev_ho);
}

// The explicit term with its CFL rate, the implicit step and the shape factor on the device
// against the host.
static void
test_device(int cdim)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  int nc = cbasis.num_basis, np = pbasis.num_basis;

  int clo[3] = {1, 1, 1}, cup[3] = {3, 2, 2}, vlo[1] = {1}, vup[1] = {5};
  int plo[4] = {1, 1, 1, 1}, pup[4] = {3, 2, 2, 2};
  pup[cdim] = vup[0];
  struct gkyl_range crange, vrange, prange;
  gkyl_range_init(&crange, cdim, clo, cup);
  gkyl_range_init(&vrange, 1, vlo, vup);
  gkyl_range_init(&prange, cdim + 1, plo, pup);

  struct gkyl_array *rate = random_nodal(&crange, nc, 0.2, 3.0);
  struct gkyl_array *rate_other = random_nodal(&crange, nc, 0.1, 2.0);
  struct gkyl_array *ratio = random_nodal(&crange, nc, 0.5, 4.0);
  struct gkyl_array *shape = gkyl_array_new(GKYL_DOUBLE, nc, crange.volume);
  struct gkyl_array *jacob = random_nodal(&crange, nc, 0.5, 2.0);
  struct gkyl_array *f_lte = gkyl_array_new(GKYL_DOUBLE, NV, vrange.volume);
  struct gkyl_array *fin = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *cfl = gkyl_array_new(GKYL_DOUBLE, 1, prange.volume);
  for (long i = 0; i < f_lte->size; ++i) {
    double *d = gkyl_array_fetch(f_lte, i);
    for (int j = 0; j < NV; ++j) {
      d[j] = rnd();
    }
  }
  for (long i = 0; i < fin->size; ++i) {
    double *fin_d = gkyl_array_fetch(fin, i), *rhs_d = gkyl_array_fetch(rhs, i);
    for (int k = 0; k < NB * np; ++k) {
      fin_d[k] = rnd();
      rhs_d[k] = rnd();
    }
    double *cfl_d = gkyl_array_fetch(cfl, i);
    cfl_d[0] = 0.3 + 0.1 * rnd();
  }
  struct gkyl_array *rate_dev = mkarr_dev(rate), *rate_other_dev = mkarr_dev(rate_other);
  struct gkyl_array *ratio_dev = mkarr_dev(ratio), *shape_dev = mkarr_dev(shape);
  struct gkyl_array *jacob_dev = mkarr_dev(jacob), *f_lte_dev = mkarr_dev(f_lte);
  struct gkyl_array *fin_dev = mkarr_dev(fin), *rhs_dev = mkarr_dev(rhs), *cfl_dev = mkarr_dev(cfl);

  struct gkyl_pkpm_bgk_collisions_inp inp = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  };
  struct gkyl_pkpm_bgk_collisions *up = gkyl_pkpm_bgk_collisions_inew(&inp);
  inp.use_gpu = true;
  struct gkyl_pkpm_bgk_collisions *up_dev = gkyl_pkpm_bgk_collisions_inew(&inp);

  gkyl_pkpm_bgk_collisions_advance(up, &crange, &vrange, &prange, rate, jacob, f_lte, fin, rhs, cfl);
  gkyl_pkpm_bgk_collisions_advance(
    up_dev, &crange, &vrange, &prange, rate_dev, jacob_dev, f_lte_dev, fin_dev, rhs_dev, cfl_dev
  );
  check_host_dev("explicit right-hand side", cdim, rhs, rhs_dev);
  check_host_dev("CFL rate", cdim, cfl, cfl_dev);

  gkyl_pkpm_bgk_collisions_shape(up, &crange, 0.7, rate, 0, 0, 0, shape);
  gkyl_pkpm_bgk_collisions_shape(up_dev, &crange, 0.7, rate_dev, 0, 0, 0, shape_dev);
  check_host_dev("shape factor of self collisions", cdim, shape, shape_dev);
  gkyl_pkpm_bgk_collisions_shape(up, &crange, 0.7, rate, rate_other, ratio, 0, shape);
  gkyl_pkpm_bgk_collisions_shape(
    up_dev, &crange, 0.7, rate_dev, rate_other_dev, ratio_dev, 0, shape_dev
  );
  check_host_dev("shape factor with a temperature change", cdim, shape, shape_dev);

  gkyl_pkpm_bgk_collisions_implicit_advance(up, &crange, &vrange, &prange, shape, jacob, f_lte, fin);
  gkyl_pkpm_bgk_collisions_implicit_advance(
    up_dev, &crange, &vrange, &prange, shape_dev, jacob_dev, f_lte_dev, fin_dev
  );
  check_host_dev("implicit step", cdim, fin, fin_dev);

  gkyl_pkpm_bgk_collisions_release(up);
  gkyl_pkpm_bgk_collisions_release(up_dev);
  struct gkyl_array *arrs[] = {rate,           rate_other, ratio,     shape,     jacob,
                               f_lte,          fin,        rhs,       cfl,       rate_dev,
                               rate_other_dev, ratio_dev,  shape_dev, jacob_dev, f_lte_dev,
                               fin_dev,        rhs_dev,    cfl_dev};
  for (int i = 0; i < sizeof(arrs) / sizeof(arrs[0]); ++i) {
    gkyl_array_release(arrs[i]);
  }
}

static void
test_device_1x(void)
{
  test_device(1);
}

static void
test_device_2x(void)
{
  test_device(2);
}

static void
test_device_3x(void)
{
  test_device(3);
}

#endif

TEST_LIST = {
  {"explicit_1x", test_explicit_1x},
  {"explicit_2x", test_explicit_2x},
  {"explicit_3x", test_explicit_3x},
  {"implicit_1x", test_implicit_1x},
  {"implicit_2x", test_implicit_2x},
  {"implicit_3x", test_implicit_3x},
  {"shape", test_shape},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
