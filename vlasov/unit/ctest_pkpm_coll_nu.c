// Tests for the collision frequency at the configuration-space Gauss-Legendre nodes.
#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_pkpm_coll_nu.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

static void
fill(struct gkyl_array *arr, const struct gkyl_range *range, double a, double b)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(arr, gkyl_range_idx(range, iter.idx));
    for (int k = 0; k < arr->ncomp; ++k) {
      d[k] = a + b * k;
    }
  }
}

// Reference frequency, Spitzer scaling, the floor and non-positive densities.
static void
test_advance(int cdim)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nc = cbasis.num_basis;
  int lower[GKYL_MAX_CDIM] = {1, 1, 1}, upper[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_range range;
  gkyl_range_init(&range, cdim, lower, upper);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  // node fields [n, u (3), vtsq] of the species and of its partner
  struct gkyl_array *prim_s = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *prim_r = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *nu = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  fill(ref, &range, 2.0, 0.1);
  fill(prim_s, &range, 0.5, 0.01);
  fill(prim_r, &range, 1.5, 0.02);

  struct gkyl_pkpm_coll_nu *up_ref = gkyl_pkpm_coll_nu_inew(&(struct gkyl_pkpm_coll_nu_inp){
    .conf_basis = &cbasis,
    .spitzer = false,
    .vtsq_min = 0.0,
    .use_gpu = false,
  });
  gkyl_pkpm_coll_nu_advance(up_ref, &range, ref, prim_s, prim_r, nu);
  long loc = gkyl_range_idx(&range, lower);
  const double *nu_d = gkyl_array_cfetch(nu, loc), *ref_d = gkyl_array_cfetch(ref, loc);
  for (int q = 0; q < nc; ++q) {
    TEST_CHECK(gkyl_compare_double(nu_d[q], ref_d[q], 1e-15));
  }

  double vtsq_min = 0.75;
  struct gkyl_pkpm_coll_nu *up_sp = gkyl_pkpm_coll_nu_inew(&(struct gkyl_pkpm_coll_nu_inp){
    .conf_basis = &cbasis,
    .spitzer = true,
    .vtsq_min = vtsq_min,
    .use_gpu = false,
  });
  double *n_w = gkyl_array_fetch(prim_r, loc);
  n_w[nc - 1] = -1.0; // a node with a negative density has no collisions
  gkyl_pkpm_coll_nu_advance(up_sp, &range, ref, prim_s, prim_r, nu);
  const double *vs_d = (const double *)gkyl_array_cfetch(prim_s, loc) + 4 * nc;
  const double *vr_d = (const double *)gkyl_array_cfetch(prim_r, loc) + 4 * nc;
  for (int q = 0; q < nc; ++q) {
    double vsum = fmax(vs_d[q], vtsq_min) + fmax(vr_d[q], vtsq_min);
    double expected = q == nc - 1 ? 0.0 : ref_d[q] * n_w[q] / pow(vsum, 1.5);
    TEST_CHECK(gkyl_compare_double(nu_d[q], expected, 1e-14));
    TEST_MSG("node %d: got %g, expected %g", q, nu_d[q], expected);
  }

  gkyl_pkpm_coll_nu_release(up_ref);
  gkyl_pkpm_coll_nu_release(up_sp);
  gkyl_array_release(ref);
  gkyl_array_release(prim_s);
  gkyl_array_release(prim_r);
  gkyl_array_release(nu);
}

// The tabulated scaling nu_ref n_r G(vtsq_s + vtsq_r): a coarse table of a power law gives the
// power law, a table of another function the interpolation that is linear in ln(G) against
// ln(vtsq_s + vtsq_r), a table that does not reach the node values its end values, and a node of
// negative density no collisions.
static void
test_table(int cdim)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nc = cbasis.num_basis;
  int lower[GKYL_MAX_CDIM] = {1, 1, 1}, upper[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_range range;
  gkyl_range_init(&range, cdim, lower, upper);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  struct gkyl_array *prim_s = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *prim_r = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *nu = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  fill(ref, &range, 2.0, 0.1);
  fill(prim_s, &range, 0.5, 0.01);
  fill(prim_r, &range, 1.5, 0.02);
  long loc = gkyl_range_idx(&range, lower);
  const double *nu_d = gkyl_array_cfetch(nu, loc), *ref_d = gkyl_array_cfetch(ref, loc);
  double *n_r = gkyl_array_fetch(prim_r, loc);
  n_r[nc - 1] = -1.0; // a node with a negative density has no collisions
  const double *vs_d = (const double *)gkyl_array_cfetch(prim_s, loc) + 4 * nc;
  const double *vr_d = (const double *)gkyl_array_cfetch(prim_r, loc) + 4 * nc;
  double w_min = vs_d[0] + vr_d[0], w_max = vs_d[nc - 1] + vr_d[nc - 1];

  // [0] a power law on five points over three decades; [1] another function on a table that
  // holds the node values; [2] the same function on a table between the node values
  enum { NUM_CASE = 3, MAX_TABLE = 16 };
  int num_table[NUM_CASE] = {5, 16, 4};
  double w_lower[NUM_CASE] = {0.1, 0.5 * w_min, w_min + 0.3 * (w_max - w_min)};
  double w_upper[NUM_CASE] = {100.0, 2.0 * w_max, w_min + 0.6 * (w_max - w_min)};
  for (int c = 0; c < NUM_CASE; ++c) {
    double table[MAX_TABLE], ln_lo = log(w_lower[c]), ln_up = log(w_upper[c]);
    double dln = (ln_up - ln_lo) / (num_table[c] - 1);
    for (int i = 0; i < num_table[c]; ++i) {
      double w = exp(ln_lo + i * dln);
      table[i] = c == 0 ? log(3.0) - 1.5 * log(w) : log(w * (1.0 + 0.3 * w));
    }
    struct gkyl_pkpm_coll_nu *up = gkyl_pkpm_coll_nu_inew(&(struct gkyl_pkpm_coll_nu_inp){
      .conf_basis = &cbasis,
      .num_table = num_table[c],
      .table = table,
      .ln_w_lower = ln_lo,
      .ln_w_upper = ln_up,
      .use_gpu = false,
    });
    gkyl_pkpm_coll_nu_advance(up, &range, ref, prim_s, prim_r, nu);
    for (int q = 0; q < nc; ++q) {
      double w = vs_d[q] + vr_d[q], g = 3.0 / pow(w, 1.5);
      if (c > 0) {
        // the interpolation, with the position held to the table
        double pos = fmin(fmax((log(w) - ln_lo) / dln, 0.0), num_table[c] - 1.0);
        int idx = (int)fmin(floor(pos), num_table[c] - 2.0);
        g = exp(table[idx] + (pos - idx) * (table[idx + 1] - table[idx]));
        // inside a table of 16 points the function itself to 1e-3, outside its end values
        bool is_inside = w >= w_lower[c] && w <= w_upper[c];
        double func = is_inside ? w * (1.0 + 0.3 * w) :
                                  (w < w_lower[c] ? exp(table[0]) : exp(table[num_table[c] - 1]));
        TEST_CHECK(c == 2 && is_inside ? true : fabs(g / func - 1.0) < 1.0e-3);
        TEST_MSG("case %d node %d: interpolation %g, function %g", c, q, g, func);
      }
      double expected = q == nc - 1 ? 0.0 : ref_d[q] * n_r[q] * g;
      TEST_CHECK(gkyl_compare_double(nu_d[q], expected, 1e-13));
      TEST_MSG("case %d node %d: got %.16g, expected %.16g", c, q, nu_d[q], expected);
    }
    gkyl_pkpm_coll_nu_release(up);
  }

  gkyl_array_release(ref);
  gkyl_array_release(prim_s);
  gkyl_array_release(prim_r);
  gkyl_array_release(nu);
}

void
test_table_1x()
{
  test_table(1);
}

void
test_table_3x()
{
  test_table(3);
}

void
test_advance_1x()
{
  test_advance(1);
}

void
test_advance_3x()
{
  test_advance(3);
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

// The reference frequency, its Spitzer scaling (with a floor and a node of negative density) and
// its tabulated scaling on the device against the host.
static void
test_device(int cdim)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nc = cbasis.num_basis;
  int lower[GKYL_MAX_CDIM] = {1, 1, 1}, upper[GKYL_MAX_CDIM] = {5, 3, 2};
  struct gkyl_range range;
  gkyl_range_init(&range, cdim, lower, upper);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  struct gkyl_array *prim_s = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *prim_r = gkyl_array_new(GKYL_DOUBLE, 5 * nc, range.volume);
  struct gkyl_array *nu = gkyl_array_new(GKYL_DOUBLE, nc, range.volume);
  fill(ref, &range, 2.0, 0.1);
  fill(prim_s, &range, 0.5, 0.01);
  fill(prim_r, &range, 1.5, 0.02);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    double *prim_s_d = gkyl_array_fetch(prim_s, loc), *prim_r_d = gkyl_array_fetch(prim_r, loc);
    for (int k = 0; k < 5 * nc; ++k) {
      prim_s_d[k] *= 1.0 + 0.1 * loc;
      prim_r_d[k] *= 1.0 + 0.05 * loc;
    }
    prim_r_d[loc % nc] = -1.0; // a node with a negative density
  }
  struct gkyl_array *ref_dev = mkarr_dev(ref), *prim_s_dev = mkarr_dev(prim_s);
  struct gkyl_array *prim_r_dev = mkarr_dev(prim_r), *nu_dev = mkarr_dev(nu);

  // the reference frequency, its Spitzer scaling, and its tabulated scaling (a table that holds
  // some of the node values only)
  double table[6] = {0.3, -0.2, 0.1, 0.9, 1.4, 1.2};
  for (int mode = 0; mode < 3; ++mode) {
    struct gkyl_pkpm_coll_nu_inp inp = {
      .conf_basis = &cbasis,
      .spitzer = mode == 1,
      .vtsq_min = 0.6,
      .num_table = mode == 2 ? 6 : 0,
      .table = table,
      .ln_w_lower = log(3.0),
      .ln_w_upper = log(30.0),
      .use_gpu = false,
    };
    struct gkyl_pkpm_coll_nu *up = gkyl_pkpm_coll_nu_inew(&inp);
    inp.use_gpu = true;
    struct gkyl_pkpm_coll_nu *up_dev = gkyl_pkpm_coll_nu_inew(&inp);
    gkyl_pkpm_coll_nu_advance(up, &range, ref, prim_s, prim_r, nu);
    gkyl_pkpm_coll_nu_advance(up_dev, &range, ref_dev, prim_s_dev, prim_r_dev, nu_dev);
    const char *name[3] = {"reference frequency", "Spitzer frequency", "tabulated frequency"};
    check_host_dev(name[mode], cdim, nu, nu_dev);
    gkyl_pkpm_coll_nu_release(up);
    gkyl_pkpm_coll_nu_release(up_dev);
  }

  gkyl_array_release(ref);
  gkyl_array_release(prim_s);
  gkyl_array_release(prim_r);
  gkyl_array_release(nu);
  gkyl_array_release(ref_dev);
  gkyl_array_release(prim_s_dev);
  gkyl_array_release(prim_r_dev);
  gkyl_array_release(nu_dev);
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
  {"advance_1x", test_advance_1x},
  {"advance_3x", test_advance_3x},
  {"table_1x", test_table_1x},
  {"table_3x", test_table_3x},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
