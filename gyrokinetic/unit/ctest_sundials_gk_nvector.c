#include <acutest.h>
#include <math.h>
#include <stdio.h>
#include <gkyl_sundials_gk_nvector_priv.h>

#ifdef GKYL_HAVE_SUNDIALS

#include <gkyl_array_ops.h>
#include <gkyl_sundials_gk_priv.h>
#include <nvector/nvector_manyvector.h>
#include <gkyl_null_comm.h>

static struct gkyl_array *
mkarr(bool use_gpu, int ncomp, long size)
{
  // Allocate a double array on host or device.
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

static void
check(double actual, double expected)
{
  TEST_CHECK(fabs(actual - expected) <= 2e-12 * fmax(1., fabs(expected)));
  TEST_MSG("actual %.17g, expected %.17g", actual, expected);
}

// Check active values and poison cells independently, also for strided subranges.
static void
check_array(
  N_Vector v, struct gkyl_array *arr_ho, const struct gkyl_range *parent,
  const struct gkyl_range *active, double value, double poison
)
{
  gkyl_array_copy(arr_ho, gkyl_sundials_gk_nvector_array(v->content));
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, parent);
  while (gkyl_range_iter_next(&it)) {
    const double *p = gkyl_array_cfetch(arr_ho, gkyl_range_idx(parent, it.idx));
    double expected = gkyl_range_contains_idx(active, it.idx) ? value : poison;
    for (int k = 0; k < arr_ho->ncomp; k++) {
      check(p[k], expected);
    }
  }
}

static void
check_vectors(struct gkyl_comm *comm, struct gkyl_sundials_gk *sgk, bool gpu)
{
  // Active cells form a range with holes in its parent's indexing.
  struct gkyl_range parent, range;
  gkyl_range_init(&parent, 2, (int[]){0, 0}, (int[]){4, 3});
  gkyl_sub_range_init(&range, &parent, (int[]){1, 1}, (int[]){2, 2});

  struct gkyl_array *arr = mkarr(gpu, 3, parent.volume);

  struct gkyl_array *arr_ho = mkarr(false, arr->ncomp, arr->size);
  gkyl_array_clear(arr, -999.);
  struct sundials_gk_nvector *x_gk = gkyl_sundials_gk_nvector_new(sgk, arr, &range, comm);
  TEST_ASSERT(x_gk != NULL);
  N_Vector x = x_gk->nvector;
  N_Vector y = N_VClone(x), z = N_VClone(x), w = N_VClone(x);
  TEST_ASSERT(x && y && z && w);
  TEST_ASSERT(gkyl_sundials_gk_nvector_array(y->content) != arr);
  TEST_ASSERT(gkyl_array_is_cu_dev(gkyl_sundials_gk_nvector_array(y->content)) == gpu);
  N_Vector blank = N_VCloneEmpty(x);
  TEST_ASSERT(gkyl_sundials_gk_nvector_array(blank->content) == NULL);
  gkyl_sundials_gk_nvector_release(blank->content);
  double n = 3 * range.volume;
  check(N_VGetLength(x), n);
  check(N_VGetLocalLength(x), n);
  N_VConst(2., x);
  N_VConst(3., y);
  gkyl_array_clear(gkyl_sundials_gk_nvector_array(z->content), -999.);
  N_VLinearSum(2., x, -1., y, z);
  check_array(z, arr_ho, &parent, &range, 1., -999.);
  N_VLinearSum(2., x, -1., y, x); // Alias the first input.
  N_VLinearSum(2., x, -1., y, y); // Alias the second input.
  check_array(x, arr_ho, &parent, &range, 1., -999.);
  N_VProd(x, y, z);
  check_array(z, arr_ho, &parent, &range, -1., -999.);
  N_VDiv(z, y, z);
  check_array(z, arr_ho, &parent, &range, 1., -999.);
  N_VScale(-2., z, z);
  N_VAbs(z, z);
  N_VInv(z, z);
  N_VAddConst(z, 0.5, z);
  check_array(z, arr_ho, &parent, &range, 1., -999.);

  // Nonuniform component weights distinguish sum((w*x)^2) from sum(w*x^2).
  gkyl_array_clear(arr_ho, -999.);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &range);
  while (gkyl_range_iter_next(&it)) {
    double *p = gkyl_array_fetch(arr_ho, gkyl_range_idx(&range, it.idx));
    for (int k = 0; k < 3; k++) {
      p[k] = k + 1;
    }
  }
  gkyl_array_copy(gkyl_sundials_gk_nvector_array(w->content), arr_ho);
  double val = 1.;
  N_VConst(-val, x);
  double sq = n * val * val, l1 = n * val;
  double wsq = range.volume * 14 * val * val;
  check(N_VDotProd(x, x), sq);
  check(N_VMaxNorm(x), val);
  check(N_VMin(x), -val);
  check(N_VL1Norm(x), l1);
  check(N_VWL2Norm(x, w), sqrt(wsq));
  check(N_VWrmsNorm(x, w), sqrt(wsq / n));

  // A second array vector occupies ghost-indexed boundary cells outside the volume range.
  struct gkyl_range boundary;
  gkyl_sub_range_init(&boundary, &parent, (int[]){0, 1}, (int[]){0, 2});
  struct sundials_gk_nvector *b_gk = gkyl_sundials_gk_nvector_new(sgk, arr, &boundary, comm);
  TEST_ASSERT(b_gk != NULL);
  N_Vector b = b_gk->nvector;
  N_VConst(-4., b);
  struct sundials_gk_nvector *parts[] = {x_gk, b_gk};
  struct sundials_gk_nvector *mv_gk = gkyl_sundials_gk_nvector_many_new(sgk, 2, parts);
  TEST_ASSERT(mv_gk != NULL);
  TEST_CHECK(mv_gk->is_manyvector);
  TEST_CHECK(!x_gk->is_manyvector && !b_gk->is_manyvector);
  N_Vector mv = mv_gk->nvector, mw = N_VClone(mv);
  N_VConst(1., mw);
  check(N_VGetLength(mv), n + 6);
  check(N_VDotProd(mv, mv), sq + 96);
  check(N_VL1Norm(mv), l1 + 24);
  check(N_VMaxNorm(mv), 4.);
  check(N_VMin(mv), -4.);
  check(N_VWrmsNorm(mv, mw), sqrt((sq + 96) / (n + 6)));
  check(N_VWL2Norm(mv, mw), sqrt(sq + 96));
  N_Vector mc = N_VClone(mv);
  N_VLinearSum(2., mv, -1., mv, mc);
  check(N_VDotProd(mc, mv), sq + 96);
  sunrealtype dots[2];
  N_Vector dot_inputs[] = {mv, mc};
  TEST_ASSERT(N_VDotProdMulti(2, mv, dot_inputs, dots) == SUN_SUCCESS);
  check(dots[0], sq + 96);
  check(dots[1], sq + 96);
  N_VDestroy(mc);
  N_VDestroy(mw);
  gkyl_sundials_gk_nvector_release(mv_gk);
  gkyl_sundials_gk_nvector_release(b_gk);

  N_VScale(2., x, y);
  gkyl_sundials_gk_nvector_release(x_gk);
  // Clones retain shared buffers after the original wrapper is destroyed.
  check(N_VL1Norm(y), 2. * l1);
  N_VDestroy(w);
  N_VDestroy(z);
  gkyl_sundials_gk_nvector_release(y->content);
  // Destroying a wrapper must not invalidate its application's array.
  gkyl_array_clear(arr, 7.);
  gkyl_array_copy(arr_ho, arr);
  check(((double *)arr_ho->data)[0], 7.);
  gkyl_array_release(arr_ho);
  gkyl_array_release(arr);
}

static void
test_sundials_gk_nvector(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_sundials_gk *sgk = gkyl_sundials_gk_new();
  TEST_ASSERT(sgk != NULL);
  check_vectors(comm, sgk, use_gpu);
  gkyl_sundials_gk_release(sgk);
  gkyl_comm_release(comm);
}

static void
test_sundials_gk_nvector_ho(void)
{
  test_sundials_gk_nvector(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_sundials_gk_nvector_dev(void)
{
  test_sundials_gk_nvector(true);
}
#endif
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_SUNDIALS
  {"test_sundials_gk_nvector_ho", test_sundials_gk_nvector_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_sundials_gk_nvector_dev", test_sundials_gk_nvector_dev},
#endif
#endif
  {NULL, NULL}
};
