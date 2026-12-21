#include <acutest.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <gkyl_array_ops.h>
#include <gkyl_null_comm.h>
#include <gkyl_sundials_gk_priv.h>
#include <gkyl_sundials_gk_nvector_priv.h>

static struct gkyl_array *
mkarr(bool use_gpu, int ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// Verify modal grouping, reference-cell normalization, ghost exclusion and moment exclusion.
static void
check_weights(bool use_gpu)
{
  // Use a 2x2 interior surrounded by one layer of ghost cells.
  struct gkyl_range parent, range;
  gkyl_range_init(&parent, 2, (int[]){0, 0}, (int[]){3, 3});
  gkyl_sub_range_init(&range, &parent, (int[]){1, 1}, (int[]){2, 2});

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_sundials_gk *sungk = gkyl_sundials_gk_new();

  // Two physical fields, each with four modal coefficients per cell.
  struct gkyl_array *fin = mkarr(use_gpu, 8, parent.volume);
  struct gkyl_array *err = mkarr(use_gpu, fin->ncomp, fin->size);
  struct gkyl_array *weight = mkarr(use_gpu, fin->ncomp, fin->size);
  struct gkyl_array *fin_ho = mkarr(false, fin->ncomp, fin->size);
  struct gkyl_array *err_ho = mkarr(false, err->ncomp, err->size);
  struct gkyl_array *weight_ho = mkarr(false, weight->ncomp, weight->size);

  // Large ghost values expose accidental inclusion in the interior norm.
  gkyl_array_clear(fin_ho, 1e30);
  gkyl_array_clear(err_ho, 1e30);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &range);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&range, it.idx);
    double *f = gkyl_array_fetch(fin_ho, loc), *e = gkyl_array_fetch(err_ho, loc);
    const double fcell[] = {2, 0, 0, 0, 0, 4, 0, 0};
    const double ecell[] = {1, 2, 3, 4, 2, 0, 0, 0};
    for (int k = 0; k < fin->ncomp; ++k) {
      f[k] = fcell[k];
      e[k] = ecell[k];
    }
  }
  gkyl_array_copy(fin, fin_ho);
  gkyl_array_copy(err, err_ho);

  struct sundials_gk_nvector *e = gkyl_sundials_gk_nvector_new(sungk, err, &range, comm);
  struct sundials_gk_nvector *w = gkyl_sundials_gk_nvector_new(sungk, weight, &range, comm);

  // Adding arbitrarily large moment errors must not change the error norm.
  for (int moments = 0; moments < 2; ++moments) {
    struct gkyl_array *mom = mkarr(use_gpu, 3, parent.volume);
    struct gkyl_array *mom_weight = mkarr(use_gpu, mom->ncomp, mom->size);
    gkyl_array_clear(mom, 1e50);
    gkyl_array_clear(mom_weight, 0.0);

    // Compare composite vectors with and without the zero-weighted moments.
    struct sundials_gk_nvector *me = gkyl_sundials_gk_nvector_new(sungk, mom, &range, comm);
    struct sundials_gk_nvector *mw = gkyl_sundials_gk_nvector_new(sungk, mom_weight, &range, comm);
    struct sundials_gk_nvector *ev = gkyl_sundials_gk_nvector_many_new(
      sungk, 1 + moments, (struct sundials_gk_nvector *[]){e, me}
    );
    struct sundials_gk_nvector *wv = gkyl_sundials_gk_nvector_many_new(
      sungk, 1 + moments, (struct sundials_gk_nvector *[]){w, mw}
    );

    // Normalize by cell-field count instead of the composite vector length.
    double factor = (double)N_VGetLength(ev->nvector) / (2 * range.volume);
    gkyl_array_clear(weight, -99.0);
    sundials_gk_error_weights(fin, weight, &range, 4, 2, factor, 0.1, 0.2);

    // Field RMS values are 1 and 2; mean-square errors are 7.5 and 1.
    double actual = N_VWrmsNorm(ev->nvector, wv->nvector);
    double expected = sqrt((7.5 / (0.3 * 0.3) + 1.0 / (0.4 * 0.4)) / 2);
    TEST_CHECK(fabs(actual - expected) < 1e-12);

    // Ordinary dot products still include the moments.
    TEST_CHECK(N_VDotProd(ev->nvector, ev->nvector) > (moments ? 1e90 : 0.0));

    // Weight construction leaves ghost cells untouched.
    gkyl_array_copy(weight_ho, weight);
    TEST_CHECK(*(double *)gkyl_array_fetch(weight_ho, 0) == -99.0);

    // Release composites before their borrowed component vectors.
    gkyl_sundials_gk_nvector_release(wv);
    gkyl_sundials_gk_nvector_release(ev);
    gkyl_sundials_gk_nvector_release(mw);
    gkyl_sundials_gk_nvector_release(me);
    gkyl_array_release(mom_weight);
    gkyl_array_release(mom);
  }

  gkyl_sundials_gk_nvector_release(w);
  gkyl_sundials_gk_nvector_release(e);
  gkyl_array_release(fin);
  gkyl_array_release(err);
  gkyl_array_release(weight);
  gkyl_array_release(fin_ho);
  gkyl_array_release(err_ho);
  gkyl_array_release(weight_ho);
  gkyl_sundials_gk_release(sungk);
  gkyl_comm_release(comm);
}

static void
test_sundials_gk_error_ho(void)
{
  check_weights(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_sundials_gk_error_dev(void)
{
  check_weights(true);
}
#endif
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_SUNDIALS
  {"sundials_gk_error_ho", test_sundials_gk_error_ho},
#ifdef GKYL_HAVE_CUDA
  {"sundials_gk_error_dev", test_sundials_gk_error_dev},
#endif
#endif
  {NULL, NULL}
};
