#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_segmented_reduce.h>
#include <gkyl_segmented_reduce_priv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Shapes (number of segments, elements per segment) covering warp-per-segment sums (at most
// SEG_REDUCE_WARP_MAX elements, one or several segments per block, with a partly used last
// block), one- and two-pass plans, empty segments, partial tiles and a single segment.
static const long seg_reduce_test_shapes[][2] = {{1, 0},     {1, 1},      {5, 3},     {1001, 7},
                                                 {1001, 32}, {2051, 5},   {2051, 32}, {6, 33},
                                                 {1, 127},   {1, 128},    {1, 129},   {1, 100000},
                                                 {3, 1000},  {7, 40000},  {64, 32},   {64, 5000},
                                                 {300, 513}, {1000, 200}, {5000, 64}};

void
test_seg_reduce_plan_ho()
{
  const long block = SEG_REDUCE_BLOCK_SIZE;
  long nsegs[] = {1, 2, 3, 7, 64, 255, 256, 257, 1000, 1023, 1024, 1025, 100000};
  long nelems[] = {0, 1, 2, 127, 128, 129, 511, 512, 513, 4096, 32768, 1000000};
  for (int i = 0; i < sizeof(nsegs) / sizeof(nsegs[0]); ++i) {
    for (int j = 0; j < sizeof(nelems) / sizeof(nelems[0]); ++j) {
      long nseg = nsegs[i], nelem = nelems[j], ntile, tile_size;
      seg_reduce_plan(nseg, nelem, &ntile, &tile_size);
      if (ntile == 1) {
        // One pass: the single tile holds every element.
        TEST_CHECK(tile_size == nelem);
      } else {
        // Two passes: whole-block tiles, none empty, and the buffer bound holds.
        TEST_CHECK(ntile >= 2);
        TEST_CHECK(tile_size % block == 0);
        TEST_CHECK(ntile * tile_size >= nelem);
        TEST_CHECK((ntile - 1) * tile_size < nelem);
        TEST_CHECK(nseg * ntile < 2 * SEG_REDUCE_TARGET_BLOCKS);
        TEST_MSG("nseg = %ld, nelem = %ld, ntile = %ld", nseg, nelem, ntile);
      }
    }
  }
}

#ifdef GKYL_HAVE_CUDA

void seg_reduce_test_sum_cu(
  const struct gkyl_segmented_reduce *red, const double *data_dev, long nseg, long nelem, int nacc,
  double *out_dev, int *visits_dev
);

/**
 * Run the segmented sum on the device and copy the result and visit counts back.
 *
 * @param red Segmented reduction object.
 * @param data_ho Host data, nseg * nelem * nacc doubles.
 * @param nseg Number of segments.
 * @param nelem Elements per segment.
 * @param nacc Components per element.
 * @param out_ho On output, nseg * nacc sums.
 * @param visits_ho On output, nseg * nelem visit counts.
 */
static void
seg_reduce_run_dev(
  const struct gkyl_segmented_reduce *red, const double *data_ho, long nseg, long nelem, int nacc,
  double *out_ho, int *visits_ho
)
{
  long ndata = nseg * nelem * nacc, ncell = nseg * nelem, nout = nseg * nacc;
  double *data_dev = gkyl_cu_malloc((ndata > 0 ? ndata : 1) * sizeof(double));
  double *out_dev = gkyl_cu_malloc(nout * sizeof(double));
  int *visits_dev = gkyl_cu_malloc((ncell > 0 ? ncell : 1) * sizeof(int));
  if (ndata > 0) {
    gkyl_cu_memcpy(data_dev, data_ho, ndata * sizeof(double), GKYL_CU_MEMCPY_H2D);
  }
  gkyl_cu_memset(visits_dev, 0, (ncell > 0 ? ncell : 1) * sizeof(int));
  gkyl_cu_memset(out_dev, 0xff, nout * sizeof(double)); // NaN: every sum must be written.

  seg_reduce_test_sum_cu(red, data_dev, nseg, nelem, nacc, out_dev, visits_dev);

  gkyl_cu_memcpy(out_ho, out_dev, nout * sizeof(double), GKYL_CU_MEMCPY_D2H);
  if (ncell > 0) {
    gkyl_cu_memcpy(visits_ho, visits_dev, ncell * sizeof(int), GKYL_CU_MEMCPY_D2H);
  }
  gkyl_cu_free(data_dev);
  gkyl_cu_free(out_dev);
  gkyl_cu_free(visits_dev);
}

/**
 * Check one shape: exact sums of small integers in any order, every element visited
 * once, and bitwise identical sums of non-exact data over repeated runs.
 *
 * @param red Segmented reduction object.
 * @param nseg Number of segments.
 * @param nelem Elements per segment.
 * @param nacc Components per element.
 */
static void
seg_reduce_check_shape_dev(const struct gkyl_segmented_reduce *red, long nseg, long nelem, int nacc)
{
  long ndata = nseg * nelem * nacc, ncell = nseg * nelem, nout = nseg * nacc;
  double *data = gkyl_malloc((ndata > 0 ? ndata : 1) * sizeof(double));
  double *out = gkyl_malloc(nout * sizeof(double));
  double *out_rep = gkyl_malloc(nout * sizeof(double));
  double *ref = gkyl_malloc(nout * sizeof(double));
  int *visits = gkyl_malloc((ncell > 0 ? ncell : 1) * sizeof(int));

  // Integers: every partial sum is exact, so any order gives the reference.
  for (long i = 0; i < ndata; ++i) {
    data[i] = (double)((i * 7919) % 1001) - 500.0;
  }
  for (long s = 0; s < nseg; ++s) {
    for (int k = 0; k < nacc; ++k) {
      double sum = 0.0;
      for (long e = 0; e < nelem; ++e) {
        sum += data[(s * nelem + e) * nacc + k];
      }
      ref[s * nacc + k] = sum;
    }
  }
  seg_reduce_run_dev(red, data, nseg, nelem, nacc, out, visits);
  long nwrong = 0, nvisit_wrong = 0;
  for (long i = 0; i < nout; ++i) {
    nwrong += out[i] != ref[i];
  }
  for (long i = 0; i < ncell; ++i) {
    nvisit_wrong += visits[i] != 1;
  }
  TEST_CHECK(nwrong == 0);
  TEST_MSG("nseg = %ld, nelem = %ld, nacc = %d: %ld wrong sums", nseg, nelem, nacc, nwrong);
  TEST_CHECK(nvisit_wrong == 0);
  TEST_MSG("nseg = %ld, nelem = %ld: %ld elements not visited once", nseg, nelem, nvisit_wrong);

  // Non-exact data: close to the reference and bitwise reproducible.
  for (long i = 0; i < ndata; ++i) {
    data[i] = sin(0.37 * i) * exp(1e-6 * i) + 1e-3 * cos(1.7e3 * i);
  }
  seg_reduce_run_dev(red, data, nseg, nelem, nacc, out, visits);
  for (int rep = 0; rep < 3; ++rep) {
    seg_reduce_run_dev(red, data, nseg, nelem, nacc, out_rep, visits);
    TEST_CHECK(memcmp(out, out_rep, nout * sizeof(double)) == 0);
    TEST_MSG("nseg = %ld, nelem = %ld, nacc = %d: run %d differs", nseg, nelem, nacc, rep + 1);
  }
  double max_err = 0.0;
  for (long s = 0; s < nseg; ++s) {
    for (int k = 0; k < nacc; ++k) {
      // Extended-precision reference, so the bound measures the device sum.
      long double sum = 0.0L, sum_abs = 0.0L;
      for (long e = 0; e < nelem; ++e) {
        long double v = data[(s * nelem + e) * nacc + k];
        sum += v;
        sum_abs += fabsl(v);
      }
      double err = (double)(fabsl(out[s * nacc + k] - sum) / (sum_abs > 0.0L ? sum_abs : 1.0L));
      max_err = err > max_err ? err : max_err;
    }
  }
  TEST_CHECK(max_err < 1e-14);
  TEST_MSG("nseg = %ld, nelem = %ld, nacc = %d: relative error %g", nseg, nelem, nacc, max_err);

  gkyl_free(data);
  gkyl_free(out);
  gkyl_free(out_rep);
  gkyl_free(ref);
  gkyl_free(visits);
}

void
test_seg_reduce_sum_dev()
{
  int naccs[] = {1, 3, 17};
  struct gkyl_segmented_reduce *red = gkyl_segmented_reduce_new(17);
  for (int i = 0; i < sizeof(seg_reduce_test_shapes) / sizeof(seg_reduce_test_shapes[0]); ++i) {
    for (int j = 0; j < sizeof(naccs) / sizeof(naccs[0]); ++j) {
      seg_reduce_check_shape_dev(
        red, seg_reduce_test_shapes[i][0], seg_reduce_test_shapes[i][1], naccs[j]
      );
    }
  }
  gkyl_segmented_reduce_release(red);
}

void
test_seg_reduce_capacity_dev()
{
  // The buffer size does not enter the plan: a larger buffer gives the same bits.
  long nseg = 7, nelem = 40000;
  int nacc = 3;
  long ndata = nseg * nelem * nacc;
  double *data = gkyl_malloc(ndata * sizeof(double));
  for (long i = 0; i < ndata; ++i) {
    data[i] = sin(0.37 * i) + 1e-3 * cos(1.7e3 * i);
  }
  double out_small[21], out_large[21];
  int *visits = gkyl_malloc(nseg * nelem * sizeof(int));
  struct gkyl_segmented_reduce *red_small = gkyl_segmented_reduce_new(nacc);
  struct gkyl_segmented_reduce *red_large = gkyl_segmented_reduce_new(32);
  seg_reduce_run_dev(red_small, data, nseg, nelem, nacc, out_small, visits);
  seg_reduce_run_dev(red_large, data, nseg, nelem, nacc, out_large, visits);
  TEST_CHECK(memcmp(out_small, out_large, sizeof(out_small)) == 0);
  gkyl_segmented_reduce_release(red_small);
  gkyl_segmented_reduce_release(red_large);
  gkyl_free(data);
  gkyl_free(visits);
}

#endif

TEST_LIST = {
  {"seg_reduce_plan_ho", test_seg_reduce_plan_ho},
#ifdef GKYL_HAVE_CUDA
  {"seg_reduce_sum_dev", test_seg_reduce_sum_dev},
  {"seg_reduce_capacity_dev", test_seg_reduce_capacity_dev},
#endif
  {NULL, NULL}
};
