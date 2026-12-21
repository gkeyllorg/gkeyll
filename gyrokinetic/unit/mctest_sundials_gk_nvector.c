#define TEST_MPI // Initialize/finalize MPI in Acutest and run without forking.
#include <acutest.h>
#include <math.h>
#include <gkyl_sundials_gk_nvector_priv.h>

#if defined(GKYL_HAVE_SUNDIALS) && defined(GKYL_HAVE_MPI)

#include <gkyl_array_ops.h>
#include <gkyl_sundials_gk_priv.h>
#include <nvector/nvector_manyvector.h>
#include <gkyl_mpi_comm.h>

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

// Uneven volume partitions and boundary array vectors must reduce exactly once.
static void
test_sundials_gk_nvector_mpi(bool use_gpu)
{
  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  int rank, nrank;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &nrank);
  struct gkyl_sundials_gk *sgk = gkyl_sundials_gk_new();
  TEST_ASSERT(sgk != NULL);

  struct gkyl_range parent, range, boundary;
  gkyl_range_init(&parent, 2, (int[]){0, 0}, (int[]){rank + 4, 3});
  gkyl_sub_range_init(&range, &parent, (int[]){1, 1}, (int[]){rank + 2, 2});
  // Each rank contributes a nonempty boundary array vector.
  gkyl_sub_range_init(&boundary, &parent, (int[]){0, 1}, (int[]){0, 2});
  struct gkyl_array *arr = mkarr(use_gpu, 3, parent.volume);
  struct gkyl_array *arr_ho = mkarr(false, arr->ncomp, arr->size);
  gkyl_array_clear(arr, -999.);
  struct sundials_gk_nvector *volume_gk = gkyl_sundials_gk_nvector_new(sgk, arr, &range, comm);
  TEST_ASSERT(volume_gk != NULL);
  N_Vector volume = volume_gk->nvector;
  struct sundials_gk_nvector *face_gk = gkyl_sundials_gk_nvector_new(sgk, arr, &boundary, comm);
  TEST_ASSERT(face_gk != NULL);
  N_Vector face = face_gk->nvector;
  TEST_ASSERT(volume && face);
  N_Vector weights = N_VClone(volume);
  TEST_ASSERT(weights != NULL);
  N_VConst(-(rank + 1.), volume);
  N_VConst(-4., face);

  // Component-dependent weights detect incorrect weighted-square formulas.
  gkyl_array_clear(arr_ho, -999.);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &range);
  while (gkyl_range_iter_next(&it)) {
    double *data = gkyl_array_fetch(arr_ho, gkyl_range_idx(&range, it.idx));
    for (int k = 0; k < 3; k++) {
      data[k] = k + 1.;
    }
  }
  gkyl_array_copy(gkyl_sundials_gk_nvector_array(weights->content), arr_ho);

  // Construct independent expected global sums from the prescribed partitions.
  double n = 0., sq = 0., l1 = 0., wsq = 0.;
  for (int r = 0; r < nrank; r++) {
    double cells = 2. * (r + 2), val = r + 1.;
    n += 3. * cells;
    sq += 3. * cells * val * val;
    l1 += 3. * cells * val;
    wsq += 14. * cells * val * val;
  }
  check(N_VGetLength(volume), n);
  check(N_VGetLocalLength(volume), 3. * range.volume);
  check(N_VDotProd(volume, volume), sq);
  check(N_VMaxNorm(volume), nrank);
  check(N_VMin(volume), -nrank);
  check(N_VL1Norm(volume), l1);
  check(N_VWL2Norm(volume, weights), sqrt(wsq));
  check(N_VWrmsNorm(volume, weights), sqrt(wsq / n));
  check(N_VGetLength(face), 6. * nrank);
  check(N_VGetLocalLength(face), 6.);

  // The composite must count volume and boundary entries once across all ranks.
  struct sundials_gk_nvector *parts[] = {volume_gk, face_gk};
  struct sundials_gk_nvector *combined_gk = gkyl_sundials_gk_nvector_many_new(sgk, 2, parts);
  TEST_ASSERT(combined_gk != NULL);
  N_Vector combined = combined_gk->nvector;
  N_Vector ones = N_VClone(combined), copy = N_VClone(combined);
  TEST_ASSERT(ones && copy);
  N_VConst(1., ones);
  check(N_VGetLength(combined), n + 6. * nrank);
  check(N_VDotProd(combined, combined), sq + 96. * nrank);
  check(N_VL1Norm(combined), l1 + 24. * nrank);
  check(N_VMaxNorm(combined), fmax(nrank, 4.));
  check(N_VMin(combined), -fmax(nrank, 4.));
  check(N_VWrmsNorm(combined, ones), sqrt((sq + 96. * nrank) / (n + 6. * nrank)));
  check(N_VWL2Norm(combined, ones), sqrt(sq + 96. * nrank));
  N_VLinearSum(2., combined, -1., combined, copy);
  check(N_VDotProd(copy, combined), sq + 96. * nrank);
  sunrealtype dots[2];
  N_Vector dot_inputs[] = {combined, copy};
  TEST_ASSERT(N_VDotProdMulti(2, combined, dot_inputs, dots) == SUN_SUCCESS);
  check(dots[0], sq + 96. * nrank);
  check(dots[1], sq + 96. * nrank);

  // Error weights normalize over volume cell-fields, not boundary moments or rank count.
  double norm_factor = (n + 6.0 * nrank) / n; // Three p0 fields per volume cell.
  sundials_gk_error_weights(
    arr, gkyl_sundials_gk_nvector_array(N_VGetSubvector_ManyVector(ones, 0)->content), &range, 1, 2,
    norm_factor, 0.1, 0.2
  );
  N_VConst(0.0, N_VGetSubvector_ManyVector(ones, 1));
  double error_sq = 0.0;
  for (int r = 0; r < nrank; ++r) {
    double cells = 2.0 * (r + 2), rms = (r + 1.0) / 2;
    error_sq += 3 * cells * rms * rms / pow(0.2 + 0.1 * rms, 2);
  }
  check(N_VWrmsNorm(combined, ones), sqrt(error_sq / n));
  check(N_VDotProd(combined, combined), sq + 96.0 * nrank);

  N_VDestroy(copy);
  N_VDestroy(ones);
  gkyl_sundials_gk_nvector_release(combined_gk);

  N_VScale(2., volume, weights);
  gkyl_sundials_gk_nvector_release(volume_gk);
  // The output clone retains its communicator and buffers after this release.
  check(N_VL1Norm(weights), 2. * l1);
  N_VDestroy(weights);
  gkyl_sundials_gk_nvector_release(face_gk);
  gkyl_array_release(arr_ho);
  gkyl_array_release(arr);
  gkyl_sundials_gk_release(sgk);
  gkyl_comm_release(comm);
}

static void
test_sundials_gk_nvector_mpi_ho(void)
{
  test_sundials_gk_nvector_mpi(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_sundials_gk_nvector_mpi_dev(void)
{
  test_sundials_gk_nvector_mpi(true);
}
#endif
#endif

TEST_LIST = {
#if defined(GKYL_HAVE_SUNDIALS) && defined(GKYL_HAVE_MPI)
  {"test_sundials_gk_nvector_mpi_ho", test_sundials_gk_nvector_mpi_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_sundials_gk_nvector_mpi_dev", test_sundials_gk_nvector_mpi_dev},
#endif
#endif
  {NULL, NULL}
};
