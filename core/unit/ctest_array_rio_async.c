#include <acutest.h>

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_async.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

static void
fill_arr(struct gkyl_array *arr, const struct gkyl_range *rng, double base)
{
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    double *d = gkyl_array_fetch(arr, gkyl_range_idx(rng, it.idx));
    for (size_t k = 0; k < arr->ncomp; ++k) {
      d[k] = base + 100.0 * it.idx[0] + (rng->ndim > 1 ? 10.0 * it.idx[1] : 0.0) +
             (rng->ndim > 2 ? it.idx[2] : 0.0) + k;
    }
  }
}

static void
check_same_file(const char *fa, const char *fb)
{
  struct stat sa, sb;
  TEST_ASSERT(0 == stat(fa, &sa) && 0 == stat(fb, &sb));
  TEST_CHECK((sa.st_mode & 0777) == (sb.st_mode & 0777) && sa.st_size == sb.st_size);
  size_t n = (size_t)sa.st_size;
  char *ba = malloc(n > 0 ? n : 1), *bb = malloc(n > 0 ? n : 1);
  FILE *fpa = fopen(fa, "rb"), *fpb = fopen(fb, "rb");
  TEST_ASSERT(ba && bb && fpa && fpb);
  if (n > 0) {
    TEST_ASSERT(1 == fread(ba, n, 1, fpa) && 1 == fread(bb, n, 1, fpb));
    TEST_CHECK(0 == memcmp(ba, bb, n));
  }
  fclose(fpa);
  fclose(fpb);
  free(ba);
  free(bb);
}

static void
run_rio_async_identity(bool gpu)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){6, 5, 4});
  struct gkyl_range ext, sub, slice;
  gkyl_range_init_from_shape1(&ext, 3, (int[]){6, 5, 4});
  gkyl_sub_range_init(&sub, &ext, (int[]){2, 2, 2}, (int[]){5, 4, 3});
  gkyl_range_deflate(&slice, &ext, (int[]){0, 1, 1}, (int[]){0, 2, 2});

  struct gkyl_array *src_h = gkyl_array_new(GKYL_DOUBLE, 3, ext.volume),
                    *other_h = gkyl_array_new(GKYL_DOUBLE, 3, ext.volume);
  fill_arr(src_h, &ext, 7.0);
  fill_arr(other_h, &ext, 99.0);
  struct gkyl_array *src = gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, ext.volume) :
                                 gkyl_array_acquire(src_h);
  gkyl_array_copy(src, src_h);

  char meta_bytes[] = "rio-async-metadata";
  struct gkyl_msgpack_data meta = {.meta_sz = sizeof(meta_bytes), .meta = meta_bytes};
  const struct gkyl_range *rngs[3] = {&ext, &sub, &slice};
  const struct gkyl_msgpack_data *metas[3] = {&meta, 0, &meta};

  struct gkyl_array_rio_async *w = gkyl_array_rio_async_new(2);
  TEST_ASSERT(w != NULL);
  char fs[3][96], fa[3][96];
  for (int i = 0; i < 3; ++i) {
    snprintf(fs[i], sizeof(fs[i]), "ctest_rio_async_%s_%d_sync.gkyl", gpu ? "dev" : "ho", i);
    snprintf(fa[i], sizeof(fa[i]), "ctest_rio_async_%s_%d_async.gkyl", gpu ? "dev" : "ho", i);
    TEST_CHECK(
      GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, rngs[i], metas[i], src_h, fs[i])
    );
    TEST_CHECK(
      GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(w, &grid, rngs[i], metas[i], src, fa[i])
    );
  }
  gkyl_array_copy(src, other_h);
  TEST_CHECK(gkyl_array_rio_async_in_flight(w) <= 2);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(w));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(w));

  for (int i = 0; i < 3; ++i) {
    check_same_file(fs[i], fa[i]);
    remove(fs[i]);
    remove(fa[i]);
  }
  gkyl_array_release(src);
  gkyl_array_release(other_h);
  gkyl_array_release(src_h);
}

static void
test_array_rio_async_ho(void)
{
  run_rio_async_identity(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_array_rio_async_dev(void)
{
  run_rio_async_identity(true);
}
#endif

static void
test_array_rio_async_errors_ho(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){8});
  struct gkyl_range rng;
  gkyl_range_init_from_shape1(&rng, 1, (int[]){8});
  struct gkyl_array *src = gkyl_array_new(GKYL_DOUBLE, 2, rng.volume);
  fill_arr(src, &rng, 5.0);

  struct gkyl_array_rio_async *w = gkyl_array_rio_async_new(0);
  TEST_ASSERT(w != NULL);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(w));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(w));

  w = gkyl_array_rio_async_new(1);
  TEST_ASSERT(w != NULL);
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS ==
    gkyl_array_rio_async_write(w, &grid, &rng, 0, src, "ctest_rio_async_missing_dir/out.gkyl")
  );
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_flush(w));
  const char *after = "ctest_rio_async_after_err.gkyl";
  remove(after);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_write(w, &grid, &rng, 0, src, after));
  TEST_CHECK(0 != access(after, F_OK));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_release(w));

  char tmpdir[] = "ctest_rio_async_err_XXXXXX", target[128];
  TEST_ASSERT(mkdtemp(tmpdir) != NULL);
  snprintf(target, sizeof(target), "%s/target.gkyl", tmpdir);
  TEST_ASSERT(0 == mkdir(target, 0700));
  w = gkyl_array_rio_async_new(1);
  TEST_ASSERT(w != NULL);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(w, &grid, &rng, 0, src, target));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_release(w));
  DIR *d = opendir(tmpdir);
  TEST_ASSERT(d != NULL);
  int leftover = 0;
  for (struct dirent *e = readdir(d); e; e = readdir(d)) {
    leftover += (0 == strncmp(e->d_name, ".gkyltmp.", 9));
  }
  closedir(d);
  TEST_CHECK(leftover == 0 && 0 == rmdir(target) && 0 == rmdir(tmpdir));
  gkyl_array_release(src);
}

TEST_LIST = {
  {"array_rio_async_ho", test_array_rio_async_ho},
  {"array_rio_async_errors_ho", test_array_rio_async_errors_ho},
#ifdef GKYL_HAVE_CUDA
  {"array_rio_async_dev", test_array_rio_async_dev},
#endif
  {NULL, NULL}
};
