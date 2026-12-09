#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_combine.h>
#include <gkyl_array_ops.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>

#include <math.h>
#include <string.h>

static struct gkyl_array *
mkarr(bool gpu, long nc, long sz)
{
  return gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, sz) : gkyl_array_new(GKYL_DOUBLE, nc, sz);
}

static void
fill_mixed(struct gkyl_array *a, unsigned long s)
{
  double *d = a->data;
  for (size_t i = 0; i < a->size * a->ncomp; ++i) {
    s = s * 6364136223846793005ul + 1442695040888963407ul;
    d[i] = ((double)(s >> 11) / 9007199254740992.0 - 0.5) * ldexp(1.0, (int)((s >> 3) % 41) - 20);
  }
}

static void
check_flat(bool gpu, int nc, int sz)
{
  struct gkyl_array *h1 = mkarr(false, nc, sz), *h2 = mkarr(false, nc, sz),
                    *h3 = mkarr(false, nc, sz), *oh = mkarr(false, nc, sz),
                    *rh = mkarr(false, nc, sz), *a1 = mkarr(gpu, nc, sz), *a2 = mkarr(gpu, nc, sz),
                    *a3 = mkarr(gpu, nc, sz), *out = mkarr(gpu, nc, sz), *ref = mkarr(gpu, nc, sz);
  fill_mixed(h1, 11);
  fill_mixed(h2, 22);
  fill_mixed(h3, 33);
  gkyl_array_copy(a1, h1);
  gkyl_array_copy(a2, h2);
  gkyl_array_copy(a3, h3);

  const double c1 = 0.75, c2 = 0.25, c3 = 0.003086419725;
  size_t nb = sizeof(double) * nc * sz;
  gkyl_array_accumulate(gkyl_array_set(ref, c1, a1), c2, a2);
  gkyl_array_copy(rh, ref);
  TEST_CHECK(gkyl_array_combine(out, c1, a1, c2, a2) == out);
  gkyl_array_copy(oh, out);
  TEST_CHECK(memcmp(oh->data, rh->data, nb) == 0);
  gkyl_array_copy(out, a1);
  gkyl_array_combine(out, c1, out, c2, a2);
  gkyl_array_copy(oh, out);
  TEST_CHECK(memcmp(oh->data, rh->data, nb) == 0);

  gkyl_array_accumulate(gkyl_array_accumulate(gkyl_array_set(ref, c1, a1), c2, a2), c3, a3);
  gkyl_array_copy(rh, ref);
  const struct gkyl_array *srcs[4] = {0, a1, a2, a3};
  for (int m = 0; m < 4; ++m) {
    if (m > 0) {
      gkyl_array_copy(out, srcs[m]);
    }
    TEST_CHECK(
      gkyl_array_combine3(
        out, c1, m == 1 ? out : a1, c2, m == 2 ? out : a2, c3, m == 3 ? out : a3
      ) == out
    );
    gkyl_array_copy(oh, out);
    if (gpu) {
      TEST_CHECK(memcmp(oh->data, rh->data, nb) == 0);
    }
    const double *o = oh->data, *r = rh->data;
    for (int i = 0; i < nc * sz; ++i) {
      TEST_CHECK(fabs(o[i] - r[i]) <= 1.6e-15 * fmax(1.0, fabs(r[i])));
    }
  }
  struct gkyl_array *all[] = {h1, h2, h3, a1, a2, a3, out, ref, oh, rh};
  for (int i = 0; i < 10; ++i) {
    gkyl_array_release(all[i]);
  }
}

static void
check_range(bool gpu, int nd, const int *lo, const int *sh, const int *gh, int nc, bool packed)
{
  int up[GKYL_MAX_DIM];
  for (int d = 0; d < nd; ++d) {
    up[d] = lo[d] + sh[d] - 1;
  }
  struct gkyl_range init, loc, ext, pk;
  gkyl_range_init(&init, nd, lo, up);
  gkyl_create_ranges(&init, gh, &ext, &loc);
  gkyl_range_init(&pk, nd, loc.lower, loc.upper);
  const struct gkyl_range *rr = packed ? &pk : &loc;

  struct gkyl_array *h1 = mkarr(false, nc, ext.volume), *h2 = mkarr(false, nc, ext.volume),
                    *h3 = mkarr(false, nc, packed ? loc.volume : ext.volume),
                    *oh = mkarr(false, nc, ext.volume), *a1 = mkarr(gpu, nc, ext.volume),
                    *a2 = mkarr(gpu, nc, ext.volume), *a3 = mkarr(gpu, nc, h3->size),
                    *out = mkarr(gpu, nc, ext.volume);
  fill_mixed(h1, 101);
  fill_mixed(h2, 202);
  fill_mixed(h3, 303);
  gkyl_array_copy(a1, h1);
  gkyl_array_copy(a2, h2);
  gkyl_array_copy(a3, h3);

  const double sent = -98765.0, c1 = 1.0 / 3.0, c2 = 2.0 / 3.0, c3 = 0.0123456;
  for (int n3 = 0; n3 < 2; ++n3) {
    gkyl_array_clear(out, sent);
    if (n3) {
      gkyl_array_copy_range(out, a2, &loc);
      TEST_CHECK(
        gkyl_array_combine3_range(out, c1, a1, c2, out, c3, a3, &loc, packed ? rr : 0) == out
      );
    } else {
      TEST_CHECK(gkyl_array_combine_range(out, c1, a1, c3, a3, &loc, packed ? rr : 0) == out);
    }
    gkyl_array_copy(oh, out);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &ext);
    while (gkyl_range_iter_next(&it)) {
      long l = gkyl_range_idx(&ext, it.idx);
      const double *o = gkyl_array_cfetch(oh, l);
      bool in = gkyl_range_contains_idx(&loc, it.idx);
      const double *p1 = gkyl_array_cfetch(h1, l), *p2 = gkyl_array_cfetch(h2, l),
                   *p3 = in ? gkyl_array_cfetch(h3, gkyl_range_idx(rr, it.idx)) : 0;
      for (int k = 0; k < nc; ++k) {
        if (!in) {
          TEST_CHECK(o[k] == sent);
        } else {
          double ex = n3 ? (c1 * p1[k] + c2 * p2[k]) + c3 * p3[k] : c1 * p1[k] + c3 * p3[k];
          double sc = fabs(c1 * p1[k]) + (n3 ? fabs(c2 * p2[k]) : 0.0) + fabs(c3 * p3[k]);
          TEST_CHECK(fabs(o[k] - ex) <= 1.6e-15 * sc);
        }
      }
    }
  }
  struct gkyl_array *all[] = {h1, h2, h3, a1, a2, a3, out, oh};
  for (int i = 0; i < 8; ++i) {
    gkyl_array_release(all[i]);
  }
}

static void
run_array_combine(bool gpu)
{
  check_flat(gpu, 3, 1000);
  check_flat(gpu, 7, 1023);
  int lo1[5] = {1, 1, 1, 1, 1}, lo_m[5] = {17, 9, 1, 1, 1};
  check_range(gpu, 4, lo1, (int[]){4, 3, 2, 2}, (int[]){1, 0, 0, 0}, 48, false);
  check_range(gpu, 4, lo1, (int[]){3, 3, 3, 3}, (int[]){1, 0, 0, 0}, 3, true);
  check_range(gpu, 5, lo_m, (int[]){3, 4, 2, 2, 2}, (int[]){1, 1, 0, 0, 0}, 112, true);
  check_range(gpu, 2, lo1, (int[]){4, 257}, (int[]){0, 1}, 1, false);
  check_range(gpu, 2, lo1, (int[]){5, 7}, (int[]){1, 1}, 4, false);
  check_range(gpu, 3, lo1, (int[]){3, 4, 2}, (int[]){1, 1, 1}, 5, true);
}

void
test_array_combine_ho()
{
  run_array_combine(false);
}
#ifdef GKYL_HAVE_CUDA
void
test_array_combine_dev()
{
  run_array_combine(true);
}
#endif

TEST_LIST = {
  {"array_combine_ho", test_array_combine_ho},
#ifdef GKYL_HAVE_CUDA
  {"array_combine_dev", test_array_combine_dev},
#endif
  {NULL, NULL}
};
