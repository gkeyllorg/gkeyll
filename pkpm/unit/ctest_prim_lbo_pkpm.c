// Test construction of PKPM primitive-moment (LBO) objects.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_pkpm.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static void
mk_conf_range(int cdim, struct gkyl_range *local, struct gkyl_range *local_ext)
{
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = -1.0;
    upper[d] = 1.0;
    cells[d] = 4;
    ghost[d] = 1;
  }
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&grid, ghost, local_ext, local);
}

void
test_prim_lbo_pkpm_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range local, local_ext;
  mk_conf_range(1, &local, &local_ext);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_pkpm_new(&cbasis, &pbasis, &local, false);

  TEST_CHECK(prim->cdim == 1);
  TEST_CHECK(prim->pdim == 2);
  TEST_CHECK(prim->poly_order == 1);
  TEST_CHECK(prim->num_config == cbasis.num_basis);
  TEST_CHECK(prim->num_phase == pbasis.num_basis);
  TEST_CHECK(prim->udim == 1); // pkpm has 1D momentum (parallel)
  TEST_CHECK(prim->self_prim != NULL);

  gkyl_prim_lbo_type_release(prim);
}

void
test_prim_lbo_pkpm_1x1v_p2()
{
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range local, local_ext;
  mk_conf_range(1, &local, &local_ext);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_pkpm_new(&cbasis, &pbasis, &local, false);
  TEST_CHECK(prim->poly_order == 2);
  TEST_CHECK(prim->udim == 1);
  TEST_CHECK(prim->self_prim != NULL);
  gkyl_prim_lbo_type_release(prim);
}

void
test_prim_lbo_pkpm_2x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 3, poly_order);

  struct gkyl_range local, local_ext;
  mk_conf_range(2, &local, &local_ext);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_pkpm_new(&cbasis, &pbasis, &local, false);
  TEST_CHECK(prim->cdim == 2);
  TEST_CHECK(prim->pdim == 3);
  TEST_CHECK(prim->udim == 1);
  gkyl_prim_lbo_type_release(prim);
}

#ifdef GKYL_HAVE_CUDA
extern bool gkyl_prim_lbo_pkpm_is_fast_cu(const struct gkyl_prim_lbo_calc *calc);

void
test_prim_lbo_pkpm_fast_dev()
{
  for (int cdim = 1; cdim <= 2; ++cdim) {
    double lo[] = {-1.0, -1.0, -4.0}, hi[] = {1.0, 1.0, 4.0};
    int cells[] = {4, 3, 4}, cgh[] = {1, 1};
    lo[cdim] = -4.0;
    hi[cdim] = 4.0;
    cells[cdim] = 4;
    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
    gkyl_rect_grid_init(&pgrid, cdim + 1, lo, hi, cells);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
    struct gkyl_range loc, ext;
    gkyl_create_grid_ranges(&cgrid, cgh, &ext, &loc);
    int nb = cbasis.num_basis, sz[4] = {4 * nb, 2 * nb, nb, 2 * nb};
    struct gkyl_prim_lbo_calc *ch =
      gkyl_prim_lbo_pkpm_calc_new(&pgrid, &cbasis, &pbasis, &loc, false);
    struct gkyl_prim_lbo_calc *cd =
      gkyl_prim_lbo_pkpm_calc_new(&pgrid, &cbasis, &pbasis, &loc, true);
    TEST_CHECK(gkyl_prim_lbo_pkpm_is_fast_cu(cd));
    struct gkyl_array *h[4], *d[4], *oc = gkyl_array_new(GKYL_DOUBLE, 2 * nb, ext.volume);
    for (int f = 0; f < 4; ++f) {
      h[f] = gkyl_array_new(GKYL_DOUBLE, sz[f], ext.volume);
      d[f] = gkyl_array_cu_dev_new(GKYL_DOUBLE, sz[f], ext.volume);
      for (long i = 0; i < ext.volume; ++i) {
        double *p = gkyl_array_fetch(h[f], i);
        for (int k = 0; k < sz[f]; ++k) {
          p[k] = (f == 0 && k % nb == 0) ? 3.0 : (f == 2 && k == 0 ? 1.2 : 0.02);
          p[k] += 0.01 * (double)((i + k + f) % 7);
        }
      }
      gkyl_array_copy(d[f], h[f]);
    }
    gkyl_prim_lbo_calc_advance(ch, &loc, h[0], h[1], h[2], h[3]);
    gkyl_prim_lbo_calc_advance(cd, &loc, d[0], d[1], d[2], d[3]);
    gkyl_array_copy(oc, d[3]);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &loc);
    while (gkyl_range_iter_next(&it)) {
      long l = gkyl_range_idx(&loc, it.idx);
      const double *w = gkyl_array_cfetch(h[3], l), *g = gkyl_array_cfetch(oc, l);
      for (int k = 0; k < 2 * nb; ++k) {
        TEST_CHECK(gkyl_compare(g[k], w[k], 1e-11));
      }
    }
    gkyl_array_release(oc);
    for (int f = 0; f < 4; ++f) {
      gkyl_array_release(d[f]);
      gkyl_array_release(h[f]);
    }
    gkyl_prim_lbo_calc_release(cd);
    gkyl_prim_lbo_calc_release(ch);
  }
}
#endif

TEST_LIST = {
  {"prim_lbo_pkpm_1x1v_p1", test_prim_lbo_pkpm_1x1v_p1},
  {"prim_lbo_pkpm_1x1v_p2", test_prim_lbo_pkpm_1x1v_p2},
  {"prim_lbo_pkpm_2x1v_p1", test_prim_lbo_pkpm_2x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"prim_lbo_pkpm_fast_dev", test_prim_lbo_pkpm_fast_dev},
#endif
  {NULL, NULL}
};
