// Test construction of PKPM LBO boundary-correction moment objects.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_bcorr_lbo_pkpm.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

void
test_bcorr_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  double vBoundary[] = {-6.0, 6.0};
  struct gkyl_mom_type *m = gkyl_mom_bcorr_lbo_pkpm_new(&cbasis, &pbasis, vBoundary, 1.0, false);

  TEST_CHECK(m->cdim == 1);
  TEST_CHECK(m->pdim == 2);
  TEST_CHECK(m->poly_order == 1);
  TEST_CHECK(m->num_config == cbasis.num_basis);
  TEST_CHECK(m->num_phase == pbasis.num_basis);
  // pkpm in local rest frame: only energy correction => 2 components.
  TEST_CHECK(m->num_mom == 2);
  TEST_CHECK(m->kernel != NULL);

  gkyl_mom_type_release(m);
}

void
test_bcorr_1x1v_p2()
{
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  double vBoundary[] = {-8.0, 8.0};
  struct gkyl_mom_type *m = gkyl_mom_bcorr_lbo_pkpm_new(&cbasis, &pbasis, vBoundary, 2.0, false);
  TEST_CHECK(m->poly_order == 2);
  TEST_CHECK(m->num_mom == 2);
  TEST_CHECK(m->kernel != NULL);
  gkyl_mom_type_release(m);
}

void
test_bcorr_2x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 3, poly_order);

  double vBoundary[] = {-6.0, 6.0};
  struct gkyl_mom_type *m = gkyl_mom_bcorr_lbo_pkpm_new(&cbasis, &pbasis, vBoundary, 1.0, false);
  TEST_CHECK(m->cdim == 2);
  TEST_CHECK(m->pdim == 3);
  TEST_CHECK(m->num_mom == 2);
  gkyl_mom_type_release(m);
}

#ifdef GKYL_HAVE_CUDA
void
test_bcorr_pkpm_fast_dev()
{
  const int cfgs[4][2] = {{1, 1}, {1, 2}, {2, 1}, {3, 1}};
  for (int c = 0; c < 4; ++c) {
    int cdim = cfgs[c][0], order = cfgs[c][1];
    double lo[] = {-1.0, -1.0, -1.0, -4.0}, hi[] = {1.0, 1.0, 1.0, 4.0}, vb[] = {-4.0, 4.0};
    int cells[] = {3, 2, 2, 4}, cgh[] = {1, 1, 1}, pgh[] = {1, 1, 1, 0};
    lo[cdim] = -4.0;
    hi[cdim] = 4.0;
    cells[cdim] = 4;
    pgh[cdim] = 0;
    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
    gkyl_rect_grid_init(&pgrid, cdim + 1, lo, hi, cells);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, order);
    if (order == 1) {
      gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
    } else {
      gkyl_cart_modal_serendip(&pbasis, cdim + 1, order);
    }
    struct gkyl_range cloc, cext, ploc, pext;
    gkyl_create_grid_ranges(&cgrid, cgh, &cext, &cloc);
    gkyl_create_grid_ranges(&pgrid, pgh, &pext, &ploc);

    // Compare fast GPU path against stock GPU path on all 2*nbc components
    // (the upstream CPU path accumulates both edges directly into out without a
    // per-edge buffer, altering the second moment block in mom_bcorr_lbo_pkpm).
    struct gkyl_mom_type *mt_ref = gkyl_mom_bcorr_lbo_pkpm_new(&cbasis, &pbasis, vb, 1.3, true);
    struct gkyl_mom_calc_bcorr *bg = gkyl_mom_calc_bcorr_new(&pgrid, mt_ref, true);
    gkyl_mom_type_release(mt_ref);
    struct gkyl_mom_calc_bcorr *bh =
      gkyl_mom_calc_bcorr_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, vb, 1.3, false);
    struct gkyl_mom_calc_bcorr *bd =
      gkyl_mom_calc_bcorr_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, vb, 1.3, true);
    int nc[2] = {2 * pbasis.num_basis, 2 * cbasis.num_basis};
    long vol[2] = {pext.volume, cext.volume};
    struct gkyl_array *h[2], *d[2], *d_ref = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc[1], vol[1]);
    struct gkyl_array *oc = gkyl_array_new(GKYL_DOUBLE, nc[1], vol[1]);
    struct gkyl_array *or_ = gkyl_array_new(GKYL_DOUBLE, nc[1], vol[1]);
    for (int j = 0; j < 2; ++j) {
      h[j] = gkyl_array_new(GKYL_DOUBLE, nc[j], vol[j]);
      d[j] = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc[j], vol[j]);
    }
    for (long i = 0; i < vol[0]; ++i) {
      double *f = gkyl_array_fetch(h[0], i);
      for (int k = 0; k < nc[0]; ++k) {
        f[k] = 0.2 + 0.019 * (double)((i * 3 + k) % 17);
      }
    }
    gkyl_array_copy(d[0], h[0]);
    gkyl_mom_calc_bcorr_advance(bh, &ploc, &cloc, h[0], h[1]);
    gkyl_mom_calc_bcorr_advance(bg, &ploc, &cloc, d[0], d_ref);
    gkyl_mom_calc_bcorr_advance(bd, &ploc, &cloc, d[0], d[1]);
    gkyl_array_copy(oc, d[1]);
    gkyl_array_copy(or_, d_ref);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &cloc);
    while (gkyl_range_iter_next(&it)) {
      long l = gkyl_range_idx(&cloc, it.idx);
      const double *wh = gkyl_array_cfetch(h[1], l), *wr = gkyl_array_cfetch(or_, l);
      const double *g = gkyl_array_cfetch(oc, l);
      for (int k = 0; k < nc[1]; ++k) {
        TEST_CHECK(gkyl_compare(g[k], wr[k], 1e-12));
        if (k < cbasis.num_basis) {
          TEST_CHECK(gkyl_compare(g[k], wh[k], 1e-11));
        }
      }
    }
    gkyl_array_release(or_);
    gkyl_array_release(oc);
    gkyl_array_release(d_ref);
    for (int j = 0; j < 2; ++j) {
      gkyl_array_release(d[j]);
      gkyl_array_release(h[j]);
    }
    gkyl_mom_calc_bcorr_release(bd);
    gkyl_mom_calc_bcorr_release(bh);
    gkyl_mom_calc_bcorr_release(bg);
  }
}
#endif

TEST_LIST = {
  {"bcorr_1x1v_p1", test_bcorr_1x1v_p1},
  {"bcorr_1x1v_p2", test_bcorr_1x1v_p2},
  {"bcorr_2x1v_p1", test_bcorr_2x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"bcorr_pkpm_fast_dev", test_bcorr_pkpm_fast_dev},
#endif
  {NULL, NULL}
};
