// Test construction of the PKPM LBO drag and diffusion DG equation objects.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_lbo_pkpm_diff.h>
#include <gkyl_dg_lbo_pkpm_drag.h>
#include <gkyl_dg_updater_collisions_priv.h>
#include <gkyl_dg_updater_lbo_pkpm.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static void
mk_setup(
  int cdim, struct gkyl_range *conf, struct gkyl_range *conf_ext, struct gkyl_rect_grid *pgrid
)
{
  int pdim = cdim + 1;
  double clower[GKYL_MAX_DIM], cupper[GKYL_MAX_DIM];
  int ccells[GKYL_MAX_DIM], cghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    clower[d] = -1.0;
    cupper[d] = 1.0;
    ccells[d] = 4;
    cghost[d] = 1;
  }
  struct gkyl_rect_grid cgrid;
  gkyl_rect_grid_init(&cgrid, cdim, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cghost, conf_ext, conf);

  double plower[GKYL_MAX_DIM], pupper[GKYL_MAX_DIM];
  int pcells[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    plower[d] = -1.0;
    pupper[d] = 1.0;
    pcells[d] = 4;
  }
  plower[cdim] = -6.0;
  pupper[cdim] = 6.0;
  pcells[cdim] = 8;
  gkyl_rect_grid_init(pgrid, pdim, plower, pupper, pcells);
}

void
test_lbo_pkpm_drag_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range conf, conf_ext;
  struct gkyl_rect_grid pgrid;
  mk_setup(1, &conf, &conf_ext, &pgrid);

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_pkpm_drag_new(&cbasis, &pbasis, &conf, &pgrid, false);

  TEST_CHECK(eqn->num_equations == 2);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);
  TEST_CHECK(eqn->boundary_surf_term != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_lbo_pkpm_diff_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range conf, conf_ext;
  struct gkyl_rect_grid pgrid;
  mk_setup(1, &conf, &conf_ext, &pgrid);

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_pkpm_diff_new(&cbasis, &pbasis, &conf, &pgrid, false);

  TEST_CHECK(eqn->num_equations == 2);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_lbo_pkpm_drag_1x1v_p2()
{
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range conf, conf_ext;
  struct gkyl_rect_grid pgrid;
  mk_setup(1, &conf, &conf_ext, &pgrid);

  struct gkyl_dg_eqn *drag = gkyl_dg_lbo_pkpm_drag_new(&cbasis, &pbasis, &conf, &pgrid, false);
  struct gkyl_dg_eqn *diff = gkyl_dg_lbo_pkpm_diff_new(&cbasis, &pbasis, &conf, &pgrid, false);
  TEST_CHECK(drag->num_equations == 2);
  TEST_CHECK(diff->num_equations == 2);
  gkyl_dg_eqn_release(drag);
  gkyl_dg_eqn_release(diff);
}

void
test_lbo_pkpm_2x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 3, poly_order);

  struct gkyl_range conf, conf_ext;
  struct gkyl_rect_grid pgrid;
  mk_setup(2, &conf, &conf_ext, &pgrid);

  struct gkyl_dg_eqn *drag = gkyl_dg_lbo_pkpm_drag_new(&cbasis, &pbasis, &conf, &pgrid, false);
  struct gkyl_dg_eqn *diff = gkyl_dg_lbo_pkpm_diff_new(&cbasis, &pbasis, &conf, &pgrid, false);
  TEST_CHECK(drag->num_equations == 2);
  TEST_CHECK(diff->num_equations == 2);
  TEST_CHECK(drag->surf_term != NULL);
  TEST_CHECK(diff->surf_term != NULL);
  gkyl_dg_eqn_release(drag);
  gkyl_dg_eqn_release(diff);
}

#ifdef GKYL_HAVE_CUDA
void
test_lbo_pkpm_hyper_fast_dev()
{
  const int cfgs[4][2] = {{1, 4}, {1, 1}, {2, 4}, {3, 4}}; // cdim, nv (nv=1 checks both-ZF)
  for (int c = 0; c < 4; ++c) {
    int cdim = cfgs[c][0], nv = cfgs[c][1];
    double lo[] = {-1.0, -1.0, -1.0, -4.0}, hi[] = {1.0, 1.0, 1.0, 4.0};
    int cells[] = {3, 2, 2, nv}, cgh[] = {1, 1, 1}, pgh[] = {1, 1, 1, 0};
    lo[cdim] = -4.0;
    hi[cdim] = 4.0;
    cells[cdim] = nv;
    pgh[cdim] = 0;
    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
    gkyl_rect_grid_init(&pgrid, cdim + 1, lo, hi, cells);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
    struct gkyl_range cloc, cext, ploc, pext;
    gkyl_create_grid_ranges(&cgrid, cgh, &cext, &cloc);
    gkyl_create_grid_ranges(&pgrid, pgh, &pext, &ploc);

    int nbc = cbasis.num_basis, nbp = pbasis.num_basis;
    int sz[5] = {nbc, 2 * nbc, 2 * nbp, 2 * nbp, 1}; // 0:nu 1:pm 2:f 3:rhs 4:cfl
    struct gkyl_array *h[5], *d[5];
    for (int f = 0; f < 5; ++f) {
      long vol = f < 2 ? cext.volume : pext.volume;
      h[f] = gkyl_array_new(GKYL_DOUBLE, sz[f], vol);
      d[f] = gkyl_array_cu_dev_new(GKYL_DOUBLE, sz[f], vol);
      for (long i = 0; i < vol; ++i) {
        double *p = gkyl_array_fetch(h[f], i);
        for (int k = 0; k < sz[f]; ++k) {
          p[k] = f >= 3 ? 0.0 :
                          ((k % nbc == 0 ? 1.5 : 0.1) + 0.015 * (double)((i * 3 + k + f) % 13));
        }
      }
      gkyl_array_copy(d[f], h[f]);
    }
    struct gkyl_dg_lbo_pkpm_drag_auxfields drh = {h[0], h[1]}, drd = {d[0], d[1]};
    struct gkyl_dg_lbo_pkpm_diff_auxfields dfh = {h[0], h[1]}, dfd = {d[0], d[1]};
    struct gkyl_dg_updater_collisions *uph =
      gkyl_dg_updater_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, &cloc, &drh, &dfh, false);
    struct gkyl_dg_updater_collisions *upd =
      gkyl_dg_updater_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, &cloc, &drd, &dfd, true);
    TEST_CHECK(upd->drag->advance_fast_cu != NULL);
    TEST_CHECK((upd->diff->advance_fast_cu != NULL) == (cdim <= 2));
    gkyl_dg_updater_lbo_pkpm_advance(uph, &ploc, h[2], h[4], h[3]);
    gkyl_dg_updater_lbo_pkpm_advance(upd, &ploc, d[2], d[4], d[3]);
    for (int f = 3; f <= 4; ++f) {
      struct gkyl_array *got = gkyl_array_new(GKYL_DOUBLE, sz[f], pext.volume);
      gkyl_array_copy(got, d[f]);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &ploc);
      while (gkyl_range_iter_next(&it)) {
        long l = gkyl_range_idx(&ploc, it.idx);
        const double *w = gkyl_array_cfetch(h[f], l), *g = gkyl_array_cfetch(got, l);
        for (int k = 0; k < sz[f]; ++k) {
          TEST_CHECK(gkyl_compare(g[k], w[k], 1e-11));
        }
      }
      gkyl_array_release(got);
    }
    gkyl_dg_updater_lbo_pkpm_release(upd);
    gkyl_dg_updater_lbo_pkpm_release(uph);
    for (int f = 0; f < 5; ++f) {
      gkyl_array_release(d[f]);
      gkyl_array_release(h[f]);
    }
  }
}
#endif

TEST_LIST = {
  {"lbo_pkpm_drag_1x1v_p1", test_lbo_pkpm_drag_1x1v_p1},
  {"lbo_pkpm_diff_1x1v_p1", test_lbo_pkpm_diff_1x1v_p1},
  {"lbo_pkpm_drag_1x1v_p2", test_lbo_pkpm_drag_1x1v_p2},
  {"lbo_pkpm_2x1v_p1", test_lbo_pkpm_2x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"lbo_pkpm_hyper_fast_dev", test_lbo_pkpm_hyper_fast_dev},
#endif
  {NULL, NULL}
};
