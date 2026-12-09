// Test construction of the PKPM Vlasov DG equation object.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_pkpm.h>
#include <gkyl_dg_updater_pkpm_priv.h>
#include <gkyl_dg_vlasov_pkpm.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static void
mk_ranges(
  int cdim, struct gkyl_range *conf, struct gkyl_range *conf_ext, struct gkyl_range *phase,
  struct gkyl_range *phase_ext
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
  int pcells[GKYL_MAX_DIM], pghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    plower[d] = -1.0;
    pupper[d] = 1.0;
    pcells[d] = 4;
    pghost[d] = 1;
  }
  plower[cdim] = -6.0;
  pupper[cdim] = 6.0;
  pcells[cdim] = 8;
  pghost[cdim] = 0;
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, pcells);
  gkyl_create_grid_ranges(&pgrid, pghost, phase_ext, phase);
}

void
test_vlasov_pkpm_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range conf, conf_ext, phase, phase_ext;
  mk_ranges(1, &conf, &conf_ext, &phase, &phase_ext);

  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &conf, &phase, false);

  // PKPM Vlasov evolves 2 distributions (F_0 and G).
  TEST_CHECK(eqn->num_equations == 2);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);
  TEST_CHECK(eqn->boundary_surf_term != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_vlasov_pkpm_1x1v_p2()
{
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order);

  struct gkyl_range conf, conf_ext, phase, phase_ext;
  mk_ranges(1, &conf, &conf_ext, &phase, &phase_ext);

  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &conf, &phase, false);
  TEST_CHECK(eqn->num_equations == 2);
  TEST_CHECK(eqn->vol_term != NULL);

  // Acquire/release reference-counting smoke test.
  struct gkyl_dg_eqn *eqn2 = gkyl_dg_eqn_acquire(eqn);
  TEST_CHECK(eqn2 == eqn);
  gkyl_dg_eqn_release(eqn2);
  gkyl_dg_eqn_release(eqn);
}

void
test_vlasov_pkpm_2x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, poly_order);
  gkyl_cart_modal_serendip(&pbasis, 3, poly_order);

  struct gkyl_range conf, conf_ext, phase, phase_ext;
  mk_ranges(2, &conf, &conf_ext, &phase, &phase_ext);

  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &conf, &phase, false);
  TEST_CHECK(eqn->num_equations == 2);
  TEST_CHECK(eqn->surf_term != NULL);
  gkyl_dg_eqn_release(eqn);
}

#ifdef GKYL_HAVE_CUDA
void
test_pkpm_hyper_fast_dev()
{
  const int cfgs[4][3] = {{1, 4, 0}, {1, 1, 1}, {2, 3, 0}, {3, 2, 0}}; // cdim, nx, zf_x
  for (int c = 0; c < 4; ++c) {
    int cdim = cfgs[c][0], nx = cfgs[c][1];
    double lo[] = {-1.0, -1.0, -1.0, -3.0}, hi[] = {1.0, 1.0, 1.0, 3.0};
    int cells[] = {nx, 2, 2, 4}, cgh[] = {1, 1, 1}, pgh[] = {1, 1, 1, 0};
    lo[cdim] = -3.0;
    hi[cdim] = 3.0;
    cells[cdim] = 4;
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

    int nbc = cbasis.num_basis, nbp = pbasis.num_basis, s = cdim * (nbc / 2);
    // 0..13 conf: bvar,bsurf,prim,psurf,maxb,lax,divb,accel,moms,pij,pen,fluid,rhs_e,cfl_e
    // 14..17 phase: f,g_dist_source,rhs_f,cfl_f
    int sz[] = {9 * nbc, 8 * s, 9 * nbc, 8 * s,   2 * s, s,       nbc,     4 * nbc, 3 * nbc,
                6 * nbc, 3 * s, 3 * nbc, 3 * nbc, 1,     2 * nbp, 2 * nbp, 2 * nbp, 1};
    struct gkyl_array *a[2][18];
    for (int i = 0; i < 18; ++i) {
      long vol = i < 14 ? cext.volume : pext.volume;
      bool z = (i == 12 || i == 13 || i == 16 || i == 17);
      a[0][i] = gkyl_array_new(GKYL_DOUBLE, sz[i], vol);
      a[1][i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, sz[i], vol);
      for (long j = 0; j < vol; ++j) {
        double *p = gkyl_array_fetch(a[0][i], j);
        for (int k = 0; k < sz[i]; ++k) {
          double base = (i == 8 || i == 9) ? (k % nbc == 0 ? 2.5 : 0.05) : 0.2;
          p[k] = z ? 0.0 : base + 0.013 * (double)((j * 5 + k * 3 + i) % 19) - 0.05;
        }
      }
      gkyl_array_copy(a[1][i], a[0][i]);
    }
    bool zf[GKYL_MAX_DIM] = {cfgs[c][2] != 0, false, false};
    for (int g = 0; g < 2; ++g) {
      struct gkyl_dg_vlasov_pkpm_auxfields va = {a[g][0], a[g][1], a[g][2], a[g][3], a[g][4],
                                                 a[g][5], a[g][6], a[g][7], a[g][15]};
      struct gkyl_dg_euler_pkpm_auxfields ea = {a[g][8], a[g][2], a[g][3],
                                                a[g][9], a[g][5], a[g][10]};
      gkyl_dg_updater_pkpm *up =
        gkyl_dg_updater_pkpm_new(&cgrid, &pgrid, &cbasis, &pbasis, &cloc, &ploc, zf, &va, &ea, g);
      if (g) {
        TEST_CHECK((up->up_vlasov->advance_fast_cu != NULL) == (cdim <= 2));
        TEST_CHECK(up->up_fluid->advance_fast_cu != NULL);
      }
      gkyl_dg_updater_pkpm_advance(
        up, &ploc, &cloc, a[g][14], a[g][11], a[g][17], a[g][13], a[g][16], a[g][12]
      );
      gkyl_dg_updater_pkpm_release(up);
    }
    const int outs[4] = {16, 17, 12, 13};
    for (int o = 0; o < 4; ++o) {
      int f = outs[o];
      const struct gkyl_range *r = f < 14 ? &cloc : &ploc;
      struct gkyl_array *got = gkyl_array_new(GKYL_DOUBLE, sz[f], a[0][f]->size);
      gkyl_array_copy(got, a[1][f]);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, r);
      while (gkyl_range_iter_next(&it)) {
        long l = gkyl_range_idx(r, it.idx);
        const double *w = gkyl_array_cfetch(a[0][f], l), *g = gkyl_array_cfetch(got, l);
        for (int k = 0; k < sz[f]; ++k) {
          TEST_CHECK(gkyl_compare(g[k], w[k], 1e-11));
        }
      }
      gkyl_array_release(got);
    }
    for (int i = 0; i < 18; ++i) {
      gkyl_array_release(a[1][i]);
      gkyl_array_release(a[0][i]);
    }
  }
}
#endif

TEST_LIST = {
  {"vlasov_pkpm_1x1v_p1", test_vlasov_pkpm_1x1v_p1},
  {"vlasov_pkpm_1x1v_p2", test_vlasov_pkpm_1x1v_p2},
  {"vlasov_pkpm_2x1v_p1", test_vlasov_pkpm_2x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"pkpm_hyper_fast_dev", test_pkpm_hyper_fast_dev},
#endif
  {NULL, NULL}
};
