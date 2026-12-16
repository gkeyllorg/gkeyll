// Test construction of the gyrokinetic LBO primitive-moment type object.
// Verifies that the returned gkyl_prim_lbo_type has the expected dimension,
// basis-count and udim fields for a variety of (cdim, vdim, poly_order)
// configurations, and that acquire/release reference counting works.
// Also checks cross-primitive pair conservation on cells taking the cell-average branch.
#include <acutest.h>

#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_rect_decomp.h>
#include <math.h>

static void
check_prim(int cdim, int vdim, int poly_order)
{
  int pdim = cdim + vdim;

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  // Gyrokinetic phase space uses the gkhybrid basis at p=1, serendip otherwise.
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  TEST_CHECK(prim != NULL);
  TEST_CHECK(prim->cdim == cdim);
  TEST_CHECK(prim->pdim == pdim);
  TEST_CHECK(prim->poly_order == poly_order);
  TEST_CHECK(prim->num_config == cbasis.num_basis);
  TEST_CHECK(prim->num_phase == pbasis.num_basis);
  // Gyrokinetic flow has a single (parallel) velocity component.
  TEST_CHECK(prim->udim == 1);
  // Kernels must be wired up.
  TEST_CHECK(prim->self_prim != NULL);
  TEST_CHECK(prim->cross_prim != NULL);

  gkyl_prim_lbo_type_release(prim);
}

void
test_prim_ctor_1x1v_p1()
{
  check_prim(1, 1, 1);
}
void
test_prim_ctor_1x2v_p1()
{
  check_prim(1, 2, 1);
}
void
test_prim_ctor_2x2v_p1()
{
  check_prim(2, 2, 1);
}
void
test_prim_ctor_3x2v_p1()
{
  check_prim(3, 2, 1);
}
void
test_prim_ctor_1x1v_p2()
{
  check_prim(1, 1, 2);
}
void
test_prim_ctor_2x2v_p2()
{
  check_prim(2, 2, 2);
}

void
test_prim_ctor_acquire()
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 1, 2);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  // Acquire a second reference; the underlying object must survive the first
  // release, and report identical fields.
  struct gkyl_prim_lbo_type *prim2 = gkyl_prim_lbo_type_acquire(prim);
  TEST_CHECK(prim2 == prim);

  gkyl_prim_lbo_type_release(prim);

  TEST_CHECK(prim2->cdim == 1);
  TEST_CHECK(prim2->pdim == 3);
  TEST_CHECK(prim2->udim == 1);

  gkyl_prim_lbo_type_release(prim2);
}

// Check 1x2v/2x2v/3x2v p1 pair conservation and constant cell-average fallback on steep cells,
// plus a negative control passing species 1's unweighted moments to species 0.
static void
cross_pair_check_all(bool use_gpu)
{
  enum { F_NU, F_MOMS, F_PRIM, F_WMOMS, F_WBCORR, F_OUT, F_AE, F_COUNT };
  const int mult[F_COUNT] = {1, 3, 2, 3, 2, 2, 1}, cells[5] = {4, 2, 2, 2, 2}, ghost[3] = {1, 1, 1};
  const int fid[9] = {F_NU, F_MOMS, F_MOMS, F_MOMS, F_PRIM, F_PRIM, F_WBCORR, F_WBCORR, F_AE};
  const int cmp[9] = {0, 0, 1, 2, 0, 1, 0, 1, 0};
  const double mass[2] = {1.0, 4.0}, upar[2] = {0.3, -0.2}, vtsq[2] = {1.0, 0.5};
  const double lower[5] = {0.0, 0.0, 0.0, -3.0, -3.0}, upper[5] = {1.0, 1.0, 1.0, 3.0, 3.0};
  const double lo[3] = {-1.0, -1.0, -1.0}, hi[3] = {1.0, 1.0, 1.0};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_rect_grid conf_grid, grid;
    gkyl_rect_grid_init(&conf_grid, cdim, lower + 3 - cdim, upper + 3 - cdim, cells);
    gkyl_rect_grid_init(&grid, cdim + 2, lower + 3 - cdim, upper + 3 - cdim, cells);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, 2);
    struct gkyl_range local, local_ext;
    gkyl_create_grid_ranges(&conf_grid, ghost, &local_ext, &local);
    int nc = cbasis.num_basis;
    double inv_psi0 = pow(2.0, 0.5 * cdim);
    struct gkyl_array *ho[2][F_COUNT], *dev[2][F_COUNT];
    for (int idx = 0; idx < 2 * F_COUNT; ++idx) {
      ho[idx / F_COUNT][idx % F_COUNT] =
        gkyl_array_new(GKYL_DOUBLE, mult[idx % F_COUNT] * nc, local_ext.volume);
    }
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local, iter.idx);
      for (int sp = 0; sp < 2; ++sp) {
        double sl = (sp == 1 && iter.idx[0] % 2 == 0) ? 0.85 : 0.05 * (sp + 1);
        double m2 = upar[sp] * upar[sp] + 3.0 * vtsq[sp];
        double val[9] = {1.0 + 0.5 * sp, 1.0, upar[sp], m2, upar[sp], vtsq[sp], 0.01, 0.02, 0.5};
        double slp[9] = {sl, sl, sl, sl, 0.02, -0.03, 0.1, -0.1, 0.04};
        for (int idx = 0; idx < 9; ++idx) {
          double *dst = (double *)gkyl_array_fetch(ho[sp][fid[idx]], lidx) + cmp[idx] * nc;
          dst[0] = val[idx] * inv_psi0;
          dst[1] = val[idx] * slp[idx] * inv_psi0 / sqrt(3.0);
        }
      }
    }
    for (int sp = 0; sp < 2; ++sp) {
      struct gkyl_array **fho = ho[sp];
      for (int comp = 0; comp < 3; ++comp) {
        gkyl_dg_mul_op(&cbasis, comp, fho[F_WMOMS], comp, fho[F_MOMS], 0, fho[F_NU]);
        if (comp < 2) {
          gkyl_dg_mul_op(&cbasis, comp, fho[F_WBCORR], comp, fho[F_WBCORR], 0, fho[F_NU]);
        }
      }
      for (int idx = 0; idx < F_COUNT; ++idx) {
        struct gkyl_array *src = fho[idx];
#ifdef GKYL_HAVE_CUDA
        if (use_gpu) {
          dev[sp][idx] =
            gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, src->ncomp, src->size), src);
          continue;
        }
#endif
        dev[sp][idx] = gkyl_array_acquire(src);
      }
    }
    gkyl_prim_lbo_cross_calc *calc =
      gkyl_prim_lbo_gyrokinetic_cross_calc_new(&grid, &cbasis, &pbasis, &local, use_gpu);
    for (int run = 0; run < 2; ++run) {
      for (int sp = 0; sp < 2; ++sp) {
        struct gkyl_array **fr = dev[sp], **fo = dev[1 - sp];
        const struct gkyl_array *om = (run && sp == 0) ? fo[F_MOMS] : fo[F_WMOMS];
        gkyl_array_clear(fr[F_OUT], 0.0);
        gkyl_prim_lbo_cross_calc_advance(
          calc, &local, dev[0][F_AE], mass[sp], fr[F_WMOMS], fr[F_PRIM], mass[1 - sp], om,
          fo[F_PRIM], fr[F_WBCORR], fr[F_NU], fr[F_OUT]
        );
        if (use_gpu) {
          gkyl_array_copy(ho[sp][F_OUT], fr[F_OUT]);
        }
      }
      double rel_p = 0.0, rel_e = 0.0;
      long nsteep = 0, nneg_w = 0, nneg_raw = 0;
      bool constant = true;
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long lidx = gkyl_range_idx(&local, iter.idx);
        bool steep = iter.idx[0] % 2 == 0;
        const double *wm1 = gkyl_array_cfetch(ho[1][F_WMOMS], lidx),
                     *raw1 = gkyl_array_cfetch(ho[1][F_MOMS], lidx);
        nsteep += steep;
        nneg_w += fmin(cbasis.eval_expand(lo, wm1), cbasis.eval_expand(hi, wm1)) < 0.0;
        nneg_raw += fmin(cbasis.eval_expand(lo, raw1), cbasis.eval_expand(hi, raw1)) < 0.0;
        double pmom[2], pen[2];
        for (int sp = 0; sp < 2; ++sp) {
          const double *wm = gkyl_array_cfetch(ho[sp][F_WMOMS], lidx),
                       *wb = gkyl_array_cfetch(ho[sp][F_WBCORR], lidx),
                       *sol = gkyl_array_cfetch(ho[sp][F_OUT], lidx);
          double mom_s = -wm[nc] * inv_psi0, en_s = -wm[2 * nc] * inv_psi0;
          for (int m = 0; m < nc; ++m) {
            mom_s += wm[m] * sol[m] - wb[m] * sol[nc + m];
            en_s += wm[nc + m] * sol[m] + (3.0 * wm[m] - wb[nc + m]) * sol[nc + m];
            constant &= !(steep && m > 0 && (sol[m] != 0.0 || sol[nc + m] != 0.0));
          }
          pmom[sp] = mass[sp] * mom_s;
          pen[sp] = mass[sp] * en_s;
        }
        rel_p = fmax(rel_p, fabs(pmom[0] + pmom[1]) / (fabs(pmom[0]) + fabs(pmom[1])));
        rel_e = fmax(rel_e, fabs(pen[0] + pen[1]) / (fabs(pen[0]) + fabs(pen[1])));
      }
      bool ok_bal = nsteep > 0 && nneg_w == nsteep && nneg_raw == 0 && rel_p < 1e-12 &&
                    rel_e < 1e-12 && constant;
      TEST_CHECK(run ? (rel_p > 1e-6 && rel_e > 1e-6) : ok_bal);
      TEST_MSG("%dx run=%d: rel_p=%.3e rel_e=%.3e const=%d", cdim, run, rel_p, rel_e, constant);
    }
    gkyl_prim_lbo_cross_calc_release(calc);
    for (int idx = 0; idx < 2 * F_COUNT; ++idx) {
      gkyl_array_release(dev[idx / F_COUNT][idx % F_COUNT]);
      gkyl_array_release(ho[idx / F_COUNT][idx % F_COUNT]);
    }
  }
}

void
test_prim_gk_cross_pair_conservation_ho()
{
  cross_pair_check_all(false);
}

#ifdef GKYL_HAVE_CUDA
void
test_prim_gk_cross_pair_conservation_dev()
{
  cross_pair_check_all(true);
}
#endif

TEST_LIST = {
  {"prim_ctor_1x1v_p1", test_prim_ctor_1x1v_p1},
  {"prim_ctor_1x2v_p1", test_prim_ctor_1x2v_p1},
  {"prim_ctor_2x2v_p1", test_prim_ctor_2x2v_p1},
  {"prim_ctor_3x2v_p1", test_prim_ctor_3x2v_p1},
  {"prim_ctor_1x1v_p2", test_prim_ctor_1x1v_p2},
  {"prim_ctor_2x2v_p2", test_prim_ctor_2x2v_p2},
  {"prim_ctor_acquire", test_prim_ctor_acquire},
  {"prim_gk_cross_pair_conservation_ho", test_prim_gk_cross_pair_conservation_ho},
#ifdef GKYL_HAVE_CUDA
  {"prim_gk_cross_pair_conservation_dev", test_prim_gk_cross_pair_conservation_dev},
#endif
  {NULL, NULL}
};
