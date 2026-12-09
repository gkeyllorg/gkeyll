// Tests for the BGK collision operator updater: out = nu*f_M - nu*f.
//
// We use fin = 0 to isolate exact, analytically-known behavior:
//   explicit: out = nufM,  and cflfreq += nu_d[0]*cellav_fac
//   implicit: out = nufM / (1 + nu_d[0]*cellav_fac*dt)
// where cellav_fac = 1/sqrt(2^cdim).
//
#include <acutest.h>

#include <math.h>
#include <gkyl_array_ops.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_prim_bgk_cross_calc.h>
#include <gkyl_prim_bgk_cross_calc_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

void
test_bgk_explicit_1x1v()
{
  int poly_order = 1;
  int cdim = 1, vdim = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);

  // phase grid 1x1v
  double lower[] = {0.0, -1.0}, upper[] = {1.0, 1.0};
  int cells[] = {3, 4};
  double clower[] = {lower[0]}, cupper[] = {upper[0]};
  int ccells[] = {cells[0]};

  struct gkyl_rect_grid grid, cgrid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, 1, clower, cupper, ccells);

  struct gkyl_range prange, prange_ext, crange, crange_ext;
  int pghost[] = {0, 0};
  int cghost[] = {0};
  gkyl_create_grid_ranges(&grid, pghost, &prange_ext, &prange);
  gkyl_create_grid_ranges(&cgrid, cghost, &crange_ext, &crange);

  gkyl_bgk_collisions *up = gkyl_bgk_collisions_new(&cbasis, &pbasis, false);

  struct gkyl_array *nu = mkarr(cbasis.num_basis, crange_ext.volume);
  struct gkyl_array *nufM = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *fin = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *out = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *cfl = mkarr(1, prange_ext.volume);

  // nu = constant: cell-average coefficient = nu0_phys * sqrt(2)^cdim.
  // Set the [0] component directly; pick a value.
  double nu0 = 2.5;
  gkyl_array_clear(nu, 0.0);
  gkyl_array_shiftc(nu, nu0, 0); // sets component 0 in every cell to nu0

  // nufM = known nonzero values; fin = 0.
  gkyl_array_clear(fin, 0.0);
  gkyl_array_clear(out, 0.0);
  gkyl_array_clear(cfl, 0.0);
  // fill nufM deterministically
  gkyl_array_clear(nufM, 0.0);
  gkyl_array_shiftc(nufM, 3.0, 0);
  if (pbasis.num_basis > 1) {
    gkyl_array_shiftc(nufM, -1.5, 1);
  }

  gkyl_bgk_collisions_advance(up, &crange, &prange, nu, nufM, fin, false, 0.0, out, cfl);

  // out should equal nufM exactly (since fin = 0).
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prange);
  double cellav_fac = 1.0 / sqrt(pow(2.0, cdim));
  while (gkyl_range_iter_next(&it)) {
    long ploc = gkyl_range_idx(&prange, it.idx);
    double *o = gkyl_array_fetch(out, ploc);
    double *fm = gkyl_array_fetch(nufM, ploc);
    for (int k = 0; k < pbasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(fm[k], o[k], 1e-14));
    }
    // cfl frequency increment = nu0 * cellav_fac
    double *c = gkyl_array_fetch(cfl, ploc);
    TEST_CHECK(gkyl_compare(nu0 * cellav_fac, c[0], 1e-14));
  }

  gkyl_array_release(nu);
  gkyl_array_release(nufM);
  gkyl_array_release(fin);
  gkyl_array_release(out);
  gkyl_array_release(cfl);
  gkyl_bgk_collisions_release(up);
}

void
test_bgk_implicit_1x1v()
{
  int poly_order = 1;
  int cdim = 1, vdim = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);

  double lower[] = {0.0, -1.0}, upper[] = {1.0, 1.0};
  int cells[] = {2, 4};
  double clower[] = {lower[0]}, cupper[] = {upper[0]};
  int ccells[] = {cells[0]};

  struct gkyl_rect_grid grid, cgrid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, 1, clower, cupper, ccells);

  struct gkyl_range prange, prange_ext, crange, crange_ext;
  int pghost[] = {0, 0};
  int cghost[] = {0};
  gkyl_create_grid_ranges(&grid, pghost, &prange_ext, &prange);
  gkyl_create_grid_ranges(&cgrid, cghost, &crange_ext, &crange);

  gkyl_bgk_collisions *up = gkyl_bgk_collisions_new(&cbasis, &pbasis, false);

  struct gkyl_array *nu = mkarr(cbasis.num_basis, crange_ext.volume);
  struct gkyl_array *nufM = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *fin = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *out = mkarr(pbasis.num_basis, prange_ext.volume);
  struct gkyl_array *cfl = mkarr(1, prange_ext.volume);

  double nu0 = 4.0, dt = 0.1;
  gkyl_array_clear(nu, 0.0);
  gkyl_array_shiftc(nu, nu0, 0);

  gkyl_array_clear(fin, 0.0);
  gkyl_array_clear(out, 0.0);
  gkyl_array_clear(cfl, 0.0);
  gkyl_array_clear(nufM, 0.0);
  gkyl_array_shiftc(nufM, 5.0, 0);

  gkyl_bgk_collisions_advance(up, &crange, &prange, nu, nufM, fin, true, dt, out, cfl);

  double cellav_fac = 1.0 / sqrt(pow(2.0, cdim));
  double factor = 1.0 / (1.0 + nu0 * cellav_fac * dt);

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prange);
  while (gkyl_range_iter_next(&it)) {
    long ploc = gkyl_range_idx(&prange, it.idx);
    double *o = gkyl_array_fetch(out, ploc);
    double *fm = gkyl_array_fetch(nufM, ploc);
    for (int k = 0; k < pbasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(factor * fm[k], o[k], 1e-13));
    }
  }

  gkyl_array_release(nu);
  gkyl_array_release(nufM);
  gkyl_array_release(fin);
  gkyl_array_release(out);
  gkyl_array_release(cfl);
  gkyl_bgk_collisions_release(up);
}

#ifdef GKYL_HAVE_CUDA
extern bool gkyl_bgk_collisions_fast_supported(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, unsigned poly_order
);
extern bool gkyl_vlasov_cross_prim_moms_bgk_fast_supported(
  int cdim, int vdim, int poly_order, enum gkyl_basis_type b_type
);

static double
bgk_rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *pa = gkyl_array_cfetch(a, loc), *pb = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      num += d * d;
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static struct gkyl_array *
bgk_to_dev(const struct gkyl_array *h)
{
  return gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, h->ncomp, h->size), h);
}

static void
check_bgk_fast_case(int cdim, int vdim, enum gkyl_basis_type btype, int poly, bool implicit)
{
  struct gkyl_basis cb, pb;
  gkyl_cart_modal_serendip(&cb, cdim, poly);
  if (btype == GKYL_BASIS_MODAL_HYBRID) {
    gkyl_cart_modal_hybrid(&pb, cdim, vdim);
  } else if (btype == GKYL_BASIS_MODAL_GKHYBRID) {
    gkyl_cart_modal_gkhybrid(&pb, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pb, cdim + vdim, poly);
  }
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(pb.b_type, cdim, vdim, poly));

  double lo[6] = {0}, hi[6] = {0};
  int cells[6] = {2, 2, 2, 2, 2, 2}, gh[6] = {1, 1, 1, 0, 0, 0};
  for (int d = 0; d < cdim + vdim; ++d) {
    lo[d] = d < cdim ? 0.0 : -1.0;
    hi[d] = 1.0;
    gh[d] = d < cdim ? 1 : 0;
  }
  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, cdim + vdim, lo, hi, cells);
  gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
  struct gkyl_range pr, pr_e, cr, cr_e;
  gkyl_create_grid_ranges(&pgrid, gh, &pr_e, &pr);
  gkyl_create_grid_ranges(&cgrid, gh, &cr_e, &cr);

  struct gkyl_array *nu_h = mkarr(cb.num_basis, cr_e.volume),
                    *fm_h = mkarr(pb.num_basis, pr_e.volume),
                    *fin_h = mkarr(pb.num_basis, pr_e.volume),
                    *out_h = mkarr(pb.num_basis, pr_e.volume), *cfl_h = mkarr(1, pr_e.volume);
  for (size_t i = 0; i < nu_h->size * nu_h->ncomp; ++i) {
    ((double *)nu_h->data)[i] = 1.2 + 0.1 * sin(0.3 * (double)(i + 1));
  }
  for (size_t i = 0; i < fm_h->size * fm_h->ncomp; ++i) {
    ((double *)fm_h->data)[i] = 0.5 * cos(0.17 * (double)(i + 1));
    ((double *)fin_h->data)[i] = 0.4 * sin(0.23 * (double)(i + 1));
  }
  gkyl_bgk_collisions *up_h = gkyl_bgk_collisions_new(&cb, &pb, false);
  gkyl_bgk_collisions_advance(up_h, &cr, &pr, nu_h, fm_h, fin_h, implicit, 0.1, out_h, cfl_h);

  struct gkyl_array *nu_d = bgk_to_dev(nu_h), *fm_d = bgk_to_dev(fm_h), *fin_d = bgk_to_dev(fin_h);
  struct gkyl_array *out_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pb.num_basis, pr_e.volume);
  struct gkyl_array *cfl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, pr_e.volume);
  gkyl_array_clear(out_d, 0.0);
  gkyl_array_clear(cfl_d, 0.0);
  gkyl_bgk_collisions *up_d = gkyl_bgk_collisions_new(&cb, &pb, true);
  gkyl_bgk_collisions_advance(up_d, &cr, &pr, nu_d, fm_d, fin_d, implicit, 0.1, out_d, cfl_d);
  struct gkyl_array *out_g = gkyl_array_copy(mkarr(pb.num_basis, pr_e.volume), out_d);
  struct gkyl_array *cfl_g = gkyl_array_copy(mkarr(1, pr_e.volume), cfl_d);
  TEST_CHECK(bgk_rel_l2(out_g, out_h, &pr) < 1e-12 && bgk_rel_l2(cfl_g, cfl_h, &pr) < 1e-12);

  gkyl_bgk_collisions_release(up_d);
  gkyl_bgk_collisions_release(up_h);
  struct gkyl_array *all[] = {nu_h, fm_h,  fin_h, out_h, cfl_h, nu_d,
                              fm_d, fin_d, out_d, cfl_d, out_g, cfl_g};
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    gkyl_array_release(all[i]);
  }
}

void
test_bgk_collisions_fast_dev(void)
{
  check_bgk_fast_case(1, 2, GKYL_BASIS_MODAL_HYBRID, 1, false);
  check_bgk_fast_case(1, 2, GKYL_BASIS_MODAL_HYBRID, 1, true);
  check_bgk_fast_case(1, 3, GKYL_BASIS_MODAL_SERENDIPITY, 2, false);
  check_bgk_fast_case(2, 3, GKYL_BASIS_MODAL_SERENDIPITY, 2, true);
  check_bgk_fast_case(1, 1, GKYL_BASIS_MODAL_GKHYBRID, 1, false);
}

void
test_bgk_prim_cross_calc_fast_dev(void)
{
  int dims[3][3] = {{1, 3, 1}, {1, 3, 2}, {2, 3, 2}};
  for (int t = 0; t < 3; ++t) {
    int cdim = dims[t][0], vdim = dims[t][1], poly = dims[t][2];
    struct gkyl_basis cb, pb;
    gkyl_cart_modal_serendip(&cb, cdim, poly);
    gkyl_cart_modal_serendip(&pb, cdim + vdim, poly);
    TEST_CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(cdim, poly, GKYL_BASIS_MODAL_SERENDIPITY));
    TEST_CHECK(
      gkyl_vlasov_cross_prim_moms_bgk_fast_supported(cdim, vdim, poly, GKYL_BASIS_MODAL_SERENDIPITY)
    );
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, cdim, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){3, 3});
    struct gkyl_range cr, cr_e;
    gkyl_create_grid_ranges(&grid, (int[]){1, 1}, &cr_e, &cr);
    long nc = cb.num_basis, nprim = (vdim + 1) * nc, nmoms = (vdim + 2) * nc;
    struct gkyl_array *m0d_h = mkarr(nc, cr_e.volume), *ps_h = mkarr(nprim, cr_e.volume),
                      *po_h = mkarr(nprim, cr_e.volume), *oh = mkarr(nprim, cr_e.volume),
                      *ms_h = mkarr(nmoms, cr_e.volume), *mo_h = mkarr(nmoms, cr_e.volume),
                      *vh = mkarr(nmoms, cr_e.volume);
    for (long c = 0; c < cr_e.volume; ++c) {
      double *m0d = gkyl_array_fetch(m0d_h, c), *ps = gkyl_array_fetch(ps_h, c),
             *po = gkyl_array_fetch(po_h, c), *ms = gkyl_array_fetch(ms_h, c),
             *mo = gkyl_array_fetch(mo_h, c);
      for (long k = 0; k < nc; ++k) {
        m0d[k] = (k == 0 ? 0.6 : 0.02 * k) + 0.01 * (c % 5);
        ms[k] = k == 0 ? 1.2 : 0.02 * k;
        mo[k] = k == 0 ? 0.9 : -0.01 * k;
        for (int v = 0; v < vdim; ++v) {
          ps[v * nc + k] = ms[(1 + v) * nc + k] = 0.1 * (v + 1) + 0.01 * k;
          po[v * nc + k] = mo[(1 + v) * nc + k] = -0.08 * (v + 1) + 0.01 * k;
        }
        ps[vdim * nc + k] = ms[(1 + vdim) * nc + k] = k == 0 ? 1.1 : 0.02 * k;
        po[vdim * nc + k] = mo[(1 + vdim) * nc + k] = k == 0 ? 0.8 : 0.01 * k;
      }
    }
    struct gkyl_array *m0d_d = bgk_to_dev(m0d_h), *ps_d = bgk_to_dev(ps_h),
                      *po_d = bgk_to_dev(po_h),
                      *od = gkyl_array_cu_dev_new(GKYL_DOUBLE, nprim, cr_e.volume),
                      *ms_d = bgk_to_dev(ms_h), *mo_d = bgk_to_dev(mo_h),
                      *vd = gkyl_array_cu_dev_new(GKYL_DOUBLE, nmoms, cr_e.volume);
    gkyl_prim_bgk_cross_calc_advance(cb, vdim, m0d_h, 1.0, ps_h, 2.5, po_h, &cr, oh);
    gkyl_prim_bgk_cross_calc_advance_cu(cb, vdim, m0d_d, 1.0, ps_d, 2.5, po_d, &cr, od);
    struct gkyl_array *og = gkyl_array_copy(mkarr(nprim, cr_e.volume), od);
    TEST_CHECK(bgk_rel_l2(og, oh, &cr) < 1e-12);

    struct gkyl_vlasov_cross_prim_moms_bgk *uh =
      gkyl_vlasov_cross_prim_moms_bgk_new(&pb, &cb, false);
    struct gkyl_vlasov_cross_prim_moms_bgk *ud =
      gkyl_vlasov_cross_prim_moms_bgk_new(&pb, &cb, true);
    gkyl_vlasov_cross_prim_moms_bgk_advance(uh, &cr, 0.25, 1.5, 1.0, ms_h, 3.0, mo_h, vh);
    gkyl_vlasov_cross_prim_moms_bgk_advance(ud, &cr, 0.25, 1.5, 1.0, ms_d, 3.0, mo_d, vd);
    struct gkyl_array *vg = gkyl_array_copy(mkarr(nmoms, cr_e.volume), vd);
    TEST_CHECK(bgk_rel_l2(vg, vh, &cr) < 1e-12);
    gkyl_vlasov_cross_prim_moms_bgk_release(ud);
    gkyl_vlasov_cross_prim_moms_bgk_release(uh);
    struct gkyl_array *all[] = {m0d_h, ps_h, po_h, oh, ms_h, mo_h, vh, m0d_d,
                                ps_d,  po_d, od,   og, ms_d, mo_d, vd, vg};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
      gkyl_array_release(all[i]);
    }
  }
}
#endif

TEST_LIST = {
  {"bgk_explicit_1x1v", test_bgk_explicit_1x1v},
  {"bgk_implicit_1x1v", test_bgk_implicit_1x1v},
#ifdef GKYL_HAVE_CUDA
  {"bgk_collisions_fast_dev", test_bgk_collisions_fast_dev},
  {"bgk_prim_cross_calc_fast_dev", test_bgk_prim_cross_calc_fast_dev},
#endif
  {NULL, NULL}
};
