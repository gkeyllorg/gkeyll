// A test for the vlasov LBO collision updater
//
#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_eqn_type.h>
#include <gkyl_dg_lbo_vlasov_drag.h>
#include <gkyl_dg_lbo_vlasov_diff.h>
#include <gkyl_dg_updater_lbo_vlasov.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_vlasov_velocity_map.h>
#include <math.h>

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

// allocate cu_dev array
static struct gkyl_array *
mkarr_cu(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  return a;
}

void
nu_prof(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  double vy = xn[2];
  fout[0] = 1.0;
}

void
maxwellian1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  double vy = xn[2];
  fout[0] = 1.0 / (2 * M_PI) * exp(-(pow(vx, 2) + pow(vy, 2)) / 2);
}

void
maxwellian1x1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  fout[0] = 1.0 / sqrt(2 * M_PI) * exp(-(pow(vx, 2)) / 2);
}

void
test_dg_lbo_vlasov_1x1v_p2_ho()
{
  // initialize grid and ranges
  int cdim = 1, vdim = 1;
  int pdim = cdim + vdim;

  int cells[] = {2, 4};
  int ghost[] = {0, 0};
  double lower[] = {0., -1.};
  double upper[] = {1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 2;
  struct gkyl_basis basis, confBasis; // phase-space, conf-space basis

  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  gkyl_proj_on_basis *projF =
    gkyl_proj_on_basis_new(&phaseGrid, &basis, poly_order + 1, 1, maxwellian1x1v, NULL);
  gkyl_proj_on_basis *projNu =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof, NULL);

  struct gkyl_array *cflrate, *rhs, *fin, *nuSum, *nuUSum, *nuVtSqSum, *nuPrimMomsSum;
  cflrate = mkarr(1, phaseRange_ext.volume);
  rhs = mkarr(basis.num_basis, phaseRange_ext.volume);
  fin = mkarr(basis.num_basis, phaseRange_ext.volume);
  nuSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  nuUSum = mkarr(vdim * confBasis.num_basis, confRange_ext.volume);
  nuVtSqSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  nuPrimMomsSum = mkarr((vdim + 1) * confBasis.num_basis, confRange_ext.volume);

  gkyl_proj_on_basis_advance(projF, 0.0, &phaseRange_ext, fin);
  gkyl_proj_on_basis_advance(projNu, 0.0, &confRange_ext, nuSum);
  gkyl_proj_on_basis_release(projF);
  gkyl_proj_on_basis_release(projNu);

  gkyl_array_clear(nuUSum, 0.0);
  gkyl_array_clear(nuVtSqSum, 1.0);
  gkyl_array_set_offset(nuPrimMomsSum, 1.0, nuUSum, 0);
  gkyl_array_set_offset(nuPrimMomsSum, 1.0, nuVtSqSum, vdim * confBasis.num_basis);

  // initialize hyper_dg slvr
  int up_dirs[] = {1};
  int zero_flux_flags[] = {1};

  gkyl_dg_updater_collisions *slvr;
  // LBO updater
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
    .nuSum = nuSum,
    .nuPrimMomsSum = nuPrimMomsSum,
  };
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
    .nuSum = nuSum,
    .nuPrimMomsSum = nuPrimMomsSum,
  };
  slvr = gkyl_dg_updater_lbo_vlasov_new(
    &phaseGrid, &confBasis, &basis, &confRange, &drag_inp, &diff_inp, false
  );

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_updater_lbo_vlasov_advance(slvr, &phaseRange, fin, cflrate, rhs);
  }

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d1, *rhs_d2;
  int i = 0;
  while (val == 0) {
    rhs_d1 = gkyl_array_fetch(rhs, i);
    val = rhs_d1[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // get linear index of some other cell
  int idx1[] = {1, 1};
  int idx2[] = {2, 3};
  int linl1 = gkyl_range_idx(&phaseRange, idx1);
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d1 = gkyl_array_fetch(rhs, linl1);
  rhs_d2 = gkyl_array_fetch(rhs, linl2);
  TEST_CHECK(gkyl_compare_double(rhs_d1[0], -0.20752566554314, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[1], 0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[2], 0.52331159647886, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[3], -1.3061806047047, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[4], 0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[5], -0.59363481492976, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[6], -1.3061806047047, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[7], 1.5729635651345, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[0], 0.20752566554313, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[1], -0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[2], -0.021201659682202, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[3], 0.05635142305445, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[4], -0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[5], -0.00090746168862665, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[6], 0.056351423054451, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[7], 0.015080609728081, 1e-12));

  // release memory for moment data object
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_array_release(fin);
  gkyl_array_release(nuSum);
  gkyl_array_release(nuUSum);
  gkyl_array_release(nuVtSqSum);
  gkyl_array_release(nuPrimMomsSum);
  gkyl_dg_updater_lbo_vlasov_release(slvr);
}

void
test_dg_lbo_vlasov_1x2v_p2_ho()
{
  // initialize grid and ranges
  int cdim = 1, vdim = 2;
  int pdim = cdim + vdim;

  int cells[] = {24, 12, 12};
  int ghost[] = {0, 0, 0};
  double lower[] = {0., -1., -1.};
  double upper[] = {1., 1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 2;
  struct gkyl_basis basis, confBasis; // phase-space, conf-space basis

  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  gkyl_proj_on_basis *projF =
    gkyl_proj_on_basis_new(&phaseGrid, &basis, poly_order + 1, 1, maxwellian1x2v, NULL);
  gkyl_proj_on_basis *projNu =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof, NULL);

  struct gkyl_array *cflrate, *rhs, *fin, *nuSum, *nuUSum, *nuVtSqSum, *nuPrimMomsSum;
  cflrate = mkarr(1, phaseRange_ext.volume);
  rhs = mkarr(basis.num_basis, phaseRange_ext.volume);
  fin = mkarr(basis.num_basis, phaseRange_ext.volume);
  nuSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  nuUSum = mkarr(vdim * confBasis.num_basis, confRange_ext.volume);
  nuVtSqSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  nuPrimMomsSum = mkarr((vdim + 1) * confBasis.num_basis, confRange_ext.volume);

  gkyl_proj_on_basis_advance(projF, 0.0, &phaseRange_ext, fin);
  gkyl_proj_on_basis_advance(projNu, 0.0, &confRange_ext, nuSum);
  gkyl_proj_on_basis_release(projF);
  gkyl_proj_on_basis_release(projNu);

  gkyl_array_clear(nuUSum, 0.0);
  gkyl_array_clear(nuVtSqSum, 1.0);
  gkyl_array_set_offset(nuPrimMomsSum, 1.0, nuUSum, 0);
  gkyl_array_set_offset(nuPrimMomsSum, 1.0, nuVtSqSum, vdim * confBasis.num_basis);

  // initialize hyper_dg slvr
  int up_dirs[] = {1, 2};
  int zero_flux_flags[] = {1, 1};

  gkyl_dg_updater_collisions *slvr;
  // LBO updater
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
    .nuSum = nuSum,
    .nuPrimMomsSum = nuPrimMomsSum,
  };
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
    .nuSum = nuSum,
    .nuPrimMomsSum = nuPrimMomsSum,
  };
  slvr = gkyl_dg_updater_lbo_vlasov_new(
    &phaseGrid, &confBasis, &basis, &confRange, &drag_inp, &diff_inp, false
  );

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);

    gkyl_dg_updater_lbo_vlasov_advance(slvr, &phaseRange, fin, cflrate, rhs);
  }

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d1, *rhs_d2;
  int i = 0;
  while (val == 0) {
    rhs_d1 = gkyl_array_fetch(rhs, i);
    val = rhs_d1[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // get linear index of some other cell
  int idx1[] = {1, 1, 1};
  int idx2[] = {3, 3, 3};
  int linl1 = gkyl_range_idx(&phaseRange, idx1);
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d1 = gkyl_array_fetch(rhs, linl1);
  rhs_d2 = gkyl_array_fetch(rhs, linl2);
  TEST_CHECK(gkyl_compare_double(rhs_d1[0], -0.61212875932713, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[1], 1.4774325329977, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[2], 0.53637935257539, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[3], 0.53637935257539, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[4], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[5], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[6], 0.048437402462207, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[7], 1.4774325329977, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[8], -0.6997889965392, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[9], -0.69978899653921, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[10], -0.11735479971929, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[11], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[12], 1.7060158928832, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[13], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[14], -0.030917104954987, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[15], 1.7060158928832, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[16], -0.030917104954985, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[17], -0.11735479971929, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[18], 0.075366767497302, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[19], 0.075366767497302, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[0], 0.12351087529995, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[1], -0.29806419452944, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[2], 0.008464559638675, 1e-11));
  TEST_CHECK(gkyl_compare_double(rhs_d2[3], 0.0084645596386717, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[4], -0.021026986912361, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[5], -0.02102698691237, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[6], 0.00037753552357966, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[7], -0.29806419452945, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[8], -0.000056168510255361, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[9], -0.000056168510261349, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[10], -0.00094472239586452, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[11], -0.02102698691235, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[12], 0.00038921843594153, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[13], -0.021026986912361, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[14], -0.000010512115344419, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[15], 0.00038921843590858, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[16], -0.000010512115345234, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[17], -0.00094472239587751, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[18], 0.000010945446315969, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[19], 0.000010945446318925, 1e-8));

  // release memory for moment data object
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_array_release(fin);
  gkyl_array_release(nuSum);
  gkyl_array_release(nuUSum);
  gkyl_array_release(nuVtSqSum);
  gkyl_array_release(nuPrimMomsSum);
  gkyl_dg_updater_lbo_vlasov_release(slvr);
}

#ifdef GKYL_HAVE_CUDA

void
test_dg_lbo_vlasov_1x1v_p2_dev()
{
  // initialize grid and ranges
  int cdim = 1, vdim = 1;
  int pdim = cdim + vdim;

  int cells[] = {2, 4};
  int ghost[] = {0, 0};
  double lower[] = {0., -1.};
  double upper[] = {1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 2;
  struct gkyl_basis basis, confBasis; // phase-space, conf-space basis

  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  gkyl_proj_on_basis *projF =
    gkyl_proj_on_basis_new(&phaseGrid, &basis, poly_order + 1, 1, maxwellian1x1v, NULL);
  gkyl_proj_on_basis *projNu =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof, NULL);

  struct gkyl_array *cflrate_cu, *rhs, *rhs_cu, *fin, *fin_cu, *nuSum, *nuSum_cu, *nuUSum_cu,
    *nuVtSqSum_cu, *nuPrimMomsSum_cu;
  cflrate_cu = mkarr_cu(1, phaseRange_ext.volume);
  rhs = mkarr(basis.num_basis, phaseRange_ext.volume);
  rhs_cu = mkarr_cu(basis.num_basis, phaseRange_ext.volume);
  fin = mkarr(basis.num_basis, phaseRange_ext.volume);
  fin_cu = mkarr_cu(basis.num_basis, phaseRange_ext.volume);
  nuSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  nuSum_cu = mkarr_cu(confBasis.num_basis, confRange_ext.volume);
  nuUSum_cu = mkarr_cu(vdim * confBasis.num_basis, confRange_ext.volume);
  nuVtSqSum_cu = mkarr_cu(confBasis.num_basis, confRange_ext.volume);
  nuPrimMomsSum_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confRange_ext.volume);

  gkyl_proj_on_basis_advance(projF, 0.0, &phaseRange_ext, fin);
  gkyl_proj_on_basis_advance(projNu, 0.0, &confRange_ext, nuSum);
  gkyl_proj_on_basis_release(projF);
  gkyl_proj_on_basis_release(projNu);

  gkyl_array_clear(nuUSum_cu, 0.0);
  gkyl_array_clear(nuVtSqSum_cu, 1.0);
  gkyl_array_set_offset(nuPrimMomsSum_cu, 1.0, nuUSum_cu, 0);
  gkyl_array_set_offset(nuPrimMomsSum_cu, 1.0, nuVtSqSum_cu, vdim * confBasis.num_basis);

  gkyl_array_copy(fin_cu, fin);
  gkyl_array_copy(nuSum_cu, nuSum);

  // initialize hyper_dg slvr
  int up_dirs[] = {1};
  int zero_flux_flags[] = {1};

  gkyl_dg_updater_collisions *slvr;
  // LBO updater
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
    .nuSum = nuSum_cu,
    .nuPrimMomsSum = nuPrimMomsSum_cu,
  };
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
    .nuSum = nuSum_cu,
    .nuPrimMomsSum = nuPrimMomsSum_cu,
  };
  slvr = gkyl_dg_updater_lbo_vlasov_new(
    &phaseGrid, &confBasis, &basis, &confRange, &drag_inp, &diff_inp, true
  );

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs_cu, 0.0);
    gkyl_array_clear(cflrate_cu, 0.0);
    gkyl_dg_updater_lbo_vlasov_advance(slvr, &phaseRange, fin_cu, cflrate_cu, rhs_cu);
  }
  gkyl_array_copy(rhs, rhs_cu);

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d1, *rhs_d2;
  int i = 0;
  while (val == 0) {
    rhs_d1 = gkyl_array_fetch(rhs, i);
    val = rhs_d1[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // get linear index of some other cell
  int idx1[] = {1, 1};
  int idx2[] = {2, 3};
  int linl1 = gkyl_range_idx(&phaseRange, idx1);
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d1 = gkyl_array_fetch(rhs, linl1);
  rhs_d2 = gkyl_array_fetch(rhs, linl2);
  TEST_CHECK(gkyl_compare_double(rhs_d1[0], -0.20752566554314, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[1], 0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[2], 0.52331159647886, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[3], -1.3061806047047, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[4], 0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[5], -0.59363481492976, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[6], -1.3061806047047, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[7], 1.5729635651345, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[0], 0.20752566554313, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[1], -0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[2], -0.021201659682202, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[3], 0.05635142305445, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[4], -0.49773088011319, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[5], -0.00090746168862665, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[6], 0.056351423054451, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[7], 0.015080609728081, 1e-12));

  // release memory for moment data object
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_cu);
  gkyl_array_release(cflrate_cu);
  gkyl_array_release(fin);
  gkyl_array_release(fin_cu);
  gkyl_array_release(nuSum);
  gkyl_array_release(nuSum_cu);
  gkyl_array_release(nuUSum_cu);
  gkyl_array_release(nuVtSqSum_cu);
  gkyl_array_release(nuPrimMomsSum_cu);
  gkyl_dg_updater_lbo_vlasov_release(slvr);
}

void
test_dg_lbo_vlasov_1x2v_p2_dev()
{
  // initialize grid and ranges
  int cdim = 1, vdim = 2;
  int pdim = cdim + vdim;

  int cells[] = {24, 12, 12};
  int ghost[] = {0, 0, 0};
  double lower[] = {0., -1., -1.};
  double upper[] = {1., 1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 2;
  struct gkyl_basis basis, confBasis; // phase-space, conf-space basis

  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  gkyl_proj_on_basis *projF =
    gkyl_proj_on_basis_new(&phaseGrid, &basis, poly_order + 1, 1, maxwellian1x2v, NULL);
  gkyl_proj_on_basis *projNu =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof, NULL);

  struct gkyl_array *cflrate_cu, *rhs, *rhs_cu, *fin, *nuSum, *fin_cu, *nuSum_cu, *nuUSum_cu,
    *nuVtSqSum_cu, *nuPrimMomsSum_cu;
  cflrate_cu = mkarr_cu(1, phaseRange_ext.volume);
  rhs = mkarr(basis.num_basis, phaseRange_ext.volume);
  rhs_cu = mkarr_cu(basis.num_basis, phaseRange_ext.volume);
  fin = mkarr(basis.num_basis, phaseRange_ext.volume);
  nuSum = mkarr(confBasis.num_basis, confRange_ext.volume);
  fin_cu = mkarr_cu(basis.num_basis, phaseRange_ext.volume);
  nuSum_cu = mkarr_cu(confBasis.num_basis, confRange_ext.volume);
  nuUSum_cu = mkarr_cu(vdim * confBasis.num_basis, confRange_ext.volume);
  nuVtSqSum_cu = mkarr_cu(confBasis.num_basis, confRange_ext.volume);
  nuPrimMomsSum_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confRange_ext.volume);

  gkyl_proj_on_basis_advance(projF, 0.0, &phaseRange_ext, fin);
  gkyl_proj_on_basis_advance(projNu, 0.0, &confRange_ext, nuSum);
  gkyl_proj_on_basis_release(projF);
  gkyl_proj_on_basis_release(projNu);

  gkyl_array_copy(fin_cu, fin);
  gkyl_array_copy(nuSum_cu, nuSum);

  gkyl_array_clear(nuUSum_cu, 0.0);
  gkyl_array_clear(nuVtSqSum_cu, 1.0);
  gkyl_array_set_offset(nuPrimMomsSum_cu, 1.0, nuUSum_cu, 0);
  gkyl_array_set_offset(nuPrimMomsSum_cu, 1.0, nuVtSqSum_cu, vdim * confBasis.num_basis);

  // initialize hyper_dg slvr
  int up_dirs[] = {1, 2};
  int zero_flux_flags[] = {1, 1};

  gkyl_dg_updater_collisions *slvr;
  // LBO updater
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
    .nuSum = nuSum_cu,
    .nuPrimMomsSum = nuPrimMomsSum_cu,
  };
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
    .nuSum = nuSum_cu,
    .nuPrimMomsSum = nuPrimMomsSum_cu,
  };
  slvr = gkyl_dg_updater_lbo_vlasov_new(
    &phaseGrid, &confBasis, &basis, &confRange, &drag_inp, &diff_inp, true
  );

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs_cu, 0.0);
    gkyl_array_clear(cflrate_cu, 0.0);

    gkyl_dg_updater_lbo_vlasov_advance(slvr, &phaseRange, fin_cu, cflrate_cu, rhs_cu);
  }
  gkyl_array_copy(rhs, rhs_cu);

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d1, *rhs_d2;
  int i = 0;
  while (val == 0) {
    rhs_d1 = gkyl_array_fetch(rhs, i);
    val = rhs_d1[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // get linear index of some other cell
  int idx1[] = {1, 1, 1};
  int idx2[] = {3, 3, 3};
  int linl1 = gkyl_range_idx(&phaseRange, idx1);
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d1 = gkyl_array_fetch(rhs, linl1);
  rhs_d2 = gkyl_array_fetch(rhs, linl2);
  TEST_CHECK(gkyl_compare_double(rhs_d1[0], -0.61212875932713, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[1], 1.4774325329977, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[2], 0.53637935257539, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[3], 0.53637935257539, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[4], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[5], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[6], 0.048437402462207, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[7], 1.4774325329977, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[8], -0.6997889965392, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[9], -0.69978899653921, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[10], -0.11735479971929, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[11], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[12], 1.7060158928832, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[13], -1.2996714533493, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[14], -0.030917104954987, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[15], 1.7060158928832, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[16], -0.030917104954985, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[17], -0.11735479971929, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[18], 0.075366767497302, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d1[19], 0.075366767497302, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[0], 0.12351087529995, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[1], -0.29806419452944, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[2], 0.008464559638675, 1e-11));
  TEST_CHECK(gkyl_compare_double(rhs_d2[3], 0.0084645596386717, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[4], -0.021026986912361, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[5], -0.02102698691237, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[6], 0.00037753552357966, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[7], -0.29806419452945, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[8], -0.000056168510255361, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[9], -0.000056168510261349, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[10], -0.00094472239586452, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[11], -0.02102698691235, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[12], 0.00038921843594153, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[13], -0.021026986912361, 1e-12));
  TEST_CHECK(gkyl_compare_double(rhs_d2[14], -0.000010512115344419, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[15], 0.00038921843590858, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[16], -0.000010512115345234, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[17], -0.00094472239587751, 1e-10));
  TEST_CHECK(gkyl_compare_double(rhs_d2[18], 0.000010945446315969, 1e-8));
  TEST_CHECK(gkyl_compare_double(rhs_d2[19], 0.000010945446318925, 1e-8));

  // release memory for moment data object
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_cu);
  gkyl_array_release(cflrate_cu);
  gkyl_array_release(fin);
  gkyl_array_release(nuSum);
  gkyl_array_release(fin_cu);
  gkyl_array_release(nuSum_cu);
  gkyl_array_release(nuUSum_cu);
  gkyl_array_release(nuVtSqSum_cu);
  gkyl_array_release(nuPrimMomsSum_cu);
  gkyl_dg_updater_lbo_vlasov_release(slvr);
}
#endif

// Non-Maxwellian distribution for the conservation test: an anisotropic drifting core and a beam
// along v_x, with a density that varies along every configuration direction.
struct two_pop_ctx {
  int cdim, vdim;
};

static void
two_pop(double t, const double *xn, double *restrict fout, void *ctx)
{
  const struct two_pop_ctx *tp = ctx;
  double n = 1.0;
  for (int d = 0; d < tp->cdim; ++d) {
    n *= 1.0 + 0.3 * cos(2.0 * M_PI * xn[d]);
  }
  double core = 1.0, beam = 1.0;
  for (int d = 0; d < tp->vdim; ++d) {
    double v = xn[tp->cdim + d];
    double vtc = d == 0 ? 1.0 : 0.7, uc = 0.3, ub = d == 0 ? 2.0 : 0.0, vtb = 0.5;
    core *= exp(-0.5 * (v - uc) * (v - uc) / (vtc * vtc)) / sqrt(2.0 * M_PI * vtc * vtc);
    beam *= exp(-0.5 * (v - ub) * (v - ub) / (vtb * vtb)) / sqrt(2.0 * M_PI * vtb * vtb);
  }
  fout[0] = n * (core + 0.3 * beam);
}

static void
unit_nu(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 1.0;
}

// One evaluation of the LBO right-hand side on a p=1 hybrid, with the primitive moments computed
// from f as the app computes them (M0, M1, M2 and the boundary corrections, then the weak solve
// for u and vt^2; nu = 1, so the products with nu are identities), conserves the density,
// momentum and energy of f to round-off: every configuration-space coefficient of the M0, M1 and
// M2 moments of the right-hand side vanishes. The p=2 velocity basis of both hybrids holds v^2.
static void
check_lbo_conservation(int cdim, int vdim, bool is_tensor)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0;
    cells[d] = 2;
  }
  for (int d = cdim; d < pdim; ++d) {
    lower[d] = -6.0;
    upper[d] = 6.0;
    cells[d] = 6;
  }

  struct gkyl_rect_grid grid, conf_grid, vel_grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  struct gkyl_range phase_range, phase_range_ext, conf_range, conf_range_ext, vel_range,
    vel_range_ext;
  gkyl_create_grid_ranges(&grid, ghost, &phase_range_ext, &phase_range);
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_range_ext, &conf_range);
  gkyl_create_grid_ranges(&vel_grid, ghost, &vel_range_ext, &vel_range);

  struct gkyl_basis cbasis, pbasis, vbasis;
  if (is_tensor) {
    gkyl_cart_modal_tensor(&cbasis, cdim, 1);
    gkyl_cart_modal_tensor_hybrid(&pbasis, cdim, vdim);
    gkyl_cart_modal_tensor(&vbasis, vdim, 2);
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_ser_hybrid(&pbasis, cdim, vdim);
    gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  }
  int ncb = cbasis.num_basis;

  // Identity velocity map and H = v^2/2, as the moment calculator needs them.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vvm =
    gkyl_vlasov_velocity_map_new(&vel_grid, &vel_range, &vbasis, inp_vmap, false, false);
  struct gkyl_array *hamil = mkarr(vbasis.num_basis, vel_range.volume);
  struct gkyl_array *hamil_inv = mkarr(vbasis.num_basis, vel_range.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &vbasis, &vel_range, GKYL_MODEL_DEFAULT, vvm, hamil, hamil_inv, false
  );

  struct two_pop_ctx tp = {.cdim = cdim, .vdim = vdim};
  struct gkyl_array *f = mkarr(pbasis.num_basis, phase_range_ext.volume);
  gkyl_proj_on_basis *proj_f = gkyl_proj_on_basis_new(&grid, &pbasis, 3, 1, two_pop, &tp);
  gkyl_proj_on_basis_advance(proj_f, 0.0, &phase_range, f);
  struct gkyl_array *nu = mkarr(ncb, conf_range_ext.volume);
  gkyl_proj_on_basis *proj_nu = gkyl_proj_on_basis_new(&conf_grid, &cbasis, 2, 1, unit_nu, 0);
  gkyl_proj_on_basis_advance(proj_nu, 0.0, &conf_range, nu);

  // Moments and boundary corrections of f, then the primitive moments.
  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vel_range,
    .hamil_range = &vel_range,
    .hamil = hamil,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = false,
    .vel_map = vvm,
  };
  struct gkyl_mom_type *mtype = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *mcalc = gkyl_mom_calc_new(&grid, mtype, false);
  struct gkyl_array *moms = mkarr((vdim + 2) * ncb, conf_range_ext.volume);
  gkyl_mom_calc_advance(mcalc, &phase_range, &conf_range, f, moms);

  double v_bounds[2 * GKYL_MAX_DIM];
  for (int d = 0; d < vdim; ++d) {
    v_bounds[d] = lower[cdim + d];
    v_bounds[vdim + d] = upper[cdim + d];
  }
  struct gkyl_mom_calc_bcorr *bcalc =
    gkyl_mom_calc_bcorr_lbo_vlasov_new(&grid, &cbasis, &pbasis, v_bounds, false);
  struct gkyl_array *bcorr = mkarr((vdim + 1) * ncb, conf_range_ext.volume);
  gkyl_mom_calc_bcorr_advance(bcalc, &phase_range, &conf_range, f, bcorr);

  struct gkyl_prim_lbo_calc *pcalc =
    gkyl_prim_lbo_vlasov_calc_new(&grid, &cbasis, &pbasis, &conf_range, false);
  struct gkyl_array *prim_moms = mkarr((vdim + 1) * ncb, conf_range_ext.volume);
  gkyl_prim_lbo_calc_advance(pcalc, &conf_range, moms, bcorr, nu, prim_moms);

  // LBO right-hand side and its moments.
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {.nuSum = nu, .nuPrimMomsSum = prim_moms};
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {.nuSum = nu, .nuPrimMomsSum = prim_moms};
  gkyl_dg_updater_collisions *slvr = gkyl_dg_updater_lbo_vlasov_new(
    &grid, &cbasis, &pbasis, &conf_range, &drag_inp, &diff_inp, false
  );
  struct gkyl_array *rhs = mkarr(pbasis.num_basis, phase_range_ext.volume);
  struct gkyl_array *cflrate = mkarr(1, phase_range_ext.volume);
  gkyl_dg_updater_lbo_vlasov_advance(slvr, &phase_range, f, cflrate, rhs);
  struct gkyl_array *moms_rhs = mkarr((vdim + 2) * ncb, conf_range_ext.volume);
  gkyl_mom_calc_advance(mcalc, &phase_range, &conf_range, rhs, moms_rhs);

  // Every configuration-space coefficient of int (1, v, v^2) rhs dv, relative to the cell's M0,
  // sqrt(M0 M2) and M2; the right-hand side itself is O(1) (f is far from a Maxwellian).
  double worst[3] = {0.0}, rhs_sq = 0.0, f_sq = 0.0;
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &conf_range);
  while (gkyl_range_iter_next(&citer)) {
    long loc = gkyl_range_idx(&conf_range, citer.idx);
    const double *m = gkyl_array_cfetch(moms, loc), *r = gkyl_array_cfetch(moms_rhs, loc);
    double scale[3] = {m[0], sqrt(m[0] * m[(vdim + 1) * ncb]), m[(vdim + 1) * ncb]};
    for (int k = 0; k < ncb; ++k) {
      worst[0] = fmax(worst[0], fabs(r[k]) / scale[0]);
      for (int d = 0; d < vdim; ++d) {
        worst[1] = fmax(worst[1], fabs(r[(1 + d) * ncb + k]) / scale[1]);
      }
      worst[2] = fmax(worst[2], fabs(r[(vdim + 1) * ncb + k]) / scale[2]);
    }
  }
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &phase_range);
  while (gkyl_range_iter_next(&piter)) {
    long loc = gkyl_range_idx(&phase_range, piter.idx);
    const double *fc = gkyl_array_cfetch(f, loc), *rc = gkyl_array_cfetch(rhs, loc);
    for (int k = 0; k < pbasis.num_basis; ++k) {
      f_sq += fc[k] * fc[k];
      rhs_sq += rc[k] * rc[k];
    }
  }
  TEST_CHECK(sqrt(rhs_sq / f_sq) > 0.1);
  TEST_MSG("|rhs|/|f| = %g", sqrt(rhs_sq / f_sq));
  for (int i = 0; i < 3; ++i) {
    TEST_CHECK(worst[i] < 1.0e-13);
    TEST_MSG(
      "%dx%dv %s: moment %d of the rhs at %g", cdim, vdim, is_tensor ? "tensor" : "ser", i, worst[i]
    );
  }

  gkyl_array_release(moms_rhs);
  gkyl_array_release(cflrate);
  gkyl_array_release(rhs);
  gkyl_dg_updater_lbo_vlasov_release(slvr);
  gkyl_array_release(prim_moms);
  gkyl_prim_lbo_calc_release(pcalc);
  gkyl_array_release(bcorr);
  gkyl_mom_calc_bcorr_release(bcalc);
  gkyl_array_release(moms);
  gkyl_mom_calc_release(mcalc);
  gkyl_mom_type_release(mtype);
  gkyl_proj_on_basis_release(proj_nu);
  gkyl_array_release(nu);
  gkyl_proj_on_basis_release(proj_f);
  gkyl_array_release(f);
  gkyl_array_release(hamil_inv);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vvm);
}

void
test_lbo_conservation_ser_hybrid()
{
  check_lbo_conservation(1, 2, false);
  check_lbo_conservation(1, 3, false);
  check_lbo_conservation(2, 3, false);
}

void
test_lbo_conservation_tensor_hybrid()
{
  check_lbo_conservation(1, 2, true);
  check_lbo_conservation(1, 3, true);
  check_lbo_conservation(2, 3, true);
}

TEST_LIST = {
  {"test_dg_lbo_vlasov_1x1v_p2_ho", test_dg_lbo_vlasov_1x1v_p2_ho},
  {"test_dg_lbo_vlasov_1x2v_p2_ho", test_dg_lbo_vlasov_1x2v_p2_ho},
  {"lbo_conservation_ser_hybrid", test_lbo_conservation_ser_hybrid},
  {"lbo_conservation_tensor_hybrid", test_lbo_conservation_tensor_hybrid},
#ifdef GKYL_HAVE_CUDA
  {"test_dg_lbo_vlasov_1x1v_p2_dev", test_dg_lbo_vlasov_1x1v_p2_dev},
  {"test_dg_lbo_vlasov_1x2v_p2_dev", test_dg_lbo_vlasov_1x2v_p2_dev},
#endif
  {NULL, NULL}
};
