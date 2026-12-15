#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_util.h>

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

void
eval_M0(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.25;
}

void
eval_M1i_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5;
}

void
eval_M2_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double n = 1.0, vth2 = 1.0, ux = 0.5;
  double x = xn[0];
  fout[0] = n * vth2 + n * ux * ux;
}

void
eval_udrift_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5;
}

void
eval_vtsq_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vtsq = 1.0;
  fout[0] = vtsq;
}

void
eval_M1i_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5;
  fout[1] = 0.25;
}

void
eval_M2_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double n = 1.0, vth2 = 1.0, ux = 0.5, uy = 0.25;
  double x = xn[0];
  fout[0] = 2 * n * vth2 + n * (ux * ux + uy * uy);
}

void
eval_udrift_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5;
  fout[1] = 0.25;
}

void
eval_vtsq_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vtsq = 1.0;
  fout[0] = vtsq;
}

void
test_1x1v(int poly_order, bool use_gpu)
{
  double lower[] = {0.1, -6.0}, upper[] = {1.0, 6.0};
  int cells[] = {2, 32};
  int vdim = 1, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};
  double velLower[] = {lower[1]}, velUpper[] = {upper[1]};
  int velCells[] = {cells[1]};

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);

  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // velocity range
  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  if (poly_order == 1) {
    // Serendipity p=1 is the hybrid: p=1 conf x p=2 Serendipity velocity basis.
    gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
    gkyl_cart_modal_serendip(&velBasis, vdim, 2);
  } else {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
    gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // create moment arrays
  struct gkyl_array *m0, *m1i, *m2, *moms, *moms_diag;
  m0 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  moms = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);
  moms_diag = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_1v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_1v, NULL);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);

  // Projection routine expects all the moments in a single array.
  gkyl_array_set_offset(moms, 1., m0, 0);
  gkyl_array_set_offset(moms, 1., m1i, confBasis.num_basis);
  gkyl_array_set_offset(moms, 1., m2, (vdim + 1) * confBasis.num_basis);

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

  struct gkyl_array *hamil;
  struct gkyl_array *gamma_inv;
  hamil = mkarr(velBasis.num_basis, velLocal.volume);
  gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, false
  );

  // projection updater to compute LTE distribution
  struct gkyl_vlasov_lte_proj_on_basis_inp inp_lte = {
    .phase_grid = &grid,
    .vel_grid = &vel_grid,
    .conf_basis = &confBasis,
    .vel_basis = &velBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .phase_range = &local,
    .hamil = hamil,
    .hamil_range = &velLocal,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms, distf);

  // Compute the moments of our corrected distribution function
  struct gkyl_vlasov_lte_moments_inp inp_mom = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .phase_range = &local,
    .hamil = hamil,
    .hamil_range = &velLocal,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_moments *lte_moms = gkyl_vlasov_lte_moments_inew(&inp_mom);

  // correction updater
  struct gkyl_vlasov_lte_correct_inp inp = {
    .phase_grid = &grid,
    .vel_grid = &vel_grid,
    .conf_basis = &confBasis,
    .vel_basis = &velBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .phase_range = &local,
    .hamil = hamil,
    .hamil_range = &velLocal,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .max_iter = 100,
    .eps = 1e-12,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_lte = gkyl_vlasov_lte_correct_inew(&inp);

  // write distribution function to file
  char fname[1024];
  sprintf(fname, "ctest_correct_maxwellian_test_1x1v_p%d_corr_m0.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // Moments computed from *only* density-corrected LTE distribution function
  gkyl_vlasov_lte_moments_advance(lte_moms, &local, &confLocal, distf, moms_diag);
  struct gkyl_array *m0_n_corr_only, *m1i_n_corr_only, *m2_n_corr_only;
  m0_n_corr_only = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i_n_corr_only = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_n_corr_only = mkarr(confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_set_offset_range(m0_n_corr_only, 1.0, moms, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(m1i_n_corr_only, 1.0, moms, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(
    m2_n_corr_only, 1.0, moms, (vdim + 1) * confBasis.num_basis, &confLocal
  );

  struct gkyl_vlasov_lte_correct_status stat_corr =
    gkyl_vlasov_lte_correct_all_moments(corr_lte, distf, moms, &local, &confLocal);

  // Moments computed from all-moment-corrected LTE distribution function
  gkyl_vlasov_lte_moments_advance(lte_moms, &local, &confLocal, distf, moms);
  struct gkyl_array *m0_corr, *m1i_corr, *m2_corr;
  m0_corr = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i_corr = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_corr = mkarr(confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_set_offset_range(m0_corr, 1.0, moms, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(m1i_corr, 1.0, moms, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(m2_corr, 1.0, moms, (vdim + 1) * confBasis.num_basis, &confLocal);

  // write distribution function to file
  sprintf(fname, "ctest_correct_maxwellian_test_1x1v_p%d_corr_all_moms.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // Compare m0 to the computed m0 (density correction only)
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *n0 = gkyl_array_cfetch(m0, gkyl_range_idx(&confLocal, iter.idx));
    const double *nr = gkyl_array_cfetch(m0_n_corr_only, gkyl_range_idx(&confLocal, iter.idx));

    for (int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare_double(n0[k], nr[k], 1e-14));
    }
  }

  // Compare m0, m1i, m2 to the computed m0, m1i, m2 (all corrections)
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *n0 = gkyl_array_cfetch(m0, gkyl_range_idx(&confLocal, iter.idx));
    const double *vb0 = gkyl_array_cfetch(m1i, gkyl_range_idx(&confLocal, iter.idx));
    const double *T0 = gkyl_array_cfetch(m2, gkyl_range_idx(&confLocal, iter.idx));
    const double *nr = gkyl_array_cfetch(m0_corr, gkyl_range_idx(&confLocal, iter.idx));
    const double *vbr = gkyl_array_cfetch(m1i_corr, gkyl_range_idx(&confLocal, iter.idx));
    const double *Tr = gkyl_array_cfetch(m2_corr, gkyl_range_idx(&confLocal, iter.idx));

    for (int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare_double(n0[k], nr[k], 1e-14));
      TEST_CHECK(gkyl_compare_double(vb0[k], vbr[k], 1e-14));
      TEST_CHECK(gkyl_compare_double(T0[k], Tr[k], 1e-14));
    }
  }

  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);

  gkyl_array_release(m0_corr);
  gkyl_array_release(m1i_corr);
  gkyl_array_release(m2_corr);
  gkyl_array_release(m0_n_corr_only);
  gkyl_array_release(m1i_n_corr_only);
  gkyl_array_release(m2_n_corr_only);
  gkyl_array_release(moms_diag);

  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);

  gkyl_array_release(distf);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_vlasov_lte_correct_release(corr_lte);
  gkyl_vlasov_lte_moments_release(lte_moms);
}

void
test_correct_maxwellian_1x1v_p1_ho()
{
  test_1x1v(1, false);
}
void
test_correct_maxwellian_1x1v_p2_ho()
{
  test_1x1v(2, false);
}

// Density correction at polynomial order 1 in one cell (1x1v, x in [0, 1]): project the LTE state
// with density n_proj and temperature T_proj at the nodes x = -+1/sqrt(3) of the cell (at rest),
// then correct its density to the target with density n_target and temperature T_target there.
// Returns the densities of f at the nodes before and after the correction.
static void
correct_density_1x1v_p1(
  const double n_proj[2], const double T_proj[2], const double n_target[2],
  const double T_target[2], double n_before[2], double n_after[2]
)
{
  int poly_order = 1, vdim = 1, cdim = 1;
  double lower[] = {0.0, -6.0}, upper[] = {1.0, 6.0};
  int cells[] = {1, 32};
  struct gkyl_rect_grid grid, confGrid, vel_grid;
  gkyl_rect_grid_init(&grid, cdim + vdim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, &lower[1], &upper[1], &cells[1]);

  // Serendipity p=1 is the hybrid: p=1 conf x p=2 Serendipity velocity basis.
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, 2);

  int velGhost[] = {0}, confGhost[] = {1}, ghost[] = {1, 0};
  struct gkyl_range velLocal, velLocal_ext, confLocal, confLocal_ext, local, local_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, false
  );

  // Node values v(-1/sqrt(3)), v(1/sqrt(3)) of the orthonormal p = 1 basis: c0 = (v0 + v1)/sqrt(2),
  // c1 = (v1 - v0)/sqrt(2).
  int nc = confBasis.num_basis, idx[] = {1};
  struct gkyl_array *moms_proj = mkarr((vdim + 2) * nc, confLocal_ext.volume);
  struct gkyl_array *moms_target = mkarr((vdim + 2) * nc, confLocal_ext.volume);
  struct gkyl_array *moms_out = mkarr((vdim + 2) * nc, confLocal_ext.volume);
  long cloc = gkyl_range_idx(&confLocal, idx);
  double *mp = gkyl_array_fetch(moms_proj, cloc), *mt = gkyl_array_fetch(moms_target, cloc);
  mp[0] = (n_proj[0] + n_proj[1]) / sqrt(2.0);
  mp[1] = (n_proj[1] - n_proj[0]) / sqrt(2.0);
  mp[(vdim + 1) * nc] = (T_proj[0] + T_proj[1]) / sqrt(2.0);
  mp[(vdim + 1) * nc + 1] = (T_proj[1] - T_proj[0]) / sqrt(2.0);
  mt[0] = (n_target[0] + n_target[1]) / sqrt(2.0);
  mt[1] = (n_target[1] - n_target[0]) / sqrt(2.0);
  mt[(vdim + 1) * nc] = (T_target[0] + T_target[1]) / sqrt(2.0);
  mt[(vdim + 1) * nc + 1] = (T_target[1] - T_target[0]) / sqrt(2.0);

  struct gkyl_vlasov_lte_proj_on_basis_inp inp_lte = {
    .phase_grid = &grid,
    .vel_grid = &vel_grid,
    .conf_basis = &confBasis,
    .vel_basis = &velBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .phase_range = &local,
    .hamil = hamil,
    .hamil_range = &velLocal,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  struct gkyl_vlasov_lte_moments_inp inp_mom = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .phase_range = &local,
    .hamil = hamil,
    .hamil_range = &velLocal,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_moments *lte_moms = gkyl_vlasov_lte_moments_inew(&inp_mom);

  struct gkyl_array *distf = mkarr(basis.num_basis, local_ext.volume);
  const double *mo = gkyl_array_cfetch(moms_out, cloc);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_proj, distf);
  gkyl_vlasov_lte_moments_advance(lte_moms, &local, &confLocal, distf, moms_out);
  n_before[0] = (mo[0] - mo[1]) / sqrt(2.0);
  n_before[1] = (mo[0] + mo[1]) / sqrt(2.0);
  gkyl_vlasov_lte_correct_density(lte_moms, &local, &confLocal, moms_target, distf);
  gkyl_vlasov_lte_moments_advance(lte_moms, &local, &confLocal, distf, moms_out);
  n_after[0] = (mo[0] - mo[1]) / sqrt(2.0);
  n_after[1] = (mo[0] + mo[1]) / sqrt(2.0);

  gkyl_array_release(distf);
  gkyl_array_release(moms_proj);
  gkyl_array_release(moms_target);
  gkyl_array_release(moms_out);
  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_vlasov_lte_moments_release(lte_moms);
}

// The density correction at polynomial order 1 matches the target density at each
// configuration-space Gauss-Legendre node, also when the density of f is negative at a cell vertex
// (where a weak division would fall back to the cell averages and keep only the average).
void
test_correct_density_vertex_1x1v_p1()
{
  // Density 1 and 0.1 at the nodes (negative at the vertex x = 1), T/m = 1; target n = 1.
  double n_proj[] = {1.0, 0.1}, T[] = {1.0, 1.0}, n_target[] = {1.0, 1.0};
  TEST_CHECK(0.5 * (n_proj[0] + n_proj[1]) + 1.5 * (n_proj[1] - n_proj[0]) < 0.0);
  double n_before[2], n_after[2];
  correct_density_1x1v_p1(n_proj, T, n_target, T, n_before, n_after);
  for (int k = 0; k < 2; ++k) {
    TEST_CHECK(gkyl_compare_double(n_before[k], n_proj[k], 1e-12));
    TEST_CHECK(gkyl_compare_double(n_after[k], 1.0, 1e-12));
    TEST_MSG("density at node %d: %.16e", k, n_after[k]);
  }
}

#ifdef GKYL_HAVE_CUDA

// Density, drift velocity and T/m that vary across the domain.
static void
eval_lte_moms_vary_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.0 + 0.3 * x;
  fout[1] = 0.5 - 0.2 * x;
  fout[2] = 1.0 + 0.2 * x;
}

// The projection of the LTE distribution and the correction of its moments in a range other than
// that of the updaters (the ghost cells of the upper edge), on the device against the host: the
// cells of the range take the host values, and every cell outside the range keeps the value it
// had (the distribution of the interior, projected and corrected before).
static void
test_sub_range_dev_1x1v(int poly_order)
{
  double lower[] = {0.1, -8.0}, upper[] = {1.0, 8.0};
  int cells[] = {6, 32};
  int vdim = 1, cdim = 1, ndim = 2;

  struct gkyl_rect_grid grid, conf_grid, vel_grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, &lower[1], &upper[1], &cells[1]);

  struct gkyl_basis basis, conf_basis, vel_basis;
  if (poly_order == 1) {
    gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
    gkyl_cart_modal_serendip(&vel_basis, vdim, 2);
  } else {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
    gkyl_cart_modal_serendip(&vel_basis, vdim, poly_order);
  }
  gkyl_cart_modal_serendip(&conf_basis, cdim, poly_order);

  int vel_ghost[] = {0}, conf_ghost[] = {1}, ghost[] = {1, 0};
  struct gkyl_range vel_local, vel_local_ext, conf_local, conf_local_ext, local, local_ext;
  gkyl_create_grid_ranges(&vel_grid, vel_ghost, &vel_local_ext, &vel_local);
  gkyl_create_grid_ranges(&conf_grid, conf_ghost, &conf_local_ext, &conf_local);
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_range skin, ghost_r, conf_skin, conf_ghost_r;
  gkyl_skin_ghost_ranges(&skin, &ghost_r, 0, GKYL_UPPER_EDGE, &local_ext, ghost);
  gkyl_skin_ghost_ranges(&conf_skin, &conf_ghost_r, 0, GKYL_UPPER_EDGE, &conf_local_ext, conf_ghost);

  // LTE moments (n, V_drift, T/m) in every cell, the ghost cells included.
  struct gkyl_array *moms_ho = mkarr((vdim + 2) * conf_basis.num_basis, conf_local_ext.volume);
  gkyl_proj_on_basis *proj_moms = gkyl_proj_on_basis_new(
    &conf_grid, &conf_basis, poly_order + 1, vdim + 2, eval_lte_moms_vary_1v, NULL
  );
  gkyl_proj_on_basis_advance(proj_moms, 0.0, &conf_local_ext, moms_ho);
  gkyl_proj_on_basis_release(proj_moms);
  struct gkyl_array *moms_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, moms_ho->ncomp, moms_ho->size);
  gkyl_array_copy(moms_dev, moms_ho);

  struct gkyl_array *f[2], *hamil[2], *gamma_inv[2];
  struct gkyl_vlasov_velocity_map *vel_map[2];
  gkyl_vlasov_lte_proj_on_basis *proj_lte[2];
  gkyl_vlasov_lte_correct *corr_lte[2];
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  for (int g = 0; g < 2; ++g) {
    bool use_gpu = g == 1;
    f[g] = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume) :
                     mkarr(basis.num_basis, local_ext.volume);
    hamil[g] = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, vel_basis.num_basis, vel_local.volume) :
                         mkarr(vel_basis.num_basis, vel_local.volume);
    gamma_inv[g] = use_gpu ?
                     gkyl_array_cu_dev_new(GKYL_DOUBLE, vel_basis.num_basis, vel_local.volume) :
                     mkarr(vel_basis.num_basis, vel_local.volume);
    vel_map[g] =
      gkyl_vlasov_velocity_map_new(&vel_grid, &vel_local, &vel_basis, inp_vmap, false, use_gpu);
    gkyl_dg_vlasov_calc_hamil(
      &vel_grid, &vel_basis, &vel_local, GKYL_MODEL_DEFAULT, vel_map[g], hamil[g], gamma_inv[g],
      use_gpu
    );
    struct gkyl_vlasov_lte_correct_inp inp = {
      .phase_grid = &grid,
      .vel_grid = &vel_grid,
      .conf_basis = &conf_basis,
      .vel_basis = &vel_basis,
      .phase_basis = &basis,
      .conf_range = &conf_local,
      .conf_range_ext = &conf_local_ext,
      .vel_range = &vel_local,
      .phase_range = &local,
      .hamil = hamil[g],
      .hamil_range = &vel_local,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
      .use_extended_hamil_def = false,
      .use_gpu = use_gpu,
      .max_iter = 100,
      .eps = 1e-12,
      .vel_map = vel_map[g],
    };
    corr_lte[g] = gkyl_vlasov_lte_correct_inew(&inp);
    struct gkyl_vlasov_lte_proj_on_basis_inp inp_lte = {
      .phase_grid = &grid,
      .vel_grid = &vel_grid,
      .conf_basis = &conf_basis,
      .vel_basis = &vel_basis,
      .phase_basis = &basis,
      .conf_range = &conf_local,
      .conf_range_ext = &conf_local_ext,
      .vel_range = &vel_local,
      .phase_range = &local,
      .hamil = hamil[g],
      .hamil_range = &vel_local,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
      .use_extended_hamil_def = false,
      .use_gpu = use_gpu,
      .vel_map = vel_map[g],
    };
    proj_lte[g] = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  }

  // The interior, then the ghost cells of the upper edge, on the host and on the device; the
  // device distribution is saved between the two.
  struct gkyl_array *f_dev_interior = mkarr(basis.num_basis, local_ext.volume);
  struct gkyl_array *f_dev_final = mkarr(basis.num_basis, local_ext.volume);
  for (int g = 0; g < 2; ++g) {
    const struct gkyl_array *moms = g == 1 ? moms_dev : moms_ho;
    gkyl_vlasov_lte_proj_on_basis_advance(proj_lte[g], &local, &conf_local, moms, f[g]);
    gkyl_vlasov_lte_correct_all_moments(corr_lte[g], f[g], moms, &local, &conf_local);
    if (g == 1) {
      gkyl_array_copy(f_dev_interior, f[g]);
    }
    gkyl_vlasov_lte_proj_on_basis_advance(proj_lte[g], &ghost_r, &conf_ghost_r, moms, f[g]);
    gkyl_vlasov_lte_correct_all_moments(corr_lte[g], f[g], moms, &ghost_r, &conf_ghost_r);
  }
  gkyl_array_copy(f_dev_final, f[1]);

  double f_max = 0.0, err_interior = 0.0, err_ghost = 0.0, ghost_max = 0.0;
  long num_changed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *f_ho = gkyl_array_cfetch(f[0], loc);
    const double *f_before = gkyl_array_cfetch(f_dev_interior, loc);
    const double *f_after = gkyl_array_cfetch(f_dev_final, loc);
    bool in_ghost = iter.idx[0] > local.upper[0];
    bool in_interior = iter.idx[0] >= local.lower[0] && iter.idx[0] <= local.upper[0];
    for (int k = 0; k < basis.num_basis; ++k) {
      if (in_ghost) {
        ghost_max = fmax(ghost_max, fabs(f_ho[k]));
        err_ghost = fmax(err_ghost, fabs(f_after[k] - f_ho[k]));
      } else {
        // every cell outside the range keeps its value
        num_changed += f_after[k] != f_before[k] ? 1 : 0;
      }
      if (in_interior) {
        f_max = fmax(f_max, fabs(f_ho[k]));
        err_interior = fmax(err_interior, fabs(f_after[k] - f_ho[k]));
      }
    }
  }
  TEST_CHECK(num_changed == 0);
  TEST_MSG("p%d: %ld coefficients outside the ghost range changed", poly_order, num_changed);
  TEST_CHECK(f_max > 0.1 && err_interior < 1.0e-11 * f_max);
  TEST_MSG("p%d: interior, device - host %.3e of %.3e", poly_order, err_interior, f_max);
  TEST_CHECK(ghost_max > 0.1 && err_ghost < 1.0e-11 * ghost_max);
  TEST_MSG("p%d: ghost cells, device - host %.3e of %.3e", poly_order, err_ghost, ghost_max);

  for (int g = 0; g < 2; ++g) {
    gkyl_vlasov_lte_proj_on_basis_release(proj_lte[g]);
    gkyl_vlasov_lte_correct_release(corr_lte[g]);
    gkyl_vlasov_velocity_map_release(vel_map[g]);
    gkyl_array_release(f[g]);
    gkyl_array_release(hamil[g]);
    gkyl_array_release(gamma_inv[g]);
  }
  gkyl_array_release(f_dev_interior);
  gkyl_array_release(f_dev_final);
  gkyl_array_release(moms_ho);
  gkyl_array_release(moms_dev);
}

void
test_sub_range_dev()
{
  test_sub_range_dev_1x1v(1);
  test_sub_range_dev_1x1v(2);
}

#endif

TEST_LIST = {
  {"test_correct_maxwellian_1x1v_p1_ho", test_correct_maxwellian_1x1v_p1_ho},
  {"test_correct_maxwellian_1x1v_p2_ho", test_correct_maxwellian_1x1v_p2_ho},
  {"test_correct_density_vertex_1x1v_p1", test_correct_density_vertex_1x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"test_sub_range_dev", test_sub_range_dev},
#endif
  {NULL, NULL}
};
