#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_eqn_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_util.h>
#include <math.h>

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
  fout[0] = 1.0;
}

void
eval_M1i_1v_no_drift(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.0;
}

void
eval_M2_1v_no_drift(double t, const double *xn, double *restrict fout, void *ctx)
{
  double T = 1.0;
  double x = xn[0];
  fout[0] = T;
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
  double T = 1.0;
  double x = xn[0];
  fout[0] = T;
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
  double T = 1.0;
  double x = xn[0];
  fout[0] = T;
}

void
eval_M1i_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5;
  fout[1] = 0.25;
  fout[2] = -0.5;
}

void
eval_M2_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double T = 1.0;
  double x = xn[0];
  fout[0] = T;
}

// The projection rescales to the density of the LTE moments, which for a relativistic species is
// that of the Maxwell-Juttner distribution with the lab-frame density, momentum and energy of the
// projection (Landau matching): it equals the target density n = 1 in every cell.
static void
check_landau_density(
  const struct gkyl_vlasov_lte_proj_on_basis_inp *inp, const struct gkyl_array *distf, int vdim
)
{
  struct gkyl_vlasov_lte_moments *lte_moms =
    gkyl_vlasov_lte_moments_inew(&(struct gkyl_vlasov_lte_moments_inp){
      .phase_grid = inp->phase_grid,
      .vel_grid = inp->vel_grid,
      .conf_basis = inp->conf_basis,
      .vel_basis = inp->vel_basis,
      .phase_basis = inp->phase_basis,
      .conf_range = inp->conf_range,
      .conf_range_ext = inp->conf_range_ext,
      .vel_range = inp->vel_range,
      .phase_range = inp->phase_range,
      .vel_map = inp->vel_map,
      .hamil_range = inp->hamil_range,
      .hamil = inp->hamil,
      .gamma_inv = inp->gamma_inv,
      .model_id = inp->model_id,
      .hamil_id = inp->hamil_id,
      .use_gpu = false,
    });
  int nc = inp->conf_basis->num_basis;
  struct gkyl_array *moms = mkarr((vdim + 2) * nc, inp->conf_range_ext->volume);
  gkyl_vlasov_lte_moments_advance(lte_moms, inp->phase_range, inp->conf_range, distf, moms);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, inp->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    const double *m = gkyl_array_cfetch(moms, gkyl_range_idx(inp->conf_range, iter.idx));
    TEST_CHECK(gkyl_compare_double(m[0] / sqrt(2.0), 1.0, 1e-12));
    TEST_MSG("cell %d: Landau density %.16e", iter.idx[0], m[0] / sqrt(2.0));
  }
  gkyl_array_release(moms);
  gkyl_vlasov_lte_moments_release(lte_moms);
}

void
test_1x1v_no_drift(int poly_order)
{
  double lower[] = {0.1, -15.0}, upper[] = {1.0, 15.0};
  int cells[] = {2, 32};
  int vdim = 1, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  double velLower[] = {lower[1]}, velUpper[] = {upper[1]};
  int confCells[] = {cells[0]};
  int velCells[] = {cells[1]};

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // create moment arrays
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  moms = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_1v_no_drift, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_1v_no_drift, NULL);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);
  gkyl_array_set_offset_range(moms, 1.0, m0, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m1i, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m2, (vdim + 1) * confBasis.num_basis, &confLocal);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_SR, vel_map, hamil, gamma_inv, false
  );

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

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
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms, distf);
  check_landau_density(&inp_lte, distf, vdim);

  // values to compare  at index (1, 17) [remember, lower-left index is (1,1)]
  double p1_vals[] = {
    5.3918752026566863e-01, -1.0910243387206232e-17, -6.0196985297046972e-02, 5.0006050167249552e-18
  };
  double p2_vals[] = {5.3922143701031633e-01, -9.6625223288531320e-18, -5.7898881215132203e-02,
                      7.8842251929957589e-18, 1.9166441863144966e-17,  -1.0173903909543560e-02,
                      1.7916734900988946e-17, 1.4245174569363429e-18};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[2]){1, 17}));

  if (poly_order == 1) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p1_vals[i], fv[i], 1e-12));
    }
  }

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
    }
  }

  // write distribution function to file
  char fname[1024];
  sprintf(fname, "ctest_proj_mj_on_basis_test_1x1v_p%d_no_drift.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_proj_mj_on_basis_1x1v_no_drift_p2_ho()
{
  test_1x1v_no_drift(2);
}

void
test_1x1v(int poly_order)
{
  double lower[] = {0.1, -15.0}, upper[] = {1.0, 15.0}; // +/- 15 on velocity
  int cells[] = {2, 32}; // default {2, 32}
  int vdim = 1, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  double velLower[] = {lower[1]}, velUpper[] = {upper[1]};
  int confCells[] = {cells[0]};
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

  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // create moment arrays
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  moms = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_1v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_1v, NULL);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);
  gkyl_array_set_offset_range(moms, 1.0, m0, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m1i, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m2, (vdim + 1) * confBasis.num_basis, &confLocal);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_SR, vel_map, hamil, gamma_inv, false
  );

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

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
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms, distf);
  check_landau_density(&inp_lte, distf, vdim);

  // test accuracy of the projection:
  struct gkyl_vlasov_lte_moments_inp inp_mom = {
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
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_moments *lte_moms = gkyl_vlasov_lte_moments_inew(&inp_mom);
  gkyl_vlasov_lte_moments_advance(lte_moms, &local, &confLocal, distf, moms);
  gkyl_array_set_offset_range(m0, 1.0, moms, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(m1i, 1.0, moms, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(m2, 1.0, moms, (vdim + 1) * confBasis.num_basis, &confLocal);

  // values to compare  at index (1, 17) [remember, lower-left index is (1,1)]
  double p2_vals[] = {5.9296922082307713e-01, 2.5706793616192666e-18,  7.1286042933224481e-03,
                      6.7947803807307582e-18, -1.6317326529249439e-16, -1.6063198887070095e-02,
                      1.7039991231144034e-17, 3.5705902671821808e-18};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[2]){1, 17}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      // printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // write distribution function to file
  char fname[1024];
  sprintf(fname, "ctest_proj_mj_on_basis_test_1x1v_p%d.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // release memory for moment data object
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

// special note, the p1 basis does not function
void
test_proj_mj_on_basis_1x1v_p2_ho()
{
  test_1x1v(2);
}

void
test_1x2v(int poly_order)
{
  double lower[] = {0.1, -15.0, -15.0}, upper[] = {1.0, 15.0, 15.0};
  int cells[] = {2, 16, 16};
  int vdim = 2, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  double velLower[] = {lower[1], lower[2]}, velUpper[] = {upper[1], upper[2]};
  int confCells[] = {cells[0]};
  int velCells[] = {cells[1], cells[2]};

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // velocity range
  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // create moment arrays
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  moms = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_2v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_2v, NULL);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);
  gkyl_array_set_offset_range(moms, 1.0, m0, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m1i, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m2, (vdim + 1) * confBasis.num_basis, &confLocal);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_SR, vel_map, hamil, gamma_inv, false
  );

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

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
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms, distf);
  check_landau_density(&inp_lte, distf, vdim);

  // values to compare  at index (1, 9, 9) [remember, lower-left index is (1,1,1)]
  double p2_vals[] = {1.6424182338499024e-01,  -1.3216812667852654e-17, -9.8243348319638629e-03,
                      -2.9710242471802116e-02, -5.4061371826949447e-19, -1.0733599938262205e-19,
                      8.6677628551505397e-03,  -3.6636205011675852e-17, -9.7423449334355147e-03,
                      -7.2666891841283218e-03, -7.6409913952677630e-19, 1.2744789231100928e-17,
                      -2.5151643473390081e-18, 2.1753894781410936e-17,  1.7491523512599327e-03,
                      -1.9860103155044817e-18, -4.1890420030986380e-04, -9.0694461976056904e-18,
                      -8.0674145060886297e-19, -2.5119229886229902e-19};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[3]){1, 9, 9}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      // printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // write distribution function to file
  char fname[1024];
  sprintf(fname, "ctest_proj_mj_on_basis_test_1x2v_p%d.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_proj_mj_on_basis_1x2v_p2_ho()
{
  test_1x2v(2);
}

void
test_1x3v(int poly_order)
{
  double lower[] = {0.1, -15.0, -15.0, -15.0}, upper[] = {1.0, 15.0, 15.0, 15.0};
  int cells[] = {2, 16, 16, 16};
  int vdim = 3, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  double velLower[] = {lower[1], lower[2], lower[3]}, velUpper[] = {upper[1], upper[2], upper[3]};
  int confCells[] = {cells[0]};
  int velCells[] = {cells[1], cells[2], cells[3]};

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
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // create moment arrays
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  m1i = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = mkarr(confBasis.num_basis, confLocal_ext.volume);
  moms = mkarr((vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_3v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_3v, NULL);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);
  gkyl_array_set_offset_range(moms, 1.0, m0, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m1i, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms, 1.0, m2, (vdim + 1) * confBasis.num_basis, &confLocal);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_SR, vel_map, hamil, gamma_inv, false
  );

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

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
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_extended_hamil_def = false,
    .use_gpu = false,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_lte);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms, distf);
  check_landau_density(&inp_lte, distf, vdim);

  // values to compare  at index (1, 9, 9, 9) [remember, lower-left index is (1,1,1,1)]
  double p2_vals[] = {2.2024826280810990e-02,  -5.7585257986038028e-19, -1.2979992376709940e-03,
                      -3.9719114777491578e-03, -1.1502585789191229e-02, 9.6538231439978135e-19,
                      2.3255718310281018e-19,  1.0409339927669374e-03,  3.0224505028929251e-19,
                      1.2889764468015151e-03,  2.6475189947851004e-03,  -1.0171224036243046e-17,
                      -1.3833388522002195e-03, -1.0487536261129565e-03, 1.6797445913362503e-03,
                      -4.7439211507824423e-22, -1.2202512172736780e-19, -3.4405251238713476e-20,
                      -8.4377869555024348e-04, 1.7043630674973837e-18,  -5.1120164230690626e-19,
                      3.2078676799687588e-18,  2.6611224439149493e-04,  -2.0431667893444196e-19,
                      -2.0863189262946319e-05, 6.4943403581823294e-18,  7.3848970547305427e-04,
                      4.9391968593352406e-04,  -3.0961814897529016e-21, -3.7639447988996869e-04,
                      -5.6151940470696414e-04, 4.4239812126439661e-20,  -7.4208252781448176e-20,
                      -2.5655867489122597e-20, -2.5088517627538505e-20, -9.3864735317214127e-19,
                      -2.1880628035206815e-19, -1.8002635392548515e-18, -1.4267524469424104e-04,
                      -9.5304190830251507e-20, 3.8875243544493007e-05,  -5.6119389195775625e-20,
                      6.7265177492001876e-20,  2.5037031383846864e-04,  2.2687141230460848e-19,
                      -1.5325371852125174e-19, -3.0594068395823461e-20, 6.1251737580536885e-20};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[4]){1, 9, 9, 9}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      // printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // write distribution function to file
  char fname[1024];
  sprintf(fname, "ctest_proj_mj_on_basis_test_1x3v_p%d.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_proj_mj_on_basis_1x3v_p2_ho()
{
  test_1x3v(2);
}

TEST_LIST = {
  {"test_proj_mj_on_basis_1x1v_no_drift_p2_ho", test_proj_mj_on_basis_1x1v_no_drift_p2_ho},
  {"test_proj_mj_on_basis_1x1v_p2_ho", test_proj_mj_on_basis_1x1v_p2_ho},
  {"test_proj_mj_on_basis_1x2v_p2_ho", test_proj_mj_on_basis_1x2v_p2_ho},
  {"test_proj_mj_on_basis_1x3v_p2_ho", test_proj_mj_on_basis_1x3v_p2_ho},
  {NULL, NULL}
};
