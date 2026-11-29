#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_eqn_type.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>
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
eval_M2(double t, const double *xn, double *restrict fout, void *ctx)
{
  double T = 1.0;
  double x = xn[0];
  fout[0] = T;
}

void
eval_M1i_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.0;
}

void
eval_M1i_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.0;
  fout[1] = 0.5;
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
eval_M0_x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.1 + sin(xn[0]);
}

void
eval_M1i_1v_x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.5 * (sin(xn[0])); // 0.5;
}

void
eval_M2_x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double T = 1.0;
  double x = xn[0];
  fout[0] = T * (1.1 + sin(xn[0]));
}

// The relativistic LTE moments match the lab-frame density, momentum and energy (Landau
// matching), so a corrected distribution has the conserved moments of the Maxwell-Juttner
// distribution of its (uniform) target n, u, T/m in the exact (Synge) gas of the velocity
// dimension: N^0 = n W, int p f = n h W u and int (gamma - 1) f = tau of that state. The conserved
// densities {N^0, int p f, int gamma f} are the five moments.
static void
check_conserved_moments(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *vel_basis, const struct gkyl_basis *phase_basis,
  const struct gkyl_range *conf_range, const struct gkyl_range *conf_range_ext,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_vlasov_velocity_map *vel_map, const struct gkyl_array *hamil,
  const struct gkyl_array *distf, double n, const double *u, double T
)
{
  int vdim = vel_basis->ndim, nc = conf_basis->num_basis;
  struct gkyl_mom_type *five_t = gkyl_mom_vlasov_inew(&(struct gkyl_mom_vlasov_inp){
    .conf_basis = conf_basis,
    .phase_basis = phase_basis,
    .vel_range = vel_range,
    .vel_map = vel_map,
    .hamil_range = vel_range,
    .hamil = hamil,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = false,
  });
  gkyl_mom_calc *five_calc = gkyl_mom_calc_new(grid, five_t, false);
  struct gkyl_array *five = mkarr((vdim + 2) * nc, conf_range_ext->volume);
  gkyl_mom_calc_advance(five_calc, phase_range, conf_range, distf, five);

  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, vdim);
  double u3[3] = {0.0, 0.0, 0.0}, q[5];
  for (int d = 0; d < vdim; ++d) {
    u3[d] = u[d];
  }
  sr_euler_cons_vars(&eos, n, T, u3, q);

  double c0 = sqrt(pow(2.0, conf_basis->ndim));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *five_d = gkyl_array_cfetch(five, loc);
    double m0 = five_d[0] / c0, en = five_d[(vdim + 1) * nc] / c0;
    TEST_CHECK(gkyl_compare_double(m0, q[0], 1e-10));
    for (int d = 0; d < vdim; ++d) {
      TEST_CHECK(gkyl_compare_double(five_d[(1 + d) * nc] / c0, q[1 + d], 1e-10));
    }
    TEST_CHECK(gkyl_compare_double(en - m0, q[4], 1e-10));
    TEST_MSG(
      "cell %d: N^0 %.16e (%.16e), int (gamma - 1) f %.16e (%.16e)", iter.idx[0], m0, q[0], en - m0,
      q[4]
    );
  }

  gkyl_array_release(five);
  gkyl_mom_calc_release(five_calc);
  gkyl_mom_type_release(five_t);
}

void
test_1x1v(int poly_order)
{
  double lower[] = {0.1, -10.0}, upper[] = {1.0, 10.0};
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

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Create a copy for comparison
  struct gkyl_array *m0_corr, *m1i_corr, *m2_corr, *moms_corr;
  m0_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i_corr = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms_corr = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_1v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2, NULL);

  // create a copy for the correct intial value
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_corr);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i_corr);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_corr);
  gkyl_array_set_offset_range(moms_corr, 1.0, m0_corr, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m1i_corr, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m2_corr, (vdim + 1) * confBasis.num_basis, &confLocal);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);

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
  // Project LTE distribution function (and correct its density internally)
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_corr, distf);

  // Write the output
  char fname[1024];
  sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_uncorr_distf.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // Create a MJ with corrected moments
  struct gkyl_vlasov_lte_correct_inp inp_corr = {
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
    .max_iter = 100,
    .eps = 1e-12,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_mj = gkyl_vlasov_lte_correct_inew(&inp_corr);
  // Correct the other moments (V_drift, T/m)
  gkyl_vlasov_lte_correct_all_moments(corr_mj, distf, moms_corr, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_mj);
  check_conserved_moments(
    &grid, &confBasis, &velBasis, &basis, &confLocal, &confLocal_ext, &velLocal, &local, vel_map,
    hamil, distf, 1.0, (double[]){1.0}, 1.0
  );

  // Write the output
  sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_corr_distf.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // Correct the distribution function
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
  double p2_vals[] = {2.7288848843856450e-01,  2.7422055561365287e-16, 6.2288295255772196e-02,
                      1.9754155083860562e-17,  1.5560910603784118e-16, 2.1856558465696741e-03,
                      -8.3435133016746884e-18, 4.3079049025916231e-19};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[2]){1, 16}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      //printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(m0_corr);
  gkyl_array_release(m1i_corr);
  gkyl_array_release(m2_corr);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_1x1v_spatially_varied(int poly_order)
{
  double lower[] = {0.0, -10.0}, upper[] = {10.0, 10.0};
  int cells[] = {10, 32}; // 1001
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

  // basis functions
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

  // Create a copy for comparison
  struct gkyl_array *m0_corr, *m1i_corr, *m2_corr, *moms_corr;
  m0_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i_corr = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms_corr = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0_x, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_1v_x, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2_x, NULL);

  // create a copy for the correct intial value
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_corr);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i_corr);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_corr);
  gkyl_array_set_offset_range(moms_corr, 1.0, m0_corr, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m1i_corr, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m2_corr, (vdim + 1) * confBasis.num_basis, &confLocal);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);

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
  // Project LTE distribution function (and correct its density internally)
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_corr, distf);

  // Create a MJ with corrected moments
  struct gkyl_vlasov_lte_correct_inp inp_corr = {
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
    .max_iter = 100,
    .eps = 1e-12,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_mj = gkyl_vlasov_lte_correct_inew(&inp_corr);
  // Correct the other moments (V_drift, T/m)
  gkyl_vlasov_lte_correct_all_moments(corr_mj, distf, moms_corr, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_mj);

  // Write the output
  char fname[1024];
  sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // Correct the distribution function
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

  // Write the output (moments)
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_n_corr.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m0_corr,fname);
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_vb_corr.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m1i_corr,fname);
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_T_corr.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m2_corr,fname);

  // Write the output (moments)
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_n.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m0,fname);
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_vb.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m1i,fname);
  //sprintf(fname, "ctest_correct_mj_integrated_1x1v_p%d_x_T.gkyl", poly_order);
  //gkyl_grid_sub_array_write(&confGrid,&confLocal,0,m2,fname);

  // values to compare  at index (1, 17) [remember, lower-left index is (1,1)]
  double m0_vals[] = {2.2057459659974716e+00, 3.4938172762332936e-01, -2.4953670224477906e-02};
  double m1i_vals[] = {3.2505552369353341e-01, 1.7469086381166479e-01, -1.2476835112239079e-02};
  double m2_vals[] = {2.2057459659974712e+00, 3.4938172762332981e-01, -2.4953670224477753e-02};

  //const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[2]){1, 16}));
  const double *m0_fixed = gkyl_array_cfetch(m0, gkyl_range_idx(&confLocal_ext, (int[1]){1}));
  const double *m1i_fixed = gkyl_array_cfetch(m1i, gkyl_range_idx(&confLocal_ext, (int[1]){1}));
  const double *m2_fixed = gkyl_array_cfetch(m2, gkyl_range_idx(&confLocal_ext, (int[1]){1}));

  if (poly_order == 2) {
    for (int i = 0; i < confBasis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(m0_vals[i], m0_fixed[i], 1e-12));
      TEST_CHECK(gkyl_compare_double(m1i_vals[i], m1i_fixed[i], 1e-12));
      TEST_CHECK(gkyl_compare_double(m2_vals[i], m2_fixed[i], 1e-12));
    }
  }

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(m0_corr);
  gkyl_array_release(m1i_corr);
  gkyl_array_release(m2_corr);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_1x2v(int poly_order)
{
  double lower[] = {0.1, -10.0, -10.0}, upper[] = {1.0, 10.0, 10.0};
  int cells[] = {2, 32, 32};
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

  // Create a copy for comparison
  struct gkyl_array *m0_corr, *m1i_corr, *m2_corr, *moms_corr;
  m0_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i_corr = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms_corr = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_2v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2, NULL);

  // create a copy for the correct intial value
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_corr);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i_corr);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_corr);
  gkyl_array_set_offset_range(moms_corr, 1.0, m0_corr, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m1i_corr, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m2_corr, (vdim + 1) * confBasis.num_basis, &confLocal);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);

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
  // Project LTE distribution function (and correct its density internally)
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_corr, distf);

  // Create a MJ with corrected moments
  struct gkyl_vlasov_lte_correct_inp inp_corr = {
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
    .max_iter = 100,
    .eps = 1e-12,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_mj = gkyl_vlasov_lte_correct_inew(&inp_corr);
  // Correct the other moments (V_drift, T/m)
  gkyl_vlasov_lte_correct_all_moments(corr_mj, distf, moms_corr, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_mj);
  check_conserved_moments(
    &grid, &confBasis, &velBasis, &basis, &confLocal, &confLocal_ext, &velLocal, &local, vel_map,
    hamil, distf, 1.0, (double[]){1.0, 0.5}, 1.0
  );

  // Correct the distribution function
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

  // Write the output
  char fname[1024];
  sprintf(fname, "ctest_correct_mj_integrated_1x2v_p%d.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // values to compare  at index (1, 17) [remember, lower-left index is (1,1)]
  double p2_vals[] = {6.4013098192483464e-02,  3.5312351258536415e-17,  1.5425471728193040e-02,
                      9.7454687942604822e-03,  1.2131850754570536e-18,  1.0052620988959099e-18,
                      2.5133512881885425e-03,  -1.3023941063087739e-17, 6.3774829096760834e-04,
                      -4.0278707629623646e-04, -7.1785968620183538e-19, -5.9180503290906606e-19,
                      2.1521724197069979e-18,  3.7020446567108471e-18,  9.8288511010787320e-05,
                      -4.7341505369836744e-20, -1.0933313422363427e-04, 2.9613166432019627e-18,
                      1.6068470055530507e-18,  6.7307745412588977e-19};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[3]){1, 16, 16}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      // printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(m0_corr);
  gkyl_array_release(m1i_corr);
  gkyl_array_release(m2_corr);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

void
test_1x3v(int poly_order)
{
  double lower[] = {0.1, -10.0, -10.0, -10.0}, upper[] = {1.0, 10.0, 10.0, 10.0};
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

  // Create a copy for comparison
  struct gkyl_array *m0_corr, *m1i_corr, *m2_corr, *moms_corr;
  m0_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i_corr = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2_corr = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms_corr = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0, *m1i, *m2, *moms;
  m0 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  m1i = gkyl_array_new(GKYL_DOUBLE, vdim * confBasis.num_basis, confLocal_ext.volume);
  m2 = gkyl_array_new(GKYL_DOUBLE, confBasis.num_basis, confLocal_ext.volume);
  moms = gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M0, NULL);
  gkyl_proj_on_basis *proj_m1i =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, vdim, eval_M1i_3v, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_M2, NULL);

  // create a copy for the correct intial value
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_corr);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i_corr);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_corr);
  gkyl_array_set_offset_range(moms_corr, 1.0, m0_corr, 0 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m1i_corr, 1 * confBasis.num_basis, &confLocal);
  gkyl_array_set_offset_range(moms_corr, 1.0, m2_corr, (vdim + 1) * confBasis.num_basis, &confLocal);

  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0);
  gkyl_proj_on_basis_advance(proj_m1i, 0.0, &confLocal, m1i);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2);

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
  // Project LTE distribution function (and correct its density internally)
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_corr, distf);

  // Create a MJ with corrected moments
  struct gkyl_vlasov_lte_correct_inp inp_corr = {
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
    .max_iter = 100,
    .eps = 1e-12,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_mj = gkyl_vlasov_lte_correct_inew(&inp_corr);
  // Correct the other moments (V_drift, T/m)
  gkyl_vlasov_lte_correct_all_moments(corr_mj, distf, moms_corr, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_mj);
  check_conserved_moments(
    &grid, &confBasis, &velBasis, &basis, &confLocal, &confLocal_ext, &velLocal, &local, vel_map,
    hamil, distf, 1.0, (double[]){0.5, 0.25, -0.5}, 1.0
  );

  // Correct the distribution function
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

  // Write the output
  char fname[1024];
  sprintf(fname, "ctest_correct_mj_integrated_1x3v_p%d.gkyl", poly_order);
  // gkyl_grid_sub_array_write(&grid, &local, 0, distf, fname);

  // values to compare  at index (1, 17) [remember, lower-left index is (1,1)]
  double p2_vals[] = {2.3891842063825285e-02,  -9.7252681899850315e-18, 8.0420092224659841e-03,
                      6.0696881917776252e-03,  6.0395964275587750e-05,  -2.9707131377934941e-18,
                      -2.8417200632023593e-18, 2.3269602419779120e-03,  -2.3063024411979356e-19,
                      3.4398880797482587e-04,  3.5895136740795105e-04,  -5.4582305842525269e-18,
                      3.8944048633819499e-04,  -1.8104387313589893e-04, -9.4188383429007704e-04,
                      -9.4843839941665715e-19, -4.5939537074894942e-19, -3.5946777733736467e-19,
                      2.6747030477736997e-04,  -2.1653556239467216e-18, 7.5207329551836295e-19,
                      -4.8592675152328260e-19, 1.4994850631151762e-04,  2.6737192988714741e-22,
                      -3.3189004203111055e-05, 1.0075086447633206e-18,  6.0226851749685121e-05,
                      3.4574534358276924e-05,  6.8377801414576499e-19,  -3.6265897002636432e-04,
                      -2.8743465957299836e-04, -4.2368646823414421e-19, 7.9174181563469223e-20,
                      4.7508033971452497e-21,  2.9019282307919192e-19,  3.7343028500414708e-19,
                      -8.3715001181389315e-20, 1.9471277113326142e-19,  4.1679697019951880e-05,
                      -5.9496453572585931e-19, 2.4745401247424421e-05,  4.9865531475049117e-19,
                      4.1848425222843905e-19,  -1.1956410797590183e-04, -4.3250533396520593e-19,
                      -3.4233520995973737e-19, 1.2400081291380684e-19,  1.6718865750002208e-19};

  const double *fv = gkyl_array_cfetch(distf, gkyl_range_idx(&local_ext, (int[4]){1, 8, 8, 8}));

  if (poly_order == 2) {
    for (int i = 0; i < basis.num_basis; ++i) {
      TEST_CHECK(gkyl_compare_double(p2_vals[i], fv[i], 1e-12));
      // printf("p2_vals = %1.16e fv = %1.16e\n", p2_vals[i], fv[i]);
    }
  }

  // release memory for moment data object
  gkyl_array_release(m0);
  gkyl_array_release(m1i);
  gkyl_array_release(m2);
  gkyl_array_release(moms);
  gkyl_array_release(m0_corr);
  gkyl_array_release(m1i_corr);
  gkyl_array_release(m2_corr);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1i);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

// Target moments of a cell whose drift varies strongly across it: the stage-2 BGK target of the
// cell just downstream of the discontinuity in the 1x3v relativistic Sod shock, as matched to the
// number four-current and the rest-frame pressure (DG coefficients of n, u_x, u_y, u_z, T/m for
// p=2 in 1x). The Landau-matched iteration converges on it; with its slopes scaled by
// mj_fallback_slope it does not converge within 100 iterations.
static const double mj_fallback_target[15] = {2.06320760498451466e-01,  -5.46987598627980132e-02,
                                              7.24594823326405874e-02,  2.55979252925000109e-02,
                                              -1.39957476198517006e-01, 2.21202617756487557e-01,
                                              -1.74030772561605432e-17, 5.09906948417988900e-17,
                                              -9.08740454877392963e-17, 6.08168842274632045e-17,
                                              3.68874613371038098e-17,  8.49427149405520160e-18,
                                              1.10692016396860993e+00,  -3.94062410884381542e-02,
                                              7.17817100737195152e-02};

static const double mj_fallback_slope = 1.5;

// Two cells: a Maxwell-Juttner at rest that converges, next to the target above with its slopes
// scaled, that does not. The converged cell must keep its corrected distribution and the other must fall back
// to the projection of its target moments.
void
test_1x3v_fallback(bool use_last_converged)
{
  int poly_order = 2;
  double lower[] = {0.0, -20.0, -20.0, -20.0}, upper[] = {1.0, 20.0, 20.0, 20.0};
  int cells[] = {2, 16, 16, 16};
  int vdim = 3, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  double velLower[] = {lower[1], lower[2], lower[3]}, velUpper[] = {upper[1], upper[2], upper[3]};
  int confCells[] = {cells[0]};
  int velCells[] = {cells[1], cells[2], cells[3]};

  struct gkyl_rect_grid grid, confGrid, vel_grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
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

  int ghost[] = {confGhost[0], 0, 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int nc = confBasis.num_basis;
  int num_comp = vdim + 2;
  struct gkyl_array *moms_target = gkyl_array_new(GKYL_DOUBLE, num_comp * nc, confLocal_ext.volume);
  struct gkyl_array *moms = gkyl_array_new(GKYL_DOUBLE, num_comp * nc, confLocal_ext.volume);
  gkyl_array_clear(moms_target, 0.0);
  double *tg1 = gkyl_array_fetch(moms_target, gkyl_range_idx(&confLocal, (int[1]){1}));
  tg1[0 * nc] = 1.0 * sqrt(2.0); // n = 1, u = 0
  tg1[(num_comp - 1) * nc] = 1.0 * sqrt(2.0); // T/m = 1
  double *tg2 = gkyl_array_fetch(moms_target, gkyl_range_idx(&confLocal, (int[1]){2}));
  for (int k = 0; k < num_comp * nc; ++k) {
    tg2[k] = (k % nc == 0) ? mj_fallback_target[k] : mj_fallback_slope * mj_fallback_target[k];
  }

  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_SR, vel_map, hamil, gamma_inv, false
  );

  struct gkyl_array *distf = mkarr(basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_uncorrected = mkarr(basis.num_basis, local_ext.volume);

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
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &local, &confLocal, moms_target, distf);
  gkyl_array_copy(distf_uncorrected, distf);

  struct gkyl_vlasov_lte_correct_inp inp_corr = {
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
    .max_iter = 100,
    .eps = 1e-12,
    .use_last_converged = use_last_converged,
    .vel_map = vel_map,
  };
  gkyl_vlasov_lte_correct *corr_mj = gkyl_vlasov_lte_correct_inew(&inp_corr);
  struct gkyl_vlasov_lte_correct_status status =
    gkyl_vlasov_lte_correct_all_moments(corr_mj, distf, moms_target, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_mj);

  TEST_CHECK(status.iter_converged == 1);
  TEST_CHECK(status.num_iter == 100);
  TEST_CHECK(status.num_cells_dropped == 1);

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

  // The converged cell matches its target to the tolerance.
  const double *m1 = gkyl_array_cfetch(moms, gkyl_range_idx(&confLocal, (int[1]){1}));
  for (int c = 0; c < num_comp; ++c) {
    TEST_CHECK(gkyl_compare_double(m1[c * nc], tg1[c * nc], 1e-12));
  }
  // The reported errors are those of the returned distribution over both cells. The projection
  // rescales the dropped cell to its target density through weak products, which leaves 4e-3 of
  // it in this strongly varying cell.
  TEST_CHECK(status.error[0] < 1e-2);

  // The dropped cell is the projection of its target moments.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[0] != 2) {
      continue;
    }
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(distf, loc);
    const double *f_uncorrected = gkyl_array_cfetch(distf_uncorrected, loc);
    for (int k = 0; k < basis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare_double(f[k], f_uncorrected[k], 1e-15));
    }
  }
  // Its reported error is that of the uncorrected projection, well below the diverged iterate.
  TEST_CHECK(status.error[1] > 1e-3 && status.error[1] < 0.1);
  TEST_CHECK(status.error[num_comp - 1] > 1e-3 && status.error[num_comp - 1] < 0.1);

  gkyl_array_release(moms_target);
  gkyl_array_release(moms);
  gkyl_array_release(distf);
  gkyl_array_release(distf_uncorrected);
  gkyl_vlasov_lte_moments_release(lte_moms);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
}

// special note, the p1 basis does not function
void
test_correct_mj_integrated_1x1v_p2_ho()
{
  test_1x1v(2);
}
void
test_correct_mj_integrated_1x1v_p2_spatially_varied_ho()
{
  test_1x1v_spatially_varied(2);
}
void
test_correct_mj_integrated_1x2v_p2_ho()
{
  test_1x2v(2);
}
void
test_correct_mj_integrated_1x3v_fallback_keep_last_ho()
{
  test_1x3v_fallback(true);
}

void
test_correct_mj_integrated_1x3v_fallback_ho()
{
  test_1x3v_fallback(false);
}

void
test_correct_mj_integrated_1x3v_p2_ho()
{
  test_1x3v(2);
}

TEST_LIST = {
  {"test_correct_mj_integrated_1x1v_p2_ho", test_correct_mj_integrated_1x1v_p2_ho},
  {"test_correct_mj_integrated_1x1v_p2_spatially_varied_ho",
   test_correct_mj_integrated_1x1v_p2_spatially_varied_ho},
  {"test_correct_mj_integrated_1x2v_p2_ho", test_correct_mj_integrated_1x2v_p2_ho},
  {"test_correct_mj_integrated_1x3v_p2_ho", test_correct_mj_integrated_1x3v_p2_ho},
  {"test_correct_mj_integrated_1x3v_fallback_keep_last_ho",
   test_correct_mj_integrated_1x3v_fallback_keep_last_ho},
  {"test_correct_mj_integrated_1x3v_fallback_ho", test_correct_mj_integrated_1x3v_fallback_ho},
  {NULL, NULL}
};
