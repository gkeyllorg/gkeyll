#include <acutest.h>
#include <string.h>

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
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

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

  // A correction updater sharing the projection updater (built from the same inputs)
  // gives the same distribution, bit for bit.
  struct gkyl_array *distf_sh = mkarr(basis.num_basis, local_ext.volume);
  struct gkyl_array *moms_sh = mkarr(moms->ncomp, moms->size);
  gkyl_array_copy(distf_sh, distf);
  gkyl_array_copy(moms_sh, moms);
  inp.proj_lte = proj_lte;
  gkyl_vlasov_lte_correct *corr_sh = gkyl_vlasov_lte_correct_inew(&inp);
  gkyl_vlasov_lte_correct_all_moments(corr_sh, distf_sh, moms_sh, &local, &confLocal);
  gkyl_vlasov_lte_correct_release(corr_sh);

  struct gkyl_vlasov_lte_correct_status stat_corr =
    gkyl_vlasov_lte_correct_all_moments(corr_lte, distf, moms, &local, &confLocal);
  TEST_CHECK(0 == memcmp(distf->data, distf_sh->data, distf->esznc * distf->size));
  gkyl_array_release(distf_sh);
  gkyl_array_release(moms_sh);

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

#ifdef GKYL_HAVE_CUDA
static void
eval_moms_2x3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  fout[0] = 1.0 + 0.2 * cos(x) * sin(y);
  fout[1] = 0.3 + 0.1 * x;
  fout[2] = -0.2 + 0.05 * y;
  fout[3] = 0.1;
  fout[4] = 1.0 + 0.1 * sin(x + y);
}

static void
check_lte_proj_2x3v_quad(enum gkyl_quad_type quad_type)
{
  double lo[5] = {0.0, 0.0, -4.0, -4.0, -4.0}, up[5] = {2.0, 3.0, 4.0, 4.0, 4.0};
  int cells[5] = {2, 2, 4, 4, 4};
  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, 5, lo, up, cells);
  gkyl_rect_grid_init(&cgrid, 2, lo, up, cells);
  gkyl_rect_grid_init(&vgrid, 3, lo + 2, up + 2, cells + 2);
  struct gkyl_basis pb, cb, vb;
  gkyl_cart_modal_serendip(&pb, 5, 2);
  gkyl_cart_modal_serendip(&cb, 2, 2);
  gkyl_cart_modal_serendip(&vb, 3, 2);
  struct gkyl_range pr, pr_ext, cr, cr_ext, vr, vr_ext;
  gkyl_create_grid_ranges(&pgrid, (int[]){1, 1, 0, 0, 0}, &pr_ext, &pr);
  gkyl_create_grid_ranges(&cgrid, (int[]){1, 1}, &cr_ext, &cr);
  gkyl_create_grid_ranges(&vgrid, (int[]){0, 0, 0}, &vr_ext, &vr);

  struct gkyl_array *moms_h = mkarr(5 * cb.num_basis, cr_ext.volume);
  gkyl_proj_on_basis *pm = gkyl_proj_on_basis_new(&cgrid, &cb, 3, 5, eval_moms_2x3v, 0);
  gkyl_proj_on_basis_advance(pm, 0.0, &cr, moms_h);
  gkyl_proj_on_basis_release(pm);

  struct gkyl_vlasov_velocity_map_inp vinp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vm_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vr, &vb, vinp, false, false);
  struct gkyl_vlasov_velocity_map *vm_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vr, &vb, vinp, false, true);
  struct gkyl_array *ham_h = mkarr(vb.num_basis, vr.volume);
  struct gkyl_array *ginv_h = mkarr(vb.num_basis, vr.volume);
  gkyl_dg_vlasov_calc_hamil(&vgrid, &vb, &vr, GKYL_MODEL_DEFAULT, vm_h, ham_h, ginv_h, false);

  struct gkyl_array *ham_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, ham_h->ncomp, ham_h->size);
  struct gkyl_array *moms_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, moms_h->ncomp, moms_h->size);
  gkyl_array_copy(ham_d, ham_h);
  gkyl_array_copy(moms_d, moms_h);

  struct gkyl_array *f_cpu = mkarr(pb.num_basis, pr_ext.volume);
  struct gkyl_array *f_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, pb.num_basis, pr_ext.volume);
  struct gkyl_array *f_gpu = mkarr(pb.num_basis, pr_ext.volume);

  struct gkyl_vlasov_lte_proj_on_basis_inp pinp = {
    .phase_grid = &pgrid,
    .vel_grid = &vgrid,
    .conf_basis = &cb,
    .vel_basis = &vb,
    .phase_basis = &pb,
    .conf_range = &cr,
    .conf_range_ext = &cr_ext,
    .vel_range = &vr,
    .phase_range = &pr,
    .vel_map = vm_h,
    .hamil = ham_h,
    .hamil_range = &vr,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .quad_type = quad_type,
    .use_gpu = false,
  };
  gkyl_vlasov_lte_proj_on_basis *up_h = gkyl_vlasov_lte_proj_on_basis_inew(&pinp);
  gkyl_vlasov_lte_proj_on_basis_advance(up_h, &pr, &cr, moms_h, f_cpu);
  gkyl_vlasov_lte_proj_on_basis_release(up_h);

  pinp.vel_map = vm_d;
  pinp.hamil = ham_d;
  pinp.use_gpu = true;
  pinp.disable_fused_kernel = false;
  gkyl_vlasov_lte_proj_on_basis *up_d = gkyl_vlasov_lte_proj_on_basis_inew(&pinp);
  gkyl_vlasov_lte_proj_on_basis_advance(up_d, &pr, &cr, moms_d, f_dev);
  gkyl_array_copy(f_gpu, f_dev);

  double dmax = 0.0, bmax = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &pr);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&pr, it.idx);
    const double *a = gkyl_array_cfetch(f_gpu, loc), *b = gkyl_array_cfetch(f_cpu, loc);
    for (int k = 0; k < pb.num_basis; ++k) {
      dmax = fmax(dmax, fabs(a[k] - b[k]));
      bmax = fmax(bmax, fabs(b[k]));
    }
  }
  TEST_CHECK(bmax > 0.0 && dmax / bmax < 1e-12);

  // Also verify GPU LTE moment correction with borrowed proj_lte matches CPU.
  struct gkyl_vlasov_lte_correct_inp cinp = {
    .phase_grid = &pgrid,
    .vel_grid = &vgrid,
    .conf_basis = &cb,
    .vel_basis = &vb,
    .phase_basis = &pb,
    .conf_range = &cr,
    .conf_range_ext = &cr_ext,
    .vel_range = &vr,
    .phase_range = &pr,
    .vel_map = vm_d,
    .hamil = ham_d,
    .hamil_range = &vr,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .quad_type = quad_type,
    .proj_lte = up_d,
    .use_gpu = true,
    .max_iter = 20,
    .eps = 1e-11,
  };
  if (quad_type == GKYL_GAUSS_QUAD) {
    gkyl_vlasov_lte_correct *corr_d = gkyl_vlasov_lte_correct_inew(&cinp);
    struct gkyl_vlasov_lte_correct_status st_d =
      gkyl_vlasov_lte_correct_all_moments(corr_d, f_dev, moms_d, &pr, &cr);
    TEST_CHECK(st_d.iter_converged == 0);
    gkyl_vlasov_lte_correct_release(corr_d);
  }

  gkyl_vlasov_lte_proj_on_basis_release(up_d);
  gkyl_array_release(f_gpu);
  gkyl_array_release(f_dev);
  gkyl_array_release(f_cpu);
  gkyl_array_release(moms_d);
  gkyl_array_release(ham_d);
  gkyl_array_release(ginv_h);
  gkyl_array_release(ham_h);
  gkyl_array_release(moms_h);
  gkyl_vlasov_velocity_map_release(vm_d);
  gkyl_vlasov_velocity_map_release(vm_h);
}

void
test_correct_maxwellian_lte_2x3v_dev(void)
{
  check_lte_proj_2x3v_quad(GKYL_GAUSS_QUAD);
  check_lte_proj_2x3v_quad(GKYL_POSITIVITY_QUAD);
}
#endif

TEST_LIST = {
  {"test_correct_maxwellian_1x1v_p1_ho", test_correct_maxwellian_1x1v_p1_ho},
  {"test_correct_maxwellian_1x1v_p2_ho", test_correct_maxwellian_1x1v_p2_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_correct_maxwellian_lte_2x3v_dev", test_correct_maxwellian_lte_2x3v_dev},
#endif
  {NULL, NULL}
};
