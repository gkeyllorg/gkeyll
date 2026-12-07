#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_maxwellian_correct.h>
#include <gkyl_gk_maxwellian_correct_priv.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_velocity_map.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static struct gkyl_array *
mkarr(bool on_gpu, long nc, long size)
{
  struct gkyl_array *a;
  if (on_gpu) {
    a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  } else {
    a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  }
  return a;
}

void
mapc2p_3x(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

void
bfield_func_3x(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], y = xc[1], z = xc[2];
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.5;
}

void
eval_n(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 1.0e19 * (1.0 + 0.5 * cos(x));
}
void
eval_vtsq(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vtsq = (10.0 * 1.602e-19 / 9.1e-31) * exp(-x * x / (M_PI));
  fout[0] = vtsq;
}
void
eval_upar(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];

  double vtsq[1];
  eval_vtsq(t, xn, vtsq, ctx);
  double vt = sqrt(vtsq[0]);

  fout[0] = vt;
}

void
eval_n_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], z = xn[1];
  fout[0] = 1.0e19 * (1.0 + 0.5 * cos(x) * sin(z));
}
void
eval_vtsq_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  // in 2D, just initialize a constant temperature
  double x = xn[0], z = xn[1];
  double vtsq = (10.0 * 1.602e-19 / 9.1e-31); //*exp(-x*x/(M_PI))*exp(-z*z/(M_PI));
  fout[0] = vtsq;
}
void
eval_upar_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double vtsq[1];
  eval_vtsq_2x(t, xn, vtsq, ctx);
  double vt = sqrt(vtsq[0]);

  fout[0] = vt;
}

void
test_1x1v(int poly_order, bool use_gpu)
{
  double mass = 9.1e-31;
  double err_max = 1.0e-10, iter_max = 50;
  double vt = sqrt(10.0 * 1.602e-19 / 9.1e-31); // reference temperature
  double lower[] = {-M_PI, -4.0 * vt}, upper[] = {M_PI, 4.0 * vt};
  int cells[] = {4, 16};
  int vdim = 1;

  int ndim = sizeof(cells) / sizeof(cells[0]);
  int cdim = ndim - vdim;

  double confLower[cdim], confUpper[cdim];
  int confCells[cdim];
  for (int d = 0; d < cdim; d++) {
    confLower[d] = lower[d];
    confUpper[d] = upper[d];
    confCells[d] = cells[d];
  }
  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid velGrid;
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis;
  if (poly_order > 1) {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  } else if (poly_order == 1) {
    /* Force hybrid basis (p=2 in vpar). */
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1, 1, 1}; // 3 elements because it's used by geo.
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext; // local, local-ext vel-space ranges
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; d++) {
    ghost[d] = confGhost[d];
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mapc2p_3x, // mapping of computational to physical space
    .c2p_ctx = 0,
    .bfield_func = bfield_func_3x, // magnetic field magnitude
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .basis = confBasis,
  };
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, confGhost, &geometry_input.geo_local_ext, &geometry_input.geo_local
  );
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  struct gk_geometry *gk_geom_3d;
  gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  // deflate geometry if necessary
  struct gk_geometry *gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);

  // If we are on the gpu, copy from host
  if (use_gpu) {
    struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom, &geometry_input, use_gpu);
    gkyl_gk_geometry_release(gk_geom);
    gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }

  // Initialize velocity space mapping.
  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, use_gpu);

  // Create correct moment arrays
  struct gkyl_array *m0_in_ho, *m1_in_ho, *m2_in_ho;
  m0_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m1_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m2_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_n, NULL);
  gkyl_proj_on_basis *proj_m1 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_upar, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_vtsq, NULL);
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_in_ho);
  gkyl_proj_on_basis_advance(proj_m1, 0.0, &confLocal, m1_in_ho);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_in_ho);
  struct gkyl_array *m0_in, *m1_in, *m2_in;
  if (use_gpu) {
    m0_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m1_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m2_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(m0_in, m0_in_ho);
    gkyl_array_copy(m1_in, m1_in_ho);
    gkyl_array_copy(m2_in, m2_in_ho);
  } else {
    m0_in = m0_in_ho;
    m1_in = m1_in_ho;
    m2_in = m2_in_ho;
  }

  // Project the Maxwellian on basis
  // (1) proj_maxwellian expects the moments as a single array
  struct gkyl_array *moms_in = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_set_offset(moms_in, 1., m0_in, 0 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m1_in, 1 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m2_in, 2 * confBasis.num_basis);

  // Create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_cu;
  if (use_gpu) { // create device copy.
    distf_cu = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  }

  // Maxwellian (or bi-Maxwellian) projection updater.
  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_proj = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .mass = mass,
    .bimaxwellian = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_gk_maxwellian_proj_on_basis *proj_max =
    gkyl_gk_maxwellian_proj_on_basis_inew(&inp_proj);
  if (use_gpu) {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf_cu);
    gkyl_array_copy(distf, distf_cu);
  } else {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf);
  }

  // Create a Maxwellian with corrected moments
  struct gkyl_gk_maxwellian_correct_inp inp = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .mass = mass,
    .max_iter = iter_max,
    .eps = err_max,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_correct *corr_max = gkyl_gk_maxwellian_correct_inew(&inp);
  // Correct all the moments
  struct gkyl_gk_maxwellian_correct_status status_corr;
  if (use_gpu) {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf_cu, moms_in, &local, &confLocal);
    gkyl_array_copy(distf, distf_cu);
  } else {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf, moms_in, &local, &confLocal);
  }

  // Compute the moments of our corrected distribution function
  struct gkyl_gk_maxwellian_moments_inp inp_mom = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .mass = mass,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_moments *max_moms = gkyl_gk_maxwellian_moments_inew(&inp_mom);
  // (2) calculate the moments and copy from host to device
  struct gkyl_array *moms_corr = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *moms_corr_ho;
  if (use_gpu) {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf_cu, moms_corr);
    moms_corr_ho = mkarr(false, 3 * confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(moms_corr_ho, moms_corr);
  } else {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf, moms_corr);
    moms_corr_ho = moms_corr;
  }

  // (4) compare the correct moments with the input moments
  for (int k = 0; k < cells[0]; k++) {
    int idx[] = {k + 1};
    long linidx = gkyl_range_idx(&confLocal, idx);
    const double *m0in = gkyl_array_cfetch(m0_in_ho, linidx);
    const double *m1in = gkyl_array_cfetch(m1_in_ho, linidx);
    const double *m2in = gkyl_array_cfetch(m2_in_ho, linidx);
    const double *momsCorr = gkyl_array_cfetch(moms_corr_ho, linidx);
    // Check the cell averages
    TEST_CHECK(gkyl_compare(m0in[0], momsCorr[0 * confBasis.num_basis], 1.0e-10));
    TEST_CHECK(gkyl_compare(m1in[0], momsCorr[1 * confBasis.num_basis], 1.0e-10));
    TEST_CHECK(gkyl_compare(m2in[0], momsCorr[2 * confBasis.num_basis], 1.0e-10));
    TEST_MSG(
      "Expected cell average: %.13e, \t%.13e, \t%.13e, \tin cell (%d)", m0in[0], m1in[0], m2in[0],
      idx[0]
    );
    TEST_MSG(
      "Produced cell average: %.13e, \t%.13e, \t%.13e", momsCorr[0 * confBasis.num_basis],
      momsCorr[1 * confBasis.num_basis], momsCorr[2 * confBasis.num_basis]
    );
  }

  // Release memory for moment data object
  gkyl_gk_geometry_release(gk_geom);
  gkyl_velocity_map_release(gvm);
  gkyl_position_map_release(pmap);
  gkyl_array_release(m0_in);
  gkyl_array_release(m1_in);
  gkyl_array_release(m2_in);
  gkyl_array_release(moms_in);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  if (use_gpu) {
    gkyl_array_release(m0_in_ho);
    gkyl_array_release(m1_in_ho);
    gkyl_array_release(m2_in_ho);
    gkyl_array_release(moms_corr_ho);
    gkyl_array_release(distf_cu);
  }
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_gk_maxwellian_proj_on_basis_release(proj_max);
  gkyl_gk_maxwellian_correct_release(corr_max);
  gkyl_gk_maxwellian_moments_release(max_moms);
}

void
test_1x2v(int poly_order, bool use_gpu)
{
  double mass = 9.1e-31;
  double err_max = 1.0e-10, iter_max = 50;
  double vt = sqrt(10.0 * 1.602e-19 / 9.1e-31); // reference temperature
  double lower[] = {-M_PI, -4.0 * vt, 0.0}, upper[] = {M_PI, 4.0 * vt, 4.0 * vt * vt * mass};
  int cells[] = {4, 16, 16};
  int vdim = 2;

  int ndim = sizeof(cells) / sizeof(cells[0]);
  int cdim = ndim - vdim;

  double confLower[cdim], confUpper[cdim];
  int confCells[cdim];
  for (int d = 0; d < cdim; d++) {
    confLower[d] = lower[d];
    confUpper[d] = upper[d];
    confCells[d] = cells[d];
  }
  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid velGrid;
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis;
  if (poly_order > 1) {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  } else if (poly_order == 1) {
    /* Force hybrid basis (p=2 in vpar). */
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1, 1, 1}; // 3 elements because it's used by geo.
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext; // local, local-ext vel-space ranges
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; d++) {
    ghost[d] = confGhost[d];
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mapc2p_3x, // mapping of computational to physical space
    .c2p_ctx = 0,
    .bfield_func = bfield_func_3x, // magnetic field magnitude
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .basis = confBasis,
  };
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, confGhost, &geometry_input.geo_local_ext, &geometry_input.geo_local
  );
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  struct gk_geometry *gk_geom_3d;
  gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  // deflate geometry if necessary
  struct gk_geometry *gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);

  // If we are on the gpu, copy from host
  if (use_gpu) {
    struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom, &geometry_input, use_gpu);
    gkyl_gk_geometry_release(gk_geom);
    gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }

  // Initialize velocity space mapping.
  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, use_gpu);

  // Create correct moment arrays
  struct gkyl_array *m0_in_ho, *m1_in_ho, *m2_in_ho;
  m0_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m1_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m2_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_n, NULL);
  gkyl_proj_on_basis *proj_m1 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_upar, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_vtsq, NULL);
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_in_ho);
  gkyl_proj_on_basis_advance(proj_m1, 0.0, &confLocal, m1_in_ho);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_in_ho);
  struct gkyl_array *m0_in, *m1_in, *m2_in;
  if (use_gpu) {
    m0_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m1_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m2_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(m0_in, m0_in_ho);
    gkyl_array_copy(m1_in, m1_in_ho);
    gkyl_array_copy(m2_in, m2_in_ho);
  } else {
    m0_in = m0_in_ho;
    m1_in = m1_in_ho;
    m2_in = m2_in_ho;
  }

  // Project the Maxwellian on basis
  // (1) proj_maxwellian expects the moments as a single array
  struct gkyl_array *moms_in = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_set_offset(moms_in, 1., m0_in, 0 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m1_in, 1 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m2_in, 2 * confBasis.num_basis);

  // Create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_cu;
  if (use_gpu) { // create device copy.
    distf_cu = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  }

  // Maxwellian (or bi-Maxwellian) projection updater.
  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_proj = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .mass = mass,
    .bimaxwellian = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_gk_maxwellian_proj_on_basis *proj_max =
    gkyl_gk_maxwellian_proj_on_basis_inew(&inp_proj);
  if (use_gpu) {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf_cu);
    gkyl_array_copy(distf, distf_cu);
  } else {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf);
  }

  // Create a Maxwellian with corrected moments
  struct gkyl_gk_maxwellian_correct_inp inp = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .mass = mass,
    .max_iter = iter_max,
    .eps = err_max,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_correct *corr_max = gkyl_gk_maxwellian_correct_inew(&inp);
  // Correct all the moments
  struct gkyl_gk_maxwellian_correct_status status_corr;
  if (use_gpu) {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf_cu, moms_in, &local, &confLocal);
    gkyl_array_copy(distf, distf_cu);
  } else {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf, moms_in, &local, &confLocal);
  }

  // Compute the moments of our corrected distribution function
  struct gkyl_gk_maxwellian_moments_inp inp_mom = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .mass = mass,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_moments *max_moms = gkyl_gk_maxwellian_moments_inew(&inp_mom);
  // (2) calculate the moments and copy from host to device
  struct gkyl_array *moms_corr = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *moms_corr_ho;
  if (use_gpu) {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf_cu, moms_corr);
    moms_corr_ho = mkarr(false, 3 * confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(moms_corr_ho, moms_corr);
  } else {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf, moms_corr);
    moms_corr_ho = moms_corr;
  }

  // (4) compare the correct moments with the input moments
  for (int k = 0; k < cells[0]; k++) {
    int idx[] = {k + 1};
    long linidx = gkyl_range_idx(&confLocal, idx);
    const double *m0in = gkyl_array_cfetch(m0_in_ho, linidx);
    const double *m1in = gkyl_array_cfetch(m1_in_ho, linidx);
    const double *m2in = gkyl_array_cfetch(m2_in_ho, linidx);
    const double *momsCorr = gkyl_array_cfetch(moms_corr_ho, linidx);
    // Check the cell averages
    TEST_CHECK(gkyl_compare(m0in[0], momsCorr[0 * confBasis.num_basis], 1.0e-10));
    TEST_CHECK(gkyl_compare(m1in[0], momsCorr[1 * confBasis.num_basis], 1.0e-10));
    TEST_CHECK(gkyl_compare(m2in[0], momsCorr[2 * confBasis.num_basis], 1.0e-10));
    TEST_MSG(
      "Expected cell average: %.13e, \t%.13e, \t%.13e, \tin cell (%d)", m0in[0], m1in[0], m2in[0],
      idx[0]
    );
    TEST_MSG(
      "Produced cell average: %.13e, \t%.13e, \t%.13e", momsCorr[0 * confBasis.num_basis],
      momsCorr[1 * confBasis.num_basis], momsCorr[2 * confBasis.num_basis]
    );
  }

  // Release memory for moment data object
  gkyl_gk_geometry_release(gk_geom);
  gkyl_velocity_map_release(gvm);
  gkyl_position_map_release(pmap);
  gkyl_array_release(m0_in);
  gkyl_array_release(m1_in);
  gkyl_array_release(m2_in);
  gkyl_array_release(moms_in);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  if (use_gpu) {
    gkyl_array_release(m0_in_ho);
    gkyl_array_release(m1_in_ho);
    gkyl_array_release(m2_in_ho);
    gkyl_array_release(moms_corr_ho);
    gkyl_array_release(distf_cu);
  }
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_gk_maxwellian_proj_on_basis_release(proj_max);
  gkyl_gk_maxwellian_correct_release(corr_max);
  gkyl_gk_maxwellian_moments_release(max_moms);
}

void
test_2x2v(int poly_order, bool use_gpu)
{
  double mass = 9.1e-31;
  double err_max = 1.0e-10, iter_max = 50;
  double vt = sqrt(10.0 * 1.602e-19 / 9.1e-31); // reference temperature
  double lower[] = {-M_PI, -M_PI, -4.0 * vt, 0.0},
         upper[] = {M_PI, M_PI, 4.0 * vt, 4.0 * vt * vt * mass};
  int cells[] = {4, 4, 16, 16};
  int vdim = 2;

  int ndim = sizeof(cells) / sizeof(cells[0]);
  int cdim = ndim - vdim;

  double confLower[cdim], confUpper[cdim];
  int confCells[cdim];
  for (int d = 0; d < cdim; d++) {
    confLower[d] = lower[d];
    confUpper[d] = upper[d];
    confCells[d] = cells[d];
  }
  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid velGrid;
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis;
  if (poly_order > 1) {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  } else if (poly_order == 1) {
    /* Force hybrid basis (p=2 in vpar). */
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1, 1, 1}; // 3 elements because it's used by geo.
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext; // local, local-ext vel-space ranges
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; d++) {
    ghost[d] = confGhost[d];
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0},
    .mapc2p = mapc2p_3x, // mapping of computational to physical space
    .c2p_ctx = 0,
    .bfield_func = bfield_func_3x, // magnetic field magnitude
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .basis = confBasis,
  };
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, confGhost, &geometry_input.geo_local_ext, &geometry_input.geo_local
  );
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  struct gk_geometry *gk_geom_3d;
  gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  // deflate geometry if necessary
  struct gk_geometry *gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);

  // If we are on the gpu, copy from host
  if (use_gpu) {
    struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom, &geometry_input, use_gpu);
    gkyl_gk_geometry_release(gk_geom);
    gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }

  // Initialize velocity space mapping.
  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, use_gpu);

  // Create correct moment arrays
  struct gkyl_array *m0_in_ho, *m1_in_ho, *m2_in_ho;
  m0_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m1_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  m2_in_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  gkyl_proj_on_basis *proj_m0 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_n_2x, NULL);
  gkyl_proj_on_basis *proj_m1 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_upar_2x, NULL);
  gkyl_proj_on_basis *proj_m2 =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_vtsq_2x, NULL);
  gkyl_proj_on_basis_advance(proj_m0, 0.0, &confLocal, m0_in_ho);
  gkyl_proj_on_basis_advance(proj_m1, 0.0, &confLocal, m1_in_ho);
  gkyl_proj_on_basis_advance(proj_m2, 0.0, &confLocal, m2_in_ho);
  struct gkyl_array *m0_in, *m1_in, *m2_in;
  if (use_gpu) {
    m0_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m1_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    m2_in = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(m0_in, m0_in_ho);
    gkyl_array_copy(m1_in, m1_in_ho);
    gkyl_array_copy(m2_in, m2_in_ho);
  } else {
    m0_in = m0_in_ho;
    m1_in = m1_in_ho;
    m2_in = m2_in_ho;
  }

  // Project the Maxwellian on basis
  // (1) proj_maxwellian expects the moments as a single array
  struct gkyl_array *moms_in = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_set_offset(moms_in, 1., m0_in, 0 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m1_in, 1 * confBasis.num_basis);
  gkyl_array_set_offset(moms_in, 1., m2_in, 2 * confBasis.num_basis);

  // Create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_cu;
  if (use_gpu) { // create device copy.
    distf_cu = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  }

  // Maxwellian (or bi-Maxwellian) projection updater.
  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_proj = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .mass = mass,
    .bimaxwellian = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_gk_maxwellian_proj_on_basis *proj_max =
    gkyl_gk_maxwellian_proj_on_basis_inew(&inp_proj);
  if (use_gpu) {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf_cu);
    gkyl_array_copy(distf, distf_cu);
  } else {
    gkyl_gk_maxwellian_proj_on_basis_advance(proj_max, &local, &confLocal, moms_in, false, distf);
  }

  // Create a Maxwellian with corrected moments
  struct gkyl_gk_maxwellian_correct_inp inp = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .vel_range = &velLocal,
    .mass = mass,
    .max_iter = iter_max,
    .eps = err_max,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_correct *corr_max = gkyl_gk_maxwellian_correct_inew(&inp);
  // Correct all the moments
  struct gkyl_gk_maxwellian_correct_status status_corr;
  if (use_gpu) {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf_cu, moms_in, &local, &confLocal);
    gkyl_array_copy(distf, distf_cu);
  } else {
    status_corr =
      gkyl_gk_maxwellian_correct_all_moments(corr_max, distf, moms_in, &local, &confLocal);
  }

  // Compute the moments of our corrected distribution function
  struct gkyl_gk_maxwellian_moments_inp inp_mom = {
    .phase_grid = &grid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confLocal,
    .conf_range_ext = &confLocal_ext,
    .gk_geom = gk_geom,
    .vel_map = gvm,
    .divide_jacobgeo = true,
    .mass = mass,
    .use_gpu = use_gpu,
  };
  gkyl_gk_maxwellian_moments *max_moms = gkyl_gk_maxwellian_moments_inew(&inp_mom);
  // (2) calculate the moments and copy from host to device
  struct gkyl_array *moms_corr = mkarr(use_gpu, 3 * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *moms_corr_ho;
  if (use_gpu) {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf_cu, moms_corr);
    moms_corr_ho = mkarr(false, 3 * confBasis.num_basis, confLocal_ext.volume);
    gkyl_array_copy(moms_corr_ho, moms_corr);
  } else {
    gkyl_gk_maxwellian_moments_advance(max_moms, &local, &confLocal, distf, moms_corr);
    moms_corr_ho = moms_corr;
  }

  // (4) compare the correct moments with the input moments
  for (int i = 0; i < cells[0]; i++) {
    for (int j = 0; j < cells[1]; j++) {
      int idx[] = {i + confGhost[0], j + confGhost[1]};
      long linidx = gkyl_range_idx(&confLocal, idx);
      const double *m0in = gkyl_array_cfetch(m0_in_ho, linidx);
      const double *m1in = gkyl_array_cfetch(m1_in_ho, linidx);
      const double *m2in = gkyl_array_cfetch(m2_in_ho, linidx);
      const double *momsCorr = gkyl_array_cfetch(moms_corr_ho, linidx);
      // Check the cell averages
      TEST_CHECK(gkyl_compare(m0in[0], momsCorr[0 * confBasis.num_basis], 1.0e-10));
      TEST_CHECK(gkyl_compare(m1in[0], momsCorr[1 * confBasis.num_basis], 1.0e-10));
      TEST_CHECK(gkyl_compare(m2in[0], momsCorr[2 * confBasis.num_basis], 1.0e-10));
      TEST_MSG(
        "Expected cell average: %.13e, \t%.13e, \t%.13e, \tin cell (%d)", m0in[0], m1in[0], m2in[0],
        idx[0]
      );
      TEST_MSG(
        "Produced cell average: %.13e, \t%.13e, \t%.13e", momsCorr[0 * confBasis.num_basis],
        momsCorr[1 * confBasis.num_basis], momsCorr[2 * confBasis.num_basis]
      );
    }
  }

  // Release memory for moment data object
  gkyl_gk_geometry_release(gk_geom);
  gkyl_velocity_map_release(gvm);
  gkyl_position_map_release(pmap);
  gkyl_array_release(m0_in);
  gkyl_array_release(m1_in);
  gkyl_array_release(m2_in);
  gkyl_array_release(moms_in);
  gkyl_array_release(moms_corr);
  gkyl_array_release(distf);
  if (use_gpu) {
    gkyl_array_release(m0_in_ho);
    gkyl_array_release(m1_in_ho);
    gkyl_array_release(m2_in_ho);
    gkyl_array_release(moms_corr_ho);
    gkyl_array_release(distf_cu);
  }
  gkyl_proj_on_basis_release(proj_m0);
  gkyl_proj_on_basis_release(proj_m1);
  gkyl_proj_on_basis_release(proj_m2);
  gkyl_gk_maxwellian_proj_on_basis_release(proj_max);
  gkyl_gk_maxwellian_correct_release(corr_max);
  gkyl_gk_maxwellian_moments_release(max_moms);
}

// Run the test
void
test_correct_maxwellian_1x1v_p1_ho()
{
  test_1x1v(1, false);
}
void
test_correct_maxwellian_1x2v_p1_ho()
{
  test_1x2v(1, false);
}
void
test_correct_maxwellian_2x2v_p1_ho()
{
  test_2x2v(1, false);
}

#ifdef GKYL_HAVE_CUDA
void
test_correct_maxwellian_1x1v_p1_dev()
{
  test_1x1v(1, true);
}
void
test_correct_maxwellian_1x2v_p1_dev()
{
  test_1x2v(1, true);
}
void
test_correct_maxwellian_2x2v_p1_dev()
{
  test_2x2v(1, true);
}

// Verify GPU u_par error normalization matches host: normalize by |u_par| when |u_par| >= v_t,
// and by v_t otherwise (testing negative u_par = -2*v_t and |u_par| = 0.5*v_t).
void
test_correct_maxwellian_upar_error_normalization_dev()
{
  const int nc = 2, num_comp = 3; // 1x p1 configuration basis; moments n, u_par, v_t^2.
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){2});
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, (int[]){1}, &local_ext, &local);

  struct gkyl_array *target_ho = gkyl_array_new(GKYL_DOUBLE, num_comp * nc, local_ext.volume);
  struct gkyl_array *iter_ho = gkyl_array_new(GKYL_DOUBLE, num_comp * nc, local_ext.volume);
  gkyl_array_clear(target_ho, 0.0);
  gkyl_array_clear(iter_ho, 0.0);
  const double upar_target[] = {-2.0, 0.5}, upar_iter[] = {-2.5, 0.375};
  const double expected[] = {0.5 / 2.0, 0.125 / 1.0}; // |du|/|u_par| and |du|/v_t.
  for (int i = 0; i < 2; ++i) {
    long linidx = gkyl_range_idx(&local, (int[]){i + 1});
    double *tar = gkyl_array_fetch(target_ho, linidx), *itr = gkyl_array_fetch(iter_ho, linidx);
    tar[0 * nc] = itr[0 * nc] = 1.0;
    tar[1 * nc] = upar_target[i];
    itr[1 * nc] = upar_iter[i];
    tar[2 * nc] = itr[2 * nc] = 1.0;
  }

  struct gkyl_array *target = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp * nc, local_ext.volume);
  struct gkyl_array *iter = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp * nc, local_ext.volume);
  struct gkyl_array *abs_diff = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  gkyl_array_copy(target, target_ho);
  gkyl_array_copy(iter, iter_ho);
  gkyl_gk_maxwellian_correct_all_moments_abs_diff_cu(&local, num_comp, nc, target, iter, abs_diff);
  struct gkyl_array *abs_diff_ho = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  gkyl_array_copy(abs_diff_ho, abs_diff);

  for (int i = 0; i < 2; ++i) {
    const double *err = gkyl_array_cfetch(abs_diff_ho, gkyl_range_idx(&local, (int[]){i + 1}));
    TEST_CHECK(err[1] == expected[i]);
    TEST_MSG("cell %d: u_par error %.17g, expected %.17g", i + 1, err[1], expected[i]);
    TEST_CHECK(err[0] == 0.0 && err[2] == 0.0);
    TEST_MSG("cell %d: n error %.17g, v_t^2 error %.17g, expected 0", i + 1, err[0], err[2]);
  }

  gkyl_array_release(target_ho);
  gkyl_array_release(iter_ho);
  gkyl_array_release(target);
  gkyl_array_release(iter);
  gkyl_array_release(abs_diff);
  gkyl_array_release(abs_diff_ho);
}

static bool
is_nan_bits(double v)
{
  uint64_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  return ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) &&
         ((bits & 0x000fffffffffffffULL) != 0ULL);
}

static double
rel_l2_diff(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *pa = gkyl_array_cfetch(a, loc), *pb = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      num += (pa[k] - pb[k]) * (pa[k] - pb[k]);
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
eval_vtsq_fast_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = (10.0 * 1.602e-19 / 9.1e-31) * (1.0 + 0.15 * cos(xn[0]));
}

static void
eval_upar_fast_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double vtsq[1];
  eval_vtsq_fast_1x(t, xn, vtsq, ctx);
  fout[0] = 0.5 * sqrt(vtsq[0]);
}

static void
eval_vtsq_perp_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  eval_vtsq_fast_1x(t, xn, fout, ctx);
  fout[0] *= 1.15;
}

static void
run_fast_cu_case(int cdim, int nvpar, int nmu, bool bimax, bool div_j, bool check_async, bool edges)
{
  const double mass = 9.1e-31, vt = sqrt(10.0 * 1.602e-19 / mass);
  double plo[4] = {-M_PI, -M_PI}, phi[4] = {M_PI, M_PI};
  double vlo[2] = {-4.0 * vt, 0.0}, vhi[2] = {4.0 * vt, 12.0 * vt * vt * mass};
  int pcells[4] = {3, 3}, cghost[3] = {1, 1, 1}, pghost[4] = {1, cdim > 1 ? 1 : 0, 0, 0};
  plo[cdim] = vlo[0];
  phi[cdim] = vhi[0];
  pcells[cdim] = nvpar;
  plo[cdim + 1] = vlo[1];
  phi[cdim + 1] = vhi[1];
  pcells[cdim + 1] = nmu;

  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, cdim + 2, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, pcells);
  gkyl_rect_grid_init(&vgrid, 2, vlo, vhi, (int[]){nvpar, nmu});
  struct gkyl_basis cb, pb;
  gkyl_cart_modal_serendip(&cb, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pb, cdim, 2);
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, (int[]){0, 0}, &vrng_ext, &vrng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P, .mapc2p = mapc2p_3x};
  g_inp.bfield_func = bfield_func_3x;
  g_inp.position_map = pmap;
  g_inp.grid = cgrid;
  g_inp.local = g_inp.global = crng;
  g_inp.local_ext = g_inp.global_ext = crng_ext;
  g_inp.basis = cb;
  g_inp.geo_grid = gkyl_gk_geometry_augment_grid(cgrid, g_inp);
  gkyl_create_grid_ranges(&g_inp.geo_grid, cghost, &g_inp.geo_local_ext, &g_inp.geo_local);
  gkyl_cart_modal_serendip(&g_inp.geo_basis, 3, 1);
  struct gk_geometry *geom3 = gkyl_gk_geometry_mapc2p_new(&g_inp);
  struct gk_geometry *geom_h = gkyl_gk_geometry_deflate(geom3, &g_inp);
  struct gk_geometry *geom_d = gkyl_gk_geometry_new(geom_h, &g_inp, true);
  gkyl_gk_geometry_release(geom3);

  struct gkyl_mapc2p_inp vmap_inp = {};
  struct gkyl_velocity_map *gvm_h =
    gkyl_velocity_map_new(vmap_inp, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(vmap_inp, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  const int ncomp = bimax ? 4 : 3, nc = cb.num_basis;
  struct gkyl_array *moms_h = mkarr(false, ncomp * nc, crng_ext.volume);
  struct gkyl_array *moms_d = mkarr(true, ncomp * nc, crng_ext.volume);
  struct gkyl_array *tmp = mkarr(false, nc, crng_ext.volume);
  gkyl_array_clear(moms_h, 0.0);
  evalf_t fns[4] = {
    cdim == 1 ? eval_n : eval_n_2x, cdim == 1 ? eval_upar_fast_1x : eval_upar_2x,
    cdim == 1 ? eval_vtsq_fast_1x : eval_vtsq_2x, eval_vtsq_perp_1x
  };
  for (int c = 0; c < ncomp; ++c) {
    gkyl_proj_on_basis *p = gkyl_proj_on_basis_new(&cgrid, &cb, 2, 1, fns[c], 0);
    gkyl_proj_on_basis_advance(p, 0.0, &crng, tmp);
    gkyl_array_set_offset(moms_h, 1.0, tmp, c * nc);
    gkyl_proj_on_basis_release(p);
  }
  gkyl_array_copy(moms_d, moms_h);

  struct gkyl_gk_maxwellian_correct_inp cinp = {.phase_grid = &pgrid, .conf_basis = &cb};
  cinp.phase_basis = &pb;
  cinp.conf_range = &crng;
  cinp.conf_range_ext = &crng_ext;
  cinp.vel_range = &vrng;
  cinp.gk_geom = geom_d;
  cinp.vel_map = gvm_d;
  cinp.mass = mass;
  cinp.bimaxwellian = bimax;
  cinp.divide_jacobgeo = div_j;
  cinp.max_iter = 50;
  cinp.eps = 1.0e-10;
  cinp.use_gpu = true;
  gkyl_gk_maxwellian_correct *corr_d = gkyl_gk_maxwellian_correct_inew(&cinp);
  struct gkyl_gk_maxwellian_correct_inp cinp_h = cinp;
  cinp_h.gk_geom = geom_h;
  cinp_h.vel_map = gvm_h;
  cinp_h.use_gpu = false;
  gkyl_gk_maxwellian_correct *corr_h = gkyl_gk_maxwellian_correct_inew(&cinp_h);
  TEST_CHECK(
    !gkyl_gk_maxwellian_correct_is_fast_cu(corr_h) && gkyl_gk_maxwellian_correct_is_fast_cu(corr_d)
  );

  struct gkyl_array *f_h = mkarr(false, pb.num_basis, prng_ext.volume);
  struct gkyl_array *f_d = mkarr(true, pb.num_basis, prng_ext.volume);
  struct gkyl_array *f_g = mkarr(false, pb.num_basis, prng_ext.volume);
  gkyl_gk_maxwellian_proj_on_basis_advance(corr_h->proj_max, &prng, &crng, moms_h, false, f_h);
  gkyl_gk_maxwellian_proj_on_basis_advance(corr_d->proj_max, &prng, &crng, moms_d, false, f_d);
  struct gkyl_gk_maxwellian_correct_status st_h =
    gkyl_gk_maxwellian_correct_all_moments(corr_h, f_h, moms_h, &prng, &crng);
  struct gkyl_gk_maxwellian_correct_status st_d =
    gkyl_gk_maxwellian_correct_all_moments(corr_d, f_d, moms_d, &prng, &crng);
  gkyl_array_copy(f_g, f_d);
  TEST_CHECK(
    !st_h.iter_converged && !st_d.iter_converged && st_d.num_iter > 0 && st_d.num_iter < 50
  );
  TEST_MSG(
    "cdim=%d nv=%d nm=%d bimax=%d div_j=%d st_h(conv=%d n=%d e=%.3e,%.3e,%.3e,%.3e) "
    "st_d(conv=%d n=%d e=%.3e,%.3e,%.3e,%.3e)",
    cdim, nvpar, nmu, bimax, div_j, st_h.iter_converged, st_h.num_iter, st_h.error[0],
    st_h.error[1], st_h.error[2], st_h.error[3], st_d.iter_converged, st_d.num_iter, st_d.error[0],
    st_d.error[1], st_d.error[2], st_d.error[3]
  );
  double l2d = rel_l2_diff(f_g, f_h, &prng);
  TEST_CHECK(l2d < 1e-9);
  TEST_MSG("cdim=%d bimax=%d div_j=%d rel_l2_diff=%.6e", cdim, bimax, div_j, l2d);

  if (check_async) {
    struct gkyl_array *fa_d = mkarr(true, pb.num_basis, prng_ext.volume);
    struct gk_max_correct_dev_status *slot_d = gkyl_cu_malloc(sizeof(*slot_d)), slot_h;
    gkyl_gk_maxwellian_correct_proj_and_correct_async_cu(corr_d, fa_d, moms_d, &prng, &crng, slot_d);
    gkyl_cu_memcpy(&slot_h, slot_d, sizeof(slot_h), GKYL_CU_MEMCPY_D2H);
    struct gkyl_gk_maxwellian_correct_status st_a;
    gk_max_correct_fast_cu_decode_status(&slot_h, ncomp, &st_a);
    gkyl_array_copy(f_h, fa_d);
    TEST_CHECK(
      !st_a.iter_converged && st_a.num_iter == st_d.num_iter && rel_l2_diff(f_h, f_g, &prng) < 1e-13
    );
    gkyl_cu_free(slot_d);
    gkyl_array_release(fa_d);
  }

  if (edges) {
    // NaN temperature cell: must fail, reproject when !use_last_converged, and preserve NaN error.
    double *m2 = gkyl_array_fetch(moms_h, gkyl_range_idx(&crng, (int[]){2}));
    m2[2 * nc] = NAN;
    gkyl_array_copy(moms_d, moms_h);
    struct gkyl_gk_maxwellian_correct_status st_n =
      gkyl_gk_maxwellian_correct_all_moments(corr_d, f_d, moms_d, &prng, &crng);
    TEST_CHECK(st_n.iter_converged && is_nan_bits(st_n.error[2]));

    // Empty range zero-crash check and max_iter=0 with use_last_converged=true leaves f_d untouched.
    struct gkyl_range ep = prng, ec = crng;
    ep.volume = ec.volume = 0;
    TEST_CHECK(gkyl_gk_maxwellian_correct_all_moments(corr_d, f_d, moms_d, &ep, &ec).num_iter == 0);
    cinp.max_iter = 0;
    cinp.use_last_converged = true;
    gkyl_gk_maxwellian_correct *corr_z = gkyl_gk_maxwellian_correct_inew(&cinp);
    gkyl_array_clear(f_d, 42.0);
    struct gkyl_gk_maxwellian_correct_status st_z =
      gkyl_gk_maxwellian_correct_all_moments(corr_z, f_d, moms_d, &prng, &crng);
    gkyl_array_copy(f_h, f_d);
    TEST_CHECK(st_z.iter_converged && st_z.num_iter == 0);
    TEST_CHECK(
      ((const double *)gkyl_array_cfetch(f_h, gkyl_range_idx(&prng, (int[]){1, 1, 1})))[0] == 42.0
    );
    gkyl_gk_maxwellian_correct_release(corr_z);
  }

  gkyl_gk_maxwellian_correct_release(corr_h);
  gkyl_gk_maxwellian_correct_release(corr_d);
  gkyl_array_release(tmp);
  gkyl_array_release(moms_h);
  gkyl_array_release(moms_d);
  gkyl_array_release(f_h);
  gkyl_array_release(f_d);
  gkyl_array_release(f_g);
  gkyl_velocity_map_release(gvm_h);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geom_h);
  gkyl_gk_geometry_release(geom_d);
  gkyl_position_map_release(pmap);
}

void
test_correct_maxwellian_fast_cu_dev(void)
{
  run_fast_cu_case(1, 12, 10, false, false, true, true);
  run_fast_cu_case(1, 12, 10, true, true, false, false);
  run_fast_cu_case(2, 16, 10, false, true, true, false);
}
#endif

TEST_LIST = {
  {"test_correct_maxwellian_1x1v_p1_ho", test_correct_maxwellian_1x1v_p1_ho},
  {"test_correct_maxwellian_1x2v_p1_ho", test_correct_maxwellian_1x2v_p1_ho},
  {"test_correct_maxwellian_2x2v_p1_ho", test_correct_maxwellian_2x2v_p1_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_correct_maxwellian_1x1v_p1_dev", test_correct_maxwellian_1x1v_p1_dev},
  {"test_correct_maxwellian_1x2v_p1_dev", test_correct_maxwellian_1x2v_p1_dev},
  {"test_correct_maxwellian_2x2v_p1_dev", test_correct_maxwellian_2x2v_p1_dev},
  {"test_correct_maxwellian_upar_error_normalization_dev",
   test_correct_maxwellian_upar_error_normalization_dev},
  {"test_correct_maxwellian_fast_cu_dev", test_correct_maxwellian_fast_cu_dev},
#endif
  {NULL, NULL}
};
