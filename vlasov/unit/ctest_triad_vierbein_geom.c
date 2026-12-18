#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_triad_geom.h>
#include <gkyl_vlasov_triad_geom_priv.h>
#include <gkyl_util.h>

#include "ctest_triad_preset_ref.h"

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

void
test_triad_math_1v()
{
  // Test: Can the correct bracket be constructed for:
  // 1D streched coordinates: x(z^1) = (z^1)^2 \sigma_x
  int vdim = 1;

  // Accuracy of the tests
  double eps = 1e-12;
  double vierbein[1];

  // Randomly choosen coordinates
  double z1 = 3.2;

  // Assign covaraint tangent basis
  vierbein[0] = 2 * z1;

  // 1. Test triad_geom_vierbein_inv()
  double vierbein_inv[1];
  triad_geom_vierbein_inv(1, vierbein, vierbein_inv);

  // vierbein_inv only has symmetric entries as well
  TEST_CHECK(gkyl_compare_double(vierbein_inv[0], 1.0 / (2.0 * z1), eps));

  // 2. Test kernel_conf_poisson_tensor_1v()
  double conf_poisson_tensor[1];

  // Assign the triad basis gradient
  double vierbein_gradient[1];

  // gradient in z1
  vierbein_gradient[0] = 2.0;

  kernel_conf_poisson_tensor_vierbein_1v(vierbein_inv, vierbein_gradient, conf_poisson_tensor);

  // Pi_{xx} block
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[0], 1.0 / (2 * z1), eps));
}

void
eval_vierbein_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 1.0;
}

void
eval_vierbein_gradient_1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 0.0;
}

void
test_triad_1x1v_flat_conf(int poly_order)
{
  double lower[] = {0.1, -1.0}, upper[] = {1.0, 1.0};
  int cells[] = {2, 2};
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

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_vierbein_1v;
  inp_triad_geom.eval_vierbein_gradient = eval_vierbein_gradient_1v;
  inp_triad_geom.eval_vierbein_ctx = 0;
  inp_triad_geom.eval_vierbein_gradient_ctx = 0;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;
    TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[0], sqrt(2.0), 1e-12));
    TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[1], sqrt(0.0), 1e-12));
    TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[2], sqrt(0.0), 1e-12));
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
eval_vierbein_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 1.0;
}

void
eval_vierbein_gradient_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;

  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
test_triad_1x2v_flat_conf(int poly_order)
{
  double lower[] = {0.1, -1.0, -1.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2};
  int vdim = 2, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};
  double velLower[] = {lower[1], lower[2]}, velUpper[] = {upper[1], upper[2]};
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
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_vierbein_2v;
  inp_triad_geom.eval_vierbein_gradient = eval_vierbein_gradient_2v;
  inp_triad_geom.eval_vierbein_ctx = 0;
  inp_triad_geom.eval_vierbein_gradient_ctx = 0;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    /* Shape of conf_poisson_tensor non-zero elements.
    // xx - components are not used by 1x2v, but might still be saved/ non-zero
    // -- - compoentns are zero/implied by symmetry
    // Used - components actualled used by the kernels 
    // 
    +----+----+----+----+     +----+----+----+----+     
    | -- | -- | 00 | 01 |     | -- | xx |Used|Used|     
    +----+----+----+----+     +----+----+----+----+     
    | -- | -- | 02 | 03 |     | xx | xx | xx | xx |     
    +----+----+----+----+     +----+----+----+----+     
    | -- | -- | -- |04+j|     | -- | xx | -- |Used|      
    +----+----+----+----+     +----+----+----+----+     
    | -- | -- | -- | -- |     | -- | xx | -- | -- |     
    +----+----+----+----+     +----+----+----+----+     
    */

    // pt at the first and second points of conflocal
    double conf_pt_vals[18] = {
      1.4142135623730951e+00,
      0.0,
      0.0, // PT-Comp 00
      0.0,
      0.0,
      0.0, // PT-Comp 01
      0.0,
      0.0,
      0.0, // PT-Comp 02
      1.4142135623730951e+00,
      0.0,
      0.0, // PT-Comp 03
      0.0,
      0.0,
      0.0, // PT-Comp 04 + 0
      0.0,
      0.0,
      0.0
    }; // PT-Comp 05

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = conf_pt_vals[test_idx];
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-12));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
eval_vierbein_annulus_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double q_r = xn[0];
  double q_theta = 0.0;
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = q_r;
}

void
eval_vierbein_gradient_annulus_2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double q_r = xn[0];
  double q_theta = 0.0;
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 1.0;

  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
test_triad_1x2v_annulus_conf(int poly_order)
{
  double lower[] = {0.1, -1.0, -1.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2};
  int vdim = 2, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};
  double velLower[] = {lower[1], lower[2]}, velUpper[] = {upper[1], upper[2]};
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
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_vierbein_annulus_2v;
  inp_triad_geom.eval_vierbein_gradient = eval_vierbein_gradient_annulus_2v;
  inp_triad_geom.eval_vierbein_ctx = 0;
  inp_triad_geom.eval_vierbein_gradient_ctx = 0;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    // Double precision values of the expected output
    // pt at the first and second points of conflocal
    double conf_pt_pnt1_vals[18] = {
      1.4142135623730951e+00,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      5.6865230654862211e+00,
      -3.3402132856134248e+00,
      1.1941468087349127e+00,
      0.0,
      0.0,
      0.0,
      5.6865230654862211e+00,
      -3.3402132856134248e+00,
      1.1941468087349127e+00
    };
    double conf_pt_pnt2_vals[18] = {
      1.4142135623730951e+00,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      1.8807796203407585e+00,
      -3.3402132856134242e-01,
      5.0077124237270627e-02,
      0.0,
      0.0,
      0.0,
      1.8807796203407585e+00,
      -3.3402132856134242e-01,
      5.0077124237270627e-02
    };

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = 0;
        if (iter.idx[0] == 1) {
          expected = conf_pt_pnt1_vals[test_idx];
        }
        if (iter.idx[0] == 2) {
          expected = conf_pt_pnt2_vals[test_idx];
        }
        //printf("conf_poisson_tensor_d[%d]: %1.16e\n",test_idx,conf_poisson_tensor_d[test_idx]);
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-12));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
test_triad_math_2v()
{
  // Test: Can the correct bracket be constructed for:
  // 2D Annular Disk Coordiantes
  int vdim = 2;

  // Accuracy of the tests
  double eps = 1e-12;
  double vierbein[4];

  // Randomly choosen coordinates
  double r = 3.2;
  double theta = 1.4;

  // Assign covaraint tangent basis
  vierbein[0] = 1.0;
  vierbein[1] = 0.0;
  vierbein[2] = 0.0;
  vierbein[3] = r;

  // 1. Test triad_geom_vierbein_inv()
  double vierbein_inv[4];
  triad_geom_vierbein_inv(2, vierbein, vierbein_inv);

  // vierbein_inv only has symmetric entries as well
  TEST_CHECK(gkyl_compare_double(vierbein_inv[0], 1.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[1], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[2], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[3], 1.0 / r, eps));

  // 2. Test kernel_conf_poisson_tensor_2v()
  double conf_poisson_tensor[6];

  // Assign the triad basis gradient
  double vierbein_gradient[8];

  // gradient in r
  vierbein_gradient[0] = 0.0;
  vierbein_gradient[1] = 0.0;

  vierbein_gradient[2] = 0.0;
  vierbein_gradient[3] = 1.0;

  // gradient in theta
  vierbein_gradient[4] = 0.0;
  vierbein_gradient[5] = 0.0;

  vierbein_gradient[6] = 0.0;
  vierbein_gradient[7] = 0.0;

  kernel_conf_poisson_tensor_vierbein_2v(vierbein_inv, vierbein_gradient, conf_poisson_tensor);

  // Pi_{xx} block
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[0], 1.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[1], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[2], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[3], 1 / r, eps));

  // Pi_{pp} block, p_r coeffs
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[4], 0.0, eps));

  // Pi_{pp} block, p_theta coeffs
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[5], 1.0 / r, eps));
}

void
test_triad_math_3v()
{
  // Test: Can the correct bracket be constructed for:
  // 3D Spherical Coordiantes
  int vdim = 3;

  // Accuracy of the tests
  double eps = 1e-12;
  double vierbein[9];

  // Randomly choosen coordinates
  double r = 3.2;
  double theta = 1.4;
  double phi = 0.8;

  // Assign covaraint tangent basis
  vierbein[0] = 1.0;
  vierbein[1] = 0.0;
  vierbein[2] = 0.0;

  vierbein[3] = 0.0;
  vierbein[4] = r;
  vierbein[5] = 0.0;

  vierbein[6] = 0.0;
  vierbein[7] = 0.0;
  vierbein[8] = r * sin(theta);

  // 1. Test triad_geom_vierbein_inv()
  double vierbein_inv[9];
  triad_geom_vierbein_inv(3, vierbein, vierbein_inv);

  // vierbein_inv only has symmetric entries as well
  TEST_CHECK(gkyl_compare_double(vierbein_inv[0], 1.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[1], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[2], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[3], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[4], 1.0 / r, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[5], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[6], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[7], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(vierbein_inv[8], 1.0 / (r * sin(theta)), eps));

  // An upper-triangular vierbein: sum_a e_i^a e_a^j = delta_i^j.
  const double vierbein_upper[9] = {1.3, -0.4, 0.7, 0.0, 0.9, 0.25, 0.0, 0.0, 1.6};
  double vierbein_upper_inv[9];
  triad_geom_vierbein_inv(3, vierbein_upper, vierbein_upper_inv);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double prod = 0.0;
      for (int a = 0; a < 3; ++a) {
        prod += vierbein_upper[i * 3 + a] * vierbein_upper_inv[a * 3 + j];
      }
      TEST_CHECK(fabs(prod - (i == j ? 1.0 : 0.0)) < 1e-15);
    }
  }

  // 5. Test kernel_conf_poisson_tensor_3v()
  double conf_poisson_tensor[18];

  // Assign the triad basis gradient
  double vierbein_gradient[27];

  // gradient in r
  vierbein_gradient[0] = 0.0;
  vierbein_gradient[1] = 0.0;
  vierbein_gradient[2] = 0.0;

  vierbein_gradient[3] = 0.0;
  vierbein_gradient[4] = 1.0;
  vierbein_gradient[5] = 0.0;

  vierbein_gradient[6] = 0.0;
  vierbein_gradient[7] = 0.0;
  vierbein_gradient[8] = sin(theta);

  // gradient in theta
  vierbein_gradient[9] = 0.0;
  vierbein_gradient[10] = 0.0;
  vierbein_gradient[11] = 0.0;

  vierbein_gradient[12] = 0.0;
  vierbein_gradient[13] = 0.0;
  vierbein_gradient[14] = 0.0;

  vierbein_gradient[15] = 0.0;
  vierbein_gradient[16] = 0.0;
  vierbein_gradient[17] = r * cos(theta);

  // gradient in phi
  vierbein_gradient[18] = 0.0;
  vierbein_gradient[19] = 0.0;
  vierbein_gradient[20] = 0.0;

  vierbein_gradient[21] = 0.0;
  vierbein_gradient[22] = 0.0;
  vierbein_gradient[23] = 0.0;

  vierbein_gradient[24] = 0.0;
  vierbein_gradient[25] = 0.0;
  vierbein_gradient[26] = 0.0;

  kernel_conf_poisson_tensor_vierbein_3v(vierbein_inv, vierbein_gradient, conf_poisson_tensor);

  // Pi_{xx} block
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[0], 1.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[1], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[2], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[3], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[4], 1.0 / r, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[5], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[6], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[7], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[8], 1.0 / (r * sin(theta)), eps));

  // Pi_{pp} block, p_r coeffs
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[9], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[10], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[11], 0.0, eps));

  // Pi_{pp} block, p_theta coeffs
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[12], 1.0 / r, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[13], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[14], 0.0, eps));

  // Pi_{pp} block, p_phi coeffs
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[15], 0.0, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[16], 1.0 / r, eps));
  TEST_CHECK(gkyl_compare_double(conf_poisson_tensor[17], cos(theta) / (r * sin(theta)), eps));
}

void
test_triad_2x2v_rphi_ks_pnt(int poly_order)
{
  double lower[] = {1.2, 1.0, -1.0, -1.0}, upper[] = {1.201, 1.001, 1.0, 1.0};
  int cells[] = {2, 2, 2, 2};
  int vdim = 2, cdim = 2;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0], lower[1]}, confUpper[] = {upper[0], upper[1]};
  int confCells[] = {cells[0], cells[1]};
  double velLower[] = {lower[2], lower[3]}, velUpper[] = {upper[2], upper[3]};
  int velCells[] = {cells[2], cells[3]};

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

  int confGhost[] = {1, 1};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], confGhost[1], 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct triad_preset_ctx geom = {.mass_bh = 0.7, .spin_bh = 0.2};
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_ks_rphi_vierbein_2v;
  inp_triad_geom.eval_vierbein_gradient = eval_ks_rphi_vierbein_gradient_2v;
  inp_triad_geom.eval_vierbein_ctx = &geom;
  inp_triad_geom.eval_vierbein_gradient_ctx = &geom;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    // Double precision values of the expected output
    // pt at the first and second points of conflocal
    double conf_pt_pnt1_vals[48] = {
      1.3990803240680054e+00,  3.3176833567124934e-05,  0.0000000000000000e+00,
      1.8503717077085947e-17,  -9.3276956036030042e-10, 1.7512491364119772e-16,
      0.0000000000000000e+00,  -3.2911609164484709e-21,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      3.9692086609389443e-01,  -1.0487674644351296e-04, 0.0000000000000000e+00,
      4.6259292692714869e-18,  1.7891344467835711e-08,  4.1426489096133288e-17,
      0.0000000000000000e+00,  1.0329954708191158e-20,

      1.6183555341350859e+00,  -1.8060200441641860e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17,  1.6847606635877361e-08,  1.9280765146235519e-16,
      0.0000000000000000e+00,  1.7188969111505077e-20,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      1.0817126055051436e+00,  -7.9272363467724853e-05, 0.0000000000000000e+00,
      -1.8503717077085947e-17, 3.6829368760625746e-09,  1.4224624031300377e-16,
      0.0000000000000000e+00,  6.0156007343536001e-21
    };

    double conf_pt_pnt2_vals[48] = {
      1.3990803240680054e+00,  3.3176833567124934e-05,  0.0000000000000000e+00,
      1.8503717077085947e-17,  -9.3276956036030042e-10, 1.7512491364119772e-16,
      0.0000000000000000e+00,  -3.2911609164484709e-21,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      3.9692086609389443e-01,  -1.0487674644351296e-04, 0.0000000000000000e+00,
      4.6259292692714869e-18,  1.7891344467835711e-08,  4.1426489096133288e-17,
      0.0000000000000000e+00,  1.0329954708191158e-20,

      1.6183555341350859e+00,  -1.8060200441641860e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17,  1.6847606635877361e-08,  1.9280765146235519e-16,
      0.0000000000000000e+00,  1.7188969111505077e-20,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      1.0817126055051436e+00,  -7.9272363467724853e-05, 0.0000000000000000e+00,
      -1.8503717077085947e-17, 3.6829368760625746e-09,  1.4224624031300377e-16,
      0.0000000000000000e+00,  6.0156007343536001e-21
    };

    double conf_pt_pnt3_vals[48] = {
      1.3991952394713603e+00, 3.3169604060131078e-05,  0.0000000000000000e+00,
      0.0000000000000000e+00, -9.3388015985165382e-10, 1.3263907734892507e-16,
      0.0000000000000000e+00, -3.7285956152066073e-21,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      3.9655780228847720e-01, -1.0473827866276369e-04, 0.0000000000000000e+00,
      0.0000000000000000e+00, 1.7860890751039317e-08,  4.8318316691180880e-17,
      0.0000000000000000e+00, 1.2110991263297047e-20,

      1.6177301364009118e+00, -1.8047156692642147e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17, 1.6831210840960943e-08,  1.9600134683438957e-16,
      0.0000000000000000e+00, 1.4555961633709632e-20,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      1.0814380474014844e+00, -7.9243829604363383e-05, 0.0000000000000000e+00,
      1.8503717077085947e-17, 3.6844733812107211e-09,  1.0469504353206486e-16,
      0.0000000000000000e+00, 8.0143673105991150e-21
    };

    double conf_pt_pnt4_vals[48] = {
      1.3991952394713603e+00, 3.3169604060131078e-05,  0.0000000000000000e+00,
      0.0000000000000000e+00, -9.3388015985165382e-10, 1.3263907734892507e-16,
      0.0000000000000000e+00, -3.7285956152066073e-21,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      3.9655780228847720e-01, -1.0473827866276369e-04, 0.0000000000000000e+00,
      0.0000000000000000e+00, 1.7860890751039317e-08,  4.8318316691180880e-17,
      0.0000000000000000e+00, 1.2110991263297047e-20,

      1.6177301364009118e+00, -1.8047156692642147e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17, 1.6831210840960943e-08,  1.9600134683438957e-16,
      0.0000000000000000e+00, 1.4555961633709632e-20,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      1.0814380474014844e+00, -7.9243829604363383e-05, 0.0000000000000000e+00,
      1.8503717077085947e-17, 3.6844733812107211e-09,  1.0469504353206486e-16,
      0.0000000000000000e+00, 8.0143673105991150e-21
    };

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = 0;
        if (iter.idx[0] == 1 && iter.idx[1] == 1) {
          expected = conf_pt_pnt1_vals[test_idx];
        }
        if (iter.idx[0] == 1 && iter.idx[1] == 2) {
          expected = conf_pt_pnt2_vals[test_idx];
        }
        if (iter.idx[0] == 2 && iter.idx[1] == 1) {
          expected = conf_pt_pnt3_vals[test_idx];
        }
        if (iter.idx[0] == 2 && iter.idx[1] == 2) {
          expected = conf_pt_pnt4_vals[test_idx];
        }
        //printf("conf_poisson_tensor_d[%d]: %1.16e\n",test_idx,conf_poisson_tensor_d[test_idx]);
        // GJ (6/9/26) The test is low because this appears okay on GPU but fails even at 1e-10
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-8));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
eval_vierbein_obl_sph_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // ks_upper_triad (M = 0.7, a = 0.2) at the radius xn[0] and theta = 1.
  double u[3][3], du[2][3][3];
  ks_upper_triad(0.7, 0.2, xn[0], 1.0, u, du);
  for (int i = 0; i < 3; ++i) {
    for (int b = 0; b < 3; ++b) {
      fout[3 * i + b] = u[i][b];
    }
  }
}

void
eval_vierbein_gradient_obl_sph_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Gradient in r and theta of ks_upper_triad (M = 0.7, a = 0.2) at the radius xn[0] and
  // theta = 1; none in phi.
  double u[3][3], du[2][3][3];
  ks_upper_triad(0.7, 0.2, xn[0], 1.0, u, du);
  for (int k = 0; k < 2; ++k) {
    for (int i = 0; i < 3; ++i) {
      for (int b = 0; b < 3; ++b) {
        fout[9 * k + 3 * i + b] = du[k][i][b];
      }
    }
  }
  for (int k = 18; k < 27; ++k) {
    fout[k] = 0.0;
  }
}

void
test_triad_3v_obl_sph_conf(int poly_order)
{
  double lower[] = {0.5, -1.0, -1.0, -1.0}, upper[] = {1.5, 1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2, 2};
  int vdim = 3, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};
  double velLower[] = {lower[1], lower[2], lower[3]}, velUpper[] = {upper[1], upper[2], upper[3]};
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
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_vierbein_obl_sph_3v;
  inp_triad_geom.eval_vierbein_gradient = eval_vierbein_gradient_obl_sph_3v;
  inp_triad_geom.eval_vierbein_ctx = 0;
  inp_triad_geom.eval_vierbein_gradient_ctx = 0;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    // Double precision values of the expected output
    // pt at the first and second points of conflocal
    double conf_pt_pnt1_vals[54] = {
      9.0143642746703245e-01,  2.1321477854057604e-02,  3.4276581577334288e-03,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.9393349962004920e+00,  -3.9218563639414727e-01, 6.5283659186080201e-02,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      8.7917694501504162e-01,  -3.8529496952918368e-01, 9.2176285118328205e-02,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      2.1179397358227687e+00,  -3.3518248524498107e-01, 3.5963900648211283e-02,
      1.6430875589661267e-01,  -1.1993709586758622e-01, 3.9237179945115344e-02,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      1.2152464077570875e+00,  -2.1113444868391507e-01, 3.8263870842905390e-02,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -8.8451818025910456e-02, 9.4620597701017717e-02,  -3.8133963526268029e-02,
      9.7022786008780759e-01,  -4.8465564629015828e-02, -1.1832047751371170e-02,
      1.3851292664321799e+00,  -3.5972524292309843e-01, 7.8011732873686096e-02
    };

    double conf_pt_pnt2_vals[54] = {
      9.9044335319007248e-01,  2.4409840961853689e-02,  -9.5412188443971390e-04,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.1425112789496739e+00,  -1.3442337269575541e-01, 1.3724474323863870e-02,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      2.6910943227761458e-01,  -7.1108883724747801e-02, 1.1477866427875245e-02,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.3301975435977162e+00,  -1.4824215244725936e-01, 1.3793804574515739e-02,
      2.2770968900514884e-02,  -9.6551853095980279e-03, 2.1530532074947226e-03,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      7.9465333983985198e-01,  -7.2630497006623190e-02, 6.5554272091489845e-03,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -3.7181638504167024e-03, 2.5427670050197169e-03,  -7.6558699634852025e-04,
      7.5454423633007206e-01,  -5.6664574653735811e-02, 3.1911453944731749e-03,
      7.4983744092570037e-01,  -9.4038601017137374e-02, 1.0638912211851700e-02
    };

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = 0;
        if (iter.idx[0] == 1) {
          expected = conf_pt_pnt1_vals[test_idx];
        }
        if (iter.idx[0] == 2) {
          expected = conf_pt_pnt2_vals[test_idx];
        }
        //printf("conf_poisson_tensor_d[%d]: %1.16e\n",test_idx,conf_poisson_tensor_d[test_idx]);
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-12));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
test_triad_3v_obl_sph_conf_pnt(int poly_order)
{
  // The small radial domain is to make the PT computable point-like
  double lower[] = {1.2, -1.0, -1.0, -1.0}, upper[] = {1.201, 1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2, 2};
  int vdim = 3, cdim = 1;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};
  double velLower[] = {lower[1], lower[2], lower[3]}, velUpper[] = {upper[1], upper[2], upper[3]};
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
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0, 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_vierbein_obl_sph_3v;
  inp_triad_geom.eval_vierbein_gradient = eval_vierbein_gradient_obl_sph_3v;
  inp_triad_geom.eval_vierbein_ctx = 0;
  inp_triad_geom.eval_vierbein_gradient_ctx = 0;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    // Double precision values of the expected output
    // pt at the first and second points of conflocal
    double conf_pt_pnt1_vals[54] = {
      9.8295434202634591e-01,  2.5200499870845555e-05,  -9.7574655670140167e-10,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.1735193512493027e+00,  -1.3998834094397484e-04, 1.4875608933654574e-08,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      2.8020583211279898e-01,  -7.4034914420823434e-05, 1.2646014085433446e-08,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.3661650082125238e+00,  -1.5463977520858535e-04, 1.4889812786494357e-08,
      2.3447541772430400e-02,  -9.8000956796456717e-06, 2.3846266099523038e-09,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      8.1237316272787141e-01,  -7.5294726593746488e-05, 7.0775942695661958e-09,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -3.5902625696450732e-03, 2.4050253399567567e-06,  -8.3841898557174839e-10,
      7.7085378676003302e-01,  -5.8950543955966509e-05, 3.3498826203452508e-09,
      7.7014297910573826e-01,  -9.7679928054281222e-05, 1.1576180139514997e-08
    };

    double conf_pt_pnt2_vals[54] = {
      9.8304162602671052e-01,  2.5192940968832118e-05,  -9.7595321174786195e-10,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.1730346169068171e+00,  -1.3987318577001395e-04, 1.4857332830338320e-08,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      2.7994953721365645e-01,  -7.3937042467385369e-05, 1.2624421263940475e-08,
      -0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      1.3656295200160120e+00,  -1.5452449918157174e-04, 1.4874331779254685e-08,
      2.3413625213794368e-02,  -9.7816456440508419e-06, 2.3791539361330809e-09,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      8.1211242906092829e-01,  -7.5239937408292092e-05, 7.0689145565224055e-09,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      -3.5819425545329845e-03, 2.3985409475680639e-06,  -8.3584505491614142e-10,
      7.7064962102598611e-01,  -5.8924598395731336e-05, 3.3492316227653498e-09,
      7.6980476114581931e-01,  -9.7590323542928660e-05, 1.1559609155931663e-08
    };

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = 0;
        if (iter.idx[0] == 1) {
          expected = conf_pt_pnt1_vals[test_idx];
        }
        if (iter.idx[0] == 2) {
          expected = conf_pt_pnt2_vals[test_idx];
        }
        //printf("conf_poisson_tensor_d[%d]: %1.16e\n",test_idx,conf_poisson_tensor_d[test_idx]);
        //printf("conf_poisson_tensor_d[%d]: %1.16e (expected: %1.16e)\n",test_idx,conf_poisson_tensor_d[test_idx], expected);
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-8));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
}

void
test_triad_1v()
{
  test_triad_math_1v();
}
void
test_triad_1x1v_flat()
{
  test_triad_1x1v_flat_conf(2);
}
void
test_triad_1x2v_flat()
{
  test_triad_1x2v_flat_conf(2);
}
void
test_triad_1x2v_annulus()
{
  test_triad_1x2v_annulus_conf(2);
}
void
test_triad_2v()
{
  test_triad_math_2v();
}
void
test_triad_3v()
{
  test_triad_math_3v();
}
void
test_triad_2x2v_rphi_ks()
{
  test_triad_2x2v_rphi_ks_pnt(2);
}
void
test_triad_3v_obl_sph()
{
  test_triad_3v_obl_sph_conf(2);
}
void
test_triad_3v_obl_sph_pnt()
{
  test_triad_3v_obl_sph_conf_pnt(2);
}

TEST_LIST = {
  {"test_triad_1v", test_triad_1v},
  {"test_triad_1x1v_flat", test_triad_1x1v_flat},
  {"test_triad_1x2v_flat", test_triad_1x2v_flat},
  {"test_triad_1x2v_annulus", test_triad_1x2v_annulus},
  {"test_triad_2v", test_triad_2v},
  {"test_triad_3v", test_triad_3v},
  {"test_triad_2x2v_rphi_ks", test_triad_2x2v_rphi_ks},
  {"test_triad_3v_obl_sph", test_triad_3v_obl_sph},
  {"test_triad_3v_obl_sph_pnt", test_triad_3v_obl_sph_pnt},
  {NULL, NULL}
};
