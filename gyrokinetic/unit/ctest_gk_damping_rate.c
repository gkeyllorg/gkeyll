#include <acutest.h>
#include <gkyl_array_ops.h>
#include <gkyl_gk_damping_rate.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>

static struct gkyl_array *
mkarr(bool use_gpu, int nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static void
input_profile(double t, const double *x, double *out, void *ctx)
{
  out[0] = 0.2 + x[0]; // Both signs, with nonzero DG slope.
}

static void
jacobian_profile(double t, const double *x, double *out, void *ctx)
{
  out[0] = 1.0 + 0.1 * x[0];
}

static void
varying_density_input(double t, const double *x, double *out, void *ctx)
{
  out[0] = (1.0 + 0.2 * x[0]) * (0.2 + x[0]);
}

static void
varying_density_Jn(double t, const double *x, double *out, void *ctx)
{
  out[0] = (1.0 + 0.2 * x[0]) * (1.0 + 0.1 * x[0]);
}

static void
test_gk_damping_rate(int cdim, int poly_order, bool use_gpu)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  double lower[] = {-1.0, -1.0, -1.0, -1.0}, upper[] = {1.0, 1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2, 2}, ghost[] = {1, 1, 1, 1};
  struct gkyl_rect_grid grid, phase_grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&phase_grid, cdim + 1, lower, upper, cells);
  struct gkyl_range local, ext, phase_local, phase_ext;
  gkyl_create_grid_ranges(&grid, ghost, &ext, &local);
  gkyl_create_grid_ranges(&phase_grid, ghost, &phase_ext, &phase_local);
  struct gkyl_array *input_ho = mkarr(false, basis.num_basis, ext.volume);
  struct gkyl_array *jac_ho = mkarr(false, basis.num_basis, ext.volume);
  struct gkyl_array *rate_ho = mkarr(false, basis.num_basis, ext.volume);
  struct gkyl_array *cfl_ho = mkarr(false, 1, phase_ext.volume);
  struct gkyl_array *input = mkarr(use_gpu, basis.num_basis, ext.volume);
  struct gkyl_array *jac = mkarr(use_gpu, basis.num_basis, ext.volume);
  struct gkyl_array *Jn = mkarr(use_gpu, basis.num_basis, ext.volume);
  struct gkyl_array *rate = mkarr(use_gpu, basis.num_basis, ext.volume);
  struct gkyl_array *cfl = mkarr(use_gpu, 1, phase_ext.volume);
  struct gkyl_proj_on_basis *proj_input =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 2, 1, input_profile, NULL);
  struct gkyl_proj_on_basis *proj_jac =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 2, 1, jacobian_profile, NULL);
  gkyl_proj_on_basis_advance(proj_input, 0.0, &local, input_ho);
  gkyl_proj_on_basis_advance(proj_jac, 0.0, &local, jac_ho);
  gkyl_array_copy(input, input_ho);
  gkyl_array_copy(jac, jac_ho);
  gkyl_gk_damping_rate *up = gkyl_gk_damping_rate_new(&basis, poly_order + 2, 0.5, use_gpu);

  // Changing the density exercises stage refresh, the floor, vacuum, and negative density.
  double densities[] = {2.0, 0.125, 0.0, -1.0};
  for (int s = 0; s < 4; s++) {
    gkyl_array_set(Jn, densities[s], jac);
    gkyl_array_clear(rate, 17.0);
    gkyl_array_clear(cfl, 3.0);
    gkyl_gk_damping_rate_advance(up, &local, input, Jn, jac, rate);
    gkyl_gk_damping_rate_cfl(up, &local, &phase_local, rate, cfl);
    gkyl_array_copy(rate_ho, rate);
    gkyl_array_copy(cfl_ho, cfl);
    double denom = fmax(densities[s], 0.5);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &ext);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&ext, iter.idx);
      const double *got = gkyl_array_cfetch(rate_ho, loc);
      const double *R = gkyl_array_cfetch(input_ho, loc);
      for (int k = 0; k < basis.num_basis; k++) {
        double expected = gkyl_range_contains_idx(&local, iter.idx) ? R[k] / denom : 17.0;
        TEST_CHECK(gkyl_compare(got[k], expected, 1e-12));
      }
    }
    gkyl_range_iter_init(&iter, &phase_ext);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&phase_ext, iter.idx);
      double got = ((const double *)gkyl_array_cfetch(cfl_ho, loc))[0];
      double expected = 3.0;
      if (gkyl_range_contains_idx(&phase_local, iter.idx)) {
        double xc[GKYL_MAX_DIM];
        gkyl_rect_grid_cell_center(&phase_grid, iter.idx, xc);
        expected += (fabs(0.2 + xc[0]) + 0.5 * grid.dx[0]) / denom;
      }
      TEST_CHECK(gkyl_compare(got, expected, 1e-12));
    }
  }
  if (poly_order == 2) {
    // All fields are represented exactly: R=n*(0.2+x), Jn=J*n, n=1+0.2*x.
    // The quotient must recover the linear profile, including every DG mode.
    struct gkyl_array *expected_ho = mkarr(false, basis.num_basis, ext.volume);
    gkyl_array_copy(expected_ho, input_ho);
    struct gkyl_proj_on_basis *proj_R =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 2, 1, varying_density_input, NULL);
    struct gkyl_proj_on_basis *proj_Jn =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 2, 1, varying_density_Jn, NULL);
    gkyl_proj_on_basis_advance(proj_R, 0.0, &local, input_ho);
    gkyl_proj_on_basis_advance(proj_Jn, 0.0, &local, jac_ho);
    gkyl_array_copy(input, input_ho);
    gkyl_array_copy(Jn, jac_ho);
    gkyl_gk_damping_rate_advance(up, &local, input, Jn, jac, rate);
    gkyl_array_copy(rate_ho, rate);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      const double *got = gkyl_array_cfetch(rate_ho, loc);
      const double *expected = gkyl_array_cfetch(expected_ho, loc);
      for (int k = 0; k < basis.num_basis; k++) {
        TEST_CHECK(gkyl_compare(got[k], expected[k], 1e-12));
      }
    }
    gkyl_array_release(expected_ho);
    gkyl_proj_on_basis_release(proj_R);
    gkyl_proj_on_basis_release(proj_Jn);
  }
  gkyl_gk_damping_rate_release(up);
  gkyl_proj_on_basis_release(proj_input);
  gkyl_proj_on_basis_release(proj_jac);
  gkyl_array_release(input_ho);
  gkyl_array_release(jac_ho);
  gkyl_array_release(rate_ho);
  gkyl_array_release(cfl_ho);
  gkyl_array_release(input);
  gkyl_array_release(jac);
  gkyl_array_release(Jn);
  gkyl_array_release(rate);
  gkyl_array_release(cfl);
}

static void
test_gk_damping_rate_ho(void)
{
  for (int cdim = 1; cdim <= 3; cdim++) {
    for (int p = 1; p <= 2; p++) {
      test_gk_damping_rate(cdim, p, false);
    }
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_gk_damping_rate_cu(void)
{
  for (int cdim = 1; cdim <= 3; cdim++) {
    for (int p = 1; p <= 2; p++) {
      test_gk_damping_rate(cdim, p, true);
    }
  }
}
#endif

TEST_LIST = {
  {"gk_damping_rate_ho", test_gk_damping_rate_ho},
#ifdef GKYL_HAVE_CUDA
  {"gk_damping_rate_cu", test_gk_damping_rate_cu},
#endif
  {NULL, NULL}
};
