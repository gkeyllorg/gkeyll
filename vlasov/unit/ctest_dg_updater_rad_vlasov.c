#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_dg_updater_rad_vlasov_priv.h>
#include <gkyl_hyper_dg_priv.h>

// Allocate array (filled with zeros).
static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  struct gkyl_array *a = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                                   gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

static void
test_boundary_flags(bool use_gpu)
{
  // Check that radiation drag closes both velocity boundaries and leaves
  // configuration boundaries open, on the host and optionally the device.
  const int dimensions[][2] = {{1, 1}, {1, 2}, {2, 3}};
  for (int test = 0; test < 3; ++test) {
    int cdim = dimensions[test][0], vdim = dimensions[test][1], pdim = cdim + vdim;
    double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
    int cells[GKYL_MAX_DIM], range_lower[GKYL_MAX_DIM], range_upper[GKYL_MAX_DIM];
    for (int d = 0; d < pdim; ++d) {
      lower[d] = -1;
      upper[d] = 1;
      cells[d] = 2;
      range_lower[d] = 1;
      range_upper[d] = 2;
    }

    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);

    struct gkyl_range conf_range;
    gkyl_range_init(&conf_range, cdim, range_lower, range_upper);

    struct gkyl_basis conf_basis, phase_basis;
    gkyl_cart_modal_serendip(&conf_basis, cdim, 1);
    gkyl_cart_modal_hybrid(&phase_basis, cdim, vdim);

    struct gkyl_array *nu = mkarr(use_gpu, conf_basis.num_basis, conf_range.volume);
    struct gkyl_array *moments =
      mkarr(use_gpu, (vdim + 1) * conf_basis.num_basis, conf_range.volume);

    struct gkyl_dg_lbo_vlasov_drag_auxfields aux = {.nuSum = nu, .nuPrimMomsSum = moments};
    struct gkyl_dg_updater_rad_vlasov *up =
      gkyl_dg_updater_rad_vlasov_new(&grid, &conf_basis, &phase_basis, &conf_range, &aux, use_gpu);

    struct gkyl_hyper_dg drag = *up->drag;
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      gkyl_cu_memcpy(&drag, up->drag->on_dev, sizeof drag, GKYL_CU_MEMCPY_D2H);
    }
#endif

    TEST_CHECK(drag.num_up_dirs == vdim);
    for (int d = 0; d < pdim; ++d) {
      TEST_CHECK(drag.zero_flux_flags[d] == (d >= cdim));
      TEST_MSG(
        "cdim=%d vdim=%d lower boundary d=%d flag=%d", cdim, vdim, d, drag.zero_flux_flags[d]
      );
      TEST_CHECK(drag.zero_flux_flags[d + pdim] == (d >= cdim));
      TEST_MSG(
        "cdim=%d vdim=%d upper boundary d=%d flag=%d", cdim, vdim, d, drag.zero_flux_flags[d + pdim]
      );
    }
    for (int d = 2 * pdim; d < 2 * GKYL_MAX_DIM; ++d) {
      TEST_CHECK(drag.zero_flux_flags[d] == 0);
    }

    gkyl_dg_updater_rad_vlasov_release(up);
    gkyl_array_release(nu);
    gkyl_array_release(moments);
  }
}

static void
test_boundary_flags_ho(void)
{
  test_boundary_flags(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_boundary_flags_dev(void)
{
  test_boundary_flags(true);
}
#endif

TEST_LIST = {
  {"radiation_boundary_flags_ho", test_boundary_flags_ho},
#ifdef GKYL_HAVE_CUDA
  {"radiation_boundary_flags_dev", test_boundary_flags_dev},
#endif
  {NULL, NULL}
};
