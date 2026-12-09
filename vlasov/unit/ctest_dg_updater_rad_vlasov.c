#include <acutest.h>
#include <math.h>
#include <string.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_updater_rad_vlasov_priv.h>
#include <gkyl_dg_vlasov_calc_radiation.h>
#include <gkyl_dg_vlasov_calc_radiation_priv.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_vlasov_velocity_map.h>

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

static void
check_rad_fast_case(
  int vdim, int poly_order, enum gkyl_basis_type b_type, enum gkyl_vlasov_radiation_id rad_id
)
{
  double lo[3] = {-1.0, -1.0, -1.0}, up[3] = {1.0, 1.0, 1.0};
  int cells[3] = {2, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, vdim, lo, up, cells);
  struct gkyl_range local, local_ext, empty;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  int elo[3] = {local.lower[0], local.lower[1], local.lower[2]};
  int eup[3] = {local.lower[0] - 1, local.upper[1], local.upper[2]};
  gkyl_sub_range_init(&empty, &local, elo, eup);

  struct gkyl_basis basis;
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&basis, vdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(&basis, vdim, poly_order);
  }

  long vmap_nc = 4 * vdim;
  struct gkyl_array *vmap_h = mkarr(false, vmap_nc, local_ext.volume);
  struct gkyl_array *vmap_d = mkarr(true, vmap_nc, local_ext.volume);
  for (long i = 0; i < local_ext.volume; ++i) {
    double *p = gkyl_array_fetch(vmap_h, i);
    for (long k = 0; k < vmap_nc; ++k) {
      p[k] = 0.15 * (double)(k + 1) + 0.003 * (double)(i % 13) - 0.5;
    }
  }
  gkyl_array_copy(vmap_d, vmap_h);

  struct gkyl_vlasov_velocity_map vm_h, vm_d;
  memset(&vm_h, 0, sizeof(vm_h));
  memset(&vm_d, 0, sizeof(vm_d));
  vm_h.vmap = vmap_h;
  vm_d.vmap = vmap_d;

  long rad_nc = vdim * basis.num_basis;
  struct gkyl_array *rad_h = mkarr(false, rad_nc, local_ext.volume);
  struct gkyl_array *rad_d = mkarr(true, rad_nc, local_ext.volume);
  struct gkyl_array *rad_g = mkarr(false, rad_nc, local_ext.volume);
  gkyl_dg_vlasov_calc_radiation(&grid, &basis, &local, rad_id, &vm_h, 2.5, 0.3, rad_h, false);
  gkyl_dg_vlasov_calc_radiation(&grid, &basis, &local, rad_id, &vm_d, 2.5, 0.3, rad_d, true);
  gkyl_array_copy(rad_g, rad_d);

  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &local);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&local, it.idx);
    const double *ph = gkyl_array_cfetch(rad_h, loc), *pg = gkyl_array_cfetch(rad_g, loc);
    for (long k = 0; k < rad_nc; ++k) {
      double d = pg[k] - ph[k];
      num += d * d;
      den += ph[k] * ph[k];
    }
  }
  TEST_CHECK(den > 0.0 && sqrt(num / den) < 1e-12);

  // Empty range must be a no-op.
  gkyl_array_clear(rad_d, 1.0);
  gkyl_dg_vlasov_calc_radiation(&grid, &basis, &empty, rad_id, &vm_d, 2.5, 0.3, rad_d, true);
  gkyl_array_copy(rad_g, rad_d);
  TEST_CHECK(
    ((const double *)gkyl_array_cfetch(rad_g, gkyl_range_idx(&local, local.lower)))[0] == 1.0
  );

  gkyl_array_release(rad_g);
  gkyl_array_release(rad_d);
  gkyl_array_release(rad_h);
  gkyl_array_release(vmap_d);
  gkyl_array_release(vmap_h);
}

static void
test_dg_updater_rad_vlasov_fast_dev(void)
{
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 2, GKYL_VM_CURVATURE_RADIATION
  ));
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 2, GKYL_VM_COMPTON_RADIATION
  ));
  TEST_CHECK(!gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, GKYL_VM_COMPTON_RADIATION
  ));
  check_rad_fast_case(1, 1, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_COMPTON_RADIATION);
  check_rad_fast_case(1, 3, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION);
  check_rad_fast_case(3, 2, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_COMPTON_RADIATION);
  check_rad_fast_case(3, 2, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION);
  check_rad_fast_case(2, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_COMPTON_RADIATION);
  check_rad_fast_case(3, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_CURVATURE_RADIATION);
}
#endif

TEST_LIST = {
  {"radiation_boundary_flags_ho", test_boundary_flags_ho},
#ifdef GKYL_HAVE_CUDA
  {"radiation_boundary_flags_dev", test_boundary_flags_dev},
  {"dg_updater_rad_vlasov_fast_dev", test_dg_updater_rad_vlasov_fast_dev},
#endif
  {NULL, NULL}
};
