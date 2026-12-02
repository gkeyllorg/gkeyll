// Test construction of PKPM moment-type objects.
#include <acutest.h>

#include <gkyl_basis.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_mom_type.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_velocity_map.h>

// Velocity grid, range and map of a moment test (the identity map without a function).
struct test_vel_map {
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext;
  struct gkyl_basis basis;
  struct gkyl_vlasov_velocity_map *map;
};

static void
test_vel_map_init(struct test_vel_map *vm, double lower, double upper, int cells, evalf_t func)
{
  gkyl_rect_grid_init(&vm->grid, 1, &lower, &upper, &cells);
  int ghost[] = {0};
  gkyl_create_grid_ranges(&vm->grid, ghost, &vm->range_ext, &vm->range);
  gkyl_cart_modal_serendip(&vm->basis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp[GKYL_MAX_CDIM] = {{.eval_vmap = func}};
  vm->map = gkyl_vlasov_velocity_map_new(&vm->grid, &vm->range, &vm->basis, inp, false, false);
}

// The three sets of moments of a (cdim)x1v species: the kernel is set and the number of moments
// is that of the set.
static void
test_mom_pkpm(int cdim)
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, cdim + 1, poly_order);

  struct test_vel_map vm;
  test_vel_map_init(&vm, -4.0, 4.0, 8, 0);

  // Constraint moments [M0, M2, M0_G, M1, mu (3)], moments of the update (the constraint moments
  // and [M3, M1_G, m1 (3), m2/2 + n0 (3)]) and diagnostic moments [M0, M1, M2, M0_G, M3, M1_G, M4,
  // M2_G].
  enum gkyl_mom_pkpm_set mom_sets[3] = {
    GKYL_MOM_PKPM_CONSTRAINT, GKYL_MOM_PKPM_UPDATE, GKYL_MOM_PKPM_DIAG
  };
  int num_mom[3] = {7, 15, 8};
  for (int i = 0; i < 3; ++i) {
    struct gkyl_mom_type *momt = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_range = &vm.range,
      .vel_map = vm.map,
      .mass = 2.0,
      .mom_set = mom_sets[i],
      .use_gpu = false,
    });
    TEST_CHECK(momt->cdim == cdim);
    TEST_CHECK(momt->pdim == cdim + 1);
    TEST_CHECK(momt->poly_order == 1);
    TEST_CHECK(momt->num_config == cbasis.num_basis);
    TEST_CHECK(momt->num_phase == pbasis.num_basis);
    TEST_CHECK(momt->num_mom == num_mom[i]);
    TEST_CHECK(momt->kernel != NULL);
    gkyl_mom_type_release(momt);
  }
  gkyl_vlasov_velocity_map_release(vm.map);
}

void
test_mom_pkpm_1x1v_p1()
{
  test_mom_pkpm(1);
}

void
test_mom_pkpm_2x1v_p1()
{
  test_mom_pkpm(2);
}

void
test_mom_pkpm_3x1v_p1()
{
  test_mom_pkpm(3);
}

TEST_LIST = {
  {"mom_pkpm_1x1v_p1", test_mom_pkpm_1x1v_p1},
  {"mom_pkpm_2x1v_p1", test_mom_pkpm_2x1v_p1},
  {"mom_pkpm_3x1v_p1", test_mom_pkpm_3x1v_p1},
  {NULL, NULL}
};
