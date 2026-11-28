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

void
test_mom_pkpm_1x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, poly_order); // 1X
  gkyl_cart_modal_serendip(&pbasis, 2, poly_order); // 1X1V

  // Moments of the update: [M0, M2, M0_G, M1, M3, M1_G] of F and G, int (1, w, w^2) M0_perp dw
  // and int N_perp dw (three components each).
  struct test_vel_map vm;
  test_vel_map_init(&vm, -4.0, 4.0, 8, 0);

  struct gkyl_mom_type *m = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = 1.0,
    .is_diag = false,
    .use_gpu = false,
  });
  TEST_CHECK(m->cdim == 1);
  TEST_CHECK(m->pdim == 2);
  TEST_CHECK(m->poly_order == 1);
  TEST_CHECK(m->num_config == cbasis.num_basis);
  TEST_CHECK(m->num_phase == pbasis.num_basis);
  TEST_CHECK(m->num_mom == 18);
  TEST_CHECK(m->kernel != NULL);

  // Diagnostic moments has 8 components.
  struct gkyl_mom_type *md = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = 2.0,
    .is_diag = true,
    .use_gpu = false,
  });
  TEST_CHECK(md->num_mom == 8);
  TEST_CHECK(md->cdim == 1);
  TEST_CHECK(md->kernel != NULL);

  gkyl_mom_type_release(m);
  gkyl_vlasov_velocity_map_release(vm.map);
  gkyl_mom_type_release(md);
}

void
test_mom_pkpm_2x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, poly_order); // 2X
  gkyl_cart_modal_serendip(&pbasis, 3, poly_order); // 2X1V

  struct test_vel_map vm;
  test_vel_map_init(&vm, -4.0, 4.0, 8, 0);

  struct gkyl_mom_type *m = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = 1.0,
    .is_diag = false,
    .use_gpu = false,
  });
  TEST_CHECK(m->cdim == 2);
  TEST_CHECK(m->pdim == 3);
  TEST_CHECK(m->num_mom == 18);
  struct gkyl_mom_type *md = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = 1.0,
    .is_diag = true,
    .use_gpu = false,
  });
  TEST_CHECK(md->num_mom == 8);
  gkyl_mom_type_release(m);
  gkyl_vlasov_velocity_map_release(vm.map);
  gkyl_mom_type_release(md);
}

void
test_mom_pkpm_3x1v_p1()
{
  int poly_order = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 3, poly_order); // 3X
  gkyl_cart_modal_serendip(&pbasis, 4, poly_order); // 3X1V

  struct test_vel_map vm;
  test_vel_map_init(&vm, -4.0, 4.0, 8, 0);

  struct gkyl_mom_type *m = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = 1.0,
    .is_diag = false,
    .use_gpu = false,
  });
  TEST_CHECK(m->cdim == 3);
  TEST_CHECK(m->pdim == 4);
  TEST_CHECK(m->num_mom == 18);
  TEST_CHECK(m->kernel != NULL);
  gkyl_mom_type_release(m);
  gkyl_vlasov_velocity_map_release(vm.map);
}

TEST_LIST = {
  {"mom_pkpm_1x1v_p1", test_mom_pkpm_1x1v_p1},
  {"mom_pkpm_2x1v_p1", test_mom_pkpm_2x1v_p1},
  {"mom_pkpm_3x1v_p1", test_mom_pkpm_3x1v_p1},
  {NULL, NULL}
};
