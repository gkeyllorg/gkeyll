// Tests for the Vlasov LBO diffusion DG equation object constructor.
//
#include <acutest.h>

#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_dg_lbo_vlasov_diff.h>
#include <gkyl_dg_lbo_vlasov_diff_priv.h>

void
test_lbo_diff_1x1v()
{
  int cdim = 1, vdim = 1, pdim = cdim + vdim;
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);

  double lower[] = {0.0, -3.0};
  double upper[] = {1.0, 3.0};
  int cells[] = {8, 16};
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);

  struct gkyl_range crange;
  gkyl_range_init_from_shape(&crange, cdim, (int[]){8});

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_vlasov_diff_new(&cbasis, &pbasis, &crange, &pgrid, false);

  TEST_CHECK(eqn->num_equations == 1);
  TEST_CHECK(eqn->vol_term != 0);
  TEST_CHECK(eqn->on_dev == eqn);

  struct dg_lbo_vlasov_diff *diff = container_of(eqn, struct dg_lbo_vlasov_diff, eqn);
  TEST_CHECK(diff->cdim == cdim);
  TEST_CHECK(diff->vdim == vdim);
  TEST_CHECK(diff->pdim == pdim);
  TEST_CHECK(diff->num_cbasis == cbasis.num_basis);
  TEST_CHECK(diff->conf_range.volume == 8);
  TEST_CHECK(diff->viMax[0] == 3.0);
  TEST_CHECK(diff->vMaxSq == 9.0);
  TEST_CHECK(diff->auxfields.nuSum == 0);
  TEST_CHECK(diff->auxfields.nuPrimMomsSum == 0);

  gkyl_dg_eqn_release(eqn);
}

void
test_lbo_diff_1x2v()
{
  int cdim = 1, vdim = 2, pdim = cdim + vdim;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_tensor_hybrid(&pbasis, cdim, vdim);

  double lower[] = {0.0, -2.0, -4.0};
  double upper[] = {1.0, 2.0, 4.0};
  int cells[] = {4, 8, 8};
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);

  struct gkyl_range crange;
  gkyl_range_init_from_shape(&crange, cdim, (int[]){4});

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_vlasov_diff_new(&cbasis, &pbasis, &crange, &pgrid, false);

  TEST_CHECK(eqn->num_equations == 1);

  struct dg_lbo_vlasov_diff *diff = container_of(eqn, struct dg_lbo_vlasov_diff, eqn);
  TEST_CHECK(diff->cdim == cdim);
  TEST_CHECK(diff->vdim == vdim);
  TEST_CHECK(diff->pdim == pdim);
  TEST_CHECK(diff->viMax[0] == 2.0);
  TEST_CHECK(diff->viMax[1] == 4.0);
  TEST_CHECK(diff->vMaxSq == 16.0);

  gkyl_dg_eqn_release(eqn);
}

void
test_lbo_diff_2x2v()
{
  int cdim = 2, vdim = 2, pdim = cdim + vdim;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_tensor_hybrid(&pbasis, cdim, vdim);

  double lower[] = {0.0, 0.0, -5.0, -6.0};
  double upper[] = {1.0, 1.0, 5.0, 6.0};
  int cells[] = {4, 4, 8, 8};
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);

  struct gkyl_range crange;
  gkyl_range_init_from_shape(&crange, cdim, (int[]){4, 4});

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_vlasov_diff_new(&cbasis, &pbasis, &crange, &pgrid, false);

  struct dg_lbo_vlasov_diff *diff = container_of(eqn, struct dg_lbo_vlasov_diff, eqn);
  TEST_CHECK(diff->cdim == cdim);
  TEST_CHECK(diff->vdim == vdim);
  TEST_CHECK(diff->pdim == pdim);
  TEST_CHECK(diff->conf_range.volume == 16);
  TEST_CHECK(diff->viMax[0] == 5.0);
  TEST_CHECK(diff->viMax[1] == 6.0);
  TEST_CHECK(diff->vMaxSq == 36.0);

  gkyl_dg_eqn_release(eqn);
}

// The p=1 hybrids select their own kernels: the Serendipity hybrid the _ser_p1 slots, the tensor
// hybrid the _tensor_p1 slots (the other family's kernels assume another coefficient layout).
// The volume kernels are static wrappers in the private header, one copy per translation unit,
// so the selection is checked on the surface and boundary-surface kernels.
static void
check_diff_hybrid(
  int cdim, int vdim, bool is_tensor, const lbo_vlasov_diff_surf_t surf[],
  const lbo_vlasov_diff_boundary_surf_t boundary_surf[]
)
{
  int pdim = cdim + vdim;
  struct gkyl_basis cbasis, pbasis;
  if (is_tensor) {
    gkyl_cart_modal_tensor(&cbasis, cdim, 1);
    gkyl_cart_modal_tensor_hybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_ser_hybrid(&pbasis, cdim, vdim);
  }

  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0;
    cells[d] = 2;
  }
  for (int d = cdim; d < pdim; ++d) {
    lower[d] = -3.0;
    upper[d] = 3.0;
    cells[d] = 4;
  }
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);

  struct gkyl_range crange;
  gkyl_range_init_from_shape(&crange, cdim, cells);

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_vlasov_diff_new(&cbasis, &pbasis, &crange, &pgrid, false);

  struct dg_lbo_vlasov_diff *diff = container_of(eqn, struct dg_lbo_vlasov_diff, eqn);
  TEST_CHECK(diff->num_cbasis == cbasis.num_basis);
  TEST_CHECK(eqn->vol_term != 0);
  for (int d = 0; d < vdim; ++d) {
    TEST_CHECK(diff->surf[d] == surf[d]);
    TEST_CHECK(diff->boundary_surf[d] == boundary_surf[d]);
  }

  gkyl_dg_eqn_release(eqn);
}

void
test_lbo_diff_1x2v_ser_hybrid()
{
  check_diff_hybrid(
    1, 2, false,
    (lbo_vlasov_diff_surf_t[]){
      lbo_vlasov_diff_surfvx_1x2v_ser_p1,
      lbo_vlasov_diff_surfvy_1x2v_ser_p1,
    },
    (lbo_vlasov_diff_boundary_surf_t[]){
      lbo_vlasov_diff_boundary_surfvx_1x2v_ser_p1,
      lbo_vlasov_diff_boundary_surfvy_1x2v_ser_p1,
    }
  );
}

void
test_lbo_diff_2x3v_ser_hybrid()
{
  check_diff_hybrid(
    2, 3, false,
    (lbo_vlasov_diff_surf_t[]){
      lbo_vlasov_diff_surfvx_2x3v_ser_p1,
      lbo_vlasov_diff_surfvy_2x3v_ser_p1,
      lbo_vlasov_diff_surfvz_2x3v_ser_p1,
    },
    (lbo_vlasov_diff_boundary_surf_t[]){
      lbo_vlasov_diff_boundary_surfvx_2x3v_ser_p1,
      lbo_vlasov_diff_boundary_surfvy_2x3v_ser_p1,
      lbo_vlasov_diff_boundary_surfvz_2x3v_ser_p1,
    }
  );
}

void
test_lbo_diff_1x2v_tensor_hybrid()
{
  check_diff_hybrid(
    1, 2, true,
    (lbo_vlasov_diff_surf_t[]){
      lbo_vlasov_diff_surfvx_1x2v_tensor_p1,
      lbo_vlasov_diff_surfvy_1x2v_tensor_p1,
    },
    (lbo_vlasov_diff_boundary_surf_t[]){
      lbo_vlasov_diff_boundary_surfvx_1x2v_tensor_p1,
      lbo_vlasov_diff_boundary_surfvy_1x2v_tensor_p1,
    }
  );
}

void
test_lbo_diff_2x3v_tensor_hybrid()
{
  check_diff_hybrid(
    2, 3, true,
    (lbo_vlasov_diff_surf_t[]){
      lbo_vlasov_diff_surfvx_2x3v_tensor_p1,
      lbo_vlasov_diff_surfvy_2x3v_tensor_p1,
      lbo_vlasov_diff_surfvz_2x3v_tensor_p1,
    },
    (lbo_vlasov_diff_boundary_surf_t[]){
      lbo_vlasov_diff_boundary_surfvx_2x3v_tensor_p1,
      lbo_vlasov_diff_boundary_surfvy_2x3v_tensor_p1,
      lbo_vlasov_diff_boundary_surfvz_2x3v_tensor_p1,
    }
  );
}

TEST_LIST = {
  {"lbo_diff_1x1v", test_lbo_diff_1x1v},
  {"lbo_diff_1x2v", test_lbo_diff_1x2v},
  {"lbo_diff_2x2v", test_lbo_diff_2x2v},
  {"lbo_diff_1x2v_ser_hybrid", test_lbo_diff_1x2v_ser_hybrid},
  {"lbo_diff_2x3v_ser_hybrid", test_lbo_diff_2x3v_ser_hybrid},
  {"lbo_diff_1x2v_tensor_hybrid", test_lbo_diff_1x2v_tensor_hybrid},
  {"lbo_diff_2x3v_tensor_hybrid", test_lbo_diff_2x3v_tensor_hybrid},
  {NULL, NULL}
};
