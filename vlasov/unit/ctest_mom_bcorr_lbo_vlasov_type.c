// Tests for the Vlasov LBO boundary-correction moment-type constructor.
//
#include <acutest.h>

#include <gkyl_basis.h>
#include <gkyl_mom_type.h>
#include <gkyl_mom_bcorr_lbo_vlasov.h>
#include <gkyl_mom_bcorr_lbo_vlasov_priv.h>

void
test_bcorr_1x1v()
{
  int cdim = 1, vdim = 1, pdim = cdim + vdim;
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);

  // vBoundary holds [lower_v0, ..., upper_v0, ...] (2*vdim entries)
  double vBoundary[] = {-3.0, 3.0};
  struct gkyl_mom_type *momt = gkyl_mom_bcorr_lbo_vlasov_new(&cbasis, &pbasis, vBoundary, false);

  TEST_CHECK(momt->cdim == cdim);
  TEST_CHECK(momt->pdim == pdim);
  TEST_CHECK(momt->poly_order == poly_order);
  TEST_CHECK(momt->num_config == cbasis.num_basis);
  TEST_CHECK(momt->num_phase == pbasis.num_basis);
  // boundary correction produces (vdim+1) moments (momentum + energy)
  TEST_CHECK(momt->num_mom == vdim + 1);
  TEST_CHECK(momt->on_dev == momt);

  struct mom_type_bcorr_lbo_vlasov *bcorr =
    container_of(momt, struct mom_type_bcorr_lbo_vlasov, momt);
  TEST_CHECK(bcorr->vBoundary[0] == -3.0);
  TEST_CHECK(bcorr->vBoundary[vdim] == 3.0);
  TEST_CHECK(bcorr->kernel != 0);

  gkyl_mom_type_release(momt);
}

void
test_bcorr_1x2v()
{
  int cdim = 1, vdim = 2, pdim = cdim + vdim;
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);

  double vBoundary[] = {-2.0, -4.0, 2.0, 4.0};
  struct gkyl_mom_type *momt = gkyl_mom_bcorr_lbo_vlasov_new(&cbasis, &pbasis, vBoundary, false);

  TEST_CHECK(momt->num_mom == vdim + 1); // 3

  struct mom_type_bcorr_lbo_vlasov *bcorr =
    container_of(momt, struct mom_type_bcorr_lbo_vlasov, momt);
  TEST_CHECK(bcorr->vBoundary[0] == -2.0);
  TEST_CHECK(bcorr->vBoundary[1] == -4.0);
  TEST_CHECK(bcorr->vBoundary[vdim + 0] == 2.0);
  TEST_CHECK(bcorr->vBoundary[vdim + 1] == 4.0);

  gkyl_mom_type_release(momt);
}

void
test_bcorr_1x3v()
{
  int cdim = 1, vdim = 3, pdim = cdim + vdim;
  int poly_order = 2;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);

  double vBoundary[] = {-1.0, -2.0, -3.0, 1.0, 2.0, 3.0};
  struct gkyl_mom_type *momt = gkyl_mom_bcorr_lbo_vlasov_new(&cbasis, &pbasis, vBoundary, false);

  TEST_CHECK(momt->num_mom == vdim + 1); // 4

  struct mom_type_bcorr_lbo_vlasov *bcorr =
    container_of(momt, struct mom_type_bcorr_lbo_vlasov, momt);
  TEST_CHECK(bcorr->vBoundary[2] == -3.0);
  TEST_CHECK(bcorr->vBoundary[vdim + 2] == 3.0);

  gkyl_mom_type_release(momt);
}

// The p=1 hybrids select their own kernels: the Serendipity hybrid the _ser_p1 slots, the tensor
// hybrid the _tensor_p1 slots (the other family's kernels assume another coefficient layout).
static void
check_bcorr_hybrid(int cdim, int vdim, bool is_tensor, lbo_vlasov_momf_t kernel)
{
  struct gkyl_basis cbasis, pbasis;
  if (is_tensor) {
    gkyl_cart_modal_tensor(&cbasis, cdim, 1);
    gkyl_cart_modal_tensor_hybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_ser_hybrid(&pbasis, cdim, vdim);
  }
  double vBoundary[2 * GKYL_MAX_DIM];
  for (int d = 0; d < vdim; ++d) {
    vBoundary[d] = -3.0;
    vBoundary[vdim + d] = 3.0;
  }

  struct gkyl_mom_type *momt = gkyl_mom_bcorr_lbo_vlasov_new(&cbasis, &pbasis, vBoundary, false);

  TEST_CHECK(momt->num_config == cbasis.num_basis);
  TEST_CHECK(momt->num_phase == pbasis.num_basis);
  TEST_CHECK(momt->num_mom == vdim + 1);
  struct mom_type_bcorr_lbo_vlasov *bcorr =
    container_of(momt, struct mom_type_bcorr_lbo_vlasov, momt);
  TEST_CHECK(bcorr->kernel == kernel);

  gkyl_mom_type_release(momt);
}

void
test_bcorr_1x2v_ser_hybrid()
{
  check_bcorr_hybrid(1, 2, false, mom_bcorr_lbo_vlasov_1x2v_ser_p1);
}

void
test_bcorr_2x3v_ser_hybrid()
{
  check_bcorr_hybrid(2, 3, false, mom_bcorr_lbo_vlasov_2x3v_ser_p1);
}

void
test_bcorr_1x2v_tensor_hybrid()
{
  check_bcorr_hybrid(1, 2, true, mom_bcorr_lbo_vlasov_1x2v_tensor_p1);
}

void
test_bcorr_2x3v_tensor_hybrid()
{
  check_bcorr_hybrid(2, 3, true, mom_bcorr_lbo_vlasov_2x3v_tensor_p1);
}

TEST_LIST = {
  {"bcorr_1x1v", test_bcorr_1x1v},
  {"bcorr_1x2v", test_bcorr_1x2v},
  {"bcorr_1x3v", test_bcorr_1x3v},
  {"bcorr_1x2v_ser_hybrid", test_bcorr_1x2v_ser_hybrid},
  {"bcorr_2x3v_ser_hybrid", test_bcorr_2x3v_ser_hybrid},
  {"bcorr_1x2v_tensor_hybrid", test_bcorr_1x2v_tensor_hybrid},
  {"bcorr_2x3v_tensor_hybrid", test_bcorr_2x3v_tensor_hybrid},
  {NULL, NULL}
};
