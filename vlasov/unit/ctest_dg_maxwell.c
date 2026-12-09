#include <acutest.h>

#include <math.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_priv.h>
#include <gkyl_dg_maxwell_ser_p2_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>

void
test_dg_max_ho()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);

  // Identity position map providing the (required) conf-space Jacobian.
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {8}, ghost[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range crange, crange_ext;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, false);

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = 0,
    .lightSpeed = 1.0,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.5,
    .mgnErrorSpeedFactor = 0.25,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);

  TEST_CHECK(eqn->num_equations == 8);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);

  TEST_CHECK(maxwell->maxwell_data.c == 1.0);
  TEST_CHECK(maxwell->maxwell_data.chi == 0.5);
  TEST_CHECK(maxwell->maxwell_data.gamma == 0.25);

  struct dg_maxwell *m_on_dev = container_of(eqn->on_dev, struct dg_maxwell, eqn);

  TEST_CHECK(m_on_dev->maxwell_data.c == 1.0);
  TEST_CHECK(m_on_dev->maxwell_data.chi == 0.5);
  TEST_CHECK(m_on_dev->maxwell_data.gamma == 0.25);

  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_position_map_release(pos_map);
}

#ifdef GKYL_HAVE_CUDA

int cu_maxwell_test(const struct gkyl_dg_eqn *eqn);

void
test_dg_max_dev()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);

  // Identity position map providing the (required) conf-space Jacobian.
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {8}, ghost[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range crange, crange_ext;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, true);

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = 0,
    .lightSpeed = 1.0,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.5,
    .mgnErrorSpeedFactor = 0.25,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);

  TEST_CHECK(maxwell->maxwell_data.c == 1.0);
  TEST_CHECK(maxwell->maxwell_data.chi == 0.5);
  TEST_CHECK(maxwell->maxwell_data.gamma == 0.25);

  // call CUDA test
  /* int nfail = cu_maxwell_test(eqn->on_dev); */

  /* TEST_CHECK( nfail == 0 ); */

  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_position_map_release(pos_map);
}

static void
check_dg_maxwell_ser_p2_dim(int cdim, bool nonuniform_jacob)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 2);
  TEST_CHECK(gkyl_dg_maxwell_ser_p2_supported(&basis, GKYL_FIELD_E_B, true));
  TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&basis, GKYL_FIELD_E_B, false));
  TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&basis, GKYL_FIELD_PHI, true));

  double lower[3] = {-0.3, 0.2, -0.5}, upper[3] = {1.4, 2.7, 0.9};
  int cells[3] = {cdim == 1 ? 11 : (cdim == 2 ? 5 : 3), cdim == 2 ? 5 : 3, 3};
  int ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range crng_ext, crng;
  gkyl_create_grid_ranges(&grid, ghost, &crng_ext, &crng);

  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap =
    gkyl_vlasov_position_map_new(&grid, &crng, &crng_ext, &basis, inp_pmap, false);
  struct gkyl_array *jac_ho = gkyl_array_new(GKYL_DOUBLE, pmap->jacob_pos->ncomp, crng_ext.volume);
  gkyl_array_copy(jac_ho, pmap->jacob_pos);
  if (nonuniform_jacob) {
    for (long c = 0; c < crng_ext.volume; ++c) {
      double *jp = gkyl_array_fetch(jac_ho, c);
      for (int d = 0; d < cdim; ++d) {
        jp[3 * d] = 1.15 + 0.45 * sin(0.29 * (double)(c + 1) + 0.7 * (double)d);
      }
    }
  }
  struct gkyl_array *jac_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, jac_ho->ncomp, crng_ext.volume);
  gkyl_array_copy(jac_cu, jac_ho);

  size_t nc = (size_t)(8 * basis.num_basis);
  struct gkyl_array *em_ho = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *rhs_ho = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *cfl_ho = gkyl_array_new(GKYL_DOUBLE, 1, crng_ext.volume);
  for (long c = 0; c < crng_ext.volume; ++c) {
    double *ep = gkyl_array_fetch(em_ho, c);
    for (size_t k = 0; k < nc; ++k) {
      double x = (double)(c * 37 + (long)k * 13 + (1 + cdim) * 101);
      ep[k] = 0.7 * sin(0.173 * x + 0.31) + 0.3 * cos(0.089 * x - 0.19);
    }
  }
  gkyl_array_clear(rhs_ho, 0.0);
  gkyl_array_clear(cfl_ho, 0.0);

  struct gkyl_dg_maxwell_inp minp = {
    .cbasis = &basis,
    .crange = &crng,
    .jacob_pos = jac_ho,
    .lightSpeed = 2.3,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.7,
    .mgnErrorSpeedFactor = 0.45,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn_ho = gkyl_dg_maxwell_inew(&minp);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zf[2 * GKYL_MAX_DIM] = {0};
  gkyl_hyper_dg *slvr_ho = gkyl_hyper_dg_new(&grid, &basis, eqn_ho, cdim, up_dirs, zf, 1, false);
  gkyl_hyper_dg_advance(slvr_ho, &crng, em_ho, cfl_ho, rhs_ho);

  struct gkyl_array *em_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *rhs_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *cfl_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, crng_ext.volume);
  gkyl_array_copy(em_cu, em_ho);
  gkyl_array_clear(rhs_cu, 0.0);
  gkyl_array_clear(cfl_cu, 0.0);
  struct gkyl_dg_maxwell_ser_p2_inp finp = {
    .grid = &grid,
    .conf_range = &crng,
    .jacob_pos = jac_cu,
    .light_speed = 2.3,
    .elc_error_speed_factor = 0.7,
    .mgn_error_speed_factor = 0.45,
    .is_identity_jacob = !nonuniform_jacob,
  };
  gkyl_dg_maxwell_ser_p2_advance_cu(&finp, em_cu, cfl_cu, rhs_cu);

  struct gkyl_array *rhs_g = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *cfl_g = gkyl_array_new(GKYL_DOUBLE, 1, crng_ext.volume);
  gkyl_array_copy(rhs_g, rhs_cu);
  gkyl_array_copy(cfl_g, cfl_cu);

  double r_num = 0.0, r_den = 0.0, c_num = 0.0, c_den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &crng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&crng, it.idx);
    const double *rh = gkyl_array_cfetch(rhs_ho, loc), *rg = gkyl_array_cfetch(rhs_g, loc);
    const double *ch = gkyl_array_cfetch(cfl_ho, loc), *cg = gkyl_array_cfetch(cfl_g, loc);
    for (size_t k = 0; k < nc; ++k) {
      double d = rg[k] - rh[k];
      r_num += d * d;
      r_den += rh[k] * rh[k];
    }
    double dc = cg[0] - ch[0];
    c_num += dc * dc;
    c_den += ch[0] * ch[0];
  }
  TEST_CHECK(r_den > 0.0 && sqrt(r_num / r_den) < 1e-12);
  TEST_CHECK(c_den > 0.0 && sqrt(c_num / c_den) < 1e-12);

  gkyl_hyper_dg_release(slvr_ho);
  gkyl_dg_eqn_release(eqn_ho);
  gkyl_array_release(cfl_g);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_cu);
  gkyl_array_release(rhs_cu);
  gkyl_array_release(em_cu);
  gkyl_array_release(cfl_ho);
  gkyl_array_release(rhs_ho);
  gkyl_array_release(em_ho);
  gkyl_array_release(jac_cu);
  gkyl_array_release(jac_ho);
  gkyl_vlasov_position_map_release(pmap);
}

void
test_dg_maxwell_ser_p2_dev(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    check_dg_maxwell_ser_p2_dim(cdim, false);
    check_dg_maxwell_ser_p2_dim(cdim, true);
  }
}

#endif

TEST_LIST = {
  {"dg_max_ho", test_dg_max_ho},
#ifdef GKYL_HAVE_CUDA
  {"dg_max_dev", test_dg_max_dev},
  {"dg_maxwell_ser_p2_dev", test_dg_maxwell_ser_p2_dev},
#endif
  {NULL, NULL}
};
