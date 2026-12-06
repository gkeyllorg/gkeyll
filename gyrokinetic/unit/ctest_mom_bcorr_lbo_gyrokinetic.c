// Test construction of the gyrokinetic LBO boundary-correction moment type.
// Verifies the returned gkyl_mom_type carries the expected dim/basis fields,
// that num_mom == 2 (parallel-velocity + energy corrections), and that
// acquire/release reference counting works. Uses an identity velocity map.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>
#include <math.h>

static struct gkyl_velocity_map *
make_identity_vmap(int cdim, int vdim, double *plower, double *pupper, int *pcells)
{
  int pdim = cdim + vdim;

  double vlower[3], vupper[3];
  int vcells[3];
  for (int d = 0; d < vdim; d++) {
    vlower[d] = plower[cdim + d];
    vupper[d] = pupper[cdim + d];
    vcells[d] = pcells[cdim + d];
  }

  struct gkyl_rect_grid grid, vgrid;
  gkyl_rect_grid_init(&grid, pdim, plower, pupper, pcells);
  gkyl_rect_grid_init(&vgrid, vdim, vlower, vupper, vcells);

  int ghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int vghost[3] = {0};
  struct gkyl_range vlocal, vlocal_ext;
  gkyl_create_grid_ranges(&vgrid, vghost, &vlocal_ext, &vlocal);

  struct gkyl_mapc2p_inp c2p_in = {};
  return gkyl_velocity_map_new(c2p_in, grid, vgrid, local, local_ext, vlocal, vlocal_ext, false);
}

static void
check_bcorr(int cdim, int vdim, int poly_order, double *plower, double *pupper, int *pcells)
{
  int pdim = cdim + vdim;

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct gkyl_velocity_map *gvm = make_identity_vmap(cdim, vdim, plower, pupper, pcells);

  double mass = 1.25;
  struct gkyl_mom_type *bcorr =
    gkyl_mom_bcorr_lbo_gyrokinetic_new(&cbasis, &pbasis, mass, gvm, false);

  TEST_CHECK(bcorr != NULL);
  TEST_CHECK(bcorr->cdim == cdim);
  TEST_CHECK(bcorr->pdim == pdim);
  TEST_CHECK(bcorr->poly_order == poly_order);
  TEST_CHECK(bcorr->num_config == cbasis.num_basis);
  TEST_CHECK(bcorr->num_phase == pbasis.num_basis);
  // Two boundary-correction moments: parallel velocity and energy.
  TEST_CHECK(bcorr->num_mom == 2);
  TEST_CHECK(gkyl_mom_type_num_mom(bcorr) == 2);

  gkyl_mom_type_release(bcorr);
  gkyl_velocity_map_release(gvm);
}

void
test_bcorr_ctor_1x1v_p1()
{
  double lo[] = {-1.0, -6.0}, up[] = {1.0, 6.0};
  int cells[] = {4, 8};
  check_bcorr(1, 1, 1, lo, up, cells);
}
void
test_bcorr_ctor_1x2v_p1()
{
  double lo[] = {-1.0, -6.0, 0.0}, up[] = {1.0, 6.0, 36.0};
  int cells[] = {4, 8, 4};
  check_bcorr(1, 2, 1, lo, up, cells);
}
void
test_bcorr_ctor_2x2v_p1()
{
  double lo[] = {-1.0, -1.0, -6.0, 0.0}, up[] = {1.0, 1.0, 6.0, 36.0};
  int cells[] = {4, 4, 8, 4};
  check_bcorr(2, 2, 1, lo, up, cells);
}
void
test_bcorr_ctor_3x2v_p1()
{
  double lo[] = {-1.0, -1.0, -1.0, -6.0, 0.0}, up[] = {1.0, 1.0, 1.0, 6.0, 36.0};
  int cells[] = {2, 2, 2, 8, 4};
  check_bcorr(3, 2, 1, lo, up, cells);
}

void
test_bcorr_ctor_acquire()
{
  double lo[] = {-1.0, -6.0, 0.0}, up[] = {1.0, 6.0, 36.0};
  int cells[] = {4, 8, 4};

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 1, 2);

  struct gkyl_velocity_map *gvm = make_identity_vmap(1, 2, lo, up, cells);

  struct gkyl_mom_type *bcorr =
    gkyl_mom_bcorr_lbo_gyrokinetic_new(&cbasis, &pbasis, 1.0, gvm, false);

  struct gkyl_mom_type *bcorr2 = gkyl_mom_type_acquire(bcorr);
  TEST_CHECK(bcorr2 == bcorr);

  gkyl_mom_type_release(bcorr);

  TEST_CHECK(bcorr2->num_mom == 2);
  TEST_CHECK(bcorr2->cdim == 1);

  gkyl_mom_type_release(bcorr2);
  gkyl_velocity_map_release(gvm);
}

#ifdef GKYL_HAVE_CUDA
static void
check_bcorr_parity_dev(int cdim)
{
  int vdim = 2, pdim = cdim + vdim, pcells[5], pghost[5] = {0}, vcells[2] = {4, 4};
  double plo[5], pup[5], vlo[2] = {-4.0, 0.0}, vup[2] = {4.0, 8.0};
  for (int d = 0; d < cdim; ++d) {
    plo[d] = -1.0;
    pup[d] = 1.0;
    pcells[d] = 2;
    pghost[d] = 1;
  }
  for (int d = 0; d < vdim; ++d) {
    plo[cdim + d] = vlo[d];
    pup[cdim + d] = vup[d];
    pcells[cdim + d] = vcells[d];
  }
  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, pup, pcells);
  gkyl_rect_grid_init(&pgrid, pdim, plo, pup, pcells);
  gkyl_rect_grid_init(&vgrid, vdim, vlo, vup, vcells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&vgrid, (int[]){0, 0}, &vrng_ext, &vrng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  struct gkyl_mapc2p_inp c2p = {};
  struct gkyl_velocity_map *vmap_ho =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *vmap_dev =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *f_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, 2 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *out_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *out_cmp = gkyl_array_new(GKYL_DOUBLE, 2 * cbasis.num_basis, crng_ext.volume);
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *fp = gkyl_array_fetch(f_ho, i);
    for (int k = 0; k < pbasis.num_basis; ++k) {
      fp[k] = 0.25 + 0.1 * sin(0.31 * (i + 1) + 0.17 * k);
    }
  }
  gkyl_array_copy(f_dev, f_ho);

  struct gkyl_mom_calc_bcorr *up_ho =
    gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(&pgrid, &cbasis, &pbasis, 1.25, vmap_ho, false);
  struct gkyl_mom_calc_bcorr *up_dev =
    gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(&pgrid, &cbasis, &pbasis, 1.25, vmap_dev, true);
  gkyl_mom_calc_bcorr_advance(up_ho, &prng, &crng, f_ho, out_ho);
  gkyl_mom_calc_bcorr_advance(up_dev, &prng, &crng, f_dev, out_dev);
  gkyl_array_copy(out_cmp, out_dev);

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &crng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&crng, it.idx);
    const double *hv = gkyl_array_cfetch(out_ho, loc), *dv = gkyl_array_cfetch(out_cmp, loc);
    for (int k = 0; k < 2 * cbasis.num_basis; ++k) {
      TEST_CHECK(fabs(hv[k] - dv[k]) <= 1e-12 * fmax(1.0, fabs(hv[k])));
    }
  }
  gkyl_mom_calc_bcorr_release(up_ho);
  gkyl_mom_calc_bcorr_release(up_dev);
  struct gkyl_array *arrs[] = {f_ho, f_dev, out_ho, out_dev, out_cmp};
  for (size_t i = 0; i < 5; ++i) {
    gkyl_array_release(arrs[i]);
  }
  gkyl_velocity_map_release(vmap_ho);
  gkyl_velocity_map_release(vmap_dev);
}

void
test_bcorr_parity_dev(void)
{
  check_bcorr_parity_dev(1);
  check_bcorr_parity_dev(2);
  check_bcorr_parity_dev(3);
}
#endif

TEST_LIST = {
  {"bcorr_ctor_1x1v_p1", test_bcorr_ctor_1x1v_p1},
  {"bcorr_ctor_1x2v_p1", test_bcorr_ctor_1x2v_p1},
  {"bcorr_ctor_2x2v_p1", test_bcorr_ctor_2x2v_p1},
  {"bcorr_ctor_3x2v_p1", test_bcorr_ctor_3x2v_p1},
  {"bcorr_ctor_acquire", test_bcorr_ctor_acquire},
#ifdef GKYL_HAVE_CUDA
  {"bcorr_parity_dev", test_bcorr_parity_dev},
#endif
  {NULL, NULL}
};
