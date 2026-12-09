// Test construction of the gyrokinetic anomalous-diffusion DG equation object
// (gkyl_gk_anomalous_diffusion_new). Verifies the base num_equations, the
// number of phase-space basis functions recorded, the stored conf-space range
// volume, and that the volume / surface / boundary kernels are wired up for
// the supported 2x2v p1 case under a couple of boundary-condition choices.
// Also checks acquire/release reference counting.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_gk_anomalous_diffusion.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_anomalous_diffusion_priv.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

static void
make_ranges(
  int cdim, struct gkyl_range *confRange, struct gkyl_range *confRange_ext,
  struct gkyl_basis *basis, struct gkyl_basis *cbasis
)
{
  int vdim = 2;
  int pdim = cdim + vdim;
  int cells[GKYL_MAX_DIM];
  int ghost[GKYL_MAX_DIM];
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; d++) {
    cells[d] = 8;
    ghost[d] = 1;
    lower[d] = 0.0;
    upper[d] = 1.0;
  }

  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, confRange_ext, confRange);

  gkyl_cart_modal_serendip(cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(basis, cdim, vdim);
}

void
test_anom_diff_ctor_local()
{
  int cdim = 2;
  struct gkyl_basis basis, cbasis;
  struct gkyl_range confRange, confRange_ext;
  make_ranges(cdim, &confRange, &confRange_ext, &basis, &cbasis);

  // "ELSE" branch (local boundary kernels) using copy BCs.
  struct gkyl_dg_eqn *eqn = gkyl_gk_anomalous_diffusion_new(
    &basis, &cbasis, &confRange, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, false
  );

  TEST_CHECK(eqn != NULL);
  TEST_CHECK(eqn->num_equations == 1);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);

  struct gk_anomalous_diffusion *diffusion = container_of(eqn, struct gk_anomalous_diffusion, eqn);

  TEST_CHECK(diffusion->conf_range.volume == 64); // 8x8 interior cells
  TEST_CHECK(diffusion->surf != NULL);
  TEST_CHECK(diffusion->boundary_surf[0] != NULL);
  TEST_CHECK(diffusion->boundary_surf[1] != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_anom_diff_ctor_zeroflux()
{
  int cdim = 2;
  struct gkyl_basis basis, cbasis;
  struct gkyl_range confRange, confRange_ext;
  make_ranges(cdim, &confRange, &confRange_ext, &basis, &cbasis);

  // ZERO_FLUX branch on both ends.
  struct gkyl_dg_eqn *eqn = gkyl_gk_anomalous_diffusion_new(
    &basis, &cbasis, &confRange, GKYL_BC_GK_SPECIES_ZERO_FLUX, GKYL_BC_GK_SPECIES_ZERO_FLUX, false
  );

  TEST_CHECK(eqn != NULL);
  TEST_CHECK(eqn->num_equations == 1);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);

  struct gk_anomalous_diffusion *diffusion = container_of(eqn, struct gk_anomalous_diffusion, eqn);
  TEST_CHECK(diffusion->conf_range.volume == 64);
  TEST_CHECK(diffusion->surf != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_anom_diff_acquire()
{
  int cdim = 2;
  struct gkyl_basis basis, cbasis;
  struct gkyl_range confRange, confRange_ext;
  make_ranges(cdim, &confRange, &confRange_ext, &basis, &cbasis);

  struct gkyl_dg_eqn *eqn = gkyl_gk_anomalous_diffusion_new(
    &basis, &cbasis, &confRange, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, false
  );

  struct gkyl_dg_eqn *eqn2 = gkyl_dg_eqn_acquire(eqn);
  TEST_CHECK(eqn2 == eqn);
  gkyl_dg_eqn_release(eqn);
  TEST_CHECK(eqn2->num_equations == 1);
  gkyl_dg_eqn_release(eqn2);
}

#ifdef GKYL_HAVE_CUDA
static void
check_anom_diff_2x2v_p1_dev(enum gkyl_gyrokinetic_bc_type bc_lo, enum gkyl_gyrokinetic_bc_type bc_up)
{
  double lo[4] = {0.0, -1.0, -2.0, 0.0}, up[4] = {1.0, 1.0, 2.0, 2.0};
  int cells[4] = {4, 2, 4, 2}, ghost[4] = {1, 1, 0, 0};
  struct gkyl_rect_grid cgrid, pgrid;
  struct gkyl_range crng, crng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, 2, lo, up, cells);
  gkyl_rect_grid_init(&pgrid, 4, lo, up, cells);
  gkyl_create_grid_ranges(&cgrid, ghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  int nc = cbasis.num_basis, np = pbasis.num_basis, ncs[5] = {nc, nc, np, np, 1};
  long szs[5] = {
    crng_ext.volume, crng_ext.volume, prng_ext.volume, prng_ext.volume, prng_ext.volume
  };
  struct gkyl_array *ho[5], *dev[5];
  for (int i = 0; i < 5; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], szs[i]);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], szs[i]);
  }
  for (long i = 0; i < crng_ext.volume; ++i) {
    double *nu = gkyl_array_fetch(ho[0], i), *ji = gkyl_array_fetch(ho[1], i);
    for (int k = 0; k < nc; ++k) {
      nu[k] = (k == 0 ? 0.5 : 0.05) * (1.0 + 0.1 * sin(0.3 * (i + 1) + k));
      ji[k] = (k == 0 ? 2.0 : 0.02 * cos(0.2 * (i + 1) + k));
    }
  }
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *fp = gkyl_array_fetch(ho[2], i);
    for (int k = 0; k < np; ++k) {
      fp[k] = 0.2 + 0.1 * sin(0.19 * (i + 1) + 0.13 * k);
    }
  }
  for (int i = 0; i < 3; ++i) {
    gkyl_array_copy(dev[i], ho[i]);
  }
  for (int i = 3; i < 5; ++i) {
    gkyl_array_clear(ho[i], 0.0);
    gkyl_array_clear(dev[i], 0.0);
  }

  struct gkyl_dg_updater_gk_anomalous_diffusion *up_ho = gkyl_dg_updater_gk_anomalous_diffusion_new(
    &pgrid, &pbasis, &cbasis, &crng, bc_lo, bc_up, ho[0], ho[1], false
  );
  struct gkyl_dg_updater_gk_anomalous_diffusion *up_dev =
    gkyl_dg_updater_gk_anomalous_diffusion_new(
      &pgrid, &pbasis, &cbasis, &crng, bc_lo, bc_up, dev[0], dev[1], true
    );
  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_ho, &prng, ho[2], ho[4], ho[3]);
  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_dev, &prng, dev[2], dev[4], dev[3]);

  struct gkyl_array *rc = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
  struct gkyl_array *cc = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  gkyl_array_copy(rc, dev[3]);
  gkyl_array_copy(cc, dev[4]);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&prng, it.idx);
    const double *rh = gkyl_array_cfetch(ho[3], loc), *rd = gkyl_array_cfetch(rc, loc);
    for (int k = 0; k < np; ++k) {
      TEST_CHECK(fabs(rh[k] - rd[k]) <= 1e-12 * fmax(1.0, fabs(rh[k])));
    }
    const double *ch = gkyl_array_cfetch(ho[4], loc), *cd = gkyl_array_cfetch(cc, loc);
    TEST_CHECK(fabs(ch[0] - cd[0]) <= 1e-12 * fmax(1.0, fabs(ch[0])));
  }
  gkyl_dg_updater_gk_anomalous_diffusion_release(up_ho);
  gkyl_dg_updater_gk_anomalous_diffusion_release(up_dev);
  gkyl_array_release(rc);
  gkyl_array_release(cc);
  for (int i = 0; i < 5; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
}

void
test_anom_diff_2x2v_p1_dev(void)
{
  check_anom_diff_2x2v_p1_dev(GKYL_BC_GK_SPECIES_ZERO_FLUX, GKYL_BC_GK_SPECIES_ZERO_FLUX);
  check_anom_diff_2x2v_p1_dev(GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY);
}
#endif

TEST_LIST = {
  {"anom_diff_ctor_local", test_anom_diff_ctor_local},
  {"anom_diff_ctor_zeroflux", test_anom_diff_ctor_zeroflux},
  {"anom_diff_acquire", test_anom_diff_acquire},
#ifdef GKYL_HAVE_CUDA
  {"anom_diff_2x2v_p1_dev", test_anom_diff_2x2v_p1_dev},
#endif
  {NULL, NULL}
};
