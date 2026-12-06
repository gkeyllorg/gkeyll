// Test construction of the gyrokinetic diffusion DG equation object.
// Verifies that gkyl_dg_diffusion_gyrokinetic_new returns an object with the
// expected base-class field (num_equations), correctly recorded const-coeff
// flag, per-direction diffusion flags and number of phase-space basis
// functions, and that reference counting via acquire/release works.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_diffusion_gyrokinetic.h>
#include <gkyl_dg_diffusion_gyrokinetic_priv.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_diffusion_gyrokinetic.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

static void
check_diffusion(int cdim, int vdim, int poly_order, bool const_coeff, const bool *diff_in_dir)
{
  int pdim = cdim + vdim;

  struct gkyl_basis basis, cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  }

  // Conf-space range used to index the diffusion coefficient.
  struct gkyl_range diff_range;
  int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
  for (int d = 0; d < cdim; d++) {
    lower[d] = 0;
    upper[d] = 3;
  }
  gkyl_range_init(&diff_range, cdim, lower, upper);

  int diff_order = 2;
  struct gkyl_dg_eqn *eqn = gkyl_dg_diffusion_gyrokinetic_new(
    &basis, &cbasis, const_coeff, diff_in_dir, diff_order, &diff_range, false
  );

  TEST_CHECK(eqn != NULL);
  TEST_CHECK(eqn->num_equations == 1);

  // Inspect the derived object (test-only access).
  struct dg_diffusion_gyrokinetic *diffusion =
    container_of(eqn, struct dg_diffusion_gyrokinetic, eqn);

  TEST_CHECK(diffusion->const_coeff == const_coeff);
  TEST_CHECK(diffusion->num_basis == basis.num_basis);
  for (int d = 0; d < cdim; d++) {
    TEST_CHECK(diffusion->diff_in_dir[d] == diff_in_dir[d]);
  }

  // Volume and surface kernels must be wired up.
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);
  TEST_CHECK(eqn->boundary_surf_term != NULL);
  TEST_CHECK(diffusion->surf[0] != NULL);

  gkyl_dg_eqn_release(eqn);
}

void
test_diff_ctor_1x1v_p1_const()
{
  bool dir[] = {true};
  check_diffusion(1, 1, 1, true, dir);
}

void
test_diff_ctor_1x2v_p1_var()
{
  bool dir[] = {true};
  check_diffusion(1, 2, 1, false, dir);
}

void
test_diff_ctor_2x2v_p1_xy()
{
  bool dir[] = {true, true};
  check_diffusion(2, 2, 1, true, dir);
}

void
test_diff_ctor_2x2v_p1_x_only()
{
  bool dir[] = {true, false};
  check_diffusion(2, 2, 1, true, dir);
}

void
test_diff_ctor_3x2v_p1()
{
  bool dir[] = {true, true, true};
  check_diffusion(3, 2, 1, true, dir);
}

void
test_diff_ctor_1x1v_p2_const()
{
  bool dir[] = {true};
  check_diffusion(1, 1, 2, true, dir);
}

void
test_diff_ctor_acquire()
{
  struct gkyl_basis basis, cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&basis, 1, 1);

  struct gkyl_range diff_range;
  gkyl_range_init(&diff_range, 1, (int[]){0}, (int[]){3});

  bool dir[] = {true};
  struct gkyl_dg_eqn *eqn =
    gkyl_dg_diffusion_gyrokinetic_new(&basis, &cbasis, true, dir, 2, &diff_range, false);

  struct gkyl_dg_eqn *eqn2 = gkyl_dg_eqn_acquire(eqn);
  TEST_CHECK(eqn2 == eqn);
  TEST_CHECK(eqn2->num_equations == 1);

  // Drop first ref; object must survive via the second reference.
  gkyl_dg_eqn_release(eqn);
  TEST_CHECK(eqn2->num_equations == 1);

  gkyl_dg_eqn_release(eqn2);
}

#ifdef GKYL_HAVE_CUDA
static void
check_diffusion_parity_dev(int cdim, int vdim, int poly_order, bool const_coeff)
{
  int pdim = cdim + vdim, cells[5] = {4, 3, 2, 2, 2}, pghost[5] = {0};
  double lo[5] = {0.0, 0.0, 0.0, -2.0, 0.0}, up[5] = {1.0, 1.0, 1.0, 2.0, 2.0};
  for (int d = 0; d < cdim; ++d) {
    pghost[d] = 1;
  }
  struct gkyl_rect_grid cgrid, pgrid;
  struct gkyl_range crng, crng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, lo, up, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lo, up, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }
  int nc = cbasis.num_basis, np = pbasis.num_basis, d_nc = const_coeff ? cdim : cdim * nc;
  long d_sz = const_coeff ? 1 : crng_ext.volume;
  int ncs[5] = {d_nc, nc, np, np, 1};
  long szs[5] = {d_sz, crng_ext.volume, prng_ext.volume, prng_ext.volume, prng_ext.volume};
  struct gkyl_array *ho[5], *dev[5];
  for (int i = 0; i < 5; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], szs[i]);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], szs[i]);
  }
  for (long i = 0; i < d_sz; ++i) {
    double *dp = gkyl_array_fetch(ho[0], i);
    for (int k = 0; k < d_nc; ++k) {
      dp[k] = const_coeff ? (0.3 + 0.1 * k) : ((k % nc == 0 ? 0.5 : 0.03) + 0.01 * sin(i + k));
    }
  }
  for (long i = 0; i < crng_ext.volume; ++i) {
    double *jp = gkyl_array_fetch(ho[1], i);
    for (int k = 0; k < nc; ++k) {
      jp[k] = (k == 0 ? 1.4 : 0.02) + 0.01 * cos(0.3 * (i + 1) + k);
    }
  }
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *fp = gkyl_array_fetch(ho[2], i);
    for (int k = 0; k < np; ++k) {
      fp[k] = 0.25 + 0.1 * sin(0.19 * (i + 1) + 0.13 * k);
    }
  }
  for (int i = 0; i < 3; ++i) {
    gkyl_array_copy(dev[i], ho[i]);
  }
  for (int i = 3; i < 5; ++i) {
    gkyl_array_clear(ho[i], 0.0);
    gkyl_array_clear(dev[i], 0.0);
  }

  bool diff_dirs[3] = {true, true, true}, zf[2 * GKYL_MAX_DIM] = {true};
  struct gkyl_dg_updater_diffusion_gyrokinetic *up_ho = gkyl_dg_updater_diffusion_gyrokinetic_new(
    &pgrid, &pbasis, &cbasis, const_coeff, diff_dirs, 2, &crng, zf, ho[0], ho[1], false
  );
  struct gkyl_dg_updater_diffusion_gyrokinetic *up_dev = gkyl_dg_updater_diffusion_gyrokinetic_new(
    &pgrid, &pbasis, &cbasis, const_coeff, diff_dirs, 2, &crng, zf, dev[0], dev[1], true
  );
  gkyl_dg_updater_diffusion_gyrokinetic_advance(up_ho, &prng, ho[2], ho[4], ho[3]);
  gkyl_dg_updater_diffusion_gyrokinetic_advance(up_dev, &prng, dev[2], dev[4], dev[3]);

  struct gkyl_array *rhs_cmp = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
  struct gkyl_array *cfl_cmp = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  gkyl_array_copy(rhs_cmp, dev[3]);
  gkyl_array_copy(cfl_cmp, dev[4]);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&prng, it.idx);
    const double *rh = gkyl_array_cfetch(ho[3], loc), *rd = gkyl_array_cfetch(rhs_cmp, loc);
    for (int k = 0; k < np; ++k) {
      TEST_CHECK(fabs(rh[k] - rd[k]) <= 1e-11 * fmax(1.0, fabs(rh[k])));
    }
    const double *ch = gkyl_array_cfetch(ho[4], loc), *cd = gkyl_array_cfetch(cfl_cmp, loc);
    TEST_CHECK(fabs(ch[0] - cd[0]) <= 1e-11 * fmax(1.0, fabs(ch[0])));
  }
  gkyl_dg_updater_diffusion_gyrokinetic_release(up_ho);
  gkyl_dg_updater_diffusion_gyrokinetic_release(up_dev);
  gkyl_array_release(rhs_cmp);
  gkyl_array_release(cfl_cmp);
  for (int i = 0; i < 5; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
}

void
test_dg_diffusion_gyrokinetic_parity_dev(void)
{
  check_diffusion_parity_dev(1, 2, 1, false);
  check_diffusion_parity_dev(1, 2, 2, false);
  check_diffusion_parity_dev(2, 2, 1, false);
  check_diffusion_parity_dev(2, 2, 2, true);
  check_diffusion_parity_dev(3, 2, 1, true);
}
#endif

TEST_LIST = {
  {"diff_ctor_1x1v_p1_const", test_diff_ctor_1x1v_p1_const},
  {"diff_ctor_1x2v_p1_var", test_diff_ctor_1x2v_p1_var},
  {"diff_ctor_2x2v_p1_xy", test_diff_ctor_2x2v_p1_xy},
  {"diff_ctor_2x2v_p1_x_only", test_diff_ctor_2x2v_p1_x_only},
  {"diff_ctor_3x2v_p1", test_diff_ctor_3x2v_p1},
  {"diff_ctor_1x1v_p2_const", test_diff_ctor_1x1v_p2_const},
  {"diff_ctor_acquire", test_diff_ctor_acquire},
#ifdef GKYL_HAVE_CUDA
  {"dg_diffusion_gyrokinetic_parity_dev", test_dg_diffusion_gyrokinetic_parity_dev},
#endif
  {NULL, NULL}
};
