// Test construction of the gyrokinetic LBO diff DG equation object
// (gkyl_dg_lbo_gyrokinetic_diff_new). Verifies the base num_equations, the
// recorded cdim/pdim, species mass, number of conf basis functions, conf-range
// volume and stored geometry/velocity-map pointers, plus that the surface and
// volume kernels are wired up. Reuses the mapc2p geometry + identity
// velocity-map boilerplate from ctest_dg_gyrokinetic.c.
#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_diff_priv.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>
#include <math.h>

static void
mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
bfield_func(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

struct lbo_env {
  struct gkyl_basis basis, confBasis;
  struct gkyl_range confRange, confRange_ext;
  struct gkyl_range phaseRange, phaseRange_ext;
  struct gkyl_rect_grid confGrid, phaseGrid;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom;
  struct gkyl_velocity_map *gvm;
};

static void
lbo_env_init(struct lbo_env *e)
{
  int cdim = 3, vdim = 2;
  int pdim = cdim + vdim;

  int cells[] = {8, 8, 8, 8, 8};
  int ghost[] = {1, 1, 1, 0, 0};
  double lower[] = {0., 0., 0., -1., 0.};
  double upper[] = {1., 1., 1., 1., 1.};

  gkyl_rect_grid_init(&e->confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&e->confGrid, ghost, &e->confRange_ext, &e->confRange);

  gkyl_rect_grid_init(&e->phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&e->phaseGrid, ghost, &e->phaseRange_ext, &e->phaseRange);

  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }
  struct gkyl_rect_grid velGrid;
  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  int poly_order = 1;
  gkyl_cart_modal_gkhybrid(&e->basis, cdim, vdim);
  gkyl_cart_modal_serendip(&e->confBasis, cdim, poly_order);

  e->pmap = gkyl_position_map_null_new();

  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mapc2p,
    .c2p_ctx = 0,
    .bfield_func = bfield_func,
    .bfield_ctx = 0,
    .position_map = e->pmap,
    .grid = e->confGrid,
    .local = e->confRange,
    .local_ext = e->confRange_ext,
    .global = e->confRange,
    .global_ext = e->confRange_ext,
    .basis = e->confBasis,
    .geo_grid = e->confGrid,
    .geo_local = e->confRange,
    .geo_local_ext = e->confRange_ext,
    .geo_global = e->confRange,
    .geo_global_ext = e->confRange_ext,
    .geo_basis = e->confBasis,
  };
  e->gk_geom = gkyl_gk_geometry_mapc2p_new(&geometry_input);

  struct gkyl_mapc2p_inp c2p_in = {};
  e->gvm = gkyl_velocity_map_new(
    c2p_in, e->phaseGrid, velGrid, e->phaseRange, e->phaseRange_ext, velLocal, velLocal_ext, false
  );
}

static void
lbo_env_release(struct lbo_env *e)
{
  gkyl_gk_geometry_release(e->gk_geom);
  gkyl_position_map_release(e->pmap);
  gkyl_velocity_map_release(e->gvm);
}

void
test_lbo_diff_ctor()
{
  struct lbo_env e;
  lbo_env_init(&e);

  double mass = 2.5;
  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_gyrokinetic_diff_new(
    &e.confBasis, &e.basis, &e.confRange, &e.phaseGrid, mass, e.gk_geom, e.gvm, false
  );

  TEST_CHECK(eqn != NULL);
  TEST_CHECK(eqn->num_equations == 1);
  TEST_CHECK(eqn->vol_term != NULL);
  TEST_CHECK(eqn->surf_term != NULL);
  TEST_CHECK(eqn->boundary_surf_term != NULL);

  struct dg_lbo_gyrokinetic_diff *diff = container_of(eqn, struct dg_lbo_gyrokinetic_diff, eqn);

  TEST_CHECK(diff->cdim == 3);
  TEST_CHECK(diff->pdim == 5);
  TEST_CHECK(diff->mass == mass);
  TEST_CHECK(diff->num_cbasis == e.confBasis.num_basis);
  TEST_CHECK(diff->conf_range.volume == 512);
  TEST_CHECK(diff->gk_geom != NULL);
  TEST_CHECK(diff->vel_map != NULL);
  TEST_CHECK(diff->surf[0] != NULL);
  TEST_CHECK(diff->boundary_surf[0] != NULL);

  gkyl_dg_eqn_release(eqn);
  lbo_env_release(&e);
}

void
test_lbo_diff_acquire()
{
  struct lbo_env e;
  lbo_env_init(&e);

  struct gkyl_dg_eqn *eqn = gkyl_dg_lbo_gyrokinetic_diff_new(
    &e.confBasis, &e.basis, &e.confRange, &e.phaseGrid, 1.0, e.gk_geom, e.gvm, false
  );

  struct gkyl_dg_eqn *eqn2 = gkyl_dg_eqn_acquire(eqn);
  TEST_CHECK(eqn2 == eqn);
  gkyl_dg_eqn_release(eqn);
  TEST_CHECK(eqn2->num_equations == 1);
  gkyl_dg_eqn_release(eqn2);

  lbo_env_release(&e);
}

#ifdef GKYL_HAVE_CUDA
static void
check_lbo_updater_parity_dev(int cdim)
{
  int vdim = 2, pdim = cdim + vdim, pcells[5], pghost[5] = {0}, vcells[2] = {4, 4};
  double plo[5], pup[5], vlo[2] = {-3.0, 0.0}, vup[2] = {3.0, 3.0};
  for (int d = 0; d < cdim; ++d) {
    plo[d] = 0.0;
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
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P, .mapc2p = mapc2p};
  g_inp.bfield_func = bfield_func;
  g_inp.position_map = pmap;
  g_inp.grid = g_inp.geo_grid = cgrid;
  g_inp.basis = g_inp.geo_basis = cbasis;
  g_inp.local = g_inp.global = g_inp.geo_local = g_inp.geo_global = crng;
  g_inp.local_ext = g_inp.global_ext = g_inp.geo_local_ext = g_inp.geo_global_ext = crng_ext;
  if (cdim < 3) {
    g_inp.geo_grid = gkyl_gk_geometry_augment_grid(cgrid, g_inp);
    gkyl_cart_modal_serendip(&g_inp.geo_basis, 3, 1);
    gkyl_create_grid_ranges(
      &g_inp.geo_grid, (int[]){1, 1, 1}, &g_inp.geo_local_ext, &g_inp.geo_local
    );
    g_inp.geo_global = g_inp.geo_local;
    g_inp.geo_global_ext = g_inp.geo_local_ext;
  }
  struct gk_geometry *g3 = gkyl_gk_geometry_mapc2p_new(&g_inp);
  struct gk_geometry *g_ho = cdim < 3 ? gkyl_gk_geometry_deflate(g3, &g_inp) :
                                        gkyl_gk_geometry_acquire(g3);
  gkyl_gk_geometry_release(g3);
  struct gk_geometry *g_dev = gkyl_gk_geometry_new(g_ho, &g_inp, true);
  struct gkyl_mapc2p_inp c2p = {};
  struct gkyl_velocity_map *v_ho =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *v_dev =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  int nc = cbasis.num_basis, np = pbasis.num_basis;
  int ncs[6] = {nc, 2 * nc, nc, np, np, 1};
  long szs[6] = {crng_ext.volume, crng_ext.volume, crng_ext.volume,
                 prng_ext.volume, prng_ext.volume, prng_ext.volume};
  struct gkyl_array *ho[6], *dev[6];
  for (int i = 0; i < 6; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], szs[i]);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], szs[i]);
  }
  for (long i = 0; i < crng_ext.volume; ++i) {
    double *n = gkyl_array_fetch(ho[0], i), *pm = gkyl_array_fetch(ho[1], i),
           *m2 = gkyl_array_fetch(ho[2], i);
    for (int k = 0; k < nc; ++k) {
      n[k] = (k == 0 ? 1.2 : 0.05) + 0.02 * sin(0.3 * (i + 1) + k);
      pm[k] = (k == 0 ? 0.25 : 0.03) * cos(0.4 * (i + 1) + k);
      pm[nc + k] = (k == 0 ? 1.5 : 0.04) + 0.02 * sin(0.2 * (i + 1) + k);
      m2[k] = (k == 0 ? 2.0 : 0.01);
    }
  }
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *fp = gkyl_array_fetch(ho[3], i);
    for (int k = 0; k < np; ++k) {
      fp[k] = 0.2 + 0.1 * sin(0.17 * (i + 1) + 0.11 * k);
    }
  }
  for (int i = 0; i < 4; ++i) {
    gkyl_array_copy(dev[i], ho[i]);
  }
  for (int i = 4; i < 6; ++i) {
    gkyl_array_clear(ho[i], 0.0);
    gkyl_array_clear(dev[i], 0.0);
  }

  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_ho = {ho[0], ho[1], ho[2]},
                                                drag_dev = {dev[0], dev[1], dev[2]};
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_ho = {ho[0], ho[1], ho[2]},
                                                diff_dev = {dev[0], dev[1], dev[2]};
  struct gkyl_dg_updater_collisions *up_ho = gkyl_dg_updater_lbo_gyrokinetic_new(
    &pgrid, &cbasis, &pbasis, &crng, &drag_ho, &diff_ho, 1.5, g_ho, v_ho, false
  );
  struct gkyl_dg_updater_collisions *up_dev = gkyl_dg_updater_lbo_gyrokinetic_new(
    &pgrid, &cbasis, &pbasis, &crng, &drag_dev, &diff_dev, 1.5, g_dev, v_dev, true
  );
  gkyl_dg_updater_lbo_gyrokinetic_advance(up_ho, &prng, ho[3], ho[5], ho[4]);
  gkyl_dg_updater_lbo_gyrokinetic_advance(up_dev, &prng, dev[3], dev[5], dev[4]);

  struct gkyl_array *rhs_cmp = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
  struct gkyl_array *cfl_cmp = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  gkyl_array_copy(rhs_cmp, dev[4]);
  gkyl_array_copy(cfl_cmp, dev[5]);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(&prng, it.idx);
    const double *rh = gkyl_array_cfetch(ho[4], loc), *rd = gkyl_array_cfetch(rhs_cmp, loc);
    for (int k = 0; k < np; ++k) {
      TEST_CHECK(fabs(rh[k] - rd[k]) <= 1e-11 * fmax(1.0, fabs(rh[k])));
    }
    const double *ch = gkyl_array_cfetch(ho[5], loc), *cd = gkyl_array_cfetch(cfl_cmp, loc);
    TEST_CHECK(fabs(ch[0] - cd[0]) <= 1e-11 * fmax(1.0, fabs(ch[0])));
  }
  gkyl_dg_updater_lbo_gyrokinetic_release(up_ho);
  gkyl_dg_updater_lbo_gyrokinetic_release(up_dev);
  gkyl_array_release(rhs_cmp);
  gkyl_array_release(cfl_cmp);
  for (int i = 0; i < 6; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
  gkyl_velocity_map_release(v_ho);
  gkyl_velocity_map_release(v_dev);
  gkyl_gk_geometry_release(g_ho);
  gkyl_gk_geometry_release(g_dev);
  gkyl_position_map_release(pmap);
}

void
test_lbo_updater_parity_dev(void)
{
  check_lbo_updater_parity_dev(1);
  check_lbo_updater_parity_dev(2);
  check_lbo_updater_parity_dev(3);
}
#endif

TEST_LIST = {
  {"lbo_diff_ctor", test_lbo_diff_ctor},
  {"lbo_diff_acquire", test_lbo_diff_acquire},
#ifdef GKYL_HAVE_CUDA
  {"lbo_updater_parity_dev", test_lbo_updater_parity_dev},
#endif
  {NULL, NULL}
};
