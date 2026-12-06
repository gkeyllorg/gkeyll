#include <acutest.h>
#include <gkyl_gk_collisionless_flux_kernels.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_gyrokinetic_priv.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_collisionless_fused_1x2v_priv.h>
#include <gkyl_gk_collisionless_fused_2x2v_priv.h>
#include <gkyl_gk_collisionless_fused_3x2v_priv.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>
#include <math.h>

void
mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

void
bfield_func(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

void
test_dg_gyrokinetic_ho()
{
  // initialize grid and ranges
  int cdim = 3, vdim = 2;
  int pdim = cdim + vdim;

  int cells[] = {8, 8, 8, 8, 8};
  int ghost[] = {1, 1, 1, 0, 0};
  double lower[] = {0., 0., 0., -1., 0.};
  double upper[] = {1., 1., 1., 1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }
  struct gkyl_rect_grid velGrid;
  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext; // local, local-ext vel-space ranges
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  // initialize basis
  int poly_order = 1;
  struct gkyl_basis basis, confBasis; // phase-space, conf-space basis

  if (poly_order > 1) {
    gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  } else if (poly_order == 1) {
    /* Force hybrid basis (p=2 in velocity space). */
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mapc2p, // mapping of computational to physical space
    .c2p_ctx = 0,
    .bfield_func = bfield_func, // magnetic field magnitude
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = confGrid,
    .local = confRange,
    .local_ext = confRange_ext,
    .global = confRange,
    .global_ext = confRange_ext,
    .basis = confBasis,
    .geo_grid = confGrid,
    .geo_local = confRange,
    .geo_local_ext = confRange_ext,
    .geo_global = confRange,
    .geo_global_ext = confRange_ext,
    .geo_basis = confBasis,
  };

  struct gk_geometry *gk_geom = gkyl_gk_geometry_mapc2p_new(&geometry_input);

  double charge = 1.;
  double mass = 1.;

  // Initialize velocity space mapping.
  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm = gkyl_velocity_map_new(
    c2p_in, phaseGrid, velGrid, phaseRange, phaseRange_ext, velLocal, velLocal_ext, false
  );

  struct gkyl_dg_eqn *eqn = gkyl_dg_gyrokinetic_new(
    &confBasis, &basis, &confRange, &phaseRange, charge, mass, 0, gk_geom, gvm, false
  );

  TEST_CHECK(eqn->num_equations == 1);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_gyrokinetic *gyrokinetic = container_of(eqn, struct dg_gyrokinetic, eqn);

  TEST_CHECK(gyrokinetic->cdim == 3);
  TEST_CHECK(gyrokinetic->pdim == 5);
  TEST_CHECK(gyrokinetic->conf_range.volume == 512);

  gkyl_gk_geometry_release(gk_geom);
  gkyl_position_map_release(pmap);
  gkyl_velocity_map_release(gvm);
  gkyl_dg_eqn_release(eqn);
}

// The reduced 1D operator must ignore curvature while retaining electric and
// mirror acceleration. Exercise both volume and velocity-surface kernels.
static void
test_dg_gyrokinetic_parallel_only_1x(void)
{
  // Cover both v_parallel alone and (v_parallel, mu) velocity spaces.
  for (int vdim = 1; vdim <= 2; ++vdim) {
    double w[] = {0.1, 0.3, 0.5}, dx[] = {0.4, 0.5, 0.6};
    // Modal coefficients of the linear velocity maps and v_parallel squared.
    double vm[] = {0.3 * sqrt(2.0), 0.5 / sqrt(6.0), 0.5 * sqrt(2.0), 0.6 / sqrt(6.0)};
    double vs[] = {
      sqrt(2.0) * (0.09 + 0.25 / 12.0), sqrt(2.0 / 3.0) * 0.3 * 0.5, sqrt(2.0 / 5.0) * 0.25 / 6.0
    };
    double b[] = {2.0 * sqrt(2.0), 0.2}, phi[] = {0.0, 0.3}, b3[] = {sqrt(2.0), 0.0};
    double curl0[6] = {0.0}, curl1[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, bi[6] = {0.0};
    double f[12], a[12] = {0.0}, bcur[12] = {0.0}, electric[12] = {0.0}, mirror[12] = {0.0},
                  flat[12] = {0.0};
    for (int k = 0; k < 12; ++k) {
      f[k] = 0.1 * (k + 1);
    }

    double (*vol)(const double *, const double *, const double *, const double *, double, double, const double *, const double *, const double *, const double *, const double *, const double *, double *) =
      vdim == 1 ? dg_gyrokinetic_vol_1x1v_ser_p1 : dg_gyrokinetic_vol_1x2v_ser_p1;

    // Changing curl(bhat) must leave the reduced 1D volume update unchanged.
    vol(w, dx, vm, vs, 1.0, 1.0, b, phi, curl0, b3, bi, f, a);
    vol(w, dx, vm, vs, 1.0, 1.0, b, phi, curl1, b3, bi, f, bcur);

    int nb = vdim == 1 ? 6 : 12;
    for (int k = 0; k < nb; ++k) {
      TEST_CHECK(gkyl_compare(a[k], bcur[k], 1e-14));
    }

    // Isolate electric and mirror acceleration relative to uniform B and zero phi.
    double zero[2] = {0.0}, uniform[] = {b[0], 0.0};
    vol(w, dx, vm, vs, 1.0, 1.0, uniform, zero, curl1, b3, bi, f, flat);
    vol(w, dx, vm, vs, 1.0, 1.0, uniform, phi, curl1, b3, bi, f, electric);
    vol(w, dx, vm, vs, 1.0, 1.0, b, zero, curl1, b3, bi, f, mirror);

    bool has_electric = false, has_mirror = false;
    for (int k = 0; k < nb; ++k) {
      has_electric |= fabs(electric[k] - flat[k]) > 1e-10;
      has_mirror |= fabs(mirror[k] - flat[k]) > 1e-10;
    }
    TEST_CHECK(has_electric);
    if (vdim == 2) {
      // Mirror acceleration requires the magnetic-moment coordinate mu.
      TEST_CHECK(has_mirror);
    }

    // Repeat the checks for fluxes through a v_parallel cell face.
    struct gkyl_dg_vol_geom dg[2] = {{.Jc = 1.0}, {.Jc = 1.0}};
    struct gkyl_gk_dg_vol_geom gk[2] = {{.B3 = 1.0, .bmag = 2.0}, {.B3 = 1.0, .bmag = 2.0}};
    double prime[] = {1.0, 1.0};
    double (*surf)(const double *, const double *, const double *, const double *, const double *, const double *, double, double, const struct gkyl_dg_vol_geom *, const struct gkyl_gk_dg_vol_geom *, const double *, const double *, const double *, const double *, double *) =
      vdim == 1 ? gk_collisionless_flux_surfvpar_1x1v_ser_p1 :
                  gk_collisionless_flux_surfvpar_1x2v_ser_p1;

    double sa[12] = {0.0}, sb[12] = {0.0}, se[12] = {0.0}, sm[12] = {0.0}, sf[12] = {0.0};
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, phi, f, f, sa);
    // Perturb the curvature data at both configuration-space quadrature nodes.
    for (int q = 0; q < 2; ++q) {
      for (int d = 0; d < 3; ++d) {
        gk[q].dualcurlbhat.x[d] = 2.0 + d + q;
      }
    }
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, phi, f, f, sb);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, uniform, zero, f, f, sf);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, uniform, phi, f, f, se);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, zero, f, f, sm);

    has_electric = has_mirror = false;
    for (int k = 0; k < 12; ++k) {
      TEST_CHECK(gkyl_compare(sa[k], sb[k], 1e-14));
      has_electric |= fabs(se[k] - sf[k]) > 1e-10;
      has_mirror |= fabs(sm[k] - sf[k]) > 1e-10;
    }
    TEST_CHECK(has_electric);
    if (vdim == 2) {
      TEST_CHECK(has_mirror);
    }
  }
}

#ifdef GKYL_HAVE_CUDA
static void
bfield_var_func(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.05 * xc[2];
  fout[1] = -0.05 * xc[0];
  fout[2] = 1.0 + 0.2 * xc[2];
}

static void
cmp_dev_arr(
  const struct gkyl_range *rng, const struct gkyl_array *ho, const struct gkyl_array *dev, int nc
)
{
  struct gkyl_array *cmp = gkyl_array_new(GKYL_DOUBLE, nc, ho->size);
  gkyl_array_copy(cmp, dev);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *hv = gkyl_array_cfetch(ho, loc), *dv = gkyl_array_cfetch(cmp, loc);
    for (int k = 0; k < nc; ++k) {
      TEST_CHECK(fabs(hv[k] - dv[k]) <= 1e-11 * fmax(1.0, fabs(hv[k])));
    }
  }
  gkyl_array_release(cmp);
}

#define INIT_FUSED_INP(inp)                       \
  (inp).phase_grid = pgrid;                       \
  (inp).conf_range = crng;                        \
  (inp).phase_range = prng;                       \
  (inp).conf_ext_range = crng_ext;                \
  (inp).phase_ext_range = prng_ext;               \
  (inp).charge = 1.0;                             \
  (inp).mass = 1.5;                               \
  (inp).scale_fac = 1.0;                          \
  (inp).collless_type = GKYL_GK_COLLISIONLESS_ES; \
  (inp).overwrite_rhs = true;                     \
  (inp).overwrite_cflrate = true;                 \
  (inp).gk_geom = g_dev;                          \
  (inp).dg_geom = dg_dev;                         \
  (inp).gk_dg_geom = gdg_dev;                     \
  (inp).vel_map = v_dev

static void
check_collisionless_parity_dev(int cdim)
{
  int vdim = 2, pdim = cdim + vdim, pcells[5], pghost[5] = {0}, vcells[2] = {4, 2};
  double plo[5], pup[5], lo[3] = {0.0, 0.0, -1.0}, up[3] = {1.0, 1.0, 1.0};
  double vlo[2] = {-2.0, 0.0}, vup[2] = {2.0, 2.0};
  for (int d = 0; d < cdim; ++d) {
    plo[d] = lo[d];
    pup[d] = up[d];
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

  struct gkyl_basis cbasis, pbasis, sbasis, svpar_basis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  gkyl_cart_modal_serendip(&svpar_basis, pdim - 1, 1);
  gkyl_cart_modal_gkhybrid(&sbasis, cdim - 1, vdim);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P, .world = {0.2, 0.1}};
  g_inp.mapc2p = mapc2p;
  g_inp.bfield_func = bfield_var_func;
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

  struct gkyl_dg_geom_inp dgi = {.grid = &cgrid, .range = &crng_ext, .nquad = 2};
  struct gkyl_gk_dg_geom_inp gdgi = {.grid = &cgrid, .range = &crng_ext, .nquad = 2};
  struct gkyl_dg_geom *dg_ho = gkyl_dg_geom_new(&dgi);
  struct gkyl_gk_dg_geom *gdg_ho = gkyl_gk_dg_geom_new(&gdgi);
  gkyl_gk_dg_geom_populate_vol(dg_ho, gdg_ho, g_ho);
  gkyl_gk_dg_geom_populate_surf(dg_ho, gdg_ho, g_ho);
  struct gkyl_dg_geom *dg_dev = gkyl_dg_geom_new_from_host(&dgi, dg_ho, true);
  struct gkyl_gk_dg_geom *gdg_dev = gkyl_gk_dg_geom_new_from_host(&gdgi, gdg_ho, true);
  struct gkyl_mapc2p_inp c2p = {};
  struct gkyl_velocity_map *v_ho =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *v_dev =
    gkyl_velocity_map_new(c2p, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  int nc = cbasis.num_basis, np = pbasis.num_basis,
      nflux = cdim * sbasis.num_basis + svpar_basis.num_basis;
  int ncs[4] = {nc, np, np, 1};
  long szs[4] = {crng_ext.volume, prng_ext.volume, prng_ext.volume, prng_ext.volume};
  struct gkyl_array *ho[4], *dev[4], *fs_ho = gkyl_array_new(GKYL_DOUBLE, nflux, prng_ext.volume);
  for (int i = 0; i < 4; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], szs[i]);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], szs[i]);
  }
  for (long i = 0; i < crng_ext.volume; ++i) {
    double *p = gkyl_array_fetch(ho[0], i);
    for (int k = 0; k < nc; ++k) {
      p[k] = 0.2 * sin(0.31 * (i + 1) + 0.17 * k);
    }
  }
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *f = gkyl_array_fetch(ho[1], i);
    for (int k = 0; k < np; ++k) {
      f[k] = 0.4 + 0.15 * cos(0.23 * (i + 1) + 0.11 * k);
    }
  }
  gkyl_array_copy(dev[0], ho[0]);
  gkyl_array_copy(dev[1], ho[1]);
  gkyl_array_clear(ho[2], 0.0);
  gkyl_array_clear(ho[3], 0.0);

  bool zf[2 * GKYL_MAX_DIM] = {false};
  enum gkyl_gyrokinetic_bc_type bcs[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bcs[i] = GKYL_BC_GK_SPECIES_COPY;
  }
  struct gkyl_gk_collisionless_flux *fl_ho = gkyl_gk_collisionless_flux_new(
    &pgrid, &cbasis, &pbasis, 1.0, 1.5, GKYL_GK_COLLISIONLESS_ES, g_ho, dg_ho, gdg_ho, v_ho, bcs,
    false
  );
  gkyl_gk_collisionless_flux_surf(
    fl_ho, &crng, &prng, &crng_ext, &prng_ext, ho[0], ho[1], fs_ho, ho[3]
  );
  struct gkyl_dg_gyrokinetic_auxfields aux_ho = {.flux_surf = fs_ho, .phi = ho[0]};
  struct gkyl_dg_updater_gyrokinetic *up_ho = gkyl_dg_updater_gyrokinetic_new(
    &pgrid, &cbasis, &pbasis, &crng, &prng, zf, 1.0, 1.5, GKYL_GK_COLLISIONLESS_ES, g_ho, v_ho,
    &aux_ho, false
  );
  gkyl_dg_updater_gyrokinetic_advance(up_ho, &prng, ho[1], ho[3], ho[2]);

  if (cdim == 1) {
    struct gkyl_gk_collisionless_fused_1x2v_inp finp = {0};
    INIT_FUSED_INP(finp);
    gkyl_gk_collisionless_fused_1x2v_advance_cu(&finp, dev[0], dev[1], dev[3], dev[2]);
  } else if (cdim == 2) {
    struct gkyl_gk_collisionless_fused_2x2v_inp finp = {0};
    INIT_FUSED_INP(finp);
    gkyl_gk_collisionless_fused_2x2v_advance_cu(&finp, dev[0], dev[1], dev[3], dev[2]);
  } else {
    struct gkyl_gk_collisionless_fused_3x2v_inp finp = {0};
    INIT_FUSED_INP(finp);
    gkyl_gk_collisionless_fused_3x2v_advance_cu(&finp, dev[0], dev[1], dev[3], dev[2]);
  }
  cmp_dev_arr(&prng, ho[2], dev[2], np);
  cmp_dev_arr(&prng, ho[3], dev[3], 1);

  if (cdim == 3) {
    struct gkyl_array *fs_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, nflux, prng_ext.volume);
    gkyl_array_clear(dev[2], 0.0);
    gkyl_array_clear(dev[3], 0.0);
    struct gkyl_gk_collisionless_flux *fl_dev = gkyl_gk_collisionless_flux_new(
      &pgrid, &cbasis, &pbasis, 1.0, 1.5, GKYL_GK_COLLISIONLESS_ES, g_dev, dg_dev, gdg_dev, v_dev,
      bcs, true
    );
    gkyl_gk_collisionless_flux_surf(
      fl_dev, &crng, &prng, &crng_ext, &prng_ext, dev[0], dev[1], fs_dev, dev[3]
    );
    struct gkyl_dg_gyrokinetic_auxfields aux_dev = {
      .flux_surf = fs_dev,
      .phi = dev[0],
      .apar = dev[0],
      .apardot = dev[0],
    };
    struct gkyl_dg_updater_gyrokinetic *up_dev = gkyl_dg_updater_gyrokinetic_new(
      &pgrid, &cbasis, &pbasis, &crng, &prng, zf, 1.0, 1.5, GKYL_GK_COLLISIONLESS_ES, g_dev, v_dev,
      &aux_dev, true
    );
    gkyl_dg_updater_gyrokinetic_advance(up_dev, &prng, dev[1], dev[3], dev[2]);
    cmp_dev_arr(&prng, ho[2], dev[2], np);
    gkyl_dg_updater_gyrokinetic_release(up_dev);
    gkyl_gk_collisionless_flux_release(fl_dev);
    gkyl_array_release(fs_dev);
  }

  gkyl_dg_updater_gyrokinetic_release(up_ho);
  gkyl_gk_collisionless_flux_release(fl_ho);
  gkyl_array_release(fs_ho);
  for (int i = 0; i < 4; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
  gkyl_velocity_map_release(v_ho);
  gkyl_velocity_map_release(v_dev);
  gkyl_gk_dg_geom_release(gdg_ho);
  gkyl_gk_dg_geom_release(gdg_dev);
  gkyl_dg_geom_release(dg_ho);
  gkyl_dg_geom_release(dg_dev);
  gkyl_gk_geometry_release(g_ho);
  gkyl_gk_geometry_release(g_dev);
  gkyl_position_map_release(pmap);
}
#undef INIT_FUSED_INP

void
test_dg_gyrokinetic_collisionless_dev(void)
{
  check_collisionless_parity_dev(1);
  check_collisionless_parity_dev(2);
  check_collisionless_parity_dev(3);
}
#endif

TEST_LIST = {
  {"dg_gyrokinetic_parallel_only_1x", test_dg_gyrokinetic_parallel_only_1x},
  {"dg_gyrokinetic_ho", test_dg_gyrokinetic_ho},
#ifdef GKYL_HAVE_CUDA
  {"dg_gyrokinetic_collisionless_dev", test_dg_gyrokinetic_collisionless_dev},
#endif
  {NULL, NULL}
};
