#include <acutest.h>
#include <gkyl_gk_collisionless_flux_kernels.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_gyrokinetic_priv.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_range.h>
#include <gkyl_velocity_map.h>
#include <gkyl_basis.h>
#include <gkyl_position_map.h>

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
    &confBasis, &basis, &confRange, &phaseRange, charge, mass, GKYL_GK_COLLISIONLESS_EM, false,
    false, GKYL_GK_DELTAF_NONE, gk_geom, gvm, false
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

    // Repeat the checks for fluxes through a v_parallel cell face (zero apar and apardot).
    struct gkyl_dg_vol_geom dg[2] = {{.Jc = 1.0}, {.Jc = 1.0}};
    struct gkyl_gk_dg_vol_geom gk[2] = {{.B3 = 1.0, .bmag = 2.0}, {.B3 = 1.0, .bmag = 2.0}};
    double prime[] = {1.0, 1.0};
    double (*surf)(const double *, const double *, const double *, const double *, const double *, const double *, double, double, const struct gkyl_dg_vol_geom *, const struct gkyl_gk_dg_vol_geom *, const double *, const double *, const double *, const double *, const double *, const double *, double *) =
      vdim == 1 ? gk_collisionless_flux_surfvpar_1x1v_ser_p1 :
                  gk_collisionless_flux_surfvpar_1x2v_ser_p1;

    double sa[12] = {0.0}, sb[12] = {0.0}, se[12] = {0.0}, sm[12] = {0.0}, sf[12] = {0.0};
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, phi, zero, zero, f, f, sa);
    // Perturb the curvature data at both configuration-space quadrature nodes.
    for (int q = 0; q < 2; ++q) {
      for (int d = 0; d < 3; ++d) {
        gk[q].dualcurlbhat.x[d] = 2.0 + d + q;
      }
    }
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, phi, zero, zero, f, f, sb);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, uniform, zero, zero, zero, f, f, sf);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, uniform, phi, zero, zero, f, f, se);
    surf(w, dx, prime, prime, vm, vs, 1, 1, dg, gk, b, zero, zero, zero, f, f, sm);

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

// Number of models used in the delta-f tests (full-f, nonlinear delta-f and linear
// delta-f), of fields (phi, A_parallel and its time derivative), and maximum number of
// passes the collisionless terms are computed in (2 if electromagnetic).
enum { DELTAF_TEST_NUM_TYPES = 3, DELTAF_TEST_NUM_FIELDS = 3, DELTAF_TEST_MAX_PASSES = 2 };

// Objects needed to compute the collisionless terms in the delta-f tests.
struct deltaf_test {
  bool use_gpu;
  struct gkyl_range conf, conf_ext, phase, phase_ext;
  enum gkyl_gk_deltaf_type types[DELTAF_TEST_NUM_TYPES];
  int num_mu; // Number of mu cells the fields depend on.
  int num_passes; // Number of passes the collisionless terms are computed in.
  // Surface flux updaters and collisionless solvers of each pass.
  struct gkyl_gk_collisionless_flux *flux_op[DELTAF_TEST_NUM_TYPES][DELTAF_TEST_MAX_PASSES];
  struct gkyl_dg_updater_gyrokinetic *slvr[DELTAF_TEST_NUM_TYPES][DELTAF_TEST_MAX_PASSES];
  // Arrays the solvers point to (on device if use_gpu): phi, A_parallel and its time
  // derivative, the background and the surface flux.
  struct gkyl_array *flds[DELTAF_TEST_NUM_FIELDS], *f0, *flux_surf;
  struct gkyl_array *fin, *rhs, *cflrate; // Buffers (on device if use_gpu).
};

// Host arrays with phi, A_parallel and its time derivative.
struct deltaf_test_flds {
  struct gkyl_array *arr[DELTAF_TEST_NUM_FIELDS];
};

// Results of computing the collisionless terms (host arrays).
struct deltaf_test_out {
  struct gkyl_array *flux_surf, *rhs, *cflrate;
};

// Pseudo-random number in [-1,1]. Deterministic so the tests are reproducible.
static double
deltaf_test_rand(uint64_t *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return 2.0 * ((double)(*state >> 11) / 9007199254740992.0) - 1.0;
}

// Fill a host array with pseudo-random numbers in [mean-amp, mean+amp].
static void
deltaf_test_fill(struct gkyl_array *arr, double mean, double amp, uint64_t *state)
{
  double *arr_d = arr->data;
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    arr_d[i] = mean + amp * deltaf_test_rand(state);
  }
}

static struct gkyl_array *
deltaf_test_mkarr(bool use_gpu, long nc, long size)
{
  struct gkyl_array *arr = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                                     gkyl_array_new(GKYL_DOUBLE, nc, size);
  gkyl_array_clear(arr, 0.0);
  return arr;
}

static struct deltaf_test_out
deltaf_test_out_new(const struct deltaf_test *tst)
{
  return (struct deltaf_test_out){
    .flux_surf = deltaf_test_mkarr(false, tst->flux_surf->ncomp, tst->flux_surf->size),
    .rhs = deltaf_test_mkarr(false, tst->rhs->ncomp, tst->rhs->size),
    .cflrate = deltaf_test_mkarr(false, tst->cflrate->ncomp, tst->cflrate->size),
  };
}

static void
deltaf_test_out_release(struct deltaf_test_out *out)
{
  gkyl_array_release(out->flux_surf);
  gkyl_array_release(out->rhs);
  gkyl_array_release(out->cflrate);
}

static struct deltaf_test_flds
deltaf_test_flds_new(const struct deltaf_test *tst)
{
  struct deltaf_test_flds flds;
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    flds.arr[k] = deltaf_test_mkarr(false, tst->flds[k]->ncomp, tst->flds[k]->size);
  }
  return flds;
}

// Set out = fac1*in1 + fac2*in2 (in2 may be NULL).
static void
deltaf_test_flds_comb(
  struct deltaf_test_flds *out, double fac1, const struct deltaf_test_flds *in1, double fac2,
  const struct deltaf_test_flds *in2
)
{
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    gkyl_array_set(out->arr[k], fac1, in1->arr[k]);
    if (in2) {
      gkyl_array_accumulate(out->arr[k], fac2, in2->arr[k]);
    }
  }
}

static void
deltaf_test_flds_release(struct deltaf_test_flds *flds)
{
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    gkyl_array_release(flds->arr[k]);
  }
}

// Compute the surface flux, the RHS and the CFL rate of the collisionless terms of
// model tst->types[type_idx], for the (host) fields flds_ho and distribution fin_ho.
static void
deltaf_test_calc(
  struct deltaf_test *tst, int type_idx, const struct deltaf_test_flds *flds_ho,
  const struct gkyl_array *fin_ho, struct deltaf_test_out *out
)
{
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    gkyl_array_copy(tst->flds[k], flds_ho->arr[k]);
  }
  gkyl_array_copy(tst->fin, fin_ho);
  gkyl_array_clear(tst->flux_surf, 0.0);
  gkyl_array_clear(tst->rhs, 0.0);
  gkyl_array_clear(tst->cflrate, 0.0);

  // Electromagnetic terms are computed in two passes (the second one after Ohm's law in
  // a simulation), each adding its surface fluxes and its contribution to the RHS.
  for (int pass = 0; pass < tst->num_passes; ++pass) {
    if (tst->types[type_idx] == GKYL_GK_DELTAF_NONE) {
      gkyl_gk_collisionless_flux_surf(
        tst->flux_op[type_idx][pass], &tst->conf, &tst->phase, &tst->conf_ext, &tst->phase_ext,
        tst->flds[0], tst->num_mu, tst->flds[1], tst->flds[2], tst->fin, tst->flux_surf,
        tst->cflrate
      );
    } else {
      gkyl_gk_collisionless_flux_surf_deltaf(
        tst->flux_op[type_idx][pass], &tst->conf, &tst->phase, &tst->conf_ext, &tst->phase_ext,
        tst->flds[0], tst->num_mu, tst->flds[1], tst->flds[2], tst->f0, tst->fin, tst->flux_surf,
        tst->cflrate
      );
    }
    gkyl_dg_updater_gyrokinetic_advance(
      tst->slvr[type_idx][pass], &tst->phase, tst->fin, tst->cflrate, tst->rhs
    );
  }

  gkyl_array_copy(out->flux_surf, tst->flux_surf);
  gkyl_array_copy(out->rhs, tst->rhs);
  gkyl_array_copy(out->cflrate, tst->cflrate);
}

// Check that two host arrays agree to a tolerance relative to their largest element.
static void
deltaf_test_check_close(const struct gkyl_array *arr, const struct gkyl_array *ref, double rel_tol)
{
  const double *arr_d = arr->data, *ref_d = ref->data;
  double max_diff = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < ref->size * ref->ncomp; ++i) {
    max_diff = fmax(max_diff, fabs(arr_d[i] - ref_d[i]));
    max_ref = fmax(max_ref, fabs(ref_d[i]));
  }
  TEST_CHECK(max_ref > 0.0);
  TEST_CHECK(max_diff <= rel_tol * max_ref);
  TEST_MSG("max |diff| = %.3e, max |ref| = %.3e, rel_tol = %.1e", max_diff, max_ref, rel_tol);
}

// Check all the outputs of the collisionless terms.
static void
deltaf_test_check_out(
  const struct deltaf_test_out *out, const struct deltaf_test_out *ref, double rel_tol,
  bool check_cflrate
)
{
  deltaf_test_check_close(out->flux_surf, ref->flux_surf, rel_tol);
  deltaf_test_check_close(out->rhs, ref->rhs, rel_tol);
  if (check_cflrate) {
    deltaf_test_check_close(out->cflrate, ref->cflrate, rel_tol);
  }
}

// Affine velocity map with a zero crossing inside a vpar cell.
static void
deltaf_test_velocity_map(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  int vdim = *(int *)ctx;
  vp[0] = 1.5 * vc[0] + 0.2;
  if (vdim == 2) {
    vp[1] = 1.2 * vc[1];
  }
}

// Compare the delta-f collisionless terms, which evolve the perturbation df around a
// static background f0, against the full-f ones for pseudo-random geometry and fields
// (the identities checked are algebraic, so they hold for any input). The terms are
// electrostatic or electromagnetic (is_em), with fields that depend on the mu cell
// (mu_dep, as when they are gyroaveraged in each mu cell) or not.
static void
test_dg_gyrokinetic_deltaf_species(
  int cdim, int vdim, double charge, double mass, bool is_em, bool mu_dep, bool use_gpu
)
{
  int pdim = cdim + vdim;
  uint64_t rng_state = 7 + 10 * cdim + vdim;

  // Grids and ranges.
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = -1.0;
    upper[d] = 1.0 + 0.2 * d;
    cells[d] = 3;
    ghost[d] = 1;
  }
  lower[cdim] = -1.0;
  upper[cdim] = 1.0;
  cells[cdim] = 4;
  if (vdim == 2) {
    lower[cdim + 1] = 0.2;
    upper[cdim + 1] = 1.8;
    cells[cdim + 1] = 2;
  }

  struct deltaf_test tst = {
    .use_gpu = use_gpu,
    .types = {GKYL_GK_DELTAF_NONE, GKYL_GK_DELTAF_NONLINEAR, GKYL_GK_DELTAF_LINEAR},
    .num_mu = mu_dep && vdim == 2 ? cells[cdim + 1] : 1,
    .num_passes = is_em ? 2 : 1,
  };
  enum gkyl_gk_collisionless_type collless_type = is_em ? GKYL_GK_COLLISIONLESS_EM :
                                                          GKYL_GK_COLLISIONLESS_ES;

  struct gkyl_rect_grid grid, conf_grid, vel_grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, lower + cdim, upper + cdim, cells + cdim);
  struct gkyl_range vel, vel_ext;
  gkyl_create_grid_ranges(&grid, ghost, &tst.phase_ext, &tst.phase);
  gkyl_create_grid_ranges(&conf_grid, ghost, &tst.conf_ext, &tst.conf);
  gkyl_create_grid_ranges(&vel_grid, (int[]){0, 0}, &vel_ext, &vel);

  // Basis functions (hybrid in phase-space, as the app does for p=1).
  struct gkyl_basis basis, conf_basis, surf_basis, surf_vpar_basis;
  gkyl_cart_modal_serendip(&conf_basis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&surf_vpar_basis, pdim - 1, 1);
  if (vdim > 1) {
    gkyl_cart_modal_gkhybrid(&surf_basis, cdim - 1, vdim);
  } else {
    gkyl_cart_modal_serendip(&surf_basis, pdim - 1, 2);
  }

  // Geometry, populated with pseudo-random numbers (and nonzero bmag, Jacobian, area).
  struct gkyl_gk_geometry_inp geo_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .grid = conf_grid,
    .basis = conf_basis,
    .local = tst.conf,
    .local_ext = tst.conf_ext,
    .global = tst.conf,
    .global_ext = tst.conf_ext,
  };
  struct gk_geometry *gk_geom_ho = gkyl_gk_geometry_new(NULL, &geo_inp, false);
  deltaf_test_fill(gk_geom_ho->geo_corn.bmag, 2.0 * pow(sqrt(2.0), cdim), 0.3, &rng_state);
  deltaf_test_fill(gk_geom_ho->geo_int.B3overB, pow(sqrt(2.0), cdim), 0.3, &rng_state);
  deltaf_test_fill(gk_geom_ho->geo_int.dualcurlbhatoverB, 0.0, 0.5, &rng_state);
  deltaf_test_fill(gk_geom_ho->geo_int.bioverJB, 0.0, 0.5, &rng_state);
  deltaf_test_fill(gk_geom_ho->geo_int.b_i, 0.0, 0.5, &rng_state);
  deltaf_test_fill(gk_geom_ho->geo_int.jacobtot_inv, pow(sqrt(2.0), cdim), 0.3, &rng_state);
  for (int d = 0; d < cdim; ++d) {
    deltaf_test_fill(gk_geom_ho->geo_surf[d].jacobgeo_ratio, 1.0, 0.1, &rng_state);
  }
  struct gk_geometry *gk_geom = use_gpu ? gkyl_gk_geometry_new(gk_geom_ho, &geo_inp, true) :
                                          gkyl_gk_geometry_acquire(gk_geom_ho);

  struct gkyl_dg_geom_inp dg_geom_inp = {
    .grid = &conf_grid,
    .range = &tst.conf_ext,
    .skip_geometry_creation = true,
    .nquad = 2,
  };
  struct gkyl_gk_dg_geom_inp gk_dg_geom_inp = {
    .grid = &conf_grid,
    .range = &tst.conf_ext,
    .skip_geometry_creation = true,
    .nquad = 2,
  };
  struct gkyl_dg_geom *dg_geom_ho = gkyl_dg_geom_new(&dg_geom_inp);
  struct gkyl_gk_dg_geom *gk_dg_geom_ho = gkyl_gk_dg_geom_new(&gk_dg_geom_inp);
  int num_surf_quad = 1 << (cdim - 1), num_vol_quad = 1 << cdim;
  for (long cell = 0; cell < tst.conf_ext.volume; ++cell) {
    for (int d = 0; d < cdim; ++d) {
      struct gkyl_dg_surf_geom *dgs = gkyl_array_fetch(dg_geom_ho->surf_geom[d], cell);
      struct gkyl_gk_dg_surf_geom *gkdgs = gkyl_array_fetch(gk_dg_geom_ho->surf_geom[d], cell);
      for (int q = 0; q < num_surf_quad; ++q) {
        dgs[q].area_elem = 1.0 + 0.3 * deltaf_test_rand(&rng_state);
        gkdgs[q].B3 = 1.0 + 0.3 * deltaf_test_rand(&rng_state);
        gkdgs[q].normcurlbhat = 0.5 * deltaf_test_rand(&rng_state);
        gkdgs[q].bmag = 2.0 + 0.3 * deltaf_test_rand(&rng_state);
        gkdgs[q].Jc = 1.0 + 0.3 * deltaf_test_rand(&rng_state);
        for (int k = 0; k < 3; ++k) {
          gkdgs[q].bhat.x[k] = 0.5 * deltaf_test_rand(&rng_state);
        }
      }
    }
    struct gkyl_dg_vol_geom *dgv = gkyl_array_fetch(dg_geom_ho->vol_geom, cell);
    struct gkyl_gk_dg_vol_geom *gkdgv = gkyl_array_fetch(gk_dg_geom_ho->vol_geom, cell);
    for (int q = 0; q < num_vol_quad; ++q) {
      dgv[q].Jc = 1.0 + 0.3 * deltaf_test_rand(&rng_state);
      gkdgv[q].bmag = 2.0 + 0.3 * deltaf_test_rand(&rng_state);
      gkdgv[q].B3 = 1.0 + 0.3 * deltaf_test_rand(&rng_state);
      for (int k = 0; k < 3; ++k) {
        gkdgv[q].dualcurlbhat.x[k] = 0.5 * deltaf_test_rand(&rng_state);
        gkdgv[q].bioverJB.x[k] = 0.5 * deltaf_test_rand(&rng_state);
      }
    }
  }
  struct gkyl_dg_geom *dg_geom = gkyl_dg_geom_new_from_host(&dg_geom_inp, dg_geom_ho, use_gpu);
  struct gkyl_gk_dg_geom *gk_dg_geom =
    gkyl_gk_dg_geom_new_from_host(&gk_dg_geom_inp, gk_dg_geom_ho, use_gpu);

  struct gkyl_velocity_map *vel_map = gkyl_velocity_map_new(
    (struct gkyl_mapc2p_inp){.mapping = deltaf_test_velocity_map, .ctx = &vdim}, grid, vel_grid,
    tst.phase, tst.phase_ext, vel, vel_ext, use_gpu
  );

  // Arrays the solvers point to, and buffers.
  long conf_vol = tst.conf_ext.volume, phase_vol = tst.phase_ext.volume;
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    tst.flds[k] = deltaf_test_mkarr(use_gpu, tst.num_mu * conf_basis.num_basis, conf_vol);
  }
  tst.f0 = deltaf_test_mkarr(use_gpu, basis.num_basis, phase_vol);
  tst.flux_surf =
    deltaf_test_mkarr(use_gpu, cdim * surf_basis.num_basis + surf_vpar_basis.num_basis, phase_vol);
  tst.fin = deltaf_test_mkarr(use_gpu, basis.num_basis, phase_vol);
  tst.rhs = deltaf_test_mkarr(use_gpu, basis.num_basis, phase_vol);
  tst.cflrate = deltaf_test_mkarr(use_gpu, 1, phase_vol);

  // Updaters for each model of the collisionless terms.
  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int d = 0; d < 2 * GKYL_MAX_CDIM; ++d) {
    bctype_conf[d] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  const bool is_zero_flux[2 * GKYL_MAX_DIM] = {false};
  for (int i = 0; i < DELTAF_TEST_NUM_TYPES; ++i) {
    struct gkyl_dg_gyrokinetic_auxfields aux = {
      .flux_surf = tst.flux_surf,
      .phi = tst.flds[0],
      .num_mu = tst.num_mu,
      .apar = tst.flds[1],
      .apardot = tst.flds[2],
      .f0 = tst.types[i] != GKYL_GK_DELTAF_NONE ? tst.f0 : NULL,
    };
    for (int pass = 0; pass < tst.num_passes; ++pass) {
      bool complete_em = pass == 1;
      tst.flux_op[i][pass] = gkyl_gk_collisionless_flux_new(
        &grid, &conf_basis, &basis, charge, mass, collless_type, false, complete_em, tst.types[i],
        gk_geom, dg_geom, gk_dg_geom, vel_map, bctype_conf, use_gpu
      );
      tst.slvr[i][pass] = gkyl_dg_updater_gyrokinetic_new(
        &grid, &conf_basis, &basis, &tst.conf, &tst.phase, is_zero_flux, charge, mass,
        collless_type, false, complete_em, tst.types[i], gk_geom, vel_map, &aux, use_gpu
      );
    }
  }

  // Pseudo-random background, perturbations and fields, including ghost cells.
  struct gkyl_array *f0_ho = deltaf_test_mkarr(false, basis.num_basis, phase_vol);
  struct gkyl_array *df1_ho = deltaf_test_mkarr(false, basis.num_basis, phase_vol);
  struct gkyl_array *df2_ho = deltaf_test_mkarr(false, basis.num_basis, phase_vol);
  struct gkyl_array *fwork_ho = deltaf_test_mkarr(false, basis.num_basis, phase_vol);
  struct deltaf_test_flds flds1_ho = deltaf_test_flds_new(&tst);
  struct deltaf_test_flds flds2_ho = deltaf_test_flds_new(&tst);
  struct deltaf_test_flds flds0_ho = deltaf_test_flds_new(&tst); // =0.
  struct deltaf_test_flds fldswork_ho = deltaf_test_flds_new(&tst);
  deltaf_test_fill(f0_ho, 0.5, 1.0, &rng_state);
  deltaf_test_fill(df1_ho, 0.0, 1.0, &rng_state);
  deltaf_test_fill(df2_ho, 0.0, 1.0, &rng_state);
  // A_parallel and its time derivative are only used by the electromagnetic terms.
  for (int k = 0; k < (is_em ? DELTAF_TEST_NUM_FIELDS : 1); ++k) {
    deltaf_test_fill(flds1_ho.arr[k], 0.0, 1.0, &rng_state);
    deltaf_test_fill(flds2_ho.arr[k], 0.0, 1.0, &rng_state);
  }
  gkyl_array_copy(tst.f0, f0_ho);

  int full_f = 0, deltaf_nonlin = 1, deltaf_lin = 2; // Indices in tst.types.
  struct deltaf_test_out out_ref = deltaf_test_out_new(&tst), out_bg = deltaf_test_out_new(&tst),
                         out_nonlin = deltaf_test_out_new(&tst),
                         out_lin = deltaf_test_out_new(&tst), out_lin2 = deltaf_test_out_new(&tst),
                         out = deltaf_test_out_new(&tst);

  // 1. The nonlinear delta-f terms equal the full-f terms of f0+df, minus the terms of
  //    the background f0 in the absence of fields. Same CFL rate as full-f.
  gkyl_array_set(fwork_ho, 1.0, f0_ho);
  gkyl_array_accumulate(fwork_ho, 1.0, df1_ho);
  deltaf_test_calc(&tst, full_f, &flds1_ho, fwork_ho, &out_ref);
  deltaf_test_calc(&tst, full_f, &flds0_ho, f0_ho, &out_bg);
  deltaf_test_calc(&tst, deltaf_nonlin, &flds1_ho, df1_ho, &out_nonlin);
  deltaf_test_check_close(out_nonlin.cflrate, out_ref.cflrate, 1e-12);
  gkyl_array_accumulate(out_ref.flux_surf, -1.0, out_bg.flux_surf);
  gkyl_array_accumulate(out_ref.rhs, -1.0, out_bg.rhs);
  deltaf_test_check_out(&out_nonlin, &out_ref, 1e-12, false);

  // 2. The linear delta-f terms are the linearization of the nonlinear ones about
  //    (df, fields) = 0, with a CFL rate that is independent of the fields.
  deltaf_test_calc(&tst, deltaf_lin, &flds1_ho, df1_ho, &out_lin);
  deltaf_test_check_close(out_lin.cflrate, out_bg.cflrate, 1e-12);
  if (vdim > 1) {
    // The upwinded flux is only differentiable where the background speed is nonzero.
    // In 1v there is no mirror force, so the background speed is zero at every vpar
    // surface; there the linear terms use a central flux of the background instead.
    double eps = 1e-7;
    gkyl_array_set(fwork_ho, eps, df1_ho);
    deltaf_test_flds_comb(&fldswork_ho, eps, &flds1_ho, 0.0, NULL);
    deltaf_test_calc(&tst, deltaf_nonlin, &fldswork_ho, fwork_ho, &out);
    gkyl_array_scale(out.flux_surf, 1.0 / eps);
    gkyl_array_scale(out.rhs, 1.0 / eps);
    deltaf_test_check_out(&out, &out_lin, 1e-4, false);
  }

  // 3. The linear delta-f terms are linear in (df, fields).
  double fac1 = 0.7, fac2 = -1.9;
  deltaf_test_calc(&tst, deltaf_lin, &flds2_ho, df2_ho, &out_lin2);
  gkyl_array_set(fwork_ho, fac1, df1_ho);
  gkyl_array_accumulate(fwork_ho, fac2, df2_ho);
  deltaf_test_flds_comb(&fldswork_ho, fac1, &flds1_ho, fac2, &flds2_ho);
  deltaf_test_calc(&tst, deltaf_lin, &fldswork_ho, fwork_ho, &out);
  gkyl_array_scale(out_lin.flux_surf, fac1);
  gkyl_array_accumulate(out_lin.flux_surf, fac2, out_lin2.flux_surf);
  gkyl_array_scale(out_lin.rhs, fac1);
  gkyl_array_accumulate(out_lin.rhs, fac2, out_lin2.rhs);
  deltaf_test_check_out(&out, &out_lin, 1e-12, false);

  // 4. Without fields the perturbation is advected like a full-f distribution.
  deltaf_test_calc(&tst, full_f, &flds0_ho, df1_ho, &out_ref);
  deltaf_test_calc(&tst, deltaf_nonlin, &flds0_ho, df1_ho, &out_nonlin);
  deltaf_test_calc(&tst, deltaf_lin, &flds0_ho, df1_ho, &out_lin);
  deltaf_test_check_out(&out_nonlin, &out_ref, 1e-12, true);
  deltaf_test_check_out(&out_lin, &out_ref, 1e-12, true);

  deltaf_test_out_release(&out_ref);
  deltaf_test_out_release(&out_bg);
  deltaf_test_out_release(&out_nonlin);
  deltaf_test_out_release(&out_lin);
  deltaf_test_out_release(&out_lin2);
  deltaf_test_out_release(&out);
  gkyl_array_release(f0_ho);
  gkyl_array_release(df1_ho);
  gkyl_array_release(df2_ho);
  gkyl_array_release(fwork_ho);
  deltaf_test_flds_release(&flds1_ho);
  deltaf_test_flds_release(&flds2_ho);
  deltaf_test_flds_release(&flds0_ho);
  deltaf_test_flds_release(&fldswork_ho);
  for (int i = 0; i < DELTAF_TEST_NUM_TYPES; ++i) {
    for (int pass = 0; pass < tst.num_passes; ++pass) {
      gkyl_gk_collisionless_flux_release(tst.flux_op[i][pass]);
      gkyl_dg_updater_gyrokinetic_release(tst.slvr[i][pass]);
    }
  }
  for (int k = 0; k < DELTAF_TEST_NUM_FIELDS; ++k) {
    gkyl_array_release(tst.flds[k]);
  }
  gkyl_array_release(tst.f0);
  gkyl_array_release(tst.flux_surf);
  gkyl_array_release(tst.fin);
  gkyl_array_release(tst.rhs);
  gkyl_array_release(tst.cflrate);
  gkyl_velocity_map_release(vel_map);
  gkyl_dg_geom_release(dg_geom);
  gkyl_gk_dg_geom_release(gk_dg_geom);
  gkyl_dg_geom_release(dg_geom_ho);
  gkyl_gk_dg_geom_release(gk_dg_geom_ho);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_gk_geometry_release(gk_geom_ho);
}

// Delta-f tests: ion-like species unless elc (electron-like: negative charge, small mass),
// electrostatic unless em, with fields independent of mu unless mu.
void
test_dg_gyrokinetic_deltaf_1x1v_ho()
{
  test_dg_gyrokinetic_deltaf_species(1, 1, 1.3, 0.7, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_1x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, 1.3, 0.7, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_2x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_elc_1x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, -1.0, 0.01, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_elc_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, -1.0, 0.01, false, false, false);
}

void
test_dg_gyrokinetic_deltaf_mu_2x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, false, true, false);
}

void
test_dg_gyrokinetic_deltaf_mu_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, false, true, false);
}

void
test_dg_gyrokinetic_deltaf_em_1x1v_ho()
{
  test_dg_gyrokinetic_deltaf_species(1, 1, 1.3, 0.7, true, false, false);
}

void
test_dg_gyrokinetic_deltaf_em_1x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, 1.3, 0.7, true, false, false);
}

void
test_dg_gyrokinetic_deltaf_em_2x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, true, false, false);
}

void
test_dg_gyrokinetic_deltaf_em_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, true, false, false);
}

void
test_dg_gyrokinetic_deltaf_em_elc_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, -1.0, 0.01, true, false, false);
}

void
test_dg_gyrokinetic_deltaf_em_mu_3x2v_ho()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, true, true, false);
}

#ifdef GKYL_HAVE_CUDA

void
test_dg_gyrokinetic_deltaf_1x1v_dev()
{
  test_dg_gyrokinetic_deltaf_species(1, 1, 1.3, 0.7, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_1x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, 1.3, 0.7, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_2x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_elc_1x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, -1.0, 0.01, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_elc_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, -1.0, 0.01, false, false, true);
}

void
test_dg_gyrokinetic_deltaf_mu_2x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, false, true, true);
}

void
test_dg_gyrokinetic_deltaf_mu_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, false, true, true);
}

void
test_dg_gyrokinetic_deltaf_em_1x1v_dev()
{
  test_dg_gyrokinetic_deltaf_species(1, 1, 1.3, 0.7, true, false, true);
}

void
test_dg_gyrokinetic_deltaf_em_1x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(1, 2, 1.3, 0.7, true, false, true);
}

void
test_dg_gyrokinetic_deltaf_em_2x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(2, 2, 1.3, 0.7, true, false, true);
}

void
test_dg_gyrokinetic_deltaf_em_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, true, false, true);
}

void
test_dg_gyrokinetic_deltaf_em_elc_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, -1.0, 0.01, true, false, true);
}

void
test_dg_gyrokinetic_deltaf_em_mu_3x2v_dev()
{
  test_dg_gyrokinetic_deltaf_species(3, 2, 1.3, 0.7, true, true, true);
}

#endif

TEST_LIST = {
  {"dg_gyrokinetic_parallel_only_1x", test_dg_gyrokinetic_parallel_only_1x},
  {"dg_gyrokinetic_ho", test_dg_gyrokinetic_ho},
  {"dg_gyrokinetic_deltaf_1x1v_ho", test_dg_gyrokinetic_deltaf_1x1v_ho},
  {"dg_gyrokinetic_deltaf_1x2v_ho", test_dg_gyrokinetic_deltaf_1x2v_ho},
  {"dg_gyrokinetic_deltaf_2x2v_ho", test_dg_gyrokinetic_deltaf_2x2v_ho},
  {"dg_gyrokinetic_deltaf_3x2v_ho", test_dg_gyrokinetic_deltaf_3x2v_ho},
  {"dg_gyrokinetic_deltaf_elc_1x2v_ho", test_dg_gyrokinetic_deltaf_elc_1x2v_ho},
  {"dg_gyrokinetic_deltaf_elc_3x2v_ho", test_dg_gyrokinetic_deltaf_elc_3x2v_ho},
  {"dg_gyrokinetic_deltaf_mu_2x2v_ho", test_dg_gyrokinetic_deltaf_mu_2x2v_ho},
  {"dg_gyrokinetic_deltaf_mu_3x2v_ho", test_dg_gyrokinetic_deltaf_mu_3x2v_ho},
  {"dg_gyrokinetic_deltaf_em_1x1v_ho", test_dg_gyrokinetic_deltaf_em_1x1v_ho},
  {"dg_gyrokinetic_deltaf_em_1x2v_ho", test_dg_gyrokinetic_deltaf_em_1x2v_ho},
  {"dg_gyrokinetic_deltaf_em_2x2v_ho", test_dg_gyrokinetic_deltaf_em_2x2v_ho},
  {"dg_gyrokinetic_deltaf_em_3x2v_ho", test_dg_gyrokinetic_deltaf_em_3x2v_ho},
  {"dg_gyrokinetic_deltaf_em_elc_3x2v_ho", test_dg_gyrokinetic_deltaf_em_elc_3x2v_ho},
  {"dg_gyrokinetic_deltaf_em_mu_3x2v_ho", test_dg_gyrokinetic_deltaf_em_mu_3x2v_ho},
#ifdef GKYL_HAVE_CUDA
  {"dg_gyrokinetic_deltaf_1x1v_dev", test_dg_gyrokinetic_deltaf_1x1v_dev},
  {"dg_gyrokinetic_deltaf_1x2v_dev", test_dg_gyrokinetic_deltaf_1x2v_dev},
  {"dg_gyrokinetic_deltaf_2x2v_dev", test_dg_gyrokinetic_deltaf_2x2v_dev},
  {"dg_gyrokinetic_deltaf_3x2v_dev", test_dg_gyrokinetic_deltaf_3x2v_dev},
  {"dg_gyrokinetic_deltaf_elc_1x2v_dev", test_dg_gyrokinetic_deltaf_elc_1x2v_dev},
  {"dg_gyrokinetic_deltaf_elc_3x2v_dev", test_dg_gyrokinetic_deltaf_elc_3x2v_dev},
  {"dg_gyrokinetic_deltaf_mu_2x2v_dev", test_dg_gyrokinetic_deltaf_mu_2x2v_dev},
  {"dg_gyrokinetic_deltaf_mu_3x2v_dev", test_dg_gyrokinetic_deltaf_mu_3x2v_dev},
  {"dg_gyrokinetic_deltaf_em_1x1v_dev", test_dg_gyrokinetic_deltaf_em_1x1v_dev},
  {"dg_gyrokinetic_deltaf_em_1x2v_dev", test_dg_gyrokinetic_deltaf_em_1x2v_dev},
  {"dg_gyrokinetic_deltaf_em_2x2v_dev", test_dg_gyrokinetic_deltaf_em_2x2v_dev},
  {"dg_gyrokinetic_deltaf_em_3x2v_dev", test_dg_gyrokinetic_deltaf_em_3x2v_dev},
  {"dg_gyrokinetic_deltaf_em_elc_3x2v_dev", test_dg_gyrokinetic_deltaf_em_elc_3x2v_dev},
  {"dg_gyrokinetic_deltaf_em_mu_3x2v_dev", test_dg_gyrokinetic_deltaf_em_mu_3x2v_dev},
#endif
  {NULL, NULL}
};
