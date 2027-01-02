// Tests of the PKPM configuration-space face flux (dg_pkpm_remap_flux_surf): the HLL flux of the
// two sides' distributions mapped exactly to the face frame, blended with the label-paired flux.
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_pkpm_species_reflect.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_pkpm_remap_flux_surf.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_pkpm_harm_coeffs.h>
#include <gkyl_pkpm_remap_flux_kernels.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

// A velocity map with cells of unequal width, narrowest at zero: w = zeta (0.4 + 0.6 |zeta| / 12)
// (the grids of the tests that use it end at 12).
static void
eval_stretched_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  vp[0] = zc[0] * (0.4 + 0.6 * fabs(zc[0]) / 12.0);
}

// The velocity map of the velocity direction of a phase grid, with its range: vmap, or the
// identity map (a uniform grid of the normalized velocity) without one.
static struct gkyl_vlasov_velocity_map *
make_vel_map(const struct gkyl_rect_grid *pgrid, struct gkyl_range *vlocal, evalf_t vmap)
{
  int cdim = pgrid->ndim - 1;
  struct gkyl_rect_grid vgrid;
  gkyl_rect_grid_init(&vgrid, 1, &pgrid->lower[cdim], &pgrid->upper[cdim], &pgrid->cells[cdim]);
  int vghost[] = {0};
  struct gkyl_range vlocal_ext;
  gkyl_create_grid_ranges(&vgrid, vghost, &vlocal_ext, vlocal);
  struct gkyl_basis vbasis;
  gkyl_cart_modal_serendip(&vbasis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {{.eval_vmap = vmap}};
  return gkyl_vlasov_velocity_map_new(&vgrid, vlocal, &vbasis, inp_vmap, false, false);
}

struct test_setup {
  int cdim, pdim, nv, nc, np, nk, na;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_rect_grid cgrid, pgrid;
  struct gkyl_basis cbasis, pbasis;
  struct gkyl_range clocal, clocal_ext, plocal, plocal_ext, vlocal;
  struct gkyl_vlasov_velocity_map *vel_map;
  struct gkyl_dg_geom *dg_geom; // Geometry of the grid mapped by mapc2p (0 without one).
  struct gkyl_dg_node_geom *node_geom; // Node geometry of the face flux.
  struct gkyl_array *bvar, *fluid, *u, *xi, *theta, *f, *flux, *fluid_flux, *rate_f, *rate_fluid,
    *cfl_f, *cfl_fluid, *blend;
  // Field direction on the exterior side of the edge faces, in the ghost cells beyond them.
  struct gkyl_array *bvar_edge;
  struct gkyl_dg_pkpm_remap_flux_surf *up;
};

// Setup with a position map in every direction and a velocity map (pmap, vmap = NULL: the
// identity maps), or with the grid mapped by mapc2p (whose context is the number of
// configuration-space dimensions), and with the flux boundary conditions bc of the edges (NULL:
// every edge takes its ghost cells).
static void
setup_cells_geom(
  struct test_setup *s, int cdim, int nv, double wmax, const int *nx, evalf_t pmap, evalf_t vmap,
  evalf_t mapc2p, const enum gkyl_dg_fluid_flux_bc *bc
)
{
  int pdim = cdim + 1;
  s->cdim = cdim;
  s->pdim = pdim;
  s->nv = nv;
  double lower[4], upper[4];
  int cells[4], ccells[3], cghost[3], pghost[4];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = -1.0;
    upper[d] = 1.0;
    cells[d] = nx[d];
    ccells[d] = nx[d];
    cghost[d] = 1;
    pghost[d] = 1;
  }
  lower[cdim] = -wmax;
  upper[cdim] = wmax;
  cells[cdim] = nv;
  pghost[cdim] = 0;
  gkyl_rect_grid_init(&s->cgrid, cdim, lower, upper, ccells);
  gkyl_rect_grid_init(&s->pgrid, pdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&s->cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&s->pbasis, cdim, 1);
  gkyl_create_grid_ranges(&s->cgrid, cghost, &s->clocal_ext, &s->clocal);
  gkyl_create_grid_ranges(&s->pgrid, pghost, &s->plocal_ext, &s->plocal);
  struct gkyl_vlasov_position_map_inp pinp[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    pinp[d].eval_pmap = pmap;
  }
  s->pos_map =
    gkyl_vlasov_position_map_new(&s->cgrid, &s->clocal, &s->clocal_ext, &s->cbasis, pinp, false);

  s->nc = s->cbasis.num_basis;
  s->np = s->pbasis.num_basis;
  long cvol = s->clocal_ext.volume, pvol = s->plocal_ext.volume;
  s->bvar = mkarr(3 * s->nc, cvol);
  s->bvar_edge = mkarr(3 * (s->nc / 2), cvol);
  gkyl_array_clear(s->bvar_edge, 0.0);
  s->fluid = mkarr(5 * s->nc, cvol);
  s->u = mkarr(3 * s->nc, cvol);
  s->xi = mkarr(3 * s->nc, cvol);
  s->theta = mkarr(s->nc, cvol);
  s->f = mkarr(8 * s->np, pvol);
  s->rate_f = mkarr(cdim, pvol);
  s->rate_fluid = mkarr(cdim, cvol);
  s->cfl_f = mkarr(1, pvol);
  s->cfl_fluid = mkarr(1, cvol);
  s->blend = mkarr(cdim, cvol);
  gkyl_array_clear(s->f, 0.0);
  gkyl_array_clear(s->rate_f, 0.0);
  gkyl_array_clear(s->rate_fluid, 0.0);
  gkyl_array_clear(s->cfl_f, 0.0);
  gkyl_array_clear(s->cfl_fluid, 0.0);

  s->vel_map = make_vel_map(&s->pgrid, &s->vlocal, vmap);
  // Node geometry of the position map or of mapc2p, with the nodes of the face flux.
  s->dg_geom = 0;
  if (mapc2p) {
    s->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &s->cgrid,
      .range = &s->clocal_ext,
      .nquad = 2,
      .nquad_surf = 5,
      .ncurl = 3,
      .mapc2p = mapc2p,
      .ctx = &s->cdim,
    });
  }
  s->node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &s->cgrid,
    .conf_basis = &s->cbasis,
    .range = &s->clocal_ext,
    .num_surf_quad = 5,
    .dg_geom = s->dg_geom,
    .jacob_pos = s->pos_map->is_identity ? 0 : s->pos_map->jacob_pos_host,
    .use_gpu = false,
  });
  struct gkyl_dg_pkpm_remap_flux_surf_inp inp = {
    .phase_grid = &s->pgrid,
    .conf_basis = &s->cbasis,
    .phase_basis = &s->pbasis,
    .node_geom = s->node_geom,
    .vel_range = &s->vlocal,
    .vel_map = s->vel_map,
    .num_face_nodes = 5,
    .use_gpu = false,
  };
  for (int e = 0; e < 2 * cdim; ++e) {
    inp.bc[e] = bc ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  s->up = gkyl_dg_pkpm_remap_flux_surf_inew(&inp);
  s->nk = gkyl_dg_pkpm_remap_flux_surf_num_surf_basis(s->up);
  s->na = gkyl_dg_pkpm_remap_flux_surf_num_surf_basis_fluid(s->up);
  TEST_CHECK(s->nk == s->np / 2);
  s->flux = mkarr(2 * 8 * cdim * s->nk, pvol);
  s->fluid_flux = mkarr(5 * cdim * s->na, cvol);
  gkyl_array_clear(s->flux, 0.0);
  gkyl_array_clear(s->fluid_flux, 0.0);
}

static void
setup_cells_maps(
  struct test_setup *s, int cdim, int nv, double wmax, const int *nx, evalf_t pmap, evalf_t vmap
)
{
  setup_cells_geom(s, cdim, nv, wmax, nx, pmap, vmap, NULL, NULL);
}

static void
setup_cells_map(struct test_setup *s, int cdim, int nv, double wmax, const int *nx, evalf_t pmap)
{
  setup_cells_maps(s, cdim, nv, wmax, nx, pmap, NULL);
}

static void
setup_cells(struct test_setup *s, int cdim, int nv, double wmax, const int *nx)
{
  setup_cells_map(s, cdim, nv, wmax, nx, NULL);
}

// The physical center and width of velocity cell vel_idx and its Jacobian.
static void
vel_cell(const struct test_setup *s, int vel_idx, double *w_cell, double *dw, double *jacob)
{
  long vloc = gkyl_range_idx(&s->vlocal, &vel_idx);
  const double *vmap = gkyl_array_cfetch(s->vel_map->vmap, vloc);
  *w_cell = sqrt(0.5) * vmap[0];
  *dw = sqrt(6.0) * vmap[1];
  *jacob = ((const double *)gkyl_array_cfetch(s->vel_map->jacob_vel, vloc))[0];
}

static void
setup(struct test_setup *s, int cdim, int nv, double wmax)
{
  const int nx[3] = {4, 3, 3};
  setup_cells(s, cdim, nv, wmax, nx);
}

static void
teardown(struct test_setup *s)
{
  gkyl_dg_pkpm_remap_flux_surf_release(s->up);
  gkyl_dg_node_geom_release(s->node_geom);
  if (s->dg_geom) {
    gkyl_dg_geom_release(s->dg_geom);
  }
  gkyl_vlasov_position_map_release(s->pos_map);
  gkyl_vlasov_velocity_map_release(s->vel_map);
  gkyl_array_release(s->bvar);
  gkyl_array_release(s->bvar_edge);
  gkyl_array_release(s->fluid);
  gkyl_array_release(s->u);
  gkyl_array_release(s->xi);
  gkyl_array_release(s->theta);
  gkyl_array_release(s->f);
  gkyl_array_release(s->flux);
  gkyl_array_release(s->fluid_flux);
  gkyl_array_release(s->rate_f);
  gkyl_array_release(s->rate_fluid);
  gkyl_array_release(s->cfl_f);
  gkyl_array_release(s->cfl_fluid);
  gkyl_array_release(s->blend);
}

// Set the frame of one configuration cell to constants.
static void
set_frame(
  struct test_setup *s, long loc, double rho, const double *u, double xi, const double *b,
  double theta
)
{
  double c0 = sqrt(pow(2.0, s->cdim));
  double *fl = gkyl_array_fetch(s->fluid, loc), *ul = gkyl_array_fetch(s->u, loc);
  double *xl = gkyl_array_fetch(s->xi, loc), *bl = gkyl_array_fetch(s->bvar, loc);
  double *tl = gkyl_array_fetch(s->theta, loc);
  for (int k = 0; k < 5 * s->nc; ++k) {
    fl[k] = 0.0;
  }
  for (int k = 0; k < 3 * s->nc; ++k) {
    ul[k] = xl[k] = bl[k] = 0.0;
  }
  for (int k = 0; k < s->nc; ++k) {
    tl[k] = 0.0;
  }
  fl[0] = rho * c0;
  xl[0] = xi * c0;
  tl[0] = theta * c0;
  for (int k = 0; k < 3; ++k) {
    ul[k * s->nc] = u[k] * c0;
    bl[k * s->nc] = b[k] * c0;
  }
}

static void
set_uniform_frame(
  struct test_setup *s, double rho, const double *u, double xi, const double *b, double theta
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    set_frame(s, gkyl_range_idx(&s->clocal_ext, iter.idx), rho, u, xi, b, theta);
  }
}

static void
randomize_f(struct test_setup *s)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(s->f, gkyl_range_idx(&s->plocal_ext, iter.idx));
    for (int k = 0; k < 8 * s->np; ++k) {
      f[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
  }
}

static void
advance(struct test_setup *s)
{
  gkyl_dg_pkpm_remap_flux_surf_advance(
    s->up, &s->clocal, &s->clocal_ext, &s->plocal, &s->plocal_ext, s->bvar, s->bvar_edge, s->fluid,
    s->u, s->xi, s->theta, s->f, s->flux, s->fluid_flux, s->rate_f, s->rate_fluid, s->cfl_f,
    s->cfl_fluid, s->blend
  );
}

// The orthonormal Legendre coefficients of a stored 1x flux of one block.
static void
stored_to_legendre_1x(const double *stored, double *coef)
{
  double gamma[3];
  for (int m = 0; m < 3; ++m) {
    double proj[24] = {0.0}, flux[24] = {0.0}, wpsi[1] = {1.0};
    const double rot[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    proj[m * 8] = 1.0;
    pkpm_remap_flux_store_x_1x1v_ser_p1(wpsi, rot, proj, flux);
    gamma[m] = flux[m];
  }
  for (int m = 0; m < 3; ++m) {
    coef[m] = stored[m] / gamma[m];
  }
}

// 1. Identity frames with b along the normal and |u_n| > w_max xi, so that no kink falls in the
// grid and the HLL flux is the flux function of the upwind side: both sides of a face receive the
// same flux, with no blending. In 1x that flux is checked against the projection of
//   (u_n + xi w) [F, G, M0_perp, N_perp] + xi [M0_n, N_n, 0, 0]
// of the upwind cell's trace on the Legendre modes of each velocity cell.
static void
test_identity_vs_label(int cdim, int dir)
{
  struct test_setup s;
  setup(&s, cdim, 8, 6.0);
  double u[3] = {0.0, 0.0, 0.0}, b[3] = {0.0, 0.0, 0.0}, xi = 1.0;
  u[dir] = 8.0;
  b[dir] = 1.0;
  set_uniform_frame(&s, 1.3, u, xi, b, 1.0);
  randomize_f(&s);
  advance(&s);

  // 4-point Gauss-Legendre rule (the flux is cubic in w) and the orthonormal Legendre modes
  static const double gn[4] = {
    -0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526
  };
  static const double gw[4] = {
    0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538
  };

  double max_err = 0.0, max_val = 0.0, max_blend = 0.0, max_ref_err = 0.0;
  int nflux = 8 * s.nk;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.plocal);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.plocal, iter.idx);
    const double *fr = gkyl_array_cfetch(s.flux, loc);
    for (int m = 0; m < nflux; ++m) {
      double lower = fr[2 * dir * nflux + m], upper = fr[(2 * dir + 1) * nflux + m];
      max_err = fmax(max_err, fabs(lower - upper));
      max_val = fmax(max_val, fabs(lower));
    }
    long cloc = gkyl_range_idx(&s.clocal, iter.idx);
    max_blend = fmax(max_blend, ((const double *)gkyl_array_cfetch(s.blend, cloc))[dir]);

    if (cdim == 1) {
      // upwind cell of the lower face of this cell, and its trace on that face
      int up_idx[2] = {iter.idx[0] - 1, iter.idx[1]};
      const double *fu = gkyl_array_cfetch(s.f, gkyl_range_idx(&s.plocal_ext, up_idx));
      double xc[2], dw = s.pgrid.dx[1], ref[8][3] = {{0.0}};
      gkyl_rect_grid_cell_center(&s.pgrid, iter.idx, xc);
      for (int q = 0; q < 4; ++q) {
        double z[2] = {1.0, gn[q]}, X[8], J[8];
        for (int c = 0; c < 8; ++c) {
          X[c] = s.pbasis.eval_expand(z, &fu[c * s.np]);
        }
        double V = u[0] + xi * (xc[1] + 0.5 * dw * gn[q]);
        for (int c = 0; c < 8; ++c) {
          J[c] = V * X[c];
        }
        J[0] += xi * X[2];
        J[1] += xi * X[5];
        double leg[3] = {sqrt(0.5), sqrt(1.5) * gn[q], sqrt(0.625) * (3.0 * gn[q] * gn[q] - 1.0)};
        for (int c = 0; c < 8; ++c) {
          for (int m = 0; m < 3; ++m) {
            ref[c][m] += gw[q] * J[c] * leg[m];
          }
        }
      }
      for (int c = 0; c < 8; ++c) {
        double coef[3];
        stored_to_legendre_1x(&fr[c * s.nk], coef);
        for (int m = 0; m < 3; ++m) {
          max_ref_err = fmax(max_ref_err, fabs(coef[m] - ref[c][m]));
        }
      }
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_err < 1e-13 * max_val);
  TEST_MSG("cdim %d dir %d: max difference of the two sides %g of %g", cdim, dir, max_err, max_val);
  TEST_CHECK(max_blend == 0.0);
  TEST_MSG("blend %g", max_blend);
  if (cdim == 1) {
    TEST_CHECK(max_ref_err < 1e-13 * max_val);
    TEST_MSG("max difference from the upwind flux function %g of %g", max_ref_err, max_val);
  }

  teardown(&s);
}

void
test_identity_1x(void)
{
  test_identity_vs_label(1, 0);
}
void
test_identity_2x(void)
{
  test_identity_vs_label(2, 0);
  test_identity_vs_label(2, 1);
}
void
test_identity_3x(void)
{
  test_identity_vs_label(3, 0);
  test_identity_vs_label(3, 1);
  test_identity_vs_label(3, 2);
}

// ---- Helpers: the blocks of one phase cell from a function of w alone.
typedef void (*wfunc_t)(double w, void *ctx, double *blocks);

static void
project_cell(const struct test_setup *s, const int *idx, wfunc_t fn, void *ctx, double *f)
{
  static const double gn[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  static const double gw[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556};
  int cdim = s->cdim, np = s->np;
  double xc[4], basis[64];
  gkyl_rect_grid_cell_center(&s->pgrid, idx, xc);
  double dw = s->pgrid.dx[cdim];
  for (int k = 0; k < 8 * np; ++k) {
    f[k] = 0.0;
  }
  int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    double z[4];
    for (int d = 0; d < cdim; ++d) {
      z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
    }
    for (int j = 0; j < 3; ++j) {
      z[cdim] = gn[j];
      double blocks[8];
      fn(xc[cdim] + 0.5 * dw * gn[j], ctx, blocks);
      s->pbasis.eval(z, basis);
      for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < np; ++k) {
          f[c * np + k] += gw[j] * blocks[c] * basis[k];
        }
      }
    }
  }
}

struct phys_frame {
  double rho, un, xi;
};

// A compactly supported physical distribution in the frame (rho, un, xi): F = (xi/rho) g(un + xi w),
// and G with the scaling that keeps it the same physical distribution of the second moment.
static void
same_physical(double w, void *ctx, double *blocks)
{
  const struct phys_frame *fr = ctx;
  double v = fr->un + fr->xi * w, g = fabs(v) < 4.0 ? 16.0 - v * v : 0.0;
  for (int c = 0; c < 8; ++c) {
    blocks[c] = 0.0;
  }
  blocks[0] = fr->xi / fr->rho * g;
  blocks[1] = fr->xi / fr->rho * g / (fr->xi * fr->xi);
}

// 2. Every cell holds the same physical distribution in its own frame: the flux each cell receives
// through its two faces of direction dir agrees, so the face divergence vanishes.
static void
test_steady_state(int cdim, int dir, const struct phys_frame *frames)
{
  struct test_setup s;
  setup(&s, cdim, 24, 12.0);
  double b[3] = {0.0, 0.0, 0.0};
  b[dir] = 1.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct phys_frame *fr = &frames[(iter.idx[dir] + 16) % 2];
    double u[3] = {0.0, 0.0, 0.0};
    u[dir] = fr->un;
    set_frame(&s, gkyl_range_idx(&s.clocal_ext, iter.idx), fr->rho, u, fr->xi, b, 1.0);
  }
  gkyl_range_iter_init(&iter, &s.plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    struct phys_frame fr = frames[(iter.idx[dir] + 16) % 2];
    project_cell(
      &s, iter.idx, same_physical, &fr,
      gkyl_array_fetch(s.f, gkyl_range_idx(&s.plocal_ext, iter.idx))
    );
  }
  advance(&s);

  int nflux = 8 * s.nk;
  double max_err = 0.0, max_val = 0.0, max_blend = 0.0;
  int idx_up[GKYL_MAX_DIM];
  gkyl_range_iter_init(&iter, &s.plocal);
  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(s.pdim, iter.idx, idx_up);
    idx_up[dir] += 1;
    const double *lo = gkyl_array_cfetch(s.flux, gkyl_range_idx(&s.plocal_ext, iter.idx));
    const double *up = gkyl_array_cfetch(s.flux, gkyl_range_idx(&s.plocal_ext, idx_up));
    for (int m = 0; m < nflux; ++m) {
      double recv_lo = lo[(2 * dir + 1) * nflux + m], recv_up = up[2 * dir * nflux + m];
      max_err = fmax(max_err, fabs(recv_lo - recv_up));
      max_val = fmax(max_val, fabs(recv_lo));
    }
    max_blend = fmax(
      max_blend,
      ((const double *)gkyl_array_cfetch(s.blend, gkyl_range_idx(&s.clocal_ext, iter.idx)))[dir]
    );
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_err < 2e-13 * max_val);
  TEST_MSG("cdim %d dir %d: %g of %g", cdim, dir, max_err, max_val);
  TEST_CHECK(max_blend == 0.0);
  TEST_MSG("blend %g", max_blend);
  teardown(&s);
}

static void
test_steady_state_all(const struct phys_frame *frames)
{
  test_steady_state(1, 0, frames);
  for (int d = 0; d < 2; ++d) {
    test_steady_state(2, d, frames);
  }
  for (int d = 0; d < 3; ++d) {
    test_steady_state(3, d, frames);
  }
}

void
test_steady_dilation(void)
{
  // xi = 1 and 2: the xi = 2 cell edges inside the xi = 1 grid coincide with xi = 1 edges in v
  struct phys_frame frames[2] = {{1.0, 0.0, 1.0}, {3.0, 0.0, 2.0}};
  test_steady_state_all(frames);
}

void
test_steady_shift(void)
{
  // a jump of u by two velocity cells: both sides' labels shift by one cell at the face
  struct phys_frame frames[2] = {{1.0, 0.0, 1.0}, {2.0, 2.0, 1.0}};
  test_steady_state_all(frames);
}

// 3. With no flux outside either grid, each side's kinetic flux has the moments of the fluid flux
// when mapped with that side's own frame. With vmap the velocity cells are of unequal width: the
// blocks and the flux are stored with the velocity Jacobian of their cell, and the moments are
// those of the flux over that Jacobian in the physical velocity.
static void
test_moments_on(evalf_t vmap)
{
  struct test_setup s;
  const int nx[3] = {4, 3, 3};
  setup_cells_maps(&s, 1, 24, 12.0, nx, NULL, vmap);
  TEST_CHECK(s.vel_map->is_identity == (vmap == NULL));
  const double rho[2] = {1.0, 3.0}, xi[2] = {1.0, 1.7};
  const double us[2][3] = {{0.2, 0.4, -0.3}, {1.3, -0.5, 0.6}};
  double b[3] = {1.0, 0.0, 0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    int par = (iter.idx[0] + 16) % 2;
    set_frame(&s, gkyl_range_idx(&s.clocal_ext, iter.idx), rho[par], us[par], xi[par], b, 1.0);
  }
  srand(99);
  double w_cell, dw, jacob;
  gkyl_range_iter_init(&iter, &s.plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(s.f, gkyl_range_idx(&s.plocal_ext, iter.idx));
    vel_cell(&s, iter.idx[1], &w_cell, &dw, &jacob);
    for (int k = 0; k < 8 * s.np; ++k) {
      f[k] = fabs(w_cell) < 3.0 ? 2.0 * rand() / RAND_MAX - 1.0 : 0.0;
    }
    // the first-harmonic blocks are perpendicular to b = e_x
    for (int k = 0; k < s.np; ++k) {
      f[2 * s.np + k] = 0.0;
      f[5 * s.np + k] = 0.0;
    }
  }
  advance(&s);

  static const double gn[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  static const double gw[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556};
  double leg[3][3];
  for (int j = 0; j < 3; ++j) {
    leg[j][0] = 0.7071067811865475;
    leg[j][1] = 1.224744871391589 * gn[j];
    leg[j][2] = 0.7905694150420949 * (3.0 * gn[j] * gn[j] - 1.0);
  }
  double max_err = 0.0, max_val = 0.0;
  for (int ix = s.clocal.lower[0]; ix <= s.clocal.upper[0]; ++ix) {
    // the face between ix - 1 and ix: sides 0 and 1
    long cloc = gkyl_range_idx(&s.clocal_ext, &ix);
    int par[2] = {(ix - 1 + 16) % 2, (ix + 16) % 2};
    const double *fluid_flux = gkyl_array_cfetch(s.fluid_flux, cloc);
    TEST_CHECK(((const double *)gkyl_array_cfetch(s.blend, cloc))[0] == 0.0);
    for (int side = 0; side < 2; ++side) {
      double mom[7] = {0.0};
      for (int k = s.plocal.lower[1]; k <= s.plocal.upper[1]; ++k) {
        int pidx[2] = {ix, k};
        vel_cell(&s, k, &w_cell, &dw, &jacob);
        const double *flux = gkyl_array_cfetch(s.flux, gkyl_range_idx(&s.plocal_ext, pidx));
        double cc[8][3];
        for (int c = 0; c < 8; ++c) {
          stored_to_legendre_1x(&flux[side * 8 * s.nk + c * s.nk], cc[c]);
        }
        for (int j = 0; j < 3; ++j) {
          double wq = w_cell + 0.5 * dw * gn[j], wgt = 0.5 * dw * gw[j] / jacob, val[8];
          for (int c = 0; c < 8; ++c) {
            val[c] = cc[c][0] * leg[j][0] + cc[c][1] * leg[j][1] + cc[c][2] * leg[j][2];
          }
          mom[0] += wgt * val[0];
          mom[1] += wgt * wq * val[0];
          mom[2] += wgt * wq * wq * val[0];
          mom[3] += wgt * val[1];
          for (int a = 0; a < 3; ++a) {
            mom[4 + a] += wgt * val[2 + a];
          }
        }
      }
      double side_flux[5];
      pkpm_harm_fluid_moment_map(mom, rho[par[side]], us[par[side]], xi[par[side]], b, side_flux);
      for (int m = 0; m < 5; ++m) {
        max_err = fmax(max_err, fabs(side_flux[m] - fluid_flux[m]));
        max_val = fmax(max_val, fabs(fluid_flux[m]));
      }
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_err < 1e-12 * max_val);
  TEST_MSG("moments: %g of %g", max_err, max_val);
  teardown(&s);
}

void
test_moments(void)
{
  test_moments_on(NULL);
}

void
test_moments_vmap(void)
{
  test_moments_on(eval_stretched_vmap);
}

// 4. A reflecting wall (mirror ghost: u_n reversed, f(x, w) -> f(-x, -w)) has no normal mass flux.
void
test_reflecting_wall(void)
{
  struct test_setup s;
  setup(&s, 1, 16, 6.0);
  double b[3] = {1.0, 0.0, 0.0}, u_skin[3] = {0.7, 0.2, -0.1}, u_ghost[3] = {-0.7, 0.2, -0.1};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    int is_ghost = iter.idx[0] < s.clocal.lower[0];
    set_frame(
      &s, gkyl_range_idx(&s.clocal_ext, iter.idx), 1.7, is_ghost ? u_ghost : u_skin, 1.2, b, 1.0
    );
  }
  srand(7);
  randomize_f(&s);
  gkyl_range_iter_init(&iter, &s.plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(s.f, gkyl_range_idx(&s.plocal_ext, iter.idx));
    for (int k = 2 * s.np; k < 8 * s.np; ++k) {
      f[k] = 0.0; // the coupling blocks mirror with their own signs; F and G suffice here
    }
  }
  // phase modes of the 1x1v hybrid basis: [1, x, w, x w, w^2, x w^2]
  static const double mirror[6] = {1.0, -1.0, -1.0, 1.0, 1.0, -1.0};
  for (int k = s.plocal.lower[1]; k <= s.plocal.upper[1]; ++k) {
    int skin[2] = {s.clocal.lower[0], k}, ghost[2] = {s.clocal.lower[0] - 1, s.nv + 1 - k};
    const double *fs = gkyl_array_cfetch(s.f, gkyl_range_idx(&s.plocal_ext, skin));
    double *fg = gkyl_array_fetch(s.f, gkyl_range_idx(&s.plocal_ext, ghost));
    for (int c = 0; c < 8; ++c) {
      for (int m = 0; m < s.np; ++m) {
        fg[c * s.np + m] = c < 2 ? mirror[m] * fs[c * s.np + m] : 0.0;
      }
    }
  }
  gkyl_array_clear(s.cfl_f, 0.0);
  advance(&s);
  const double *ff = gkyl_array_cfetch(s.fluid_flux, gkyl_range_idx(&s.clocal_ext, s.clocal.lower));
  TEST_CHECK(fabs(ff[0]) < 1e-13);
  TEST_MSG("wall mass flux %g", ff[0]);
  teardown(&s);
}

// 5. Disjoint velocity grids (the initial state of Noh): the flux is two non-overlapping beams.
void
test_disjoint_beams(void)
{
  struct test_setup s;
  setup(&s, 1, 8, 6.0);
  double b[3] = {1.0, 0.0, 0.0}, u_l[3] = {1000.0, 0.0, 0.0}, u_r[3] = {-1000.0, 0.0, 0.0};
  int ix = s.clocal.lower[0] + 1, il = ix - 1;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    set_frame(
      &s, gkyl_range_idx(&s.clocal_ext, iter.idx), 1.0, iter.idx[0] < ix ? u_l : u_r, 1.0, b, 1.0
    );
  }
  srand(21);
  randomize_f(&s);
  gkyl_range_iter_init(&iter, &s.plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(s.f, gkyl_range_idx(&s.plocal_ext, iter.idx));
    for (int k = 2 * s.np; k < 8 * s.np; ++k) {
      f[k] = 0.0; // the coupling blocks do not stream along b
    }
  }
  advance(&s);
  double blend =
    ((const double *)gkyl_array_cfetch(s.blend, gkyl_range_idx(&s.clocal_ext, &ix)))[0];
  TEST_CHECK(blend > 0.0 && blend < 1.0);

  static const double gn[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  static const double gw[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556};
  double dw = s.pgrid.dx[1], max_err = 0.0, max_val = 0.0, xc[2];
  for (int k = s.plocal.lower[1]; k <= s.plocal.upper[1]; ++k) {
    int pl[2] = {il, k}, pr[2] = {ix, k};
    gkyl_rect_grid_cell_center(&s.pgrid, pr, xc);
    const double *f_l = gkyl_array_cfetch(s.f, gkyl_range_idx(&s.plocal_ext, pl));
    const double *f_r = gkyl_array_cfetch(s.f, gkyl_range_idx(&s.plocal_ext, pr));
    const double *flux = gkyl_array_cfetch(s.flux, gkyl_range_idx(&s.plocal_ext, pr));
    for (int c = 0; c < 2; ++c) {
      double coef_stored[2][3];
      for (int side = 0; side < 2; ++side) {
        double cc[3];
        stored_to_legendre_1x(&flux[side * 8 * s.nk + c * s.nk], cc);
        for (int m = 0; m < 3; ++m) {
          coef_stored[side][m] = cc[m];
        }
      }
      for (int m = 0; m < 3; ++m) {
        double remap[2] = {0.0, 0.0}, label = 0.0;
        for (int j = 0; j < 3; ++j) {
          double eta = gn[j], wq = xc[1] + 0.5 * dw * eta;
          double legv[3] = {
            0.7071067811865475, 1.224744871391589 * eta,
            0.7905694150420949 * (3.0 * eta * eta - 1.0)
          };
          // the trace of the block at the face: f = sum_k f_k b_k, x = +1 (left), -1 (right)
          double xl =
            (0.7071067811865475 * f_l[c * s.np + 0] + 1.224744871391589 * f_l[c * s.np + 1]) *
              legv[0] +
            (0.7071067811865475 * f_l[c * s.np + 2] + 1.224744871391589 * f_l[c * s.np + 3]) *
              legv[1] +
            (0.7071067811865475 * f_l[c * s.np + 4] + 1.224744871391589 * f_l[c * s.np + 5]) *
              legv[2];
          double xr =
            (0.7071067811865475 * f_r[c * s.np + 0] - 1.224744871391589 * f_r[c * s.np + 1]) *
              legv[0] +
            (0.7071067811865475 * f_r[c * s.np + 2] - 1.224744871391589 * f_r[c * s.np + 3]) *
              legv[1] +
            (0.7071067811865475 * f_r[c * s.np + 4] - 1.224744871391589 * f_r[c * s.np + 5]) *
              legv[2];
          // face frame: wbar = w + 1000 for the left grid, w - 1000 for the right
          remap[0] += gw[j] * legv[m] * (wq + 1000.0) * xl;
          remap[1] += gw[j] * legv[m] * (wq - 1000.0) * xr;
          label += gw[j] * legv[m] * wq * (wq > 0.0 ? xl : xr);
        }
        for (int side = 0; side < 2; ++side) {
          double expected = (1.0 - blend) * remap[side] + blend * label;
          max_err = fmax(max_err, fabs(coef_stored[side][m] - expected));
          max_val = fmax(max_val, fabs(expected));
        }
      }
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_err < 1e-12 * max_val);
  TEST_MSG("beams: %g of %g, blend %g", max_err, max_val, blend);
  teardown(&s);
}

// 6. A 1x problem run along each axis of a 3x grid reproduces 1x.
struct along_ctx {
  int dir; // the axis the problem varies along
};

static void
eval_frame_em(double t, const double *xn, double *fout, void *ctx)
{
  const struct along_ctx *ac = ctx;
  double x = xn[ac->dir];
  fout[0] = 1.0 + 0.6 * sin(M_PI * x); // rho
  for (int k = 0; k < 3; ++k) {
    fout[1 + k] = 0.0;
  }
  fout[1 + ac->dir] = 0.8 * cos(M_PI * x); // u_n
  fout[4] = 0.0;
}

static void
eval_frame_xi(double t, const double *xn, double *fout, void *ctx)
{
  const struct along_ctx *ac = ctx;
  fout[0] = 1.0 + 0.4 * cos(M_PI * xn[ac->dir]);
  fout[1] = fout[2] = 0.0;
}

static void
eval_f_along(double t, const double *xn, double *fout, void *ctx)
{
  const int *dirs = ctx; // [the axis the problem varies along, the velocity direction]
  double x = xn[dirs[0]], w = xn[dirs[1]];
  fout[0] = exp(-0.5 * w * w) * (1.0 + 0.3 * sin(M_PI * x));
  fout[1] = 0.5 * exp(-0.5 * w * w);
  for (int k = 2; k < 8; ++k) {
    fout[k] = 0.0;
  }
}

struct along_ctx_f {
  int dir;
  int vdir;
};

static void
fill_along(struct test_setup *s, int dir)
{
  struct along_ctx ac = {.dir = dir};
  struct along_ctx_f af = {.dir = dir, .vdir = s->cdim};
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(&s->cgrid, &s->cbasis, 3, 5, eval_frame_em, &ac);
  gkyl_proj_on_basis_advance(proj, 0.0, &s->clocal_ext, s->fluid);
  gkyl_proj_on_basis_release(proj);
  proj = gkyl_proj_on_basis_new(&s->cgrid, &s->cbasis, 3, 3, eval_frame_xi, &ac);
  gkyl_proj_on_basis_advance(proj, 0.0, &s->clocal_ext, s->xi);
  gkyl_proj_on_basis_release(proj);
  gkyl_array_clear(s->u, 0.0);
  gkyl_array_clear(s->bvar, 0.0);
  gkyl_array_clear(s->theta, 0.0);
  double c0 = sqrt(pow(2.0, s->cdim));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->clocal_ext, iter.idx);
    double *u = gkyl_array_fetch(s->u, loc), *b = gkyl_array_fetch(s->bvar, loc);
    double *th = gkyl_array_fetch(s->theta, loc);
    const double *fl = gkyl_array_cfetch(s->fluid, loc);
    for (int m = 0; m < s->nc; ++m) {
      u[dir * s->nc + m] = fl[(1 + dir) * s->nc + m]; // the normal flow, as projected above
    }
    b[dir * s->nc] = c0;
    th[0] = c0;
  }
  proj = gkyl_proj_on_basis_new(&s->pgrid, &s->pbasis, 3, 8, eval_f_along, &af);
  gkyl_proj_on_basis_advance(proj, 0.0, &s->plocal_ext, s->f);
  gkyl_proj_on_basis_release(proj);
}

static void
test_axis(int dir)
{
  const int nx1[1] = {4}, nx3[3][3] = {{4, 1, 1}, {1, 4, 1}, {1, 1, 4}};
  struct test_setup s1, s3;
  setup_cells(&s1, 1, 8, 6.0, nx1);
  setup_cells(&s3, 3, 8, 6.0, nx3[dir]);
  fill_along(&s1, 0);
  fill_along(&s3, dir);
  advance(&s1);
  advance(&s3);
  static const int surf_map[3] = {0, 3, 7}; // the 3x surface modes (a = 0, m)
  int nf1 = 8 * s1.nk, nf3 = 8 * s3.nk, trans[3] = {1, 1, 1};
  double max_err = 0.0, max_val = 0.0;
  for (int ix = s1.clocal.lower[0]; ix <= s1.clocal.upper[0] + 1; ++ix) {
    trans[dir] = ix;
    long c1 = gkyl_range_idx(&s1.clocal_ext, &ix), c3 = gkyl_range_idx(&s3.clocal_ext, trans);
    const double *b1 = gkyl_array_cfetch(s1.blend, c1), *b3 = gkyl_array_cfetch(s3.blend, c3);
    TEST_CHECK(gkyl_compare_double(b1[0], b3[dir], 1e-13));
    TEST_MSG("blend %g vs %g", b1[0], b3[dir]);
    const double *ff1 = gkyl_array_cfetch(s1.fluid_flux, c1);
    const double *ff3 = &((const double *)gkyl_array_cfetch(s3.fluid_flux, c3))[dir * 5 * s3.na];
    for (int m = 0; m < 5; ++m) {
      // the normal momentum is component x in 1x and component dir along that axis in 3x
      int m3 = m == 1 ? 1 + dir : (m == 1 + dir ? 1 : m);
      max_err = fmax(max_err, fabs(2.0 * ff1[m] - ff3[m3 * s3.na]));
      max_val = fmax(max_val, fabs(ff1[m]));
      for (int a = 1; a < s3.na; ++a) {
        max_err = fmax(max_err, fabs(ff3[m3 * s3.na + a]));
      }
    }
    for (int k = s1.plocal.lower[1]; k <= s1.plocal.upper[1]; ++k) {
      int p1[2] = {ix, k}, p3[4] = {1, 1, 1, k};
      p3[dir] = ix;
      const double *f1 = gkyl_array_cfetch(s1.flux, gkyl_range_idx(&s1.plocal_ext, p1));
      const double *f3 = gkyl_array_cfetch(s3.flux, gkyl_range_idx(&s3.plocal_ext, p3));
      for (int side = 0; side < 2; ++side) {
        for (int c = 0; c < 8; ++c) {
          for (int m = 0; m < 3; ++m) {
            double v1 = f1[side * nf1 + c * s1.nk + m];
            double v3 = f3[(2 * dir + side) * nf3 + c * s3.nk + surf_map[m]];
            max_err = fmax(max_err, fabs(4.0 * v1 - v3));
            max_val = fmax(max_val, fabs(v1));
          }
        }
      }
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_err < 1e-12 * max_val);
  TEST_MSG("dir %d: %g of %g", dir, max_err, max_val);
  teardown(&s1);
  teardown(&s3);
}

void
test_axis_all(void)
{
  test_axis(0);
  test_axis(1);
  test_axis(2);
}

static void
eval_maxwellian_fg(double t, const double *xn, double *fout, void *ctx)
{
  int vdir = *(int *)ctx;
  double w = xn[vdir];
  for (int c = 0; c < 8; ++c) {
    fout[c] = 0.0;
  }
  fout[0] = fout[1] = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);
}

// 7. A gas at rest with uniform pressure and a density that is linear across the cells (1x): the
// thermal speed at the Gauss-Legendre nodes is sqrt(p/rho), and the face value from 1/xi^2 along
// the node line is sqrt(p/rho_face) on both sides of every face. So no mass or energy crosses a
// face and the momentum flux, the pressure, is the same on every face.
void
test_uniform_pressure(void)
{
  struct test_setup s;
  setup(&s, 1, 16, 8.0);
  const double pres = 0.7, rho_mid = 1.0, rho_slope = 0.45, node = 1.0 / sqrt(3.0);
  double u[3] = {0.0, 0.0, 0.0}, b[3] = {1.0, 0.0, 0.0}, xc[1];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.clocal_ext, iter.idx);
    gkyl_rect_grid_cell_center(&s.cgrid, iter.idx, xc);
    double rho_cell = rho_mid + rho_slope * xc[0], rho_half = 0.5 * rho_slope * s.cgrid.dx[0];
    set_frame(&s, loc, rho_cell, u, 1.0, b, 1.0);
    double *fl = gkyl_array_fetch(s.fluid, loc), *xl = gkyl_array_fetch(s.xi, loc);
    // modes [1/sqrt(2), sqrt(3/2) x]: a function with node values (lo, up) at x = -+1/sqrt(3)
    // has the coefficients ((up + lo)/sqrt(2), (up - lo)/sqrt(2))
    fl[1] = rho_half * sqrt(2.0 / 3.0);
    fl[4 * s.nc] = 1.5 * pres * sqrt(2.0);
    double xi_lo = sqrt(pres / (rho_cell - node * rho_half));
    double xi_up = sqrt(pres / (rho_cell + node * rho_half));
    xl[0] = (xi_up + xi_lo) / sqrt(2.0);
    xl[1] = (xi_up - xi_lo) / sqrt(2.0);
    xl[s.nc] = (xi_up * xi_up + xi_lo * xi_lo) / sqrt(2.0);
    xl[s.nc + 1] = (xi_up * xi_up - xi_lo * xi_lo) / sqrt(2.0);
    xl[2 * s.nc] = pres * sqrt(2.0);
  }
  int vdir = s.cdim;
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(&s.pgrid, &s.pbasis, 4, 8, eval_maxwellian_fg, &vdir);
  gkyl_proj_on_basis_advance(proj, 0.0, &s.plocal_ext, s.f);
  gkyl_proj_on_basis_release(proj);
  advance(&s);

  double mom_ref = 0.0, max_mass = 0.0, max_energy = 0.0, max_dev = 0.0;
  int idx[1];
  for (idx[0] = s.clocal.lower[0]; idx[0] <= s.clocal.upper[0] + 1; ++idx[0]) {
    const double *ff = gkyl_array_cfetch(s.fluid_flux, gkyl_range_idx(&s.clocal_ext, idx));
    if (idx[0] == s.clocal.lower[0]) {
      mom_ref = ff[1 * s.na];
    }
    max_mass = fmax(max_mass, fabs(ff[0]));
    max_energy = fmax(max_energy, fabs(ff[4 * s.na]));
    max_dev = fmax(max_dev, fabs(ff[1 * s.na] - mom_ref));
  }
  // the momentum flux is the pressure (the second moment of the projected Maxwellian is 1 to 1e-5)
  TEST_CHECK(fabs(mom_ref / pres - 1.0) < 1e-4);
  TEST_CHECK(max_dev < 1e-13 * fabs(mom_ref));
  TEST_CHECK(max_mass < 1e-13 * fabs(mom_ref));
  TEST_CHECK(max_energy < 1e-13 * fabs(mom_ref));
  TEST_MSG(
    "momentum flux %.15g (p = %g), deviation %g, mass flux %g, energy flux %g", mom_ref, pres,
    max_dev, max_mass, max_energy
  );
  teardown(&s);
}

// The time-step rates of configuration cell ix of a 1x setup: the kinetic rate of each of its
// velocity cells and the fluid rate.
static void
get_rates_1x(const struct test_setup *s, int ix, double *rate_kin, double *rate_fluid)
{
  for (int k = 0; k < s->nv; ++k) {
    int pidx[2] = {ix, s->plocal.lower[1] + k};
    rate_kin[k] =
      ((const double *)gkyl_array_cfetch(s->cfl_f, gkyl_range_idx(&s->plocal_ext, pidx)))[0];
  }
  rate_fluid[0] =
    ((const double *)gkyl_array_cfetch(s->cfl_fluid, gkyl_range_idx(&s->clocal_ext, &ix)))[0];
}

// Frame of a cell: density, flow and thermal speed.
struct rate_frame {
  double rho, u[3], xi;
};

// Rates of the cells of a 1x line whose frame is uniform (frame 0), or jumps from frame 0 to
// frame 1 at the upper face of cell num_lo.
static void
rates_of_line(
  int num_cells, int num_lo, const struct rate_frame *frames, double *rate_kin, double *rate_fluid
)
{
  struct test_setup s;
  const int nx[3] = {num_cells, 1, 1};
  setup_cells(&s, 1, 8, 6.0, nx);
  const double b[3] = {1.0, 0.0, 0.0};
  for (int ix = 0; ix <= num_cells + 1; ++ix) {
    const struct rate_frame *fr = ix <= num_lo ? &frames[0] : &frames[1];
    set_frame(&s, gkyl_range_idx(&s.clocal_ext, &ix), fr->rho, fr->u, fr->xi, b, 1.0);
  }
  advance(&s);
  for (int ix = 1; ix <= num_cells; ++ix) {
    get_rates_1x(&s, ix, &rate_kin[(ix - 1) * s.nv], &rate_fluid[ix - 1]);
  }
  teardown(&s);
}

// A cell takes, in each direction, the larger of the rates of its two faces: with a jump of the
// frame at one face of a line, the two cells of that face see its rate, and every other cell the
// rate of its own uniform frame.
static void
test_rate_larger_face(void)
{
  enum { NUM_CELLS = 6, NUM_LO = 3, NV = 8 };
  struct rate_frame frames[2] = {
    {.rho = 1.0, .u = {0.4, 0.0, 0.0}, .xi = 1.0},
    {.rho = 0.5, .u = {-2.6, 0.0, 0.0}, .xi = 0.7},
  };
  struct rate_frame frames_lo[2] = {frames[0], frames[0]}, frames_up[2] = {frames[1], frames[1]};
  double kin_lo[NUM_CELLS * NV], fluid_lo[NUM_CELLS], kin_up[NUM_CELLS * NV], fluid_up[NUM_CELLS];
  double kin[NUM_CELLS * NV], fluid[NUM_CELLS];
  rates_of_line(NUM_CELLS, NUM_CELLS + 1, frames_lo, kin_lo, fluid_lo);
  rates_of_line(NUM_CELLS, NUM_CELLS + 1, frames_up, kin_up, fluid_up);
  rates_of_line(NUM_CELLS, NUM_LO, frames, kin, fluid);

  bool jump_is_faster = false;
  for (int ix = 1; ix <= NUM_CELLS; ++ix) {
    // Cells away from the jump: the rate of the uniform frame on their side.
    if (ix != NUM_LO && ix != NUM_LO + 1) {
      const double *kin_ref = ix < NUM_LO ? kin_lo : kin_up;
      const double *fluid_ref = ix < NUM_LO ? fluid_lo : fluid_up;
      for (int k = 0; k < NV; ++k) {
        TEST_CHECK(kin[(ix - 1) * NV + k] == kin_ref[k]);
        TEST_MSG(
          "cell %d, velocity cell %d: %g against %g", ix, k, kin[(ix - 1) * NV + k], kin_ref[k]
        );
      }
      TEST_CHECK(fluid[ix - 1] == fluid_ref[0]);
    }
  }
  // The two cells of the jump: max(uniform lower, jump) and max(jump, uniform upper), so the
  // larger of each with the other side's uniform rate is the same number.
  for (int k = 0; k < NV; ++k) {
    double below = kin[(NUM_LO - 1) * NV + k], above = kin[NUM_LO * NV + k];
    TEST_CHECK(below >= kin_lo[k] && above >= kin_up[k]);
    TEST_CHECK(fmax(below, kin_up[k]) == fmax(above, kin_lo[k]));
    TEST_MSG(
      "velocity cell %d: below %g, above %g (uniform %g, %g)", k, below, above, kin_lo[k], kin_up[k]
    );
    jump_is_faster = jump_is_faster || below > kin_lo[k];
  }
  TEST_CHECK(fluid[NUM_LO - 1] >= fluid_lo[0] && fluid[NUM_LO] >= fluid_up[0]);
  TEST_CHECK(fmax(fluid[NUM_LO - 1], fluid_up[0]) == fmax(fluid[NUM_LO], fluid_lo[0]));
  // The jump face is faster than the uniform faces of the cell below it, so the check above
  // does test that this cell sees its upper face.
  TEST_CHECK(jump_is_faster && fluid[NUM_LO - 1] > fluid_lo[0]);
}

// The rates of a cell do not depend on the range the updater is given: updating the two halves
// of the domain separately (as two ranks do) gives the rates of updating all of it at once.
static void
test_rate_decomposition(int cdim, int split_dir)
{
  struct test_setup s;
  const int nx[3] = {4, 4, 2};
  setup_cells(&s, cdim, 4, 6.0, nx);
  double b[3] = {0.6, 0.64, 0.48};
  if (cdim == 1) {
    b[0] = 1.0;
    b[1] = b[2] = 0.0;
  }
  // A different frame in every cell (ghost cells included).
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.clocal_ext, iter.idx);
    double u[3] = {sin(1.7 * loc), 0.5 * cos(0.9 * loc), 0.3 * sin(2.3 * loc + 1.0)};
    set_frame(&s, loc, 1.0 + 0.5 * sin(0.7 * loc), u, 0.8 + 0.3 * cos(1.3 * loc), b, 1.0);
  }
  advance(&s);
  struct gkyl_array *cfl_f_all = gkyl_array_clone(s.cfl_f);
  struct gkyl_array *cfl_fluid_all = gkyl_array_clone(s.cfl_fluid);

  gkyl_array_clear(s.cfl_f, 0.0);
  gkyl_array_clear(s.cfl_fluid, 0.0);
  int num_lo = nx[split_dir] / 2;
  for (int half = 0; half < 2; ++half) {
    int clo[GKYL_MAX_DIM], cup[GKYL_MAX_DIM], plo[GKYL_MAX_DIM], pup[GKYL_MAX_DIM];
    for (int d = 0; d < s.pdim; ++d) {
      plo[d] = s.plocal.lower[d];
      pup[d] = s.plocal.upper[d];
    }
    plo[split_dir] = half == 0 ? 1 : num_lo + 1;
    pup[split_dir] = half == 0 ? num_lo : nx[split_dir];
    for (int d = 0; d < cdim; ++d) {
      clo[d] = plo[d];
      cup[d] = pup[d];
    }
    struct gkyl_range crange, prange;
    gkyl_sub_range_init(&crange, &s.clocal, clo, cup);
    gkyl_sub_range_init(&prange, &s.plocal, plo, pup);
    gkyl_dg_pkpm_remap_flux_surf_advance(
      s.up, &crange, &s.clocal_ext, &prange, &s.plocal_ext, s.bvar, s.bvar_edge, s.fluid, s.u, s.xi,
      s.theta, s.f, s.flux, s.fluid_flux, s.rate_f, s.rate_fluid, s.cfl_f, s.cfl_fluid, s.blend
    );
  }

  gkyl_range_iter_init(&iter, &s.plocal);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.plocal_ext, iter.idx);
    double all = ((const double *)gkyl_array_cfetch(cfl_f_all, loc))[0];
    double halves = ((const double *)gkyl_array_cfetch(s.cfl_f, loc))[0];
    TEST_CHECK(all == halves && all > 0.0);
    TEST_MSG("kinetic rate of phase cell %ld: %.17g at once, %.17g in halves", loc, all, halves);
  }
  gkyl_range_iter_init(&iter, &s.clocal);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.clocal_ext, iter.idx);
    double all = ((const double *)gkyl_array_cfetch(cfl_fluid_all, loc))[0];
    double halves = ((const double *)gkyl_array_cfetch(s.cfl_fluid, loc))[0];
    TEST_CHECK(all == halves && all > 0.0);
    TEST_MSG("fluid rate of cell %ld: %.17g at once, %.17g in halves", loc, all, halves);
  }
  gkyl_array_release(cfl_f_all);
  gkyl_array_release(cfl_fluid_all);
  teardown(&s);
}

static void
test_rate_decomposition_all(void)
{
  test_rate_decomposition(1, 0);
  test_rate_decomposition(2, 0);
  test_rate_decomposition(2, 1);
  test_rate_decomposition(3, 2);
}

static void
pmap_quadratic(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = xn[0] + 0.3 * xn[0] * xn[0];
}

// On a position map the rate of a face takes the narrower of its two cells: with a uniform frame
// (every face has the same speeds) the rate of a cell is that of the identity map over the
// smallest Jacobian of the cell and its two neighbors (a ghost cell has that of its skin cell).
static void
test_rate_narrower_cell(void)
{
  enum { NUM_CELLS = 6, NV = 8 };
  const int nx[3] = {NUM_CELLS, 1, 1};
  const double u[3] = {0.4, 0.0, 0.0}, b[3] = {1.0, 0.0, 0.0};
  double kin_identity[NV], fluid_identity[1];
  struct test_setup s;
  setup_cells(&s, 1, NV, 6.0, nx);
  set_uniform_frame(&s, 1.0, u, 1.0, b, 1.0);
  advance(&s);
  get_rates_1x(&s, 1, kin_identity, fluid_identity);
  teardown(&s);

  setup_cells_map(&s, 1, NV, 6.0, nx, pmap_quadratic);
  set_uniform_frame(&s, 1.0, u, 1.0, b, 1.0);
  advance(&s);
  for (int ix = 1; ix <= NUM_CELLS; ++ix) {
    double jacob_min = DBL_MAX;
    for (int j = ix - 1; j <= ix + 1; ++j) {
      const double *jacob =
        gkyl_array_cfetch(s.pos_map->jacob_pos, gkyl_range_idx(&s.clocal_ext, &j));
      jacob_min = fmin(jacob_min, jacob[0]);
    }
    double kin[NV], fluid[1];
    get_rates_1x(&s, ix, kin, fluid);
    for (int k = 0; k < NV; ++k) {
      TEST_CHECK(gkyl_compare(kin[k], kin_identity[k] / jacob_min, 1e-14));
      TEST_MSG(
        "cell %d, velocity cell %d: %g against %g", ix, k, kin[k], kin_identity[k] / jacob_min
      );
    }
    TEST_CHECK(gkyl_compare(fluid[0], fluid_identity[0] / jacob_min, 1e-14));
  }
  // The map is not uniform, so the check above distinguishes the cells.
  const int first = 1, last = NUM_CELLS;
  double jacob_first =
    ((const double *)gkyl_array_cfetch(s.pos_map->jacob_pos, gkyl_range_idx(&s.clocal_ext, &first))
    )[0];
  double jacob_last =
    ((const double *)gkyl_array_cfetch(s.pos_map->jacob_pos, gkyl_range_idx(&s.clocal_ext, &last))
    )[0];
  TEST_CHECK(jacob_last > 2.0 * jacob_first);
  teardown(&s);
}

// ---- The kernels of one transverse node (gkyl_pkpm_remap_flux_kernels.h).

typedef void (*interval_kern_t)(
  const double *fc, double w_lo, double w_up, const double *side_l, const double *side_r,
  const double *cell_l, const double *cell_r, const double *Y_l, const double *Y_r, double *P_l,
  double *P_r, double *mom, double *share
);
typedef void (*label_kern_t)(
  const double *fc, double w_center, double dw, const double *X_l, const double *X_r, double *proj,
  double *mom_l, double *mom_r, double *speed
);
typedef void (*to_face_kern_t)(
  const double *psi, const double *rot, const double *fwd, const double *G, double *X, double *Y
);
typedef void (*face_store_kern_t)(
  const double *wpsi, const double *rot, const double *bck, const double *P, double *flux
);
typedef void (*store_kern_t)(
  const double *wpsi, const double *rot, const double *proj, double *flux
);

static const interval_kern_t interval_kernel = pkpm_remap_flux_interval_1v_p2;
static const label_kern_t label_kernel = pkpm_remap_flux_label_1v_p2;
static const to_face_kern_t to_face_kernels[3] = {
  pkpm_remap_flux_to_face_1x1v_ser_p1, pkpm_remap_flux_to_face_2x1v_ser_p1,
  pkpm_remap_flux_to_face_3x1v_ser_p1
};
static const face_store_kern_t from_face_kernels[3][3] = {
  {pkpm_remap_flux_from_face_x_1x1v_ser_p1, NULL, NULL},
  {pkpm_remap_flux_from_face_x_2x1v_ser_p1, pkpm_remap_flux_from_face_y_2x1v_ser_p1, NULL},
  {pkpm_remap_flux_from_face_x_3x1v_ser_p1, pkpm_remap_flux_from_face_y_3x1v_ser_p1,
   pkpm_remap_flux_from_face_z_3x1v_ser_p1}
};
static const store_kern_t store_kernels[3][3] = {
  {pkpm_remap_flux_store_x_1x1v_ser_p1, NULL, NULL},
  {pkpm_remap_flux_store_x_2x1v_ser_p1, pkpm_remap_flux_store_y_2x1v_ser_p1, NULL},
  {pkpm_remap_flux_store_x_3x1v_ser_p1, pkpm_remap_flux_store_y_3x1v_ser_p1,
   pkpm_remap_flux_store_z_3x1v_ser_p1}
};

static double
rand_unit(void)
{
  return 2.0 * rand() / RAND_MAX - 1.0;
}

// The factors of the Legendre modes of the velocity basis, phi_m = norm_m [1, eta, 3 eta^2 - 1].
static void
vel_mode_norm(double *norm)
{
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  double eta = 1.0, modes[3];
  vel_basis.eval(&eta, modes);
  norm[0] = modes[0];
  norm[1] = modes[1];
  norm[2] = 0.5 * modes[2];
}

// Face coefficients of a node whose field direction is oblique to the normal of its face (the
// first direction of the frame of the node),
// with different frames on the two sides: the coupled speed c is positive and the HLL weights of
// the flux have kinks at kinks[0] < kinks[1], between which both sides contribute.
static void
oblique_face_coef(double *fc, double *kinks)
{
  double b_l[3] = {0.62, 0.55, 0.56}, b_r[3] = {0.57, 0.6, 0.56};
  pkpm_harm_face_coef(0, 0.3, -0.1, 1.1, 0.9, b_l, b_r, 0.8, 1.2, 1, fc);
  double a0 = fc[PKPM_FC_A0], a1 = fc[PKPM_FC_A1], c = fc[PKPM_FC_C];
  TEST_CHECK(c > 0.0 && fabs(a1) > 0.0);
  kinks[0] = fmin((-c - a0) / a1, (c - a0) / a1);
  kinks[1] = fmax((-c - a0) / a1, (c - a0) / a1);
}

// 9. The interval kernel is the exact integral of the flux function against the Legendre modes
// of the cell of each side, and of its face-frame moments, on an interval between the kinks of
// the HLL weights, in each of the three regimes (the lower upwind side, both sides, the upper
// upwind side): compared with a 5-point rule of pkpm_harm_conf_flux. The shares are those of
// the 3 Gauss-Legendre points, counted as outside for a side with cell[PKPM_RF_CELL_OUT] = 1.
void
test_interval_kernel(void)
{
  srand(31);
  double norm[3];
  vel_mode_norm(norm);
  double fc[PKPM_FC_NUM], kinks[2];
  oblique_face_coef(fc, kinks);
  double span = kinks[1] - kinks[0];
  const double ends[3][2] = {
    {kinks[0] - 1.3, kinks[0] - 0.2},
    {kinks[0] + 0.1 * span, kinks[1] - 0.15 * span},
    {kinks[1] + 0.2, kinks[1] + 1.5}
  };
  // maps of the sides (r, c), and the cell of each side (center, width)
  const double map[2][2] = {{1.2, 0.3}, {0.85, -0.2}}, vcell[2][2] = {{0.4, 1.5}, {-0.3, 1.1}};
  double side[2][PKPM_RF_SIDE_NUM], cell[2][PKPM_RF_CELL_NUM];
  for (int s = 0; s < 2; ++s) {
    side[s][PKPM_RF_SIDE_R] = map[s][0];
    side[s][PKPM_RF_SIDE_C] = map[s][1];
    side[s][PKPM_RF_SIDE_KINV] = 0.9 + 0.2 * s;
    side[s][PKPM_RF_SIDE_EG] = 1.3 - 0.4 * s;
    side[s][PKPM_RF_SIDE_CC] = 0.2 + 0.1 * s;
    for (int k = 0; k < 3; ++k) {
      side[s][PKPM_RF_SIDE_CPERP + k] = 0.3 * rand_unit();
    }
    cell[s][PKPM_RF_CELL_ETA0] = 2.0 * (map[s][1] - vcell[s][0]) / vcell[s][1];
    cell[s][PKPM_RF_CELL_ETA1] = 2.0 * map[s][0] / vcell[s][1];
  }
  cell[0][PKPM_RF_CELL_OUT] = 1.0;
  cell[1][PKPM_RF_CELL_OUT] = 0.0;

  for (int regime = 0; regime < 3; ++regime) {
    double Y[2][24], P[2][24] = {{0.0}}, mom[PKPM_RF_NUM_MOMS] = {0.0};
    double share[PKPM_RF_SHARE_NUM] = {0.0};
    for (int s = 0; s < 2; ++s) {
      for (int k = 0; k < 24; ++k) {
        Y[s][k] = rand_unit();
      }
    }
    double lo = ends[regime][0], up = ends[regime][1];
    interval_kernel(
      fc, lo, up, side[0], side[1], cell[0], cell[1], Y[0], Y[1], P[0], P[1], mom, share
    );

    // reference: nq-point rule of the flux function; the shares at the 3 points of the kernel
    double P_ref[2][24] = {{0.0}}, mom_ref[PKPM_RF_NUM_MOMS] = {0.0};
    double share_ref[PKPM_RF_SHARE_NUM] = {0.0};
    for (int pass = 0; pass < 2; ++pass) {
      int nq = pass == 0 ? 5 : 3;
      for (int q = 0; q < nq; ++q) {
        double wb = 0.5 * (up + lo) + 0.5 * (up - lo) * gkyl_gauss_ordinates[nq][q];
        double om = 0.5 * (up - lo) * gkyl_gauss_weights[nq][q];
        double X[2][8], eta[2], phi_l[8], phi_r[8], sb[2], flux[8];
        for (int s = 0; s < 2; ++s) {
          eta[s] = 2.0 * (map[s][0] * wb + map[s][1] - vcell[s][0]) / vcell[s][1];
          for (int c = 0; c < 8; ++c) {
            X[s][c] = Y[s][c] + Y[s][8 + c] * eta[s] + Y[s][16 + c] * (3.0 * eta[s] * eta[s] - 1.0);
          }
        }
        pkpm_harm_conf_flux(0, X[0], X[1], wb, fc, 1, phi_l, phi_r, sb);
        for (int c = 0; c < 8; ++c) {
          flux[c] = phi_l[c] + phi_r[c];
        }
        if (pass == 0) {
          for (int s = 0; s < 2; ++s) {
            double leg[3] = {norm[0], norm[1] * eta[s], norm[2] * (3.0 * eta[s] * eta[s] - 1.0)};
            for (int m = 0; m < 3; ++m) {
              for (int c = 0; c < 8; ++c) {
                P_ref[s][m * 8 + c] += om * 2.0 * map[s][0] / vcell[s][1] * leg[m] * flux[c];
              }
            }
          }
          mom_ref[0] += om * flux[0];
          mom_ref[1] += om * wb * flux[0];
          mom_ref[2] += om * wb * wb * flux[0];
          mom_ref[3] += om * flux[1];
          for (int k = 0; k < 3; ++k) {
            mom_ref[4 + k] += om * flux[2 + k];
          }
        } else {
          for (int s = 0; s < 2; ++s) {
            const double *ci = &side[s][PKPM_RF_SIDE_CPERP];
            double w_s = map[s][0] * wb + map[s][1];
            double cM = ci[0] * flux[2] + ci[1] * flux[3] + ci[2] * flux[4];
            double y_f = side[s][PKPM_RF_SIDE_KINV] * flux[0];
            double y_g =
              side[s][PKPM_RF_SIDE_EG] * (flux[1] - cM + 0.5 * side[s][PKPM_RF_SIDE_CC] * flux[0]);
            share_ref[PKPM_RF_SHARE_MOM_TOT + s] += om * fabs(flux[0]) * fabs(w_s);
            share_ref[PKPM_RF_SHARE_EN_TOT + s] += om * (fabs(y_f) * w_s * w_s + 2.0 * fabs(y_g));
          }
        }
      }
    }
    share_ref[PKPM_RF_SHARE_MOM_OUT] = share_ref[PKPM_RF_SHARE_MOM_TOT];
    share_ref[PKPM_RF_SHARE_EN_OUT] = share_ref[PKPM_RF_SHARE_EN_TOT];

    double max_err = 0.0, max_val = 0.0, max_share_err = 0.0, max_share = 0.0;
    for (int s = 0; s < 2; ++s) {
      for (int k = 0; k < 24; ++k) {
        max_err = fmax(max_err, fabs(P[s][k] - P_ref[s][k]));
        max_val = fmax(max_val, fabs(P_ref[s][k]));
      }
    }
    for (int k = 0; k < PKPM_RF_NUM_MOMS; ++k) {
      max_err = fmax(max_err, fabs(mom[k] - mom_ref[k]));
      max_val = fmax(max_val, fabs(mom_ref[k]));
    }
    for (int k = 0; k < PKPM_RF_SHARE_NUM; ++k) {
      max_share_err = fmax(max_share_err, fabs(share[k] - share_ref[k]));
      max_share = fmax(max_share, fabs(share_ref[k]));
    }
    TEST_CHECK(max_val > 0.1);
    TEST_CHECK(max_err < 1e-13 * max_val);
    TEST_MSG("regime %d: projection and moments off by %g of %g", regime, max_err, max_val);
    TEST_CHECK(max_share > 0.0);
    TEST_CHECK(max_share_err < 1e-13 * max_share);
    TEST_MSG("regime %d: shares off by %g of %g", regime, max_share_err, max_share);
    TEST_CHECK(share[PKPM_RF_SHARE_MOM_OUT + 1] == 0.0 && share[PKPM_RF_SHARE_EN_OUT + 1] == 0.0);
  }
}

// 10. The label-paired kernel of a velocity cell is the interval kernel on that cell with the
// identity map on both sides (the same three points, whether or not a kink falls in the cell):
// the same projection for both sides and the same moments, the sum of the two contributions.
// Its speeds are the bounds of the flux function at the three points, and are only raised.
void
test_label_kernel(void)
{
  srand(57);
  double fc[PKPM_FC_NUM], kinks[2];
  oblique_face_coef(fc, kinks);
  // a cell that contains the lower kink
  double w_center = kinks[0] + 0.2, dw = 1.5;
  double X[2][24];
  for (int s = 0; s < 2; ++s) {
    for (int k = 0; k < 24; ++k) {
      X[s][k] = rand_unit();
    }
  }
  double proj[24], mom_side[2][PKPM_RF_NUM_MOMS] = {{0.0}}, speed[2] = {0.0, 0.0};
  label_kernel(fc, w_center, dw, X[0], X[1], proj, mom_side[0], mom_side[1], speed);

  double side[PKPM_RF_SIDE_NUM] = {0.0};
  side[PKPM_RF_SIDE_R] = 1.0;
  side[PKPM_RF_SIDE_KINV] = 1.0;
  side[PKPM_RF_SIDE_EG] = 1.0;
  double cell[PKPM_RF_CELL_NUM] = {-2.0 * w_center / dw, 2.0 / dw, 0.0};
  double P[2][24] = {{0.0}}, mom[PKPM_RF_NUM_MOMS] = {0.0}, share[PKPM_RF_SHARE_NUM] = {0.0};
  interval_kernel(
    fc, w_center - 0.5 * dw, w_center + 0.5 * dw, side, side, cell, cell, X[0], X[1], P[0], P[1],
    mom, share
  );

  double max_err = 0.0, max_val = 0.0;
  for (int k = 0; k < 24; ++k) {
    max_err = fmax(max_err, fmax(fabs(proj[k] - P[0][k]), fabs(proj[k] - P[1][k])));
    max_val = fmax(max_val, fabs(proj[k]));
  }
  for (int k = 0; k < PKPM_RF_NUM_MOMS; ++k) {
    max_err = fmax(max_err, fabs(mom_side[0][k] + mom_side[1][k] - mom[k]));
    max_val = fmax(max_val, fabs(mom[k]));
  }
  TEST_CHECK(max_val > 0.1);
  TEST_CHECK(max_err < 1e-13 * max_val);
  TEST_MSG("label-paired kernel off the interval kernel by %g of %g", max_err, max_val);

  double speed_ref[2] = {0.0, 0.0};
  for (int q = 0; q < 3; ++q) {
    double wq = w_center + 0.5 * gkyl_gauss_ordinates[3][q] * dw;
    double x_l[8] = {0.0}, x_r[8] = {0.0}, phi_l[8], phi_r[8], sb[2];
    pkpm_harm_conf_flux(0, x_l, x_r, wq, fc, 1, phi_l, phi_r, sb);
    speed_ref[0] = fmax(speed_ref[0], fmax(-sb[0], sb[1]));
    speed_ref[1] = fmax(speed_ref[1], sb[1] - sb[0]);
  }
  TEST_CHECK(speed_ref[0] > 0.0 && speed_ref[1] > 0.0);
  TEST_CHECK(fabs(speed[0] - speed_ref[0]) < 1e-14 * speed_ref[0]);
  TEST_CHECK(fabs(speed[1] - speed_ref[1]) < 1e-14 * speed_ref[1]);
  TEST_MSG("speeds %g %g, expected %g %g", speed[0], speed[1], speed_ref[0], speed_ref[1]);
  double speed_high[2] = {10.0 * speed_ref[0], 10.0 * speed_ref[1]};
  label_kernel(fc, w_center, dw, X[0], X[1], proj, mom_side[0], mom_side[1], speed_high);
  TEST_CHECK(speed_high[0] == 10.0 * speed_ref[0] && speed_high[1] == 10.0 * speed_ref[1]);
}

// 11. The kernels that take one velocity cell of a side to the face frame and back. The blocks
// at the node are the transverse interpolation of the modal traces, and with the factors of the
// identity map the face frame is the frame of the side. With the two halves of a face map the
// way to the face frame and back is the identity, so that the store of the returned blocks is
// the store of the blocks themselves: for all blocks when the frames differ in density, thermal
// speed and flow along the field direction, and for F, G and M0_perp when they also differ in
// the flow across it (the row of N_perp replaces a second moment by G and closes only to first
// order in that shift, so it is left out). In the frame of a node the vector blocks are their
// components along the vectors of the frame, the store takes them back, and the way to the face
// frame and back does not depend on the frame of the node.
static void
test_face_frame_kernels_cdim(int cdim)
{
  srand(73 + cdim);
  int na = 1 << (cdim - 1), nt = 3 * na;
  double norm[3];
  vel_mode_norm(norm);
  double G[8 * 12], psi[4], wpsi[4];
  for (int k = 0; k < 8 * nt; ++k) {
    G[k] = rand_unit();
  }
  for (int a = 0; a < na; ++a) {
    psi[a] = rand_unit();
    wpsi[a] = rand_unit();
  }

  double c_zero[3] = {0.0, 0.0, 0.0}, identity[PKPM_FRAME_NUM];
  pkpm_harm_frame_factors(1.0, 1.0, c_zero, identity);
  const double rot_id[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  // an orthonormal frame oblique to the axes
  double rot[9] = {0.36, 0.48, 0.8, -0.8, 0.6, 0.0};
  rot[6] = rot[1] * rot[5] - rot[2] * rot[4];
  rot[7] = rot[2] * rot[3] - rot[0] * rot[5];
  rot[8] = rot[0] * rot[4] - rot[1] * rot[3];
  double X[24], Y[24];
  to_face_kernels[cdim - 1](psi, rot_id, identity, G, X, Y);
  double max_err = 0.0, max_val = 0.0;
  for (int m = 0; m < 3; ++m) {
    for (int c = 0; c < 8; ++c) {
      double ref = 0.0;
      for (int a = 0; a < na; ++a) {
        ref += norm[m] * psi[a] * G[c * nt + a * 3 + m];
      }
      max_err = fmax(max_err, fabs(X[m * 8 + c] - ref));
      max_val = fmax(max_val, fabs(ref));
      TEST_CHECK(Y[m * 8 + c] == X[m * 8 + c]);
    }
  }
  TEST_CHECK(max_val > 0.1);
  TEST_CHECK(max_err < 1e-14 * max_val);
  TEST_MSG("%dx: blocks at the node off by %g of %g", cdim, max_err, max_val);

  double b_bar[3] = {0.6, 0.0, 0.8}, u_s[3] = {0.3, -0.2, 0.5};
  // flow of the face frame: shifted along b_bar (all blocks), then also across it (F, G, M0_perp)
  const double u_bar[2][3] = {{0.3 + 0.4 * 0.6, -0.2, 0.5 + 0.4 * 0.8}, {0.1, 0.25, 0.35}};
  const int num_blocks[2] = {8, 5};
  for (int shift = 0; shift < 2; ++shift) {
    struct pkpm_harm_face_map map;
    pkpm_harm_face_map(1.3, u_s, 0.9, 1.1, u_bar[shift], 1.2, b_bar, &map);
    double fwd[PKPM_FRAME_NUM], bck[PKPM_FRAME_NUM];
    pkpm_harm_frame_factors(map.K, map.r, map.c_perp, fwd);
    pkpm_harm_frame_factors(map.K_inv, map.r_inv, map.c_perp_inv, bck);
    to_face_kernels[cdim - 1](psi, rot_id, fwd, G, X, Y);
    // The same in the frame rot, with the vectors of the map by their components in it.
    double u_s_rot[3], u_bar_rot[3], b_bar_rot[3], X_rot[24], Y_rot[24];
    pkpm_harm_vec_to_frame(rot, u_s, u_s_rot);
    pkpm_harm_vec_to_frame(rot, u_bar[shift], u_bar_rot);
    pkpm_harm_vec_to_frame(rot, b_bar, b_bar_rot);
    struct pkpm_harm_face_map map_rot;
    pkpm_harm_face_map(1.3, u_s_rot, 0.9, 1.1, u_bar_rot, 1.2, b_bar_rot, &map_rot);
    double fwd_rot[PKPM_FRAME_NUM], bck_rot[PKPM_FRAME_NUM];
    pkpm_harm_frame_factors(map_rot.K, map_rot.r, map_rot.c_perp, fwd_rot);
    pkpm_harm_frame_factors(map_rot.K_inv, map_rot.r_inv, map_rot.c_perp_inv, bck_rot);
    to_face_kernels[cdim - 1](psi, rot, fwd_rot, G, X_rot, Y_rot);
    double rot_err = 0.0;
    for (int m = 0; m < 3; ++m) {
      double X_ref[8], Y_ref[8];
      pkpm_harm_to_frame(rot, &X[8 * m], X_ref);
      pkpm_harm_to_frame(rot, &Y[8 * m], Y_ref);
      for (int c = 0; c < 8; ++c) {
        rot_err = fmax(rot_err, fabs(X_rot[8 * m + c] - X_ref[c]));
        rot_err = fmax(rot_err, fabs(Y_rot[8 * m + c] - Y_ref[c]));
      }
    }
    TEST_CHECK(rot_err < 1e-14);
    TEST_MSG("%dx shift %d: blocks in the frame of the node off by %g", cdim, shift, rot_err);
    double frame_diff = 0.0;
    for (int k = 0; k < 24; ++k) {
      frame_diff = fmax(frame_diff, fabs(Y[k] - X[k]));
    }
    TEST_CHECK(frame_diff > 0.01);
    for (int dir = 0; dir < cdim; ++dir) {
      double flux_back[8 * 12] = {0.0}, flux_side[8 * 12] = {0.0};
      from_face_kernels[cdim - 1][dir](wpsi, rot_id, bck, Y, flux_back);
      store_kernels[cdim - 1][dir](wpsi, rot_id, X, flux_side);
      double flux_back_rot[8 * 12] = {0.0}, flux_side_rot[8 * 12] = {0.0};
      from_face_kernels[cdim - 1][dir](wpsi, rot, bck_rot, Y_rot, flux_back_rot);
      store_kernels[cdim - 1][dir](wpsi, rot, X_rot, flux_side_rot);
      rot_err = 0.0;
      for (int k = 0; k < 8 * nt; ++k) {
        rot_err = fmax(rot_err, fabs(flux_back_rot[k] - flux_back[k]));
        rot_err = fmax(rot_err, fabs(flux_side_rot[k] - flux_side[k]));
      }
      TEST_CHECK(rot_err < 1e-13);
      TEST_MSG(
        "%dx dir %d shift %d: store from the frame of the node off by %g", cdim, dir, shift, rot_err
      );
      max_err = 0.0, max_val = 0.0;
      for (int k = 0; k < num_blocks[shift] * nt; ++k) {
        max_err = fmax(max_err, fabs(flux_back[k] - flux_side[k]));
        max_val = fmax(max_val, fabs(flux_side[k]));
      }
      TEST_CHECK(max_val > 0.1);
      TEST_CHECK(max_err < 1e-13 * max_val);
      TEST_MSG(
        "%dx dir %d shift %d: to the face frame and back off by %g of %g", cdim, dir, shift,
        max_err, max_val
      );
    }
  }
}

void
test_face_frame_kernels(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_face_frame_kernels_cdim(cdim);
  }
}

#ifdef GKYL_HAVE_CUDA

// A frame with a different value in every coefficient of every cell: densities, thermal speeds
// and temperature ratios around 1, flows and field directions of order 1 that differ from cell
// to cell (so that the two velocity grids of a face overlap partly), and one interior cell of
// negative density (a face that is not admissible).
static void
randomize_frame(struct test_setup *s)
{
  double c0 = sqrt(pow(2.0, s->cdim));
  int nc = s->nc;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->clocal_ext, iter.idx);
    double *fluid = gkyl_array_fetch(s->fluid, loc), *flow = gkyl_array_fetch(s->u, loc);
    double *xi = gkyl_array_fetch(s->xi, loc), *bvar = gkyl_array_fetch(s->bvar, loc);
    double *theta = gkyl_array_fetch(s->theta, loc);
    bool is_negative = true;
    for (int d = 0; d < s->cdim; ++d) {
      is_negative = is_negative && iter.idx[d] == s->clocal.lower[d] + 1;
    }
    for (int k = 0; k < nc; ++k) {
      double mean = k == 0 ? c0 : 0.0, slope = k == 0 ? 1.0 : 0.1;
      fluid[k] = (is_negative ? -1.0 : 1.0) * mean + slope * 0.4 * (2.0 * rand() / RAND_MAX - 1.0);
      xi[k] = mean + slope * 0.3 * (2.0 * rand() / RAND_MAX - 1.0);
      theta[k] = mean + slope * 0.2 * (2.0 * rand() / RAND_MAX - 1.0);
      for (int a = 0; a < 3; ++a) {
        flow[a * nc + k] = slope * c0 * 0.8 * (2.0 * rand() / RAND_MAX - 1.0);
        bvar[a * nc + k] = slope * c0 * (2.0 * rand() / RAND_MAX - 1.0);
      }
    }
    for (int k = nc; k < 5 * nc; ++k) {
      fluid[k] = 0.0;
    }
    for (int k = nc; k < 3 * nc; ++k) {
      xi[k] = 0.0;
    }
  }
}

// The largest difference between a host array and a device array, against the largest value.
static void
check_host_dev(
  const char *name, int cdim, const struct gkyl_array *arr_ho, const struct gkyl_array *arr_dev
)
{
  struct gkyl_array *arr_dev_ho = mkarr(arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev_ho, arr_dev);
  double max_val = 0.0, max_diff = 0.0;
  for (long i = 0; i < arr_ho->size; ++i) {
    const double *ho_d = gkyl_array_cfetch(arr_ho, i), *dev_d = gkyl_array_cfetch(arr_dev_ho, i);
    for (int k = 0; k < arr_ho->ncomp; ++k) {
      max_val = fmax(max_val, fabs(ho_d[k]));
      max_diff = fmax(max_diff, fabs(ho_d[k] - dev_d[k]));
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_MSG("%dx %s: the host array is zero", cdim, name);
  TEST_CHECK(max_diff <= 1e-12 * max_val);
  TEST_MSG(
    "%dx %s: device differs from host by %g (largest value %g)", cdim, name, max_diff, max_val
  );
  gkyl_array_release(arr_dev_ho);
}

static struct gkyl_array *
mkarr_dev(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev, arr_ho);
  return arr_dev;
}

// The fluxes, the blend and the rates of the device against those of the host, on mapped
// position and velocity grids, for distributions and a frame with a different value in every
// coefficient.
static void
test_device_cdim(int cdim)
{
  struct test_setup s;
  const int nx[3] = {4, 3, 3};
  setup_cells_maps(&s, cdim, 8, 12.0, nx, pmap_quadratic, eval_stretched_vmap);
  srand(7 + cdim);
  randomize_f(&s);
  randomize_frame(&s);
  gkyl_array_clear(s.blend, 0.0);
  advance(&s);

  // the maps, the updater and the arrays on the device
  struct gkyl_vlasov_position_map_inp pinp[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    pinp[d].eval_pmap = pmap_quadratic;
  }
  struct gkyl_vlasov_position_map *pos_map_dev =
    gkyl_vlasov_position_map_new(&s.cgrid, &s.clocal, &s.clocal_ext, &s.cbasis, pinp, true);
  struct gkyl_rect_grid vgrid;
  gkyl_rect_grid_init(&vgrid, 1, &s.pgrid.lower[cdim], &s.pgrid.upper[cdim], &s.pgrid.cells[cdim]);
  struct gkyl_basis vbasis;
  gkyl_cart_modal_serendip(&vbasis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = eval_stretched_vmap},
  };
  struct gkyl_vlasov_velocity_map *vel_map_dev =
    gkyl_vlasov_velocity_map_new(&vgrid, &s.vlocal, &vbasis, inp_vmap, false, true);
  // Node geometry of the position map, with the nodes of the face flux.
  struct gkyl_dg_node_geom *face_node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &s.cgrid,
    .conf_basis = &s.cbasis,
    .range = &s.clocal_ext,
    .num_surf_quad = 5,
    .jacob_pos = pos_map_dev->is_identity ? 0 : pos_map_dev->jacob_pos_host,
    .use_gpu = true,
  });
  struct gkyl_dg_pkpm_remap_flux_surf *up_dev =
    gkyl_dg_pkpm_remap_flux_surf_inew(&(struct gkyl_dg_pkpm_remap_flux_surf_inp){
      .phase_grid = &s.pgrid,
      .conf_basis = &s.cbasis,
      .phase_basis = &s.pbasis,
      .node_geom = face_node_geom,
      .vel_range = &s.vlocal,
      .vel_map = vel_map_dev,
      .num_face_nodes = 5,
      .use_gpu = true,
    });
  gkyl_dg_node_geom_release(face_node_geom);

  struct gkyl_array *bvar = mkarr_dev(s.bvar), *fluid = mkarr_dev(s.fluid), *flow = mkarr_dev(s.u);
  struct gkyl_array *xi = mkarr_dev(s.xi), *theta = mkarr_dev(s.theta), *f = mkarr_dev(s.f);
  struct gkyl_array *flux = mkarr_dev(s.flux), *fluid_flux = mkarr_dev(s.fluid_flux);
  struct gkyl_array *rate_f = mkarr_dev(s.rate_f), *rate_fluid = mkarr_dev(s.rate_fluid);
  struct gkyl_array *cfl_f = mkarr_dev(s.cfl_f), *cfl_fluid = mkarr_dev(s.cfl_fluid);
  struct gkyl_array *blend = mkarr_dev(s.blend);
  struct gkyl_array *out_dev[] = {flux, fluid_flux, rate_f, rate_fluid, cfl_f, cfl_fluid, blend};
  for (int i = 0; i < 7; ++i) {
    gkyl_array_clear(out_dev[i], 0.0);
  }
  gkyl_dg_pkpm_remap_flux_surf_advance(
    up_dev, &s.clocal, &s.clocal_ext, &s.plocal, &s.plocal_ext, bvar, NULL, fluid, flow, xi, theta,
    f, flux, fluid_flux, rate_f, rate_fluid, cfl_f, cfl_fluid, blend
  );

  const struct gkyl_array *out_ho[] = {s.flux,  s.fluid_flux, s.rate_f, s.rate_fluid,
                                       s.cfl_f, s.cfl_fluid,  s.blend};
  const char *names[] = {
    "kinetic flux", "fluid flux", "kinetic face rate", "fluid face rate", "kinetic rate",
    "fluid rate",   "blend"
  };
  for (int i = 0; i < 7; ++i) {
    check_host_dev(names[i], cdim, out_ho[i], out_dev[i]);
  }
  // the blend takes values strictly between 0 and 1 and the value 1 (the face without a frame)
  int num_partial = 0, num_full = 0;
  for (long i = 0; i < s.blend->size; ++i) {
    const double *blend_d = gkyl_array_cfetch(s.blend, i);
    for (int d = 0; d < cdim; ++d) {
      num_partial += blend_d[d] > 0.0 && blend_d[d] < 1.0;
      num_full += blend_d[d] == 1.0;
    }
  }
  TEST_CHECK(num_partial > 0 && num_full > 0);
  TEST_MSG("%dx: %d partly blended faces, %d fully", cdim, num_partial, num_full);

  struct gkyl_array *arrs[] = {bvar, fluid, flow, xi, theta, f};
  for (int i = 0; i < 6; ++i) {
    gkyl_array_release(arrs[i]);
  }
  for (int i = 0; i < 7; ++i) {
    gkyl_array_release(out_dev[i]);
  }
  gkyl_dg_pkpm_remap_flux_surf_release(up_dev);
  gkyl_vlasov_velocity_map_release(vel_map_dev);
  gkyl_vlasov_position_map_release(pos_map_dev);
  teardown(&s);
}

void
test_device_1x(void)
{
  test_device_cdim(1);
}

void
test_device_2x(void)
{
  test_device_cdim(2);
}

void
test_device_3x(void)
{
  test_device_cdim(3);
}

#endif

// ---- Edges with a flux boundary condition: the faces of the edge take their exterior side from
// the boundary cell and do not read the ghost cell (other than its field direction).

static double
edge_rand(void)
{
  return 2.0 * rand() / RAND_MAX - 1.0;
}

// Random blocks and a random frame that varies inside every cell of the extended range, with a
// positive density, thermal speed and theta at the corners of a cell.
static void
randomize_state(struct test_setup *s)
{
  double c0 = sqrt(pow(2.0, s->cdim));
  int nc = s->nc;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->clocal_ext, iter.idx);
    double *fl = gkyl_array_fetch(s->fluid, loc), *ul = gkyl_array_fetch(s->u, loc);
    double *xl = gkyl_array_fetch(s->xi, loc), *bl = gkyl_array_fetch(s->bvar, loc);
    double *tl = gkyl_array_fetch(s->theta, loc);
    for (int k = 0; k < 5 * nc; ++k) {
      fl[k] = 0.03 * edge_rand();
    }
    for (int k = 0; k < 3 * nc; ++k) {
      ul[k] = 0.03 * edge_rand();
      xl[k] = 0.03 * edge_rand();
      bl[k] = 0.03 * edge_rand();
    }
    for (int k = 0; k < nc; ++k) {
      tl[k] = 0.03 * edge_rand();
    }
    fl[0] = c0 * (1.0 + 0.4 * edge_rand());
    xl[0] = c0 * (1.0 + 0.4 * edge_rand());
    tl[0] = c0 * (1.0 + 0.4 * edge_rand());
    double b[3] = {edge_rand(), edge_rand(), edge_rand()};
    double bmag = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) + 1e-3;
    for (int k = 0; k < 3; ++k) {
      ul[k * nc] = c0 * 0.5 * edge_rand();
      bl[k * nc] = c0 * b[k] / bmag;
    }
  }
  randomize_f(s);
}

// Copy the input arrays of one setup to another of the same grid.
static void
copy_state(struct test_setup *to, const struct test_setup *from)
{
  gkyl_array_copy(to->bvar, from->bvar);
  gkyl_array_copy(to->fluid, from->fluid);
  gkyl_array_copy(to->u, from->u);
  gkyl_array_copy(to->xi, from->xi);
  gkyl_array_copy(to->theta, from->theta);
  gkyl_array_copy(to->f, from->f);
}

// A boundary cell of direction dir and the ghost cell beyond it.
typedef void (*edge_cell_func_t)(
  struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost
);

// Apply func to every boundary cell and its ghost cell, on both edges of every direction.
static void
for_edge_cells(struct test_setup *s, edge_cell_func_t func)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal);
  while (gkyl_range_iter_next(&iter)) {
    for (int dir = 0; dir < s->cdim; ++dir) {
      int idx_ghost[GKYL_MAX_DIM];
      gkyl_copy_int_arr(s->cdim, iter.idx, idx_ghost);
      if (iter.idx[dir] == s->clocal.lower[dir]) {
        idx_ghost[dir] = iter.idx[dir] - 1;
        func(s, dir, iter.idx, idx_ghost);
      }
      if (iter.idx[dir] == s->clocal.upper[dir]) {
        idx_ghost[dir] = iter.idx[dir] + 1;
        func(s, dir, iter.idx, idx_ghost);
      }
    }
  }
}

// The blocks of velocity cell vel_cell of the column of a configuration cell.
static double *
column_cell(struct test_setup *s, const int *conf_idx, int vel_cell)
{
  int pidx[GKYL_MAX_DIM];
  gkyl_copy_int_arr(s->cdim, conf_idx, pidx);
  pidx[s->cdim] = s->plocal.lower[s->cdim] + vel_cell;
  return gkyl_array_fetch(s->f, gkyl_range_idx(&s->plocal_ext, pidx));
}

// Ghost cell without a state: what a face that does not read the ghost cell must not see.
static void
ghost_nan(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  long loc = gkyl_range_idx(&s->clocal_ext, idx_ghost);
  double *fl = gkyl_array_fetch(s->fluid, loc), *ul = gkyl_array_fetch(s->u, loc);
  double *xl = gkyl_array_fetch(s->xi, loc), *tl = gkyl_array_fetch(s->theta, loc);
  double *bl = gkyl_array_fetch(s->bvar, loc);
  for (int k = 0; k < 5 * s->nc; ++k) {
    fl[k] = NAN;
  }
  for (int k = 0; k < 3 * s->nc; ++k) {
    ul[k] = xl[k] = bl[k] = NAN;
  }
  for (int k = 0; k < s->nc; ++k) {
    tl[k] = NAN;
  }
  for (int j = 0; j < s->nv; ++j) {
    double *f = column_cell(s, idx_ghost, j);
    for (int k = 0; k < 8 * s->np; ++k) {
      f[k] = NAN;
    }
  }
}

// The field direction on the exterior side of the face between a boundary cell and its ghost cell,
// from the field direction of the ghost cell: the expansion over the face of its values at the
// Gauss-Legendre nodes of the face, in the ghost cell of bvar_edge.
static void
ghost_b_edge(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  int cdim = s->cdim, na = s->nc / 2;
  long loc = gkyl_range_idx(&s->clocal_ext, idx_ghost);
  const double *b_ghost = gkyl_array_cfetch(s->bvar, loc);
  double *b_edge = gkyl_array_fetch(s->bvar_edge, loc);
  for (int k = 0; k < 3 * na; ++k) {
    b_edge[k] = 0.0;
  }
  struct gkyl_basis face_basis;
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&face_basis, cdim - 1, 1);
  }
  int node_lower[3] = {0, 0, 0}, node_upper[3] = {0, 0, 0};
  for (int t = 0; t < cdim - 1; ++t) {
    node_upper[t] = 1;
  }
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim > 1 ? cdim - 1 : 1, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    // the face of the ghost cell toward the boundary cell
    double z[3], z_face[3], modes[8], face_modes[4] = {1.0};
    z[dir] = idx_ghost[dir] < idx_skin[dir] ? 1.0 : -1.0;
    for (int t = 0, dt = 0; dt < cdim; ++dt) {
      if (dt != dir) {
        z_face[t] = gkyl_gauss_ordinates_2[node_iter.idx[t]];
        z[dt] = z_face[t++];
      }
    }
    s->cbasis.eval(z, modes);
    if (cdim > 1) {
      face_basis.eval(z_face, face_modes);
    }
    for (int k = 0; k < 3; ++k) {
      double val = 0.0;
      for (int m = 0; m < s->nc; ++m) {
        val += modes[m] * b_ghost[k * s->nc + m];
      }
      for (int a = 0; a < na; ++a) {
        b_edge[k * na + a] += face_modes[a] * val;
      }
    }
  }
}

// Ghost cell with the expansions of the boundary cell.
static void
ghost_copy(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  long loc_skin = gkyl_range_idx(&s->clocal_ext, idx_skin);
  long loc = gkyl_range_idx(&s->clocal_ext, idx_ghost);
  struct gkyl_array *arrs[4] = {s->fluid, s->u, s->xi, s->theta};
  for (int a = 0; a < 4; ++a) {
    memcpy(
      gkyl_array_fetch(arrs[a], loc), gkyl_array_cfetch(arrs[a], loc_skin),
      arrs[a]->ncomp * sizeof(double)
    );
  }
  for (int j = 0; j < s->nv; ++j) {
    memcpy(column_cell(s, idx_ghost, j), column_cell(s, idx_skin, j), 8 * s->np * sizeof(double));
  }
}

// Ghost cell of an absorbing wall: no distributions, and the mirror image of the fluid state, the
// flow, the thermal speed and theta of the boundary cell.
static void
ghost_mirror_empty(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  long loc_skin = gkyl_range_idx(&s->clocal_ext, idx_skin);
  long loc = gkyl_range_idx(&s->clocal_ext, idx_ghost);
  struct gkyl_array *arrs[4] = {s->fluid, s->u, s->xi, s->theta};
  for (int a = 0; a < 4; ++a) {
    const double *in = gkyl_array_cfetch(arrs[a], loc_skin);
    double *out = gkyl_array_fetch(arrs[a], loc);
    for (int c = 0; c < arrs[a]->ncomp / s->nc; ++c) {
      s->cbasis.flip_odd_sign(dir, &in[c * s->nc], &out[c * s->nc]);
    }
  }
  for (int j = 0; j < s->nv; ++j) {
    double *f = column_cell(s, idx_ghost, j);
    for (int k = 0; k < 8 * s->np; ++k) {
      f[k] = 0.0;
    }
  }
}

// Compare the outputs of two setups, the fluxes and the blend alone or with the rates: returns the
// largest difference of an output array over its largest magnitude, and sets whether every array
// is the same byte for byte and whether every output of new_out is finite.
static double
compare_outputs(
  const struct test_setup *ref, const struct test_setup *new_out, bool with_rates, bool *same_bytes,
  bool *finite
)
{
  const struct gkyl_array *arrs_ref[7] = {ref->flux,     ref->fluid_flux, ref->blend,
                                          ref->rate_f,   ref->rate_fluid, ref->cfl_f,
                                          ref->cfl_fluid};
  const struct gkyl_array *arrs_new[7] = {new_out->flux,     new_out->fluid_flux, new_out->blend,
                                          new_out->rate_f,   new_out->rate_fluid, new_out->cfl_f,
                                          new_out->cfl_fluid};
  double worst = 0.0;
  *same_bytes = true;
  *finite = true;
  for (int a = 0; a < (with_rates ? 7 : 3); ++a) {
    long num = arrs_ref[a]->size * arrs_ref[a]->ncomp;
    const double *val_ref = gkyl_array_cfetch(arrs_ref[a], 0);
    const double *val_new = gkyl_array_cfetch(arrs_new[a], 0);
    double mag = 0.0, diff = 0.0;
    for (long i = 0; i < num; ++i) {
      mag = fmax(mag, fabs(val_ref[i]));
      diff = fmax(diff, fabs(val_new[i] - val_ref[i]));
      *finite = *finite && isfinite(val_new[i]);
    }
    *same_bytes = *same_bytes && memcmp(val_ref, val_new, num * sizeof(double)) == 0;
    worst = fmax(worst, mag > 0.0 ? diff / mag : diff);
  }
  return worst;
}

// 14. A copy or an absorbing edge gives the fluxes and rates of the ghost cells of that edge: the
// expansions of the boundary cell (copy), or no distributions with the mirror image of the
// boundary cell's fluid state, flow, thermal speed and theta (absorbing). The run with the flux
// boundary conditions takes the field direction of the exterior side as an expansion over the
// face (here that of the ghost cells of the other run), and its ghost cells hold no state. With a
// position map a ghost cell has the Jacobian of its boundary cell.
static void
test_edge_ghost(int cdim, enum gkyl_dg_fluid_flux_bc type, evalf_t pmap)
{
  const int nx[3] = {3, 2, 2};
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bc[e] = type;
  }
  struct test_setup ref, edge;
  setup_cells_geom(&ref, cdim, 6, 6.0, nx, pmap, NULL, NULL, NULL);
  setup_cells_geom(&edge, cdim, 6, 6.0, nx, pmap, NULL, NULL, bc);
  srand(1921 + 10 * cdim + type);
  randomize_state(&ref);
  copy_state(&edge, &ref);
  for_edge_cells(&ref, type == GKYL_DG_FLUID_FLUX_BC_COPY ? ghost_copy : ghost_mirror_empty);
  for_edge_cells(&edge, ghost_b_edge);
  for_edge_cells(&edge, ghost_nan);
  advance(&ref);
  advance(&edge);
  bool same_bytes, finite;
  double diff = compare_outputs(&ref, &edge, true, &same_bytes, &finite);
  TEST_CHECK(finite && diff < 1e-12);
  TEST_MSG(
    "%dx type %d: finite %d, same bytes %d, largest relative difference %g", cdim, type, finite,
    same_bytes, diff
  );
  teardown(&ref);
  teardown(&edge);
}

static void
test_edge_copy(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge_ghost(cdim, GKYL_DG_FLUID_FLUX_BC_COPY, NULL);
    test_edge_ghost(cdim, GKYL_DG_FLUID_FLUX_BC_COPY, pmap_quadratic);
  }
}

static void
test_edge_absorb(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge_ghost(cdim, GKYL_DG_FLUID_FLUX_BC_ABSORB, NULL);
    test_edge_ghost(cdim, GKYL_DG_FLUID_FLUX_BC_ABSORB, pmap_quadratic);
  }
}

// A map whose Jacobian differs at every node of a cell.
static void
edge_map(double t, const double *xc, double *xp, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xc[0], y = cdim > 1 ? xc[1] : 0.3, z = cdim > 2 ? xc[2] : -0.2, amp = 0.05;
  xp[0] = x + amp * sin(2.0 * x + 0.5) * cos(y) * cos(z);
  if (cdim > 1) {
    xp[1] = y + amp * cos(1.5 * x) * sin(2.0 * y + 0.3) * cos(z);
  }
  if (cdim > 2) {
    xp[2] = z + amp * cos(x) * cos(y) * sin(2.0 * z - 0.4);
  }
}

// The Jacobian of the grid at the nodes of a configuration cell.
static void
cell_jacob(const struct test_setup *s, const int *conf_idx, double *jacob)
{
  const struct gkyl_dg_node_geom *ng = s->node_geom;
  const struct gkyl_dg_map_vol *vol_map =
    gkyl_array_cfetch(ng->vol_map, ng->map_stride * gkyl_range_idx(&s->clocal_ext, conf_idx));
  for (int q = 0; q < ng->num_vol_nodes; ++q) {
    jacob[q] = 1.0 / vol_map[q].rjac;
  }
}

// The stored blocks of one phase cell of a plasma whose blocks are a function of w alone: the
// expansion through the blocks times the Jacobian of the grid at the nodes of the cell.
static void
project_cell_jacob(const struct test_setup *s, const int *idx, wfunc_t fn, void *ctx, double *f)
{
  static const double gn[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  static const double gw[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556};
  int cdim = s->cdim, np = s->np;
  double xc[4], basis[64], jacob[8];
  gkyl_rect_grid_cell_center(&s->pgrid, idx, xc);
  cell_jacob(s, idx, jacob);
  double dw = s->pgrid.dx[cdim];
  for (int k = 0; k < 8 * np; ++k) {
    f[k] = 0.0;
  }
  int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    long q = gkyl_range_idx(&node_range, node_iter.idx);
    double z[4];
    for (int d = 0; d < cdim; ++d) {
      z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
    }
    for (int j = 0; j < 3; ++j) {
      z[cdim] = gn[j];
      double blocks[8];
      fn(xc[cdim] + 0.5 * dw * gn[j], ctx, blocks);
      s->pbasis.eval(z, basis);
      for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < np; ++k) {
          f[c * np + k] += gw[j] * jacob[q] * blocks[c] * basis[k];
        }
      }
    }
  }
}

// Blocks of a plasma that is the same in every cell.
static void
uniform_blocks(double w, void *ctx, double *blocks)
{
  double maxwellian = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);
  blocks[0] = maxwellian;
  blocks[1] = 1.1 * maxwellian;
  for (int c = 2; c < 8; ++c) {
    blocks[c] = 0.01 * (c - 1) * (1.0 + 0.3 * w) * maxwellian;
  }
}

// Fill the column of a configuration cell with the stored blocks of the uniform plasma.
static void
fill_uniform_column(struct test_setup *s, const int *conf_idx)
{
  int pidx[GKYL_MAX_DIM];
  gkyl_copy_int_arr(s->cdim, conf_idx, pidx);
  for (int j = 0; j < s->nv; ++j) {
    pidx[s->cdim] = s->plocal.lower[s->cdim] + j;
    project_cell_jacob(s, pidx, uniform_blocks, NULL, column_cell(s, conf_idx, j));
  }
}

static void
ghost_uniform(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  fill_uniform_column(s, idx_ghost);
}

// A uniform plasma on a mapped grid, in a uniform frame: the stored blocks of every cell are the
// blocks of the plasma times the Jacobian at the nodes of the cell.
static void
fill_uniform_plasma(struct test_setup *s)
{
  const double u[3] = {0.4, -0.2, 0.3}, b[3] = {0.6, 0.48, 0.64};
  set_uniform_frame(s, 1.3, u, 0.9, b, 1.1);
  gkyl_array_clear(s->f, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal);
  while (gkyl_range_iter_next(&iter)) {
    fill_uniform_column(s, iter.idx);
  }
}

// 15. On a mapped grid the exterior side of a copy edge is the plasma of the boundary cell on its
// opposite face: its blocks there over its Jacobian there. With a uniform plasma that is the
// plasma itself, so the fluxes of the edge are those of ghost cells that hold the uniform plasma
// with their own Jacobian.
static void
test_edge_copy_map_cdim(int cdim)
{
  const int nx[3] = {3, 2, 2};
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bc[e] = GKYL_DG_FLUID_FLUX_BC_COPY;
  }
  struct test_setup ref, edge;
  setup_cells_geom(&ref, cdim, 6, 6.0, nx, NULL, NULL, edge_map, NULL);
  setup_cells_geom(&edge, cdim, 6, 6.0, nx, NULL, NULL, edge_map, bc);
  fill_uniform_plasma(&ref);
  fill_uniform_plasma(&edge);
  for_edge_cells(&ref, ghost_uniform);
  for_edge_cells(&edge, ghost_b_edge);
  for_edge_cells(&edge, ghost_nan);

  // The Jacobian differs between the two faces of a boundary cell.
  double jacob[8], jacob_min = DBL_MAX, jacob_max = 0.0;
  cell_jacob(&edge, edge.clocal.lower, jacob);
  for (int q = 0; q < edge.nc; ++q) {
    jacob_min = fmin(jacob_min, jacob[q]);
    jacob_max = fmax(jacob_max, jacob[q]);
  }
  TEST_CHECK(jacob_max - jacob_min > 1e-3 * jacob_max);

  advance(&ref);
  advance(&edge);
  bool same_bytes, finite;
  double diff = compare_outputs(&ref, &edge, false, &same_bytes, &finite);
  double flux_mag = 0.0;
  const double *flux = gkyl_array_cfetch(edge.flux, 0);
  for (long i = 0; i < (long)(edge.flux->size * edge.flux->ncomp); ++i) {
    flux_mag = fmax(flux_mag, fabs(flux[i]));
  }
  TEST_CHECK(flux_mag > 0.1);
  TEST_CHECK(finite && diff < 1e-12);
  TEST_MSG("%dx: finite %d, largest relative difference %g", cdim, finite, diff);
  teardown(&ref);
  teardown(&edge);
}

static void
test_edge_copy_map(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge_copy_map_cdim(cdim);
  }
}

// 16. On a mapped grid the rate of a face of a copy or an absorbing edge takes the Jacobian of the
// boundary cell on the edge alone. In 1x, with a uniform frame, the rate of a face is the same
// speed times the area element and the larger reciprocal of the Jacobian of its two sides, so the
// rates of the edge faces follow from the rate of a face between two cells.
static void
test_edge_map_rate_type(enum gkyl_dg_fluid_flux_bc type)
{
  const int nx[3] = {4, 1, 1};
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bc[e] = type;
  }
  struct test_setup s;
  setup_cells_geom(&s, 1, 6, 6.0, nx, NULL, NULL, edge_map, bc);
  fill_uniform_plasma(&s);
  for_edge_cells(&s, ghost_b_edge);
  for_edge_cells(&s, ghost_nan);
  advance(&s);

  const struct gkyl_dg_node_geom *ng = s.node_geom;
  int lower = s.clocal.lower[0], upper = s.clocal.upper[0];
  // speed of a face between two cells
  int idx_mid = lower + 1;
  long loc_mid = gkyl_range_idx(&s.clocal_ext, &idx_mid);
  const struct gkyl_dg_map_face *map_mid =
    gkyl_dg_node_geom_face_map(ng->face_map, ng->map_stride, 1, 0, loc_mid);
  double rate_mid = ((const double *)gkyl_array_cfetch(s.rate_fluid, loc_mid))[0];
  double speed = rate_mid / (map_mid->area * fmax(map_mid->rjac[0], map_mid->rjac[1]));
  TEST_CHECK(speed > 0.0);
  // lower edge: the boundary cell is the upper side of its lower face; upper edge: the boundary
  // cell is the lower side of the lower face of the ghost cell
  int idx_face[2] = {lower, upper + 1}, side[2] = {1, 0};
  for (int e = 0; e < 2; ++e) {
    long loc = gkyl_range_idx(&s.clocal_ext, &idx_face[e]);
    const struct gkyl_dg_map_face *map =
      gkyl_dg_node_geom_face_map(ng->face_map, ng->map_stride, 1, 0, loc);
    double rate = ((const double *)gkyl_array_cfetch(s.rate_fluid, loc))[0];
    double expected = speed * map->area * map->rjac[side[e]];
    TEST_CHECK(fabs(map->rjac[0] - map->rjac[1]) > 1e-4 * map->rjac[0]);
    TEST_CHECK(fabs(rate - expected) < 1e-12 * expected);
    TEST_MSG("type %d edge %d: rate %.17g, expected %.17g", type, e, rate, expected);
  }
  teardown(&s);
}

static void
test_edge_map_rate(void)
{
  test_edge_map_rate_type(GKYL_DG_FLUID_FLUX_BC_COPY);
  test_edge_map_rate_type(GKYL_DG_FLUID_FLUX_BC_ABSORB);
}

// ---- Reflecting walls: the exterior side is the image of the boundary cell in the face frame.

// The direction of the walls of a test, and the sign of the component along it of the image of
// the field direction: -1 where the wall mirrors the field, +1 where the field goes through.
static int wall_dir = 0;
static double wall_b_sign = -1.0;

// Ghost cell of a wall of direction wall_dir with the image of the frame of its boundary cell: the
// mirror image of the density, the thermal speed, theta and the flow with its component along the
// normal reversed, and of the field direction with that component times wall_b_sign.
static void
ghost_wall_frame(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  if (dir != wall_dir) {
    return;
  }
  long loc_skin = gkyl_range_idx(&s->clocal_ext, idx_skin);
  long loc = gkyl_range_idx(&s->clocal_ext, idx_ghost);
  struct gkyl_array *arrs[5] = {s->fluid, s->u, s->xi, s->theta, s->bvar};
  for (int a = 0; a < 5; ++a) {
    const double *in = gkyl_array_cfetch(arrs[a], loc_skin);
    double *out = gkyl_array_fetch(arrs[a], loc);
    for (int c = 0; c < arrs[a]->ncomp / s->nc; ++c) {
      s->cbasis.flip_odd_sign(dir, &in[c * s->nc], &out[c * s->nc]);
      double sign = (a == 1 && c == dir) ? -1.0 : ((a == 4 && c == dir) ? wall_b_sign : 1.0);
      for (int k = 0; k < s->nc; ++k) {
        out[c * s->nc + k] *= sign;
      }
    }
  }
}

// Ghost cells of the walls of direction wall_dir with the image of the distributions of their
// boundary cells (gkyl_bc_pkpm_species_reflect, from the field direction of both).
static void
fill_wall_ghost_dist(struct test_setup *s)
{
  int num_ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < s->cdim; ++d) {
    num_ghost[d] = 1;
  }
  for (int e = 0; e < 2; ++e) {
    enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
    struct gkyl_range skin, ghost;
    gkyl_skin_ghost_ranges(&skin, &ghost, wall_dir, edge, &s->plocal_ext, num_ghost);
    struct gkyl_bc_pkpm_species_reflect *reflect =
      gkyl_bc_pkpm_species_reflect_inew(&(struct gkyl_bc_pkpm_species_reflect_inp){
        .dir = wall_dir,
        .edge = edge,
        .cdim = s->cdim,
        .phase_grid = &s->pgrid,
        .phase_basis = &s->pbasis,
        .phase_basis_on_dev = &s->pbasis,
        .conf_num_basis = s->nc,
        .num_blocks = 8,
        .skin_r = &skin,
        .ghost_r = &ghost,
        .phase_range_ext = &s->plocal_ext,
        .conf_range_ext = &s->clocal_ext,
        .use_gpu = false,
      });
    gkyl_bc_pkpm_species_reflect_advance(reflect, s->bvar, s->f);
    gkyl_bc_pkpm_species_reflect_release(reflect);
  }
}

static void
ghost_b_edge_wall(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  if (dir == wall_dir) {
    ghost_b_edge(s, dir, idx_skin, idx_ghost);
  }
}

static void
ghost_nan_wall(struct test_setup *s, int dir, const int *idx_skin, const int *idx_ghost)
{
  if (dir == wall_dir) {
    ghost_nan(s, dir, idx_skin, idx_ghost);
  }
}

// Clear the kinetic flux the exterior side of each face of the walls receives, which nothing
// reads: side 0 of the lower face of a boundary cell on the lower edge, side 1 of the lower face
// of the ghost cell beyond the upper edge.
static void
clear_wall_exterior_flux(struct test_setup *s)
{
  int nflux = 8 * s->nk;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->plocal);
  while (gkyl_range_iter_next(&iter)) {
    int idx[GKYL_MAX_DIM];
    gkyl_copy_int_arr(s->pdim, iter.idx, idx);
    if (iter.idx[wall_dir] == s->plocal.lower[wall_dir]) {
      double *flux = gkyl_array_fetch(s->flux, gkyl_range_idx(&s->plocal_ext, idx));
      for (int m = 0; m < nflux; ++m) {
        flux[2 * wall_dir * nflux + m] = 0.0;
      }
    }
    if (iter.idx[wall_dir] == s->plocal.upper[wall_dir]) {
      idx[wall_dir] += 1;
      double *flux = gkyl_array_fetch(s->flux, gkyl_range_idx(&s->plocal_ext, idx));
      for (int m = 0; m < nflux; ++m) {
        flux[(2 * wall_dir + 1) * nflux + m] = 0.0;
      }
    }
  }
}

// Largest fluid mass flux through the faces of the walls of direction wall_dir, and the largest
// fluid flux of any component there.
static void
wall_mass_flux(const struct test_setup *s, double *mass, double *size)
{
  *mass = *size = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->clocal);
  while (gkyl_range_iter_next(&iter)) {
    for (int e = 0; e < 2; ++e) {
      int idx[GKYL_MAX_DIM];
      gkyl_copy_int_arr(s->cdim, iter.idx, idx);
      if (iter.idx[wall_dir] != (e == 0 ? s->clocal.lower[wall_dir] : s->clocal.upper[wall_dir])) {
        continue;
      }
      idx[wall_dir] += e; // the face is the lower face of the upper one of the two cells
      const double *flux = gkyl_array_cfetch(s->fluid_flux, gkyl_range_idx(&s->clocal_ext, idx));
      for (int m = 0; m < 5; ++m) {
        for (int a = 0; a < s->na; ++a) {
          double val = fabs(flux[(wall_dir * 5 + m) * s->na + a]);
          *size = fmax(*size, val);
          if (m == 0) {
            *mass = fmax(*mass, val);
          }
        }
      }
    }
  }
}

// 17. A reflecting edge gives the fluxes and rates of ghost cells that hold the image of the
// boundary cells, where that image is exact: a wall that mirrors the field (the field direction of
// the image is the reflection of that of the boundary cell, at any angle and varying in space), and
// a field along the normal that goes through the wall, where the image reverses w. The ghost
// cells of the run with the reflecting edges hold no state, and no mass crosses the walls.
static void
test_edge_wall_image(int cdim, int dir, bool through)
{
  const int nx[3] = {3, 2, 2};
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  bc[dir] = bc[dir + cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  wall_dir = dir;
  wall_b_sign = through ? 1.0 : -1.0;
  struct test_setup ref, edge;
  setup_cells_geom(&ref, cdim, 6, 6.0, nx, NULL, NULL, NULL, NULL);
  setup_cells_geom(&edge, cdim, 6, 6.0, nx, NULL, NULL, NULL, bc);
  srand(2718 + 10 * cdim + dir + (through ? 100 : 0));
  randomize_state(&ref);
  if (through) {
    // a field along the normal, and vector blocks across it
    double c0 = sqrt(pow(2.0, cdim));
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &ref.clocal_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *bl = gkyl_array_fetch(ref.bvar, gkyl_range_idx(&ref.clocal_ext, iter.idx));
      for (int k = 0; k < 3 * ref.nc; ++k) {
        bl[k] = 0.0;
      }
      bl[dir * ref.nc] = c0;
    }
    gkyl_range_iter_init(&iter, &ref.plocal_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *f = gkyl_array_fetch(ref.f, gkyl_range_idx(&ref.plocal_ext, iter.idx));
      for (int k = 0; k < ref.np; ++k) {
        f[(2 + dir) * ref.np + k] = f[(5 + dir) * ref.np + k] = 0.0;
      }
    }
  }
  for_edge_cells(&ref, ghost_wall_frame);
  fill_wall_ghost_dist(&ref);
  copy_state(&edge, &ref);
  for_edge_cells(&edge, ghost_b_edge_wall);
  for_edge_cells(&edge, ghost_nan_wall);
  advance(&ref);
  advance(&edge);
  clear_wall_exterior_flux(&ref);
  clear_wall_exterior_flux(&edge);
  bool same_bytes, finite;
  double diff = compare_outputs(&ref, &edge, true, &same_bytes, &finite);
  TEST_CHECK(finite && diff < 1e-11);
  TEST_MSG(
    "%dx dir %d through %d: finite %d, largest relative difference %g", cdim, dir, through, finite,
    diff
  );
  double mass, size;
  wall_mass_flux(&edge, &mass, &size);
  TEST_CHECK(size > 0.1 && mass < 1e-12 * size);
  TEST_MSG(
    "%dx dir %d through %d: mass flux %g, largest fluid flux %g", cdim, dir, through, mass, size
  );
  teardown(&ref);
  teardown(&edge);
}

static void
test_edge_wall(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int dir = 0; dir < cdim; ++dir) {
      test_edge_wall_image(cdim, dir, false);
      test_edge_wall_image(cdim, dir, true);
    }
  }
}

// 18. A wall the field goes through at an angle, with a field direction beyond it that differs
// from that of the boundary cell (an external field through a conductor, plus the image of the
// evolved field): the image reverses w. The blocks are random, their vector blocks not across the
// field. With a uniform frame no mass crosses any face of the wall, with or without a flow along
// the normal (un). Without one the face flux is the remap flux alone (no blend), and its energy
// flux is the flow along the wall times the momentum flux: the face frame moves along the wall
// with the flow, and in it the wall returns the energy it receives.
static void
test_edge_wall_oblique_cdim(int cdim, int dir, double un)
{
  const int nx[3] = {3, 2, 2};
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  bc[dir] = bc[dir + cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  wall_dir = dir;
  struct test_setup s;
  setup_cells_geom(&s, cdim, 8, 6.0, nx, NULL, NULL, NULL, bc);
  srand(1618 + 10 * cdim + dir);
  randomize_f(&s);
  // uniform frame: a flow with a part along the normal and a part along the wall, a field at an
  // angle to the wall
  double u[3] = {0.3, -0.2, 0.25}, b[3] = {0.5, 0.6, -0.4}, b_ext[3] = {0.4, -0.3, 0.7};
  u[dir] = un;
  double b_mag = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  double b_ext_mag = sqrt(b_ext[0] * b_ext[0] + b_ext[1] * b_ext[1] + b_ext[2] * b_ext[2]);
  for (int k = 0; k < 3; ++k) {
    b[k] /= b_mag;
    b_ext[k] /= b_ext_mag;
  }
  // the field goes through: the components along the normal have the same sign
  b_ext[dir] = fabs(b_ext[dir]) * (b[dir] > 0.0 ? 1.0 : -1.0);
  set_uniform_frame(&s, 1.3, u, 0.9, b, 1.1);
  // the field direction beyond the walls, the same vector at every point of a face
  double face_c0 = sqrt(pow(2.0, cdim - 1));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *b_edge = gkyl_array_fetch(s.bvar_edge, gkyl_range_idx(&s.clocal_ext, iter.idx));
    for (int k = 0; k < 3; ++k) {
      b_edge[k * s.na] = face_c0 * b_ext[k];
    }
  }
  for_edge_cells(&s, ghost_nan_wall);
  advance(&s);

  double u_wall[3] = {u[0], u[1], u[2]};
  u_wall[dir] = 0.0;
  double worst_mass = 0.0, worst_energy = 0.0, size = 0.0, size_energy = 0.0, blend_max = 0.0;
  gkyl_range_iter_init(&iter, &s.clocal);
  while (gkyl_range_iter_next(&iter)) {
    for (int e = 0; e < 2; ++e) {
      int idx[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx);
      if (iter.idx[dir] != (e == 0 ? s.clocal.lower[dir] : s.clocal.upper[dir])) {
        continue;
      }
      idx[dir] += e;
      long loc = gkyl_range_idx(&s.clocal_ext, idx);
      const double *flux = &((const double *)gkyl_array_cfetch(s.fluid_flux, loc))[dir * 5 * s.na];
      blend_max = fmax(blend_max, ((const double *)gkyl_array_cfetch(s.blend, loc))[dir]);
      for (int a = 0; a < s.na; ++a) {
        double work = 0.0;
        for (int k = 0; k < 3; ++k) {
          work += u_wall[k] * flux[(1 + k) * s.na + a];
          size = fmax(size, fabs(flux[(1 + k) * s.na + a]));
        }
        worst_mass = fmax(worst_mass, fabs(flux[a]));
        worst_energy = fmax(worst_energy, fabs(flux[4 * s.na + a] - work));
        size_energy = fmax(size_energy, fabs(flux[4 * s.na + a]));
      }
    }
  }
  TEST_CHECK(size > 0.1 && size_energy > 0.1 && worst_mass < 1e-12 * size);
  TEST_MSG("%dx dir %d un %g: mass flux %g, momentum flux %g", cdim, dir, un, worst_mass, size);
  if (un == 0.0) {
    TEST_CHECK(blend_max == 0.0 && worst_energy < 1e-12 * size);
    TEST_MSG(
      "%dx dir %d: blend %g, energy flux %g differs from the work of the flow along the wall by %g",
      cdim, dir, blend_max, size_energy, worst_energy
    );
  } else {
    TEST_CHECK(blend_max > 0.0);
  }
  teardown(&s);
}

static void
test_edge_wall_oblique(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int dir = 0; dir < cdim; ++dir) {
      test_edge_wall_oblique_cdim(cdim, dir, 0.0);
      test_edge_wall_oblique_cdim(cdim, dir, 0.35);
    }
  }
}

TEST_LIST = {
  {"test_identity_1x", test_identity_1x},
  {"test_identity_2x", test_identity_2x},
  {"test_identity_3x", test_identity_3x},
  {"test_steady_dilation", test_steady_dilation},
  {"test_steady_shift", test_steady_shift},
  {"test_moments", test_moments},
  {"test_moments_vmap", test_moments_vmap},
  {"test_reflecting_wall", test_reflecting_wall},
  {"test_disjoint_beams", test_disjoint_beams},
  {"test_axis_all", test_axis_all},
  {"test_uniform_pressure", test_uniform_pressure},
  {"test_rate_larger_face", test_rate_larger_face},
  {"test_rate_decomposition", test_rate_decomposition_all},
  {"test_rate_narrower_cell", test_rate_narrower_cell},
  {"test_edge_copy", test_edge_copy},
  {"test_edge_absorb", test_edge_absorb},
  {"test_edge_copy_map", test_edge_copy_map},
  {"test_edge_map_rate", test_edge_map_rate},
  {"test_edge_wall", test_edge_wall},
  {"test_edge_wall_oblique", test_edge_wall_oblique},
  {"test_interval_kernel", test_interval_kernel},
  {"test_label_kernel", test_label_kernel},
  {"test_face_frame_kernels", test_face_frame_kernels},
#ifdef GKYL_HAVE_CUDA
  {"test_device_1x", test_device_1x},
  {"test_device_2x", test_device_2x},
  {"test_device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
