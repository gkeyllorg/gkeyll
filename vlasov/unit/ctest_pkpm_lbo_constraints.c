// The collision operator of the thermal-velocity normalized PKPM solver: the conservative LBO
// in the configuration-nodal form (drag and diffusion of every block, the G source
// 2 nu vth^2 F - 2 nu G, the first-harmonic couplings) with the primitive moments of
// gkyl_pkpm_lbo_moms at the nodes. The moments [M0, M1, M2 + 2 M0_G] of its right-hand side
// vanish cell by cell to round-off for an anisotropic, non-Maxwellian F and G with a varying
// collisionality, and the w-moments of its first-harmonic part obey their relaxation
// identities. Both are checked on a uniform velocity grid and on velocity cells of unequal width
// (a continuous velocity map, linear in each cell), where the distributions are stored with the
// velocity Jacobian of their cell.
#include <math.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_dg_updater_moment_pkpm.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

struct lbo_ctx {
  int cdim;
  double nu_amp; // relative amplitude of the collisionality variation
  bool stretched; // velocity cells of unequal width (the identity map otherwise)
  double wmax; // largest velocity of the grid
};

// The velocity of a computational coordinate: the identity, or a map with cells narrowest at
// zero, w = zeta (0.4 + 0.6 |zeta| / wmax).
static double
vel_coord(const struct lbo_ctx *c, double zeta)
{
  return c->stretched ? zeta * (0.4 + 0.6 * fabs(zeta) / c->wmax) : zeta;
}

static void
eval_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  vp[0] = vel_coord(ctx, zc[0]);
}

// The velocity map of the normalized velocity on the velocity grid of a test.
static struct gkyl_vlasov_velocity_map *
make_vel_map(struct lbo_ctx *c, const struct gkyl_rect_grid *vgrid, const struct gkyl_range *vlocal)
{
  struct gkyl_basis vbasis;
  gkyl_cart_modal_serendip(&vbasis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = c->stretched ? eval_vmap : 0, .ctx = c},
  };
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(vgrid, vlocal, &vbasis, inp_vmap, false, false);
  TEST_CHECK(vel_map->is_identity == !c->stretched);
  return vel_map;
}

// The stored distributions: the projected ones times the velocity Jacobian of their cell.
static void
scale_by_vel_jacobian(
  const struct gkyl_vlasov_velocity_map *vel_map, int cdim, const struct gkyl_range *vlocal,
  const struct gkyl_range *plocal, struct gkyl_array *f
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, plocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *jacob_d =
      gkyl_array_cfetch(vel_map->jacob_vel, gkyl_range_idx(vlocal, &iter.idx[cdim]));
    double *f_d = gkyl_array_fetch(f, gkyl_range_idx(plocal, iter.idx));
    for (int i = 0; i < f->ncomp; ++i) {
      f_d[i] *= jacob_d[0];
    }
  }
}

// A two-stream, anisotropic state with M0(F) = 1: F a weighted pair of shifted Gaussians,
// G = theta(x) F with theta != 1 (perpendicular temperature differs from the parallel one).
static void
eval_f(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct lbo_ctx *c = ctx;
  double x = xn[0], w = vel_coord(c, xn[c->cdim]);
  double a = 0.7 + 0.2 * sin(M_PI * x), s1 = 0.8, s2 = 1.3;
  double F = a * exp(-0.5 * (w - 0.6) * (w - 0.6) / (s1 * s1)) / (s1 * sqrt(2.0 * M_PI)) +
             (1.0 - a) * exp(-0.5 * (w + 1.1) * (w + 1.1) / (s2 * s2)) / (s2 * sqrt(2.0 * M_PI));
  double theta = 0.6 + 0.3 * cos(M_PI * x);
  fout[0] = F;
  fout[1] = theta * F;
}

static void
eval_nu(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct lbo_ctx *c = ctx;
  fout[0] = 1.0 + c->nu_amp * sin(M_PI * xn[0]);
}

static void
test_lbo_constraints(int cdim, double nu_amp, bool stretched)
{
  // The velocity domain holds the tails of the state to below round-off, so the boundary terms
  // of the operator do not enter the moments.
  double wmax = 12.0;
  struct lbo_ctx ctx = {.cdim = cdim, .nu_amp = nu_amp, .stretched = stretched, .wmax = wmax};
  double lower[4] = {-1.0, -1.0, -1.0, 0.0}, upper[4] = {1.0, 1.0, 1.0, 0.0};
  int cells[4] = {4, 3, 2, 0}, ghost[4] = {1, 1, 1, 0};
  lower[cdim] = -wmax;
  upper[cdim] = wmax;
  cells[cdim] = 48;
  ghost[cdim] = 0;
  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, cdim + 1, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, 1, &lower[cdim], &upper[cdim], &cells[cdim]);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  struct gkyl_range clocal, clocal_ext, plocal, plocal_ext, vlocal, vlocal_ext;
  gkyl_create_grid_ranges(&cgrid, ghost, &clocal_ext, &clocal);
  gkyl_create_grid_ranges(&pgrid, ghost, &plocal_ext, &plocal);
  gkyl_create_grid_ranges(&vgrid, &ghost[cdim], &vlocal_ext, &vlocal);
  struct gkyl_vlasov_velocity_map *vel_map = make_vel_map(&ctx, &vgrid, &vlocal);
  int nc = cbasis.num_basis, np = pbasis.num_basis;

  // eight blocks [F, G, M0_perp, N_perp]; the LBO acts on [F, G] (the first harmonic is zero here)
  struct gkyl_array *f = mkarr(8 * np, plocal_ext.volume), *rhs = mkarr(8 * np, plocal_ext.volume);
  gkyl_array_clear(f, 0.0);
  struct gkyl_array *cflrate = mkarr(1, plocal_ext.volume);
  struct gkyl_array *nu = mkarr(nc, clocal_ext.volume);
  struct gkyl_array *nmoms = mkarr(7 * nc, clocal_ext.volume),
                    *rhs_moms = mkarr(7 * nc, clocal_ext.volume);
  // the configuration-nodal form of the distributions, of the right-hand side and of nu, and the
  // primitive moments [u_par, vth^2] at the nodes
  struct gkyl_array *fnodal = mkarr(8 * np, plocal_ext.volume);
  struct gkyl_array *rhs_nodal = mkarr(8 * np, plocal_ext.volume);
  struct gkyl_array *nu_nodal = mkarr(nc, clocal_ext.volume);
  struct gkyl_array *prim = mkarr(2 * nc, clocal_ext.volume);

  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&pgrid, &pbasis, 8, 2, eval_f, &ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, &plocal_ext, f);
  gkyl_proj_on_basis_release(proj);
  scale_by_vel_jacobian(vel_map, cdim, &vlocal, &plocal, f);
  proj = gkyl_proj_on_basis_new(&cgrid, &cbasis, 8, 1, eval_nu, &ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, &clocal_ext, nu);
  gkyl_proj_on_basis_release(proj);

  // Constraint moments [M0, M2, M0_G, M1, mu] of the normalized distributions (mass 1) and the
  // primitive moments [u_par, vth^2] at the nodes.
  struct gkyl_dg_updater_moment *mcalc =
    gkyl_dg_updater_moment_pkpm_inew(&(struct gkyl_dg_updater_moment_pkpm_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &clocal_ext,
      .vel_range = &vlocal,
      .vel_map = vel_map,
      .mass = 1.0,
      .mom_set = GKYL_MOM_PKPM_CONSTRAINT,
      .use_gpu = false,
    });
  gkyl_array_clear(nmoms, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc, &plocal, &clocal, f, nmoms);
  struct gkyl_dg_conf_nodal *conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_phase_to_nodal(conf_nodal, &plocal, f, fnodal);
  gkyl_dg_conf_nodal_conf_to_nodal(conf_nodal, &clocal, nu, nu_nodal);
  struct gkyl_pkpm_lbo_moms *pcalc = gkyl_pkpm_lbo_moms_inew(&(struct gkyl_pkpm_lbo_moms_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_map,
    .use_gpu = false,
  });
  gkyl_pkpm_lbo_moms_advance(pcalc, &clocal, &plocal, nmoms, fnodal, prim);

  struct gkyl_dg_updater_lbo_pkpm_nodal *lbo =
    gkyl_dg_updater_lbo_pkpm_nodal_inew(&(struct gkyl_dg_updater_lbo_pkpm_nodal_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &clocal,
      .vel_range = &vlocal,
      .vel_map = vel_map,
      .nu = nu_nodal,
      .prim_moms = prim,
      .use_gpu = false,
    });
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(rhs_nodal, 0.0);
  gkyl_array_clear(cflrate, 0.0);
  gkyl_dg_updater_lbo_pkpm_nodal_advance(lbo, &plocal, fnodal, cflrate, rhs_nodal);
  gkyl_dg_conf_nodal_phase_to_modal_accumulate(conf_nodal, &plocal, rhs_nodal, rhs);

  gkyl_array_clear(rhs_moms, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc, &plocal, &clocal, rhs, rhs_moms);

  // The operator is active: the second moment of F and the zeroth of G change at a rate
  // comparable to nu; their weighted sum and the lower moments do not.
  double scale = 0.0, err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &clocal);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&clocal_ext, iter.idx);
    const double *m = gkyl_array_cfetch(rhs_moms, loc);
    for (int k = 0; k < nc; ++k) {
      scale = fmax(scale, fmax(fabs(m[nc + k]), fabs(m[2 * nc + k])));
      err = fmax(err, fabs(m[k]));
      err = fmax(err, fabs(m[3 * nc + k]));
      err = fmax(err, fabs(m[nc + k] + 2.0 * m[2 * nc + k]));
    }
  }
  TEST_CHECK(scale > 0.1);
  TEST_MSG("cdim=%d: the collision operator is inactive (scale %g)", cdim, scale);
  TEST_CHECK(err < 1e-11 * scale);
  TEST_MSG(
    "cdim=%d nu_amp=%g: constraint moments of the LBO right-hand side %g (scale %g)", cdim, nu_amp,
    err, scale
  );

  gkyl_dg_updater_lbo_pkpm_nodal_release(lbo);
  gkyl_pkpm_lbo_moms_release(pcalc);
  gkyl_dg_conf_nodal_release(conf_nodal);
  gkyl_dg_updater_moment_pkpm_release(mcalc);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(prim);
  gkyl_array_release(nu_nodal);
  gkyl_array_release(rhs_nodal);
  gkyl_array_release(fnodal);
  gkyl_array_release(rhs_moms);
  gkyl_array_release(nmoms);
  gkyl_array_release(nu);
  gkyl_array_release(cflrate);
  gkyl_array_release(rhs);
  gkyl_array_release(f);
}

// The moments of the update [M0, M2, M0_G, M1, mu (3), M3, M1_G, m1 (3), m2/2 + n0 (3)] of fin
// into mom_flux, and those of fin without its M0_perp blocks into mom_flux_n (their last three
// are then n0 = int N_perp dw alone); buffer is a phase-space array of the size of fin.
static void
calc_flux_moms(
  struct gkyl_dg_updater_moment *mcalc_flux, int num_phase_basis,
  const struct gkyl_range *phase_range, const struct gkyl_range *conf_range,
  const struct gkyl_array *fin, struct gkyl_array *buffer, struct gkyl_array *mom_flux,
  struct gkyl_array *mom_flux_n
)
{
  gkyl_array_clear(mom_flux, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc_flux, phase_range, conf_range, fin, mom_flux);
  gkyl_array_copy(buffer, fin);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    double *buffer_d = gkyl_array_fetch(buffer, gkyl_range_idx(phase_range, iter.idx));
    for (int k = 2 * num_phase_basis; k < 5 * num_phase_basis; ++k) {
      buffer_d[k] = 0.0;
    }
  }
  gkyl_array_clear(mom_flux_n, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc_flux, phase_range, conf_range, buffer, mom_flux_n);
}

// A normalized Maxwellian (F = G, so u_par = 0 and vth^2 = 1 up to the projection) carrying
// a first harmonic with int M0_perp dw = 0 (odd in w): M0 = (a w + b w^3) F per component,
// N = 2 M0 + c w F.
static void
eval_f_harm(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct lbo_ctx *c = ctx;
  double x = xn[0], w = vel_coord(c, xn[c->cdim]);
  double F = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);
  double a[3] = {0.3 + 0.1 * cos(M_PI * x), -0.2, 0.0}, b[3] = {0.05, 0.1 * sin(M_PI * x), 0.0};
  double cn[3] = {0.4, -0.1 + 0.05 * cos(M_PI * x), 0.0};
  fout[0] = F;
  fout[1] = F;
  for (int d = 0; d < 3; ++d) {
    double M = (a[d] * w + b[d] * w * w * w) * F;
    fout[2 + d] = M;
    fout[5 + d] = 2.0 * M + cn[d] * w * F;
  }
}

// The first-harmonic part of the operator: C[M0] = -nu M0 + C_par[M0],
// C[N] = 4 nu vth^2 M0 - 3 nu N + C_par[N]. Its w-moments obey, with nu a weak product,
//   int C[M0] = -nu int M0 = 0,  int w C[M0] = -2 nu int w M0,  int C[N] = -3 nu int N,
//   d/dt q_perp = -3 nu q_perp,  q_perp = int (w^2/2 M0 + N),
// for int M0 = 0, u_par = 0 and negligible tails (the boundary flux terms).
static void
test_lbo_first_harmonic(int cdim, double nu_amp, bool stretched)
{
  double wmax = 12.0;
  struct lbo_ctx ctx = {.cdim = cdim, .nu_amp = nu_amp, .stretched = stretched, .wmax = wmax};
  double lower[4] = {-1.0, -1.0, -1.0, 0.0}, upper[4] = {1.0, 1.0, 1.0, 0.0};
  int cells[4] = {4, 3, 2, 0}, ghost[4] = {1, 1, 1, 0};
  lower[cdim] = -wmax;
  upper[cdim] = wmax;
  cells[cdim] = 48;
  ghost[cdim] = 0;
  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, cdim + 1, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, 1, &lower[cdim], &upper[cdim], &cells[cdim]);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  struct gkyl_range clocal, clocal_ext, plocal, plocal_ext, vlocal, vlocal_ext;
  gkyl_create_grid_ranges(&cgrid, ghost, &clocal_ext, &clocal);
  gkyl_create_grid_ranges(&pgrid, ghost, &plocal_ext, &plocal);
  gkyl_create_grid_ranges(&vgrid, &ghost[cdim], &vlocal_ext, &vlocal);
  struct gkyl_vlasov_velocity_map *vel_map = make_vel_map(&ctx, &vgrid, &vlocal);
  int nc = cbasis.num_basis, np = pbasis.num_basis;

  struct gkyl_array *f = mkarr(8 * np, plocal_ext.volume), *rhs = mkarr(8 * np, plocal_ext.volume);
  struct gkyl_array *cflrate = mkarr(1, plocal_ext.volume);
  struct gkyl_array *nu = mkarr(nc, clocal_ext.volume);
  struct gkyl_array *nmoms = mkarr(7 * nc, clocal_ext.volume),
                    *rhs_moms = mkarr(7 * nc, clocal_ext.volume);
  // the configuration-nodal form of the distributions, of the right-hand side and of nu, and the
  // primitive moments [u_par, vth^2] at the nodes
  struct gkyl_array *fnodal = mkarr(8 * np, plocal_ext.volume);
  struct gkyl_array *rhs_nodal = mkarr(8 * np, plocal_ext.volume);
  struct gkyl_array *nu_nodal = mkarr(nc, clocal_ext.volume);
  struct gkyl_array *prim = mkarr(2 * nc, clocal_ext.volume);
  // nu times the moments of the state: [int w M0 (3), int N (3), q_perp (3)]
  struct gkyl_array *nu_moms = mkarr(9 * nc, clocal_ext.volume),
                    *moms = mkarr(9 * nc, clocal_ext.volume);
  // flux moments of the state and of the right-hand side, with and without the M0_perp blocks
  struct gkyl_array *nmoms_flux = mkarr(15 * nc, clocal_ext.volume),
                    *nmoms_flux_n = mkarr(15 * nc, clocal_ext.volume);
  struct gkyl_array *rhs_moms_flux = mkarr(15 * nc, clocal_ext.volume),
                    *rhs_moms_flux_n = mkarr(15 * nc, clocal_ext.volume);
  struct gkyl_array *buffer = mkarr(8 * np, plocal_ext.volume);

  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&pgrid, &pbasis, 8, 8, eval_f_harm, &ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, &plocal_ext, f);
  gkyl_proj_on_basis_release(proj);
  scale_by_vel_jacobian(vel_map, cdim, &vlocal, &plocal, f);
  proj = gkyl_proj_on_basis_new(&cgrid, &cbasis, 8, 1, eval_nu, &ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, &clocal_ext, nu);
  gkyl_proj_on_basis_release(proj);

  struct gkyl_dg_updater_moment *mcalc =
    gkyl_dg_updater_moment_pkpm_inew(&(struct gkyl_dg_updater_moment_pkpm_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &clocal_ext,
      .vel_range = &vlocal,
      .vel_map = vel_map,
      .mass = 1.0,
      .mom_set = GKYL_MOM_PKPM_CONSTRAINT,
      .use_gpu = false,
    });
  struct gkyl_dg_updater_moment *mcalc_flux =
    gkyl_dg_updater_moment_pkpm_inew(&(struct gkyl_dg_updater_moment_pkpm_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &clocal_ext,
      .vel_range = &vlocal,
      .vel_map = vel_map,
      .mass = 1.0,
      .mom_set = GKYL_MOM_PKPM_UPDATE,
      .use_gpu = false,
    });
  gkyl_array_clear(nmoms, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc, &plocal, &clocal, f, nmoms);
  calc_flux_moms(mcalc_flux, np, &plocal, &clocal, f, buffer, nmoms_flux, nmoms_flux_n);
  struct gkyl_dg_conf_nodal *conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_phase_to_nodal(conf_nodal, &plocal, f, fnodal);
  gkyl_dg_conf_nodal_conf_to_nodal(conf_nodal, &clocal, nu, nu_nodal);
  struct gkyl_pkpm_lbo_moms *pcalc = gkyl_pkpm_lbo_moms_inew(&(struct gkyl_pkpm_lbo_moms_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_map,
    .use_gpu = false,
  });
  gkyl_pkpm_lbo_moms_advance(pcalc, &clocal, &plocal, nmoms, fnodal, prim);

  struct gkyl_dg_updater_lbo_pkpm_nodal *lbo =
    gkyl_dg_updater_lbo_pkpm_nodal_inew(&(struct gkyl_dg_updater_lbo_pkpm_nodal_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &clocal,
      .vel_range = &vlocal,
      .vel_map = vel_map,
      .nu = nu_nodal,
      .prim_moms = prim,
      .use_gpu = false,
    });
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(rhs_nodal, 0.0);
  gkyl_array_clear(cflrate, 0.0);
  gkyl_dg_updater_lbo_pkpm_nodal_advance(lbo, &plocal, fnodal, cflrate, rhs_nodal);
  gkyl_dg_conf_nodal_phase_to_modal_accumulate(conf_nodal, &plocal, rhs_nodal, rhs);
  gkyl_array_clear(rhs_moms, 0.0);
  gkyl_dg_updater_moment_pkpm_advance(mcalc, &plocal, &clocal, rhs, rhs_moms);
  calc_flux_moms(mcalc_flux, np, &plocal, &clocal, rhs, buffer, rhs_moms_flux, rhs_moms_flux_n);

  // Moments of the state (int M0_perp dw at 4, int w M0_perp dw at 9 and q_perp = int (w^2/2)
  // M0_perp dw + int N_perp dw at 12 of the moments of the update, three components each) and
  // their weak products with nu.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &clocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&clocal_ext, iter.idx);
    const double *nm_flux = gkyl_array_cfetch(nmoms_flux, loc);
    const double *nm_flux_n = gkyl_array_cfetch(nmoms_flux_n, loc);
    double *m = gkyl_array_fetch(moms, loc);
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < nc; ++k) {
        m[d * nc + k] = nm_flux[(9 + d) * nc + k];
        m[(3 + d) * nc + k] = nm_flux_n[(12 + d) * nc + k];
        m[(6 + d) * nc + k] = nm_flux[(12 + d) * nc + k];
      }
    }
  }
  for (int s = 0; s < 9; ++s) {
    gkyl_dg_mul_op(&cbasis, s, nu_moms, s, moms, 0, nu);
  }

  double scale = 0.0, err_int = 0.0, err_w = 0.0, err_n = 0.0, err_q = 0.0;
  gkyl_range_iter_init(&iter, &clocal);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&clocal_ext, iter.idx);
    const double *r = gkyl_array_cfetch(rhs_moms, loc);
    const double *r_flux = gkyl_array_cfetch(rhs_moms_flux, loc);
    const double *r_flux_n = gkyl_array_cfetch(rhs_moms_flux_n, loc);
    const double *nm = gkyl_array_cfetch(nu_moms, loc);
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < nc; ++k) {
        scale = fmax(scale, fabs(r_flux[(9 + d) * nc + k]));
        err_int = fmax(err_int, fabs(r[(4 + d) * nc + k]));
        err_w = fmax(err_w, fabs(r_flux[(9 + d) * nc + k] + 2.0 * nm[d * nc + k]));
        err_n = fmax(err_n, fabs(r_flux_n[(12 + d) * nc + k] + 3.0 * nm[(3 + d) * nc + k]));
        err_q = fmax(err_q, fabs(r_flux[(12 + d) * nc + k] + 3.0 * nm[(6 + d) * nc + k]));
      }
    }
  }
  TEST_CHECK(scale > 0.1);
  TEST_MSG("cdim=%d: the first-harmonic operator is inactive (scale %g)", cdim, scale);
  TEST_CHECK(err_int < 1e-13 * scale);
  TEST_MSG("cdim=%d nu_amp=%g: int C[M0] dw = %g (scale %g)", cdim, nu_amp, err_int, scale);
  TEST_CHECK(err_w < 1e-12 * scale);
  TEST_MSG("cdim=%d nu_amp=%g: int w C[M0] dw + 2 nu int w M0 = %g", cdim, nu_amp, err_w);
  TEST_CHECK(err_n < 1e-12 * scale);
  TEST_MSG("cdim=%d nu_amp=%g: int C[N] dw + 3 nu int N = %g", cdim, nu_amp, err_n);
  TEST_CHECK(err_q < 1e-12 * scale);
  TEST_MSG("cdim=%d nu_amp=%g: d/dt q_perp + 3 nu q_perp = %g", cdim, nu_amp, err_q);

  gkyl_dg_updater_lbo_pkpm_nodal_release(lbo);
  gkyl_pkpm_lbo_moms_release(pcalc);
  gkyl_dg_conf_nodal_release(conf_nodal);
  gkyl_dg_updater_moment_pkpm_release(mcalc);
  gkyl_dg_updater_moment_pkpm_release(mcalc_flux);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(buffer);
  gkyl_array_release(nmoms_flux);
  gkyl_array_release(nmoms_flux_n);
  gkyl_array_release(rhs_moms_flux);
  gkyl_array_release(rhs_moms_flux_n);
  gkyl_array_release(moms);
  gkyl_array_release(nu_moms);
  gkyl_array_release(prim);
  gkyl_array_release(nu_nodal);
  gkyl_array_release(rhs_nodal);
  gkyl_array_release(fnodal);
  gkyl_array_release(rhs_moms);
  gkyl_array_release(nmoms);
  gkyl_array_release(nu);
  gkyl_array_release(cflrate);
  gkyl_array_release(rhs);
  gkyl_array_release(f);
}

static void
test_lbo_constraints_1x(void)
{
  test_lbo_constraints(1, 0.0, false);
  test_lbo_constraints(1, 0.5, false);
}

static void
test_lbo_constraints_2x(void)
{
  test_lbo_constraints(2, 0.0, false);
  test_lbo_constraints(2, 0.5, false);
}

static void
test_lbo_constraints_vmap_1x(void)
{
  test_lbo_constraints(1, 0.0, true);
  test_lbo_constraints(1, 0.5, true);
}

static void
test_lbo_constraints_vmap_2x(void)
{
  test_lbo_constraints(2, 0.0, true);
  test_lbo_constraints(2, 0.5, true);
}

static void
test_lbo_first_harmonic_1x(void)
{
  test_lbo_first_harmonic(1, 0.0, false);
  test_lbo_first_harmonic(1, 0.5, false);
}

static void
test_lbo_first_harmonic_2x(void)
{
  test_lbo_first_harmonic(2, 0.0, false);
  test_lbo_first_harmonic(2, 0.5, false);
}

static void
test_lbo_first_harmonic_vmap_1x(void)
{
  test_lbo_first_harmonic(1, 0.0, true);
  test_lbo_first_harmonic(1, 0.5, true);
}

static void
test_lbo_first_harmonic_vmap_2x(void)
{
  test_lbo_first_harmonic(2, 0.0, true);
  test_lbo_first_harmonic(2, 0.5, true);
}

TEST_LIST = {
  {"test_lbo_constraints_1x", test_lbo_constraints_1x},
  {"test_lbo_constraints_2x", test_lbo_constraints_2x},
  {"test_lbo_constraints_vmap_1x", test_lbo_constraints_vmap_1x},
  {"test_lbo_constraints_vmap_2x", test_lbo_constraints_vmap_2x},
  {"test_lbo_first_harmonic_1x", test_lbo_first_harmonic_1x},
  {"test_lbo_first_harmonic_2x", test_lbo_first_harmonic_2x},
  {"test_lbo_first_harmonic_vmap_1x", test_lbo_first_harmonic_vmap_1x},
  {"test_lbo_first_harmonic_vmap_2x", test_lbo_first_harmonic_vmap_2x},
  {NULL, NULL}
};
