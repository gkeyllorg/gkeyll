// Tests of the ten-moment DG equation object and of its variables, sources, boundary condition and
// limiters: constructor, surface term against direct numerical fluxes of the frame solvers and the
// CFL rates of the faces, volume term against the quadrature of the frame fluxes at the interior
// nodes, free stream and conservation through the fluid updater, the pressure-tensor source against
// its node values and against the exact congruence of a rotation and the exact relaxation, the
// primitive output, the reflecting wall (parity and the symmetric wall flux), the positivity limiter
// and the frame covariance of the characteristic slope limiter.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dg_calc_ten_moment_vars.h>
#include <gkyl_dg_calc_ten_moment_vars_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_fluid_limiter_priv.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_dg_ten_moment_priv.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ten_moment_frame.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_ten_moment.h>

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// A ten-moment equation object on a grid with the identity position map.
struct tm_eqn_test {
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_wave_geom *geom;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *conf_flux_surf; // numerical fluxes on the lower faces of each cell
  struct gkyl_dg_eqn *eqn;
  struct gkyl_dg_calc_ten_moment_vars *calc;
};

static struct tm_eqn_test
tm_eqn_test_new(int cdim, const int *cells, enum gkyl_wv_ten_moment_rp rp)
{
  struct tm_eqn_test et;
  gkyl_cart_modal_serendip(&et.basis, cdim, 1);
  double lower[3] = {0.0, -1.0, 0.5}, upper[3] = {1.0, 1.0, 1.0};
  gkyl_rect_grid_init(&et.grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&et.grid, ghost, &et.local_ext, &et.local);
  et.geom = gkyl_wave_geom_new(&et.grid, &et.local_ext, NULL, NULL, false);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  et.pos_map =
    gkyl_vlasov_position_map_new(&et.grid, &et.local, &et.local_ext, &et.basis, inp_pmap, false);
  et.wv = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){.k0 = 0.0, .rp_type = rp});
  et.conf_flux_surf = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&et.basis, 10), et.local_ext.volume
  );
  et.eqn = gkyl_dg_ten_moment_inew(&(struct gkyl_dg_ten_moment_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv,
    .geom = et.geom,
    .pos_map = et.pos_map,
    .conf_flux_surf = et.conf_flux_surf,
  });
  et.calc = gkyl_dg_calc_ten_moment_vars_inew(&(struct gkyl_dg_calc_ten_moment_vars_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
  });
  return et;
}

static void
tm_eqn_test_release(struct tm_eqn_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_dg_calc_ten_moment_vars_release(et->calc);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_wv_eqn_release(et->wv);
  gkyl_vlasov_position_map_release(et->pos_map);
  gkyl_wave_geom_release(et->geom);
}

// Axes (0-based) of the tensor components 11, 12, 13, 22, 23, 33.
static const int tm_ax[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

// Random admissible state: density, velocity and a positive definite pressure tensor A A^T + c I.
static void
random_state(uint64_t *st, double *q)
{
  double rho = 0.5 + rnd(st);
  double u[3] = {rnd(st) - 0.5, rnd(st) - 0.5, 0.5 * rnd(st) - 0.25};
  double a[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      a[i][j] = 0.6 * (rnd(st) - 0.5);
    }
  }
  double c = 0.1 + 0.3 * rnd(st);
  q[0] = rho;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = rho * u[i];
  }
  for (int k = 0; k < 6; ++k) {
    int i = tm_ax[k][0], j = tm_ax[k][1];
    double p = (i == j ? c : 0.0);
    for (int l = 0; l < 3; ++l) {
      p += a[i][l] * a[j][l];
    }
    q[4 + k] = p + rho * u[i] * u[j];
  }
}

// Random cell: an admissible average plus slopes of relative size amp.
static void
random_cell(const struct tm_eqn_test *et, double amp, uint64_t *st, double *f)
{
  int nb = et->basis.num_basis;
  double q0[10];
  random_state(st, q0);
  double norm = sqrt((double)nb);
  double lmin = gkyl_ten_moment_frame_pressure_min_eig(q0);
  for (int m = 0; m < 10; ++m) {
    f[m * nb] = q0[m] * norm;
    // The slopes of the second moment are a fraction of the smallest pressure.
    double scale = m >= 4 ? lmin : fmax(fabs(q0[m]), 0.1);
    for (int k = 1; k < nb; ++k) {
      f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * scale * norm;
    }
  }
}

// Fill an array with random cells over a range.
static void
random_fill(
  const struct tm_eqn_test *et, double amp, uint64_t *st, const struct gkyl_range *range,
  struct gkyl_array *fluid
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    random_cell(et, amp, st, gkyl_array_fetch(fluid, gkyl_range_idx(range, iter.idx)));
  }
}

// Values of the ten components of an expansion at the point z of the reference cell.
static void
eval_state(const struct gkyl_basis *basis, const double *z, const double *f, double *u)
{
  for (int m = 0; m < 10; ++m) {
    u[m] = basis->eval_expand(z, &f[m * basis->num_basis]);
  }
}

// Point z of interior Gauss-Legendre node n in the order of the node values of the kernels
// (dg_conf_nodal: row-major, the first direction slowest), that of the arrays given at the nodes.
static void
node_point(int cdim, int n, double *z)
{
  for (int d = 0; d < cdim; ++d) {
    z[d] = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
  }
}

// Numerical flux along direction dir of the face with geometry g between the states ql and qr, and
// the largest speed (the frame solver multiplies the flux by lenr).
static double
face_flux(
  const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *g, int dir, const double *ql,
  const double *qr, double *flux
)
{
  double ql_loc[10], qr_loc[10], flux_loc[10];
  gkyl_ten_moment_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], ql, ql_loc);
  gkyl_ten_moment_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], qr, qr_loc);
  double amax = gkyl_ten_moment_frame_numerical_flux(
    gkyl_ten_moment_frame_waves_func((enum gkyl_wv_ten_moment_rp)par->rp_type),
    gkyl_ten_moment_frame_num_waves((enum gkyl_wv_ten_moment_rp)par->rp_type), g->lenr[dir], ql_loc,
    qr_loc, flux_loc
  );
  gkyl_ten_moment_frame_rot_to_global(g->tau1[dir], g->tau2[dir], g->norm[dir], flux_loc, flux);
  return amax;
}

// Physical flux along direction dir (Cartesian frame of the wave geometry of the cell).
static void
phys_flux(const struct gkyl_wave_cell_geom *g, int dir, const double *q, double *flux)
{
  double q_loc[10], flux_loc[10];
  gkyl_ten_moment_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], q, q_loc);
  gkyl_ten_moment_frame_flux(q_loc, flux_loc);
  gkyl_ten_moment_frame_rot_to_global(g->tau1[dir], g->tau2[dir], g->norm[dir], flux_loc, flux);
}

// Copy the skin cells of the opposite edges into the ghost cells (periodic in every direction).
static void
periodic_ghosts(const struct tm_eqn_test *et, struct gkyl_array *fluid)
{
  for (int d = 0; d < et->grid.ndim; ++d) {
    struct gkyl_range skin_lo, skin_up, ghost_lo, ghost_up;
    gkyl_skin_ghost_ranges(
      &skin_lo, &ghost_lo, d, GKYL_LOWER_EDGE, &et->local_ext, (int[]){1, 1, 1}
    );
    gkyl_skin_ghost_ranges(
      &skin_up, &ghost_up, d, GKYL_UPPER_EDGE, &et->local_ext, (int[]){1, 1, 1}
    );
    gkyl_array_copy_range_to_range(fluid, fluid, &ghost_lo, &skin_up);
    gkyl_array_copy_range_to_range(fluid, fluid, &ghost_up, &skin_lo);
  }
}

static void
test_ctor(int cdim)
{
  int cells[3] = {4, 3, 2};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_LAX);
  struct dg_ten_moment *tm = container_of(et.eqn, struct dg_ten_moment, eqn);
  TEST_CHECK(et.eqn->num_equations == 10);
  TEST_CHECK(et.eqn->vol_term != 0);
  TEST_CHECK(et.eqn->surf_term != 0);
  TEST_CHECK(et.eqn->face_flux_term != 0);
  TEST_CHECK(et.eqn->boundary_surf_term == 0);
  TEST_CHECK(tm->vol == dg_ten_moment_vol_kernels[cdim - 1]);
  for (int d = 0; d < cdim; ++d) {
    TEST_CHECK(tm->surf[d] == dg_ten_moment_surf_kernels[d][cdim - 1]);
    TEST_CHECK(tm->flux_surf[d] == dg_ten_moment_flux_surf_kernels[d][cdim - 1]);
  }
  TEST_CHECK(tm->par.rp_type == WV_TEN_MOMENT_RP_LAX);
  TEST_CHECK(tm->conf_flux_surf == et.conf_flux_surf);
  tm_eqn_test_release(&et);
}

// The surface term of every direction against the numerical fluxes at the surface Gauss-Legendre
// nodes, integrated with the basis functions: with the orthonormal basis on [-1, 1]^cdim,
// out_k = 2/dx_d sum_n [psi_k(-1, z_n) F(lower face) - psi_k(+1, z_n) F(upper face)]. The CFL rate
// of a face is 3 max(1/J) max_n s_n / dx_d, with s_n the largest speed at node n and J the
// position-map Jacobians of the two cells.
static void
test_surf(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  int cells[3] = {4, 4, 4};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, rp);
  const gkyl_ten_moment_inp *par = &container_of(et.eqn, struct dg_ten_moment, eqn)->par;
  int nb = et.basis.num_basis;
  int nsurf = 1 << (cdim - 1);
  uint64_t st = 5;
  double worst = 0.0, worst_rate = 0.0;
  const double jac_l[6] = {1.25, 1.25, 0.5, 0.5, 2.0, 2.0};
  const double jac_c[6] = {1.5, 1.5, 0.75, 0.75, 1.0, 1.0};
  const double jac_r[6] = {0.75, 0.75, 1.25, 1.25, 1.5, 1.5};
  for (int trial = 0; trial < 50; ++trial) {
    for (int dir = 0; dir < cdim; ++dir) {
      double fl[80], fc[80], fr[80], out[80] = {0.0}, ref[80] = {0.0};
      random_cell(&et, 0.05, &st, fl);
      random_cell(&et, 0.05, &st, fc);
      random_cell(&et, 0.05, &st, fr);
      int idxl[3] = {2, 2, 2}, idxc[3] = {2, 2, 2}, idxr[3] = {2, 2, 2};
      idxl[dir] -= 1;
      idxr[dir] += 1;
      double xl[3], xc[3], xr[3];
      gkyl_rect_grid_cell_center(&et.grid, idxl, xl);
      gkyl_rect_grid_cell_center(&et.grid, idxc, xc);
      gkyl_rect_grid_cell_center(&et.grid, idxr, xr);
      const struct gkyl_wave_cell_geom *g_lo = gkyl_wave_geom_get(et.geom, idxc);
      const struct gkyl_wave_cell_geom *g_up = gkyl_wave_geom_get(et.geom, idxr);
      double *flux_lo = gkyl_array_fetch(et.conf_flux_surf, gkyl_range_idx(&et.local_ext, idxc));
      double *flux_up = gkyl_array_fetch(et.conf_flux_surf, gkyl_range_idx(&et.local_ext, idxr));
      double rate_lo = dg_ten_moment_flux_surf_kernels[dir][cdim - 1](
        par, et.grid.dx, jac_l, jac_c, g_lo, fl, fc, &flux_lo[dir * 10 * nsurf]
      );
      double rate_up = dg_ten_moment_flux_surf_kernels[dir][cdim - 1](
        par, et.grid.dx, jac_c, jac_r, g_up, fc, fr, &flux_up[dir * 10 * nsurf]
      );
      et.eqn->surf_term(
        et.eqn, dir, xl, xc, xr, et.grid.dx, et.grid.dx, et.grid.dx, idxl, idxc, idxr, fl, fc, fr,
        out
      );

      double amax_lo = 0.0, amax_up = 0.0;
      for (int n = 0; n < nsurf; ++n) {
        double zm[3], zp[3];
        int bit = 0;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            zm[d] = -1.0;
            zp[d] = 1.0;
          } else {
            double zt = (n >> bit) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
            zm[d] = zp[d] = zt;
            bit += 1;
          }
        }
        double q_lr[10], q_cl[10], q_cr[10], q_rl[10], fn_lo[10], fn_up[10];
        eval_state(&et.basis, zp, fl, q_lr);
        eval_state(&et.basis, zm, fc, q_cl);
        eval_state(&et.basis, zp, fc, q_cr);
        eval_state(&et.basis, zm, fr, q_rl);
        amax_lo = fmax(amax_lo, face_flux(par, g_lo, dir, q_lr, q_cl, fn_lo));
        amax_up = fmax(amax_up, face_flux(par, g_up, dir, q_cr, q_rl, fn_up));
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double psi_m = et.basis.eval_expand(zm, ek), psi_p = et.basis.eval_expand(zp, ek);
          for (int m = 0; m < 10; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[dir] * (psi_m * fn_lo[m] - psi_p * fn_up[m]);
          }
        }
      }
      double scale = 0.0;
      for (int i = 0; i < 10 * nb; ++i) {
        scale = fmax(scale, fabs(ref[i]));
      }
      for (int i = 0; i < 10 * nb; ++i) {
        worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
      }
      double rjac_c = 1.0 / jac_c[2 * dir];
      double rate_lo_ref = 3.0 * fmax(1.0 / jac_l[2 * dir], rjac_c) * amax_lo / et.grid.dx[dir];
      double rate_up_ref = 3.0 * fmax(rjac_c, 1.0 / jac_r[2 * dir]) * amax_up / et.grid.dx[dir];
      worst_rate = fmax(worst_rate, fabs(rate_lo - rate_lo_ref) / rate_lo_ref);
      worst_rate = fmax(worst_rate, fabs(rate_up - rate_up_ref) / rate_up_ref);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("%dx rp %d: largest difference from the direct fluxes %.3e", cdim, rp, worst);
  TEST_CHECK(worst_rate < 1.0e-14);
  TEST_MSG("%dx: largest relative difference of the face CFL rates %.3e", cdim, worst_rate);
  tm_eqn_test_release(&et);
}

// The volume term against the 2^cdim-node Gauss-Legendre quadrature of the physical flux:
// out_k = sum_d 2/dx_d sum_n F_d(q(z_n)) dpsi_k/dz_d(z_n) (unit weights), with the flux of each
// direction in the frame of the wave geometry (a rotation independent of the cyclic permutation of
// the kernels).
static void
test_vol(int cdim)
{
  int cells[3] = {3, 3, 3};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  int nb = et.basis.num_basis;
  uint64_t st = 9;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  random_fill(&et, 0.05, &st, &et.local_ext, fluid);

  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    double xc[3], out[80] = {0.0}, ref[80] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, out);

    const struct gkyl_wave_cell_geom *g = gkyl_wave_geom_get(et.geom, iter.idx);
    for (int n = 0; n < nb; ++n) {
      double z[3], q[10];
      node_point(cdim, n, z);
      eval_state(&et.basis, z, f, q);
      for (int d = 0; d < cdim; ++d) {
        double F[10];
        phys_flux(g, d, q, F);
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double dpsi = et.basis.eval_grad_expand(d, z, ek);
          for (int m = 0; m < 10; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[d] * dpsi * F[m];
          }
        }
      }
    }
    double scale = 0.0;
    for (int i = 0; i < 10 * nb; ++i) {
      scale = fmax(scale, fabs(ref[i]));
    }
    for (int i = 0; i < 10 * nb; ++i) {
      worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("%dx: largest difference from the quadrature of the fluxes %.3e", cdim, worst);
  gkyl_array_release(fluid);
  tm_eqn_test_release(&et);
}

// Through the fluid updater on a periodic grid: a uniform state has a zero right-hand side, and
// for random cells the cell averages of the right-hand side sum to zero (the face fluxes cancel).
static void
test_updater(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  int cells[3] = {6, 5, 4};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, rp);
  int nb = et.basis.num_basis;
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
    .grid = &et.grid,
    .cbasis = &et.basis,
    .conf_range = &et.local,
    .wv_eqn = et.wv,
    .geom = et.geom,
    .pos_map = et.pos_map,
    .conf_flux_surf = et.conf_flux_surf,
  });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);

  for (int kind = 0; kind < 2; ++kind) {
    uint64_t st = 13;
    if (kind == 0) {
      double f0[80];
      random_cell(&et, 0.0, &st, f0);
      gkyl_array_clear(fluid, 0.0);
      for (int m = 0; m < 10; ++m) {
        gkyl_array_shiftc(fluid, f0[m * nb], m * nb);
      }
    } else {
      random_fill(&et, 0.05, &st, &et.local, fluid);
    }
    periodic_ghosts(&et, fluid);
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_updater_fluid_advance(up, &et.local, fluid, cflrate, rhs);

    double sum[10] = {0.0}, scale = 0.0, worst = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local, iter.idx);
      const double *rhs_d = gkyl_array_cfetch(rhs, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      for (int m = 0; m < 10; ++m) {
        sum[m] += rhs_d[m * nb];
        scale = fmax(scale, fabs(f[m * nb]) / et.grid.dx[0]);
      }
      for (int i = 0; kind == 0 && i < 10 * nb; ++i) {
        worst = fmax(worst, fabs(rhs_d[i]));
      }
    }
    if (kind == 0) {
      TEST_CHECK(worst < 1.0e-13 * scale);
      TEST_MSG("%dx: free stream, largest |rhs| %.3e (scale %.3e)", cdim, worst, scale);
    } else {
      for (int m = 0; m < 10; ++m) {
        TEST_CHECK(fabs(sum[m]) < 1.0e-13 * scale * et.local.volume);
        TEST_MSG("%dx: component %d, sum of the cell averages of the rhs %.3e", cdim, m, sum[m]);
      }
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_dg_updater_fluid_release(up);
  tm_eqn_test_release(&et);
}

// Second moment of a cell at its node n.
static void
node_state(const struct tm_eqn_test *et, const double *f, int n, double *q)
{
  double z[3];
  node_point(et->grid.ndim, n, z);
  eval_state(&et->basis, z, f, q);
}

// The pressure-tensor source:
// (a) against gkyl_ten_moment_frame_pressure_source at the nodes, with a random field, a random
//     Jacobian of the field and a random external field: the density and the momentum are kept;
// (b) with a uniform B_z, no relaxation and the momentum turned by the rotation R of the
//     time-centered gyration (cos, sin of 2 atan(h), h = qbym B_z dt/2), the second moment is
//     R P R^T at every node, constructed independently;
// (c) with no field, momentum unchanged and k0 > 0, p relaxes exactly to its isotropic part,
//     pbar I + exp(-k0 sqrt(pbar/rho) dt) (p - pbar I), at every node.
static void
test_pressure_source(int cdim)
{
  int cells[3] = {3, 3, 2};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  int nb = et.basis.num_basis, nn = nb;
  long nc = et.local_ext.volume;
  struct gkyl_array *fold = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, nc);
  struct gkyl_array *jac = gkyl_array_new(GKYL_DOUBLE, nn, nc);
  struct gkyl_array *ext = gkyl_array_new(GKYL_DOUBLE, 6 * nn, nc);
  uint64_t st = 21;
  random_fill(&et, 0.05, &st, &et.local_ext, fold);
  double qbym = -2.5, k0 = 3.0, dt = 0.37;

  // (a) random momentum change, field, Jacobian and external field.
  gkyl_array_copy(fluid, fold);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    double *f = gkyl_array_fetch(fluid, loc), *e = gkyl_array_fetch(em, loc);
    double *j = gkyl_array_fetch(jac, loc), *x = gkyl_array_fetch(ext, loc);
    for (int c = 1; c < 4; ++c) {
      for (int k = 0; k < nb; ++k) {
        f[c * nb + k] += 0.1 * (rnd(&st) - 0.5);
      }
    }
    for (int k = 0; k < 8 * nb; ++k) {
      e[k] = rnd(&st) - 0.5;
    }
    for (int n = 0; n < nn; ++n) {
      j[n] = 0.5 + rnd(&st);
      for (int c = 0; c < 6; ++c) {
        x[6 * n + c] = rnd(&st) - 0.5;
      }
    }
  }
  struct gkyl_array *fnew = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  gkyl_array_copy(fnew, fluid);
  gkyl_dg_calc_ten_moment_vars_pressure_source(
    et.calc, &et.local, qbym, k0, dt, em, jac, ext, fold, fnew
  );
  double worst_a = 0.0, worst_keep = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fo = gkyl_array_cfetch(fold, loc), *fm = gkyl_array_cfetch(fluid, loc);
    const double *fn = gkyl_array_cfetch(fnew, loc), *e = gkyl_array_cfetch(em, loc);
    const double *j = gkyl_array_cfetch(jac, loc), *x = gkyl_array_cfetch(ext, loc);
    for (int k = 0; k < 4 * nb; ++k) {
      worst_keep = fmax(worst_keep, fabs(fn[k] - fm[k]));
    }
    for (int n = 0; n < nn; ++n) {
      double z[3], qo[10], qm[10], qn[10], B[3];
      node_point(cdim, n, z);
      eval_state(&et.basis, z, fo, qo);
      eval_state(&et.basis, z, fm, qm);
      eval_state(&et.basis, z, fn, qn);
      for (int c = 0; c < 3; ++c) {
        B[c] = et.basis.eval_expand(z, &e[(3 + c) * nb]) / j[n] + x[6 * n + 3 + c];
      }
      double P[6] = {qo[4], qo[5], qo[6], qo[7], qo[8], qo[9]};
      gkyl_ten_moment_frame_pressure_source(qbym, B, k0, dt, qo[0], &qo[1], &qm[1], P);
      for (int k = 0; k < 6; ++k) {
        worst_a = fmax(worst_a, fabs(qn[4 + k] - P[k]) / fabs(qo[4]));
      }
    }
  }
  TEST_CHECK(worst_a < 1.0e-14);
  TEST_MSG("%dx: largest difference from the node sources %.3e", cdim, worst_a);
  TEST_CHECK(worst_keep == 0.0);
  TEST_MSG("%dx: change of the density and the momentum %.3e", cdim, worst_keep);

  // (b) uniform B_z, k0 = 0, momentum turned by R at the nodes.
  double bz = 1.7, h = 0.5 * qbym * bz * dt;
  double cth = (1.0 - h * h) / (1.0 + h * h), sth = 2.0 * h / (1.0 + h * h);
  double R[3][3] = {{cth, sth, 0.0}, {-sth, cth, 0.0}, {0.0, 0.0, 1.0}};
  gkyl_array_clear(em, 0.0);
  gkyl_array_shiftc(em, bz * sqrt((double)nb), 5 * nb);
  double worst_b = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fo = gkyl_array_cfetch(fold, loc);
    double *fn = gkyl_array_fetch(fnew, loc);
    // The momentum of the nodes turned by R, as an expansion.
    double mn[3][8];
    for (int n = 0; n < nn; ++n) {
      double q[10];
      node_state(&et, fo, n, q);
      for (int i = 0; i < 3; ++i) {
        mn[i][n] = R[i][0] * q[1] + R[i][1] * q[2] + R[i][2] * q[3];
      }
    }
    for (int k = 0; k < 10 * nb; ++k) {
      fn[k] = fo[k];
    }
    for (int i = 0; i < 3; ++i) {
      ten_moment_vars_to_modal_kernels[cdim - 1](mn[i], &fn[(1 + i) * nb]);
    }
  }
  gkyl_dg_calc_ten_moment_vars_pressure_source(
    et.calc, &et.local, qbym, 0.0, dt, em, 0, 0, fold, fnew
  );
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fo = gkyl_array_cfetch(fold, loc), *fn = gkyl_array_cfetch(fnew, loc);
    for (int n = 0; n < nn; ++n) {
      double qo[10], qn[10];
      node_state(&et, fo, n, qo);
      node_state(&et, fn, n, qn);
      double P[3][3];
      for (int k = 0; k < 6; ++k) {
        P[tm_ax[k][0]][tm_ax[k][1]] = P[tm_ax[k][1]][tm_ax[k][0]] = qo[4 + k];
      }
      for (int k = 0; k < 6; ++k) {
        int a = tm_ax[k][0], b = tm_ax[k][1];
        double rpr = 0.0;
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 3; ++j) {
            rpr += R[a][i] * P[i][j] * R[b][j];
          }
        }
        worst_b = fmax(worst_b, fabs(qn[4 + k] - rpr) / fabs(qo[4]));
      }
    }
  }
  TEST_CHECK(worst_b < 1.0e-14);
  TEST_MSG("%dx: largest difference from R P R^T %.3e", cdim, worst_b);

  // (c) no field, momentum unchanged, relaxation.
  gkyl_array_copy(fnew, fold);
  gkyl_dg_calc_ten_moment_vars_pressure_source(
    et.calc, &et.local, qbym, k0, dt, 0, 0, 0, fold, fnew
  );
  double worst_c = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fo = gkyl_array_cfetch(fold, loc), *fn = gkyl_array_cfetch(fnew, loc);
    for (int n = 0; n < nn; ++n) {
      double qo[10], qn[10], v[10];
      node_state(&et, fo, n, qo);
      node_state(&et, fn, n, qn);
      gkyl_ten_moment_frame_prim(qo, v);
      double pbar = (v[4] + v[7] + v[9]) / 3.0;
      double fac = exp(-k0 * sqrt(pbar / qo[0]) * dt);
      for (int k = 0; k < 6; ++k) {
        int a = tm_ax[k][0], b = tm_ax[k][1];
        double iso = a == b ? pbar : 0.0;
        double ref = iso + fac * (v[4 + k] - iso) + qo[1 + a] * qo[1 + b] / qo[0];
        worst_c = fmax(worst_c, fabs(qn[4 + k] - ref) / fabs(qo[4]));
      }
    }
  }
  TEST_CHECK(worst_c < 1.0e-14);
  TEST_MSG("%dx: largest difference from the exact relaxation %.3e", cdim, worst_c);

  gkyl_array_release(fold);
  gkyl_array_release(fluid);
  gkyl_array_release(fnew);
  gkyl_array_release(em);
  gkyl_array_release(jac);
  gkyl_array_release(ext);
  tm_eqn_test_release(&et);
}

// The primitive output takes the node primitives.
static void
test_prim_out(int cdim)
{
  int cells[3] = {3, 2, 2};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  int nb = et.basis.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  uint64_t st = 31;
  random_fill(&et, 0.05, &st, &et.local_ext, fluid);
  gkyl_dg_calc_ten_moment_vars_prim_out(et.calc, &et.local, fluid, prim);
  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *p = gkyl_array_cfetch(prim, loc);
    for (int n = 0; n < nb; ++n) {
      double q[10], v[10], vo[10];
      node_state(&et, f, n, q);
      node_state(&et, p, n, vo);
      gkyl_ten_moment_frame_prim(q, v);
      for (int m = 0; m < 10; ++m) {
        worst = fmax(worst, fabs(vo[m] - v[m]) / fmax(fabs(v[m]), 1.0));
      }
    }
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("%dx: largest difference from the node primitives %.3e", cdim, worst);
  gkyl_array_release(fluid);
  gkyl_array_release(prim);
  tm_eqn_test_release(&et);
}

// The reflecting wall: the ghost cell is the mirror image of the skin cell with the normal momentum
// and P_nt odd, and with it the numerical flux through the wall of the components that are even in
// the reflection (rho, the tangential momenta, P_nn, P_tt') vanishes (their fluxes are odd), for
// both Riemann solvers.
static void
test_reflect(int cdim)
{
  int cells[3] = {3, 3, 3};
  for (int rp = 0; rp < 2; ++rp) {
    struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, (enum gkyl_wv_ten_moment_rp)rp);
    const gkyl_ten_moment_inp *par = &container_of(et.eqn, struct dg_ten_moment, eqn)->par;
    int nb = et.basis.num_basis;
    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
    uint64_t st = 41;
    double worst_par = 0.0, worst_flux = 0.0;
    for (int dir = 0; dir < cdim; ++dir) {
      random_fill(&et, 0.05, &st, &et.local_ext, fluid);
      struct gkyl_range skin, ghost;
      gkyl_skin_ghost_ranges(&skin, &ghost, dir, GKYL_LOWER_EDGE, &et.local_ext, (int[]){1, 1, 1});
      struct gkyl_bc_basic *bc = gkyl_bc_basic_new(
        dir, GKYL_LOWER_EDGE, GKYL_BC_TEN_MOMENT_REFLECT, &et.basis, &skin, &ghost, 10 * nb, cdim,
        false
      );
      struct gkyl_array *buff = gkyl_array_new(GKYL_DOUBLE, 10 * nb, skin.volume);
      gkyl_bc_basic_advance(bc, buff, fluid);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &skin);
      while (gkyl_range_iter_next(&iter)) {
        int idx_g[3] = {iter.idx[0], cdim > 1 ? iter.idx[1] : 0, cdim > 2 ? iter.idx[2] : 0};
        idx_g[dir] -= 1;
        const double *fs = gkyl_array_cfetch(fluid, gkyl_range_idx(&et.local_ext, iter.idx));
        const double *fg = gkyl_array_cfetch(fluid, gkyl_range_idx(&et.local_ext, idx_g));
        for (int n = 0; n < nb; ++n) {
          double z[3], zm[3], qs[10], qg[10];
          node_point(cdim, n, z);
          for (int d = 0; d < cdim; ++d) {
            zm[d] = d == dir ? -z[d] : z[d];
          }
          eval_state(&et.basis, z, fs, qs);
          eval_state(&et.basis, zm, fg, qg);
          for (int m = 0; m < 10; ++m) {
            bool odd = m == 1 + dir;
            if (m >= 4) {
              odd = (tm_ax[m - 4][0] == dir) != (tm_ax[m - 4][1] == dir);
            }
            worst_par = fmax(worst_par, fabs(qg[m] - (odd ? -qs[m] : qs[m])));
          }
        }
        // The wall flux at the surface nodes of the lower face of the skin cell.
        const struct gkyl_wave_cell_geom *g = gkyl_wave_geom_get(et.geom, iter.idx);
        double zt = 1.0 / sqrt(3.0);
        double zl[3] = {zt, zt, zt}, zr[3] = {zt, zt, zt};
        zl[dir] = 1.0;
        zr[dir] = -1.0;
        double ql[10], qr[10], fl[10];
        eval_state(&et.basis, zl, fg, ql);
        eval_state(&et.basis, zr, fs, qr);
        face_flux(par, g, dir, ql, qr, fl);
        double scale = fabs(fl[1 + dir]);
        for (int m = 0; m < 10; ++m) {
          bool odd = m == 1 + dir;
          if (m >= 4) {
            odd = (tm_ax[m - 4][0] == dir) != (tm_ax[m - 4][1] == dir);
          }
          if (!odd) {
            worst_flux = fmax(worst_flux, fabs(fl[m]) / scale);
          }
        }
      }
      gkyl_array_release(buff);
      gkyl_bc_basic_release(bc);
    }
    TEST_CHECK(worst_par < 1.0e-14);
    TEST_MSG("%dx: largest difference from the mirror image %.3e", cdim, worst_par);
    TEST_CHECK(worst_flux < 1.0e-14);
    TEST_MSG("%dx rp %d: largest wall flux of an even component %.3e", cdim, rp, worst_flux);
    gkyl_array_release(fluid);
    tm_eqn_test_release(&et);
  }
}

// Limiters of the ten-moment system on a periodic grid with the records of the identity map.
struct tm_limiter_test {
  struct tm_eqn_test et;
  struct gkyl_dg_metric_records *records;
  struct gkyl_dg_fluid_limiter *lim;
};

static struct tm_limiter_test
tm_limiter_test_new(int cdim, const int *cells)
{
  struct tm_limiter_test lt;
  lt.et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  lt.records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &lt.et.grid,
    .conf_basis = &lt.et.basis,
    .range = &lt.et.local_ext,
    .with_center = true,
  });
  lt.lim = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = lt.et.wv,
    .cbasis = &lt.et.basis,
    .range = &lt.et.local_ext,
    .records = lt.records,
  });
  return lt;
}

static void
tm_limiter_test_release(struct tm_limiter_test *lt)
{
  gkyl_dg_fluid_limiter_release(lt->lim);
  gkyl_dg_metric_records_release(lt->records);
  tm_eqn_test_release(&lt->et);
}

// The positivity limiter on cells with large slopes (pressure tensors that are not positive
// definite at some vertices): it keeps the cell averages, and the smallest eigenvalue of p at every
// vertex is at least eps (1e-2) times that of the cell average, to round-off.
static void
test_positivity(int cdim)
{
  int cells[3] = {6, 5, 4};
  struct tm_limiter_test lt = tm_limiter_test_new(cdim, cells);
  struct tm_eqn_test *et = &lt.et;
  int nb = et->basis.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et->local_ext.volume);
  struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et->local_ext.volume);
  uint64_t st = 51;
  random_fill(et, 3.0, &st, &et->local_ext, fluid);
  gkyl_array_copy(fluid0, fluid);
  gkyl_dg_fluid_limiter_positivity(lt.lim, &et->local, fluid, 0);

  int num_bad_before = 0, num_bad_after = 0;
  double worst_avg = 0.0, worst_ratio = DBL_MAX;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et->local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(fluid0, loc);
    double avg[10];
    for (int m = 0; m < 10; ++m) {
      worst_avg = fmax(worst_avg, fabs(f[m * nb] - f0[m * nb]));
      avg[m] = f[m * nb];
    }
    double lmin_avg = gkyl_ten_moment_frame_pressure_min_eig(avg);
    for (int v = 0; v < (1 << cdim); ++v) {
      double z[3], q[10], q0[10];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (v >> d) & 1 ? 1.0 : -1.0;
      }
      eval_state(&et->basis, z, f, q);
      eval_state(&et->basis, z, f0, q0);
      num_bad_before += !(q0[0] > 0.0 && gkyl_ten_moment_frame_pressure_min_eig(q0) > 0.0);
      bool ok = q[0] > 0.0 && gkyl_ten_moment_frame_pressure_min_eig(q) > 0.0;
      num_bad_after += !ok;
      if (ok) {
        // The vertex values are 2^(-cdim/2) times the states of the cell average units of avg.
        double fac = pow(2.0, -0.5 * cdim);
        worst_ratio =
          fmin(worst_ratio, gkyl_ten_moment_frame_pressure_min_eig(q) / (fac * lmin_avg));
      }
    }
  }
  TEST_CHECK(num_bad_before > 0);
  TEST_MSG("%dx: inadmissible vertices before the limiter %d", cdim, num_bad_before);
  TEST_CHECK(num_bad_after == 0);
  TEST_MSG("%dx: inadmissible vertices after the limiter %d", cdim, num_bad_after);
  TEST_CHECK(worst_avg == 0.0);
  TEST_MSG("%dx: change of the cell averages %.3e", cdim, worst_avg);
  TEST_CHECK(worst_ratio > 1.0e-2 * (1.0 - 1.0e-10));
  TEST_MSG("%dx: smallest vertex margin over that of the cell average %.3e", cdim, worst_ratio);
  gkyl_array_release(fluid);
  gkyl_array_release(fluid0);
  tm_limiter_test_release(&lt);
}

// The slope limiter (2x): it keeps the cell averages and a smooth linear state; and it is covariant
// in the frame: a profile Q_j along y (cells (k, j)) limits as the profile along x (cells (j, k))
// of the states of Q_j in the frame of the y direction, whose limited slopes are the limited slopes
// along y in that frame.
static void
test_slope(void)
{
  int cells[3] = {8, 8, 1};
  struct tm_limiter_test lt = tm_limiter_test_new(2, cells);
  struct tm_eqn_test *et = &lt.et;
  int nb = et->basis.num_basis;
  struct gkyl_array *fa = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et->local_ext.volume);
  struct gkyl_array *fb = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et->local_ext.volume);

  // (a) A smooth linear state in x (periodic but the cells next to the edges): its slope is the
  // difference of the averages over 2 dx, half of the limit with the default limiter_fac.
  uint64_t st = 61;
  double q0[10], dq[10];
  random_state(&st, q0);
  for (int m = 0; m < 10; ++m) {
    dq[m] = 1.0e-3 * (rnd(&st) - 0.5) * fmax(fabs(q0[m]), 0.1);
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fa, gkyl_range_idx(&et->local_ext, iter.idx));
    for (int m = 0; m < 10; ++m) {
      f[m * nb] = 2.0 * (q0[m] + dq[m] * iter.idx[0]);
      f[m * nb + 1] = 2.0 * dq[m] / sqrt(3.0) * 0.5;
      f[m * nb + 2] = f[m * nb + 3] = 0.0;
    }
  }
  gkyl_array_copy(fb, fa);
  struct gkyl_range inner;
  int lo[2] = {2, 1}, up[2] = {7, 8};
  gkyl_sub_range_init(&inner, &et->local_ext, lo, up);
  gkyl_dg_fluid_limiter_slope(lt.lim, &inner, 0, 0, fa);
  double worst_lin = 0.0;
  gkyl_range_iter_init(&iter, &inner);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et->local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fa, loc), *g = gkyl_array_cfetch(fb, loc);
    for (int k = 0; k < 10 * nb; ++k) {
      worst_lin = fmax(worst_lin, fabs(f[k] - g[k]));
    }
  }
  TEST_CHECK(worst_lin < 1.0e-15);
  TEST_MSG("2x: change of a smooth linear state %.3e", worst_lin);

  // (b) Frame covariance with a rough profile: Q_j random, with random slopes.
  long loc_c = gkyl_range_idx(&et->local_ext, (int[]){4, 4});
  const struct gkyl_wave_cell_geom *frame =
    (const struct gkyl_wave_cell_geom *)gkyl_array_cfetch(lt.lim->frame, lt.lim->stride * loc_c);
  double qj[10][10], sj[10][10];
  for (int j = 0; j < 10; ++j) {
    random_state(&st, qj[j]);
    double lmin = gkyl_ten_moment_frame_pressure_min_eig(qj[j]);
    for (int m = 0; m < 10; ++m) {
      sj[j][m] = 0.3 * (rnd(&st) - 0.5) * (m >= 4 ? lmin : fmax(fabs(qj[j][m]), 0.1));
    }
  }
  gkyl_array_clear(fa, 0.0);
  gkyl_array_clear(fb, 0.0);
  gkyl_range_iter_init(&iter, &et->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    int i = iter.idx[0], k = iter.idx[1];
    // Cell (i, k) of b holds Q_k along y; cell (i, k) of a holds the frame state of Q_i along x.
    double *f_b = gkyl_array_fetch(fb, gkyl_range_idx(&et->local_ext, iter.idx));
    double *f_a = gkyl_array_fetch(fa, gkyl_range_idx(&et->local_ext, iter.idx));
    double qa[10], sa[10];
    gkyl_ten_moment_frame_rot_to_local(frame->tau1[1], frame->tau2[1], frame->norm[1], qj[i], qa);
    gkyl_ten_moment_frame_rot_to_local(frame->tau1[1], frame->tau2[1], frame->norm[1], sj[i], sa);
    for (int m = 0; m < 10; ++m) {
      f_b[m * nb] = 2.0 * qj[k][m];
      f_b[m * nb + 2] = sj[k][m];
      f_a[m * nb] = 2.0 * qa[m];
      f_a[m * nb + 1] = sa[m];
    }
  }
  int lo_a[2] = {1, 1}, up_a[2] = {8, 8};
  gkyl_sub_range_init(&inner, &et->local_ext, lo_a, up_a);
  gkyl_dg_fluid_limiter_slope(lt.lim, &inner, 0, 0, fa);
  gkyl_dg_fluid_limiter_slope(lt.lim, &inner, 0, 0, fb);
  // The frame of x is the identity.
  double worst_id = 0.0;
  for (int i = 0; i < 3; ++i) {
    worst_id = fmax(worst_id, fabs(frame->norm[0][i] - (i == 0)));
    worst_id = fmax(worst_id, fabs(frame->tau1[0][i] - (i == 1)));
    worst_id = fmax(worst_id, fabs(frame->tau2[0][i] - (i == 2)));
  }
  TEST_CHECK(worst_id == 0.0);
  double worst_cov = 0.0;
  int num_limited = 0;
  gkyl_range_iter_init(&iter, &inner);
  while (gkyl_range_iter_next(&iter)) {
    int i = iter.idx[0], k = iter.idx[1];
    const double *f_a = gkyl_array_cfetch(fa, gkyl_range_idx(&et->local_ext, (int[]){k, i}));
    const double *f_b = gkyl_array_cfetch(fb, gkyl_range_idx(&et->local_ext, iter.idx));
    double sa[10], sb[10], sb_loc[10];
    for (int m = 0; m < 10; ++m) {
      sa[m] = f_a[m * nb + 1];
      sb[m] = f_b[m * nb + 2];
      num_limited += sb[m] != sj[k][m];
    }
    gkyl_ten_moment_frame_rot_to_local(frame->tau1[1], frame->tau2[1], frame->norm[1], sb, sb_loc);
    for (int m = 0; m < 10; ++m) {
      worst_cov = fmax(worst_cov, fabs(sb_loc[m] - sa[m]) / fmax(fabs(qj[k][m]), 0.1));
      worst_cov = fmax(worst_cov, fabs(f_b[m * nb + 1]) + fabs(f_b[m * nb + 3]));
    }
  }
  TEST_CHECK(num_limited > 0);
  TEST_CHECK(worst_cov < 1.0e-14);
  TEST_MSG("2x: largest difference of the slopes limited along y and along x %.3e", worst_cov);

  gkyl_array_release(fa);
  gkyl_array_release(fb);
  tm_limiter_test_release(&lt);
}

static void
test_ctor_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_ctor(cdim);
  }
}

static void
test_surf_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_surf(cdim, WV_TEN_MOMENT_RP_ROE);
    test_surf(cdim, WV_TEN_MOMENT_RP_LAX);
  }
}

static void
test_vol_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_vol(cdim);
  }
}

static void
test_updater_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_updater(cdim, WV_TEN_MOMENT_RP_ROE);
    test_updater(cdim, WV_TEN_MOMENT_RP_LAX);
  }
}

static void
test_pressure_source_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_pressure_source(cdim);
  }
}

static void
test_prim_out_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_prim_out(cdim);
  }
}

static void
test_reflect_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_reflect(cdim);
  }
}

static void
test_positivity_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_positivity(cdim);
  }
}

TEST_LIST = {
  {"ctor", test_ctor_all},
  {"surf", test_surf_all},
  {"vol", test_vol_all},
  {"updater", test_updater_all},
  {"pressure_source", test_pressure_source_all},
  {"prim_out", test_prim_out_all},
  {"reflect", test_reflect_all},
  {"positivity", test_positivity_all},
  {"slope", test_slope},
  {NULL, NULL}
};
