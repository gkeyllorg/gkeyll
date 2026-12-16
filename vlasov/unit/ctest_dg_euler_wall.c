// Tests of the absorbing wall and of the position map of the DG Euler equation object. The flux
// of an absorbing wall is that of the particles of the local Maxwellian that move toward the wall
// (gkyl_euler_frame_split_flux, tested in moments/unit/ctest_euler_frame.c).
//   wall_surf_1x     : with the fluxes of the faces stored by the face-flux updater (the wall flux
//                      on the wall faces), the surface term of a boundary cell of a uniform state
//                      takes the wall flux out through the wall face and F(q) in through the
//                      interior face, and the CFL rate of every cell, the boundary cells too, is
//                      3 (|u| + c) / dx.
//   wall_integral_2x : the stored wall flux integrated over the wall face of each boundary cell,
//                      with the physical face length on a position map.
//   mapped_terms_1x  : on a position map with one Jacobian J the volume and surface terms of J times
//                      a state, of an interior cell and of the boundary cell of a wall, are those of
//                      the state on the uniform grid (d(J q)/dt with q the state), and the CFL rates
//                      of their faces are those of the cell with its physical size J dx.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_euler_frame.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_euler.h>

// Euler flux along x of q = [rho, rho ux, rho uy, rho uz, E].
static void
euler_flux_x(double gas_gamma, const double *q, double *f)
{
  double ux = q[1] / q[0];
  double pr = (gas_gamma - 1.0) * (q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0]);
  f[0] = q[1];
  f[1] = q[1] * ux + pr;
  f[2] = q[2] * ux;
  f[3] = q[3] * ux;
  f[4] = (q[4] + pr) * ux;
}

// State of density rho, flow (un, ut1, ut2) and pressure p.
static void
euler_state(double gas_gamma, double rho, double un, double ut1, double ut2, double p, double *q)
{
  q[0] = rho;
  q[1] = rho * un;
  q[2] = rho * ut1;
  q[3] = rho * ut2;
  q[4] = 0.5 * rho * (un * un + ut1 * ut1 + ut2 * ut2) + p / (gas_gamma - 1.0);
}

// Grid, ranges and geometry of a p = 1 test, an equation object on a position map (identity where
// pmap is NULL), the records of the geometry of the map and the updater of the face fluxes its surface term reads, with absorbing walls
// on the lower and upper edges of direction 0.
struct wall_test {
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_wv_eqn *wv_eqn;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_dg_metric_records *records;
  struct gkyl_array *conf_flux_surf; // numerical fluxes on the lower faces of each cell
  struct gkyl_array *rate_surf, *cflrate; // CFL rates of the lower faces and of the cells
  struct gkyl_dg_conf_flux_surf *flux_slvr;
  struct gkyl_dg_eqn *eqn;
};

static struct wall_test
wall_test_new(int cdim, const int *cells, evalf_t pmap[GKYL_MAX_CDIM])
{
  struct wall_test wt;
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 2.0, 1.0};
  int nghost[3] = {1, 1, 1};
  gkyl_cart_modal_serendip(&wt.basis, cdim, 1);
  gkyl_rect_grid_init(&wt.grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&wt.grid, nghost, &wt.local_ext, &wt.local);
  wt.wv_eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = 5.0 / 3.0,
    .rp_type = WV_EULER_RP_HLLC,
  });
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    inp_pmap[d].eval_pmap = pmap ? pmap[d] : 0;
  }
  wt.pos_map =
    gkyl_vlasov_position_map_new(&wt.grid, &wt.local, &wt.local_ext, &wt.basis, inp_pmap, false);
  wt.records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &wt.grid,
    .conf_basis = &wt.basis,
    .range = &wt.local_ext,
    .jacob_pos = wt.pos_map->jacob_pos,
  });
  wt.conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&wt.basis, 5), wt.local_ext.volume);
  wt.rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, wt.local_ext.volume);
  wt.cflrate = gkyl_array_new(GKYL_DOUBLE, 1, wt.local_ext.volume);
  struct gkyl_dg_euler_inp eqn_inp = {
    .cbasis = &wt.basis,
    .conf_range = &wt.local,
    .wv_eqn = wt.wv_eqn,
    .records = wt.records,
    .conf_flux_surf = wt.conf_flux_surf,
    .use_gpu = false,
  };
  eqn_inp.bc[0] = eqn_inp.bc[cdim] = GKYL_DG_FLUID_FLUX_BC_ABSORB;
  wt.eqn = gkyl_dg_euler_inew(&eqn_inp);
  wt.flux_slvr = gkyl_dg_conf_flux_surf_new(&wt.grid, wt.eqn, false);
  return wt;
}

static void
wall_test_release(struct wall_test *wt)
{
  gkyl_dg_eqn_release(wt->eqn);
  gkyl_dg_conf_flux_surf_release(wt->flux_slvr);
  gkyl_array_release(wt->conf_flux_surf);
  gkyl_array_release(wt->rate_surf);
  gkyl_array_release(wt->cflrate);
  gkyl_dg_metric_records_release(wt->records);
  gkyl_vlasov_position_map_release(wt->pos_map);
  gkyl_wv_eqn_release(wt->wv_eqn);
}

// DG coefficients of a uniform state (orthonormal basis: the first function is 2^(-cdim/2)).
static void
uniform_coeffs(int cdim, int nb, int ncomp, const double *q, double *coeffs)
{
  double c0 = pow(sqrt(2.0), cdim);
  for (int k = 0; k < ncomp * nb; ++k) {
    coeffs[k] = 0.0;
  }
  for (int k = 0; k < ncomp; ++k) {
    coeffs[k * nb] = q[k] * c0;
  }
}

// Fill every cell of a fluid array (ghost cells too) with the same state, n coefficients, times the
// Jacobian of the position map of the cell, the product of those of the directions.
static void
fill_cells(const struct wall_test *wt, int n, const double *coeffs, struct gkyl_array *fluid)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &wt->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&wt->local_ext, iter.idx);
    const double *jac_gauss = gkyl_array_cfetch(wt->pos_map->jacob_pos_gauss, loc);
    double *d = gkyl_array_fetch(fluid, loc);
    for (int k = 0; k < n; ++k) {
      d[k] = jac_gauss[0] * coeffs[k];
    }
  }
}

static void
test_wall_surf_1x()
{
  struct wall_test wt = wall_test_new(1, (int[]){8}, 0);
  int nb = wt.basis.num_basis;
  double gamma = 5.0 / 3.0, q[5], fe[5], fw[5];
  euler_state(gamma, 1.1, 0.3, 0.2, -0.1, 0.9, q);
  euler_flux_x(gamma, q, fe);
  double coeffs[10];
  uniform_coeffs(1, nb, 5, q, coeffs);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, wt.local_ext.volume);
  fill_cells(&wt, 5 * nb, coeffs, fluid);
  double dx = wt.grid.dx[0], xc[1] = {0.5};

  // the flux of every face once: the wall flux on the two wall faces, F(q) on the others
  gkyl_array_clear(wt.cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    wt.flux_slvr, &wt.local, fluid, wt.rate_surf, wt.cflrate, wt.conf_flux_surf
  );
  double rate_ref = 3.0 * (fabs(q[1] / q[0]) + sqrt(gamma * 0.9 / q[0])) / dx;
  for (int i = 1; i <= 8; ++i) {
    const double *rate = gkyl_array_cfetch(wt.cflrate, gkyl_range_idx(&wt.local, (int[]){i}));
    TEST_CHECK(gkyl_compare(rate[0], rate_ref, 1e-13));
    TEST_MSG("cell %d: rate %.17g, expected %.17g", i, rate[0], rate_ref);
  }
  for (int i = 1; i <= 9; ++i) {
    const double *flux =
      gkyl_array_cfetch(wt.conf_flux_surf, gkyl_range_idx(&wt.local, (int[]){i}));
    gkyl_euler_frame_split_flux(gamma, i == 1 ? -1.0 : 1.0, q, fw);
    for (int k = 0; k < 5; ++k) {
      TEST_CHECK(gkyl_compare(flux[k], i == 1 || i == 9 ? fw[k] : fe[k], 1e-13));
    }
  }

  for (int edge = -1; edge <= 1; edge += 2) {
    int idxc[1] = {edge == -1 ? 1 : 8}, idxl[1] = {idxc[0] - 1}, idxr[1] = {idxc[0] + 1};
    double out[10] = {0.0};
    wt.eqn->surf_term(
      wt.eqn, 0, xc, xc, xc, wt.grid.dx, wt.grid.dx, wt.grid.dx, idxl, idxc, idxr, coeffs, coeffs,
      coeffs, out
    );
    gkyl_euler_frame_split_flux(gamma, edge, q, fw);
    // rate of the cell averages: (flux in - flux out)/dx through the lower and upper faces
    for (int k = 0; k < 5; ++k) {
      double fl = edge == -1 ? fw[k] : fe[k], fr = edge == -1 ? fe[k] : fw[k];
      TEST_CHECK(gkyl_compare(out[k * nb] / sqrt(2.0), (fl - fr) / dx, 1e-12));
    }
  }
  gkyl_array_release(fluid);
  wall_test_release(&wt);
}

// Position maps: x_p = 3 x_c (J = 3) and y_p = y_c + y_c^2/4 on [0, 2] (J from 1 to 2).
static void
pmap_scale3(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = 3.0 * xc[0];
}

static void
pmap_quad(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] + 0.25 * xc[0] * xc[0];
}

static void
test_wall_integral_2x()
{
  // Walls in x on a grid mapped in y: the integral of the stored flux over the wall face of a
  // boundary cell is the wall flux times its physical length J_y dy.
  evalf_t pmap[GKYL_MAX_CDIM] = {0, pmap_quad};
  struct wall_test wt = wall_test_new(2, (int[]){4, 5}, pmap);
  int nb = wt.basis.num_basis;
  double gamma = 5.0 / 3.0, q[5], fw[5];
  euler_state(gamma, 0.9, -0.4, 0.1, 0.3, 1.2, q);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, wt.local_ext.volume);
  struct gkyl_array *flux_int = gkyl_array_new(GKYL_DOUBLE, 5, wt.local_ext.volume);
  double coeffs[20];
  uniform_coeffs(2, nb, 5, q, coeffs);
  fill_cells(&wt, 5 * nb, coeffs, fluid);
  struct gkyl_range_iter iter;
  // the fluxes of the faces of this state, with the wall flux on the walls in x
  gkyl_dg_conf_flux_surf_advance(
    wt.flux_slvr, &wt.local, fluid, wt.rate_surf, wt.cflrate, wt.conf_flux_surf
  );

  struct gkyl_range skin_lo, skin_up, ghost;
  gkyl_skin_ghost_ranges(&skin_lo, &ghost, 0, GKYL_LOWER_EDGE, &wt.local_ext, (int[]){1, 1});
  gkyl_skin_ghost_ranges(&skin_up, &ghost, 0, GKYL_UPPER_EDGE, &wt.local_ext, (int[]){1, 1});
  double length = 0.0;
  for (int edge = -1; edge <= 1; edge += 2) {
    const struct gkyl_range *skin = edge == -1 ? &skin_lo : &skin_up;
    gkyl_dg_euler_wall_flux(wt.eqn, &wt.grid, 0, edge, skin, flux_int);
    gkyl_euler_frame_split_flux(gamma, edge, q, fw);
    length = 0.0;
    gkyl_range_iter_init(&iter, skin);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(skin, iter.idx);
      const double *fi = gkyl_array_cfetch(flux_int, loc);
      double y_lo = (iter.idx[1] - 1) * wt.grid.dx[1], y_up = iter.idx[1] * wt.grid.dx[1];
      double len = (y_up + 0.25 * y_up * y_up) - (y_lo + 0.25 * y_lo * y_lo);
      length += len;
      for (int k = 0; k < 5; ++k) {
        TEST_CHECK(gkyl_compare(fi[k], fw[k] * len, 1e-12));
      }
    }
  }
  TEST_CHECK(gkyl_compare(length, 3.0, 1e-13)); // the mapped domain [0, 3] in y

  gkyl_array_release(fluid);
  gkyl_array_release(flux_int);
  wall_test_release(&wt);
}

static void
test_mapped_terms_1x()
{
  // x_p = 3 x_c: the state J q on the mapped mesh has the right side of q on the uniform one.
  evalf_t pmap[GKYL_MAX_CDIM] = {pmap_scale3};
  struct wall_test wm = wall_test_new(1, (int[]){8}, pmap);
  struct wall_test wu = wall_test_new(1, (int[]){8}, 0);
  int nb = wm.basis.num_basis;
  // one set of terms for both meshes
  TEST_CHECK(wm.eqn->vol_term == wu.eqn->vol_term);
  TEST_CHECK(wm.eqn->surf_term == wu.eqn->surf_term);

  // States with slopes, different in every cell; the ghost cells hold them too, and the fluxes of
  // the walls do not read them.
  struct wall_test *wts[2] = {&wm, &wu};
  double jac[2] = {3.0, 1.0};
  struct gkyl_array *fluid[2];
  for (int i = 0; i < 2; ++i) {
    fluid[i] = gkyl_array_new(GKYL_DOUBLE, 5 * nb, wts[i]->local_ext.volume);
    for (int c = 0; c <= 9; ++c) {
      double *f = gkyl_array_fetch(fluid[i], gkyl_range_idx(&wts[i]->local_ext, (int[]){c}));
      double base[5] = {1.0, 0.2, -0.1, 0.05, 2.0};
      for (int k = 0; k < 5; ++k) {
        f[k * nb] = jac[i] * (1.0 + 0.1 * cos(2.0 * c)) * base[k] * sqrt(2.0);
        f[k * nb + 1] = jac[i] * 0.02 * (k + 1) * sin(3.0 * c + 1.0);
      }
    }
    gkyl_array_clear(wts[i]->cflrate, 0.0);
    gkyl_dg_conf_flux_surf_advance(
      wts[i]->flux_slvr, &wts[i]->local, fluid[i], wts[i]->rate_surf, wts[i]->cflrate,
      wts[i]->conf_flux_surf
    );
  }

  // The rate of every face, the walls (faces 1 and 9) too.
  for (int c = 1; c <= 9; ++c) {
    const double *rate_m = gkyl_array_cfetch(wm.rate_surf, gkyl_range_idx(&wm.local, (int[]){c}));
    const double *rate_u = gkyl_array_cfetch(wu.rate_surf, gkyl_range_idx(&wu.local, (int[]){c}));
    TEST_CHECK(rate_u[0] > 0.0 && gkyl_compare(rate_m[0], rate_u[0] / 3.0, 1e-13));
    TEST_MSG("face %d: rates %.17g (map), %.17g (uniform)", c, rate_m[0], rate_u[0]);
  }
  // The volume term and the surface term of every cell.
  double xc[1] = {0.5};
  for (int c = 1; c <= 8; ++c) {
    int idxl[1] = {c - 1}, idxc[1] = {c}, idxr[1] = {c + 1};
    double out_vol[2][10] = {0}, out_surf[2][10] = {0};
    for (int i = 0; i < 2; ++i) {
      const double *fl = gkyl_array_cfetch(fluid[i], gkyl_range_idx(&wts[i]->local, idxl));
      const double *fc = gkyl_array_cfetch(fluid[i], gkyl_range_idx(&wts[i]->local, idxc));
      const double *fr = gkyl_array_cfetch(fluid[i], gkyl_range_idx(&wts[i]->local, idxr));
      const double *dx = wts[i]->grid.dx;
      wts[i]->eqn->vol_term(wts[i]->eqn, xc, dx, idxc, fc, out_vol[i]);
      wts[i]->eqn->surf_term(
        wts[i]->eqn, 0, xc, xc, xc, dx, dx, dx, idxl, idxc, idxr, fl, fc, fr, out_surf[i]
      );
    }
    for (int k = 0; k < 5; ++k) {
      TEST_CHECK(out_vol[1][k * nb + 1] != 0.0 && out_surf[1][k * nb] != 0.0);
      for (int m = 0; m < nb; ++m) {
        TEST_CHECK(gkyl_compare(out_vol[0][k * nb + m], out_vol[1][k * nb + m], 1e-12));
        TEST_CHECK(gkyl_compare(out_surf[0][k * nb + m], out_surf[1][k * nb + m], 1e-12));
      }
    }
  }
  for (int i = 0; i < 2; ++i) {
    gkyl_array_release(fluid[i]);
    wall_test_release(wts[i]);
  }
}

TEST_LIST = {
  {"wall_surf_1x", test_wall_surf_1x},
  {"wall_integral_2x", test_wall_integral_2x},
  {"mapped_terms_1x", test_mapped_terms_1x},
  {NULL, NULL}
};
