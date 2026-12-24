// Tests of the ten-moment DG equation object and of its variables, sources, boundary condition and
// limiters: constructor; on the records of the geometry of the grid, surface term against direct
// numerical fluxes of the frame solvers and the CFL rates of the faces, with terms of the map that
// differ on the two sides of each face and an area element other than 1; the fluxes of the faces of
// copy and reflecting edges against the numerical fluxes of the trace of the boundary cell and its
// exterior state; volume term against the quadrature of the fluxes along J e^a at the interior
// nodes, with terms of the map that differ at each node; free stream, conservation and reflecting
// walls through the fluid updater; the pressure-tensor source against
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
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ten_moment_frame.h>
#include <gkyl_wv_ten_moment.h>

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// A ten-moment equation object on a grid with the records of the identity map.
struct tm_eqn_test {
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_metric_records *records; // records of the identity map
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
  et.records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &et.grid,
    .conf_basis = &et.basis,
    .range = &et.local_ext,
  });
  et.wv = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){.k0 = 0.0, .rp_type = rp});
  et.conf_flux_surf = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&et.basis, 10), et.local_ext.volume
  );
  et.eqn = gkyl_dg_ten_moment_inew(&(struct gkyl_dg_ten_moment_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv,
    .records = et.records,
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
  gkyl_dg_metric_records_release(et->records);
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
  struct gkyl_range nodes;
  gkyl_range_init_from_shape(&nodes, cdim, (const int[]){2, 2, 2});
  int idx[GKYL_MAX_DIM];
  gkyl_range_inv_idx(&nodes, n, idx);
  for (int d = 0; d < cdim; ++d) {
    z[d] = (2 * idx[d] - 1) / sqrt(3.0);
  }
}

// Coordinates of surface node n of the face of direction dir at z_dir = zd (2 Gauss-Legendre nodes
// in each other direction), and the coordinates zt of the node on the face.
static void
face_coord(int cdim, int dir, double zd, int n, double *z, double *zt)
{
  int shape[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    shape[d] = d == dir ? 1 : 2;
  }
  struct gkyl_range nodes;
  gkyl_range_init_from_shape(&nodes, cdim, shape);
  int idx[GKYL_MAX_DIM];
  gkyl_range_inv_idx(&nodes, n, idx);
  int k = 0;
  for (int d = 0; d < cdim; ++d) {
    z[d] = d == dir ? zd : (2 * idx[d] - 1) / sqrt(3.0);
    if (d != dir) {
      zt[k] = z[d];
      k += 1;
    }
  }
}

// Numerical flux of the Riemann solver of par between the states ql and qr in a frame, with the
// flux and the speeds scaled by lenr. Returns the largest speed times lenr.
static double
frame_flux(
  const gkyl_ten_moment_inp *par, double lenr, const double *ql, const double *qr, double *flux
)
{
  enum gkyl_wv_ten_moment_rp rp = (enum gkyl_wv_ten_moment_rp)par->rp_type;
  return gkyl_ten_moment_frame_numerical_flux(
    gkyl_ten_moment_frame_waves_func(rp), gkyl_ten_moment_frame_num_waves(rp), lenr, ql, qr, flux
  );
}

// A flux in the frame fr back to the Cartesian basis, with the reciprocal vectors of the frame.
static void
frame_to_global(const struct gkyl_gr_face_frame *fr, const double *flux_loc, double *flux)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, conorm, cotau1, cotau2);
  gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, flux_loc, flux);
}

// Numerical flux between the states ql and qr through a face with the frame fr: in the frame, times
// the area element lenr, back to the Cartesian basis. Returns the largest speed times lenr.
static double
face_flux(
  const gkyl_ten_moment_inp *par, const struct gkyl_gr_face_frame *fr, const double *ql,
  const double *qr, double *flux
)
{
  double ql_loc[10], qr_loc[10], flux_loc[10];
  gkyl_ten_moment_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, ql, ql_loc);
  gkyl_ten_moment_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, qr, qr_loc);
  double amax = frame_flux(par, fr->lenr, ql_loc, qr_loc, flux_loc);
  frame_to_global(fr, flux_loc, flux);
  return amax;
}

// Physical flux along the Cartesian direction i: in the frame whose normal is e_i (with the
// tangents e_{i+1} and e_{i+2}, cyclically), back to the Cartesian basis.
static void
phys_flux(int i, const double *q, double *flux)
{
  double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0};
  norm[i] = 1.0;
  tau1[(i + 1) % 3] = 1.0;
  tau2[(i + 2) % 3] = 1.0;
  double q_loc[10], flux_loc[10];
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, q, q_loc);
  gkyl_ten_moment_frame_flux(q_loc, flux_loc);
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, flux_loc, flux);
}

// Mirror image of a state in the frame of a face: the normal momentum and P_n1, P_n2 reversed.
static bool
mirror_odd_local(int m)
{
  return m == 1 || m == 5 || m == 6;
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
    TEST_CHECK(tm->edge_flux_surf[d] == dg_ten_moment_edge_flux_surf_kernels[d][cdim - 1]);
  }
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    TEST_CHECK(tm->bc[e] == GKYL_DG_FLUID_FLUX_BC_NONE);
    TEST_CHECK(et.eqn->boundary_face_flux_term[e] == 0);
  }
  TEST_CHECK(tm->par.rp_type == WV_TEN_MOMENT_RP_LAX);
  TEST_CHECK(tm->par.waves != 0);
  TEST_CHECK(tm->par.num_waves == gkyl_ten_moment_frame_num_waves(WV_TEN_MOMENT_RP_LAX));
  TEST_CHECK(tm->conf_flux_surf == et.conf_flux_surf);
  TEST_CHECK(tm->records == et.records);
  tm_eqn_test_release(&et);
}

// The surface term of every direction against the numerical fluxes at the surface Gauss-Legendre
// nodes, integrated with the basis functions: with the orthonormal basis on [-1, 1]^cdim,
// out_k = 2/dx_d sum_n [psi_k(-1, z_n) F(lower face) - psi_k(+1, z_n) F(upper face)]. The state of
// each side of a face is its trace times the reciprocal rjac of J of that side, and the CFL rate of
// a face is 3 max(rjac_l, rjac_r) max_n s_n / dx_d, with s_n the largest speed of the solver and of
// the two states at node n times lenr. The terms of the map of the two faces differ on the two
// sides of each face and in each direction, with an area element other than 1.
static void
test_surf(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  int cells[3] = {4, 4, 4};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, rp);
  const struct dg_ten_moment *tm = container_of(et.eqn, struct dg_ten_moment, eqn);
  int nb = et.basis.num_basis;
  int nsurf = nb / 2;
  uint64_t st = 5;
  double worst = 0.0, worst_rate = 0.0;
  const double rjac_l[3] = {0.8, 2.0, 0.5}, rjac_c[3] = {1.0 / 1.5, 1.0 / 0.75, 1.0};
  const double rjac_r[3] = {1.0 / 0.75, 0.8, 1.0 / 1.5}, lenr_lo[3] = {1.3, 0.7, 1.1};
  const double lenr_up[3] = {0.9, 1.2, 0.6};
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
      // The fluxes of the two faces of the cell, stored on its lower face and on that of its
      // upper neighbor as the face-flux updater does, then the surface term that reads them.
      long loc_c = gkyl_range_idx(&et.local_ext, idxc), loc_r = gkyl_range_idx(&et.local_ext, idxr);
      const struct gkyl_dg_metric_records *rec = et.records;
      const struct gkyl_gr_face_frame *fr_c =
        gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsurf, dir, loc_c);
      const struct gkyl_gr_face_frame *fr_r =
        gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsurf, dir, loc_r);
      struct gkyl_gr_face_frame g_lo[4], g_up[4];
      struct gkyl_dg_map_face map_lo[4], map_up[4];
      for (int n = 0; n < nsurf; ++n) {
        g_lo[n] = fr_c[n];
        g_up[n] = fr_r[n];
        g_lo[n].lenr = lenr_lo[dir];
        g_up[n].lenr = lenr_up[dir];
        map_lo[n] = (struct gkyl_dg_map_face){.rjac = {rjac_l[dir], rjac_c[dir]}, .area = 1.0};
        map_up[n] = (struct gkyl_dg_map_face){.rjac = {rjac_c[dir], rjac_r[dir]}, .area = 1.0};
      }
      double *flux_lo = gkyl_array_fetch(et.conf_flux_surf, loc_c);
      double *flux_up = gkyl_array_fetch(et.conf_flux_surf, loc_r);
      double rate_lo =
        tm->flux_surf[dir](&tm->par, et.grid.dx, g_lo, map_lo, fl, fc, &flux_lo[dir * 10 * nsurf]);
      double rate_up =
        tm->flux_surf[dir](&tm->par, et.grid.dx, g_up, map_up, fc, fr, &flux_up[dir * 10 * nsurf]);
      et.eqn->surf_term(
        et.eqn, dir, xl, xc, xr, et.grid.dx, et.grid.dx, et.grid.dx, idxl, idxc, idxr, fl, fc, fr,
        out
      );

      double amax_lo = 0.0, amax_up = 0.0;
      for (int n = 0; n < nsurf; ++n) {
        double zm[3], zp[3], zt[2];
        face_coord(cdim, dir, -1.0, n, zm, zt);
        face_coord(cdim, dir, 1.0, n, zp, zt);
        double q_lr[10], q_cl[10], q_cr[10], q_rl[10], fn_lo[10], fn_up[10];
        eval_state(&et.basis, zp, fl, q_lr);
        eval_state(&et.basis, zm, fc, q_cl);
        eval_state(&et.basis, zp, fc, q_cr);
        eval_state(&et.basis, zm, fr, q_rl);
        for (int m = 0; m < 10; ++m) {
          q_lr[m] *= rjac_l[dir];
          q_cl[m] *= rjac_c[dir];
          q_cr[m] *= rjac_c[dir];
          q_rl[m] *= rjac_r[dir];
        }
        amax_lo = fmax(amax_lo, face_flux(&tm->par, &g_lo[n], q_lr, q_cl, fn_lo));
        amax_up = fmax(amax_up, face_flux(&tm->par, &g_up[n], q_cr, q_rl, fn_up));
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
      double rate_lo_ref = 3.0 * fmax(rjac_l[dir], rjac_c[dir]) * amax_lo / et.grid.dx[dir];
      double rate_up_ref = 3.0 * fmax(rjac_c[dir], rjac_r[dir]) * amax_up / et.grid.dx[dir];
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

// The flux of the face of a copy or reflecting edge, on both edges of every direction, against the
// numerical flux of the trace of the boundary cell on the face and its exterior state at each
// surface node: of a wall the mirror image of the trace in the frame of the face (the normal
// momentum and P_n1, P_n2 reversed), of a copy edge the trace of the cell on its face opposite the
// edge, in the legs of frame_ext. The trace takes the rjac of the boundary cell in the terms of the
// map of the face, the exterior trace that of map_ext (the rjac of the other side is NaN: not
// read). The legs of frame_ext are those of the frame turned about tau2, and the area element is
// not 1. The CFL rate is 3 rjac max_n s_n / dx_d, with s_n the largest speed times lenr.
static void
test_edge(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  int cells[3] = {4, 4, 4};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, rp);
  const struct dg_ten_moment *tm = container_of(et.eqn, struct dg_ten_moment, eqn);
  int nsurf = et.basis.num_basis / 2;
  struct gkyl_basis sbasis;
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&sbasis, cdim - 1, 1);
  }
  const double lenr = 1.3, rjac = 0.8, rjac_ext = 1.25, ang = 0.3;
  const struct gkyl_dg_metric_records *rec = et.records;
  long loc = gkyl_range_idx(&et.local_ext, (const int[]){1, 1, 1});
  uint64_t st = 7;
  double worst = 0.0, worst_rate = 0.0;
  for (int trial = 0; trial < 20; ++trial) {
    for (int dir = 0; dir < cdim; ++dir) {
      const struct gkyl_gr_face_frame *fr0 =
        gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsurf, dir, loc);
      for (int e = 0; e < 2; ++e) {
        int edge = 2 * e - 1;
        for (int is_wall = 0; is_wall < 2; ++is_wall) {
          int ext_side = is_wall ? edge : -edge;
          int side = (1 - edge) / 2, side_ext = (1 - ext_side) / 2;
          struct gkyl_gr_face_frame frame[4], frame_ext[4];
          struct gkyl_dg_map_face map[4], map_ext[4];
          for (int n = 0; n < nsurf; ++n) {
            frame[n] = fr0[n];
            frame[n].lenr = lenr;
            frame_ext[n] = fr0[n];
            for (int i = 0; i < 3; ++i) {
              frame_ext[n].norm[i] = cos(ang) * fr0[n].norm[i] + sin(ang) * fr0[n].tau1[i];
              frame_ext[n].tau1[i] = -sin(ang) * fr0[n].norm[i] + cos(ang) * fr0[n].tau1[i];
            }
            map[n] = (struct gkyl_dg_map_face){.rjac = {NAN, NAN}, .area = 1.0};
            map_ext[n] = (struct gkyl_dg_map_face){.rjac = {NAN, NAN}, .area = 1.0};
            map[n].rjac[side] = rjac;
            map_ext[n].rjac[side_ext] = rjac_ext;
          }
          double f[80], flux[40];
          random_cell(&et, 0.05, &st, f);
          double rate = tm->edge_flux_surf[dir](
            &tm->par, et.grid.dx, frame, map, frame_ext, map_ext, edge, ext_side, is_wall, f, flux
          );

          double amax = 0.0, fn[4][10], fk[4][10], scale = 0.0;
          for (int n = 0; n < nsurf; ++n) {
            double z[3], z_ext[3], zt[2];
            face_coord(cdim, dir, edge, n, z, zt);
            face_coord(cdim, dir, ext_side, n, z_ext, zt);
            double q[10], q_ext[10], q_loc[10], q_out[10], flux_loc[10];
            eval_state(&et.basis, z, f, q);
            eval_state(&et.basis, z_ext, f, q_ext);
            for (int m = 0; m < 10; ++m) {
              q[m] *= rjac;
              q_ext[m] *= rjac_ext;
            }
            gkyl_ten_moment_frame_rot_to_local(
              frame[n].tau1, frame[n].tau2, frame[n].norm, q, q_loc
            );
            if (is_wall) {
              for (int m = 0; m < 10; ++m) {
                q_out[m] = mirror_odd_local(m) ? -q_loc[m] : q_loc[m];
              }
            } else {
              gkyl_ten_moment_frame_rot_to_local(
                frame_ext[n].tau1, frame_ext[n].tau2, frame_ext[n].norm, q_ext, q_out
              );
            }
            double s = edge < 0 ? frame_flux(&tm->par, lenr, q_out, q_loc, flux_loc) :
                                  frame_flux(&tm->par, lenr, q_loc, q_out, flux_loc);
            amax = fmax(amax, s);
            frame_to_global(&frame[n], flux_loc, fn[n]);
            for (int m = 0; m < 10; ++m) {
              fk[n][m] = cdim == 1 ? flux[m] : sbasis.eval_expand(zt, &flux[m * nsurf]);
              scale = fmax(scale, fabs(fn[n][m]));
            }
          }
          for (int n = 0; n < nsurf; ++n) {
            for (int m = 0; m < 10; ++m) {
              worst = fmax(worst, fabs(fk[n][m] - fn[n][m]) / scale);
            }
          }
          double rate_ref = 3.0 * rjac * amax / et.grid.dx[dir];
          worst_rate = fmax(worst_rate, fabs(rate - rate_ref) / rate_ref);
        }
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("%dx rp %d: largest difference of the edge fluxes %.3e", cdim, rp, worst);
  TEST_CHECK(worst_rate < 1.0e-14);
  TEST_MSG("%dx: largest relative difference of the edge CFL rates %.3e", cdim, worst_rate);
  tm_eqn_test_release(&et);
}

// The volume kernel against the 2^cdim-node Gauss-Legendre quadrature of the fluxes along the rows
// J e^a of the terms of the map: out_k = sum_a 2/dx_a sum_n dpsi_k/dz_a(z_n) sum_i (J e^a)_i
// F_i(rjac q(z_n)) (unit weights), with F_i the physical flux along the Cartesian direction i (in
// the frame whose normal is e_i: an independent rotation from the contraction of the kernels). The
// terms of the map differ at each node, and J e^a is not diagonal.
static void
test_vol(int cdim)
{
  int cells[3] = {3, 3, 3};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  const struct dg_ten_moment *tm = container_of(et.eqn, struct dg_ten_moment, eqn);
  int nb = et.basis.num_basis;
  uint64_t st = 9;
  double worst = 0.0;
  for (int trial = 0; trial < 20; ++trial) {
    double f[80], out[80] = {0.0}, ref[80] = {0.0}, qn[8][10];
    struct gkyl_dg_map_vol map[8];
    random_cell(&et, 0.05, &st, f);
    for (int n = 0; n < nb; ++n) {
      map[n].rjac = 1.0 / (0.7 + 0.6 * rnd(&st));
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          map[n].jac_dual[a][i] = (a == i ? 1.0 : 0.0) + 0.3 * (rnd(&st) - 0.5);
        }
      }
      double z[3];
      node_point(cdim, n, z);
      eval_state(&et.basis, z, f, qn[n]);
      for (int m = 0; m < 10; ++m) {
        qn[n][m] *= map[n].rjac;
      }
    }
    tm->vol(et.grid.dx, map, f, out);

    for (int n = 0; n < nb; ++n) {
      double z[3], F[3][10];
      node_point(cdim, n, z);
      for (int i = 0; i < 3; ++i) {
        phys_flux(i, qn[n], F[i]);
      }
      for (int a = 0; a < cdim; ++a) {
        double Fa[10];
        for (int m = 0; m < 10; ++m) {
          Fa[m] = map[n].jac_dual[a][0] * F[0][m] + map[n].jac_dual[a][1] * F[1][m] +
                  map[n].jac_dual[a][2] * F[2][m];
        }
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double dpsi = et.basis.eval_grad_expand(a, z, ek);
          for (int m = 0; m < 10; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[a] * dpsi * Fa[m];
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
  tm_eqn_test_release(&et);
}

// Through the fluid updater on a periodic grid: a uniform state has a zero right-hand side, and
// for random cells the cell averages of the right-hand side sum to zero (the face fluxes cancel).
// With reflecting walls on the two edges of direction 0 (their ghost cells hold NaN), for random
// cells the right-hand side is finite and the sums of the components the mirror keeps (all but the
// normal momentum and P_xy, P_xz) vanish: a wall lets no mass, tangential momentum, P_xx or
// tangential second moment through.
static void
test_updater(int cdim, enum gkyl_wv_ten_moment_rp rp, bool has_wall)
{
  int cells[3] = {6, 5, 4};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, rp);
  int nb = et.basis.num_basis;
  struct gkyl_dg_ten_moment_auxfields aux = {.records = et.records};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &et.grid,
    .cbasis = &et.basis,
    .conf_range = &et.local,
    .wv_eqn = et.wv,
    .aux_inp = &aux,
    .conf_flux_surf = et.conf_flux_surf,
  };
  if (has_wall) {
    up_inp.bc[0] = up_inp.bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  }
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&up_inp);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 10 * nb, et.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);

  for (int kind = has_wall ? 1 : 0; kind < 2; ++kind) {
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
    if (has_wall) {
      struct gkyl_range skin_lo, skin_up, ghost_lo, ghost_up;
      gkyl_skin_ghost_ranges(
        &skin_lo, &ghost_lo, 0, GKYL_LOWER_EDGE, &et.local_ext, (int[]){1, 1, 1}
      );
      gkyl_skin_ghost_ranges(
        &skin_up, &ghost_up, 0, GKYL_UPPER_EDGE, &et.local_ext, (int[]){1, 1, 1}
      );
      gkyl_array_clear_range(fluid, NAN, &ghost_lo);
      gkyl_array_clear_range(fluid, NAN, &ghost_up);
    }
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_updater_fluid_advance(up, &et.local, fluid, cflrate, rhs);

    double sum[10] = {0.0}, scale = 0.0, worst = 0.0;
    bool is_finite = true;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local, iter.idx);
      const double *rhs_d = gkyl_array_cfetch(rhs, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      const double *rate = gkyl_array_cfetch(cflrate, loc);
      is_finite = is_finite && isfinite(rate[0]);
      for (int m = 0; m < 10; ++m) {
        sum[m] += rhs_d[m * nb];
        scale = fmax(scale, fabs(f[m * nb]) / et.grid.dx[0]);
      }
      for (int i = 0; i < 10 * nb; ++i) {
        is_finite = is_finite && isfinite(rhs_d[i]);
        worst = kind == 0 ? fmax(worst, fabs(rhs_d[i])) : worst;
      }
    }
    TEST_CHECK(is_finite);
    if (kind == 0) {
      TEST_CHECK(worst < 1.0e-13 * scale);
      TEST_MSG("%dx: free stream, largest |rhs| %.3e (scale %.3e)", cdim, worst, scale);
    } else {
      for (int m = 0; m < 10; ++m) {
        // Along x the frame of the faces of direction 0 is the Cartesian one.
        if (!has_wall || !mirror_odd_local(m)) {
          TEST_CHECK(fabs(sum[m]) < 1.0e-13 * scale * et.local.volume);
          TEST_MSG(
            "%dx%s: component %d, sum of the cell averages of the rhs %.3e", cdim,
            has_wall ? " walls" : "", m, sum[m]
          );
        }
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

// The blend of the states before and after a pressure-tensor step:
// (a) with no field, the traceless part of the blend of weight w is exp(-nu w dt) of that before
//     the step (the relaxation integrated over w dt) for weights below and above 1 and a slow and a
//     stiff relaxation, and its trace is that of the linear blend;
// (b) without relaxation (k0 = 0) the state after the step is unchanged;
// (c) the updater gives the blend of the node function at every node, with a random rotation.
static void
test_pressure_blend(int cdim)
{
  // (a) and (b) at a node.
  double rho = 1.3, p_old[6] = {1.4, 0.3, -0.2, 0.7, 0.1, 1.1}, Bz[3] = {0.0, 0.0, 0.0};
  double pbar = (p_old[0] + p_old[3] + p_old[5]) / 3.0;
  const bool is_diag[6] = {true, false, false, true, false, true};
  double worst_a = 0.0, worst_tr = 0.0;
  double ws[3] = {0.5, 0.8, 1.3}, k0s[2] = {0.7, 4.0e3}, dt = 0.25;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 2; ++b) {
      double w = ws[a], k0 = k0s[b], p_new[6];
      for (int k = 0; k < 6; ++k) {
        p_new[k] = p_old[k];
      }
      gkyl_ten_moment_frame_pressure_turn_relax(1.0, Bz, k0, dt, rho, p_new);
      gkyl_ten_moment_frame_pressure_blend_relax(k0, dt, w, rho, p_old, p_new);
      double fw = exp(-k0 * sqrt(pbar / rho) * w * dt), tr = 0.0;
      for (int k = 0; k < 6; ++k) {
        double iso = is_diag[k] ? pbar : 0.0;
        double blend = (1.0 - w) * p_old[k] + w * p_new[k];
        worst_a = fmax(worst_a, fabs(blend - (iso + fw * (p_old[k] - iso))) / pbar);
        tr += is_diag[k] ? blend : 0.0;
      }
      worst_tr = fmax(worst_tr, fabs(tr / 3.0 - pbar) / pbar);
    }
  }
  TEST_CHECK(worst_a < 1.0e-14);
  TEST_MSG("largest difference from the exact relaxation over w dt %.3e", worst_a);
  TEST_CHECK(worst_tr < 1.0e-15);
  TEST_MSG("largest change of the trace %.3e", worst_tr);
  double p_keep[6] = {0.9, 0.1, 0.2, 1.2, -0.3, 1.0}, p_ref[6];
  for (int k = 0; k < 6; ++k) {
    p_ref[k] = p_keep[k];
  }
  gkyl_ten_moment_frame_pressure_blend_relax(0.0, dt, 0.7, rho, p_old, p_keep);
  bool kept = true;
  for (int k = 0; k < 6; ++k) {
    kept = kept && p_keep[k] == p_ref[k];
  }
  TEST_CHECK(kept);
  TEST_MSG("without relaxation the state after the step changed");

  // (c) the updater against the node function.
  int cells[3] = {3, 3, 2};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  int nb = et.basis.num_basis, nn = nb;
  long nc = et.local_ext.volume;
  struct gkyl_array *fold = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *fnew = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, nc);
  uint64_t st = 53;
  random_fill(&et, 0.05, &st, &et.local_ext, fold);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *e = gkyl_array_fetch(em, gkyl_range_idx(&et.local_ext, iter.idx));
    for (int k = 0; k < 8 * nb; ++k) {
      e[k] = rnd(&st) - 0.5;
    }
  }
  double qbym = -2.5, k0 = 3.0, w = 0.8;
  gkyl_array_copy(fnew, fold);
  gkyl_dg_calc_ten_moment_vars_pressure_source(
    et.calc, &et.local, qbym, k0, dt, em, 0, 0, fold, fnew
  );
  struct gkyl_array *fbl = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  gkyl_array_copy(fbl, fnew);
  gkyl_dg_calc_ten_moment_vars_pressure_blend(et.calc, &et.local, k0, dt, w, fold, fbl);
  double worst_c = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fo = gkyl_array_cfetch(fold, loc), *fn = gkyl_array_cfetch(fnew, loc);
    const double *fb = gkyl_array_cfetch(fbl, loc);
    for (int n = 0; n < nn; ++n) {
      double qo[10], qn[10], qb[10];
      node_state(&et, fo, n, qo);
      node_state(&et, fn, n, qn);
      node_state(&et, fb, n, qb);
      double P[6] = {qn[4], qn[5], qn[6], qn[7], qn[8], qn[9]};
      gkyl_ten_moment_frame_pressure_blend(k0, dt, w, qo[0], &qo[1], &qo[4], &qn[1], P);
      for (int k = 0; k < 6; ++k) {
        worst_c = fmax(worst_c, fabs(qb[4 + k] - P[k]) / fabs(qo[4]));
      }
      for (int k = 0; k < 4; ++k) {
        worst_c = fmax(worst_c, fabs(qb[k] - qn[k]) / fabs(qo[4]));
      }
    }
  }
  TEST_CHECK(worst_c < 1.0e-14);
  TEST_MSG("%dx: largest difference from the node blend %.3e", cdim, worst_c);

  gkyl_array_release(fold);
  gkyl_array_release(fnew);
  gkyl_array_release(fbl);
  gkyl_array_release(em);
  tm_eqn_test_release(&et);
}

// The start of the pressure-tensor source (the inverse of the time-centered blend of a step):
// (a) with a random field, Jacobian of the field, external field and momentum of the start, the
//     pressure tensor p_s of the start at every node blends with its step,
//     gkyl_ten_moment_frame_pressure_turn_relax, at weight 1/2
//     (gkyl_ten_moment_frame_pressure_blend_relax) to the pressure tensor of the time-centered
//     state, with the same trace; the density and the momentum are kept;
// (b) at the singular step (no relaxation, |qbym B| dt = 2: the pressure tensor turns by pi) p is
//     kept exactly;
// (c) near it, with a strongly anisotropic p, the start keeps p positive definite with at least
//     half of its smallest eigenvalue, and its trace.
static void
test_pressure_start(int cdim)
{
  int cells[3] = {3, 3, 2};
  struct tm_eqn_test et = tm_eqn_test_new(cdim, cells, WV_TEN_MOMENT_RP_ROE);
  int nb = et.basis.num_basis, nn = nb;
  long nc = et.local_ext.volume;
  struct gkyl_array *favg = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *fstart = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, nc);
  struct gkyl_array *jac = gkyl_array_new(GKYL_DOUBLE, nn, nc);
  struct gkyl_array *ext = gkyl_array_new(GKYL_DOUBLE, 6 * nn, nc);
  uint64_t st = 37;
  random_fill(&et, 0.05, &st, &et.local_ext, favg);
  // (a slow relaxation: the start inverts it by fac^(-1/2), which with the rotation keeps p_s
  // positive definite at every node, so the start is the exact inverse)
  double qbym = -2.5, k0 = 0.5, dt = 0.37;

  // (a) random momentum change, field, Jacobian and external field.
  gkyl_array_copy(fstart, favg);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    double *f = gkyl_array_fetch(fstart, loc), *e = gkyl_array_fetch(em, loc);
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
  struct gkyl_array *fmom = gkyl_array_new(GKYL_DOUBLE, 10 * nb, nc);
  gkyl_array_copy(fmom, fstart);
  gkyl_dg_calc_ten_moment_vars_pressure_start(
    et.calc, &et.local, qbym, k0, dt, em, jac, ext, favg, fstart
  );
  double worst_avg = 0.0, worst_tr = 0.0, worst_keep = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *fa = gkyl_array_cfetch(favg, loc), *fm = gkyl_array_cfetch(fmom, loc);
    const double *fs = gkyl_array_cfetch(fstart, loc), *e = gkyl_array_cfetch(em, loc);
    const double *j = gkyl_array_cfetch(jac, loc), *x = gkyl_array_cfetch(ext, loc);
    for (int k = 0; k < 4 * nb; ++k) {
      worst_keep = fmax(worst_keep, fabs(fs[k] - fm[k]));
    }
    for (int n = 0; n < nn; ++n) {
      double z[3], qa[10], qs[10], B[3], va[10], vs[10];
      node_point(cdim, n, z);
      eval_state(&et.basis, z, fa, qa);
      eval_state(&et.basis, z, fs, qs);
      for (int c = 0; c < 3; ++c) {
        B[c] = et.basis.eval_expand(z, &e[(3 + c) * nb]) / j[n] + x[6 * n + 3 + c];
      }
      gkyl_ten_moment_frame_prim(qa, va);
      gkyl_ten_moment_frame_prim(qs, vs);
      double ps[6], pt[6];
      for (int k = 0; k < 6; ++k) {
        ps[k] = pt[k] = vs[4 + k];
      }
      gkyl_ten_moment_frame_pressure_turn_relax(qbym, B, k0, dt, qs[0], pt);
      gkyl_ten_moment_frame_pressure_blend_relax(k0, dt, 0.5, qs[0], ps, pt);
      for (int k = 0; k < 6; ++k) {
        worst_avg = fmax(worst_avg, fabs(0.5 * (ps[k] + pt[k]) - va[4 + k]) / fabs(va[4]));
      }
      worst_tr =
        fmax(worst_tr, fabs(ps[0] + ps[3] + ps[5] - (va[4] + va[7] + va[9])) / fabs(va[4]));
    }
  }
  TEST_CHECK(worst_avg < 1.0e-13);
  TEST_MSG("%dx: largest difference of the blend of the start from p %.3e", cdim, worst_avg);
  TEST_CHECK(worst_tr < 1.0e-13);
  TEST_MSG("%dx: largest change of the trace %.3e", cdim, worst_tr);
  TEST_CHECK(worst_keep == 0.0);
  TEST_MSG("%dx: change of the density and the momentum %.3e", cdim, worst_keep);

  // (b) the singular step: p is kept.
  double Bz[3] = {0.0, 0.0, 1.6}, qb = 1.25, dts = 2.0 / (qb * Bz[2]);
  double p0[6] = {1.3, 0.2, -0.1, 0.8, 0.05, 0.9}, pk[6];
  for (int k = 0; k < 6; ++k) {
    pk[k] = p0[k];
  }
  gkyl_ten_moment_frame_pressure_turn_relax_start(qb, Bz, 0.0, dts, 1.0, pk);
  bool kept = true;
  for (int k = 0; k < 6; ++k) {
    kept = kept && pk[k] == p0[k];
  }
  TEST_CHECK(kept);
  TEST_MSG("singular step: p not kept");

  // (c) near the singular step, a strongly anisotropic p.
  double pa[6] = {2.0, 0.0, 0.0, 0.02, 0.0, 1.0}, pg[6];
  for (int k = 0; k < 6; ++k) {
    pg[k] = pa[k];
  }
  gkyl_ten_moment_frame_pressure_turn_relax_start(qb, Bz, 0.0, 0.95 * dts, 1.0, pg);
  double lam_a = gkyl_ten_moment_frame_sym_min_eig(pa);
  double lam_g = gkyl_ten_moment_frame_sym_min_eig(pg);
  TEST_CHECK(lam_g >= 0.5 * lam_a * (1.0 - 1.0e-12));
  TEST_MSG("near the singular step: smallest eigenvalue %.6e of %.6e", lam_g, lam_a);
  TEST_CHECK(fabs(pg[0] + pg[3] + pg[5] - (pa[0] + pa[3] + pa[5])) < 1.0e-14);
  TEST_MSG("near the singular step: trace %.17g of %.17g", pg[0] + pg[3] + pg[5], 3.02);
  bool moved = false;
  for (int k = 0; k < 6; ++k) {
    moved = moved || pg[k] != pa[k];
  }
  TEST_CHECK(moved);
  TEST_MSG("near the singular step: p did not move toward the start");

  gkyl_array_release(favg);
  gkyl_array_release(fstart);
  gkyl_array_release(fmom);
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
        const struct gkyl_gr_face_frame *fr = gkyl_dg_metric_records_face_frames(
          et.records->face, et.records->stride, et.records->num_surf_nodes, dir,
          gkyl_range_idx(&et.local_ext, iter.idx)
        );
        double zt = 1.0 / sqrt(3.0);
        double zl[3] = {zt, zt, zt}, zr[3] = {zt, zt, zt};
        zl[dir] = 1.0;
        zr[dir] = -1.0;
        double ql[10], qr[10], fl[10];
        eval_state(&et.basis, zl, fg, ql);
        eval_state(&et.basis, zr, fs, qr);
        face_flux(par, &fr[0], ql, qr, fl);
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
test_edge_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge(cdim, WV_TEN_MOMENT_RP_ROE);
    test_edge(cdim, WV_TEN_MOMENT_RP_LAX);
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
    test_updater(cdim, WV_TEN_MOMENT_RP_ROE, false);
    test_updater(cdim, WV_TEN_MOMENT_RP_LAX, false);
    test_updater(cdim, WV_TEN_MOMENT_RP_ROE, true);
    test_updater(cdim, WV_TEN_MOMENT_RP_LAX, true);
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
test_pressure_blend_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_pressure_blend(cdim);
  }
}

static void
test_pressure_start_all(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_pressure_start(cdim);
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
  {"edge", test_edge_all},
  {"vol", test_vol_all},
  {"updater", test_updater_all},
  {"pressure_source", test_pressure_source_all},
  {"pressure_blend", test_pressure_blend_all},
  {"pressure_start", test_pressure_start_all},
  {"prim_out", test_prim_out_all},
  {"reflect", test_reflect_all},
  {"positivity", test_positivity_all},
  {"slope", test_slope},
  {NULL, NULL}
};
