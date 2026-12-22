// Tests of the DG equation object of the SR Euler equations of an ultra-relativistic gas:
// constructor, surface term against direct numerical fluxes and the CFL rates of the faces against
// the largest speeds of those fluxes, volume term against the integral of the interpolants, and
// free stream and conservation through the fluid updater.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler_priv.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Adiabatic index of the tests.
static const double gas_gamma = 4.0 / 3.0;

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// An equation object on a grid with the records of the identity map and its own node primitive
// array, with the updater that fills that array.
struct ur_eqn_test {
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_metric_records *records; // records of the identity map
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *prim;
  struct gkyl_array *conf_flux_surf; // numerical fluxes on the lower faces of each cell
  struct gkyl_dg_eqn *eqn;
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *calc;
};

static struct ur_eqn_test
ur_eqn_test_new(int cdim, const int *cells, enum gkyl_wv_sr_ultra_rel_euler_rp rp_type)
{
  struct ur_eqn_test et;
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
  et.wv = gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = rp_type,
  });
  et.prim = gkyl_array_new(GKYL_DOUBLE, 5 * et.basis.num_basis, et.local_ext.volume);
  et.conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&et.basis, 4), et.local_ext.volume);
  et.eqn = gkyl_dg_sr_ultra_rel_euler_inew(&(struct gkyl_dg_sr_ultra_rel_euler_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv,
    .records = et.records,
    .prim = et.prim,
    .conf_flux_surf = et.conf_flux_surf,
  });
  et.calc =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = et.wv,
      .cbasis = &et.basis,
      .records = et.records,
    });
  return et;
}

static void
ur_eqn_test_release(struct ur_eqn_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(et->calc);
  gkyl_array_release(et->prim);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_wv_eqn_release(et->wv);
  gkyl_dg_metric_records_release(et->records);
}

// Random cell: an admissible average (e in [0.5, 1.5], |v| below 0.9) plus slopes of size amp
// times E - |S| of the average (admissible at the nodes and on the faces for amp up to 0.02).
static void
random_cell(const struct gkyl_wv_eqn *wv, int nb, double amp, uint64_t *st, double *f)
{
  double e = 0.5 + rnd(st);
  double vel[3] = {
    1.0 * (2.0 * rnd(st) - 1.0), 0.6 * (2.0 * rnd(st) - 1.0), 0.3 * (2.0 * rnd(st) - 1.0)
  };
  double vm = sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
  for (int c = 0; c < 3; ++c) {
    vel[c] *= vm > 0.9 ? 0.9 / vm : 1.0;
  }
  double q0[4];
  gkyl_wv_sr_ultra_rel_euler_cons_vars(wv, e, vel, q0);
  double norm = sqrt((double)nb), scale = sr_ultra_rel_euler_q(q0);
  for (int m = 0; m < 4; ++m) {
    f[m * nb] = q0[m] * norm;
    for (int k = 1; k < nb; ++k) {
      f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * scale * norm;
    }
  }
}

// Fill an array with random cells over a range.
static void
random_fill(
  const struct gkyl_wv_eqn *wv, int nb, double amp, uint64_t *st, const struct gkyl_range *range,
  struct gkyl_array *fluid
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    random_cell(wv, nb, amp, st, gkyl_array_fetch(fluid, gkyl_range_idx(range, iter.idx)));
  }
}

static void
test_ctor(int cdim)
{
  int cells[3] = {4, 3, 2};
  struct ur_eqn_test et = ur_eqn_test_new(cdim, cells, WV_SR_ULTRA_REL_EULER_RP_HLLC);
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(et.eqn, struct dg_sr_ultra_rel_euler, eqn);
  TEST_CHECK(et.eqn->num_equations == 4);
  TEST_CHECK(et.eqn->vol_term != 0);
  TEST_CHECK(et.eqn->surf_term != 0);
  TEST_CHECK(et.eqn->boundary_surf_term == 0);
  TEST_CHECK(sr_ultra_rel_euler->vol == dg_sr_ultra_rel_euler_vol_kernels[cdim - 1]);
  for (int d = 0; d < cdim; ++d) {
    TEST_CHECK(sr_ultra_rel_euler->surf[d] == dg_sr_ultra_rel_euler_surf_kernels[d][cdim - 1]);
  }
  TEST_CHECK(sr_ultra_rel_euler->prim == et.prim);
  TEST_CHECK(sr_ultra_rel_euler->conf_flux_surf == et.conf_flux_surf);
  ur_eqn_test_release(&et);
}

// Values of the four components of an expansion at the point z of the reference cell.
static void
eval_state(const struct gkyl_basis *basis, const double *z, const double *f, double *u)
{
  for (int m = 0; m < 4; ++m) {
    u[m] = basis->eval_expand(z, &f[m * basis->num_basis]);
  }
}

// Numerical flux of the solver of par between the states ql and qr through a face with the frame
// fr: in the frame, times the area element lenr, back to the Cartesian basis with the reciprocal
// vectors of the frame. Returns the largest speed of the solver.
static double
face_flux(
  const gkyl_sr_ultra_rel_euler_inp *par, const struct gkyl_gr_face_frame *fr, const double *ql,
  const double *qr, double *flux
)
{
  double ql_loc[4], qr_loc[4], flux_loc[4], conorm[3], cotau1[3], cotau2[3];
  sr_ultra_rel_euler_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, ql, ql_loc);
  sr_ultra_rel_euler_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, qr, qr_loc);
  double amax =
    sr_ultra_rel_euler_numerical_flux_func(par->rp_type)(par->gas_gamma, ql_loc, qr_loc, flux_loc);
  for (int m = 0; m < 4; ++m) {
    flux_loc[m] *= fr->lenr;
  }
  gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, conorm, cotau1, cotau2);
  sr_ultra_rel_euler_frame_rot_to_global(cotau1, cotau2, conorm, flux_loc, flux);
  return amax;
}

// The surface term of every direction against the numerical fluxes at the surface
// Gauss-Legendre nodes, integrated with the basis functions: with the orthonormal basis on
// [-1, 1]^cdim, out_k = 2/dx_d sum_n [psi_k(-1, z_n) F(lower face) - psi_k(+1, z_n) F(upper face)].
// The state of each side of a face is its trace times the reciprocal rjac of J of that side, and
// the CFL rate of a face is 3 max(rjac_l, rjac_r) lenr max_n s_n / dx_d, with s_n the largest speed
// of the solver at node n. The terms of the map of the two faces differ on the two sides of each
// face and in each direction, with an area element other than 1.
static void
test_surf(int cdim, enum gkyl_wv_sr_ultra_rel_euler_rp rp_type)
{
  int cells[3] = {4, 4, 4};
  struct ur_eqn_test et = ur_eqn_test_new(cdim, cells, rp_type);
  gkyl_sr_ultra_rel_euler_inp par = {
    .rp_type = rp_type,
    .gas_gamma = gas_gamma,
    .numerical_flux = sr_ultra_rel_euler_numerical_flux_func(rp_type),
  };
  int nb = et.basis.num_basis;
  int nsurf = 1 << (cdim - 1);
  uint64_t st = 5;
  double worst = 0.0, worst_rate = 0.0;
  const double rjac_l[3] = {0.8, 2.0, 0.5}, rjac_c[3] = {1.0 / 1.5, 1.0 / 0.75, 1.0};
  const double rjac_r[3] = {1.0 / 0.75, 0.8, 1.0 / 1.5}, lenr_lo[3] = {1.3, 0.7, 1.1};
  const double lenr_up[3] = {0.9, 1.2, 0.6};
  for (int trial = 0; trial < 50; ++trial) {
    for (int dir = 0; dir < cdim; ++dir) {
      double fl[32], fc[32], fr[32], out[32] = {0.0}, ref[32] = {0.0};
      random_cell(et.wv, nb, 0.02, &st, fl);
      random_cell(et.wv, nb, 0.02, &st, fc);
      random_cell(et.wv, nb, 0.02, &st, fr);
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
      double rate_lo = dg_sr_ultra_rel_euler_flux_surf_kernels[dir][cdim - 1](
        &par, et.grid.dx, g_lo, map_lo, fl, fc, &flux_lo[dir * 4 * nsurf]
      );
      double rate_up = dg_sr_ultra_rel_euler_flux_surf_kernels[dir][cdim - 1](
        &par, et.grid.dx, g_up, map_up, fc, fr, &flux_up[dir * 4 * nsurf]
      );
      et.eqn->surf_term(
        et.eqn, dir, xl, xc, xr, et.grid.dx, et.grid.dx, et.grid.dx, idxl, idxc, idxr, fl, fc, fr,
        out
      );

      double amax_lo = 0.0, amax_up = 0.0;
      for (int n = 0; n < nsurf; ++n) {
        // Transverse coordinates of surface node n.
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
        double q_lr[4], q_cl[4], q_cr[4], q_rl[4], flux_lo[4], flux_up[4];
        eval_state(&et.basis, zp, fl, q_lr);
        eval_state(&et.basis, zm, fc, q_cl);
        eval_state(&et.basis, zp, fc, q_cr);
        eval_state(&et.basis, zm, fr, q_rl);
        for (int m = 0; m < 4; ++m) {
          q_lr[m] *= rjac_l[dir];
          q_cl[m] *= rjac_c[dir];
          q_cr[m] *= rjac_c[dir];
          q_rl[m] *= rjac_r[dir];
        }
        amax_lo = fmax(amax_lo, face_flux(&par, &g_lo[n], q_lr, q_cl, flux_lo));
        amax_up = fmax(amax_up, face_flux(&par, &g_up[n], q_cr, q_rl, flux_up));
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double psi_m = et.basis.eval_expand(zm, ek), psi_p = et.basis.eval_expand(zp, ek);
          for (int m = 0; m < 4; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[dir] * (psi_m * flux_lo[m] - psi_p * flux_up[m]);
          }
        }
      }
      double scale = 0.0;
      for (int i = 0; i < 4 * nb; ++i) {
        scale = fmax(scale, fabs(ref[i]));
      }
      for (int i = 0; i < 4 * nb; ++i) {
        worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
      }
      double rate_lo_ref =
        3.0 * fmax(rjac_l[dir], rjac_c[dir]) * lenr_lo[dir] * amax_lo / et.grid.dx[dir];
      double rate_up_ref =
        3.0 * fmax(rjac_c[dir], rjac_r[dir]) * lenr_up[dir] * amax_up / et.grid.dx[dir];
      worst_rate = fmax(worst_rate, fabs(rate_lo - rate_lo_ref) / rate_lo_ref);
      worst_rate = fmax(worst_rate, fabs(rate_up - rate_up_ref) / rate_up_ref);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("%dx: largest difference from the direct fluxes %.3e", cdim, worst);
  TEST_CHECK(worst_rate < 1.0e-14);
  TEST_MSG("%dx: largest relative difference of the face CFL rates %.3e", cdim, worst_rate);
  ur_eqn_test_release(&et);
}

// The volume term against the integral of the flux of the p = 1 interpolants of the node values
// (3-point Gauss-Legendre per direction, exact for these degree 2 products).
static void
test_vol(int cdim)
{
  int cells[3] = {3, 3, 3};
  struct ur_eqn_test et = ur_eqn_test_new(cdim, cells, WV_SR_ULTRA_REL_EULER_RP_HLLC);
  int nb = et.basis.num_basis;
  uint64_t st = 9;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4 * nb, et.local_ext.volume);
  random_fill(et.wv, nb, 0.02, &st, &et.local_ext, fluid);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(et.calc, &et.local, fluid, et.prim);

  const double g3[3] = {-sqrt(0.6), 0.0, sqrt(0.6)}, w3[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  int npt = cdim == 1 ? 3 : (cdim == 2 ? 9 : 27);
  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    const double *prim = gkyl_array_cfetch(et.prim, loc);
    double xc[3], out[32] = {0.0}, ref[32] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, out);

    // The node primitives are the recovered primitives of the node states.
    for (int n = 0; n < nb; ++n) {
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
      }
      double q[4];
      eval_state(&et.basis, z, f, q);
      struct sr_ultra_rel_euler_prim pr;
      sr_ultra_rel_euler_prim_vars(gas_gamma, q, &pr);
      TEST_CHECK(fabs(pr.v[0] - prim[n]) < 1.0e-14 && fabs(pr.v[1] - prim[nb + n]) < 1.0e-14);
      TEST_CHECK(gkyl_compare(pr.p, prim[3 * nb + n], 1.0e-13));
    }

    // The p = 1 interpolants of the node values of the state and of [v, p].
    for (int ip = 0; ip < npt; ++ip) {
      double z[3], wt = 1.0;
      int r = ip;
      for (int d = 0; d < cdim; ++d) {
        z[d] = g3[r % 3];
        wt *= w3[r % 3];
        r /= 3;
      }
      // Interpolant of node values at z: sum over nodes of the node value times the Lagrange
      // polynomial of the node, prod_d (1 + 3 z_d z_d^n)/2.
      double U[4], V[4] = {0.0};
      eval_state(&et.basis, z, f, U);
      for (int n = 0; n < nb; ++n) {
        double lag = 1.0;
        for (int d = 0; d < cdim; ++d) {
          double zn = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
          lag *= 0.5 * (1.0 + 3.0 * z[d] * zn);
        }
        for (int c = 0; c < 4; ++c) {
          V[c] += lag * prim[c * nb + n];
        }
      }
      for (int d = 0; d < cdim; ++d) {
        double F[4] = {U[1 + d], U[1] * V[d], U[2] * V[d], U[3] * V[d]};
        F[1 + d] += V[3];
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double dpsi = et.basis.eval_grad_expand(d, z, ek);
          for (int m = 0; m < 4; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[d] * wt * dpsi * F[m];
          }
        }
      }
    }
    double scale = 0.0;
    for (int i = 0; i < 4 * nb; ++i) {
      scale = fmax(scale, fabs(ref[i]));
    }
    for (int i = 0; i < 4 * nb; ++i) {
      worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("%dx: largest difference from the integral of the interpolants %.3e", cdim, worst);
  gkyl_array_release(fluid);
  ur_eqn_test_release(&et);
}

// Through the fluid updater on a periodic grid: a uniform state has a zero right-hand side, and
// for random cells the cell averages of the right-hand side sum to zero (the face fluxes cancel).
static void
test_updater(int cdim, enum gkyl_wv_sr_ultra_rel_euler_rp rp_type)
{
  int cells[3] = {6, 5, 4};
  struct ur_eqn_test et = ur_eqn_test_new(cdim, cells, rp_type);
  int nb = et.basis.num_basis;
  struct gkyl_dg_sr_ultra_rel_euler_auxfields aux = {.records = et.records, .prim = et.prim};
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
    .grid = &et.grid,
    .cbasis = &et.basis,
    .conf_range = &et.local,
    .wv_eqn = et.wv,
    .aux_inp = &aux,
    .conf_flux_surf = et.conf_flux_surf,
  });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 4 * nb, et.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);

  for (int kind = 0; kind < 2; ++kind) {
    uint64_t st = 13;
    if (kind == 0) {
      double f0[32];
      random_cell(et.wv, nb, 0.0, &st, f0);
      gkyl_array_clear(fluid, 0.0);
      for (int m = 0; m < 4; ++m) {
        gkyl_array_shiftc(fluid, f0[m * nb], m * nb);
      }
    } else {
      random_fill(et.wv, nb, 0.02, &st, &et.local, fluid);
    }
    // Periodic ghost cells.
    for (int d = 0; d < cdim; ++d) {
      struct gkyl_range skin_lo, skin_up, ghost_lo, ghost_up;
      gkyl_skin_ghost_ranges(
        &skin_lo, &ghost_lo, d, GKYL_LOWER_EDGE, &et.local_ext, (int[]){1, 1, 1}
      );
      gkyl_skin_ghost_ranges(
        &skin_up, &ghost_up, d, GKYL_UPPER_EDGE, &et.local_ext, (int[]){1, 1, 1}
      );
      gkyl_array_copy_range_to_range(fluid, fluid, &ghost_lo, &skin_up);
      gkyl_array_copy_range_to_range(fluid, fluid, &ghost_up, &skin_lo);
    }
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(et.calc, &et.local, fluid, et.prim);
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_updater_fluid_advance(up, &et.local, fluid, cflrate, rhs);

    double sum[4] = {0.0}, scale = 0.0, worst = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local, iter.idx);
      const double *rhs_d = gkyl_array_cfetch(rhs, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      for (int m = 0; m < 4; ++m) {
        sum[m] += rhs_d[m * nb];
        scale = fmax(scale, fabs(f[m * nb]) / et.grid.dx[0]);
      }
      for (int i = 0; kind == 0 && i < 4 * nb; ++i) {
        worst = fmax(worst, fabs(rhs_d[i]));
      }
    }
    if (kind == 0) {
      TEST_CHECK(worst < 1.0e-13 * scale);
      TEST_MSG("%dx: free stream, largest |rhs| %.3e (scale %.3e)", cdim, worst, scale);
    } else {
      for (int m = 0; m < 4; ++m) {
        TEST_CHECK(fabs(sum[m]) < 1.0e-13 * scale * et.local.volume);
        TEST_MSG("%dx: component %d, sum of the cell averages of the rhs %.3e", cdim, m, sum[m]);
      }
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_dg_updater_fluid_release(up);
  ur_eqn_test_release(&et);
}

static void
test_ctor_1x()
{
  test_ctor(1);
}

static void
test_ctor_2x()
{
  test_ctor(2);
}

static void
test_ctor_3x()
{
  test_ctor(3);
}

static void
test_surf_1x()
{
  test_surf(1, WV_SR_ULTRA_REL_EULER_RP_HLLC);
  test_surf(1, WV_SR_ULTRA_REL_EULER_RP_LAX);
}

static void
test_surf_2x()
{
  test_surf(2, WV_SR_ULTRA_REL_EULER_RP_HLL);
}

static void
test_surf_3x()
{
  test_surf(3, WV_SR_ULTRA_REL_EULER_RP_HLLC);
}

static void
test_vol_1x()
{
  test_vol(1);
}

static void
test_vol_2x()
{
  test_vol(2);
}

static void
test_vol_3x()
{
  test_vol(3);
}

static void
test_updater_1x()
{
  test_updater(1, WV_SR_ULTRA_REL_EULER_RP_HLLC);
  test_updater(1, WV_SR_ULTRA_REL_EULER_RP_HLL);
}

static void
test_updater_2x()
{
  test_updater(2, WV_SR_ULTRA_REL_EULER_RP_LAX);
}

static void
test_updater_3x()
{
  test_updater(3, WV_SR_ULTRA_REL_EULER_RP_HLLC);
}

TEST_LIST = {
  {"ctor_1x", test_ctor_1x},
  {"ctor_2x", test_ctor_2x},
  {"ctor_3x", test_ctor_3x},
  {"surf_1x", test_surf_1x},
  {"surf_2x", test_surf_2x},
  {"surf_3x", test_surf_3x},
  {"vol_1x", test_vol_1x},
  {"vol_2x", test_vol_2x},
  {"vol_3x", test_vol_3x},
  {"updater_1x", test_updater_1x},
  {"updater_2x", test_updater_2x},
  {"updater_3x", test_updater_3x},
  {NULL, NULL}
};
