// Tests of the ideal MHD DG equation object (Newtonian and special relativistic): constructor,
// surface term against direct numerical fluxes of the frame solvers and the CFL rates of the faces,
// volume term against the quadrature of the frame fluxes at the interior nodes, free stream and
// conservation through the fluid updater, and the MHD variables (speed bound, GLM damping,
// primitive output) against their node values.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_sr_mhd_priv.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_mhd_frame.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_sr_mhd_frame.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// An MHD equation object on a grid with the identity position map.
struct mhd_eqn_test {
  bool is_sr;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_wave_geom *geom;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *conf_flux_surf; // numerical fluxes on the lower faces of each cell
  struct gkyl_dg_eqn *eqn;
  struct gkyl_dg_calc_mhd_vars *calc;
  struct gkyl_array *prim; // Node primitive variables of the volume term (SR).
};

// rp: the Riemann solver, an enum gkyl_wv_mhd_rp (Newtonian) or gkyl_wv_sr_mhd_rp (SR); mu0: the
// permeability of free space (Newtonian).
static struct mhd_eqn_test
mhd_eqn_test_new_mu0(bool is_sr, int cdim, const int *cells, int rp, double glm_ch, double mu0)
{
  struct mhd_eqn_test et = {.is_sr = is_sr};
  gkyl_cart_modal_serendip(&et.basis, cdim, 1);
  double lower[3] = {0.0, -1.0, 0.5}, upper[3] = {1.0, 1.0, 1.0};
  gkyl_rect_grid_init(&et.grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&et.grid, ghost, &et.local_ext, &et.local);
  et.geom = gkyl_wave_geom_new(&et.grid, &et.local_ext, NULL, NULL, false);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  et.pos_map =
    gkyl_vlasov_position_map_new(&et.grid, &et.local, &et.local_ext, &et.basis, inp_pmap, false);
  enum gkyl_wv_mhd_div_constraint divb = glm_ch > 0.0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
  if (is_sr) {
    et.wv = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = 5.0 / 3.0,
      .rp_type = (enum gkyl_wv_sr_mhd_rp)rp,
      .divergence_constraint = divb,
      .glm_ch = glm_ch,
    });
  } else {
    et.wv = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
      .gas_gamma = 5.0 / 3.0,
      .mu0 = mu0,
      .rp_type = (enum gkyl_wv_mhd_rp)rp,
      .divergence_constraint = divb,
      .glm_ch = glm_ch,
    });
  }
  et.conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&et.basis, 9), et.local_ext.volume);
  et.prim = gkyl_array_new(GKYL_DOUBLE, 5 * et.basis.num_basis, et.local_ext.volume);
  if (is_sr) {
    et.eqn = gkyl_dg_sr_mhd_inew(&(struct gkyl_dg_sr_mhd_inp){
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv,
      .geom = et.geom,
      .pos_map = et.pos_map,
      .prim = et.prim,
      .conf_flux_surf = et.conf_flux_surf,
    });
  } else {
    et.eqn = gkyl_dg_mhd_inew(&(struct gkyl_dg_mhd_inp){
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv,
      .geom = et.geom,
      .pos_map = et.pos_map,
      .conf_flux_surf = et.conf_flux_surf,
    });
  }
  et.calc = gkyl_dg_calc_mhd_vars_inew(&(struct gkyl_dg_calc_mhd_vars_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
  });
  return et;
}

static struct mhd_eqn_test
mhd_eqn_test_new(bool is_sr, int cdim, const int *cells, int rp, double glm_ch)
{
  return mhd_eqn_test_new_mu0(is_sr, cdim, cells, rp, glm_ch, 1.0);
}

static void
mhd_eqn_test_release(struct mhd_eqn_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_dg_calc_mhd_vars_release(et->calc);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_array_release(et->prim);
  gkyl_wv_eqn_release(et->wv);
  gkyl_vlasov_position_map_release(et->pos_map);
  gkyl_wave_geom_release(et->geom);
}

// Random admissible state: density, pressure, velocity (u the four-velocity in SR), field and psi.
static void
random_state(const struct mhd_eqn_test *et, uint64_t *st, double *q)
{
  double rho = 0.5 + rnd(st), pr = 0.2 + rnd(st);
  double u[3] = {rnd(st) - 0.5, rnd(st) - 0.5, 0.5 * rnd(st) - 0.25};
  double B[3] = {rnd(st) - 0.5, 1.5 * rnd(st) - 0.75, rnd(st) - 0.5};
  double psi = 0.2 * rnd(st) - 0.1;
  if (et->is_sr) {
    gkyl_wv_sr_mhd_cons_vars(et->wv, rho, pr / rho, u, B, psi, q);
  } else {
    double gas_gamma = gkyl_wv_mhd_gas_gamma(et->wv);
    q[0] = rho;
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * u[i];
      q[5 + i] = B[i];
    }
    q[8] = psi;
    q[4] = pr / (gas_gamma - 1.0) + 0.5 * rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) +
           0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) + 0.5 * psi * psi;
  }
}

// Random cell: an admissible average plus slopes of relative size amp (admissible at the nodes
// for the amplitudes used here).
static void
random_cell(const struct mhd_eqn_test *et, double amp, uint64_t *st, double *f)
{
  int nb = et->basis.num_basis;
  double q0[9];
  random_state(et, st, q0);
  double norm = sqrt((double)nb);
  for (int m = 0; m < 9; ++m) {
    f[m * nb] = q0[m] * norm;
    // The slopes of the energy are a small fraction of the internal energy.
    double scale = m == 4 ? 0.2 * q0[4] : fmax(fabs(q0[m]), 0.1);
    for (int k = 1; k < nb; ++k) {
      f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * scale * norm;
    }
  }
}

// Fill an array with random cells over a range.
static void
random_fill(
  const struct mhd_eqn_test *et, double amp, uint64_t *st, const struct gkyl_range *range,
  struct gkyl_array *fluid
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    random_cell(et, amp, st, gkyl_array_fetch(fluid, gkyl_range_idx(range, iter.idx)));
  }
}

// Values of the nine components of an expansion at the point z of the reference cell.
static void
eval_state(const struct gkyl_basis *basis, const double *z, const double *f, double *u)
{
  for (int m = 0; m < 9; ++m) {
    u[m] = basis->eval_expand(z, &f[m * basis->num_basis]);
  }
}

// Numerical flux along direction dir of the face with geometry g between the states ql and qr, and
// the largest speed of the solver (the frame solvers multiply the flux by lenr).
static double
face_flux(
  const struct mhd_eqn_test *et, const struct gkyl_wave_cell_geom *g, int dir, const double *ql,
  const double *qr, double *flux
)
{
  double ql_loc[9], qr_loc[9], flux_loc[9], amax;
  gkyl_mhd_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], ql, ql_loc);
  gkyl_mhd_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], qr, qr_loc);
  if (et->is_sr) {
    const gkyl_sr_mhd_inp *par = &container_of(et->eqn, struct dg_sr_mhd, eqn)->par;
    struct gkyl_sr_mhd_face face = {.lenr = g->lenr[dir], .shift = 0.0};
    amax = gkyl_sr_mhd_frame_numerical_flux_func(par->rp_type)(
      par->divb, &par->eos, par->ch, &face, ql_loc, qr_loc, flux_loc
    );
  } else {
    const gkyl_mhd_inp *par = &container_of(et->eqn, struct dg_mhd, eqn)->par;
    amax = gkyl_mhd_frame_numerical_flux(
      gkyl_mhd_frame_waves_func(par->rp_type), gkyl_mhd_frame_num_waves(par->rp_type), par->divb,
      par->gas_gamma, par->ch, g->lenr[dir], ql_loc, qr_loc, flux_loc
    );
  }
  gkyl_mhd_frame_rot_to_global(g->tau1[dir], g->tau2[dir], g->norm[dir], flux_loc, flux);
  return amax;
}

// Physical flux along direction dir (Cartesian frame of the wave geometry of the cell).
static void
phys_flux(
  const struct mhd_eqn_test *et, const struct gkyl_wave_cell_geom *g, int dir, const double *q,
  double *flux
)
{
  double q_loc[9], flux_loc[9];
  gkyl_mhd_frame_rot_to_local(g->tau1[dir], g->tau2[dir], g->norm[dir], q, q_loc);
  bool is_glm = gkyl_wv_mhd_divergence_constraint(et->wv) == GKYL_MHD_DIVB_GLM;
  double ch = is_glm ? gkyl_wv_mhd_glm_ch(et->wv) : 0.0;
  if (et->is_sr) {
    const gkyl_sr_mhd_inp *par = &container_of(et->eqn, struct dg_sr_mhd, eqn)->par;
    struct gkyl_sr_mhd_prim p;
    gkyl_sr_mhd_frame_prim(&par->eos, q_loc, &p);
    gkyl_sr_mhd_frame_flux(ch, q_loc, &p, flux_loc);
  } else {
    gkyl_mhd_frame_flux(gkyl_wv_mhd_gas_gamma(et->wv), ch, q_loc, flux_loc);
  }
  gkyl_mhd_frame_rot_to_global(g->tau1[dir], g->tau2[dir], g->norm[dir], flux_loc, flux);
}

// Interface flux kernel of the object with its parameters: the CFL rate of the face.
static double
kernel_flux(
  const struct mhd_eqn_test *et, int dir, const double *jac_l, const double *jac_r,
  const struct gkyl_wave_cell_geom *g, const double *fl, const double *fr, double *flux
)
{
  if (et->is_sr) {
    const struct dg_sr_mhd *sr_mhd = container_of(et->eqn, struct dg_sr_mhd, eqn);
    return sr_mhd->flux_surf[dir](&sr_mhd->par, et->grid.dx, jac_l, jac_r, g, fl, fr, flux);
  }
  const struct dg_mhd *mhd = container_of(et->eqn, struct dg_mhd, eqn);
  return mhd->flux_surf[dir](&mhd->par, et->grid.dx, jac_l, jac_r, g, fl, fr, flux);
}

// The terms, the kernels and the parameters of the object (test_surf checks that the function of
// the Riemann solver is that of rp_type).
static void
test_ctor(bool is_sr, int cdim)
{
  int cells[3] = {4, 3, 2};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, 0, 0.875);
  TEST_CHECK(et.eqn->num_equations == 9);
  TEST_CHECK(et.eqn->vol_term != 0);
  TEST_CHECK(et.eqn->surf_term != 0);
  TEST_CHECK(et.eqn->face_flux_term != 0);
  TEST_CHECK(et.eqn->boundary_surf_term == 0);
  if (is_sr) {
    struct dg_sr_mhd *sr_mhd = container_of(et.eqn, struct dg_sr_mhd, eqn);
    TEST_CHECK(sr_mhd->vol == dg_sr_mhd_vol_kernels[cdim - 1]);
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(sr_mhd->surf[d] == dg_sr_mhd_surf_kernels[d][cdim - 1]);
      TEST_CHECK(sr_mhd->flux_surf[d] == dg_sr_mhd_flux_surf_kernels[d][cdim - 1]);
    }
    TEST_CHECK(sr_mhd->par.rp_type == WV_SR_MHD_RP_HLLD);
    TEST_CHECK(sr_mhd->par.numerical_flux != 0);
    TEST_CHECK(sr_mhd->par.divb == GKYL_MHD_DIVB_GLM);
    TEST_CHECK(sr_mhd->par.ch == 0.875);
    gkyl_dg_sr_mhd_set_glm_ch(et.eqn, 0.75);
    TEST_CHECK(sr_mhd->par.ch == 0.75);
    TEST_CHECK(sr_mhd->conf_flux_surf == et.conf_flux_surf && sr_mhd->prim == et.prim);
  } else {
    struct dg_mhd *mhd = container_of(et.eqn, struct dg_mhd, eqn);
    TEST_CHECK(mhd->vol == dg_mhd_vol_kernels[cdim - 1]);
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(mhd->surf[d] == dg_mhd_surf_kernels[d][cdim - 1]);
      TEST_CHECK(mhd->flux_surf[d] == dg_mhd_flux_surf_kernels[d][cdim - 1]);
    }
    enum gkyl_wv_mhd_rp rp = (enum gkyl_wv_mhd_rp)0;
    TEST_CHECK(mhd->par.rp_type == rp);
    TEST_CHECK(mhd->par.waves != 0);
    TEST_CHECK(mhd->par.num_waves == gkyl_mhd_frame_num_waves(rp));
    TEST_CHECK(mhd->par.divb == GKYL_MHD_DIVB_GLM);
    TEST_CHECK(mhd->par.ch == 0.875);
    gkyl_dg_mhd_set_glm_ch(et.eqn, 0.75);
    TEST_CHECK(mhd->par.ch == 0.75);
    TEST_CHECK(mhd->conf_flux_surf == et.conf_flux_surf);
  }
  mhd_eqn_test_release(&et);
}

// The surface term of every direction against the numerical fluxes at the surface Gauss-Legendre
// nodes, integrated with the basis functions: with the orthonormal basis on [-1, 1]^cdim,
// out_k = 2/dx_d sum_n [psi_k(-1, z_n) F(lower face) - psi_k(+1, z_n) F(upper face)]. The CFL rate
// of a face is 3 max(1/J) max_n s_n / dx_d, with s_n the largest speed of the solver at node n
// (at least c_h with GLM) and J the position-map Jacobians of the two cells.
static void
test_surf(bool is_sr, int cdim, int rp, double glm_ch)
{
  int cells[3] = {4, 4, 4};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, rp, glm_ch);
  int nb = et.basis.num_basis;
  int nsurf = 1 << (cdim - 1);
  uint64_t st = 5;
  double worst = 0.0, worst_rate = 0.0;
  const double jac_l[6] = {1.25, 1.25, 0.5, 0.5, 2.0, 2.0};
  const double jac_c[6] = {1.5, 1.5, 0.75, 0.75, 1.0, 1.0};
  const double jac_r[6] = {0.75, 0.75, 1.25, 1.25, 1.5, 1.5};
  for (int trial = 0; trial < 50; ++trial) {
    for (int dir = 0; dir < cdim; ++dir) {
      double fl[72], fc[72], fr[72], out[72] = {0.0}, ref[72] = {0.0};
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
      const struct gkyl_wave_cell_geom *g_lo = gkyl_wave_geom_get(et.geom, idxc);
      const struct gkyl_wave_cell_geom *g_up = gkyl_wave_geom_get(et.geom, idxr);
      double *flux_lo = gkyl_array_fetch(et.conf_flux_surf, gkyl_range_idx(&et.local_ext, idxc));
      double *flux_up = gkyl_array_fetch(et.conf_flux_surf, gkyl_range_idx(&et.local_ext, idxr));
      double rate_lo = kernel_flux(&et, dir, jac_l, jac_c, g_lo, fl, fc, &flux_lo[dir * 9 * nsurf]);
      double rate_up = kernel_flux(&et, dir, jac_c, jac_r, g_up, fc, fr, &flux_up[dir * 9 * nsurf]);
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
        double q_lr[9], q_cl[9], q_cr[9], q_rl[9], fn_lo[9], fn_up[9];
        eval_state(&et.basis, zp, fl, q_lr);
        eval_state(&et.basis, zm, fc, q_cl);
        eval_state(&et.basis, zp, fc, q_cr);
        eval_state(&et.basis, zm, fr, q_rl);
        amax_lo = fmax(amax_lo, face_flux(&et, g_lo, dir, q_lr, q_cl, fn_lo));
        amax_up = fmax(amax_up, face_flux(&et, g_up, dir, q_cr, q_rl, fn_up));
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double psi_m = et.basis.eval_expand(zm, ek), psi_p = et.basis.eval_expand(zp, ek);
          for (int m = 0; m < 9; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[dir] * (psi_m * fn_lo[m] - psi_p * fn_up[m]);
          }
        }
      }
      double scale = 0.0;
      for (int i = 0; i < 9 * nb; ++i) {
        scale = fmax(scale, fabs(ref[i]));
      }
      for (int i = 0; i < 9 * nb; ++i) {
        worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
      }
      double rjac_c = 1.0 / jac_c[2 * dir];
      double rate_lo_ref = 3.0 * fmax(1.0 / jac_l[2 * dir], rjac_c) * amax_lo / et.grid.dx[dir];
      double rate_up_ref = 3.0 * fmax(rjac_c, 1.0 / jac_r[2 * dir]) * amax_up / et.grid.dx[dir];
      worst_rate = fmax(worst_rate, fabs(rate_lo - rate_lo_ref) / rate_lo_ref);
      worst_rate = fmax(worst_rate, fabs(rate_up - rate_up_ref) / rate_up_ref);
      if (glm_ch > 0.0) {
        TEST_CHECK(amax_lo >= glm_ch && amax_up >= glm_ch);
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG(
    "%s %dx rp %d: largest difference from the direct fluxes %.3e", is_sr ? "SR" : "Newtonian",
    cdim, rp, worst
  );
  TEST_CHECK(worst_rate < 1.0e-14);
  TEST_MSG("%dx: largest relative difference of the face CFL rates %.3e", cdim, worst_rate);
  mhd_eqn_test_release(&et);
}

// The volume term against the 2^cdim-node Gauss-Legendre quadrature of the physical flux:
// out_k = sum_d 2/dx_d sum_n F_d(q(z_n)) dpsi_k/dz_d(z_n) (unit weights), with the flux of each
// direction in the frame of the wave geometry (an independent rotation from that of the kernels).
static void
test_vol(bool is_sr, int cdim, double glm_ch)
{
  int cells[3] = {3, 3, 3};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, 0, glm_ch);
  int nb = et.basis.num_basis;
  uint64_t st = 9;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  random_fill(&et, 0.05, &st, &et.local_ext, fluid);
  if (is_sr) {
    gkyl_dg_calc_mhd_vars_advance(et.calc, &et.local, fluid, et.prim);
  }

  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    double xc[3], out[72] = {0.0}, ref[72] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, out);

    const struct gkyl_wave_cell_geom *g = gkyl_wave_geom_get(et.geom, iter.idx);
    for (int n = 0; n < nb; ++n) {
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (n >> d) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
      }
      double q[9];
      eval_state(&et.basis, z, f, q);
      for (int d = 0; d < cdim; ++d) {
        double F[9];
        phys_flux(&et, g, d, q, F);
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double dpsi = et.basis.eval_grad_expand(d, z, ek);
          for (int m = 0; m < 9; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[d] * dpsi * F[m];
          }
        }
      }
    }
    double scale = 0.0;
    for (int i = 0; i < 9 * nb; ++i) {
      scale = fmax(scale, fabs(ref[i]));
    }
    for (int i = 0; i < 9 * nb; ++i) {
      worst = fmax(worst, fabs(out[i] - ref[i]) / scale);
    }
  }
  // SR: the recovery of the rotated state agrees with that of the kernels to its tolerance.
  double tol = is_sr ? 1.0e-11 : 1.0e-13;
  TEST_CHECK(worst < tol);
  TEST_MSG(
    "%s %dx: largest difference from the quadrature of the fluxes %.3e", is_sr ? "SR" : "Newtonian",
    cdim, worst
  );
  gkyl_array_release(fluid);
  mhd_eqn_test_release(&et);
}

// Through the fluid updater on a periodic grid: a uniform state has a zero right-hand side, and
// for random cells the cell averages of the right-hand side sum to zero (the face fluxes cancel).
static void
test_updater(bool is_sr, int cdim, int rp, double glm_ch)
{
  int cells[3] = {6, 5, 4};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, rp, glm_ch);
  int nb = et.basis.num_basis;
  struct gkyl_dg_sr_mhd_auxfields aux_inp = {.prim = et.prim};
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
    .grid = &et.grid,
    .cbasis = &et.basis,
    .conf_range = &et.local,
    .wv_eqn = et.wv,
    .geom = et.geom,
    .pos_map = et.pos_map,
    .aux_inp = is_sr ? &aux_inp : 0,
    .conf_flux_surf = et.conf_flux_surf,
  });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);

  for (int kind = 0; kind < 2; ++kind) {
    uint64_t st = 13;
    if (kind == 0) {
      double f0[72];
      random_cell(&et, 0.0, &st, f0);
      gkyl_array_clear(fluid, 0.0);
      for (int m = 0; m < 9; ++m) {
        gkyl_array_shiftc(fluid, f0[m * nb], m * nb);
      }
    } else {
      random_fill(&et, 0.05, &st, &et.local, fluid);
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
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    if (is_sr) {
      gkyl_dg_calc_mhd_vars_advance(et.calc, &et.local, fluid, et.prim);
    }
    gkyl_dg_updater_fluid_advance(up, &et.local, fluid, cflrate, rhs);

    double sum[9] = {0.0}, scale = 0.0, worst = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local, iter.idx);
      const double *rhs_d = gkyl_array_cfetch(rhs, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      for (int m = 0; m < 9; ++m) {
        sum[m] += rhs_d[m * nb];
        scale = fmax(scale, fabs(f[m * nb]) / et.grid.dx[0]);
      }
      for (int i = 0; kind == 0 && i < 9 * nb; ++i) {
        worst = fmax(worst, fabs(rhs_d[i]));
      }
    }
    if (kind == 0) {
      TEST_CHECK(worst < 1.0e-13 * scale);
      TEST_MSG("%dx: free stream, largest |rhs| %.3e (scale %.3e)", cdim, worst, scale);
    } else {
      for (int m = 0; m < 9; ++m) {
        TEST_CHECK(fabs(sum[m]) < 1.0e-13 * scale * et.local.volume);
        TEST_MSG("%dx: component %d, sum of the cell averages of the rhs %.3e", cdim, m, sum[m]);
      }
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_dg_updater_fluid_release(up);
  mhd_eqn_test_release(&et);
}

// The MHD variables against their node values: the node primitive variables of SR MHD are those of
// the state at the node, the speed bound is the largest over the nodes, the
// GLM damping of psi is -rate psi (every coefficient) and that of the Newtonian energy the
// expansion of -rate psi^2 at the nodes, and the primitive output takes the node primitives.
static void
test_vars(bool is_sr, int cdim)
{
  int cells[3] = {3, 3, 3};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, 0, 1.0);
  int nb = et.basis.num_basis;
  uint64_t st = 17;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *speed = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, 5 * nb, et.local_ext.volume);
  random_fill(&et, 0.05, &st, &et.local_ext, fluid);
  gkyl_array_clear(rhs, 0.0);
  // The source of the equation object: the damping of psi at the rate alpha c_h/dx_damp.
  gkyl_wv_mhd_set_glm_dx_damp(et.wv, 0.5);
  double rate = gkyl_wv_mhd_glm_alpha(et.wv) * gkyl_wv_mhd_glm_ch(et.wv) / 0.5;
  gkyl_dg_calc_mhd_vars_max_speed(et.calc, &et.local, fluid, speed);
  gkyl_dg_calc_mhd_vars_eqn_source(et.calc, &et.local, fluid, rhs);
  gkyl_dg_calc_mhd_vars_prim_out(et.calc, &et.local, fluid, prim);
  const struct sr_euler_eos *eos = &container_of(et.wv, struct wv_sr_mhd, eqn)->eos;
  double gas_gamma = is_sr ? 0.0 : gkyl_wv_mhd_gas_gamma(et.wv);

  if (is_sr) {
    gkyl_dg_calc_mhd_vars_advance(et.calc, &et.local, fluid, et.prim);
  }

  double worst_speed = 0.0, worst_glm = 0.0, worst_prim = 0.0, worst_node = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    const double *r = gkyl_array_cfetch(rhs, loc);
    const double *pr = gkyl_array_cfetch(prim, loc);
    double smax = 0.0;
    for (int n = 0; n < nb; ++n) {
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (n >> d) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
      }
      double q[9], v[5], s;
      eval_state(&et.basis, z, f, q);
      if (is_sr) {
        struct gkyl_sr_mhd_prim p;
        gkyl_sr_mhd_frame_prim(eos, q, &p);
        s = gkyl_sr_mhd_frame_speed_bound(&p);
        v[0] = p.rho;
        v[1] = p.v[0];
        v[2] = p.v[1];
        v[3] = p.v[2];
        v[4] = p.rho * p.theta;
        const double *pn = gkyl_array_cfetch(et.prim, loc);
        // Node n in the order of gkyl_dg_conf_nodal (the last direction fastest).
        int nq = 0;
        for (int d = 0; d < cdim; ++d) {
          nq = 2 * nq + (z[d] > 0.0 ? 1 : 0);
        }
        const double node_ref[5] = {p.v[0], p.v[1], p.v[2], p.rho * p.theta, 1.0 / (p.w * p.w)};
        for (int c = 0; c < 5; ++c) {
          worst_node = fmax(worst_node, fabs(pn[c * nb + nq] - node_ref[c]));
        }
      } else {
        double u2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (q[0] * q[0]);
        double b2 = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / q[0];
        double pg = gkyl_mhd_frame_pressure(gas_gamma, q);
        s = sqrt(u2) + sqrt(gas_gamma * pg / q[0] + b2);
        v[0] = q[0];
        v[1] = q[1] / q[0];
        v[2] = q[2] / q[0];
        v[3] = q[3] / q[0];
        v[4] = pg;
      }
      smax = fmax(smax, s);
      // The expansions take the node values.
      for (int c = 0; c < 5; ++c) {
        double val = et.basis.eval_expand(z, &pr[c * nb]);
        worst_prim = fmax(worst_prim, fabs(val - v[c]) / fmax(fabs(v[c]), 1.0));
      }
      double dE = et.basis.eval_expand(z, &r[4 * nb]);
      double dE_ref = is_sr ? 0.0 : -rate * q[8] * q[8];
      worst_glm = fmax(worst_glm, fabs(dE - dE_ref));
    }
    double s_cell = ((const double *)gkyl_array_cfetch(speed, loc))[0];
    worst_speed = fmax(worst_speed, fabs(s_cell - smax) / smax);
    for (int k = 0; k < nb; ++k) {
      worst_glm = fmax(worst_glm, fabs(r[8 * nb + k] + rate * f[8 * nb + k]));
      for (int m = 0; m < 8; ++m) {
        if (m != 4) {
          worst_glm = fmax(worst_glm, fabs(r[m * nb + k]));
        }
      }
    }
  }
  TEST_CHECK(worst_speed < 1.0e-14);
  TEST_MSG("%dx: largest relative difference of the speed bound %.3e", cdim, worst_speed);
  TEST_CHECK(worst_glm < 1.0e-14);
  TEST_MSG("%dx: largest difference of the GLM damping %.3e", cdim, worst_glm);
  TEST_CHECK(worst_node < 1.0e-12);
  TEST_MSG("%dx: largest difference of the node primitive variables %.3e", cdim, worst_node);
  TEST_CHECK(worst_prim < 1.0e-13);
  TEST_MSG("%dx: largest relative difference of the primitive output %.3e", cdim, worst_prim);

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(speed);
  gkyl_array_release(prim);
  mhd_eqn_test_release(&et);
}

// Units of Newtonian MHD: with the permeability mu_0 = 4 and a state whose field and psi are twice
// those of a state of mu_0 = 1 (the same field over sqrt(mu_0)), the update (volume and surface
// terms), the damping of psi and their rates have the field and psi components doubled and the
// others unchanged, and the CFL rate, the speed bound and the primitive variables are the same
// (the factors are powers of 2: bit for bit).
static void
test_mu0(int cdim, int rp, double glm_ch)
{
  int cells[3] = {5, 4, 3};
  struct mhd_eqn_test ets[2];
  struct gkyl_dg_updater_fluid *ups[2];
  struct gkyl_array *fluid[2], *rhs[2], *cflrate[2], *speed[2], *prim[2];
  for (int k = 0; k < 2; ++k) {
    ets[k] = mhd_eqn_test_new_mu0(false, cdim, cells, rp, glm_ch, k == 0 ? 1.0 : 4.0);
    ups[k] = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
      .grid = &ets[k].grid,
      .cbasis = &ets[k].basis,
      .conf_range = &ets[k].local,
      .wv_eqn = ets[k].wv,
      .geom = ets[k].geom,
      .pos_map = ets[k].pos_map,
      .conf_flux_surf = ets[k].conf_flux_surf,
    });
  }
  int nb = ets[0].basis.num_basis;
  long ncells = ets[0].local_ext.volume;
  for (int k = 0; k < 2; ++k) {
    fluid[k] = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ncells);
    rhs[k] = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ncells);
    cflrate[k] = gkyl_array_new(GKYL_DOUBLE, 1, ncells);
    speed[k] = gkyl_array_new(GKYL_DOUBLE, 1, ncells);
    prim[k] = gkyl_array_new(GKYL_DOUBLE, 5 * nb, ncells);
    gkyl_array_clear(rhs[k], 0.0);
    gkyl_array_clear(cflrate[k], 0.0);
  }
  uint64_t st = 23;
  random_fill(&ets[0], 0.05, &st, &ets[0].local_ext, fluid[0]);
  gkyl_array_copy(fluid[1], fluid[0]);
  for (long loc = 0; loc < ncells; ++loc) {
    double *f = gkyl_array_fetch(fluid[1], loc);
    for (int i = 5 * nb; i < 9 * nb; ++i) {
      f[i] *= 2.0;
    }
  }
  for (int k = 0; k < 2; ++k) {
    gkyl_dg_updater_fluid_advance(ups[k], &ets[k].local, fluid[k], cflrate[k], rhs[k]);
    gkyl_wv_mhd_set_glm_dx_damp(ets[k].wv, 0.5);
    gkyl_dg_calc_mhd_vars_eqn_source(ets[k].calc, &ets[k].local, fluid[k], rhs[k]);
    gkyl_dg_calc_mhd_vars_max_speed(ets[k].calc, &ets[k].local, fluid[k], speed[k]);
    gkyl_dg_calc_mhd_vars_prim_out(ets[k].calc, &ets[k].local, fluid[k], prim[k]);
  }

  bool is_same = true;
  double rhs_size = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ets[0].local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ets[0].local, iter.idx);
    const double *r1 = gkyl_array_cfetch(rhs[0], loc), *r4 = gkyl_array_cfetch(rhs[1], loc);
    for (int i = 0; i < 9 * nb; ++i) {
      is_same = is_same && r4[i] == (i < 5 * nb ? 1.0 : 2.0) * r1[i];
      rhs_size = fmax(rhs_size, fabs(r1[i]));
    }
    const double *c1 = gkyl_array_cfetch(cflrate[0], loc), *c4 = gkyl_array_cfetch(cflrate[1], loc);
    const double *s1 = gkyl_array_cfetch(speed[0], loc), *s4 = gkyl_array_cfetch(speed[1], loc);
    is_same = is_same && c1[0] == c4[0] && c1[0] > 0.0 && s1[0] == s4[0] && s1[0] > 0.0;
    const double *p1 = gkyl_array_cfetch(prim[0], loc), *p4 = gkyl_array_cfetch(prim[1], loc);
    for (int i = 0; i < 5 * nb; ++i) {
      is_same = is_same && p1[i] == p4[i];
    }
  }
  TEST_CHECK(is_same && rhs_size > 0.0);
  TEST_MSG("%dx, solver %d, c_h %g", cdim, rp, glm_ch);

  for (int k = 0; k < 2; ++k) {
    gkyl_array_release(fluid[k]);
    gkyl_array_release(rhs[k]);
    gkyl_array_release(cflrate[k]);
    gkyl_array_release(speed[k]);
    gkyl_array_release(prim[k]);
    gkyl_dg_updater_fluid_release(ups[k]);
    mhd_eqn_test_release(&ets[k]);
  }
}

static void
test_mu0_all()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_mu0(cdim, WV_MHD_RP_ROE, 1.5);
    test_mu0(cdim, WV_MHD_RP_HLLD, 1.5);
    test_mu0(cdim, WV_MHD_RP_HLL, 0.0);
    test_mu0(cdim, WV_MHD_RP_LAX, 1.5);
  }
}

static void
test_ctor_all()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_ctor(false, cdim);
    test_ctor(true, cdim);
  }
}

static void
test_surf_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_surf(false, cdim, WV_MHD_RP_ROE, 0.0);
    test_surf(false, cdim, WV_MHD_RP_ROE, 1.5);
    test_surf(false, cdim, WV_MHD_RP_HLL, 1.5);
    test_surf(false, cdim, WV_MHD_RP_LAX, 1.5);
    test_surf(false, cdim, WV_MHD_RP_HLLD, 1.5);
  }
}

static void
test_surf_sr_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_surf(true, cdim, WV_SR_MHD_RP_HLL, 0.0);
    test_surf(true, cdim, WV_SR_MHD_RP_HLL, 0.9);
    test_surf(true, cdim, WV_SR_MHD_RP_LAX, 0.9);
    test_surf(true, cdim, WV_SR_MHD_RP_HLLD, 0.9);
  }
}

static void
test_vol_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_vol(false, cdim, 0.0);
    test_vol(false, cdim, 1.5);
  }
}

static void
test_vol_sr_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_vol(true, cdim, 0.0);
    test_vol(true, cdim, 0.9);
  }
}

static void
test_updater_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_updater(false, cdim, WV_MHD_RP_ROE, 1.5);
    test_updater(false, cdim, WV_MHD_RP_HLL, 0.0);
    test_updater(false, cdim, WV_MHD_RP_HLLD, 1.5);
  }
}

static void
test_updater_sr_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_updater(true, cdim, WV_SR_MHD_RP_HLL, 0.9);
    test_updater(true, cdim, WV_SR_MHD_RP_HLLD, 0.9);
  }
}

static void
test_vars_all()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_vars(false, cdim);
    test_vars(true, cdim);
  }
}

TEST_LIST = {
  {"ctor", test_ctor_all},
  {"surf_mhd", test_surf_mhd},
  {"surf_sr_mhd", test_surf_sr_mhd},
  {"vol_mhd", test_vol_mhd},
  {"vol_sr_mhd", test_vol_sr_mhd},
  {"updater_mhd", test_updater_mhd},
  {"updater_sr_mhd", test_updater_sr_mhd},
  {"vars", test_vars_all},
  {"mu0", test_mu0_all},
  {NULL, NULL}
};
