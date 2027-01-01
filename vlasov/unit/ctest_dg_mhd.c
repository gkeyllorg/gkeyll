// Tests of the ideal MHD DG equation objects (Newtonian and special relativistic) on the node geometry of
// the geometry of the grid: constructor; surface term against direct numerical fluxes of the frame
// solvers and the CFL rates of the faces, with terms of the map that differ on the two sides of
// each face and an area element other than 1; the fluxes of the faces of copy and reflecting edges
// against the numerical fluxes of the trace of the boundary cell and its exterior state; volume term
// against the quadrature of the fluxes along J e^a at the interior nodes, with terms of the map that
// differ at each node; free stream, conservation and reflecting walls through the fluid updater;
// and the MHD variables (speed bound, GLM damping, primitive output) against their node values.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_sr_mhd_priv.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_mhd_frame.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_sr_mhd_frame.h>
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

// An MHD equation object on a grid with the node geometry of the identity map.
struct mhd_eqn_test {
  bool is_sr;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_node_geom *node_geom; // node geometry of the identity map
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
  et.node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &et.grid,
    .conf_basis = &et.basis,
    .range = &et.local_ext,
  });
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
      .node_geom = et.node_geom,
      .prim = et.prim,
      .conf_flux_surf = et.conf_flux_surf,
    });
  } else {
    et.eqn = gkyl_dg_mhd_inew(&(struct gkyl_dg_mhd_inp){
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv,
      .node_geom = et.node_geom,
      .conf_flux_surf = et.conf_flux_surf,
    });
  }
  et.calc = gkyl_dg_calc_mhd_vars_inew(&(struct gkyl_dg_calc_mhd_vars_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
    .node_geom = et.node_geom,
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
  gkyl_dg_node_geom_release(et->node_geom);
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

// Coordinates of interior node n of the reference cell in the node order of gkyl_dg_conf_nodal
// (2 Gauss-Legendre nodes per direction, the last direction fastest).
static void
node_coord(int cdim, int n, double *z)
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

// Numerical flux of the solver of the object between the states ql and qr in a frame, with the
// flux and the speeds scaled by lenr. Returns the largest speed times lenr.
static double
frame_flux(
  const struct mhd_eqn_test *et, double lenr, const double *ql, const double *qr, double *flux
)
{
  if (et->is_sr) {
    const gkyl_sr_mhd_inp *par = &container_of(et->eqn, struct dg_sr_mhd, eqn)->par;
    struct gkyl_sr_mhd_face face = {.lenr = lenr, .shift = 0.0};
    return gkyl_sr_mhd_frame_numerical_flux_func(par->rp_type)(
      par->divb, &par->eos, par->ch, &face, ql, qr, flux
    );
  }
  const gkyl_mhd_inp *par = &container_of(et->eqn, struct dg_mhd, eqn)->par;
  return gkyl_mhd_frame_numerical_flux(
    gkyl_mhd_frame_waves_func(par->rp_type), gkyl_mhd_frame_num_waves(par->rp_type), par->divb,
    par->gas_gamma, par->ch, lenr, ql, qr, flux
  );
}

// A flux in the frame fr back to the Cartesian basis, with the reciprocal vectors of the frame.
static void
frame_to_global(const struct gkyl_gr_face_frame *fr, const double *flux_loc, double *flux)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, conorm, cotau1, cotau2);
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, flux_loc, flux);
}

// Numerical flux between the states ql and qr through a face with the frame fr: in the frame, times
// the area element lenr, back to the Cartesian basis. Returns the largest speed times lenr.
static double
face_flux(
  const struct mhd_eqn_test *et, const struct gkyl_gr_face_frame *fr, const double *ql,
  const double *qr, double *flux
)
{
  double ql_loc[9], qr_loc[9], flux_loc[9];
  gkyl_mhd_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, ql, ql_loc);
  gkyl_mhd_frame_rot_to_local(fr->tau1, fr->tau2, fr->norm, qr, qr_loc);
  double amax = frame_flux(et, fr->lenr, ql_loc, qr_loc, flux_loc);
  frame_to_global(fr, flux_loc, flux);
  return amax;
}

// Physical flux along the Cartesian direction i: in the frame whose normal is e_i (with the
// tangents e_{i+1} and e_{i+2}, cyclically), back to the Cartesian basis.
static void
phys_flux(const struct mhd_eqn_test *et, int i, const double *q, double *flux)
{
  double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0};
  norm[i] = 1.0;
  tau1[(i + 1) % 3] = 1.0;
  tau2[(i + 2) % 3] = 1.0;
  double q_loc[9], flux_loc[9];
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q, q_loc);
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
  gkyl_mhd_frame_rot_to_global(tau1, tau2, norm, flux_loc, flux);
}

// Interface flux kernel of the object with its parameters, the frames and the terms of the map of
// the face: the CFL rate of the face.
static double
kernel_flux(
  const struct mhd_eqn_test *et, int dir, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fl, const double *fr, double *flux
)
{
  if (et->is_sr) {
    const struct dg_sr_mhd *sr_mhd = container_of(et->eqn, struct dg_sr_mhd, eqn);
    return sr_mhd->flux_surf[dir](&sr_mhd->par, et->grid.dx, frame, map, fl, fr, flux);
  }
  const struct dg_mhd *mhd = container_of(et->eqn, struct dg_mhd, eqn);
  return mhd->flux_surf[dir](&mhd->par, et->grid.dx, frame, map, fl, fr, flux);
}

// Edge flux kernel of the object with its parameters: the CFL rate of the face.
static double
kernel_edge_flux(
  const struct mhd_eqn_test *et, int dir, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall,
  const double *f_skin, double *flux
)
{
  if (et->is_sr) {
    const struct dg_sr_mhd *sr_mhd = container_of(et->eqn, struct dg_sr_mhd, eqn);
    return sr_mhd->edge_flux_surf[dir](
      &sr_mhd->par, et->grid.dx, frame, map, frame_ext, map_ext, edge_sign, ext_side, is_wall,
      f_skin, flux
    );
  }
  const struct dg_mhd *mhd = container_of(et->eqn, struct dg_mhd, eqn);
  return mhd->edge_flux_surf[dir](
    &mhd->par, et->grid.dx, frame, map, frame_ext, map_ext, edge_sign, ext_side, is_wall, f_skin,
    flux
  );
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
      TEST_CHECK(sr_mhd->edge_flux_surf[d] == dg_sr_mhd_edge_flux_surf_kernels[d][cdim - 1]);
    }
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      TEST_CHECK(sr_mhd->bc[e] == GKYL_DG_FLUID_FLUX_BC_NONE);
    }
    TEST_CHECK(sr_mhd->par.rp_type == WV_SR_MHD_RP_HLLD);
    TEST_CHECK(sr_mhd->par.numerical_flux != 0);
    TEST_CHECK(sr_mhd->par.divb == GKYL_MHD_DIVB_GLM);
    TEST_CHECK(sr_mhd->par.ch == 0.875);
    gkyl_dg_sr_mhd_set_glm_ch(et.eqn, 0.75);
    TEST_CHECK(sr_mhd->par.ch == 0.75);
    TEST_CHECK(sr_mhd->conf_flux_surf == et.conf_flux_surf && sr_mhd->prim == et.prim);
    TEST_CHECK(sr_mhd->node_geom == et.node_geom);
  } else {
    struct dg_mhd *mhd = container_of(et.eqn, struct dg_mhd, eqn);
    TEST_CHECK(mhd->vol == dg_mhd_vol_kernels[cdim - 1]);
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(mhd->surf[d] == dg_mhd_surf_kernels[d][cdim - 1]);
      TEST_CHECK(mhd->flux_surf[d] == dg_mhd_flux_surf_kernels[d][cdim - 1]);
      TEST_CHECK(mhd->edge_flux_surf[d] == dg_mhd_edge_flux_surf_kernels[d][cdim - 1]);
    }
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      TEST_CHECK(mhd->bc[e] == GKYL_DG_FLUID_FLUX_BC_NONE);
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
    TEST_CHECK(mhd->node_geom == et.node_geom);
  }
  mhd_eqn_test_release(&et);
}

// The surface term of every direction against the numerical fluxes at the surface Gauss-Legendre
// nodes, integrated with the basis functions: with the orthonormal basis on [-1, 1]^cdim,
// out_k = 2/dx_d sum_n [psi_k(-1, z_n) F(lower face) - psi_k(+1, z_n) F(upper face)]. The state of
// each side of a face is its trace times the reciprocal rjac of J of that side, and the CFL rate of
// a face is 3 max(rjac_l, rjac_r) max_n s_n / dx_d, with s_n the largest speed of the solver at node
// n times lenr (at least c_h lenr with GLM). The terms of the map of the two faces differ on the two
// sides of each face and in each direction, with an area element other than 1.
static void
test_surf(bool is_sr, int cdim, int rp, double glm_ch)
{
  int cells[3] = {4, 4, 4};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, rp, glm_ch);
  int nb = et.basis.num_basis;
  int nsurf = nb / 2;
  uint64_t st = 5;
  double worst = 0.0, worst_rate = 0.0;
  const double rjac_l[3] = {0.8, 2.0, 0.5}, rjac_c[3] = {1.0 / 1.5, 1.0 / 0.75, 1.0};
  const double rjac_r[3] = {1.0 / 0.75, 0.8, 1.0 / 1.5}, lenr_lo[3] = {1.3, 0.7, 1.1};
  const double lenr_up[3] = {0.9, 1.2, 0.6};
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
      long loc_c = gkyl_range_idx(&et.local_ext, idxc), loc_r = gkyl_range_idx(&et.local_ext, idxr);
      const struct gkyl_dg_node_geom *ng = et.node_geom;
      const struct gkyl_gr_face_frame *fr_c =
        gkyl_dg_node_geom_face_frames(ng->face, ng->stride, nsurf, dir, loc_c);
      const struct gkyl_gr_face_frame *fr_r =
        gkyl_dg_node_geom_face_frames(ng->face, ng->stride, nsurf, dir, loc_r);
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
      double rate_lo = kernel_flux(&et, dir, g_lo, map_lo, fl, fc, &flux_lo[dir * 9 * nsurf]);
      double rate_up = kernel_flux(&et, dir, g_up, map_up, fc, fr, &flux_up[dir * 9 * nsurf]);
      et.eqn->surf_term(
        et.eqn, dir, xl, xc, xr, et.grid.dx, et.grid.dx, et.grid.dx, idxl, idxc, idxr, fl, fc, fr,
        out
      );

      double amax_lo = 0.0, amax_up = 0.0;
      for (int n = 0; n < nsurf; ++n) {
        double zm[3], zp[3], zt[2];
        face_coord(cdim, dir, -1.0, n, zm, zt);
        face_coord(cdim, dir, 1.0, n, zp, zt);
        double q_lr[9], q_cl[9], q_cr[9], q_rl[9], fn_lo[9], fn_up[9];
        eval_state(&et.basis, zp, fl, q_lr);
        eval_state(&et.basis, zm, fc, q_cl);
        eval_state(&et.basis, zp, fc, q_cr);
        eval_state(&et.basis, zm, fr, q_rl);
        for (int m = 0; m < 9; ++m) {
          q_lr[m] *= rjac_l[dir];
          q_cl[m] *= rjac_c[dir];
          q_cr[m] *= rjac_c[dir];
          q_rl[m] *= rjac_r[dir];
        }
        amax_lo = fmax(amax_lo, face_flux(&et, &g_lo[n], q_lr, q_cl, fn_lo));
        amax_up = fmax(amax_up, face_flux(&et, &g_up[n], q_cr, q_rl, fn_up));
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
      double rate_lo_ref = 3.0 * fmax(rjac_l[dir], rjac_c[dir]) * amax_lo / et.grid.dx[dir];
      double rate_up_ref = 3.0 * fmax(rjac_c[dir], rjac_r[dir]) * amax_up / et.grid.dx[dir];
      worst_rate = fmax(worst_rate, fabs(rate_lo - rate_lo_ref) / rate_lo_ref);
      worst_rate = fmax(worst_rate, fabs(rate_up - rate_up_ref) / rate_up_ref);
      if (glm_ch > 0.0) {
        TEST_CHECK(amax_lo >= glm_ch * lenr_lo[dir] && amax_up >= glm_ch * lenr_up[dir]);
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG(
    "%s %dx rp %d: largest difference from the direct fluxes %.3e", is_sr ? "SR" : "Newtonian",
    cdim, rp, worst
  );
  // SR: the speeds of the solvers amplify the round-off of the traces.
  TEST_CHECK(worst_rate < (is_sr ? 1.0e-13 : 1.0e-14));
  TEST_MSG("%dx: largest relative difference of the face CFL rates %.3e", cdim, worst_rate);
  mhd_eqn_test_release(&et);
}

// The flux of the face of a copy or reflecting edge, on both edges of every direction, against the
// numerical flux of the trace of the boundary cell on the face and its exterior state at each
// surface node: of a wall the mirror image of the trace in the frame of the face (the normal
// momentum and the normal field reversed), of a copy edge the trace of the cell on its face opposite
// the edge, in the legs of frame_ext. The trace takes the rjac of the boundary cell in the terms of
// the map of the face, the exterior trace that of map_ext (the rjac of the other side is NaN: not
// read). The legs of frame_ext are those of the frame turned about tau2, and the area element is
// not 1. The CFL rate is 3 rjac max_n s_n / dx_d, with s_n the largest speed times lenr.
static void
test_edge(bool is_sr, int cdim, int rp, double glm_ch)
{
  int cells[3] = {4, 4, 4};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, rp, glm_ch);
  int nsurf = et.basis.num_basis / 2;
  struct gkyl_basis sbasis;
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&sbasis, cdim - 1, 1);
  }
  const double lenr = 1.3, rjac = 0.8, rjac_ext = 1.25, ang = 0.3;
  const struct gkyl_dg_node_geom *ng = et.node_geom;
  long loc = gkyl_range_idx(&et.local_ext, (const int[]){1, 1, 1});
  uint64_t st = 7;
  double worst = 0.0, worst_rate = 0.0;
  for (int trial = 0; trial < 20; ++trial) {
    for (int dir = 0; dir < cdim; ++dir) {
      const struct gkyl_gr_face_frame *fr0 =
        gkyl_dg_node_geom_face_frames(ng->face, ng->stride, nsurf, dir, loc);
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
          double f[72], flux[36];
          random_cell(&et, 0.05, &st, f);
          double rate = kernel_edge_flux(
            &et, dir, frame, map, frame_ext, map_ext, edge, ext_side, is_wall, f, flux
          );

          double amax = 0.0, fn[4][9], fk[4][9], scale = 0.0;
          for (int n = 0; n < nsurf; ++n) {
            double z[3], z_ext[3], zt[2];
            face_coord(cdim, dir, edge, n, z, zt);
            face_coord(cdim, dir, ext_side, n, z_ext, zt);
            double q[9], q_ext[9], q_loc[9], q_out[9], flux_loc[9];
            eval_state(&et.basis, z, f, q);
            eval_state(&et.basis, z_ext, f, q_ext);
            for (int m = 0; m < 9; ++m) {
              q[m] *= rjac;
              q_ext[m] *= rjac_ext;
            }
            gkyl_mhd_frame_rot_to_local(frame[n].tau1, frame[n].tau2, frame[n].norm, q, q_loc);
            if (is_wall) {
              for (int m = 0; m < 9; ++m) {
                q_out[m] = m == 1 || m == 5 ? -q_loc[m] : q_loc[m];
              }
            } else {
              gkyl_mhd_frame_rot_to_local(
                frame_ext[n].tau1, frame_ext[n].tau2, frame_ext[n].norm, q_ext, q_out
              );
            }
            double s = edge < 0 ? frame_flux(&et, lenr, q_out, q_loc, flux_loc) :
                                  frame_flux(&et, lenr, q_loc, q_out, flux_loc);
            amax = fmax(amax, s);
            frame_to_global(&frame[n], flux_loc, fn[n]);
            for (int m = 0; m < 9; ++m) {
              fk[n][m] = cdim == 1 ? flux[m] : sbasis.eval_expand(zt, &flux[m * nsurf]);
              scale = fmax(scale, fabs(fn[n][m]));
            }
          }
          for (int n = 0; n < nsurf; ++n) {
            for (int m = 0; m < 9; ++m) {
              worst = fmax(worst, fabs(fk[n][m] - fn[n][m]) / scale);
            }
          }
          double rate_ref = 3.0 * rjac * amax / et.grid.dx[dir];
          worst_rate = fmax(worst_rate, fabs(rate - rate_ref) / rate_ref);
        }
      }
    }
  }
  // SR: the solvers amplify the round-off of the traces (with the traces formed as the kernels form
  // them, the fluxes agree to round-off).
  TEST_CHECK(worst < (is_sr ? 1.0e-11 : 1.0e-13));
  TEST_MSG(
    "%s %dx rp %d: largest difference of the edge fluxes %.3e", is_sr ? "SR" : "Newtonian", cdim,
    rp, worst
  );
  TEST_CHECK(worst_rate < (is_sr ? 1.0e-13 : 1.0e-14));
  TEST_MSG("%dx: largest relative difference of the edge CFL rates %.3e", cdim, worst_rate);
  mhd_eqn_test_release(&et);
}

// The volume kernel against the 2^cdim-node Gauss-Legendre quadrature of the fluxes along the rows
// J e^a of the terms of the map: out_k = sum_a 2/dx_a sum_n dpsi_k/dz_a(z_n) sum_i (J e^a)_i
// F_i(rjac q(z_n)) (unit weights), with F_i the physical flux along the Cartesian direction i (in
// the frame whose normal is e_i: an independent rotation from the contraction of the kernels). The
// terms of the map differ at each node, and J e^a is not diagonal. SR: the node primitive variables
// are those of rjac q(z_n).
static void
test_vol(bool is_sr, int cdim, double glm_ch)
{
  int cells[3] = {3, 3, 3};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, 0, glm_ch);
  int nb = et.basis.num_basis;
  uint64_t st = 9;
  double worst = 0.0;
  for (int trial = 0; trial < 20; ++trial) {
    double f[72], out[72] = {0.0}, ref[72] = {0.0}, prim[40], qn[8][9];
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
      node_coord(cdim, n, z);
      eval_state(&et.basis, z, f, qn[n]);
      for (int m = 0; m < 9; ++m) {
        qn[n][m] *= map[n].rjac;
      }
    }
    if (is_sr) {
      const struct dg_sr_mhd *sr_mhd = container_of(et.eqn, struct dg_sr_mhd, eqn);
      for (int n = 0; n < nb; ++n) {
        struct gkyl_sr_mhd_prim p;
        gkyl_sr_mhd_frame_prim(&sr_mhd->par.eos, qn[n], &p);
        const double pv[5] = {p.v[0], p.v[1], p.v[2], p.rho * p.theta, 1.0 / (p.w * p.w)};
        for (int c = 0; c < 5; ++c) {
          prim[c * nb + n] = pv[c];
        }
      }
      sr_mhd->vol(&sr_mhd->par, et.grid.dx, map, prim, f, out);
    } else {
      const struct dg_mhd *mhd = container_of(et.eqn, struct dg_mhd, eqn);
      mhd->vol(&mhd->par, et.grid.dx, map, f, out);
    }

    for (int n = 0; n < nb; ++n) {
      double z[3], F[3][9];
      node_coord(cdim, n, z);
      for (int i = 0; i < 3; ++i) {
        phys_flux(&et, i, qn[n], F[i]);
      }
      for (int a = 0; a < cdim; ++a) {
        double Fa[9];
        for (int m = 0; m < 9; ++m) {
          Fa[m] = map[n].jac_dual[a][0] * F[0][m] + map[n].jac_dual[a][1] * F[1][m] +
                  map[n].jac_dual[a][2] * F[2][m];
        }
        for (int k = 0; k < nb; ++k) {
          double ek[8] = {0.0};
          ek[k] = 1.0;
          double dpsi = et.basis.eval_grad_expand(a, z, ek);
          for (int m = 0; m < 9; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[a] * dpsi * Fa[m];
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
  mhd_eqn_test_release(&et);
}

// Through the fluid updater on a periodic grid: a uniform state has a zero right-hand side, and
// for random cells the cell averages of the right-hand side sum to zero (the face fluxes cancel).
// With reflecting walls on the two edges of direction 0 (their ghost cells hold NaN), for random
// cells the right-hand side is finite and the sums of the components the mirror keeps (all but the
// normal momentum and the normal field) vanish: a wall lets no mass, energy, tangential momentum,
// tangential field or psi through.
static void
test_updater(bool is_sr, int cdim, int rp, double glm_ch, bool has_wall)
{
  int cells[3] = {6, 5, 4};
  struct mhd_eqn_test et = mhd_eqn_test_new(is_sr, cdim, cells, rp, glm_ch);
  int nb = et.basis.num_basis;
  struct gkyl_dg_mhd_auxfields aux = {.node_geom = et.node_geom};
  struct gkyl_dg_sr_mhd_auxfields sr_aux = {.node_geom = et.node_geom, .prim = et.prim};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &et.grid,
    .cbasis = &et.basis,
    .conf_range = &et.local,
    .wv_eqn = et.wv,
    .aux_inp = is_sr ? (void *)&sr_aux : (void *)&aux,
    .conf_flux_surf = et.conf_flux_surf,
  };
  if (has_wall) {
    up_inp.bc[0] = up_inp.bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  }
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&up_inp);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 9 * nb, et.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);

  for (int kind = has_wall ? 1 : 0; kind < 2; ++kind) {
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
    // Periodic ghost cells, then NaN in those of the walls.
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
    if (is_sr) {
      gkyl_dg_calc_mhd_vars_advance(et.calc, &et.local, fluid, et.prim);
    }
    gkyl_dg_updater_fluid_advance(up, &et.local, fluid, cflrate, rhs);

    double sum[9] = {0.0}, scale = 0.0, worst = 0.0;
    bool is_finite = true;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local, iter.idx);
      const double *rhs_d = gkyl_array_cfetch(rhs, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      const double *rate = gkyl_array_cfetch(cflrate, loc);
      is_finite = is_finite && isfinite(rate[0]);
      for (int m = 0; m < 9; ++m) {
        sum[m] += rhs_d[m * nb];
        scale = fmax(scale, fabs(f[m * nb]) / et.grid.dx[0]);
      }
      for (int i = 0; i < 9 * nb; ++i) {
        is_finite = is_finite && isfinite(rhs_d[i]);
        worst = kind == 0 ? fmax(worst, fabs(rhs_d[i])) : worst;
      }
    }
    TEST_CHECK(is_finite);
    if (kind == 0) {
      TEST_CHECK(worst < 1.0e-13 * scale);
      TEST_MSG("%dx: free stream, largest |rhs| %.3e (scale %.3e)", cdim, worst, scale);
    } else {
      for (int m = 0; m < 9; ++m) {
        if (!has_wall || (m != 1 && m != 5)) {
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
  struct gkyl_dg_mhd_auxfields aux[2];
  for (int k = 0; k < 2; ++k) {
    ets[k] = mhd_eqn_test_new_mu0(false, cdim, cells, rp, glm_ch, k == 0 ? 1.0 : 4.0);
    aux[k] = (struct gkyl_dg_mhd_auxfields){.node_geom = ets[k].node_geom};
    ups[k] = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
      .grid = &ets[k].grid,
      .cbasis = &ets[k].basis,
      .conf_range = &ets[k].local,
      .wv_eqn = ets[k].wv,
      .aux_inp = &aux[k],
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
test_edge_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge(false, cdim, WV_MHD_RP_ROE, 1.5);
    test_edge(false, cdim, WV_MHD_RP_HLL, 0.0);
    test_edge(false, cdim, WV_MHD_RP_LAX, 1.5);
    test_edge(false, cdim, WV_MHD_RP_HLLD, 1.5);
  }
}

static void
test_edge_sr_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_edge(true, cdim, WV_SR_MHD_RP_HLL, 0.0);
    test_edge(true, cdim, WV_SR_MHD_RP_LAX, 0.9);
    test_edge(true, cdim, WV_SR_MHD_RP_HLLD, 0.9);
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
    test_updater(false, cdim, WV_MHD_RP_ROE, 1.5, false);
    test_updater(false, cdim, WV_MHD_RP_HLL, 0.0, false);
    test_updater(false, cdim, WV_MHD_RP_HLLD, 1.5, false);
    test_updater(false, cdim, WV_MHD_RP_ROE, 1.5, true);
    test_updater(false, cdim, WV_MHD_RP_HLL, 0.0, true);
    test_updater(false, cdim, WV_MHD_RP_HLLD, 1.5, true);
  }
}

static void
test_updater_sr_mhd()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_updater(true, cdim, WV_SR_MHD_RP_HLL, 0.9, false);
    test_updater(true, cdim, WV_SR_MHD_RP_HLLD, 0.9, false);
    test_updater(true, cdim, WV_SR_MHD_RP_HLL, 0.9, true);
    test_updater(true, cdim, WV_SR_MHD_RP_HLLD, 0.9, true);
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
  {"edge_mhd", test_edge_mhd},
  {"edge_sr_mhd", test_edge_sr_mhd},
  {"vol_mhd", test_vol_mhd},
  {"vol_sr_mhd", test_vol_sr_mhd},
  {"updater_mhd", test_updater_mhd},
  {"updater_sr_mhd", test_updater_sr_mhd},
  {"vars", test_vars_all},
  {"mu0", test_mu0_all},
  {NULL, NULL}
};
