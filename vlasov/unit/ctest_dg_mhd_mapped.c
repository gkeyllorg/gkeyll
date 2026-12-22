// Tests of the DG equation objects of the ideal MHD equations, Newtonian (gkyl_dg_mhd) and special
// relativistic (gkyl_dg_sr_mhd), on grids with a map: the records of the geometry at the nodes (that
// of mapc2p in a gkyl_dg_geom with 2 nodes per direction, or that of a position map), the face
// fluxes through gkyl_dg_conf_flux_surf and the volume and surface terms through gkyl_hyper_dg, at
// p = 1 in 1x, 2x and 3x, with every Riemann solver. The evolved state is
// J [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi] (Newtonian) or
// J [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi] (special relativistic), with J the Jacobian of the
// map.
//   minkowski: for a state with a different value in every coefficient, the right side and the CFL
//              rates of the special relativistic object are those of the general relativistic one
//              (gkyl_dg_gr_mhd) in Minkowski space to round-off: on a periodic wavy map, on the same
//              map with reflecting edges in direction 0, on an affine map with copy and reflecting
//              edges, and on a position map without and with copy and reflecting edges, with the GLM
//              correction but on the reflecting edges. The general relativistic copy edge keeps the
//              components of the momentum and the field in the frame of the coordinate directions,
//              the special relativistic one the Cartesian components; the two agree where the frames
//              of the two faces of the boundary cell are the same, as on the affine map and the
//              position map. With GLM the general relativistic wall solves the MHD part without the
//              divergence scheme, whose flux jumps of the divergence waves enter the normal
//              momentum, and the special relativistic wall the solver between the trace and its
//              mirror image (the MHD part from the states decoupled by the GLM correction, as on the
//              interior faces): the two differ by those jumps. The ghost cells of the edges hold
//              NaN.
//   uniform  : on a periodic wavy map the right side of a uniform state (the projection of the state
//              times J) vanishes to round-off, for both objects, with the GLM correction.
//   walls    : on the wavy map with reflecting edges in direction 0 (curved walls whose ghost cells
//              hold NaN), the sums of the cell averages of the right side of the density, the
//              energy and psi vanish to round-off, with the GLM correction: the walls let no mass,
//              energy or psi through.
#include <acutest.h>

#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>

// Adiabatic index, and the speeds of the GLM correction of the Newtonian and relativistic objects.
static const double gas_gamma = 5.0 / 3.0, glm_ch_newt = 1.5, glm_ch_rel = 0.8;

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*s >> 11) / 9007199254740992.0;
}

// A box of the coordinates [lower, upper] and the amplitude of the wavy perturbation of the map
// of the unit cube onto it (0: the affine map).
struct box_map_ctx {
  double lower[3], upper[3], amp;
};

// The wavy map of the unit cube onto the box: periodic in the computational coordinates up to the
// translation by the edges of the box.
static void
box_map(double t, const double *xc, double *xp, void *ctx)
{
  const struct box_map_ctx *bm = ctx;
  double u = xc[0], v = xc[1], w = xc[2], a = bm->amp;
  double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = sin(2 * M_PI * w);
  double unit[3] = {
    u + a * su * sv * sw, v + a * su * sin(4 * M_PI * v) * sw, w + a * su * sv * sin(4 * M_PI * w)
  };
  for (int d = 0; d < 3; ++d) {
    xp[d] = bm->lower[d] + (bm->upper[d] - bm->lower[d]) * unit[d];
  }
}

// The same in 1x and 2x.
static void
box_map_1x(double t, const double *xc, double *xp, void *ctx)
{
  const struct box_map_ctx *bm = ctx;
  xp[0] = bm->lower[0] + (bm->upper[0] - bm->lower[0]) * (xc[0] + bm->amp * sin(2 * M_PI * xc[0]));
}

static void
box_map_2x(double t, const double *xc, double *xp, void *ctx)
{
  const struct box_map_ctx *bm = ctx;
  double u = xc[0], v = xc[1], a = bm->amp;
  double unit[2] = {
    u + a * sin(2 * M_PI * u) * sin(2 * M_PI * v), v - a * sin(2 * M_PI * u) * sin(4 * M_PI * v)
  };
  for (int d = 0; d < 2; ++d) {
    xp[d] = bm->lower[d] + (bm->upper[d] - bm->lower[d]) * unit[d];
  }
}

static evalf_t
box_map_func(int cdim)
{
  return cdim == 1 ? box_map_1x : (cdim == 2 ? box_map_2x : box_map);
}

// The map of one coordinate in [0, 1] onto an edge [lower, upper] of the box, with the wavy
// perturbation of amplitude amp, for a position map.
struct edge_map_ctx {
  double lower, upper, amp;
};

static void
edge_map(double t, const double *xc, double *xp, void *ctx)
{
  const struct edge_map_ctx *em = ctx;
  xp[0] = em->lower + (em->upper - em->lower) * (xc[0] + em->amp * sin(2 * M_PI * xc[0]));
}

// Physical position of a point of the grid of a position map.
static void
position_map_c2p(const double *xcomp, double *xphys, void *ctx)
{
  gkyl_vlasov_position_map_eval_mc2p(ctx, xcomp, xphys);
}

// The systems of the solves.
enum mhd_system {
  SYS_MHD, // Newtonian (gkyl_dg_mhd)
  SYS_SR_MHD, // special relativistic (gkyl_dg_sr_mhd)
  SYS_GR_MHD // general relativistic in Minkowski space (gkyl_dg_gr_mhd)
};

// The solve of a p = 1 grid of the unit cube with an MHD object: mapped by mapc2p (the records of
// the geometry of the map with 2 nodes per direction) or by a position map, with the primitive
// variables of the relativistic objects, the face fluxes, the equation object and the solver of
// the volume and surface terms.
struct mhd_solve {
  int cdim, num_basis;
  enum mhd_system sys;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_gr_spacetime *spacetime;
  struct gkyl_gr_spacetime_eval_ctx eval_ctx;
  struct gkyl_dg_geom *dg_geom;
  struct gkyl_dg_metric_records *records;
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *prim, *conf_flux_surf, *rate_surf, *cflrate;
  struct gkyl_dg_calc_mhd_vars *calc_mhd;
  struct gkyl_dg_calc_gr_fluid_vars *calc_gr;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// Solver rp of the system: Newtonian 0 Roe, 1 HLLD, 2 Lax, 3 HLL; relativistic 0 HLLD, 1 HLL,
// 2 Lax; with the GLM correction or no divergence scheme (is_glm). The grid of the given cells; map
// is the mapping mapc2p (0: none) and pmap the position map of each direction (0: none). The flux
// boundary conditions bc of the edges (0: none).
static void
mhd_solve_init(
  struct mhd_solve *s, int cdim, enum mhd_system sys, int rp, bool is_glm, const int *cells,
  evalf_t map, void *map_ctx, const struct gkyl_vlasov_position_map_inp *pmap,
  const enum gkyl_dg_fluid_flux_bc *bc
)
{
  enum gkyl_wv_mhd_div_constraint divb = is_glm ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
  s->cdim = cdim;
  s->sys = sys;
  bool is_gr = sys == SYS_GR_MHD;
  gkyl_cart_modal_serendip(&s->basis, cdim, 1);
  s->num_basis = s->basis.num_basis;
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; pmap && d < cdim; ++d) {
    inp_pmap[d] = pmap[d];
  }
  s->pos_map =
    gkyl_vlasov_position_map_new(&s->grid, &s->local, &s->local_ext, &s->basis, inp_pmap, false);
  s->spacetime = gkyl_gr_minkowski_new(false);
  s->eval_ctx = (struct gkyl_gr_spacetime_eval_ctx){.spacetime = s->spacetime, .ndim = cdim};
  s->dg_geom = 0;
  if (map) {
    s->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &s->grid,
      .range = &s->local_ext,
      .nquad = 2,
      .ncurl = 3,
      .mapc2p = map,
      .ctx = map_ctx,
    });
  }
  s->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &s->grid,
    .conf_basis = &s->basis,
    .range = &s->local_ext,
    .dg_geom = s->dg_geom,
    .metric_func = is_gr ? gkyl_gr_spacetime_eval_metric_point : 0,
    .metric_ctx = is_gr ? &s->eval_ctx : 0,
    .with_fluid_terms = is_gr,
    .jacob_pos = map ? 0 : s->pos_map->jacob_pos_host,
    .c2p_func = position_map_c2p,
    .c2p_func_ctx = s->pos_map,
  });

  enum gkyl_dg_fluid_flux_bc bcs[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    bcs[e] = bc && e < 2 * cdim ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  int nb = s->num_basis;
  long vol = s->local_ext.volume;
  s->prim = gkyl_array_new(GKYL_DOUBLE, (is_gr ? 6 : 5) * nb, vol);
  s->conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&s->basis, 9), vol);
  s->rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, vol);
  s->cflrate = gkyl_array_new(GKYL_DOUBLE, 1, vol);
  s->calc_mhd = 0;
  s->calc_gr = 0;
  if (sys == SYS_GR_MHD) {
    s->wv = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .rp_type = (enum gkyl_wv_gr_mhd_rp)rp,
      .divergence_constraint = divb,
      .glm_ch = is_glm ? glm_ch_rel : 0.0,
    });
    struct gkyl_dg_gr_mhd_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .records = s->records,
      .prim = s->prim,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_gr_mhd_inew(&eqn_inp);
    s->calc_gr = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
      .wv_eqn = s->wv,
      .cbasis = &s->basis,
      .records = s->records,
    });
  } else if (sys == SYS_SR_MHD) {
    s->wv = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .rp_type = (enum gkyl_wv_sr_mhd_rp)rp,
      .divergence_constraint = divb,
      .glm_ch = is_glm ? glm_ch_rel : 0.0,
    });
    struct gkyl_dg_sr_mhd_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .records = s->records,
      .prim = s->prim,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_sr_mhd_inew(&eqn_inp);
    s->calc_mhd = gkyl_dg_calc_mhd_vars_inew(&(struct gkyl_dg_calc_mhd_vars_inp){
      .wv_eqn = s->wv,
      .cbasis = &s->basis,
      .records = s->records,
    });
  } else {
    s->wv = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
      .gas_gamma = gas_gamma,
      .mu0 = 1.0,
      .rp_type = (enum gkyl_wv_mhd_rp)rp,
      .divergence_constraint = divb,
      .glm_ch = is_glm ? glm_ch_newt : 0.0,
    });
    struct gkyl_dg_mhd_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .records = s->records,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_mhd_inew(&eqn_inp);
  }
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, false);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, false);
}

// The right side of the state fluid (its ghost cells set) and the CFL rates of the cells: the
// primitive variables at the nodes (relativistic objects), the face fluxes, and the volume and
// surface terms.
static void
mhd_solve_rhs(struct mhd_solve *s, const struct gkyl_array *fluid, struct gkyl_array *rhs)
{
  if (s->calc_gr) {
    gkyl_dg_calc_gr_fluid_vars_advance(s->calc_gr, &s->local, fluid, s->prim);
  }
  if (s->calc_mhd) {
    gkyl_dg_calc_mhd_vars_advance(s->calc_mhd, &s->local, fluid, s->prim);
  }
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->local, fluid, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->local, fluid, s->cflrate, rhs);
}

static void
mhd_solve_release(struct mhd_solve *s)
{
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  if (s->calc_gr) {
    gkyl_dg_calc_gr_fluid_vars_release(s->calc_gr);
  }
  if (s->calc_mhd) {
    gkyl_dg_calc_mhd_vars_release(s->calc_mhd);
  }
  gkyl_dg_eqn_release(s->eqn);
  gkyl_array_release(s->prim);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_array_release(s->rate_surf);
  gkyl_array_release(s->cflrate);
  gkyl_wv_eqn_release(s->wv);
  gkyl_dg_metric_records_release(s->records);
  if (s->dg_geom) {
    gkyl_dg_geom_release(s->dg_geom);
  }
  gkyl_gr_spacetime_release(s->spacetime);
  gkyl_vlasov_position_map_release(s->pos_map);
}

// Conserved state of the Newtonian object (is_rel false) or of the special relativistic object wv
// (is_rel true): the rest-frame density, the pressure, the velocity, the field and psi.
static void
cons_state(
  const struct gkyl_wv_eqn *wv, bool is_rel, double rho, double pr, const double *vel,
  const double *B, double psi, double *q
)
{
  if (is_rel) {
    double w = 1.0 / sqrt(1.0 - (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]));
    double u[3] = {w * vel[0], w * vel[1], w * vel[2]};
    gkyl_wv_sr_mhd_cons_vars(wv, rho, pr / rho, u, B, psi, q);
  } else {
    q[0] = rho;
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * vel[i];
      q[5 + i] = B[i];
    }
    q[8] = psi;
    q[4] = pr / (gas_gamma - 1.0) +
           0.5 * rho * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]) +
           0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) + 0.5 * psi * psi;
  }
}

// A state with a different value in every coefficient of every cell of the local range: the cell
// average J of the first volume node of the records times that of random primitive variables
// (density in [0.5, 1.5], pressure in [0.2, 1.2], |v|^2 below 0.6, field components in
// [-0.75, 0.75], psi in [-0.1, 0.1]), plus slopes of relative size amp (of the internal energy for
// the energy).
static void
random_fill(
  const struct mhd_solve *s, const struct gkyl_wv_eqn *wv, bool is_rel, double amp, uint64_t *st,
  struct gkyl_array *fluid
)
{
  int nb = s->num_basis;
  double norm = sqrt((double)nb);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const struct gkyl_dg_map_vol *map =
      gkyl_array_cfetch(s->records->vol_map, s->records->map_stride * loc);
    double jac = 1.0 / map[0].rjac;
    double vel[3], B[3], vel_sq = 0.0, q0[9];
    for (int i = 0; i < 3; ++i) {
      vel[i] = 2.0 * rnd(st) - 1.0;
      vel_sq += vel[i] * vel[i];
      B[i] = 1.5 * rnd(st) - 0.75;
    }
    double fac = sqrt(0.6 * rnd(st) / vel_sq);
    for (int i = 0; i < 3; ++i) {
      vel[i] *= fac;
    }
    double rho = 0.5 + rnd(st), pr = 0.2 + rnd(st), psi = 0.2 * rnd(st) - 0.1;
    cons_state(wv, is_rel, rho, pr, vel, B, psi, q0);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 9; ++m) {
      f[m * nb] = jac * q0[m] * norm;
      double scale = m == 4 ? pr : fmax(fabs(q0[m]), 0.1);
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * jac * scale * norm;
      }
    }
  }
}

// Fill the ghost cells of an array: the periodic image in the directions whose edges have no flux
// boundary condition (bc 0: none has one), NaN in the others, direction by direction (the corners
// too).
static void
fill_ghost(const struct mhd_solve *s, const enum gkyl_dg_fluid_flux_bc *bc, struct gkyl_array *fluid)
{
  int cdim = s->cdim;
  for (int d = 0; d < cdim; ++d) {
    bool has_bc = bc && bc[d] != GKYL_DG_FLUID_FLUX_BC_NONE;
    int lo = s->local.lower[d], up = s->local.upper[d];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &s->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[d] >= lo && iter.idx[d] <= up) {
        continue;
      }
      double *out = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
      int src_idx[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, src_idx);
      src_idx[d] = iter.idx[d] < lo ? up : lo;
      const double *in = gkyl_array_cfetch(fluid, gkyl_range_idx(&s->local_ext, src_idx));
      for (int k = 0; k < fluid->ncomp; ++k) {
        out[k] = has_bc ? NAN : in[k];
      }
    }
  }
}

// Largest absolute value of the components of an array over the cells of a range.
static double
max_abs(const struct gkyl_array *arr, const struct gkyl_range *range)
{
  double max = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const double *a = gkyl_array_cfetch(arr, gkyl_range_idx(range, iter.idx));
    for (int k = 0; k < arr->ncomp; ++k) {
      max = fmax(max, fabs(a[k]));
    }
  }
  return max;
}

// Largest absolute difference of the components of two arrays over the cells of a range (NaN if
// either holds one there).
static double
max_diff(const struct gkyl_array *arr, const struct gkyl_array *ref, const struct gkyl_range *range)
{
  double max = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *a = gkyl_array_cfetch(arr, loc), *r = gkyl_array_cfetch(ref, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      double diff = fabs(a[k] - r[k]);
      max = isnan(diff) ? NAN : fmax(max, diff);
    }
  }
  return max;
}

// Smallest cell length of the grid of a solve.
static double
dx_min(const struct mhd_solve *s)
{
  double dx = s->grid.dx[0];
  for (int d = 1; d < s->cdim; ++d) {
    dx = fmin(dx, s->grid.dx[d]);
  }
  return dx;
}

// Kinds of the maps of the test cases.
enum map_kind {
  MAP_WAVY, // the wavy map as mapc2p
  MAP_AFFINE, // the affine map of the unit cube onto the box as mapc2p
  MAP_POSITION // the wavy map of each edge of the box as a position map
};

// The box of the maps (amp 0 for the affine map).
static struct box_map_ctx
box_of(enum map_kind kind)
{
  return (struct box_map_ctx){
    .lower = {1.3, 0.4, -0.5},
    .upper = {3.3, 1.3, 0.3},
    .amp = kind == MAP_WAVY ? 0.04 : 0.0,
  };
}

// The right sides and the CFL rates of the special and general relativistic solves of the same
// state, on the map of the kind, with the flux boundary condition edge_bc on the two edges of
// direction 0 (the other directions are periodic); with the GLM correction but on reflecting
// edges.
static void
test_minkowski_case(int cdim, int rp, enum map_kind kind, enum gkyl_dg_fluid_flux_bc edge_bc)
{
  struct box_map_ctx bm = box_of(kind);
  struct edge_map_ctx em[3];
  struct gkyl_vlasov_position_map_inp pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    em[d] = (struct edge_map_ctx){.lower = bm.lower[d], .upper = bm.upper[d], .amp = 0.05};
    pmap[d] = (struct gkyl_vlasov_position_map_inp){.eval_pmap = edge_map, .ctx = &em[d]};
  }
  evalf_t map = kind == MAP_POSITION ? 0 : box_map_func(cdim);
  const struct gkyl_vlasov_position_map_inp *pm = kind == MAP_POSITION ? pmap : 0;
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = edge_bc;
  int cells[3] = {5, 4, 3};
  bool is_glm = edge_bc != GKYL_DG_FLUID_FLUX_BC_REFLECT;
  struct mhd_solve sr, gr;
  mhd_solve_init(&sr, cdim, SYS_SR_MHD, rp, is_glm, cells, map, &bm, pm, bc);
  mhd_solve_init(&gr, cdim, SYS_GR_MHD, rp, is_glm, cells, map, &bm, pm, bc);

  int ncomp = 9 * sr.num_basis;
  long vol = sr.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs_sr = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs_gr = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  uint64_t st = 31 + cdim;
  random_fill(&sr, sr.wv, true, 0.02, &st, fluid);
  fill_ghost(&sr, bc, fluid);
  mhd_solve_rhs(&sr, fluid, rhs_sr);
  mhd_solve_rhs(&gr, fluid, rhs_gr);

  double scale = max_abs(rhs_gr, &sr.local), scale_rate = max_abs(gr.cflrate, &sr.local);
  double err = max_diff(rhs_sr, rhs_gr, &sr.local);
  double err_rate = max_diff(sr.cflrate, gr.cflrate, &sr.local);
  TEST_CHECK(err < 1.0e-12 * scale && err_rate < 1.0e-12 * scale_rate);
  TEST_MSG(
    "%dx rp %d map %d bc %d: right side %.3e of %.3e, CFL rates %.3e of %.3e", cdim, rp, kind,
    edge_bc, err, scale, err_rate, scale_rate
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs_sr);
  gkyl_array_release(rhs_gr);
  mhd_solve_release(&sr);
  mhd_solve_release(&gr);
}

static void
test_minkowski(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_minkowski_case(cdim, rp, MAP_WAVY, GKYL_DG_FLUID_FLUX_BC_NONE);
      test_minkowski_case(cdim, rp, MAP_WAVY, GKYL_DG_FLUID_FLUX_BC_REFLECT);
      test_minkowski_case(cdim, rp, MAP_AFFINE, GKYL_DG_FLUID_FLUX_BC_COPY);
      test_minkowski_case(cdim, rp, MAP_AFFINE, GKYL_DG_FLUID_FLUX_BC_REFLECT);
      test_minkowski_case(cdim, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_NONE);
      test_minkowski_case(cdim, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_COPY);
      test_minkowski_case(cdim, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_REFLECT);
    }
  }
}

// The uniform state q0 of ctx.
struct uniform_state_ctx {
  double q0[9];
};

static void
uniform_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct uniform_state_ctx *us = ctx;
  for (int m = 0; m < 9; ++m) {
    fout[m] = us->q0[m];
  }
}

// A uniform state on the periodic wavy map: the face fluxes and the volume term cancel in every
// cell.
static void
test_uniform_case(int cdim, enum mhd_system sys, int rp)
{
  struct box_map_ctx bm = box_of(MAP_WAVY);
  int cells[3] = {5, 4, 3};
  struct mhd_solve s;
  mhd_solve_init(&s, cdim, sys, rp, true, cells, box_map_func(cdim), &bm, 0, 0);
  int ncomp = 9 * s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);

  // The ghost cells take the projection too: the map repeats over the period.
  double vel[3] = {0.4, -0.3, 0.2}, B[3] = {0.5, -0.6, 0.3};
  struct uniform_state_ctx us;
  cons_state(s.wv, sys != SYS_MHD, 1.3, 0.7, vel, B, 0.05, us.q0);
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, uniform_state, &us, 9, fluid);
  mhd_solve_rhs(&s, fluid, rhs);

  // Each term of the right side is of the size of the largest state over the cell length.
  double scale = max_abs(fluid, &s.local) / dx_min(&s), max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest |rhs| %.3e, scale %.3e", cdim, sys == SYS_MHD ? "Newtonian" : "SR", rp,
    max_rhs, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  mhd_solve_release(&s);
}

static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 4; ++rp) {
      test_uniform_case(cdim, SYS_MHD, rp);
    }
    for (int rp = 0; rp < 3; ++rp) {
      test_uniform_case(cdim, SYS_SR_MHD, rp);
    }
  }
}

// Reflecting walls on the two edges of direction 0 of the wavy map: for a state with a different
// value in every coefficient, the sums over the cells of the cell averages of the right side of
// the density, the energy and psi vanish (the interior faces cancel, and the flux of a wall in
// these components is zero).
static void
test_walls_case(int cdim, enum mhd_system sys, int rp)
{
  struct box_map_ctx bm = box_of(MAP_WAVY);
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  int cells[3] = {5, 4, 3};
  struct mhd_solve s;
  mhd_solve_init(&s, cdim, sys, rp, true, cells, box_map_func(cdim), &bm, 0, bc);
  int nb = s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 9 * nb, vol);
  uint64_t st = 41 + cdim;
  random_fill(&s, s.wv, sys != SYS_MHD, 0.02, &st, fluid);
  fill_ghost(&s, bc, fluid);
  mhd_solve_rhs(&s, fluid, rhs);

  double sum[9] = {0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&s.local_ext, iter.idx));
    for (int m = 0; m < 9; ++m) {
      sum[m] += r[m * nb];
    }
  }
  double scale = max_abs(fluid, &s.local) / dx_min(&s) * s.local.volume;
  const int comps[3] = {0, 4, 8};
  for (int c = 0; c < 3; ++c) {
    TEST_CHECK(fabs(sum[comps[c]]) < 1.0e-13 * scale);
    TEST_MSG(
      "%dx %s rp %d: component %d, sum of the cell averages of the rhs %.3e (scale %.3e)", cdim,
      sys == SYS_MHD ? "Newtonian" : "SR", rp, comps[c], sum[comps[c]], scale
    );
  }
  TEST_CHECK(max_abs(rhs, &s.local) > 0.0 && isfinite(max_abs(rhs, &s.local)));

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  mhd_solve_release(&s);
}

static void
test_walls(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 4; ++rp) {
      test_walls_case(cdim, SYS_MHD, rp);
    }
    for (int rp = 0; rp < 3; ++rp) {
      test_walls_case(cdim, SYS_SR_MHD, rp);
    }
  }
}

TEST_LIST =
  {{"minkowski", test_minkowski}, {"uniform", test_uniform}, {"walls", test_walls}, {NULL, NULL}};
