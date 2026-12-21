// Tests of the DG equation object of the GR Euler equations (the gas with a rest-mass density and
// the ultra-relativistic gas) on grids with a map: the records of the geometry at the nodes (that
// of mapc2p in a gkyl_dg_geom with 2 nodes per direction, or that of a position map) and of the
// metric of a spacetime at the mapped positions, the face fluxes through gkyl_dg_conf_flux_surf
// and the volume and surface terms through gkyl_hyper_dg, at p = 1 in 1x, 2x and 3x, with every
// Riemann solver. The evolved state is J sqrt(gamma) [D, S_i, tau]
// (J sqrt(gamma) [E, S_i] for the ultra-relativistic gas), with J the Jacobian of the map and the
// momentum index down in the basis of the coordinates the map gives.
//   uniform  : in Minkowski space on a periodic wavy map the right side of a uniform flow (the
//              projection of the state times J) vanishes to round-off.
//   affine   : on the Kerr spacetime in Kerr-Schild coordinates, the same affine map of the unit
//              cube onto a box as mapc2p and as a position map. The state is J times that of the
//              solve on the grid of the box without a map, with a different value in every
//              coefficient: the right side is J times that of the solve on the box, the CFL rates
//              of the faces are equal to it, and the characteristic limiter changes the state by J
//              times the same change, all to round-off, without flux boundary conditions and with
//              copy and reflecting edges.
//   balance  : on the Kerr spacetime on a wavy map, a gas at rest for the Eulerian observers with
//              a uniform pressure (at each node J sqrt(gamma) of the node times the same state)
//              changes its momentum at the rate of the rest of its source, -J sqrt(gamma) (E + p)
//              d_i alpha at the nodes: the pressure terms of the fluxes and of the source cancel
//              to round-off.
//   edges    : in Minkowski space on a wavy map with copy edges, a uniform flow has a right side
//              that vanishes to round-off; with reflecting edges, so does a gas at rest, and no
//              mass crosses the walls for a state with a different value in every coefficient.
//              The ghost cells of the edges hold NaN.
//   copy_edge: on the Kerr spacetime on a wavy map, for a state with a different value in every
//              coefficient, the right side with copy edges is that of the interface fluxes with
//              ghost cells whose state at the nodes of the edge is the state of the boundary cell
//              at the same nodes of its opposite face, its momentum with the same components in
//              the frame of the coordinate directions at each node, to round-off. The ghost cells
//              of the copy edges hold NaN.
//   wall     : on the Kerr spacetime (outside the horizon) on a wavy map, no rest mass and no
//              energy at infinity cross a reflecting edge, at each of its nodes, for a state with a
//              different value in every coefficient. The ghost cells of the edges hold NaN.
//   limiter  : on the Kerr spacetime on a wavy map, the characteristic limiter keeps to round-off
//              a state linear in the computational coordinates, with similar slopes per cell in
//              every direction, after the division by J sqrt(gamma) at the nodes (the momentum by
//              its components along the legs of the frames of the nodes), and it keeps the cell
//              averages of a state that it limits bitwise. The frames it takes the eigenvectors in
//              are those of the cell centers.
//   device   : on the Kerr spacetime on a wavy map with reflecting and copy edges, the positivity
//              limiter, the node primitive variables, the right side and the CFL rates, the
//              characteristic limiter, the output expansions and the integrated quantities on the
//              device are those on the host to round-off (CUDA builds).
#include <acutest.h>

#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_fluid_limiter_priv.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>

// Adiabatic indices of the two systems.
static const double gas_gamma_euler = 5.0 / 3.0, gas_gamma_ultra_rel = 4.0 / 3.0;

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

// The same in 1x and 2x: the transverse factors of the 3x map are 1.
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

// The map of one coordinate in [0, 1] onto an edge [lower, upper] of the box, for a position map.
static void
edge_map(double t, const double *xc, double *xp, void *ctx)
{
  const double *edge = ctx;
  xp[0] = edge[0] + (edge[1] - edge[0]) * xc[0];
}

// Physical position of a point of the grid of a position map.
static void
position_map_c2p(const double *xcomp, double *xphys, void *ctx)
{
  gkyl_vlasov_position_map_eval_mc2p(ctx, xcomp, xphys);
}

// An array of doubles on the host or on the device.
static struct gkyl_array *
mkarr(bool use_gpu, long ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// The GR solve of a p = 1 grid in a spacetime: mapped by mapc2p (the records of the geometry of
// the map with 2 nodes per direction) or not (the records of the position map, the identity
// without one), with the primitive variables, the face fluxes, the equation object and the solver
// of the volume and surface terms.
struct gr_solve {
  int cdim, num_eq, num_basis;
  bool is_ultra_rel, is_mapped;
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
  struct gkyl_dg_calc_gr_fluid_vars *calc;
  struct gkyl_dg_fluid_limiter *limiter;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// Solver rp of the system: 0 HLLC, 1 HLL, 2 Lax. The spacetime is Minkowski space or a Kerr hole
// of mass 1 and spin 0.5 at the origin (Kerr-Schild coordinates). The grid of the given cells
// spans [lower, upper]; map is the mapping mapc2p (0: none) and pmap the position map of each
// direction (0: none). The flux boundary conditions bc of the edges (0: none). With use_gpu the
// records, the objects and the arrays of the solve are on the device.
static void
gr_solve_init(
  struct gr_solve *s, int cdim, bool is_ultra_rel, int rp, bool is_curved, const double *lower,
  const double *upper, const int *cells, evalf_t map, void *map_ctx,
  const struct gkyl_vlasov_position_map_inp *pmap, const enum gkyl_dg_fluid_flux_bc *bc,
  bool use_gpu
)
{
  s->cdim = cdim;
  s->is_ultra_rel = is_ultra_rel;
  s->is_mapped = map != 0;
  s->num_eq = is_ultra_rel ? 4 : 5;
  gkyl_cart_modal_serendip(&s->basis, cdim, 1);
  s->num_basis = s->basis.num_basis;
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; pmap && d < cdim; ++d) {
    inp_pmap[d] = pmap[d];
  }
  s->pos_map =
    gkyl_vlasov_position_map_new(&s->grid, &s->local, &s->local_ext, &s->basis, inp_pmap, false);
  s->spacetime = is_curved ? gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0) :
                             gkyl_gr_minkowski_new(false);
  s->eval_ctx = (struct gkyl_gr_spacetime_eval_ctx){.spacetime = s->spacetime, .ndim = cdim};
  s->dg_geom = 0;
  if (s->is_mapped) {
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
    .metric_func = gkyl_gr_spacetime_eval_metric_point,
    .metric_ctx = &s->eval_ctx,
    .with_center = true,
    .with_fluid_terms = true,
    .jacob_pos = s->is_mapped ? 0 : s->pos_map->jacob_pos_host,
    .c2p_func = position_map_c2p,
    .c2p_func_ctx = s->pos_map,
    .use_gpu = use_gpu,
  });

  if (is_ultra_rel) {
    enum gkyl_wv_gr_ultra_rel_euler_rp rps[3] = {
      WV_GR_ULTRA_REL_EULER_RP_HLLC, WV_GR_ULTRA_REL_EULER_RP_HLL, WV_GR_ULTRA_REL_EULER_RP_LAX
    };
    s->wv = gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = gas_gamma_ultra_rel,
      .rp_type = rps[rp],
      .use_gpu = use_gpu,
    });
  } else {
    enum gkyl_wv_gr_euler_rp rps[3] = {WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL, WV_GR_EULER_RP_LAX};
    s->wv = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma_euler,
      .rp_type = rps[rp],
      .use_gpu = use_gpu,
    });
  }

  int nb = s->num_basis;
  long vol = s->local_ext.volume;
  s->prim = mkarr(use_gpu, 6 * nb, vol);
  s->conf_flux_surf = mkarr(use_gpu, gkyl_dg_conf_flux_surf_num_comp(&s->basis, s->num_eq), vol);
  s->rate_surf = mkarr(use_gpu, cdim, vol);
  s->cflrate = mkarr(use_gpu, 1, vol);
  struct gkyl_dg_gr_euler_inp eqn_inp = {
    .cbasis = &s->basis,
    .conf_range = &s->local_ext,
    .wv_eqn = s->wv,
    .records = s->records,
    .prim = s->prim,
    .conf_flux_surf = s->conf_flux_surf,
    .use_gpu = use_gpu,
  };
  for (int e = 0; e < 2 * cdim; ++e) {
    eqn_inp.bc[e] = bc ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  s->eqn = gkyl_dg_gr_euler_inew(&eqn_inp);
  s->calc = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
    .wv_eqn = s->wv,
    .cbasis = &s->basis,
    .records = s->records,
    .use_gpu = use_gpu,
  });
  s->limiter = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = s->wv,
    .cbasis = &s->basis,
    .range = &s->local_ext,
    .records = s->records,
    .use_gpu = use_gpu,
  });
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, use_gpu);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, use_gpu);
}

// The right side of the state fluid (its ghost cells set) and the CFL rates of the cells: the
// primitive variables at the nodes, the face fluxes, and the volume and surface terms.
static void
gr_solve_rhs(struct gr_solve *s, const struct gkyl_array *fluid, struct gkyl_array *rhs)
{
  gkyl_dg_calc_gr_fluid_vars_advance(s->calc, &s->local, fluid, s->prim);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->local, fluid, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->local, fluid, s->cflrate, rhs);
}

static void
gr_solve_release(struct gr_solve *s)
{
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  gkyl_dg_calc_gr_fluid_vars_release(s->calc);
  gkyl_dg_fluid_limiter_release(s->limiter);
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

// Conserved state of the system from the rest-frame density (energy density for the
// ultra-relativistic gas), the pressure of the gas with a rest-mass density and the velocity, in
// the metric mp.
static void
cons_state(
  const struct gr_solve *s, const struct gkyl_gr_metric_point *mp, double dens, double pr,
  const double *vel, double *q
)
{
  if (s->is_ultra_rel) {
    gkyl_wv_gr_ultra_rel_euler_cons_vars(s->wv, mp, dens, vel, q);
  } else {
    gkyl_wv_gr_euler_cons_vars(s->wv, mp, dens, pr, vel, q);
  }
}

// The state per unit sqrt(gamma) q0 times sqrt(gamma) of the spacetime at the position, for the
// projection with the Jacobian of the map.
struct dens_state_ctx {
  const struct gr_solve *s;
  double q0[5];
};

static void
dens_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct dens_state_ctx *ds = ctx;
  struct gkyl_gr_metric_point mp;
  double inv[3][3];
  gkyl_gr_spacetime_metric_point(ds->s->spacetime, 0.0, xn[0], xn[1], xn[2], &mp);
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  for (int m = 0; m < ds->s->num_eq; ++m) {
    fout[m] = sqrt_det * ds->q0[m];
  }
}

// A state with a different value in every coefficient of every cell of the extended range: the
// cell average that of random primitive variables (density in [0.5, 1.5], temperature in
// [0.1, 1.1], gamma_ij v^i v^j below 0.6 in the metric of the center of the cell, all with the
// factor of the state at the center) plus slopes of relative size amp.
static void
random_fill(const struct gr_solve *s, double amp, uint64_t *st, struct gkyl_array *fluid)
{
  int nb = s->num_basis;
  double norm = sqrt((double)nb);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0, 0.0, 0.0}, xp[3] = {0.0, 0.0, 0.0}, jac = 1.0;
    gkyl_rect_grid_cell_center(&s->grid, iter.idx, xc);
    if (s->is_mapped) {
      // The position and the Jacobian of the map at the first volume node.
      const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(s->dg_geom, iter.idx);
      for (int d = 0; d < 3; ++d) {
        xp[d] = vg[0].x.x[d];
      }
      jac = vg[0].Jc;
    } else {
      for (int d = 0; d < s->cdim; ++d) {
        xp[d] = xc[d];
      }
    }
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(s->spacetime, 0.0, xp[0], xp[1], xp[2], &mp);
    double vel[3], vel_sq = 0.0, q0[5];
    for (int i = 0; i < 3; ++i) {
      vel[i] = 2.0 * rnd(st) - 1.0;
    }
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        vel_sq += mp.metric[i][j] * vel[i] * vel[j];
      }
    }
    double fac = sqrt(0.6 * rnd(st) / vel_sq);
    for (int i = 0; i < 3; ++i) {
      vel[i] *= fac;
    }
    double dens = 0.5 + rnd(st);
    cons_state(s, &mp, dens, dens * (0.1 + rnd(st)), vel, q0);
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
    for (int m = 0; m < s->num_eq; ++m) {
      f[m * nb] = jac * q0[m] * norm;
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * jac * q0[0] * norm;
      }
    }
  }
}

// Set the ghost cells of the two edges of direction dir to NaN.
static void
nan_ghost(const struct gr_solve *s, int dir, struct gkyl_array *fluid)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[dir] >= s->local.lower[dir] && iter.idx[dir] <= s->local.upper[dir]) {
      continue;
    }
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
    for (int k = 0; k < fluid->ncomp; ++k) {
      f[k] = NAN;
    }
  }
}

// Fill the ghost cells of the two edges of direction 0 with the exterior state of a copy edge: at
// each surface node of the edge, the trace of the ghost cell over its trace of the projection of J
// is the state of the boundary cell at the same node of its face opposite to the edge (the trace
// there over the trace there of the projection of J), with the momentum (components 1 to 3, index
// down) taking at the edge the components in the frame of the coordinate directions that it has
// in that frame at the opposite face (gkyl_gr_metric_point_coord_frame of the frames of the two
// faces). The state of a ghost cell does not depend on the coordinate of direction 0.
static void
copy_edge_ghost(const struct gr_solve *s, struct gkyl_array *fluid)
{
  int cdim = s->cdim, nb = s->num_basis, nsn = s->records->num_surf_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    for (int side = 0; side < 2; ++side) {
      if (iter.idx[0] != (side == 0 ? s->local.lower[0] : s->local.upper[0])) {
        continue;
      }
      // The cells whose lower faces are the edge and the opposite face of the boundary cell. The
      // ghost cell is below the face of a lower edge and the boundary cell below its upper face
      // (rjac[0]); at an upper edge each is above the face (rjac[1]).
      int idx_ghost[GKYL_MAX_DIM], idx_edge[GKYL_MAX_DIM], idx_opp[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
      gkyl_copy_int_arr(cdim, iter.idx, idx_edge);
      gkyl_copy_int_arr(cdim, iter.idx, idx_opp);
      idx_ghost[0] += side == 0 ? -1 : 1;
      idx_edge[0] += side == 0 ? 0 : 1;
      idx_opp[0] += side == 0 ? 1 : 0;
      const struct gkyl_dg_map_face *map_edge =
        gkyl_array_cfetch(s->records->face_map, gkyl_range_idx(&s->local_ext, idx_edge));
      const struct gkyl_dg_map_face *map_opp =
        gkyl_array_cfetch(s->records->face_map, gkyl_range_idx(&s->local_ext, idx_opp));
      const struct gkyl_gr_face_frame *frame_edge = gkyl_dg_metric_records_face_frames(
        s->records->face, s->records->stride, nsn, 0, gkyl_range_idx(&s->local_ext, idx_edge)
      );
      const struct gkyl_gr_face_frame *frame_opp = gkyl_dg_metric_records_face_frames(
        s->records->face, s->records->stride, nsn, 0, gkyl_range_idx(&s->local_ext, idx_opp)
      );
      const double *in = gkyl_array_cfetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
      double *out = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, idx_ghost));
      for (int k = 0; k < fluid->ncomp; ++k) {
        out[k] = 0.0;
      }
      for (int n = 0; n < nsn; ++n) {
        double eta_opp[3], eta_mid[3], phi_opp[8], phi_mid[8];
        eta_opp[0] = side == 0 ? 1.0 : -1.0;
        eta_mid[0] = 0.0;
        for (int d = 1; d < cdim; ++d) {
          eta_opp[d] = eta_mid[d] = s->dg_geom->surf_ords[(cdim - 1) * n + d - 1];
        }
        s->basis.eval(eta_opp, phi_opp);
        s->basis.eval(eta_mid, phi_mid);
        double fac = map_opp[n].rjac[side] / map_edge[n].rjac[side];
        double trace[5];
        for (int c = 0; c < s->num_eq; ++c) {
          trace[c] = 0.0;
          for (int k = 0; k < nb; ++k) {
            trace[c] += phi_opp[k] * in[c * nb + k];
          }
        }
        // The momentum s at the edge with s . c_a = s_opp . c'_a: s = sum_a (s_opp . c'_a) e^a,
        // with c_a, c'_a the legs of the frames of the coordinate directions at the edge and at
        // the opposite face, and e^a the reciprocals of c_a.
        struct gkyl_gr_face_frame coord_edge, coord_opp;
        gkyl_gr_metric_point_coord_frame(&frame_edge[n], &coord_edge);
        gkyl_gr_metric_point_coord_frame(&frame_opp[n], &coord_opp);
        double co[3][3];
        gkyl_gr_metric_point_recip_triple(
          coord_edge.norm, coord_edge.tau1, coord_edge.tau2, co[0], co[1], co[2]
        );
        const double *c_opp[3] = {coord_opp.norm, coord_opp.tau1, coord_opp.tau2};
        double mom[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; ++a) {
          double comp = 0.0;
          for (int j = 0; j < 3; ++j) {
            comp += trace[1 + j] * c_opp[a][j];
          }
          for (int i = 0; i < 3; ++i) {
            mom[i] += comp * co[a][i];
          }
        }
        for (int i = 0; i < 3; ++i) {
          trace[1 + i] = mom[i];
        }
        for (int c = 0; c < s->num_eq; ++c) {
          // The projection of the values at the surface nodes (Gauss-Legendre weights of 1),
          // constant along direction 0 (length 2).
          for (int k = 0; k < nb; ++k) {
            out[c * nb + k] += 2.0 * fac * trace[c] * phi_mid[k];
          }
        }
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

// Smallest cell length of a grid.
static double
dx_min(const struct gkyl_rect_grid *grid)
{
  double dx = grid->dx[0];
  for (int d = 1; d < grid->ndim; ++d) {
    dx = fmin(dx, grid->dx[d]);
  }
  return dx;
}

// A uniform flow in Minkowski space on the periodic wavy map of the unit cube.
static void
test_uniform_case(int cdim, bool is_ultra_rel, int rp)
{
  struct gr_solve s;
  struct box_map_ctx bm = {.lower = {0.0, 0.0, 0.0}, .upper = {1.0, 1.0, 1.0}, .amp = 0.04};
  int cells[3] = {6, 5, 4};
  gr_solve_init(
    &s, cdim, is_ultra_rel, rp, false, bm.lower, bm.upper, cells, box_map_func(cdim), &bm, 0, 0,
    false
  );
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);

  // The ghost cells take the projection too: the map repeats over the period.
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(s.spacetime, 0.0, 0.0, 0.0, 0.0, &mp);
  double vel[3] = {0.4, -0.3, 0.2};
  struct dens_state_ctx ds = {.s = &s};
  cons_state(&s, &mp, 1.3, 0.9, vel, ds.q0);
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, dens_state, &ds, s.num_eq, fluid);
  gr_solve_rhs(&s, fluid, rhs);

  // Each term of the right side is of the size of the largest component over the cell length.
  double qmax = 0.0;
  for (int m = 0; m < s.num_eq; ++m) {
    qmax = fmax(qmax, fabs(ds.q0[m]));
  }
  double scale = qmax / dx_min(&s.grid), max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest |rhs| %.3e, scale %.3e", cdim, is_ultra_rel ? "ultra_rel" : "euler", rp,
    max_rhs, scale
  );
  // The CFL rate of every cell is positive and below the speed of light times its bound.
  double rate_max = max_abs(s.cflrate, &s.local);
  TEST_CHECK(rate_max > 0.0 && rate_max < 30.0 * cdim / dx_min(&s.grid));

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gr_solve_release(&s);
}

static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_uniform_case(cdim, false, rp);
      test_uniform_case(cdim, true, rp);
    }
  }
}

// Largest difference over the cells of a range of an array divided by fac with a reference array.
static double
scaled_diff(
  const struct gkyl_array *arr, double fac, const struct gkyl_array *ref,
  const struct gkyl_range *range
)
{
  double diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *a = gkyl_array_cfetch(arr, loc), *r = gkyl_array_cfetch(ref, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      diff = fmax(diff, fabs(a[k] / fac - r[k]));
    }
  }
  return diff;
}

// The affine map of the unit cube onto a box, as mapc2p and as a position map, against the grid of
// the box without a map, on the Kerr spacetime. The edges of direction 0 have the flux boundary
// condition edge_bc; reflecting edges need a box outside of the horizon (r = 1.87).
static void
test_affine_case(int cdim, bool is_ultra_rel, int rp, enum gkyl_dg_fluid_flux_bc edge_bc)
{
  double x_lo = edge_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? 2.3 : 1.3;
  struct box_map_ctx bm = {.lower = {x_lo, 0.4, -0.5}, .upper = {x_lo + 2.0, 1.3, 0.3}, .amp = 0.0};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0}, edges[3][2], jac = 1.0;
  int cells[3] = {4, 3, 2};
  struct gkyl_vlasov_position_map_inp pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    edges[d][0] = bm.lower[d];
    edges[d][1] = bm.upper[d];
    pmap[d] = (struct gkyl_vlasov_position_map_inp){.eval_pmap = edge_map, .ctx = edges[d]};
    jac *= bm.upper[d] - bm.lower[d];
  }
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = edge_bc;
  evalf_t map = box_map_func(cdim);
  struct gr_solve box, map_solve[2];
  gr_solve_init(&box, cdim, is_ultra_rel, rp, true, bm.lower, bm.upper, cells, 0, 0, 0, bc, false);
  gr_solve_init(
    &map_solve[0], cdim, is_ultra_rel, rp, true, lower, upper, cells, map, &bm, 0, bc, false
  );
  gr_solve_init(
    &map_solve[1], cdim, is_ultra_rel, rp, true, lower, upper, cells, 0, 0, pmap, bc, false
  );

  int ncomp = box.num_eq * box.num_basis;
  long vol = box.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *fluid_map = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs_map = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *limited = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  uint64_t st = 29 + cdim;
  // Slopes with which the traces on every face are admissible.
  random_fill(&box, 0.02, &st, fluid);
  gr_solve_rhs(&box, fluid, rhs);
  gkyl_array_copy(limited, fluid);
  gkyl_dg_fluid_limiter_slope(box.limiter, &box.local, 0, 0, limited);
  double scale = max_abs(rhs, &box.local), scale_rate = max_abs(box.rate_surf, &box.local);
  double scale_fluid = max_abs(fluid, &box.local);
  double change = scaled_diff(limited, 1.0, fluid, &box.local);
  TEST_CHECK(change > 1.0e-3 * scale_fluid);
  TEST_MSG("the limiter changes the state by %.3e of %.3e", change, scale_fluid);

  for (int k = 0; k < 2; ++k) {
    struct gr_solve *s = &map_solve[k];
    gkyl_array_set(fluid_map, jac, fluid);
    gr_solve_rhs(s, fluid_map, rhs_map);
    gkyl_dg_fluid_limiter_slope(s->limiter, &s->local, 0, 0, fluid_map);
    double err = scaled_diff(rhs_map, jac, rhs, &box.local);
    double err_rate = scaled_diff(s->rate_surf, 1.0, box.rate_surf, &box.local);
    double err_limited = scaled_diff(fluid_map, jac, limited, &box.local);
    TEST_CHECK(
      err < 1.0e-12 * scale && err_rate < 1.0e-12 * scale_rate &&
      err_limited < 1.0e-12 * scale_fluid
    );
    TEST_MSG(
      "%dx %s rp %d bc %d %s: right side %.3e of %.3e, CFL rates %.3e of %.3e, limited state %.3e "
      "of %.3e",
      cdim, is_ultra_rel ? "ultra_rel" : "euler", rp, edge_bc, k == 0 ? "mapc2p" : "position map",
      err, scale, err_rate, scale_rate, err_limited, scale_fluid
    );
  }

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_map);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_map);
  gkyl_array_release(limited);
  gr_solve_release(&box);
  gr_solve_release(&map_solve[0]);
  gr_solve_release(&map_solve[1]);
}

static void
test_affine(void)
{
  enum gkyl_dg_fluid_flux_bc bcs[3] = {
    GKYL_DG_FLUID_FLUX_BC_NONE, GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_REFLECT
  };
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int b = 0; b < 3; ++b) {
      for (int rp = 0; rp < 3; ++rp) {
        test_affine_case(cdim, false, rp, bcs[b]);
        test_affine_case(cdim, true, rp, bcs[b]);
      }
    }
  }
}

// A gas at rest with a uniform pressure on the Kerr spacetime on a wavy map.
static void
test_balance_case(int cdim, bool is_ultra_rel, int rp)
{
  struct gr_solve s;
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3};
  gr_solve_init(
    &s, cdim, is_ultra_rel, rp, true, lower, upper, cells, box_map_func(cdim), &bm, 0, 0, false
  );
  int nb = s.num_basis, ne = s.num_eq, ncomp = ne * nb;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);

  // The state per unit sqrt(gamma) of a gas at rest does not depend on the metric.
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(s.spacetime, 0.0, 2.0, 0.8, 0.0, &mp);
  double vel[3] = {0.0, 0.0, 0.0}, q[5], inv[3][3];
  cons_state(&s, &mp, 1.2, 0.3, vel, q);
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  struct dens_state_ctx ds = {.s = &s};
  for (int m = 0; m < ne; ++m) {
    ds.q0[m] = q[m] / sqrt_det;
  }
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, dens_state, &ds, ne, fluid);
  gr_solve_rhs(&s, fluid, rhs);

  // The rest of the source at the nodes: -J sqrt(gamma) (E + p) d_i alpha, with J sqrt(gamma) p
  // the primitive variable of the nodes.
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  double worst = 0.0, scale = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *r = gkyl_array_cfetch(rhs, loc);
    const double *prim = gkyl_array_cfetch(s.prim, loc);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(s.records->node_geom, loc);
    double energy[8], dens[8] = {0.0};
    to_nodal(&f[(is_ultra_rel ? 0 : 4) * nb], energy);
    if (!is_ultra_rel) {
      to_nodal(&f[0], dens);
    }
    for (int i = 0; i < 3; ++i) {
      double nodal[8], ref[8];
      for (int n = 0; n < nb; ++n) {
        nodal[n] = -(energy[n] + dens[n] + prim[3 * nb + n]) * geom[n].metric.dlapse[i];
      }
      to_modal(nodal, ref);
      for (int k = 0; k < nb; ++k) {
        worst = fmax(worst, fabs(r[(1 + i) * nb + k] - ref[k]));
      }
    }
    scale = fmax(scale, fabs(prim[3 * nb]) / dx_min(&s.grid));
  }
  TEST_CHECK(worst < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: momentum rate minus the rest of the source %.3e (scale %.3e)", cdim,
    is_ultra_rel ? "ultra_rel" : "euler", rp, worst, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gr_solve_release(&s);
}

static void
test_balance(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_balance_case(cdim, false, rp);
      test_balance_case(cdim, true, rp);
    }
  }
}

// Copy or reflecting edges of direction 0 in Minkowski space on the wavy map of the unit cube (the
// other directions periodic).
static void
test_edges_case(int cdim, bool is_ultra_rel, int rp, enum gkyl_dg_fluid_flux_bc edge_bc)
{
  struct gr_solve s;
  struct box_map_ctx bm = {.lower = {0.0, 0.0, 0.0}, .upper = {1.0, 1.0, 1.0}, .amp = 0.04};
  int cells[3] = {6, 5, 4};
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = edge_bc;
  gr_solve_init(
    &s, cdim, is_ultra_rel, rp, false, bm.lower, bm.upper, cells, box_map_func(cdim), &bm, 0, bc,
    false
  );
  int nb = s.num_basis, ncomp = s.num_eq * nb;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  const char *name = is_ultra_rel ? "ultra_rel" : "euler";

  // A uniform flow (copy edges) or a gas at rest (reflecting edges).
  bool is_reflect = edge_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(s.spacetime, 0.0, 0.0, 0.0, 0.0, &mp);
  double vel[3] = {0.4, -0.3, 0.2};
  for (int i = 0; is_reflect && i < 3; ++i) {
    vel[i] = 0.0;
  }
  struct dens_state_ctx ds = {.s = &s};
  cons_state(&s, &mp, 1.3, 0.9, vel, ds.q0);
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, dens_state, &ds, s.num_eq, fluid);
  nan_ghost(&s, 0, fluid);
  gr_solve_rhs(&s, fluid, rhs);
  double qmax = 0.0;
  for (int m = 0; m < s.num_eq; ++m) {
    qmax = fmax(qmax, fabs(ds.q0[m]));
  }
  double scale = qmax / dx_min(&s.grid), max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d bc %d: largest |rhs| %.3e, scale %.3e", cdim, name, rp, edge_bc, max_rhs, scale
  );

  // No mass crosses a reflecting wall: the mass flux stored on the wall faces (those of the
  // lowest cells and of the upper ghost layer of direction 0), against the largest stored flux.
  if (is_reflect && !is_ultra_rel) {
    uint64_t st = 41 + cdim;
    random_fill(&s, 0.05, &st, fluid);
    nan_ghost(&s, 0, fluid);
    gr_solve_rhs(&s, fluid, rhs);
    TEST_CHECK(isfinite(max_abs(rhs, &s.local)));
    int num_surf = gkyl_dg_conf_flux_surf_num_surf_basis(&s.basis);
    double flux_scale = max_abs(s.conf_flux_surf, &s.local), max_mass = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &s.local);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[0] != s.local.lower[0]) {
        continue;
      }
      for (int e = 0; e < 2; ++e) {
        int idx_face[GKYL_MAX_DIM];
        gkyl_copy_int_arr(cdim, iter.idx, idx_face);
        idx_face[0] = e == 0 ? s.local.lower[0] : s.local.upper[0] + 1;
        const double *flux =
          gkyl_array_cfetch(s.conf_flux_surf, gkyl_range_idx(&s.local_ext, idx_face));
        for (int k = 0; k < num_surf; ++k) {
          max_mass = fmax(max_mass, fabs(flux[k]));
        }
      }
    }
    TEST_CHECK(max_mass < 1.0e-13 * flux_scale);
    TEST_MSG("%dx rp %d: wall mass flux %.3e of %.3e", cdim, rp, max_mass, flux_scale);
  }

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gr_solve_release(&s);
}

static void
test_edges(void)
{
  enum gkyl_dg_fluid_flux_bc bcs[2] = {GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_REFLECT};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int b = 0; b < 2; ++b) {
      for (int rp = 0; rp < 3; ++rp) {
        test_edges_case(cdim, false, rp, bcs[b]);
        test_edges_case(cdim, true, rp, bcs[b]);
      }
    }
  }
}

// Copy edges of direction 0 on the Kerr spacetime on a wavy map, against the interface fluxes with
// the ghost cells of copy_edge_ghost.
static void
test_copy_edge_case(int cdim, bool is_ultra_rel, int rp)
{
  struct gr_solve s, ref;
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 5, 4};
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_COPY;
  evalf_t map = box_map_func(cdim);
  gr_solve_init(&s, cdim, is_ultra_rel, rp, true, lower, upper, cells, map, &bm, 0, bc, false);
  gr_solve_init(&ref, cdim, is_ultra_rel, rp, true, lower, upper, cells, map, &bm, 0, 0, false);
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs_ref = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  uint64_t st = 53 + cdim;
  random_fill(&s, 0.02, &st, fluid);
  nan_ghost(&s, 0, fluid);
  gr_solve_rhs(&s, fluid, rhs);
  copy_edge_ghost(&ref, fluid);
  gr_solve_rhs(&ref, fluid, rhs_ref);

  double scale = max_abs(rhs_ref, &s.local), max_err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local, iter.idx);
    const double *r = gkyl_array_cfetch(rhs, loc), *r_ref = gkyl_array_cfetch(rhs_ref, loc);
    for (int k = 0; k < ncomp; ++k) {
      max_err = fmax(max_err, isfinite(r[k]) ? fabs(r[k] - r_ref[k]) : INFINITY);
    }
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest difference %.3e of %.3e", cdim, is_ultra_rel ? "ultra_rel" : "euler", rp,
    max_err, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_ref);
  gr_solve_release(&s);
  gr_solve_release(&ref);
}

static void
test_copy_edge(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_copy_edge_case(cdim, false, rp);
      test_copy_edge_case(cdim, true, rp);
    }
  }
}

// Reflecting edges of direction 0 on the Kerr spacetime on a wavy map.
static void
test_wall_case(int cdim, bool is_ultra_rel, int rp)
{
  struct gr_solve s;
  struct box_map_ctx bm = {.lower = {2.3, 0.4, -0.5}, .upper = {4.3, 1.3, 0.3}, .amp = 0.04};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 5, 4};
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  gr_solve_init(
    &s, cdim, is_ultra_rel, rp, true, lower, upper, cells, box_map_func(cdim), &bm, 0, bc, false
  );
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  uint64_t st = 59 + cdim;
  random_fill(&s, 0.05, &st, fluid);
  nan_ghost(&s, 0, fluid);
  gr_solve_rhs(&s, fluid, rhs);
  TEST_CHECK(isfinite(max_abs(rhs, &s.local)));

  // The stored fluxes at the nodes of the wall faces (those of the lowest cells and of the upper
  // ghost layer of direction 0): that of the energy at infinity is
  // alpha (F_tau + F_D) - beta^i F_S_i, with F_E for F_tau + F_D of the ultra-relativistic gas.
  int num_surf = gkyl_dg_conf_flux_surf_num_surf_basis(&s.basis);
  struct gkyl_basis surf_basis;
  gkyl_cart_modal_serendip(&surf_basis, cdim > 1 ? cdim - 1 : 1, 1);
  double max_mass = 0.0, max_energy = 0.0, scale = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[0] != s.local.lower[0]) {
      continue;
    }
    for (int e = 0; e < 2; ++e) {
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_face);
      idx_face[0] = e == 0 ? s.local.lower[0] : s.local.upper[0] + 1;
      const double *flux =
        gkyl_array_cfetch(s.conf_flux_surf, gkyl_range_idx(&s.local_ext, idx_face));
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(s.dg_geom, 0, idx_face);
      for (int n = 0; n < s.records->num_surf_nodes; ++n) {
        // In 1x the stored flux is the value at the face.
        double phi[4] = {1.0}, fn[5] = {0.0};
        if (cdim > 1) {
          surf_basis.eval(&s.dg_geom->surf_ords[(cdim - 1) * n], phi);
        }
        for (int c = 0; c < s.num_eq; ++c) {
          for (int k = 0; k < num_surf; ++k) {
            fn[c] += phi[k] * flux[c * num_surf + k];
          }
        }
        struct gkyl_gr_metric_point mp;
        const double *xp = sg[n].x.x;
        gkyl_gr_spacetime_metric_point(s.spacetime, 0.0, xp[0], xp[1], xp[2], &mp);
        double f_energy = mp.lapse * (is_ultra_rel ? fn[0] : fn[4] + fn[0]);
        for (int i = 0; i < 3; ++i) {
          f_energy -= mp.shift[i] * fn[1 + i];
          scale = fmax(scale, fabs(fn[1 + i]));
        }
        max_energy = fmax(max_energy, fabs(f_energy));
        max_mass = fmax(max_mass, is_ultra_rel ? 0.0 : fabs(fn[0]));
      }
    }
  }
  TEST_CHECK(max_mass == 0.0);
  TEST_CHECK(max_energy < 1.0e-13 * scale);
  TEST_MSG(
    "%dx %s rp %d: wall fluxes of mass %.3e and of energy at infinity %.3e, of momentum %.3e", cdim,
    is_ultra_rel ? "ultra_rel" : "euler", rp, max_mass, max_energy, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gr_solve_release(&s);
}

static void
test_wall(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_wall_case(cdim, false, rp);
      test_wall_case(cdim, true, rp);
    }
  }
}

// The characteristic limiter on the Kerr spacetime on a wavy map: it keeps a state whose q (the
// state over J at the interior nodes, with the momentum by its components along the legs of the
// frame of each node) is linear in the computational coordinates, and the cell averages of a state
// that it limits.
static void
test_limiter_case(int cdim, bool is_ultra_rel)
{
  struct gr_solve s;
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 5, 4};
  gr_solve_init(
    &s, cdim, is_ultra_rel, 0, true, lower, upper, cells, box_map_func(cdim), &bm, 0, 0, false
  );
  int nb = s.num_basis, ne = s.num_eq, ncomp = ne * nb;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *limited = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  const char *name = is_ultra_rel ? "ultra_rel" : "euler";

  // The frames in which the limiter takes the eigenvectors: orthonormal components along the legs
  // of the frame of the coordinate directions at the center of the cell, whose sums with those
  // legs are the legs of the frame of the center for each direction of the grid.
  double err_ortho = 0.0, err_legs = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local, iter.idx);
    const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(s.records->center, loc);
    const struct gkyl_wave_cell_geom *frame = gkyl_array_cfetch(s.limiter->frame, loc);
    const double *coord[3] = {center[cdim].norm, center[cdim].tau1, center[cdim].tau2};
    for (int d = 0; d < cdim; ++d) {
      const double *comp[3] = {frame->norm[d], frame->tau1[d], frame->tau2[d]};
      const double *leg[3] = {center[d].norm, center[d].tau1, center[d].tau2};
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          double dot = 0.0, sum = 0.0;
          for (int i = 0; i < 3; ++i) {
            dot += comp[a][i] * comp[b][i];
            sum += comp[a][i] * coord[i][b];
          }
          err_ortho = fmax(err_ortho, fabs(dot - (a == b ? 1.0 : 0.0)));
          err_legs = fmax(err_legs, fabs(sum - leg[a][b]));
        }
      }
    }
  }
  TEST_CHECK(err_ortho < 1.0e-13 && err_legs < 1.0e-13);
  TEST_MSG("%dx %s: frames of the limiter, %.3e and %.3e", cdim, name, err_ortho, err_legs);

  // q of a gas in the flat metric, of slopes 0.1 slope[d] q[0] over the length of the grid along
  // d: close to the same difference between neighboring cells in every direction. The cell average
  // of a scalar of q is its value at the center of mass of J in the cell, and the differences of
  // the averages support the slopes.
  struct gkyl_gr_metric_point flat = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  double vel[3] = {0.1, 0.05, -0.05}, slope[3] = {1.0, 0.8, 0.6}, q0[5];
  cons_state(&s, &flat, 1.0, 0.5, vel, q0);
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  gkyl_range_iter_init(&iter, &s.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(s.records->node_geom, loc);
    const struct gkyl_dg_map_vol *map = gkyl_array_cfetch(s.records->vol_map, loc);
    double *f = gkyl_array_fetch(fluid, loc), xc[3], nodal[5][8];
    gkyl_rect_grid_cell_center(&s.grid, iter.idx, xc);
    for (int n = 0; n < nb; ++n) {
      double qn[5], recip[3][3];
      for (int m = 0; m < ne; ++m) {
        qn[m] = q0[m];
        for (int d = 0; d < cdim; ++d) {
          double x = xc[d] + 0.5 * s.grid.dx[d] * s.dg_geom->vol_ords[cdim * n + d];
          qn[m] += (m % 2 ? -0.1 : 0.1) * q0[0] * slope[d] * (x - 0.5);
        }
      }
      gkyl_gr_metric_point_recip_triple(
        geom[n].frame.norm, geom[n].frame.tau1, geom[n].frame.tau2, recip[0], recip[1], recip[2]
      );
      for (int m = 0; m < ne; ++m) {
        nodal[m][n] = qn[m] / map[n].rjac;
      }
      for (int i = 0; i < 3; ++i) {
        nodal[1 + i][n] =
          (qn[1] * recip[0][i] + qn[2] * recip[1][i] + qn[3] * recip[2][i]) / map[n].rjac;
      }
    }
    for (int m = 0; m < ne; ++m) {
      to_modal(nodal[m], &f[m * nb]);
    }
  }
  gkyl_array_copy(limited, fluid);
  gkyl_dg_fluid_limiter_slope(s.limiter, &s.local, 0, 0, limited);
  double scale = max_abs(fluid, &s.local), change = scaled_diff(limited, 1.0, fluid, &s.local);
  TEST_CHECK(change < 1.0e-13 * scale);
  TEST_MSG("%dx %s: linear q, the state changes by %.3e of %.3e", cdim, name, change, scale);

  uint64_t st = 67 + cdim;
  random_fill(&s, 0.05, &st, fluid);
  gkyl_array_copy(limited, fluid);
  gkyl_dg_fluid_limiter_slope(s.limiter, &s.local, 0, 0, limited);
  bool avg_kept = true;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local, iter.idx);
    const double *f = gkyl_array_cfetch(limited, loc), *f0 = gkyl_array_cfetch(fluid, loc);
    for (int m = 0; m < ne; ++m) {
      avg_kept = avg_kept && f[m * nb] == f0[m * nb];
    }
  }
  scale = max_abs(fluid, &s.local);
  change = scaled_diff(limited, 1.0, fluid, &s.local);
  TEST_CHECK(avg_kept);
  TEST_CHECK(change > 1.0e-3 * scale);
  TEST_MSG("%dx %s: random cells, the state changes by %.3e of %.3e", cdim, name, change, scale);

  gkyl_array_release(fluid);
  gkyl_array_release(limited);
  gr_solve_release(&s);
}

static void
test_limiter(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_limiter_case(cdim, false);
    test_limiter_case(cdim, true);
  }
}

#ifdef GKYL_HAVE_CUDA
// Largest difference over the cells of a range of a device array with a host array, relative to
// the largest entry of the host array.
static double
device_diff(
  const struct gkyl_array *arr_dev, const struct gkyl_array *ref, const struct gkyl_range *range
)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_DOUBLE, arr_dev->ncomp, arr_dev->size);
  gkyl_array_copy(arr_ho, arr_dev);
  double diff = scaled_diff(arr_ho, 1.0, ref, range) / max_abs(ref, range);
  gkyl_array_release(arr_ho);
  return diff;
}

// The solve on the device against the host on the Kerr spacetime on a wavy map, with reflecting
// edges in direction 0 and copy edges in direction 1, for a state with a different value in every
// coefficient whose slopes leave nodes of the interior inadmissible: the positivity limiter, the node primitive
// variables, the right side and the CFL rates, the characteristic limiter, the output expansions
// and the integrated quantities, all to round-off.
static void
test_device_case(int cdim, bool is_ultra_rel, int rp)
{
  struct gr_solve s, s_dev;
  struct box_map_ctx bm = {.lower = {2.3, 0.4, -0.5}, .upper = {4.3, 1.3, 0.3}, .amp = 0.04};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 5, 4};
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  if (cdim > 1) {
    bc[1] = bc[cdim + 1] = GKYL_DG_FLUID_FLUX_BC_COPY;
  }
  evalf_t map = box_map_func(cdim);
  gr_solve_init(&s, cdim, is_ultra_rel, rp, true, lower, upper, cells, map, &bm, 0, bc, false);
  gr_solve_init(&s_dev, cdim, is_ultra_rel, rp, true, lower, upper, cells, map, &bm, 0, bc, true);
  int ncomp = s.num_eq * s.num_basis, num_integ = gkyl_dg_calc_gr_fluid_vars_num_integrated(s.calc);
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = mkarr(false, ncomp, vol), *fluid_dev = mkarr(true, ncomp, vol);
  struct gkyl_array *rhs = mkarr(false, ncomp, vol), *rhs_dev = mkarr(true, ncomp, vol);
  struct gkyl_array *out = mkarr(false, ncomp, vol), *out_dev = mkarr(true, ncomp, vol);
  struct gkyl_array *integ = mkarr(false, num_integ, vol), *integ_dev = mkarr(true, num_integ, vol);
  // Slopes of a relative 0.4 in the interior and of 0.05 in the ghost cells, which the faces
  // without flux boundary conditions take.
  uint64_t st = 71 + cdim;
  random_fill(&s, 0.05, &st, fluid);
  random_fill(&s, 0.4, &st, out);
  gkyl_array_copy_range(fluid, out, &s.local);
  gkyl_array_copy(fluid_dev, fluid);
  const char *name = is_ultra_rel ? "ultra_rel" : "euler";

  gkyl_array_copy(rhs, fluid);
  gkyl_dg_fluid_limiter_positivity(s.limiter, &s.local, fluid, 0);
  double change_pos = scaled_diff(fluid, 1.0, rhs, &s.local) / max_abs(rhs, &s.local);
  gkyl_dg_fluid_limiter_positivity(s_dev.limiter, &s.local, fluid_dev, 0);
  double diff_pos = device_diff(fluid_dev, fluid, &s.local);
  gkyl_array_copy(fluid_dev, fluid);

  gr_solve_rhs(&s, fluid, rhs);
  gr_solve_rhs(&s_dev, fluid_dev, rhs_dev);
  double diff_prim = device_diff(s_dev.prim, s.prim, &s.local);
  double diff_rhs = device_diff(rhs_dev, rhs, &s.local);
  double diff_rate = device_diff(s_dev.cflrate, s.cflrate, &s.local);

  gkyl_dg_calc_gr_fluid_vars_prim_out(s.calc, &s.local, fluid, out);
  gkyl_dg_calc_gr_fluid_vars_prim_out(s_dev.calc, &s.local, fluid_dev, out_dev);
  double diff_out = device_diff(out_dev, out, &s.local);
  gkyl_dg_calc_gr_fluid_vars_integrated(s.calc, &s.local, fluid, integ);
  gkyl_dg_calc_gr_fluid_vars_integrated(s_dev.calc, &s.local, fluid_dev, integ_dev);
  double diff_integ = device_diff(integ_dev, integ, &s.local);

  gkyl_array_copy(rhs, fluid);
  gkyl_dg_fluid_limiter_slope(s.limiter, &s.local, 0, 0, fluid);
  gkyl_dg_fluid_limiter_slope(s_dev.limiter, &s.local, 0, 0, fluid_dev);
  double change_lim = scaled_diff(fluid, 1.0, rhs, &s.local) / max_abs(rhs, &s.local);
  double diff_lim = device_diff(fluid_dev, fluid, &s.local);

  double tol = 1.0e-13;
  TEST_CHECK(change_pos > 1.0e-3 && change_lim > 1.0e-3);
  TEST_CHECK(diff_pos < tol && diff_lim < tol);
  TEST_CHECK(diff_prim < tol && diff_rhs < tol && diff_rate < tol);
  TEST_CHECK(diff_out < tol && diff_integ < tol);
  TEST_MSG(
    "%dx %s rp %d: device against host, positivity %.2e (change %.2e), prim %.2e, rhs %.2e, "
    "rate %.2e, limiter %.2e (change %.2e), output %.2e, integrated %.2e",
    cdim, name, rp, diff_pos, change_pos, diff_prim, diff_rhs, diff_rate, diff_lim, change_lim,
    diff_out, diff_integ
  );

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_dev);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_dev);
  gkyl_array_release(out);
  gkyl_array_release(out_dev);
  gkyl_array_release(integ);
  gkyl_array_release(integ_dev);
  gr_solve_release(&s);
  gr_solve_release(&s_dev);
}

static void
test_device(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 3; ++rp) {
      test_device_case(cdim, false, rp);
      test_device_case(cdim, true, rp);
    }
  }
}
#endif

TEST_LIST = {
  {"uniform", test_uniform},
  {"affine", test_affine},
  {"balance", test_balance},
  {"edges", test_edges},
  {"copy_edge", test_copy_edge},
  {"wall", test_wall},
  {"limiter", test_limiter},
#ifdef GKYL_HAVE_CUDA
  {"device", test_device},
#endif
  {NULL, NULL}
};
