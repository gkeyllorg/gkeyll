// Tests of the DG equation objects of the special relativistic Euler equations, the gas with a
// rest-mass density (gkyl_dg_sr_euler) and the ultra-relativistic gas (gkyl_dg_sr_ultra_rel_euler),
// on grids with a map, against the general relativistic object (gkyl_dg_gr_euler) in Minkowski
// space: the geometry at the nodes (that of mapc2p in a gkyl_dg_geom with 2 nodes
// per direction, or that of a position map), the face fluxes through gkyl_dg_conf_flux_surf and the
// volume and surface terms through gkyl_hyper_dg, at p = 1 in 1x, 2x and 3x, with every Riemann
// solver. The evolved state of both objects is J [D, S_x, S_y, S_z, tau] (J [E, S_x, S_y, S_z] for
// the ultra-relativistic gas), with J the Jacobian of the map: in Minkowski space in Cartesian
// coordinates the momentum with the index down is the Cartesian one.
//   minkowski: for a state with a different value in every coefficient, the right side and the CFL
//              rates of the special relativistic object are those of the general relativistic one
//              to round-off: on a periodic wavy map, on the same map with reflecting edges in
//              direction 0, on an affine map with copy and reflecting edges, and on a position map
//              without and with copy and reflecting edges. The general relativistic copy edge keeps
//              the components of the momentum in the frame of the coordinate directions, the
//              special relativistic one the Cartesian components; the two agree where the frames of
//              the two faces of the boundary cell are the same, as on the affine map and the
//              position map. The ghost cells of the edges hold NaN.
//   uniform  : on a periodic wavy map the right side of a uniform flow (the projection of the state
//              times J) vanishes to round-off.
//   mass_flux: on a periodic wavy map, for a state that is J times random primitive variables at
//              every node, the mass flux of the physical state takes the value D v of the
//              primitive variables at the nodes, and the mass flux of the state J times that, to
//              round-off; J differs between the nodes.
//   sources  : on the same map and state, for the ideal gas (gas_gamma = 5/3), the RC gas and the
//              Synge gas with vdim 2 and 3, with a random acceleration a, source rate nu_Q and
//              Theta_Q at every node: the acceleration source is J [0, D a, D v.a] at the nodes and
//              that of the Lorentz force without the field (qB = 0, omega_p = 0), to round-off; for
//              the ideal gas its rate is the largest |a|/(h W c_s) of the physical primitive
//              variables. The explicit temperature source is J nu_Q (q(rho, Theta_Q, u) - q) at the
//              nodes and adds the largest nu_Q to the rate. The backward-Euler step, for nu_Q dt
//              from 1e-2 to 1e2, keeps D and leaves the residual (1 + a) q' - a q_Q(q') - q of the
//              state q' it returns to round-off, with q' recovered by gkyl_wv_sr_euler_prim_vars
//              and Theta' between Theta and Theta_Q; the ideal gas keeps rho and u, with Theta' =
//              (Theta + a Theta_Q)/(1 + a).
#include <acutest.h>

#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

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

// The solve of a p = 1 grid of the unit cube with the special relativistic object, or with the
// general relativistic one in Minkowski space: mapped by mapc2p (the node geometry of the
// map with 2 nodes per direction) or by a position map, with the primitive variables, the face
// fluxes, the equation object and the solver of the volume and surface terms.
struct sr_solve {
  int cdim, num_eq, num_basis;
  bool is_ultra_rel, is_gr;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_gr_spacetime *spacetime;
  struct gkyl_gr_spacetime_eval_ctx eval_ctx;
  struct gkyl_dg_geom *dg_geom;
  struct gkyl_dg_node_geom *node_geom;
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *prim, *conf_flux_surf, *rate_surf, *cflrate;
  struct gkyl_dg_calc_sr_fluid_vars *calc_sr;
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *calc_ultra_rel;
  struct gkyl_dg_calc_gr_fluid_vars *calc_gr;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// Solver rp of the system: 0 HLLC, 1 HLL, 2 Lax. The grid of the given cells; map is the mapping
// mapc2p (0: none) and pmap the position map of each direction (0: none). The flux boundary
// conditions bc of the edges (0: none).
static void
sr_solve_init(
  struct sr_solve *s, int cdim, bool is_ultra_rel, bool is_gr, int rp, const int *cells,
  evalf_t map, void *map_ctx, const struct gkyl_vlasov_position_map_inp *pmap,
  const enum gkyl_dg_fluid_flux_bc *bc
)
{
  s->cdim = cdim;
  s->is_ultra_rel = is_ultra_rel;
  s->is_gr = is_gr;
  s->num_eq = is_ultra_rel ? 4 : 5;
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
  s->node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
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
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&s->basis, s->num_eq), vol);
  s->rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, vol);
  s->cflrate = gkyl_array_new(GKYL_DOUBLE, 1, vol);
  s->calc_sr = 0;
  s->calc_ultra_rel = 0;
  s->calc_gr = 0;
  if (is_gr) {
    if (is_ultra_rel) {
      enum gkyl_wv_gr_ultra_rel_euler_rp rps[3] = {
        WV_GR_ULTRA_REL_EULER_RP_HLLC, WV_GR_ULTRA_REL_EULER_RP_HLL, WV_GR_ULTRA_REL_EULER_RP_LAX
      };
      s->wv = gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
        .gas_gamma = gas_gamma_ultra_rel,
        .rp_type = rps[rp],
      });
    } else {
      enum gkyl_wv_gr_euler_rp rps[3] = {
        WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL, WV_GR_EULER_RP_LAX
      };
      s->wv = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
        .eos = WV_SR_EULER_EOS_IDEAL,
        .gas_gamma = gas_gamma_euler,
        .rp_type = rps[rp],
      });
    }
    struct gkyl_dg_gr_euler_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .node_geom = s->node_geom,
      .prim = s->prim,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_gr_euler_inew(&eqn_inp);
    s->calc_gr = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
      .wv_eqn = s->wv,
      .cbasis = &s->basis,
      .node_geom = s->node_geom,
    });
  } else if (is_ultra_rel) {
    enum gkyl_wv_sr_ultra_rel_euler_rp rps[3] = {
      WV_SR_ULTRA_REL_EULER_RP_HLLC, WV_SR_ULTRA_REL_EULER_RP_HLL, WV_SR_ULTRA_REL_EULER_RP_LAX
    };
    s->wv = gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = gas_gamma_ultra_rel,
      .rp_type = rps[rp],
    });
    struct gkyl_dg_sr_ultra_rel_euler_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .node_geom = s->node_geom,
      .prim = s->prim,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_sr_ultra_rel_euler_inew(&eqn_inp);
    s->calc_ultra_rel =
      gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
        .wv_eqn = s->wv,
        .cbasis = &s->basis,
        .node_geom = s->node_geom,
      });
  } else {
    enum gkyl_wv_sr_euler_rp rps[3] = {WV_SR_EULER_RP_HLLC, WV_SR_EULER_RP_HLL, WV_SR_EULER_RP_LAX};
    s->wv = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma_euler,
      .rp_type = rps[rp],
    });
    struct gkyl_dg_sr_euler_inp eqn_inp = {
      .cbasis = &s->basis,
      .conf_range = &s->local_ext,
      .wv_eqn = s->wv,
      .node_geom = s->node_geom,
      .prim = s->prim,
      .conf_flux_surf = s->conf_flux_surf,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      eqn_inp.bc[e] = bcs[e];
    }
    s->eqn = gkyl_dg_sr_euler_inew(&eqn_inp);
    s->calc_sr = gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
      .wv_eqn = s->wv,
      .cbasis = &s->basis,
      .node_geom = s->node_geom,
    });
  }
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, false);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, false);
}

// The right side of the state fluid (its ghost cells set) and the CFL rates of the cells: the
// primitive variables at the nodes, the face fluxes, and the volume and surface terms.
static void
sr_solve_rhs(struct sr_solve *s, const struct gkyl_array *fluid, struct gkyl_array *rhs)
{
  if (s->calc_gr) {
    gkyl_dg_calc_gr_fluid_vars_advance(s->calc_gr, &s->local, fluid, s->prim);
  } else if (s->calc_ultra_rel) {
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(s->calc_ultra_rel, &s->local, fluid, s->prim);
  } else {
    gkyl_dg_calc_sr_fluid_vars_advance(s->calc_sr, &s->local, fluid, s->prim);
  }
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->local, fluid, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->local, fluid, s->cflrate, rhs);
}

static void
sr_solve_release(struct sr_solve *s)
{
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  if (s->calc_gr) {
    gkyl_dg_calc_gr_fluid_vars_release(s->calc_gr);
  }
  if (s->calc_ultra_rel) {
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(s->calc_ultra_rel);
  }
  if (s->calc_sr) {
    gkyl_dg_calc_sr_fluid_vars_release(s->calc_sr);
  }
  gkyl_dg_eqn_release(s->eqn);
  gkyl_array_release(s->prim);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_array_release(s->rate_surf);
  gkyl_array_release(s->cflrate);
  gkyl_wv_eqn_release(s->wv);
  gkyl_dg_node_geom_release(s->node_geom);
  if (s->dg_geom) {
    gkyl_dg_geom_release(s->dg_geom);
  }
  gkyl_gr_spacetime_release(s->spacetime);
  gkyl_vlasov_position_map_release(s->pos_map);
}

// Conserved state of the system, from the special relativistic object of the system: the
// rest-frame density (energy density for the ultra-relativistic gas), the temperature p/rho of the
// gas with a rest-mass density and the velocity.
static void
cons_state(
  const struct gkyl_wv_eqn *wv_sr, bool is_ultra_rel, double dens, double theta, const double *vel,
  double *q
)
{
  if (is_ultra_rel) {
    gkyl_wv_sr_ultra_rel_euler_cons_vars(wv_sr, dens, vel, q);
  } else {
    double w = 1.0 / sqrt(1.0 - (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]));
    double u[3] = {w * vel[0], w * vel[1], w * vel[2]};
    gkyl_wv_sr_euler_cons_vars(wv_sr, dens, theta, u, q);
  }
}

// A state with a different value in every coefficient of every cell of the local range: the cell
// average J of the first volume node of the node geometry times that of random primitive variables
// (density in [0.5, 1.5], temperature in [0.1, 1.1], |v|^2 below 0.6), plus slopes of relative size
// amp.
static void
random_fill(
  const struct sr_solve *s, const struct gkyl_wv_eqn *wv_sr, double amp, uint64_t *st,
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
      gkyl_array_cfetch(s->node_geom->vol_map, s->node_geom->map_stride * loc);
    double jac = 1.0 / map[0].rjac;
    double vel[3], vel_sq = 0.0, q0[5];
    for (int i = 0; i < 3; ++i) {
      vel[i] = 2.0 * rnd(st) - 1.0;
      vel_sq += vel[i] * vel[i];
    }
    double fac = sqrt(0.6 * rnd(st) / vel_sq);
    for (int i = 0; i < 3; ++i) {
      vel[i] *= fac;
    }
    double dens = 0.5 + rnd(st);
    cons_state(wv_sr, s->is_ultra_rel, dens, 0.1 + rnd(st), vel, q0);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < s->num_eq; ++m) {
      f[m * nb] = jac * q0[m] * norm;
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * jac * q0[0] * norm;
      }
    }
  }
}

// Fill the ghost cells of an array: the periodic image in the directions whose edges have no flux
// boundary condition (bc 0: none has one), NaN in the others, direction by direction (the corners
// too).
static void
fill_ghost(const struct sr_solve *s, const enum gkyl_dg_fluid_flux_bc *bc, struct gkyl_array *fluid)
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

// Kinds of the maps of the test cases.
enum map_kind {
  MAP_WAVY, // the wavy map as mapc2p
  MAP_AFFINE, // the affine map of the unit cube onto the box as mapc2p
  MAP_POSITION // the wavy map of each edge of the box as a position map
};

// The right sides and the CFL rates of the special and general relativistic solves of the same
// state, on the map of the kind, with the flux boundary condition edge_bc on the two edges of
// direction 0 (the other directions are periodic).
static void
test_minkowski_case(
  int cdim, bool is_ultra_rel, int rp, enum map_kind kind, enum gkyl_dg_fluid_flux_bc edge_bc
)
{
  struct box_map_ctx bm = {
    .lower = {1.3, 0.4, -0.5},
    .upper = {3.3, 1.3, 0.3},
    .amp = kind == MAP_WAVY ? 0.04 : 0.0,
  };
  struct edge_map_ctx em[3];
  struct gkyl_vlasov_position_map_inp pmap[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    em[d] = (struct edge_map_ctx){.lower = bm.lower[d], .upper = bm.upper[d], .amp = 0.05};
    pmap[d] = (struct gkyl_vlasov_position_map_inp){.eval_pmap = edge_map, .ctx = &em[d]};
  }
  evalf_t map = kind == MAP_POSITION ? 0 : box_map_func(cdim);
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = edge_bc;
  int cells[3] = {5, 4, 3};
  struct sr_solve sr, gr;
  sr_solve_init(
    &sr, cdim, is_ultra_rel, false, rp, cells, map, &bm, kind == MAP_POSITION ? pmap : 0, bc
  );
  sr_solve_init(
    &gr, cdim, is_ultra_rel, true, rp, cells, map, &bm, kind == MAP_POSITION ? pmap : 0, bc
  );

  int ncomp = sr.num_eq * sr.num_basis;
  long vol = sr.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs_sr = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs_gr = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  uint64_t st = 31 + cdim;
  random_fill(&sr, sr.wv, 0.02, &st, fluid);
  fill_ghost(&sr, bc, fluid);
  sr_solve_rhs(&sr, fluid, rhs_sr);
  sr_solve_rhs(&gr, fluid, rhs_gr);

  double scale = max_abs(rhs_gr, &sr.local), scale_rate = max_abs(gr.cflrate, &sr.local);
  double err = max_diff(rhs_sr, rhs_gr, &sr.local);
  double err_rate = max_diff(sr.cflrate, gr.cflrate, &sr.local);
  TEST_CHECK(err < 1.0e-12 * scale && err_rate < 1.0e-12 * scale_rate);
  TEST_MSG(
    "%dx %s rp %d map %d bc %d: right side %.3e of %.3e, CFL rates %.3e of %.3e", cdim,
    is_ultra_rel ? "ultra_rel" : "euler", rp, kind, edge_bc, err, scale, err_rate, scale_rate
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs_sr);
  gkyl_array_release(rhs_gr);
  sr_solve_release(&sr);
  sr_solve_release(&gr);
}

static void
test_minkowski(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int ur = 0; ur < 2; ++ur) {
      for (int rp = 0; rp < 3; ++rp) {
        test_minkowski_case(cdim, ur, rp, MAP_WAVY, GKYL_DG_FLUID_FLUX_BC_NONE);
        test_minkowski_case(cdim, ur, rp, MAP_WAVY, GKYL_DG_FLUID_FLUX_BC_REFLECT);
        test_minkowski_case(cdim, ur, rp, MAP_AFFINE, GKYL_DG_FLUID_FLUX_BC_COPY);
        test_minkowski_case(cdim, ur, rp, MAP_AFFINE, GKYL_DG_FLUID_FLUX_BC_REFLECT);
        test_minkowski_case(cdim, ur, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_NONE);
        test_minkowski_case(cdim, ur, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_COPY);
        test_minkowski_case(cdim, ur, rp, MAP_POSITION, GKYL_DG_FLUID_FLUX_BC_REFLECT);
      }
    }
  }
}

// The uniform state q0 of the num_eq components of ctx.
struct uniform_state_ctx {
  int num_eq;
  double q0[5];
};

static void
uniform_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct uniform_state_ctx *us = ctx;
  for (int m = 0; m < us->num_eq; ++m) {
    fout[m] = us->q0[m];
  }
}

// A uniform flow on the periodic wavy map: the face fluxes and the volume term cancel in every
// cell.
static void
test_uniform_case(int cdim, bool is_ultra_rel, int rp)
{
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  int cells[3] = {5, 4, 3};
  struct sr_solve s;
  sr_solve_init(&s, cdim, is_ultra_rel, false, rp, cells, box_map_func(cdim), &bm, 0, 0);
  int ncomp = s.num_eq * s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, vol);

  // The ghost cells take the projection too: the map repeats over the period.
  double vel[3] = {0.4, -0.3, 0.2};
  struct uniform_state_ctx us = {.num_eq = s.num_eq};
  cons_state(s.wv, is_ultra_rel, 1.3, 0.7, vel, us.q0);
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, uniform_state, &us, s.num_eq, fluid);
  sr_solve_rhs(&s, fluid, rhs);

  // Each term of the right side is of the size of the largest state over the cell length.
  double dx_min = s.grid.dx[0];
  for (int d = 1; d < cdim; ++d) {
    dx_min = fmin(dx_min, s.grid.dx[d]);
  }
  double scale = max_abs(fluid, &s.local) / dx_min, max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest |rhs| %.3e, scale %.3e", cdim, is_ultra_rel ? "ultra_rel" : "euler", rp,
    max_rhs, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  sr_solve_release(&s);
}

static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int ur = 0; ur < 2; ++ur) {
      for (int rp = 0; rp < 3; ++rp) {
        test_uniform_case(cdim, ur, rp);
      }
    }
  }
}

typedef void (*nodal_t)(const double *in, double *out);

// The mass flux of the physical state and that of the state, at the nodes, on the periodic wavy
// map of a grid of the unit cube.
static void
test_mass_flux_case(int cdim)
{
  const nodal_t to_modal[3] = {
    dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
    dg_conf_nodal_conf_to_modal_3x_ser_p1
  };
  const nodal_t to_nodal[3] = {
    dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
    dg_conf_nodal_conf_to_nodal_3x_ser_p1
  };
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  int cells[3] = {5, 4, 3};
  struct sr_solve s;
  sr_solve_init(&s, cdim, false, false, 0, cells, box_map_func(cdim), &bm, 0, 0);
  int nb = s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  struct gkyl_array *flux_phys = gkyl_array_new(GKYL_DOUBLE, 3 * nb, vol);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, 3 * nb, vol);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 4 * nb, vol);

  // At every node the state J times that of random primitive variables (density in [0.5, 1.5],
  // temperature in [0.1, 1.1], |v|^2 below 0.6), and the reference D v and J.
  uint64_t st = 57 + cdim;
  double jac_min = INFINITY, jac_max = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const struct gkyl_dg_map_vol *map =
      gkyl_array_cfetch(s.node_geom->vol_map, s.node_geom->map_stride * loc);
    double *ref_d = gkyl_array_fetch(ref, loc);
    double qn[5 * 8];
    for (int n = 0; n < nb; ++n) {
      double vel[3], vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        vel[i] = 2.0 * rnd(&st) - 1.0;
        vel_sq += vel[i] * vel[i];
      }
      double fac = sqrt(0.6 * rnd(&st) / vel_sq);
      vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        vel[i] *= fac;
        vel_sq += vel[i] * vel[i];
      }
      double dens = 0.5 + rnd(&st), q[5];
      cons_state(s.wv, false, dens, 0.1 + rnd(&st), vel, q);
      double jac = 1.0 / map[n].rjac;
      for (int m = 0; m < 5; ++m) {
        qn[m * nb + n] = jac * q[m];
      }
      double w = 1.0 / sqrt(1.0 - vel_sq);
      for (int c = 0; c < 3; ++c) {
        ref_d[c * nb + n] = dens * w * vel[c];
      }
      ref_d[3 * nb + n] = jac;
      jac_min = fmin(jac_min, jac);
      jac_max = fmax(jac_max, jac);
    }
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 5; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &f[m * nb]);
    }
  }

  gkyl_dg_calc_sr_fluid_vars_advance(s.calc_sr, &s.local, fluid, s.prim);
  gkyl_dg_calc_sr_fluid_vars_mass_flux_physical(s.calc_sr, &s.local, fluid, s.prim, flux_phys);
  gkyl_dg_calc_sr_fluid_vars_mass_flux(s.calc_sr, &s.local, fluid, s.prim, flux);

  double err_phys = 0.0, err = 0.0;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *ref_d = gkyl_array_cfetch(ref, loc);
    const double *flux_phys_d = gkyl_array_cfetch(flux_phys, loc);
    const double *flux_d = gkyl_array_cfetch(flux, loc);
    for (int c = 0; c < 3; ++c) {
      double node_phys[8], node[8];
      to_nodal[cdim - 1](&flux_phys_d[c * nb], node_phys);
      to_nodal[cdim - 1](&flux_d[c * nb], node);
      for (int n = 0; n < nb; ++n) {
        double jac = ref_d[3 * nb + n];
        err_phys = fmax(err_phys, fabs(node_phys[n] - ref_d[c * nb + n]));
        err = fmax(err, fabs(node[n] - jac * ref_d[c * nb + n]) / jac);
      }
    }
  }
  TEST_CHECK(err_phys < 1.0e-12 && err < 1.0e-12 && jac_max > 1.05 * jac_min);
  TEST_MSG(
    "%dx: mass flux of the physical state %.3e, of the state over J %.3e, J in [%.4f, %.4f]", cdim,
    err_phys, err, jac_min, jac_max
  );

  gkyl_array_release(fluid);
  gkyl_array_release(flux_phys);
  gkyl_array_release(flux);
  gkyl_array_release(ref);
  sr_solve_release(&s);
}

static void
test_mass_flux(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_mass_flux_case(cdim);
  }
}

// Equations of state of the source tests: the ideal gas, the RC gas and the Synge gas with vdim 3
// and 2.
static struct gkyl_wv_eqn *
sources_wv(int kind)
{
  enum gkyl_wv_sr_euler_eos eos[4] = {
    WV_SR_EULER_EOS_IDEAL, WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_SYNGE, WV_SR_EULER_EOS_SYNGE
  };
  return gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = eos[kind],
    .gas_gamma = gas_gamma_euler,
    .vdim = kind == 3 ? 2 : 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
  });
}

// The acceleration source, the explicit temperature source and the backward-Euler step of the
// temperature source of the state J times random primitive variables at every node, on the
// periodic wavy map of a grid of the unit cube, with the equation of state of the kind.
static void
test_sources_case(int cdim, int kind)
{
  const nodal_t to_modal[3] = {
    dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
    dg_conf_nodal_conf_to_modal_3x_ser_p1
  };
  const nodal_t to_nodal[3] = {
    dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
    dg_conf_nodal_conf_to_nodal_3x_ser_p1
  };
  const char *names[4] = {"ideal", "RC", "Synge vdim 3", "Synge vdim 2"};
  bool is_ideal = kind == 0;
  struct box_map_ctx bm = {.lower = {1.3, 0.4, -0.5}, .upper = {3.3, 1.3, 0.3}, .amp = 0.04};
  int cells[3] = {5, 4, 3};
  struct sr_solve s;
  sr_solve_init(&s, cdim, false, false, 0, cells, box_map_func(cdim), &bm, 0, 0);
  struct gkyl_wv_eqn *wv = sources_wv(kind);
  struct gkyl_dg_calc_sr_fluid_vars *calc =
    gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
      .wv_eqn = wv,
      .cbasis = &s.basis,
      .node_geom = s.node_geom,
    });
  int nb = s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  struct gkyl_array *fluid_im = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  struct gkyl_array *accel = gkyl_array_new(GKYL_DOUBLE, 3 * nb, vol);
  struct gkyl_array *qmem = gkyl_array_new(GKYL_DOUBLE, 6 * nb, vol);
  struct gkyl_array *omega_p_sq = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  struct gkyl_array *rate = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  struct gkyl_array *theta_q = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  struct gkyl_array *rhs_em = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  struct gkyl_array *cfl = gkyl_array_new(GKYL_DOUBLE, 1, vol);
  struct gkyl_array *cfl_em = gkyl_array_new(GKYL_DOUBLE, 1, vol);
  // reference primitive variables [rho, Theta, u_x, u_y, u_z] and J at the nodes
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 6 * nb, vol);
  gkyl_array_clear(qmem, 0.0);
  gkyl_array_clear(omega_p_sq, 0.0);

  // At every node the state J times that of random primitive variables (density in [0.5, 1.5],
  // Theta in [0.01, 3], |v|^2 below 0.9), the acceleration in [-1, 1]^3, nu_Q in [0.5, 1.5] and
  // Theta_Q in [0.01, 3].
  uint64_t st = 91 + 7 * cdim + kind;
  double jac_min = INFINITY, jac_max = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const struct gkyl_dg_map_vol *map =
      gkyl_array_cfetch(s.node_geom->vol_map, s.node_geom->map_stride * loc);
    double *ref_d = gkyl_array_fetch(ref, loc);
    double *rate_d = gkyl_array_fetch(rate, loc), *theta_q_d = gkyl_array_fetch(theta_q, loc);
    double qn[5 * 8], an[3 * 8];
    for (int n = 0; n < nb; ++n) {
      double vel[3], vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        vel[i] = 2.0 * rnd(&st) - 1.0;
        vel_sq += vel[i] * vel[i];
      }
      double fac = sqrt(0.9 * rnd(&st) / vel_sq);
      vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        vel[i] *= fac;
        vel_sq += vel[i] * vel[i];
      }
      double w = 1.0 / sqrt(1.0 - vel_sq);
      double dens = 0.5 + rnd(&st), theta = 0.01 + 2.99 * rnd(&st), q[5];
      double u[3] = {w * vel[0], w * vel[1], w * vel[2]};
      gkyl_wv_sr_euler_cons_vars(wv, dens, theta, u, q);
      double jac = 1.0 / map[n].rjac;
      for (int m = 0; m < 5; ++m) {
        qn[m * nb + n] = jac * q[m];
      }
      for (int c = 0; c < 3; ++c) {
        an[c * nb + n] = 2.0 * rnd(&st) - 1.0;
      }
      rate_d[n] = 0.5 + rnd(&st);
      theta_q_d[n] = 0.01 + 2.99 * rnd(&st);
      ref_d[n] = dens;
      ref_d[nb + n] = theta;
      for (int c = 0; c < 3; ++c) {
        ref_d[(2 + c) * nb + n] = u[c];
      }
      ref_d[5 * nb + n] = jac;
      jac_min = fmin(jac_min, jac);
      jac_max = fmax(jac_max, jac);
    }
    double *f = gkyl_array_fetch(fluid, loc);
    double *a = gkyl_array_fetch(accel, loc), *qm = gkyl_array_fetch(qmem, loc);
    for (int m = 0; m < 5; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &f[m * nb]);
    }
    for (int c = 0; c < 3; ++c) {
      to_modal[cdim - 1](&an[c * nb], &a[c * nb]);
      to_modal[cdim - 1](&an[c * nb], &qm[c * nb]);
    }
  }
  gkyl_dg_calc_sr_fluid_vars_advance(calc, &s.local, fluid, s.prim);

  // The acceleration source, and that of the Lorentz force without the field.
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cfl, 0.0);
  gkyl_dg_calc_sr_fluid_vars_accel_source(calc, &s.local, accel, fluid, s.prim, cfl, rhs);
  gkyl_array_clear(rhs_em, 0.0);
  gkyl_array_clear(cfl_em, 0.0);
  gkyl_dg_calc_sr_fluid_vars_em_source(
    calc, &s.local, qmem, omega_p_sq, fluid, s.prim, cfl_em, rhs_em
  );
  double err_accel = 0.0, err_rate = 0.0;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *ref_d = gkyl_array_cfetch(ref, loc), *rhs_d = gkyl_array_cfetch(rhs, loc);
    const double *a = gkyl_array_cfetch(accel, loc);
    double src[5][8], an[3][8];
    for (int m = 0; m < 5; ++m) {
      to_nodal[cdim - 1](&rhs_d[m * nb], src[m]);
    }
    for (int c = 0; c < 3; ++c) {
      to_nodal[cdim - 1](&a[c * nb], an[c]);
    }
    double rate_ref = 0.0;
    for (int n = 0; n < nb; ++n) {
      double dens = ref_d[n], theta = ref_d[nb + n], jac = ref_d[5 * nb + n];
      double u[3] = {ref_d[2 * nb + n], ref_d[3 * nb + n], ref_d[4 * nb + n]};
      double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      double jd = jac * dens * w, work = 0.0, acc_sq = 0.0;
      for (int c = 0; c < 3; ++c) {
        err_accel = fmax(err_accel, fabs(src[1 + c][n] - jd * an[c][n]) / jd);
        work += u[c] / w * an[c][n];
        acc_sq += an[c][n] * an[c][n];
      }
      err_accel = fmax(err_accel, fmax(fabs(src[4][n] - jd * work), fabs(src[0][n])) / jd);
      double h = 1.0 + gas_gamma_euler / (gas_gamma_euler - 1.0) * theta;
      double cs = sqrt(gas_gamma_euler * theta / h);
      rate_ref = fmax(rate_ref, sqrt(acc_sq) / (h * w * cs));
    }
    const double *cfl_d = gkyl_array_cfetch(cfl, loc);
    err_rate = is_ideal ? fmax(err_rate, fabs(cfl_d[0] - rate_ref) / rate_ref) : 0.0;
  }
  double diff_em = fmax(max_diff(rhs, rhs_em, &s.local), max_diff(cfl, cfl_em, &s.local));
  TEST_CHECK(err_accel < 1.0e-12 && err_rate < 1.0e-12 && diff_em < 1.0e-13);
  TEST_MSG(
    "%dx %s: acceleration source %.3e, rate %.3e, Lorentz force without the field %.3e", cdim,
    names[kind], err_accel, err_rate, diff_em
  );

  // The explicit temperature source.
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cfl, 0.0);
  gkyl_dg_calc_sr_fluid_vars_temp_source(calc, &s.local, rate, theta_q, fluid, s.prim, cfl, rhs);
  double err_temp = 0.0, err_temp_rate = 0.0;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *ref_d = gkyl_array_cfetch(ref, loc), *rhs_d = gkyl_array_cfetch(rhs, loc);
    const double *rate_d = gkyl_array_cfetch(rate, loc);
    const double *theta_q_d = gkyl_array_cfetch(theta_q, loc);
    double src[5][8], rate_max = 0.0;
    for (int m = 0; m < 5; ++m) {
      to_nodal[cdim - 1](&rhs_d[m * nb], src[m]);
    }
    for (int n = 0; n < nb; ++n) {
      double dens = ref_d[n], theta = ref_d[nb + n], jac = ref_d[5 * nb + n];
      double u[3] = {ref_d[2 * nb + n], ref_d[3 * nb + n], ref_d[4 * nb + n]};
      double q[5], q_q[5];
      gkyl_wv_sr_euler_cons_vars(wv, dens, theta, u, q);
      gkyl_wv_sr_euler_cons_vars(wv, dens, theta_q_d[n], u, q_q);
      double scale = jac * rate_d[n] * fmax(q[4], q_q[4]);
      err_temp = fmax(err_temp, fabs(src[0][n]) / scale);
      for (int m = 1; m < 5; ++m) {
        err_temp = fmax(err_temp, fabs(src[m][n] - jac * rate_d[n] * (q_q[m] - q[m])) / scale);
      }
      rate_max = fmax(rate_max, rate_d[n]);
    }
    const double *cfl_d = gkyl_array_cfetch(cfl, loc);
    err_temp_rate = fmax(err_temp_rate, fabs(cfl_d[0] - rate_max));
  }
  TEST_CHECK(err_temp < 1.0e-12 && err_temp_rate == 0.0);
  TEST_MSG(
    "%dx %s: explicit temperature source %.3e, rate %.3e", cdim, names[kind], err_temp,
    err_temp_rate
  );

  // The backward-Euler step for nu_Q dt from 1e-2 to 1e2.
  const double dts[3] = {1.0e-2, 1.0, 1.0e2};
  for (int idt = 0; idt < 3; ++idt) {
    gkyl_array_copy(fluid_im, fluid);
    gkyl_dg_calc_sr_fluid_vars_temp_source_implicit(
      calc, &s.local, dts[idt], rate, theta_q, fluid_im
    );
    double err_d = 0.0, err_res = 0.0, err_ideal = 0.0;
    bool between = true;
    gkyl_range_iter_init(&iter, &s.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&s.local_ext, iter.idx);
      const double *ref_d = gkyl_array_cfetch(ref, loc);
      const double *f0 = gkyl_array_cfetch(fluid, loc), *f1 = gkyl_array_cfetch(fluid_im, loc);
      const double *rate_d = gkyl_array_cfetch(rate, loc);
      const double *theta_q_d = gkyl_array_cfetch(theta_q, loc);
      for (int k = 0; k < nb; ++k) {
        err_d = fmax(err_d, fabs(f1[k] - f0[k]));
      }
      double q0n[5][8], q1n[5][8];
      for (int m = 0; m < 5; ++m) {
        to_nodal[cdim - 1](&f0[m * nb], q0n[m]);
        to_nodal[cdim - 1](&f1[m * nb], q1n[m]);
      }
      for (int n = 0; n < nb; ++n) {
        double jac = ref_d[5 * nb + n], a = dts[idt] * rate_d[n];
        double q1[5], v1[5], q_q[5];
        for (int m = 0; m < 5; ++m) {
          q1[m] = q1n[m][n] / jac;
        }
        gkyl_wv_sr_euler_prim_vars(wv, q1, v1);
        gkyl_wv_sr_euler_cons_vars(wv, v1[0], theta_q_d[n], &v1[2], q_q);
        for (int m = 0; m < 5; ++m) {
          double res = (1.0 + a) * q1[m] - a * q_q[m] - q0n[m][n] / jac;
          err_res = fmax(err_res, fabs(res) / ((1.0 + a) * q1[4] + a * q_q[4]));
        }
        double theta = ref_d[nb + n], tq = theta_q_d[n];
        double tol = 1.0e-12 * fmax(theta, tq);
        between = between && v1[1] >= fmin(theta, tq) - tol && v1[1] <= fmax(theta, tq) + tol;
        if (is_ideal) {
          double th_ref = (theta + a * tq) / (1.0 + a);
          err_ideal = fmax(err_ideal, fabs(v1[1] - th_ref) / th_ref);
          err_ideal = fmax(err_ideal, fabs(v1[0] - ref_d[n]) / ref_d[n]);
          for (int c = 0; c < 3; ++c) {
            err_ideal = fmax(err_ideal, fabs(v1[2 + c] - ref_d[(2 + c) * nb + n]));
          }
        }
      }
    }
    TEST_CHECK(err_d == 0.0 && err_res < 1.0e-12 && err_ideal < 1.0e-12 && between);
    TEST_MSG(
      "%dx %s, nu_Q dt up to %.1e: D change %.1e, residual %.3e, ideal closed form %.3e, Theta' "
      "between Theta and Theta_Q %d",
      cdim, names[kind], 1.5 * dts[idt], err_d, err_res, err_ideal, between
    );
  }
  TEST_CHECK(jac_max > 1.05 * jac_min);

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_im);
  gkyl_array_release(accel);
  gkyl_array_release(qmem);
  gkyl_array_release(omega_p_sq);
  gkyl_array_release(rate);
  gkyl_array_release(theta_q);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_em);
  gkyl_array_release(cfl);
  gkyl_array_release(cfl_em);
  gkyl_array_release(ref);
  gkyl_dg_calc_sr_fluid_vars_release(calc);
  gkyl_wv_eqn_release(wv);
  sr_solve_release(&s);
}

static void
test_sources(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int kind = 0; kind < 4; ++kind) {
      test_sources_case(cdim, kind);
    }
  }
}

TEST_LIST = {
  {"minkowski", test_minkowski},
  {"uniform", test_uniform},
  {"mass_flux", test_mass_flux},
  {"sources", test_sources},
  {NULL, NULL}
};
