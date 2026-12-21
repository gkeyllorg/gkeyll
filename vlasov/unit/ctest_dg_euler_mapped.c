// Tests of the DG Euler equation object (Euler and isothermal Euler) with the records of a uniform
// grid and of grids mapped by mapc2p: the records of a gkyl_dg_geom with p + 1 nodes per direction,
// the face fluxes through gkyl_dg_conf_flux_surf and the volume and surface terms through
// gkyl_hyper_dg, at p = 1 in 1x, 2x and 3x. The evolved state is J [rho, S_i, E], with J the
// Jacobian of the map.
//   terms         : on a uniform grid and on a periodic wavy map, for a state with a different
//                   value in every coefficient, the right side is the one the test computes from
//                   the basis functions: at every Gauss-Legendre node of a cell the physical flux
//                   of the state there along each direction, and at every node of a face the flux
//                   of the Riemann solver between the states of its two cells in the frame of the
//                   node, to round-off, with every Riemann solver.
//   uniform       : on a periodic wavy map the right side of a uniform state (the projection of
//                   the state times J) vanishes to round-off, with every Riemann solver.
//   affine        : on the affine map x = b + R diag(s) xi, with a different stretch s_d in every
//                   direction and a rotation R, the right side and the CFL rate of a state with a
//                   different value in every coefficient are those of the solve without the map
//                   on the grid of spacing s_d dx_d, with the momentum in the rotated axes:
//                   d(J Q)/dt = J [rho', R S', E']. Direction 0 is periodic, or has copy,
//                   reflecting or absorbing edges on the mapped grid, whose counterparts without
//                   the map are the interface fluxes with the expansion of the boundary cell
//                   copied into the ghost cell (copy), with the ghost cell of the reflecting wall
//                   (GKYL_BC_EULER_REFLECT of gkyl_bc_basic), and the absorbing wall flux. The
//                   ghost cells of the mapped grid hold NaN on these edges, and the mass flux
//                   through a reflecting wall vanishes to round-off.
//   copy_edge     : on a wavy map, for a state with a different value in every coefficient, the
//                   right side with copy edges is that of the interface fluxes with ghost cells
//                   whose state at the nodes of the edge is the state of the boundary cell at the
//                   same nodes of its opposite face, to round-off, with every Riemann solver. The
//                   ghost cells of the copy edges hold NaN.
//   chart         : the kernels read the inverse metric and the frames of the records. With the
//                   records of a wavy map rewritten in the chart y = A x of a constant matrix A
//                   (metric A^-T A^-1, frames A n, J e^a and lenr times det A, reciprocals of J
//                   over det A) and the momentum with the index down in that chart, A^-T S, the
//                   right side is that of the Cartesian chart with the momentum rows times A^-T.
//   wedge         : a sector of an annulus (a cylinder shell in 3x) whose map repeats up to a
//                   rotation over the angle of the sector, with the periodic image in the ghost
//                   cells of the angle and its momentum rotated there (gkyl_dg_bc_wedge, with the
//                   rotation that takes the frames of the faces of the lower edge to those of the
//                   upper edge, the same at every node), against the full annulus of four such
//                   sectors with periodic ghost cells and the state of each sector rotated: the
//                   right sides and the CFL rates of the cells of the sector are equal.
//   flat_chart_*  : the solve in the cylindrical (r, z, phi) and spherical (r, theta, phi) charts
//                   of flat space (gkyl_chart), with the records of the chart whose terms of
//                   the map carry sqrt(gamma), the momentum source of the chart and axis edges.
//                   rest: a gas at rest with a uniform pressure has a right side that vanishes
//                   to round-off, on affine and curved maps, with an axis, the origin and poles.
//                   press_fac: the pressure factor of the records is J d_i sqrt(gamma), to
//                   round-off in the cylindrical chart and at second order in the spherical one.
//                   conserve: a flow between walls, an axis and poles conserves mass, energy and
//                   the angular momentum about the axis to round-off. rotation: the rotating
//                   equilibrium of the cylindrical chart is steady up to the truncation error.
//                   positivity: the positivity limiter of a chart leaves a gas at rest alone,
//                   although its state has a negative density at the vertices on the origin of the
//                   spherical chart.
//                   vars: for a state with a uniform density and pressure and a velocity with
//                   the same orthonormal components everywhere, the flow velocity is u^i = v_i /
//                   h_i and the pressure J sqrt(gamma) p at the nodes, the physical state is that
//                   of the nodes, and the slope limiter of a chart leaves the state alone and
//                   removes slopes of every size added to it, keeping the cell averages.
//                   copy_edge: for a smooth flow, the right side with copy edges of the radius is
//                   that of the interface fluxes with ghost cells whose state at the nodes of the
//                   edge is the state of the boundary cell at the same nodes of its opposite face,
//                   its momentum with the same components in the frame of the coordinate
//                   directions at each node, to round-off. The ghost cells of the copy edges hold
//                   NaN.
//   positive_nodes: a state whose vertex values are admissible, with eight decades between the
//                   vertices of a cell, gives finite right sides and positive finite CFL rates on
//                   a wavy map (the node values are convex combinations of the vertex values
//                   times positive reciprocals of J).
//   uniform_dev   : the uniform test on the device.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_chart.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_euler_frame.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_iso_euler_frame.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

static void
wavy1_map(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] + 0.05 * sin(2 * M_PI * xc[0]);
}

static void
wavy2_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], a = 0.05;
  xp[0] = u + a * sin(2 * M_PI * u) * sin(2 * M_PI * v);
  xp[1] = v - a * sin(2 * M_PI * u) * sin(4 * M_PI * v);
}

static void
wavy3_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], w = xc[2], a = 0.03;
  double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = sin(2 * M_PI * w);
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(4 * M_PI * v) * sw;
  xp[2] = w + a * su * sv * sin(4 * M_PI * w);
}

static evalf_t
wavy_map(int cdim)
{
  return cdim == 1 ? wavy1_map : (cdim == 2 ? wavy2_map : wavy3_map);
}

// The affine map x = shift + rot diag(stretch) xi of the first cdim coordinates.
struct affine_map_ctx {
  int cdim;
  double rot[3][3], stretch[3], shift[3];
};

static void
affine_map(double t, const double *xc, double *xp, void *ctx)
{
  const struct affine_map_ctx *am = ctx;
  for (int i = 0; i < am->cdim; ++i) {
    xp[i] = am->shift[i];
    for (int j = 0; j < am->cdim; ++j) {
      xp[i] += am->rot[i][j] * am->stretch[j] * xc[j];
    }
  }
}

// Rotation of the first cdim coordinates: none in 1x, about z in 2x, about three axes in 3x.
static void
affine_map_ctx_init(struct affine_map_ctx *am, int cdim)
{
  am->cdim = cdim;
  double stretch[3] = {0.7, 1.6, 1.25}, shift[3] = {0.3, -0.2, 0.15};
  for (int i = 0; i < 3; ++i) {
    am->stretch[i] = stretch[i];
    am->shift[i] = shift[i];
    for (int j = 0; j < 3; ++j) {
      am->rot[i][j] = i == j ? 1.0 : 0.0;
    }
  }
  double cz = cos(0.35), sz = sin(0.35), cy = cos(-0.5), sy = sin(-0.5), cx = cos(0.2),
         sx = sin(0.2);
  double rot_z[3][3] = {{cz, -sz, 0.0}, {sz, cz, 0.0}, {0.0, 0.0, 1.0}};
  double rot_y[3][3] = {{cy, 0.0, sy}, {0.0, 1.0, 0.0}, {-sy, 0.0, cy}};
  double rot_x[3][3] = {{1.0, 0.0, 0.0}, {0.0, cx, -sx}, {0.0, sx, cx}};
  if (cdim == 2) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        am->rot[i][j] = rot_z[i][j];
      }
    }
  }
  if (cdim == 3) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        am->rot[i][j] = 0.0;
        for (int k = 0; k < 3; ++k) {
          for (int l = 0; l < 3; ++l) {
            am->rot[i][j] += rot_z[i][k] * rot_y[k][l] * rot_x[l][j];
          }
        }
      }
    }
  }
}

// A pseudo-random number in [0, 1).
static double
rand_unit(unsigned long long *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*state >> 11) / 9007199254740992.0;
}

// The Euler or isothermal Euler solve of a p = 1 grid: the records of its geometry with p + 1 nodes
// per direction (that of the map mapc2p, or the identity without it), the face fluxes, the equation
// object and the solver of the volume and surface terms.
struct fluid_solve {
  int cdim, num_eq, num_basis;
  bool is_mapped;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dg_geom; // geometry of the map (0 without it)
  struct gkyl_dg_metric_records *records;
  struct gkyl_array *conf_flux_surf, *rate_surf, *cflrate;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// The geometry of a solve on a grid of the given cells: the grid, the ranges, with a map its
// geometry, and the records.
static void
fluid_solve_geom_init_cells(
  struct fluid_solve *s, int cdim, const double *lower, const double *upper, const int *cells,
  evalf_t map, void *map_ctx
)
{
  s->cdim = cdim;
  s->is_mapped = map != 0;
  gkyl_cart_modal_serendip(&s->basis, cdim, 1);
  s->num_basis = s->basis.num_basis;
  int ghost[] = {1, 1, 1};
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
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
  });
}

// The same on a grid of 6 x 5 x 4 cells.
static void
fluid_solve_geom_init(
  struct fluid_solve *s, int cdim, const double *lower, const double *upper, evalf_t map,
  void *map_ctx
)
{
  int cells[] = {6, 5, 4};
  fluid_solve_geom_init_cells(s, cdim, lower, upper, cells, map, map_ctx);
}

// The solver of a geometry, for the system of the wave equation object and the flux boundary
// conditions bc (0: none), with the records of the geometry or with those given.
static void
fluid_solve_eqn_init(
  struct fluid_solve *s, const struct gkyl_wv_eqn *wv_eqn, const enum gkyl_dg_fluid_flux_bc *bc,
  const struct gkyl_dg_metric_records *records, bool use_gpu
)
{
  int cdim = s->cdim;
  s->num_eq = wv_eqn->num_equations;
  long ncells = s->local_ext.volume;
  int num_flux = gkyl_dg_conf_flux_surf_num_comp(&s->basis, s->num_eq);
  s->conf_flux_surf = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, num_flux, ncells) :
                                gkyl_array_new(GKYL_DOUBLE, num_flux, ncells);
  s->rate_surf = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, cdim, ncells) :
                           gkyl_array_new(GKYL_DOUBLE, cdim, ncells);
  s->cflrate = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, ncells) :
                         gkyl_array_new(GKYL_DOUBLE, 1, ncells);
  struct gkyl_dg_euler_inp eqn_inp = {
    .cbasis = &s->basis,
    .conf_range = &s->local,
    .wv_eqn = wv_eqn,
    .records = records,
    .conf_flux_surf = s->conf_flux_surf,
    .use_gpu = use_gpu,
  };
  for (int e = 0; e < 2 * cdim; ++e) {
    eqn_inp.bc[e] = bc ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  s->eqn = gkyl_dg_euler_inew(&eqn_inp);
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, use_gpu);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, use_gpu);
}

// The right side of the state fluid (its ghost cells set) and the CFL rates of the cells: the face
// fluxes, and the volume and surface terms.
static void
fluid_solve_rhs(struct fluid_solve *s, const struct gkyl_array *fluid, struct gkyl_array *rhs)
{
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->local, fluid, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->local, fluid, s->cflrate, rhs);
}

static void
fluid_solve_eqn_release(struct fluid_solve *s)
{
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  gkyl_dg_eqn_release(s->eqn);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_array_release(s->rate_surf);
  gkyl_array_release(s->cflrate);
}

static void
fluid_solve_geom_release(struct fluid_solve *s)
{
  gkyl_dg_metric_records_release(s->records);
  if (s->is_mapped) {
    gkyl_dg_geom_release(s->dg_geom);
  }
}

// Wave equation object of a system: Euler with the adiabatic index 1.4 (rp one of the Riemann
// solvers of gkyl_wv_euler.h), or isothermal Euler with the thermal speed 0.8 (rp one of those of
// gkyl_wv_iso_euler.h).
static struct gkyl_wv_eqn *
fluid_wv_eqn_new(bool is_iso, int rp)
{
  if (is_iso) {
    return gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
      .vt = 0.8,
      .rp_type = (enum gkyl_wv_iso_euler_rp)rp,
    });
  }
  return gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = 1.4,
    .rp_type = (enum gkyl_wv_euler_rp)rp,
  });
}

// The uniform state of the num_eq components of ctx.
struct uniform_state_ctx {
  int num_eq;
  double q[5];
};

static void
uniform_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct uniform_state_ctx *us = ctx;
  for (int i = 0; i < us->num_eq; ++i) {
    fout[i] = us->q[i];
  }
}

// A physical state with a different value in every coefficient of every cell of the range:
// density near 1, flow below 0.4 in each component and, for Euler, pressure near 1.
static void
random_state(const struct fluid_solve *s, bool is_iso, double gas_gamma, struct gkyl_array *fluid)
{
  int nb = s->num_basis, num_eq = is_iso ? 4 : 5;
  double c0 = pow(sqrt(2.0), s->cdim);
  unsigned long long seed = 20261212ULL + s->cdim;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local, iter.idx));
    double rho = 1.0 + 0.4 * rand_unit(&seed), pr = 0.8 + 0.4 * rand_unit(&seed), mean[5];
    mean[0] = rho;
    double kin = 0.0;
    for (int i = 0; i < 3; ++i) {
      double vel = 0.8 * (rand_unit(&seed) - 0.5);
      mean[1 + i] = rho * vel;
      kin += 0.5 * rho * vel * vel;
    }
    mean[4] = pr / (gas_gamma - 1.0) + kin;
    for (int c = 0; c < num_eq; ++c) {
      f[c * nb] = c0 * mean[c];
      for (int k = 1; k < nb; ++k) {
        f[c * nb + k] = 0.02 * c0 * (rand_unit(&seed) - 0.5);
      }
    }
  }
}

// Kinds of the ghost cells of the two edges of a direction.
enum ghost_kind {
  GHOST_PERIODIC, // the periodic image
  GHOST_COPY, // the expansion of the boundary cell
  GHOST_REFLECT, // the mirror image with the momentum of the direction odd (GKYL_BC_EULER_REFLECT)
  GHOST_NAN // not a number: the cell must not be read
};

// Fill the ghost cells of an array, direction by direction (the corners too).
static void
fill_ghost(const struct fluid_solve *s, const enum ghost_kind *kind, struct gkyl_array *fluid)
{
  int cdim = s->cdim, nb = s->num_basis, num_eq = s->num_eq;
  for (int d = 0; d < cdim; ++d) {
    int lo = s->local.lower[d], up = s->local.upper[d];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &s->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      bool is_ghost = iter.idx[d] < lo || iter.idx[d] > up;
      if (!is_ghost) {
        continue;
      }
      int src_idx[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, src_idx);
      if (kind[d] == GHOST_PERIODIC) {
        src_idx[d] = iter.idx[d] < lo ? up : lo;
      } else {
        src_idx[d] = iter.idx[d] < lo ? lo : up;
      }
      double *out = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
      const double *in = gkyl_array_cfetch(fluid, gkyl_range_idx(&s->local_ext, src_idx));
      for (int c = 0; c < num_eq; ++c) {
        if (kind[d] == GHOST_PERIODIC || kind[d] == GHOST_COPY) {
          for (int k = 0; k < nb; ++k) {
            out[c * nb + k] = in[c * nb + k];
          }
        } else if (kind[d] == GHOST_NAN) {
          for (int k = 0; k < nb; ++k) {
            out[c * nb + k] = NAN;
          }
        } else if (c == d + 1) {
          s->basis.flip_even_sign(d, &in[c * nb], &out[c * nb]);
        } else {
          s->basis.flip_odd_sign(d, &in[c * nb], &out[c * nb]);
        }
      }
    }
  }
}

// Fill the ghost cells of the edges of direction 0 marked in edges (lower, upper) with the exterior
// state of a copy edge: at each surface node of the edge, the trace of the ghost cell over its trace
// of the projection of J (that of the records rec) is the state of the boundary cell at the same
// node of its face opposite to the edge (the trace there over the trace there of the projection of
// J). With carry, the momentum (components 1 to 3, index down) takes at the edge the components in
// the frame of the coordinate directions that it has in that frame at the opposite face
// (gkyl_gr_metric_point_coord_frame of the frames of the records at the two faces). The state of a
// ghost cell does not depend on the coordinate of direction 0.
static void
copy_edge_ghost_records(
  const struct fluid_solve *s, const struct gkyl_dg_metric_records *rec, bool carry,
  const bool *edges, struct gkyl_array *fluid
)
{
  int cdim = s->cdim, nb = s->num_basis, nsn = rec->num_surf_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    for (int side = 0; side < 2; ++side) {
      if (!edges[side] || iter.idx[0] != (side == 0 ? s->local.lower[0] : s->local.upper[0])) {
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
      long loc_edge = gkyl_range_idx(&s->local_ext, idx_edge);
      long loc_opp = gkyl_range_idx(&s->local_ext, idx_opp);
      const struct gkyl_dg_map_face *map_edge =
        gkyl_dg_metric_records_face_map(rec->face_map, rec->map_stride, nsn, 0, loc_edge);
      const struct gkyl_dg_map_face *map_opp =
        gkyl_dg_metric_records_face_map(rec->face_map, rec->map_stride, nsn, 0, loc_opp);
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
        if (carry) {
          // The momentum m at the edge with m . c_a = m_opp . c'_a: m = sum_a (m_opp . c'_a) e^a,
          // with c_a, c'_a the legs of the frames of the coordinate directions at the edge and at
          // the opposite face, and e^a the reciprocals of c_a.
          const struct gkyl_gr_face_frame *frame_edge =
            gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsn, 0, loc_edge);
          const struct gkyl_gr_face_frame *frame_opp =
            gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsn, 0, loc_opp);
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

// The same on both edges with the records of the solve and the momentum copied.
static void
copy_edge_ghost(const struct fluid_solve *s, struct gkyl_array *fluid)
{
  copy_edge_ghost_records(s, s->records, false, (const bool[]){true, true}, fluid);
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

// A uniform state on the wavy map: the face fluxes and the volume term cancel in every cell.
static void
test_uniform_case(int cdim, bool is_iso, int rp, bool use_gpu)
{
  struct fluid_solve s;
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  fluid_solve_geom_init(&s, cdim, lower, upper, wavy_map(cdim), 0);
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  struct gkyl_dg_metric_records *records = s.records;
  if (use_gpu) {
    records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &s.grid,
      .conf_basis = &s.basis,
      .range = &s.local_ext,
      .dg_geom = s.dg_geom,
      .use_gpu = true,
    });
  }
  fluid_solve_eqn_init(&s, wv_eqn, 0, records, use_gpu);
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, s.local_ext.volume);

  // The ghost cells take the projection too: the map repeats over the period.
  double rho = 1.3, vel[3] = {0.4, -0.3, 0.2}, pr = 0.9, gas_gamma = 1.4;
  double q0[5] = {
    rho, rho * vel[0], rho * vel[1], rho * vel[2],
    pr / (gas_gamma - 1.0) + 0.5 * rho * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2])
  };
  struct uniform_state_ctx us = {.num_eq = s.num_eq, .q = {q0[0], q0[1], q0[2], q0[3], q0[4]}};
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, uniform_state, &us, s.num_eq, fluid);
  if (use_gpu) {
    struct gkyl_array *fluid_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
    struct gkyl_array *rhs_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
    gkyl_array_copy(fluid_dev, fluid);
    fluid_solve_rhs(&s, fluid_dev, rhs_dev);
    gkyl_array_copy(rhs, rhs_dev);
    gkyl_array_release(fluid_dev);
    gkyl_array_release(rhs_dev);
  } else {
    fluid_solve_rhs(&s, fluid, rhs);
  }
  gkyl_array_copy(cflrate, s.cflrate);

  // Each term of the right side is of the size of the largest flux over the cell length.
  double dx_min = s.grid.dx[0];
  for (int d = 1; d < cdim; ++d) {
    dx_min = fmin(dx_min, s.grid.dx[d]);
  }
  double speed = sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]) + sqrt(gas_gamma);
  double scale = speed * (q0[4] + pr) / dx_min;
  double max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest |rhs| %.3e, scale %.3e", cdim, is_iso ? "iso" : "euler", rp, max_rhs,
    scale
  );
  // The CFL rate of every cell is positive and of the size of the speed over the cell length.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *rate = gkyl_array_cfetch(cflrate, gkyl_range_idx(&s.local, iter.idx));
    TEST_CHECK(rate[0] > 0.3 * speed / dx_min && rate[0] < 30.0 * cdim * speed / dx_min);
  }

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  fluid_solve_eqn_release(&s);
  if (use_gpu) {
    gkyl_dg_metric_records_release(records);
  }
  gkyl_wv_eqn_release(wv_eqn);
  fluid_solve_geom_release(&s);
}

static void
test_uniform(void)
{
  int euler_rp[4] = {WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL};
  int iso_rp[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int r = 0; r < 4; ++r) {
      test_uniform_case(cdim, false, euler_rp[r], false);
    }
    for (int r = 0; r < 2; ++r) {
      test_uniform_case(cdim, true, iso_rp[r], false);
    }
  }
}

// Physical flux along the component i of the Cartesian chart of a state q: param is the adiabatic
// index or the thermal speed.
static void
cart_flux(bool is_iso, double param, int i, const double *q, double *flux)
{
  double u_i = q[1 + i] / q[0];
  double kin = 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0];
  double pr = is_iso ? param * param * q[0] : (param - 1.0) * (q[4] - kin);
  flux[0] = q[1 + i];
  for (int j = 0; j < 3; ++j) {
    flux[1 + j] = q[1 + j] * u_i + (i == j ? pr : 0.0);
  }
  if (!is_iso) {
    flux[4] = (q[4] + pr) * u_i;
  }
}

// The state of a cell at the reference coordinates eta: the expansion times rjac.
static void
node_state(
  const struct fluid_solve *s, const double *fluid, const double *eta, double rjac, double *q
)
{
  for (int c = 0; c < s->num_eq; ++c) {
    q[c] = rjac * s->basis.eval_expand(eta, &fluid[c * s->num_basis]);
  }
}

// The right side of one cell from the basis functions, the records of the geometry and the states
// of the cell and of its neighbors, in the Cartesian chart. The nodes are the points
// -+1/sqrt(3) of each direction, the first direction slowest, with weights of 1.
static void
reference_rhs(
  const struct fluid_solve *s, bool is_iso, int rp, double param, const int *idx,
  const struct gkyl_array *fluid, double *rhs
)
{
  int cdim = s->cdim, nb = s->num_basis, num_eq = s->num_eq;
  const struct gkyl_dg_metric_records *rec = s->records;
  const double xi = 1.0 / sqrt(3.0);
  long loc = gkyl_range_idx(&s->local_ext, idx);
  for (int k = 0; k < num_eq * nb; ++k) {
    rhs[k] = 0.0;
  }

  // Volume term: the gradient of each basis function along direction a (2/dx_a times that in the
  // reference coordinate) times sum_i J e^a_i F^i.
  const struct gkyl_dg_map_vol *vol_map = gkyl_array_cfetch(rec->vol_map, rec->map_stride * loc);
  for (int n = 0; n < rec->num_vol_nodes; ++n) {
    double eta[3] = {0.0}, q[5], flux[3][5];
    for (int d = 0, m = n; d < cdim; ++d, m /= 2) {
      eta[cdim - 1 - d] = m % 2 == 0 ? -xi : xi;
    }
    node_state(s, gkyl_array_cfetch(fluid, loc), eta, vol_map[n].rjac, q);
    for (int i = 0; i < 3; ++i) {
      cart_flux(is_iso, param, i, q, flux[i]);
    }
    for (int k = 0; k < nb; ++k) {
      double unit[8] = {0.0};
      unit[k] = 1.0;
      for (int a = 0; a < cdim; ++a) {
        double grad = 2.0 / s->grid.dx[a] * s->basis.eval_grad_expand(a, eta, unit);
        for (int c = 0; c < num_eq; ++c) {
          for (int i = 0; i < 3; ++i) {
            rhs[c * nb + k] += grad * vol_map[n].jac_dual[a][i] * flux[i][c];
          }
        }
      }
    }
  }

  // Surface terms: the flux of the Riemann solver at the nodes of the two faces of each direction.
  for (int dir = 0; dir < cdim; ++dir) {
    for (int side = -1; side <= 1; side += 2) {
      int idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, idx, idx_l);
      gkyl_copy_int_arr(cdim, idx, idx_r);
      idx_l[dir] -= side < 0 ? 1 : 0;
      idx_r[dir] += side < 0 ? 0 : 1;
      long loc_l = gkyl_range_idx(&s->local_ext, idx_l);
      long loc_r = gkyl_range_idx(&s->local_ext, idx_r);
      const struct gkyl_gr_face_frame *frame =
        gkyl_dg_metric_records_face_frames(rec->face, rec->stride, rec->num_surf_nodes, dir, loc_r);
      const struct gkyl_dg_map_face *map = gkyl_dg_metric_records_face_map(
        rec->face_map, rec->map_stride, rec->num_surf_nodes, dir, loc_r
      );
      for (int n = 0; n < rec->num_surf_nodes; ++n) {
        double eta[3] = {0.0}, q[2][5], q_frame[2][5], flux_frame[5], flux[5];
        for (int d = cdim - 1, m = n; d >= 0; --d) {
          if (d != dir) {
            eta[d] = m % 2 == 0 ? -xi : xi;
            m /= 2;
          }
        }
        const double *vecs[3] = {frame[n].norm, frame[n].tau1, frame[n].tau2};
        for (int lr = 0; lr < 2; ++lr) {
          eta[dir] = lr == 0 ? 1.0 : -1.0;
          node_state(
            s, gkyl_array_cfetch(fluid, lr == 0 ? loc_l : loc_r), eta, map[n].rjac[lr], q[lr]
          );
          q_frame[lr][0] = q[lr][0];
          q_frame[lr][4] = is_iso ? 0.0 : q[lr][4];
          for (int v = 0; v < 3; ++v) {
            q_frame[lr][1 + v] =
              vecs[v][0] * q[lr][1] + vecs[v][1] * q[lr][2] + vecs[v][2] * q[lr][3];
          }
        }
        if (is_iso) {
          gkyl_iso_euler_frame_numerical_flux(
            gkyl_iso_euler_frame_waves_func((enum gkyl_wv_iso_euler_rp)rp),
            gkyl_iso_euler_frame_num_waves((enum gkyl_wv_iso_euler_rp)rp), param, frame[n].lenr,
            q_frame[0], q_frame[1], flux_frame
          );
        } else {
          gkyl_euler_frame_numerical_flux(
            gkyl_euler_frame_waves_func((enum gkyl_wv_euler_rp)rp),
            gkyl_euler_frame_num_waves((enum gkyl_wv_euler_rp)rp), param, frame[n].lenr, q_frame[0],
            q_frame[1], flux_frame
          );
        }
        flux[0] = flux_frame[0];
        flux[4] = is_iso ? 0.0 : flux_frame[4];
        for (int i = 0; i < 3; ++i) {
          flux[1 + i] =
            vecs[0][i] * flux_frame[1] + vecs[1][i] * flux_frame[2] + vecs[2][i] * flux_frame[3];
        }
        double phi[8];
        eta[dir] = side;
        s->basis.eval(eta, phi);
        for (int c = 0; c < num_eq; ++c) {
          for (int k = 0; k < nb; ++k) {
            rhs[c * nb + k] -= side * 2.0 / s->grid.dx[dir] * phi[k] * flux[c];
          }
        }
      }
    }
  }
}

// The right side of the solve on a uniform grid or on the wavy map against reference_rhs.
static void
test_terms_case(int cdim, bool is_mapped, bool is_iso, int rp)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.3, 0.7};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  struct fluid_solve s;
  fluid_solve_geom_init(&s, cdim, lower, upper, is_mapped ? wavy_map(cdim) : 0, 0);
  fluid_solve_eqn_init(&s, wv_eqn, 0, s.records, false);
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  gkyl_array_clear(fluid, 0.0);
  random_state(&s, is_iso, 1.4, fluid);
  enum ghost_kind ghost[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  fill_ghost(&s, ghost, fluid);
  fluid_solve_rhs(&s, fluid, rhs);

  double scale = max_abs(rhs, &s.local), max_err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&s.local, iter.idx));
    double expected[40];
    reference_rhs(&s, is_iso, rp, is_iso ? 0.8 : 1.4, iter.idx, fluid, expected);
    for (int k = 0; k < ncomp; ++k) {
      max_err = fmax(max_err, fabs(r[k] - expected[k]));
    }
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s %s rp %d: largest difference %.3e of %.3e", cdim, is_mapped ? "wavy" : "uniform",
    is_iso ? "iso" : "euler", rp, max_err, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  fluid_solve_eqn_release(&s);
  fluid_solve_geom_release(&s);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_terms(void)
{
  int euler_rp[4] = {WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL};
  int iso_rp[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int m = 0; m < 2; ++m) {
      for (int r = 0; r < 4; ++r) {
        test_terms_case(cdim, m == 1, false, euler_rp[r]);
      }
      for (int r = 0; r < 2; ++r) {
        test_terms_case(cdim, m == 1, true, iso_rp[r]);
      }
    }
  }
}

// Copy edges of direction 0 (the other directions periodic) on the wavy map, against the interface
// fluxes with the ghost cells of copy_edge_ghost.
static void
test_copy_edge_case(int cdim, bool is_iso, int rp)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_COPY;
  struct fluid_solve s, ref;
  fluid_solve_geom_init(&s, cdim, lower, upper, wavy_map(cdim), 0);
  fluid_solve_eqn_init(&s, wv_eqn, bc, s.records, false);
  fluid_solve_geom_init(&ref, cdim, lower, upper, wavy_map(cdim), 0);
  fluid_solve_eqn_init(&ref, wv_eqn, 0, ref.records, false);
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs_ref = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);

  gkyl_array_clear(fluid, 0.0);
  random_state(&s, is_iso, 1.4, fluid);
  enum ghost_kind ghost[3] = {GHOST_NAN, GHOST_PERIODIC, GHOST_PERIODIC};
  fill_ghost(&s, ghost, fluid);
  fluid_solve_rhs(&s, fluid, rhs);
  copy_edge_ghost(&ref, fluid);
  fluid_solve_rhs(&ref, fluid, rhs_ref);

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
    "%dx %s rp %d: largest difference %.3e of %.3e", cdim, is_iso ? "iso" : "euler", rp, max_err,
    scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_ref);
  fluid_solve_eqn_release(&s);
  fluid_solve_geom_release(&s);
  fluid_solve_eqn_release(&ref);
  fluid_solve_geom_release(&ref);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_copy_edge(void)
{
  int euler_rp[4] = {WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL};
  int iso_rp[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int r = 0; r < 4; ++r) {
      test_copy_edge_case(cdim, false, euler_rp[r]);
    }
    for (int r = 0; r < 2; ++r) {
      test_copy_edge_case(cdim, true, iso_rp[r]);
    }
  }
}

// The solve on the affine map against the solve without the map on the stretched grid, with the
// edges of direction 0 periodic (GKYL_DG_FLUID_FLUX_BC_NONE) or of the flux boundary condition
// edge_bc on the mapped grid.
static void
test_affine_case(int cdim, bool is_iso, int rp, enum gkyl_dg_fluid_flux_bc edge_bc)
{
  struct affine_map_ctx am;
  affine_map_ctx_init(&am, cdim);
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0}, lower_ref[3], upper_ref[3];
  double jac = 1.0;
  for (int d = 0; d < 3; ++d) {
    lower_ref[d] = am.stretch[d] * lower[d];
    upper_ref[d] = am.stretch[d] * upper[d];
  }
  for (int d = 0; d < cdim; ++d) {
    jac *= am.stretch[d];
  }
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  double gas_gamma = 1.4;

  // Flux boundary conditions and ghost cells of the two solves.
  enum gkyl_dg_fluid_flux_bc bc_map[2 * GKYL_MAX_CDIM] = {0}, bc_ref[2 * GKYL_MAX_CDIM] = {0};
  enum ghost_kind ghost_map[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  enum ghost_kind ghost_ref[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  if (edge_bc != GKYL_DG_FLUID_FLUX_BC_NONE) {
    bc_map[0] = bc_map[cdim] = edge_bc;
    ghost_map[0] = GHOST_NAN;
    if (edge_bc == GKYL_DG_FLUID_FLUX_BC_ABSORB) {
      bc_ref[0] = bc_ref[cdim] = GKYL_DG_FLUID_FLUX_BC_ABSORB;
      ghost_ref[0] = GHOST_NAN;
    } else {
      ghost_ref[0] = edge_bc == GKYL_DG_FLUID_FLUX_BC_COPY ? GHOST_COPY : GHOST_REFLECT;
    }
  }

  struct fluid_solve ref, map;
  fluid_solve_geom_init(&ref, cdim, lower_ref, upper_ref, 0, 0);
  fluid_solve_eqn_init(&ref, wv_eqn, bc_ref, ref.records, false);
  fluid_solve_geom_init(&map, cdim, lower, upper, affine_map, &am);
  fluid_solve_eqn_init(&map, wv_eqn, bc_map, map.records, false);
  int nb = ref.num_basis, num_eq = ref.num_eq, ncomp = num_eq * nb;
  long ncells = ref.local_ext.volume;
  struct gkyl_array *fluid_ref = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *fluid_map = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_ref = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_map = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);

  // The state of the mapped grid: J times the state, with the momentum rotated.
  gkyl_array_clear(fluid_ref, 0.0);
  random_state(&ref, is_iso, gas_gamma, fluid_ref);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ref.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ref.local, iter.idx);
    const double *f_ref = gkyl_array_cfetch(fluid_ref, loc);
    double *f_map = gkyl_array_fetch(fluid_map, loc);
    for (int k = 0; k < nb; ++k) {
      f_map[k] = jac * f_ref[k];
      for (int i = 0; i < 3; ++i) {
        f_map[(1 + i) * nb + k] = 0.0;
        for (int j = 0; j < 3; ++j) {
          f_map[(1 + i) * nb + k] += jac * am.rot[i][j] * f_ref[(1 + j) * nb + k];
        }
      }
      if (!is_iso) {
        f_map[4 * nb + k] = jac * f_ref[4 * nb + k];
      }
    }
  }
  fill_ghost(&ref, ghost_ref, fluid_ref);
  fill_ghost(&map, ghost_map, fluid_map);

  fluid_solve_rhs(&ref, fluid_ref, rhs_ref);
  fluid_solve_rhs(&map, fluid_map, rhs_map);

  double scale = max_abs(rhs_map, &map.local), max_err = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &ref.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ref.local, iter.idx);
    const double *r_ref = gkyl_array_cfetch(rhs_ref, loc);
    const double *r_map = gkyl_array_cfetch(rhs_map, loc);
    for (int k = 0; k < nb; ++k) {
      max_err = fmax(max_err, fabs(r_map[k] - jac * r_ref[k]));
      for (int i = 0; i < 3; ++i) {
        double expected = 0.0;
        for (int j = 0; j < 3; ++j) {
          expected += jac * am.rot[i][j] * r_ref[(1 + j) * nb + k];
        }
        max_err = fmax(max_err, fabs(r_map[(1 + i) * nb + k] - expected));
      }
      if (!is_iso) {
        max_err = fmax(max_err, fabs(r_map[4 * nb + k] - jac * r_ref[4 * nb + k]));
      }
    }
    const double *rate_ref = gkyl_array_cfetch(ref.cflrate, loc);
    const double *rate_map = gkyl_array_cfetch(map.cflrate, loc);
    max_rate_err = fmax(max_rate_err, fabs(rate_map[0] / rate_ref[0] - 1.0));
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-11 * scale);
  TEST_MSG(
    "%dx %s rp %d bc %d: largest difference %.3e of %.3e", cdim, is_iso ? "iso" : "euler", rp,
    edge_bc, max_err, scale
  );
  TEST_CHECK(max_rate_err < 1.0e-11);
  TEST_MSG(
    "%dx %s rp %d bc %d: largest relative difference of the CFL rate %.3e", cdim,
    is_iso ? "iso" : "euler", rp, edge_bc, max_rate_err
  );

  // No mass crosses a reflecting wall: the mass flux stored on the wall faces (those of the
  // lowest cells and of the upper ghost layer of direction 0), against the largest stored flux.
  if (edge_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
    int num_surf = gkyl_dg_conf_flux_surf_num_surf_basis(&map.basis);
    double flux_scale = max_abs(map.conf_flux_surf, &map.local), max_mass = 0.0;
    gkyl_range_iter_init(&iter, &map.local);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[0] != map.local.lower[0]) {
        continue;
      }
      for (int e = 0; e < 2; ++e) {
        int idx_face[GKYL_MAX_DIM];
        gkyl_copy_int_arr(cdim, iter.idx, idx_face);
        idx_face[0] = e == 0 ? map.local.lower[0] : map.local.upper[0] + 1;
        const double *flux =
          gkyl_array_cfetch(map.conf_flux_surf, gkyl_range_idx(&map.local_ext, idx_face));
        for (int k = 0; k < num_surf; ++k) {
          max_mass = fmax(max_mass, fabs(flux[k]));
        }
      }
    }
    TEST_CHECK(max_mass < 1.0e-13 * flux_scale);
    TEST_MSG("%dx rp %d: wall mass flux %.3e of %.3e", cdim, rp, max_mass, flux_scale);
  }

  gkyl_array_release(fluid_ref);
  gkyl_array_release(fluid_map);
  gkyl_array_release(rhs_ref);
  gkyl_array_release(rhs_map);
  fluid_solve_eqn_release(&ref);
  fluid_solve_geom_release(&ref);
  fluid_solve_eqn_release(&map);
  fluid_solve_geom_release(&map);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_affine(void)
{
  enum gkyl_dg_fluid_flux_bc bcs[4] = {
    GKYL_DG_FLUID_FLUX_BC_NONE, GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_REFLECT,
    GKYL_DG_FLUID_FLUX_BC_ABSORB
  };
  int euler_rp[4] = {WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL};
  int iso_rp[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int b = 0; b < 4; ++b) {
      for (int r = 0; r < 4; ++r) {
        test_affine_case(cdim, false, euler_rp[r], bcs[b]);
      }
      for (int r = 0; r < 2; ++r) {
        test_affine_case(cdim, true, iso_rp[r], bcs[b]);
      }
    }
  }
}

// Rewrite the records of a mapped grid in the Cartesian chart as those of the chart y = a x:
// inverse metric a a^T, frames a n with lenr times det a, J e^a_i times det a with the index in
// the chart, and reciprocals of the projection of J over det a.
static void
records_to_chart(
  struct gkyl_dg_metric_records *rec, const struct gkyl_range *range, const double a[3][3],
  const double a_inv[3][3], double det_a
)
{
  int cdim = rec->cdim, nsn = rec->num_surf_nodes, nvn = rec->num_vol_nodes;
  // gamma^ij = sum_k a_ik a_jk, in the order xx, xy, xz, yy, yz, zz.
  int sym_row[6] = {0, 0, 0, 1, 1, 2}, sym_col[6] = {0, 1, 2, 1, 2, 2};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(rec->face, loc);
    struct gkyl_dg_map_face *fmap = gkyl_array_fetch(rec->face_map, loc);
    for (int r = 0; r < cdim * nsn; ++r) {
      double *vecs[3] = {frame[r].norm, frame[r].tau1, frame[r].tau2};
      for (int v = 0; v < 3; ++v) {
        double in[3] = {vecs[v][0], vecs[v][1], vecs[v][2]};
        for (int i = 0; i < 3; ++i) {
          vecs[v][i] = a[i][0] * in[0] + a[i][1] * in[1] + a[i][2] * in[2];
        }
      }
      frame[r].lenr *= det_a;
      fmap[r].rjac[0] /= det_a;
      fmap[r].rjac[1] /= det_a;
    }
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(rec->vol, loc);
    struct gkyl_dg_map_vol *vmap = gkyl_array_fetch(rec->vol_map, loc);
    for (int n = 0; n < nvn; ++n) {
      for (int m = 0; m < 6; ++m) {
        int i = sym_row[m], j = sym_col[m];
        metric[n].metric_inv[m] = a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
        metric[n].metric[m] =
          a_inv[0][i] * a_inv[0][j] + a_inv[1][i] * a_inv[1][j] + a_inv[2][i] * a_inv[2][j];
      }
      metric[n].sqrt_det = 1.0 / det_a;
      for (int d = 0; d < 3; ++d) {
        double in[3] = {vmap[n].jac_dual[d][0], vmap[n].jac_dual[d][1], vmap[n].jac_dual[d][2]};
        for (int i = 0; i < 3; ++i) {
          vmap[n].jac_dual[d][i] =
            det_a * (in[0] * a_inv[0][i] + in[1] * a_inv[1][i] + in[2] * a_inv[2][i]);
        }
      }
      vmap[n].rjac /= det_a;
    }
  }
}

// The solve on a wavy map with the records and the momentum of the chart y = a x against the
// solve in the Cartesian chart.
static void
test_chart_case(int cdim, bool is_iso, int rp)
{
  const double a[3][3] = {{1.2, 0.3, -0.2}, {0.1, 0.9, 0.4}, {-0.3, 0.2, 1.1}};
  double det_a = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                 a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                 a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  double a_inv[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int r0 = (j + 1) % 3, r1 = (j + 2) % 3, c0 = (i + 1) % 3, c1 = (i + 2) % 3;
      a_inv[i][j] = (a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0]) / det_a;
    }
  }

  struct fluid_solve cart, chart;
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  fluid_solve_geom_init(&cart, cdim, lower, upper, wavy_map(cdim), 0);
  fluid_solve_eqn_init(&cart, wv_eqn, 0, cart.records, false);
  fluid_solve_geom_init(&chart, cdim, lower, upper, wavy_map(cdim), 0);
  records_to_chart(chart.records, &chart.local_ext, a, a_inv, det_a);
  fluid_solve_eqn_init(&chart, wv_eqn, 0, chart.records, false);

  int nb = cart.num_basis, num_eq = cart.num_eq, ncomp = num_eq * nb;
  long ncells = cart.local_ext.volume;
  struct gkyl_array *fluid_cart = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *fluid_chart = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_cart = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_chart = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);

  // The evolved state in the Cartesian chart (a physical state times a number of the size of the
  // Jacobian), and the same state with the momentum with the index down in the chart,
  // S_i = sum_j (a^-1)_ji S_j.
  gkyl_array_clear(fluid_cart, 0.0);
  random_state(&cart, is_iso, 1.4, fluid_cart);
  gkyl_array_copy(fluid_chart, fluid_cart);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &cart.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&cart.local, iter.idx);
    const double *f_cart = gkyl_array_cfetch(fluid_cart, loc);
    double *f_chart = gkyl_array_fetch(fluid_chart, loc);
    for (int k = 0; k < nb; ++k) {
      for (int i = 0; i < 3; ++i) {
        f_chart[(1 + i) * nb + k] = 0.0;
        for (int j = 0; j < 3; ++j) {
          f_chart[(1 + i) * nb + k] += a_inv[j][i] * f_cart[(1 + j) * nb + k];
        }
      }
    }
  }
  enum ghost_kind ghost[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  fill_ghost(&cart, ghost, fluid_cart);
  fill_ghost(&chart, ghost, fluid_chart);

  fluid_solve_rhs(&cart, fluid_cart, rhs_cart);
  fluid_solve_rhs(&chart, fluid_chart, rhs_chart);

  double scale = max_abs(rhs_cart, &cart.local), max_err = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &cart.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&cart.local, iter.idx);
    const double *r_cart = gkyl_array_cfetch(rhs_cart, loc);
    const double *r_chart = gkyl_array_cfetch(rhs_chart, loc);
    for (int k = 0; k < nb; ++k) {
      max_err = fmax(max_err, fabs(r_chart[k] - r_cart[k]));
      for (int i = 0; i < 3; ++i) {
        double expected = 0.0;
        for (int j = 0; j < 3; ++j) {
          expected += a_inv[j][i] * r_cart[(1 + j) * nb + k];
        }
        max_err = fmax(max_err, fabs(r_chart[(1 + i) * nb + k] - expected));
      }
      if (!is_iso) {
        max_err = fmax(max_err, fabs(r_chart[4 * nb + k] - r_cart[4 * nb + k]));
      }
    }
    const double *rate_cart = gkyl_array_cfetch(cart.cflrate, loc);
    const double *rate_chart = gkyl_array_cfetch(chart.cflrate, loc);
    max_rate_err = fmax(max_rate_err, fabs(rate_chart[0] / rate_cart[0] - 1.0));
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-11 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest difference %.3e of %.3e", cdim, is_iso ? "iso" : "euler", rp, max_err,
    scale
  );
  TEST_CHECK(max_rate_err < 1.0e-11);
  TEST_MSG(
    "%dx %s rp %d: CFL rate difference %.3e", cdim, is_iso ? "iso" : "euler", rp, max_rate_err
  );

  gkyl_array_release(fluid_cart);
  gkyl_array_release(fluid_chart);
  gkyl_array_release(rhs_cart);
  gkyl_array_release(rhs_chart);
  fluid_solve_eqn_release(&cart);
  fluid_solve_geom_release(&cart);
  fluid_solve_eqn_release(&chart);
  fluid_solve_geom_release(&chart);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_chart(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_chart_case(cdim, false, WV_EULER_RP_HLLC);
    test_chart_case(cdim, false, WV_EULER_RP_LAX);
    test_chart_case(cdim, true, WV_ISO_EULER_RP_LAX);
    test_chart_case(cdim, true, WV_ISO_EULER_RP_ROE);
  }
}

// Map of (r, theta[, z]) onto a sector of an annulus (a cylinder shell) whose radius is perturbed
// with four periods around the circle: it repeats up to the rotation by pi/2 over that angle.
static void
sector_map(double t, const double *xc, double *xp, void *ctx)
{
  const int *cdim = ctx;
  double r = xc[0], th = xc[1];
  double rad = r + 0.04 * sin(4.0 * th) * sin(M_PI * (r - 0.5));
  xp[0] = rad * cos(th);
  xp[1] = rad * sin(th);
  if (*cdim == 3) {
    xp[2] = xc[2] + 0.03 * sin(4.0 * th) * sin(2.0 * M_PI * xc[2]);
  }
}

// Rotation that takes the frame of the lower face of direction 1 of a cell of the lower edge to
// that of the upper edge (the lower face of the ghost cell beyond it), node by node, from the
// records: R = sum_a f_up^a (f_lo^a)^T over the vectors (norm, tau1, tau2). Returns the largest
// difference from the rotation of the first node over the nodes and the cells of the edge.
static double
sector_rotation(const struct fluid_solve *s, double rot[3][3])
{
  const struct gkyl_dg_metric_records *rec = s->records;
  double max_diff = 0.0;
  bool is_first = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[1] != s->local.lower[1]) {
      continue;
    }
    int idx_up[GKYL_MAX_DIM];
    gkyl_copy_int_arr(s->cdim, iter.idx, idx_up);
    idx_up[1] = s->local.upper[1] + 1;
    const struct gkyl_gr_face_frame *f_lo = gkyl_dg_metric_records_face_frames(
      rec->face, rec->stride, rec->num_surf_nodes, 1, gkyl_range_idx(&s->local_ext, iter.idx)
    );
    const struct gkyl_gr_face_frame *f_up = gkyl_dg_metric_records_face_frames(
      rec->face, rec->stride, rec->num_surf_nodes, 1, gkyl_range_idx(&s->local_ext, idx_up)
    );
    for (int n = 0; n < rec->num_surf_nodes; ++n) {
      const double *lo[3] = {f_lo[n].norm, f_lo[n].tau1, f_lo[n].tau2};
      const double *up[3] = {f_up[n].norm, f_up[n].tau1, f_up[n].tau2};
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          double r = up[0][i] * lo[0][j] + up[1][i] * lo[1][j] + up[2][i] * lo[2][j];
          if (is_first) {
            rot[i][j] = r;
          }
          max_diff = fmax(max_diff, fabs(r - rot[i][j]));
        }
      }
      is_first = false;
    }
  }
  return max_diff;
}

// The sector against the full annulus.
static void
test_wedge_case(int cdim, bool is_iso, int rp)
{
  int num_sectors = 4, cells_sec[] = {5, 3, 4}, cells_full[] = {5, 12, 4};
  double lower[] = {0.5, 0.0, 0.0}, upper_sec[] = {1.5, 0.5 * M_PI, 1.0};
  double upper_full[] = {1.5, 2.0 * M_PI, 1.0};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  // Reflecting walls in r; the angle and z take ghost cells.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  enum ghost_kind ghost[3] = {GHOST_NAN, GHOST_PERIODIC, GHOST_PERIODIC};

  struct fluid_solve sec, full;
  fluid_solve_geom_init_cells(&sec, cdim, lower, upper_sec, cells_sec, sector_map, &cdim);
  fluid_solve_eqn_init(&sec, wv_eqn, bc, sec.records, false);
  fluid_solve_geom_init_cells(&full, cdim, lower, upper_full, cells_full, sector_map, &cdim);
  fluid_solve_eqn_init(&full, wv_eqn, bc, full.records, false);
  int nb = sec.num_basis, num_eq = sec.num_eq, ncomp = num_eq * nb;
  struct gkyl_array *phys_sec = gkyl_array_new(GKYL_DOUBLE, ncomp, sec.local_ext.volume);
  struct gkyl_array *fluid_sec = gkyl_array_new(GKYL_DOUBLE, ncomp, sec.local_ext.volume);
  struct gkyl_array *rhs_sec = gkyl_array_new(GKYL_DOUBLE, ncomp, sec.local_ext.volume);
  struct gkyl_array *phys_full = gkyl_array_new(GKYL_DOUBLE, ncomp, full.local_ext.volume);
  struct gkyl_array *fluid_full = gkyl_array_new(GKYL_DOUBLE, ncomp, full.local_ext.volume);
  struct gkyl_array *rhs_full = gkyl_array_new(GKYL_DOUBLE, ncomp, full.local_ext.volume);

  // The rotation of the sector: the same at every node of the edge, the rotation by pi/2 about z.
  double rot[3][3];
  double rot_diff = sector_rotation(&sec, rot);
  TEST_CHECK(rot_diff < 1.0e-12);
  TEST_MSG("%dx: the rotation of the frames varies by %.3e along the edge", cdim, rot_diff);
  double quarter[3][3] = {{0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}}, rot_err = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rot_err = fmax(rot_err, fabs(rot[i][j] - quarter[i][j]));
    }
  }
  TEST_CHECK(rot_err < 1.0e-12);
  TEST_MSG("%dx: the rotation differs from that by pi/2 by %.3e", cdim, rot_err);

  // The physical state of the sector, and in sector m of the full annulus the same state with the
  // momentum rotated m times; the evolved states take the Jacobian of each geometry at the nodes.
  gkyl_array_clear(phys_sec, 0.0);
  gkyl_array_clear(phys_full, 0.0);
  random_state(&sec, is_iso, 1.4, phys_sec);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &sec.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *p_sec = gkyl_array_cfetch(phys_sec, gkyl_range_idx(&sec.local_ext, iter.idx));
    double rot_m[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int m = 0; m < num_sectors; ++m) {
      int idx_full[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_full);
      idx_full[1] = iter.idx[1] + m * cells_sec[1];
      double *p_full = gkyl_array_fetch(phys_full, gkyl_range_idx(&full.local_ext, idx_full));
      for (int k = 0; k < ncomp; ++k) {
        p_full[k] = p_sec[k];
      }
      for (int k = 0; k < nb; ++k) {
        for (int i = 0; i < 3; ++i) {
          p_full[(1 + i) * nb + k] = rot_m[i][0] * p_sec[nb + k] + rot_m[i][1] * p_sec[2 * nb + k] +
                                     rot_m[i][2] * p_sec[3 * nb + k];
        }
      }
      double next[3][3];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          next[i][j] =
            quarter[i][0] * rot_m[0][j] + quarter[i][1] * rot_m[1][j] + quarter[i][2] * rot_m[2][j];
        }
      }
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          rot_m[i][j] = next[i][j];
        }
      }
    }
  }
  gkyl_dg_geom_rescale_jac(sec.dg_geom, &sec.basis, &sec.local, num_eq, phys_sec, fluid_sec);
  gkyl_dg_geom_rescale_jac(full.dg_geom, &full.basis, &full.local, num_eq, phys_full, fluid_full);

  // Ghost cells: periodic images, and in the sector the momentum of the ghost cells of the angle
  // rotated (upper ghost cells by the rotation, lower ghost cells by its transpose).
  fill_ghost(&full, ghost, fluid_full);
  fill_ghost(&sec, ghost, fluid_sec);
  int nghost[] = {1, 1, 1};
  for (int e = 0; e < 2; ++e) {
    struct gkyl_range skin_r, ghost_r;
    gkyl_skin_ghost_ranges(
      &skin_r, &ghost_r, 1, e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &sec.local_ext, nghost
    );
    struct gkyl_dg_bc_wedge_inp inp = {
      .num_comp = num_eq,
      .num_basis = nb,
      .num_vec = 1,
      .vec_comp = {1},
      .range_ext = &sec.local_ext,
      .ghost_r = &ghost_r,
    };
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        inp.rot[i][j] = e == 0 ? rot[j][i] : rot[i][j];
      }
    }
    struct gkyl_dg_bc_wedge *wedge = gkyl_dg_bc_wedge_inew(&inp);
    gkyl_dg_bc_wedge_advance(wedge, fluid_sec);
    gkyl_dg_bc_wedge_release(wedge);
  }

  fluid_solve_rhs(&sec, fluid_sec, rhs_sec);
  fluid_solve_rhs(&full, fluid_full, rhs_full);

  double scale = max_abs(rhs_sec, &sec.local), max_err = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &sec.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc_sec = gkyl_range_idx(&sec.local_ext, iter.idx);
    long loc_full = gkyl_range_idx(&full.local_ext, iter.idx);
    const double *r_sec = gkyl_array_cfetch(rhs_sec, loc_sec);
    const double *r_full = gkyl_array_cfetch(rhs_full, loc_full);
    for (int k = 0; k < ncomp; ++k) {
      max_err = fmax(max_err, fabs(r_sec[k] - r_full[k]));
    }
    const double *rate_sec = gkyl_array_cfetch(sec.cflrate, loc_sec);
    const double *rate_full = gkyl_array_cfetch(full.cflrate, loc_full);
    max_rate_err = fmax(max_rate_err, fabs(rate_sec[0] / rate_full[0] - 1.0));
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-11 * scale);
  TEST_MSG(
    "%dx %s rp %d: largest difference %.3e of %.3e", cdim, is_iso ? "iso" : "euler", rp, max_err,
    scale
  );
  TEST_CHECK(max_rate_err < 1.0e-11);
  TEST_MSG(
    "%dx %s rp %d: CFL rate difference %.3e", cdim, is_iso ? "iso" : "euler", rp, max_rate_err
  );

  gkyl_array_release(phys_sec);
  gkyl_array_release(fluid_sec);
  gkyl_array_release(rhs_sec);
  gkyl_array_release(phys_full);
  gkyl_array_release(fluid_full);
  gkyl_array_release(rhs_full);
  fluid_solve_eqn_release(&sec);
  fluid_solve_geom_release(&sec);
  fluid_solve_eqn_release(&full);
  fluid_solve_geom_release(&full);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_wedge(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    test_wedge_case(cdim, false, WV_EULER_RP_HLLC);
    test_wedge_case(cdim, false, WV_EULER_RP_LAX);
    test_wedge_case(cdim, true, WV_ISO_EULER_RP_LAX);
  }
}

// A state at rest whose density and energy take, at each vertex of the grid, a value between
// 1e-8 and 1 that depends on the vertex alone.
struct vertex_state_ctx {
  int cdim, num_eq;
};

static void
vertex_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct vertex_state_ctx *vs = ctx;
  double phase = 0.0;
  for (int d = 0; d < vs->cdim; ++d) {
    phase += (37.0 + 11.0 * d) * xn[d];
  }
  double frac_rho = 0.5 * (1.0 + sin(phase)), frac_en = 0.5 * (1.0 + cos(1.7 * phase));
  fout[0] = pow(10.0, -8.0 * frac_rho);
  fout[1] = fout[2] = fout[3] = 0.0;
  if (vs->num_eq == 5) {
    fout[4] = pow(10.0, -8.0 * frac_en);
  }
}

static void
test_positive_nodes_case(int cdim, bool is_iso, int rp)
{
  struct fluid_solve s;
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  fluid_solve_geom_init(&s, cdim, lower, upper, wavy_map(cdim), 0);
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  fluid_solve_eqn_init(&s, wv_eqn, 0, s.records, false);
  int ncomp = s.num_eq * s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, s.local_ext.volume);

  // The expansion that takes the values of the function at the vertices of each cell.
  struct vertex_state_ctx vs = {.cdim = cdim, .num_eq = s.num_eq};
  struct gkyl_eval_on_nodes *ev =
    gkyl_eval_on_nodes_new(&s.grid, &s.basis, s.num_eq, vertex_state, &vs);
  gkyl_eval_on_nodes_advance(ev, 0.0, &s.local, fluid);
  gkyl_eval_on_nodes_release(ev);
  enum ghost_kind ghost[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  fill_ghost(&s, ghost, fluid);

  fluid_solve_rhs(&s, fluid, rhs);

  bool is_finite = true, is_rate_ok = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local, iter.idx);
    const double *r = gkyl_array_cfetch(rhs, loc);
    for (int k = 0; k < ncomp; ++k) {
      is_finite = is_finite && isfinite(r[k]);
    }
    const double *rate = gkyl_array_cfetch(s.cflrate, loc);
    is_rate_ok = is_rate_ok && isfinite(rate[0]) && rate[0] > 0.0;
  }
  TEST_CHECK(is_finite);
  TEST_CHECK(is_rate_ok);
  TEST_MSG("%dx %s rp %d", cdim, is_iso ? "iso" : "euler", rp);

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  fluid_solve_eqn_release(&s);
  gkyl_wv_eqn_release(wv_eqn);
  fluid_solve_geom_release(&s);
}

static void
test_positive_nodes(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_positive_nodes_case(cdim, false, WV_EULER_RP_HLLC);
    test_positive_nodes_case(cdim, false, WV_EULER_RP_LAX);
    test_positive_nodes_case(cdim, true, WV_ISO_EULER_RP_LAX);
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_uniform_dev(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_uniform_case(cdim, false, WV_EULER_RP_HLLC, true);
    test_uniform_case(cdim, false, WV_EULER_RP_LAX, true);
  }
}

// The solve on the wavy map on the device against the same solve on the host: the right side and
// the CFL rates of a state with a different value in every coefficient of every cell agree to
// round-off, with the edges of direction 0 periodic (GKYL_DG_FLUID_FLUX_BC_NONE) or of the flux
// boundary condition edge_bc (their ghost cells are then not a number: they must not be read).
static void
test_wavy_dev_case(int cdim, int rp, enum gkyl_dg_fluid_flux_bc edge_bc)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(false, rp);
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  enum ghost_kind ghost[3] = {GHOST_PERIODIC, GHOST_PERIODIC, GHOST_PERIODIC};
  if (edge_bc != GKYL_DG_FLUID_FLUX_BC_NONE) {
    bc[0] = bc[cdim] = edge_bc;
    ghost[0] = GHOST_NAN;
  }

  struct fluid_solve s_ho, s_dev;
  fluid_solve_geom_init(&s_ho, cdim, lower, upper, wavy_map(cdim), 0);
  fluid_solve_eqn_init(&s_ho, wv_eqn, bc, s_ho.records, false);
  // The device solve: the records of the geometry on the device.
  fluid_solve_geom_init(&s_dev, cdim, lower, upper, wavy_map(cdim), 0);
  struct gkyl_dg_metric_records *records_dev =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &s_dev.grid,
      .conf_basis = &s_dev.basis,
      .range = &s_dev.local_ext,
      .dg_geom = s_dev.dg_geom,
      .use_gpu = true,
    });
  fluid_solve_eqn_init(&s_dev, wv_eqn, bc, records_dev, true);

  int ncomp = s_ho.num_eq * s_ho.num_basis;
  long ncells = s_ho.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_cmp = gkyl_array_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *cflrate_cmp = gkyl_array_new(GKYL_DOUBLE, 1, ncells);
  struct gkyl_array *fluid_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, ncells);
  struct gkyl_array *rhs_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, ncells);

  gkyl_array_clear(fluid, 0.0);
  random_state(&s_ho, false, 1.4, fluid);
  fill_ghost(&s_ho, ghost, fluid);
  fluid_solve_rhs(&s_ho, fluid, rhs);
  gkyl_array_copy(fluid_dev, fluid);
  fluid_solve_rhs(&s_dev, fluid_dev, rhs_dev);
  gkyl_array_copy(rhs_cmp, rhs_dev);
  gkyl_array_copy(cflrate_cmp, s_dev.cflrate);

  double max_rhs = 0.0, max_diff = 0.0, max_rate_diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s_ho.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s_ho.local, iter.idx);
    const double *rhs_d = gkyl_array_cfetch(rhs, loc);
    const double *rhs_cmp_d = gkyl_array_cfetch(rhs_cmp, loc);
    for (int k = 0; k < ncomp; ++k) {
      TEST_CHECK(isfinite(rhs_d[k]) && isfinite(rhs_cmp_d[k]));
      max_rhs = fmax(max_rhs, fabs(rhs_d[k]));
      max_diff = fmax(max_diff, fabs(rhs_d[k] - rhs_cmp_d[k]));
    }
    const double *rate_d = gkyl_array_cfetch(s_ho.cflrate, loc);
    const double *rate_cmp_d = gkyl_array_cfetch(cflrate_cmp, loc);
    TEST_CHECK(rate_d[0] > 0.0);
    max_rate_diff = fmax(max_rate_diff, fabs(rate_d[0] - rate_cmp_d[0]) / rate_d[0]);
  }
  TEST_CHECK(max_rhs > 0.0 && max_diff < 1.0e-12 * max_rhs);
  TEST_MSG(
    "%dx rp %d bc %d: device - host right side %.3e of %.3e", cdim, rp, edge_bc, max_diff, max_rhs
  );
  TEST_CHECK(max_rate_diff < 1.0e-12);
  TEST_MSG(
    "%dx rp %d bc %d: device - host CFL rate %.3e (relative)", cdim, rp, edge_bc, max_rate_diff
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_cmp);
  gkyl_array_release(cflrate_cmp);
  gkyl_array_release(fluid_dev);
  gkyl_array_release(rhs_dev);
  fluid_solve_eqn_release(&s_ho);
  fluid_solve_eqn_release(&s_dev);
  gkyl_dg_metric_records_release(records_dev);
  gkyl_wv_eqn_release(wv_eqn);
  fluid_solve_geom_release(&s_ho);
  fluid_solve_geom_release(&s_dev);
}

static void
test_wavy_dev(void)
{
  const int rps[4] = {WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL};
  const enum gkyl_dg_fluid_flux_bc bcs[4] = {
    GKYL_DG_FLUID_FLUX_BC_NONE, GKYL_DG_FLUID_FLUX_BC_REFLECT, GKYL_DG_FLUID_FLUX_BC_COPY,
    GKYL_DG_FLUID_FLUX_BC_ABSORB
  };
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int r = 0; r < 4; ++r) {
      test_wavy_dev_case(cdim, rps[r], GKYL_DG_FLUID_FLUX_BC_NONE);
    }
    for (int b = 1; b < 4; ++b) {
      test_wavy_dev_case(cdim, WV_EULER_RP_HLLC, bcs[b]);
    }
  }
}
#endif

// The solve in a chart of flat space (gkyl_chart): the geometry of a map into the
// coordinates of the chart, and the records of the chart with the terms of the map times
// sqrt(gamma) (map_with_sqrt_det).
struct chart_solve {
  struct fluid_solve s;
  struct gkyl_chart_metric_ctx chart_ctx;
  struct gkyl_dg_metric_records *records;
};

static void
chart_solve_release(struct chart_solve *c)
{
  fluid_solve_eqn_release(&c->s);
  gkyl_dg_metric_records_release(c->records);
  fluid_solve_geom_release(&c->s);
}

// Maps of the unit box into the coordinates of a chart. Cylindrical (r, z): r = 1.2 u (1 + a
// sin(2 pi v)), z = v + a sin(pi u), which keeps u = 0 on the axis; with a = 0 in the context
// chart of the test it is affine. Spherical (r, theta): r = (r_min + u) (1 + a sin(2 pi v)),
// which keeps u = 0 on the origin with r_min = 0, and theta = pi v + a sin(2 pi v) sin(pi u),
// which keeps v = 0 and 1 on the poles.
struct chart_map_ctx {
  struct gkyl_chart_metric_ctx chart_ctx; // first member: the context of the records
  double amp; // amplitude a
  double r_min; // inner radius of the spherical shell
};

static void
chart_map(double t, const double *xc, double *xp, void *ctx)
{
  // The context of the geometry is the chart_solve's chart context, the first member of a
  // struct chart_map_ctx.
  const struct chart_map_ctx *mc = ctx;
  double u = xc[0], v = mc->chart_ctx.ndim > 1 ? xc[1] : 0.0, a = mc->amp;
  if (mc->chart_ctx.chart == GKYL_CHART_CYL) {
    xp[0] = 1.2 * u * (1.0 + a * sin(2.0 * M_PI * v));
    if (mc->chart_ctx.ndim > 1) {
      xp[1] = v + a * sin(M_PI * u);
    }
  } else {
    xp[0] = (mc->r_min + u) * (1.0 + a * sin(2.0 * M_PI * v));
    if (mc->chart_ctx.ndim > 1) {
      xp[1] = M_PI * v + a * sin(2.0 * M_PI * v) * sin(M_PI * u);
    }
  }
  if (mc->chart_ctx.ndim > 2) {
    xp[2] = xc[2];
  }
}

// A physical state at the coordinates x of a chart, [rho, S_i, E] with the momentum with the
// index down: kind 0, a gas at rest with rho = 1.3 and p = 0.7; kind 1, a smooth flow whose
// velocity is regular on the axes; kind 2, in the cylindrical chart, the rotating equilibrium
// v^phi = 0.6, p = 0.7 + rho (0.6 r)^2 / 2.
struct chart_state_ctx {
  enum gkyl_chart_kind chart;
  int kind, num_eq;
  double gas_gamma;
};

static void
chart_state(const double *x, double *q, const struct chart_state_ctx *sc)
{
  double rho = 1.3, pr = 0.7, v_phys[3] = {0.0, 0.0, 0.0};
  double r = x[0], scale[3] = {1.0, 1.0, r};
  if (sc->chart == GKYL_CHART_SPH) {
    scale[1] = r;
    scale[2] = r * sin(x[1]);
  }
  if (sc->kind == 1) {
    rho = 1.3 + 0.2 * cos(1.7 * x[0]) * cos(2.3 * x[1]);
    pr = 0.7 + 0.1 * cos(1.1 * x[0] + 0.4) * cos(1.9 * x[1]);
    // Physical velocity components along the coordinate directions, vanishing with the scale
    // factors of the angles.
    v_phys[0] = 0.3 * r * cos(1.3 * x[1]);
    v_phys[1] = sc->chart == GKYL_CHART_SPH ? 0.2 * r * sin(x[1]) : 0.25 * sin(1.5 * x[0]);
    v_phys[2] = 0.35 * scale[2];
  } else if (sc->kind == 2) {
    v_phys[2] = 0.6 * r;
    pr = 0.7 + 0.5 * rho * 0.36 * r * r;
  }
  q[0] = rho;
  double kin = 0.0;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = rho * v_phys[i] * scale[i];
    kin += 0.5 * rho * v_phys[i] * v_phys[i];
  }
  if (sc->num_eq == 5) {
    q[4] = pr / (sc->gas_gamma - 1.0) + kin;
  }
}

// The evolved state of a physical state in the chart: its values at the volume nodes times
// J sqrt(gamma) there (the reciprocal of rjac of the records), on the basis by the quadrature of
// the nodes; the ghost cells take NaN.
static void
chart_project(
  const struct chart_solve *c, const struct chart_state_ctx *sc, struct gkyl_array *fluid
)
{
  const struct fluid_solve *s = &c->s;
  const struct gkyl_dg_geom *dgg = s->dg_geom;
  int cdim = s->cdim, nb = s->num_basis, nvn = c->records->num_vol_nodes;
  gkyl_array_clear(fluid, NAN);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(c->records->vol_map, loc);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int k = 0; k < s->num_eq * nb; ++k) {
      f[k] = 0.0;
    }
    for (int n = 0; n < nvn; ++n) {
      double x[3] = {0.0, sc->chart == GKYL_CHART_SPH ? 0.5 * M_PI : 0.0, 0.0}, q[5], phi[8];
      for (int d = 0; d < cdim; ++d) {
        x[d] = vg[n].x.x[d];
      }
      chart_state(x, q, sc);
      s->basis.eval(&dgg->vol_ords[cdim * n], phi);
      for (int m = 0; m < s->num_eq; ++m) {
        for (int k = 0; k < nb; ++k) {
          f[m * nb + k] += dgg->vol_weights[n] * q[m] / vmap[n].rjac * phi[k];
        }
      }
    }
  }
}

// Edges of a chart test: an axis on the lower edge of direction 0 (and both edges of direction 1
// with poles), reflecting walls elsewhere.
static void
chart_edges(int cdim, bool has_axis, bool has_poles, enum gkyl_dg_fluid_flux_bc *bc)
{
  for (int e = 0; e < 2 * cdim; ++e) {
    bc[e] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  }
  if (has_axis) {
    bc[0] = GKYL_DG_FLUID_FLUX_BC_AXIS;
  }
  if (has_poles) {
    bc[1] = bc[1 + cdim] = GKYL_DG_FLUID_FLUX_BC_AXIS;
  }
}

// The solve of a chart configuration with the flux boundary conditions bc: the geometry of the map,
// the records of the chart and the solver.
static void
chart_solve_init(
  struct chart_solve *c, enum gkyl_chart_kind chart, int cdim, double amp, double r_min,
  const int *cells, const struct gkyl_wv_eqn *wv_eqn, const enum gkyl_dg_fluid_flux_bc *bc
)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  // The map reads the chart context of the solve, the first member of this context, which must
  // outlive the constructor only.
  struct chart_map_ctx mc = {
    .chart_ctx = {.chart = chart, .ndim = cdim},
    .amp = amp,
    .r_min = r_min,
  };
  c->chart_ctx = mc.chart_ctx;
  fluid_solve_geom_init_cells(&c->s, cdim, lower, upper, cells, chart_map, &mc);
  c->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &c->s.grid,
    .conf_basis = &c->s.basis,
    .range = &c->s.local_ext,
    .dg_geom = c->s.dg_geom,
    .metric_func = gkyl_chart_eval_metric_point,
    .metric_ctx = &c->chart_ctx,
    .map_with_sqrt_det = true,
    .with_center = true,
  });
  fluid_solve_eqn_init(&c->s, wv_eqn, bc, c->records, false);
}

// One chart configuration: the solve of a state, with the right side and the largest speed scale
// of the state over the smallest cell length.
static void
chart_rhs_case(
  enum gkyl_chart_kind chart, int cdim, double amp, double r_min, const int *cells, bool is_iso,
  int rp, int kind, struct chart_solve *c, struct gkyl_array **fluid, struct gkyl_array **rhs
)
{
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  bool has_axis = chart == GKYL_CHART_CYL || r_min == 0.0;
  chart_edges(cdim, has_axis, chart == GKYL_CHART_SPH && cdim > 1, bc);
  chart_solve_init(c, chart, cdim, amp, r_min, cells, wv_eqn, bc);
  int ncomp = c->s.num_eq * c->s.num_basis;
  *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, c->s.local_ext.volume);
  *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, c->s.local_ext.volume);
  struct chart_state_ctx sc = {
    .chart = chart,
    .kind = kind,
    .num_eq = c->s.num_eq,
    .gas_gamma = 1.4,
  };
  chart_project(c, &sc, *fluid);
  fluid_solve_rhs(&c->s, *fluid, *rhs);
  gkyl_wv_eqn_release(wv_eqn);
}

// A gas at rest with a uniform pressure in a chart stays at rest: the pressure factor of the
// records cancels the pressure fluxes to round-off, with an axis (cylindrical chart, and the
// spherical chart from the origin) and poles (spherical chart), on affine and curved maps.
static void
test_flat_chart_rest_case(
  enum gkyl_chart_kind chart, int cdim, double amp, double r_min, bool is_iso, int rp
)
{
  int cells[] = {6, 5, 4};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(chart, cdim, amp, r_min, cells, is_iso, rp, 0, &c, &fluid, &rhs);
  // The size of each term of the right side: the largest evolved energy (pressure) over the
  // smallest cell length.
  double scale = max_abs(fluid, &c.s.local) / fmin(c.s.grid.dx[0], c.s.grid.dx[cdim - 1]);
  double max_rhs = max_abs(rhs, &c.s.local);
  TEST_CHECK(scale > 0.0 && max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "chart %d %dx amp %g r_min %g %s rp %d: largest |rhs| %.3e, scale %.3e", chart, cdim, amp,
    r_min, is_iso ? "iso" : "euler", rp, max_rhs, scale
  );
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  chart_solve_release(&c);
}

static void
test_flat_chart_rest(void)
{
  enum gkyl_chart_kind charts[2] = {GKYL_CHART_CYL, GKYL_CHART_SPH};
  for (int ch = 0; ch < 2; ++ch) {
    for (int cdim = 1; cdim <= 2; ++cdim) {
      for (int w = 0; w < 2; ++w) {
        double amp = w == 0 ? 0.0 : 0.08;
        test_flat_chart_rest_case(charts[ch], cdim, amp, 0.5, false, WV_EULER_RP_HLLC);
        test_flat_chart_rest_case(charts[ch], cdim, amp, 0.5, false, WV_EULER_RP_LAX);
        test_flat_chart_rest_case(charts[ch], cdim, amp, 0.5, true, WV_ISO_EULER_RP_LAX);
        test_flat_chart_rest_case(charts[ch], cdim, amp, 0.0, false, WV_EULER_RP_HLLC);
      }
    }
  }
}

// The pressure factor of the records against J d_i sqrt(gamma): equal to round-off in the
// cylindrical chart with an affine map, where the quadrature of the fluxes is exact (d_r
// sqrt(gamma) = 1), and converging with the square of the cell length in the spherical chart.
static double
flat_chart_press_fac_err(enum gkyl_chart_kind chart, int num_cells)
{
  int cdim = 2, cells[] = {num_cells, num_cells, 1};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(chart, cdim, 0.0, 0.5, cells, false, WV_EULER_RP_HLLC, 0, &c, &fluid, &rhs);
  const struct gkyl_dg_geom *dgg = c.s.dg_geom;
  double max_err = 0.0, max_fac = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &c.s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&c.s.local_ext, iter.idx);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    const struct gkyl_dg_chart_source *src = gkyl_array_cfetch(c.records->chart_src, loc);
    for (int n = 0; n < c.records->num_vol_nodes; ++n) {
      double r = vg[n].x.x[0], th = vg[n].x.x[1];
      // J d_i sqrt(gamma): sqrt(gamma) = r (cylindrical), r^2 sin(theta) (spherical).
      double exact[3] = {vg[n].Jc, 0.0, 0.0};
      if (chart == GKYL_CHART_SPH) {
        exact[0] = vg[n].Jc * 2.0 * r * sin(th);
        exact[1] = vg[n].Jc * r * r * cos(th);
      }
      for (int i = 0; i < 3; ++i) {
        max_err = fmax(max_err, fabs(src[n].press_fac[i] - exact[i]));
        max_fac = fmax(max_fac, fabs(exact[i]));
      }
    }
  }
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  chart_solve_release(&c);
  return max_err / max_fac;
}

static void
test_flat_chart_press_fac(void)
{
  double err_cyl = flat_chart_press_fac_err(GKYL_CHART_CYL, 6);
  TEST_CHECK(err_cyl < 1.0e-12);
  TEST_MSG("cylindrical chart: pressure factor error %.3e", err_cyl);
  double err_sph[2] = {
    flat_chart_press_fac_err(GKYL_CHART_SPH, 8), flat_chart_press_fac_err(GKYL_CHART_SPH, 16)
  };
  TEST_CHECK(err_sph[1] < 0.3 * err_sph[0] && err_sph[0] < 0.1);
  TEST_MSG(
    "spherical chart: pressure factor errors %.3e (8 cells), %.3e (16)", err_sph[0], err_sph[1]
  );
}

// A flow in a chart with walls, an axis and poles conserves mass, energy and the angular momentum
// about the axis (the momentum S_phi, which has no source) to round-off: the sums over the cells
// of the rates of the cell integrals vanish.
static void
test_flat_chart_conserve_case(enum gkyl_chart_kind chart, double amp, double r_min, int rp)
{
  int cdim = 2, cells[] = {6, 5, 4};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(chart, cdim, amp, r_min, cells, false, rp, 1, &c, &fluid, &rhs);
  int nb = c.s.num_basis, comps[3] = {0, 3, 4};
  double sum[3] = {0.0}, mag[3] = {0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &c.s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&c.s.local_ext, iter.idx));
    for (int m = 0; m < 3; ++m) {
      sum[m] += r[comps[m] * nb];
      mag[m] += fabs(r[comps[m] * nb]);
    }
  }
  for (int m = 0; m < 3; ++m) {
    TEST_CHECK(mag[m] > 0.0 && fabs(sum[m]) < 1.0e-12 * mag[m]);
    TEST_MSG(
      "chart %d amp %g r_min %g rp %d component %d: total rate %.3e, sum of magnitudes %.3e", chart,
      amp, r_min, rp, comps[m], sum[m], mag[m]
    );
  }
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  chart_solve_release(&c);
}

static void
test_flat_chart_conserve(void)
{
  int rps[2] = {WV_EULER_RP_HLLC, WV_EULER_RP_LAX};
  for (int r = 0; r < 2; ++r) {
    test_flat_chart_conserve_case(GKYL_CHART_CYL, 0.0, 0.0, rps[r]);
    test_flat_chart_conserve_case(GKYL_CHART_CYL, 0.08, 0.0, rps[r]);
    test_flat_chart_conserve_case(GKYL_CHART_SPH, 0.0, 0.5, rps[r]);
    test_flat_chart_conserve_case(GKYL_CHART_SPH, 0.08, 0.5, rps[r]);
    test_flat_chart_conserve_case(GKYL_CHART_SPH, 0.0, 0.0, rps[r]);
  }
}

// The rotating equilibrium of the cylindrical chart, v^phi uniform with the pressure gradient
// that balances the centrifugal force, is steady up to the truncation error of the scheme: on
// twice the cells the rates of the cell averages of the radial momentum and of the momentum S_phi
// (mode 0) fall by the square of the cell length and those of the slopes of the radial momentum
// (mode 1) by the cell length. err[0], err[1]: largest mode 0 and mode 1 rates of the radial
// momentum; err[2]: largest mode 0 rate of S_phi.
static void
flat_chart_rotation_err(int num_cells, double *err)
{
  int cdim = 1, cells[] = {num_cells, 1, 1};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(
    GKYL_CHART_CYL, cdim, 0.0, 0.0, cells, false, WV_EULER_RP_HLLC, 2, &c, &fluid, &rhs
  );
  int nb = c.s.num_basis;
  err[0] = err[1] = err[2] = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &c.s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&c.s.local_ext, iter.idx));
    err[0] = fmax(err[0], fabs(r[nb]));
    err[1] = fmax(err[1], fabs(r[nb + 1]));
    err[2] = fmax(err[2], fabs(r[3 * nb]));
  }
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  chart_solve_release(&c);
}

static void
test_flat_chart_rotation(void)
{
  double err16[3], err32[3];
  flat_chart_rotation_err(16, err16);
  flat_chart_rotation_err(32, err32);
  TEST_CHECK(err32[0] < 0.3 * err16[0]);
  TEST_MSG("radial momentum, mode 0: %.3e (16 cells), %.3e (32)", err16[0], err32[0]);
  TEST_CHECK(err32[1] < 0.6 * err16[1]);
  TEST_MSG("radial momentum, mode 1: %.3e (16 cells), %.3e (32)", err16[1], err32[1]);
  TEST_CHECK(err32[2] < 0.3 * err16[2]);
  TEST_MSG("momentum S_phi, mode 0: %.3e (16 cells), %.3e (32)", err16[2], err32[2]);
}

// The positivity limiter of a chart on a grid with an axis, the origin or poles does not touch a gas
// at rest (bit for bit), although the state J sqrt(gamma) q is not admissible everywhere in the cell:
// its expansion is negative at the vertices on r = 0 of the spherical chart.
static void
test_flat_chart_positivity_case(enum gkyl_chart_kind chart, int cdim, double amp, double r_min)
{
  int cells[] = {6, 5, 4};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(chart, cdim, amp, r_min, cells, false, WV_EULER_RP_HLLC, 0, &c, &fluid, &rhs);
  const struct fluid_solve *s = &c.s;
  int nb = s->num_basis, ncomp = 5 * nb;

  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(false, WV_EULER_RP_HLLC);
  // The axis edges of the configuration (as chart_rhs_case sets them).
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  chart_edges(
    cdim, chart == GKYL_CHART_CYL || r_min == 0.0, chart == GKYL_CHART_SPH && cdim > 1, bc
  );
  struct gkyl_dg_fluid_limiter_inp limiter_inp = {
    .wv_eqn = wv_eqn,
    .cbasis = &s->basis,
    .range = &s->local_ext,
    .records = c.records,
  };
  for (int e = 0; e < 2 * cdim; ++e) {
    limiter_inp.axis[e] = bc[e] == GKYL_DG_FLUID_FLUX_BC_AXIS;
  }
  struct gkyl_dg_fluid_limiter *limiter = gkyl_dg_fluid_limiter_inew(&limiter_inp);
  struct gkyl_array *rest = gkyl_array_new(GKYL_DOUBLE, ncomp, s->local_ext.volume);
  gkyl_array_copy(rest, fluid);
  gkyl_dg_fluid_limiter_positivity(limiter, &s->local, fluid, 0);

  double lowest = DBL_MAX; // density at a vertex, over the cell average
  bool is_same = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(rest, loc);
    for (int k = 0; k < ncomp; ++k) {
      is_same = is_same && f[k] == f0[k];
    }
    // The vertices on the lower faces of direction 0.
    double z[GKYL_MAX_CDIM] = {-1.0, -1.0, -1.0};
    for (int v = 0; v < (cdim == 1 ? 1 : 2); ++v) {
      z[cdim - 1] = v == 0 ? -1.0 : 1.0;
      lowest = fmin(lowest, s->basis.eval_expand(z, f0) * sqrt(nb) / f0[0]);
    }
  }
  TEST_CHECK(is_same);
  TEST_MSG("chart %d %dx amp %g r_min %g: the gas at rest was changed", chart, cdim, amp, r_min);
  TEST_CHECK(chart != GKYL_CHART_SPH || r_min > 0.0 || lowest < 0.0);

  gkyl_array_release(rest);
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_dg_fluid_limiter_release(limiter);
  gkyl_wv_eqn_release(wv_eqn);
  chart_solve_release(&c);
}

static void
test_flat_chart_positivity(void)
{
  for (int cdim = 1; cdim <= 2; ++cdim) {
    for (int w = 0; w < 2; ++w) {
      double amp = w == 0 ? 0.0 : 0.08;
      test_flat_chart_positivity_case(GKYL_CHART_CYL, cdim, amp, 0.0);
      test_flat_chart_positivity_case(GKYL_CHART_SPH, cdim, amp, 0.5);
      test_flat_chart_positivity_case(GKYL_CHART_SPH, cdim, amp, 0.0);
    }
  }
}

// One configuration of the variables of a chart. A state whose physical values at the volume
// nodes are known: the density 1.3, the pressure 0.7 and a velocity with the same orthonormal
// components at every node (covariant momentum rho v h_i, h_i the scale factors of the chart).
//  - gkyl_dg_calc_fluid_vars_advance_chart gives u^i = v_i / h_i and J sqrt(gamma) p at the nodes;
//  - gkyl_dg_calc_fluid_vars_physical gives the physical state at the nodes;
//  - gkyl_dg_fluid_limiter leaves the state as it is in the cells away from the edges (uniform in
//    the orthonormal components), and with slopes of every size added to the state in every cell it
//    keeps the averages of the state and removes the pure slopes of the physical density and energy
//    of those cells (the physical state that the averages give is uniform); the state returns to
//    the uniform one in 1x, where no coefficient is mixed.
static void
test_flat_chart_vars_case(enum gkyl_chart_kind chart, int cdim, double amp, double r_min)
{
  int cells[] = {6, 5, 4};
  double gas_gamma = 1.4, rho = 1.3, pr = 0.7, vel[3] = {0.3, -0.2, 0.1};
  struct chart_solve c;
  struct gkyl_array *fluid, *rhs;
  chart_rhs_case(chart, cdim, amp, r_min, cells, false, WV_EULER_RP_HLLC, 0, &c, &fluid, &rhs);
  const struct fluid_solve *s = &c.s;
  const struct gkyl_dg_geom *dgg = s->dg_geom;
  const struct gkyl_dg_metric_records *rec = c.records;
  int nb = s->num_basis, ncomp = 5 * nb, nvn = rec->num_vol_nodes;

  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(false, WV_EULER_RP_HLLC);
  struct gkyl_dg_calc_fluid_vars *up = gkyl_dg_calc_fluid_vars_inew(
    &(struct gkyl_dg_calc_fluid_vars_inp){.wv_eqn = wv_eqn, .cbasis = &s->basis, .records = rec}
  );
  struct gkyl_dg_fluid_limiter *limiter =
    gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
      .wv_eqn = wv_eqn,
      .cbasis = &s->basis,
      .range = &s->local_ext,
      .records = rec,
    });

  // The state, in every cell of the extended range.
  double kin = 0.5 * rho * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
  double phys_n[5] = {rho, 0.0, 0.0, 0.0, pr / (gas_gamma - 1.0) + kin};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
    const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int k = 0; k < ncomp; ++k) {
      f[k] = 0.0;
    }
    for (int n = 0; n < nvn; ++n) {
      double phi[8],
        scale[3] = {sqrt(metric[n].metric[0]), sqrt(metric[n].metric[3]), sqrt(metric[n].metric[5])};
      s->basis.eval(&dgg->vol_ords[cdim * n], phi);
      for (int m = 0; m < 5; ++m) {
        double val = m >= 1 && m <= 3 ? rho * vel[m - 1] * scale[m - 1] : phys_n[m];
        for (int k = 0; k < nb; ++k) {
          f[m * nb + k] += dgg->vol_weights[n] * val / vmap[n].rjac * phi[k];
        }
      }
    }
  }
  struct gkyl_array *uniform = gkyl_array_new(GKYL_DOUBLE, ncomp, s->local_ext.volume);
  struct gkyl_array *phys = gkyl_array_new(GKYL_DOUBLE, ncomp, s->local_ext.volume);
  struct gkyl_array *u = gkyl_array_new(GKYL_DOUBLE, 3 * nb, s->local_ext.volume);
  struct gkyl_array *p = gkyl_array_new(GKYL_DOUBLE, nb, s->local_ext.volume);
  gkyl_array_copy(uniform, fluid);

  // Flow velocity, pressure and physical state at the nodes.
  gkyl_dg_calc_fluid_vars_advance_chart(up, &s->local, fluid, u, p);
  gkyl_dg_calc_fluid_vars_physical(up, &s->local, fluid, phys);
  double err_u = 0.0, err_p = 0.0, err_phys = 0.0;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
    const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
    const double *u_d = gkyl_array_cfetch(u, loc), *p_d = gkyl_array_cfetch(p, loc);
    const double *q_d = gkyl_array_cfetch(phys, loc);
    for (int n = 0; n < nvn; ++n) {
      double phi[8],
        scale[3] = {sqrt(metric[n].metric[0]), sqrt(metric[n].metric[3]), sqrt(metric[n].metric[5])};
      s->basis.eval(&dgg->vol_ords[cdim * n], phi);
      double p_n = 0.0;
      for (int k = 0; k < nb; ++k) {
        p_n += p_d[k] * phi[k];
      }
      err_p = fmax(err_p, fabs(p_n * vmap[n].rjac - pr) / pr);
      for (int i = 0; i < 3; ++i) {
        double u_n = 0.0;
        for (int k = 0; k < nb; ++k) {
          u_n += u_d[i * nb + k] * phi[k];
        }
        err_u = fmax(err_u, fabs(u_n * scale[i] - vel[i]));
      }
      for (int m = 0; m < 5; ++m) {
        double q_n = 0.0, val = m >= 1 && m <= 3 ? rho * vel[m - 1] * scale[m - 1] : phys_n[m];
        for (int k = 0; k < nb; ++k) {
          q_n += q_d[m * nb + k] * phi[k];
        }
        double size = m >= 1 && m <= 3 ? rho * scale[m - 1] : phys_n[m];
        err_phys = fmax(err_phys, fabs(q_n - val) / size);
      }
    }
  }
  TEST_CHECK(err_u < 1.0e-12 && err_p < 1.0e-12 && err_phys < 1.0e-12);
  TEST_MSG(
    "chart %d %dx amp %g r_min %g: errors of u %g, p %g, physical state %g", chart, cdim, amp,
    r_min, err_u, err_p, err_phys
  );

  // The limiter in the cells away from the edges (their neighbors are cells of the grid).
  int inner_lo[GKYL_MAX_DIM], inner_up[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    inner_lo[d] = s->local.lower[d] + 1;
    inner_up[d] = s->local.upper[d] - 1;
  }
  struct gkyl_range inner;
  gkyl_sub_range_init(&inner, &s->local_ext, inner_lo, inner_up);
  gkyl_dg_fluid_limiter_slope(limiter, &inner, 0, 0, fluid);
  unsigned long long seed = 97531;
  double err_uniform = 0.0, err_avg = 0.0;
  gkyl_range_iter_init(&iter, &inner);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(uniform, loc);
    for (int m = 0; m < 5; ++m) {
      double size = fabs(f0[(m >= 1 && m <= 3 ? 0 : m) * nb]);
      for (int k = 0; k < nb; ++k) {
        err_uniform = fmax(err_uniform, fabs(f[m * nb + k] - f0[m * nb + k]) / size);
      }
    }
  }
  TEST_CHECK(err_uniform < 1.0e-13);
  TEST_MSG(
    "chart %d %dx amp %g r_min %g: limiter changes the uniform state by %g", chart, cdim, amp,
    r_min, err_uniform
  );

  // Slopes of every size on top of the uniform state, in every cell of the grid. The averages of
  // the state are kept, so the average physical state stays uniform: the pure slopes of the
  // physical density and energy go, and in 1x the state returns to the uniform one.
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&s->local_ext, iter.idx));
    double size = 0.5 * rand_unit(&seed);
    for (int m = 0; m < 5; ++m) {
      double scale = m >= 1 && m <= 3 ? f[0] : f[m * nb];
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] += size * (2.0 * rand_unit(&seed) - 1.0) * scale / (nb - 1);
      }
    }
  }
  struct gkyl_array *phys_in = gkyl_array_new(GKYL_DOUBLE, ncomp, s->local_ext.volume);
  gkyl_dg_calc_fluid_vars_physical(up, &s->local, fluid, phys_in);
  gkyl_dg_fluid_limiter_slope(limiter, &inner, 0, 0, fluid);
  gkyl_dg_calc_fluid_vars_physical(up, &s->local, fluid, phys);
  double err_slopes = 0.0, err_state = 0.0, slope_in = 0.0;
  bool is_finite = true;
  gkyl_range_iter_init(&iter, &inner);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(uniform, loc);
    const double *q = gkyl_array_cfetch(phys, loc), *q_in = gkyl_array_cfetch(phys_in, loc);
    for (int m = 0; m < 5; ++m) {
      err_avg = fmax(err_avg, fabs(f[m * nb] - f0[m * nb]));
      double size = fabs(f0[(m >= 1 && m <= 3 ? 0 : m) * nb]);
      for (int k = 0; k < nb; ++k) {
        err_state = fmax(err_state, fabs(f[m * nb + k] - f0[m * nb + k]) / size);
      }
    }
    for (int m = 0; m < 5; m += 4) {
      for (int k = 1; k < nb; ++k) {
        if (k <= cdim) {
          err_slopes = fmax(err_slopes, fabs(q[m * nb + k] / q[m * nb]));
          slope_in = fmax(slope_in, fabs(q_in[m * nb + k] / q_in[m * nb]));
        }
        is_finite = is_finite && isfinite(q[m * nb + k]);
      }
    }
  }
  TEST_CHECK(cdim > 1 || err_state < 1.0e-12);
  TEST_CHECK(slope_in > 1.0e-2 && err_slopes < 1.0e-12 && is_finite && err_avg == 0.0);
  TEST_MSG(
    "chart %d %dx amp %g r_min %g: slopes of %g in, %g out; finite %d; state differs from the "
    "uniform one by %g; an average moves by %g",
    chart, cdim, amp, r_min, slope_in, err_slopes, is_finite, err_state, err_avg
  );

  gkyl_array_release(phys_in);
  gkyl_array_release(uniform);
  gkyl_array_release(phys);
  gkyl_array_release(u);
  gkyl_array_release(p);
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_dg_fluid_limiter_release(limiter);
  gkyl_dg_calc_fluid_vars_release(up);
  gkyl_wv_eqn_release(wv_eqn);
  chart_solve_release(&c);
}

static void
test_flat_chart_vars(void)
{
  for (int cdim = 1; cdim <= 2; ++cdim) {
    for (int w = 0; w < 2; ++w) {
      double amp = w == 0 ? 0.0 : 0.08;
      test_flat_chart_vars_case(GKYL_CHART_CYL, cdim, amp, 0.0);
      test_flat_chart_vars_case(GKYL_CHART_SPH, cdim, amp, 0.5);
      test_flat_chart_vars_case(GKYL_CHART_SPH, cdim, amp, 0.0);
    }
  }
}

// Copy edges of the radius (direction 0) in a chart on a curved map, against the interface fluxes
// with the ghost cells of copy_edge_ghost_records with the momentum carried. The lower edge of the
// cylindrical chart stays an axis; the other edges are those of chart_edges.
static void
test_flat_chart_copy_edge_case(
  enum gkyl_chart_kind chart, int cdim, double amp, double r_min, bool is_iso, int rp
)
{
  int cells[] = {6, 5, 4};
  bool has_axis = chart == GKYL_CHART_CYL;
  bool copy[2] = {!has_axis, true};
  struct gkyl_wv_eqn *wv_eqn = fluid_wv_eqn_new(is_iso, rp);
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM] = {0}, bc_ref[2 * GKYL_MAX_CDIM] = {0};
  chart_edges(cdim, has_axis, chart == GKYL_CHART_SPH && cdim > 1, bc);
  for (int e = 0; e < 2 * cdim; ++e) {
    bc_ref[e] = bc[e];
  }
  for (int side = 0; side < 2; ++side) {
    if (copy[side]) {
      bc[side * cdim] = GKYL_DG_FLUID_FLUX_BC_COPY;
      bc_ref[side * cdim] = GKYL_DG_FLUID_FLUX_BC_NONE;
    }
  }
  struct chart_solve c, ref;
  chart_solve_init(&c, chart, cdim, amp, r_min, cells, wv_eqn, bc);
  chart_solve_init(&ref, chart, cdim, amp, r_min, cells, wv_eqn, bc_ref);
  int ncomp = c.s.num_eq * c.s.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, c.s.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, c.s.local_ext.volume);
  struct gkyl_array *rhs_ref = gkyl_array_new(GKYL_DOUBLE, ncomp, c.s.local_ext.volume);
  struct chart_state_ctx sc = {.chart = chart, .kind = 1, .num_eq = c.s.num_eq, .gas_gamma = 1.4};
  chart_project(&c, &sc, fluid); // ghost cells NaN
  fluid_solve_rhs(&c.s, fluid, rhs);
  copy_edge_ghost_records(&ref.s, ref.records, true, copy, fluid);
  fluid_solve_rhs(&ref.s, fluid, rhs_ref);

  double scale = max_abs(rhs_ref, &c.s.local), max_err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &c.s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&c.s.local, iter.idx);
    const double *r = gkyl_array_cfetch(rhs, loc), *r_ref = gkyl_array_cfetch(rhs_ref, loc);
    for (int k = 0; k < ncomp; ++k) {
      max_err = fmax(max_err, isfinite(r[k]) ? fabs(r[k] - r_ref[k]) : INFINITY);
    }
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-12 * scale);
  TEST_MSG(
    "chart %d %dx amp %g r_min %g %s rp %d: largest difference %.3e of %.3e", chart, cdim, amp,
    r_min, is_iso ? "iso" : "euler", rp, max_err, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_ref);
  chart_solve_release(&c);
  chart_solve_release(&ref);
  gkyl_wv_eqn_release(wv_eqn);
}

static void
test_flat_chart_copy_edge(void)
{
  int euler_rp[2] = {WV_EULER_RP_HLLC, WV_EULER_RP_LAX};
  int iso_rp[2] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
  for (int cdim = 1; cdim <= 2; ++cdim) {
    for (int r = 0; r < 2; ++r) {
      test_flat_chart_copy_edge_case(GKYL_CHART_CYL, cdim, 0.08, 0.0, false, euler_rp[r]);
      test_flat_chart_copy_edge_case(GKYL_CHART_SPH, cdim, 0.08, 0.3, false, euler_rp[r]);
      test_flat_chart_copy_edge_case(GKYL_CHART_CYL, cdim, 0.08, 0.0, true, iso_rp[r]);
      test_flat_chart_copy_edge_case(GKYL_CHART_SPH, cdim, 0.08, 0.3, true, iso_rp[r]);
    }
  }
}

TEST_LIST = {
  {"terms", test_terms},
  {"uniform", test_uniform},
  {"affine", test_affine},
  {"copy_edge", test_copy_edge},
  {"chart", test_chart},
  {"wedge", test_wedge},
  {"positive_nodes", test_positive_nodes},
  {"flat_chart_rest", test_flat_chart_rest},
  {"flat_chart_press_fac", test_flat_chart_press_fac},
  {"flat_chart_conserve", test_flat_chart_conserve},
  {"flat_chart_rotation", test_flat_chart_rotation},
  {"flat_chart_positivity", test_flat_chart_positivity},
  {"flat_chart_vars", test_flat_chart_vars},
  {"flat_chart_copy_edge", test_flat_chart_copy_edge},
#ifdef GKYL_HAVE_CUDA
  {"uniform_dev", test_uniform_dev},
  {"wavy_dev", test_wavy_dev},
#endif
  {NULL, NULL}
};
