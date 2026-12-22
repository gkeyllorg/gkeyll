// Tests of the DG equation object of the ten-moment equations (gkyl_dg_ten_moment) on grids with the
// mapping mapc2p: the records of the geometry at the nodes (that of the map in a gkyl_dg_geom with 2
// nodes per direction), the face fluxes through gkyl_dg_conf_flux_surf and the volume and surface
// terms through gkyl_hyper_dg, at p = 1, with both Riemann solvers. The evolved state is
// J [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz], with J the Jacobian of the
// map.
//   rotation: the map turned rigidly, R x(z), takes the state with the momentum and the second
//             moment turned (R rho u, R P R^T) to the right side turned the same way and to the same
//             CFL rates, to round-off: on the periodic wavy map, on the same map with reflecting
//             edges in direction 0, and on the affine map with copy edges in direction 0, in 2x
//             (R about z) and 3x. The ghost cells of the edges hold NaN.
//   uniform : on the periodic wavy map the right side of a uniform state (the projection of the
//             state times J) vanishes to round-off, in 1x, 2x and 3x.
//   walls   : on the wavy map with reflecting edges in direction 0 (curved walls whose ghost cells
//             hold NaN), the sums of the cell averages of the right side of the density and of the
//             trace of the second moment vanish to round-off, in 1x, 2x and 3x: the walls let no
//             mass or energy through.
#include <acutest.h>

#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_ten_moment.h>

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*s >> 11) / 9007199254740992.0;
}

// Axes (0-based) of the tensor components 11, 12, 13, 22, 23, 33 of the state, from 4 on.
static const int tidx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};

// The map of the unit cube onto a box of the coordinates [lower, upper] with a wavy perturbation of
// amplitude amp (0: the affine map), periodic in the computational coordinates up to the
// translation by the edges of the box, then turned by the rotation R (the identity: none).
struct box_map_ctx {
  int cdim;
  double lower[3], upper[3], amp;
  double R[3][3];
};

static void
box_map(double t, const double *xc, double *xp, void *ctx)
{
  const struct box_map_ctx *bm = ctx;
  int cdim = bm->cdim;
  double a = bm->amp, unit[3] = {0.0, 0.0, 0.0}, x[3] = {0.0, 0.0, 0.0};
  if (cdim == 1) {
    unit[0] = xc[0] + a * sin(2 * M_PI * xc[0]);
  } else if (cdim == 2) {
    double u = xc[0], v = xc[1];
    unit[0] = u + a * sin(2 * M_PI * u) * sin(2 * M_PI * v);
    unit[1] = v - a * sin(2 * M_PI * u) * sin(4 * M_PI * v);
  } else {
    double u = xc[0], v = xc[1], w = xc[2];
    double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = sin(2 * M_PI * w);
    unit[0] = u + a * su * sv * sw;
    unit[1] = v + a * su * sin(4 * M_PI * v) * sw;
    unit[2] = w + a * su * sv * sin(4 * M_PI * w);
  }
  for (int d = 0; d < cdim; ++d) {
    x[d] = bm->lower[d] + (bm->upper[d] - bm->lower[d]) * unit[d];
  }
  for (int i = 0; i < cdim; ++i) {
    xp[i] = bm->R[i][0] * x[0] + bm->R[i][1] * x[1] + bm->R[i][2] * x[2];
  }
}

// The box of the maps, wavy (amp 0.04) or affine, without rotation.
static struct box_map_ctx
box_of(int cdim, bool is_wavy)
{
  struct box_map_ctx bm = {
    .cdim = cdim,
    .lower = {1.3, 0.4, -0.5},
    .upper = {3.3, 1.3, 0.3},
    .amp = is_wavy ? 0.04 : 0.0,
    .R = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  return bm;
}

// A rotation: about z by a in 2x, R_z(a) R_y(b) R_x(c) in 3x.
static void
rotation(int cdim, double R[3][3])
{
  double a = 0.7, b = cdim == 3 ? -0.4 : 0.0, c = cdim == 3 ? 1.1 : 0.0;
  double Rz[3][3] = {{cos(a), -sin(a), 0.0}, {sin(a), cos(a), 0.0}, {0.0, 0.0, 1.0}};
  double Ry[3][3] = {{cos(b), 0.0, sin(b)}, {0.0, 1.0, 0.0}, {-sin(b), 0.0, cos(b)}};
  double Rx[3][3] = {{1.0, 0.0, 0.0}, {0.0, cos(c), -sin(c)}, {0.0, sin(c), cos(c)}};
  double Ryx[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Ryx[i][j] = Ry[i][0] * Rx[0][j] + Ry[i][1] * Rx[1][j] + Ry[i][2] * Rx[2][j];
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R[i][j] = Rz[i][0] * Ryx[0][j] + Rz[i][1] * Ryx[1][j] + Rz[i][2] * Ryx[2][j];
    }
  }
}

// Physical position of a point of the grid of the identity position map.
static void
position_map_c2p(const double *xcomp, double *xphys, void *ctx)
{
  gkyl_vlasov_position_map_eval_mc2p(ctx, xcomp, xphys);
}

// The solve of a p = 1 grid of the unit cube with the ten-moment object on the mapping mapc2p (the
// records of the geometry of the map with 2 nodes per direction): the face fluxes, the equation
// object and the solver of the volume and surface terms.
struct tm_solve {
  int cdim, num_basis;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_dg_geom *dg_geom;
  struct gkyl_dg_metric_records *records;
  struct gkyl_wv_eqn *wv;
  struct gkyl_array *conf_flux_surf, *rate_surf, *cflrate;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// The Riemann solver rp, the grid of the given cells, the map with its context, and the flux
// boundary conditions bc of the edges (0: none).
static void
tm_solve_init(
  struct tm_solve *s, int cdim, enum gkyl_wv_ten_moment_rp rp, const int *cells,
  struct box_map_ctx *bm, const enum gkyl_dg_fluid_flux_bc *bc
)
{
  s->cdim = cdim;
  gkyl_cart_modal_serendip(&s->basis, cdim, 1);
  s->num_basis = s->basis.num_basis;
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  s->pos_map =
    gkyl_vlasov_position_map_new(&s->grid, &s->local, &s->local_ext, &s->basis, inp_pmap, false);
  s->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &s->grid,
    .range = &s->local_ext,
    .nquad = 2,
    .ncurl = 3,
    .mapc2p = box_map,
    .ctx = bm,
  });
  s->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &s->grid,
    .conf_basis = &s->basis,
    .range = &s->local_ext,
    .dg_geom = s->dg_geom,
    .c2p_func = position_map_c2p,
    .c2p_func_ctx = s->pos_map,
  });
  s->wv = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){.k0 = 0.0, .rp_type = rp});
  long vol = s->local_ext.volume;
  s->conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&s->basis, 10), vol);
  s->rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, vol);
  s->cflrate = gkyl_array_new(GKYL_DOUBLE, 1, vol);
  struct gkyl_dg_ten_moment_inp eqn_inp = {
    .cbasis = &s->basis,
    .conf_range = &s->local_ext,
    .wv_eqn = s->wv,
    .records = s->records,
    .conf_flux_surf = s->conf_flux_surf,
  };
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    eqn_inp.bc[e] = bc && e < 2 * cdim ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  s->eqn = gkyl_dg_ten_moment_inew(&eqn_inp);
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, false);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, false);
}

// The right side of the state fluid (its ghost cells set) and the CFL rates of the cells: the face
// fluxes, and the volume and surface terms.
static void
tm_solve_rhs(struct tm_solve *s, const struct gkyl_array *fluid, struct gkyl_array *rhs)
{
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->local, fluid, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->local, fluid, s->cflrate, rhs);
}

static void
tm_solve_release(struct tm_solve *s)
{
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  gkyl_dg_eqn_release(s->eqn);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_array_release(s->rate_surf);
  gkyl_array_release(s->cflrate);
  gkyl_wv_eqn_release(s->wv);
  gkyl_dg_metric_records_release(s->records);
  gkyl_dg_geom_release(s->dg_geom);
  gkyl_vlasov_position_map_release(s->pos_map);
}

// State of a density, a velocity and a pressure tensor p (11, 12, 13, 22, 23, 33): P = p + rho u u.
static void
cons_state(double rho, const double *u, const double *p, double *q)
{
  q[0] = rho;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = rho * u[i];
    for (int j = i; j < 3; ++j) {
      q[tidx[i][j]] = p[tidx[i][j] - 4] + rho * u[i] * u[j];
    }
  }
}

// A state with a different value in every coefficient of every cell of the local range: the cell
// average J of the first volume node of the records times that of a random state (density in
// [0.5, 1.5], velocity components in [-0.5, 0.5], pressure tensor A A^T + c I with c in [0.1,
// 0.4]), plus slopes of relative size amp (of the smallest eigenvalue of p for the second moment).
static void
random_fill(const struct tm_solve *s, double amp, uint64_t *st, struct gkyl_array *fluid)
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
    double rho = 0.5 + rnd(st), u[3], a[3][3], p[6], q0[10];
    for (int i = 0; i < 3; ++i) {
      u[i] = rnd(st) - 0.5;
      for (int j = 0; j < 3; ++j) {
        a[i][j] = 0.6 * (rnd(st) - 0.5);
      }
    }
    double c = 0.1 + 0.3 * rnd(st);
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        p[tidx[i][j] - 4] =
          (i == j ? c : 0.0) + a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
      }
    }
    cons_state(rho, u, p, q0);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 10; ++m) {
      f[m * nb] = jac * q0[m] * norm;
      double scale = m >= 4 ? c : fmax(fabs(q0[m]), 0.1);
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * jac * scale * norm;
      }
    }
  }
}

// Turn the coefficients of an array over the cells of a range by the rotation R: the momentum as a
// vector, the second moment as a tensor (R P R^T), the density unchanged.
static void
rotate_array(
  const double R[3][3], int nb, const struct gkyl_range *range, const struct gkyl_array *in,
  struct gkyl_array *out
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *fi = gkyl_array_cfetch(in, loc);
    double *fo = gkyl_array_fetch(out, loc);
    for (int k = 0; k < nb; ++k) {
      fo[k] = fi[k];
      double P[3][3];
      for (int i = 0; i < 3; ++i) {
        fo[(1 + i) * nb + k] =
          R[i][0] * fi[nb + k] + R[i][1] * fi[2 * nb + k] + R[i][2] * fi[3 * nb + k];
        for (int j = 0; j < 3; ++j) {
          P[i][j] = fi[tidx[i][j] * nb + k];
        }
      }
      for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
          double rpr = 0.0;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              rpr += R[i][a] * P[a][b] * R[j][b];
            }
          }
          fo[tidx[i][j] * nb + k] = rpr;
        }
      }
    }
  }
}

// Fill the ghost cells of an array: the periodic image in the directions whose edges have no flux
// boundary condition (bc 0: none has one), NaN in the others, direction by direction (the corners
// too).
static void
fill_ghost(const struct tm_solve *s, const enum gkyl_dg_fluid_flux_bc *bc, struct gkyl_array *fluid)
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
dx_min(const struct tm_solve *s)
{
  double dx = s->grid.dx[0];
  for (int d = 1; d < s->cdim; ++d) {
    dx = fmin(dx, s->grid.dx[d]);
  }
  return dx;
}

// The solves of a state on a map and of the turned state on the turned map, with the flux boundary
// condition edge_bc on the two edges of direction 0 (the other directions are periodic): the right
// side of the second is the turned right side of the first, and the CFL rates are the same.
static void
test_rotation_case(
  int cdim, enum gkyl_wv_ten_moment_rp rp, bool is_wavy, enum gkyl_dg_fluid_flux_bc edge_bc
)
{
  struct box_map_ctx bm = box_of(cdim, is_wavy), bm_rot = bm;
  double R[3][3];
  rotation(cdim, R);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      bm_rot.R[i][j] = R[i][j];
    }
  }
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = edge_bc;
  int cells[3] = {5, 4, 3};
  struct tm_solve s, s_rot;
  tm_solve_init(&s, cdim, rp, cells, &bm, bc);
  tm_solve_init(&s_rot, cdim, rp, cells, &bm_rot, bc);

  int nb = s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  struct gkyl_array *fluid_rot = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  struct gkyl_array *rhs_turned = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  struct gkyl_array *rhs_rot = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  uint64_t st = 31 + cdim;
  random_fill(&s, 0.02, &st, fluid);
  rotate_array(R, nb, &s.local, fluid, fluid_rot);
  fill_ghost(&s, bc, fluid);
  fill_ghost(&s, bc, fluid_rot);
  tm_solve_rhs(&s, fluid, rhs);
  tm_solve_rhs(&s_rot, fluid_rot, rhs_rot);
  rotate_array(R, nb, &s.local, rhs, rhs_turned);

  double scale = max_abs(rhs_turned, &s.local), scale_rate = max_abs(s.cflrate, &s.local);
  double err = max_diff(rhs_rot, rhs_turned, &s.local);
  double err_rate = max_diff(s_rot.cflrate, s.cflrate, &s.local);
  TEST_CHECK(err < 1.0e-12 * scale && err_rate < 1.0e-12 * scale_rate);
  TEST_MSG(
    "%dx rp %d wavy %d bc %d: right side %.3e of %.3e, CFL rates %.3e of %.3e", cdim, rp, is_wavy,
    edge_bc, err, scale, err_rate, scale_rate
  );

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_rot);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_turned);
  gkyl_array_release(rhs_rot);
  tm_solve_release(&s);
  tm_solve_release(&s_rot);
}

static void
test_rotation(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 2; ++rp) {
      enum gkyl_wv_ten_moment_rp r = (enum gkyl_wv_ten_moment_rp)rp;
      test_rotation_case(cdim, r, true, GKYL_DG_FLUID_FLUX_BC_NONE);
      test_rotation_case(cdim, r, true, GKYL_DG_FLUID_FLUX_BC_REFLECT);
      test_rotation_case(cdim, r, false, GKYL_DG_FLUID_FLUX_BC_COPY);
    }
  }
}

// The uniform state q0 of ctx.
struct uniform_state_ctx {
  double q0[10];
};

static void
uniform_state(double t, const double *xn, double *fout, void *ctx)
{
  const struct uniform_state_ctx *us = ctx;
  for (int m = 0; m < 10; ++m) {
    fout[m] = us->q0[m];
  }
}

// A uniform state on the periodic wavy map: the face fluxes and the volume term cancel in every
// cell.
static void
test_uniform_case(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  struct box_map_ctx bm = box_of(cdim, true);
  int cells[3] = {5, 4, 3};
  struct tm_solve s;
  tm_solve_init(&s, cdim, rp, cells, &bm, 0);
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * s.num_basis, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 10 * s.num_basis, vol);

  // The ghost cells take the projection too: the map repeats over the period.
  double u[3] = {0.4, -0.3, 0.2}, p[6] = {0.7, 0.1, -0.05, 0.5, 0.08, 0.6};
  struct uniform_state_ctx us;
  cons_state(1.3, u, p, us.q0);
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.local_ext, 0.0, uniform_state, &us, 10, fluid);
  tm_solve_rhs(&s, fluid, rhs);

  // Each term of the right side is of the size of the largest state over the cell length.
  double scale = max_abs(fluid, &s.local) / dx_min(&s), max_rhs = max_abs(rhs, &s.local);
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG("%dx rp %d: largest |rhs| %.3e, scale %.3e", cdim, rp, max_rhs, scale);

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  tm_solve_release(&s);
}

static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 2; ++rp) {
      test_uniform_case(cdim, (enum gkyl_wv_ten_moment_rp)rp);
    }
  }
}

// Reflecting walls on the two edges of direction 0 of the wavy map: for a state with a different
// value in every coefficient, the sums over the cells of the cell averages of the right side of
// the density and of the trace of the second moment vanish (the interior faces cancel, and the
// flux of a wall in these quantities is zero: they are even in the mirror, and so are the
// diagonal components of the second moment in the frame of the face).
static void
test_walls_case(int cdim, enum gkyl_wv_ten_moment_rp rp)
{
  struct box_map_ctx bm = box_of(cdim, true);
  enum gkyl_dg_fluid_flux_bc bc[6] = {GKYL_DG_FLUID_FLUX_BC_NONE};
  bc[0] = bc[cdim] = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  int cells[3] = {5, 4, 3};
  struct tm_solve s;
  tm_solve_init(&s, cdim, rp, cells, &bm, bc);
  int nb = s.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 10 * nb, vol);
  uint64_t st = 41 + cdim;
  random_fill(&s, 0.02, &st, fluid);
  fill_ghost(&s, bc, fluid);
  tm_solve_rhs(&s, fluid, rhs);

  double sum_rho = 0.0, sum_trace = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&s.local_ext, iter.idx));
    sum_rho += r[0];
    sum_trace += r[4 * nb] + r[7 * nb] + r[9 * nb];
  }
  double scale = max_abs(fluid, &s.local) / dx_min(&s) * s.local.volume;
  TEST_CHECK(fabs(sum_rho) < 1.0e-13 * scale && fabs(sum_trace) < 1.0e-13 * scale);
  TEST_MSG(
    "%dx rp %d: sums of the cell averages of the rhs of rho %.3e and tr(P) %.3e (scale %.3e)", cdim,
    rp, sum_rho, sum_trace, scale
  );
  TEST_CHECK(max_abs(rhs, &s.local) > 0.0 && isfinite(max_abs(rhs, &s.local)));

  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  tm_solve_release(&s);
}

static void
test_walls(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int rp = 0; rp < 2; ++rp) {
      test_walls_case(cdim, (enum gkyl_wv_ten_moment_rp)rp);
    }
  }
}

TEST_LIST =
  {{"rotation", test_rotation}, {"uniform", test_uniform}, {"walls", test_walls}, {NULL, NULL}};
