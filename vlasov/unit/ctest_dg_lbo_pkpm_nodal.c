// The PKPM LBO in the configuration-nodal, velocity-modal form (velocity-only kernels at each node;
// the updater takes and returns expansions, converted to and from that form cell by cell). The
// states are set and the checks made in the nodal form. On each of the 8 blocks
// h = [F, G, M0_perp (3), N_perp (3)] the operator is
//   d_w[nu (w - u) h + nu vtsq d_w h] + S,
// with zero flux at the ends of the velocity grid and the couplings S_G = 2 nu (vtsq F - G),
// S_M0 = -nu M0_perp and S_N = 4 nu vtsq M0_perp - 3 nu N_perp. Checked here:
// 1. The moments of the right-hand side at every node, which are exact in the weak form:
//      int rhs dw     = int S dw,
//      int w rhs dw   = -nu (M1 - u M0) - nu vtsq [h] + int w S dw,
//      int w^2 rhs dw = -2 nu (M2 - u M1) + 2 nu vtsq (M0 - [w h]) + int w^2 S dw,
//    with M0, M1, M2 the moments of h and [g] = g(w_max) - g(w_min), for random states; and the CFL
//    rate, the largest rate of the nodes of a cell.
// 2. In 2x and 3x, the right-hand side at a node is that of the 1x operator for the same node
//    values: the nodes of a cell do not couple.
// 3. In 1x, convergence to the operator applied to smooth distributions as the velocity grid is
//    refined.
// 4. In 1x, blocks that are quadratic in w, which the velocity basis holds: away from the two
//    ends of the grid the operator is the projection of the exact one, to round-off.
// Every check runs on a uniform velocity grid (the identity velocity map) and on cells of unequal
// width (a continuous map, linear in each cell). The arrays hold the stored blocks, the velocity
// Jacobian of the cell times h; the checks are on h and on its rate, in the physical velocity.
#include <math.h>
#include <stdlib.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

#define NB 8 // blocks of the distribution functions
#define NVM 3 // velocity modes of a node

static double
rnd(void)
{
  return 2.0 * rand() / (double)RAND_MAX - 1.0;
}

// Orthonormal Legendre modes of a velocity cell at the logical coordinate eta.
static void
vel_modes(double eta, double *modes)
{
  modes[0] = sqrt(0.5);
  modes[1] = sqrt(1.5) * eta;
  modes[2] = sqrt(0.625) * (3.0 * eta * eta - 1.0);
}

// Coupling S of block c at a point from the eight block values there.
static double
coupling(int c, double nu, double vtsq, const double *h)
{
  if (c == 0) {
    return 0.0;
  }
  if (c == 1) {
    return 2.0 * nu * (vtsq * h[0] - h[1]);
  }
  if (c < 5) {
    return -nu * h[c];
  }
  return 4.0 * nu * vtsq * h[c - 3] - 3.0 * nu * h[c];
}

// A velocity map with cells of unequal width, narrowest at zero: w = zeta (0.4 + 0.6 |zeta| / zeta_max).
static void
eval_stretched_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  double zeta_max = *(double *)ctx;
  vp[0] = zc[0] * (0.4 + 0.6 * fabs(zc[0]) / zeta_max);
}

// One application of the operator on a grid of num_cells^cdim configuration cells and num_vel
// velocity cells: the node values of nu and [u, vtsq], the nodal form of the stored distributions
// and the outputs, and the expansions the updater takes and returns. The velocity cells are the
// image of a uniform grid on [w_lo, w_up] under the velocity map; w_ends are the physical ends of
// the grid.
struct lbo_case {
  int cdim, num_nodes, num_basis, num_vel;
  struct gkyl_basis cbasis, pbasis;
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range crange, crange_ext, prange, prange_ext, vrange;
  struct gkyl_vlasov_velocity_map *vel_map;
  double zeta_max, w_ends[2];
  struct gkyl_array *nu, *prim, *fnodal, *rhs, *cfl;
  struct gkyl_array *fin, *rhs_modal; // expansions of fnodal and of rhs
};

// stretched: the map eval_stretched_vmap in place of the identity map.
static void
case_init(
  struct lbo_case *s, int cdim, int num_cells, int num_vel, double w_lo, double w_up, bool stretched
)
{
  s->cdim = cdim;
  s->num_nodes = 1 << cdim;
  s->num_basis = NVM * s->num_nodes;
  s->num_vel = num_vel;
  gkyl_cart_modal_serendip(&s->cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&s->pbasis, cdim, 1);

  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0 + d;
    cells[d] = num_cells;
    ghost[d] = 1;
  }
  lower[cdim] = w_lo;
  upper[cdim] = w_up;
  cells[cdim] = num_vel;
  ghost[cdim] = 0;
  struct gkyl_rect_grid conf_grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&s->phase_grid, cdim + 1, lower, upper, cells);
  gkyl_create_grid_ranges(&conf_grid, ghost, &s->crange_ext, &s->crange);
  gkyl_create_grid_ranges(&s->phase_grid, ghost, &s->prange_ext, &s->prange);

  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, 1, &lower[cdim], &upper[cdim], &cells[cdim]);
  struct gkyl_range vrange_ext;
  gkyl_create_grid_ranges(&vel_grid, &ghost[cdim], &vrange_ext, &s->vrange);
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  s->zeta_max = fmax(fabs(w_lo), fabs(w_up));
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = stretched ? eval_stretched_vmap : 0, .ctx = &s->zeta_max},
  };
  s->vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &s->vrange, &vel_basis, inp_vmap, false, false);
  gkyl_vlasov_velocity_map_eval_c2p(s->vel_map, &w_lo, &s->w_ends[0]);
  gkyl_vlasov_velocity_map_eval_c2p(s->vel_map, &w_up, &s->w_ends[1]);

  s->nu = gkyl_array_new(GKYL_DOUBLE, s->num_nodes, s->crange_ext.volume);
  s->prim = gkyl_array_new(GKYL_DOUBLE, 2 * s->num_nodes, s->crange_ext.volume);
  s->fnodal = gkyl_array_new(GKYL_DOUBLE, NB * s->num_basis, s->prange_ext.volume);
  s->rhs = gkyl_array_new(GKYL_DOUBLE, NB * s->num_basis, s->prange_ext.volume);
  s->cfl = gkyl_array_new(GKYL_DOUBLE, 1, s->prange_ext.volume);
  s->fin = gkyl_array_new(GKYL_DOUBLE, NB * s->num_basis, s->prange_ext.volume);
  s->rhs_modal = gkyl_array_new(GKYL_DOUBLE, NB * s->num_basis, s->prange_ext.volume);
  gkyl_array_clear(s->nu, 0.0);
  gkyl_array_clear(s->prim, 0.0);
  gkyl_array_clear(s->fnodal, 0.0);
}

// The physical center and width of velocity cell vel_idx and its Jacobian.
static void
case_vel_cell(const struct lbo_case *s, int vel_idx, double *w_cell, double *dw, double *jacob)
{
  long vloc = gkyl_range_idx(&s->vrange, &vel_idx);
  const double *vmap = gkyl_array_cfetch(s->vel_map->vmap, vloc);
  *w_cell = sqrt(0.5) * vmap[0];
  *dw = sqrt(6.0) * vmap[1];
  *jacob = ((const double *)gkyl_array_cfetch(s->vel_map->jacob_vel, vloc))[0];
}

// The operator on the expansions of the nodal state, with its increment in the nodal form.
static void
case_advance(struct lbo_case *s)
{
  struct gkyl_dg_conf_nodal *conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &s->cbasis,
    .phase_basis = &s->pbasis,
    .use_gpu = false,
  });
  gkyl_array_clear(s->fin, 0.0);
  gkyl_dg_conf_nodal_phase_to_modal_accumulate(conf_nodal, &s->prange, s->fnodal, s->fin);
  struct gkyl_dg_updater_lbo_pkpm_nodal *up =
    gkyl_dg_updater_lbo_pkpm_nodal_inew(&(struct gkyl_dg_updater_lbo_pkpm_nodal_inp){
      .phase_grid = &s->phase_grid,
      .conf_basis = &s->cbasis,
      .phase_basis = &s->pbasis,
      .conf_range = &s->crange,
      .vel_range = &s->vrange,
      .vel_map = s->vel_map,
      .nu = s->nu,
      .prim_moms = s->prim,
      .use_gpu = false,
    });
  gkyl_array_clear(s->rhs_modal, 0.0);
  gkyl_array_clear(s->cfl, 0.0);
  gkyl_dg_updater_lbo_pkpm_nodal_advance(up, &s->prange, s->fin, s->cfl, s->rhs_modal);
  gkyl_array_clear(s->rhs, 0.0);
  gkyl_dg_conf_nodal_phase_to_nodal(conf_nodal, &s->prange, s->rhs_modal, s->rhs);
  gkyl_dg_updater_lbo_pkpm_nodal_release(up);
  gkyl_dg_conf_nodal_release(conf_nodal);
}

static void
case_release(struct lbo_case *s)
{
  gkyl_vlasov_velocity_map_release(s->vel_map);
  gkyl_array_release(s->nu);
  gkyl_array_release(s->prim);
  gkyl_array_release(s->fnodal);
  gkyl_array_release(s->rhs);
  gkyl_array_release(s->cfl);
  gkyl_array_release(s->fin);
  gkyl_array_release(s->rhs_modal);
}

// A frequency near 2, a flow inside the velocity grid (so the drag changes direction inside it)
// and a thermal speed squared near 1.5, different at every node; random distributions.
static void
case_randomize(struct lbo_case *s)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->crange, iter.idx);
    double *nu_d = gkyl_array_fetch(s->nu, loc), *prim_d = gkyl_array_fetch(s->prim, loc);
    for (int q = 0; q < s->num_nodes; ++q) {
      nu_d[q] = 2.0 + 0.3 * rnd();
      prim_d[q] = 0.3 + 0.5 * rnd();
      prim_d[s->num_nodes + q] = 1.5 + 0.2 * rnd();
    }
  }
  gkyl_range_iter_init(&iter, &s->prange);
  while (gkyl_range_iter_next(&iter)) {
    double *f_d = gkyl_array_fetch(s->fnodal, gkyl_range_idx(&s->prange, iter.idx));
    for (int i = 0; i < NB * s->num_basis; ++i) {
      f_d[i] = rnd();
    }
  }
}

// Moments [int g dw, int w g dw, int w^2 g dw] over the velocity grid of the eight blocks g of an
// array of stored blocks (the Jacobian times g) in the nodal form at node q of a configuration
// cell, and the values of g at the two ends of the velocity grid.
static void
node_moments(
  const struct lbo_case *s, const struct gkyl_array *arr, const int *conf_idx, int q,
  double moms[NB][3], double ends[NB][2]
)
{
  int cdim = s->cdim, idx[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    idx[d] = conf_idx[d];
  }
  for (int c = 0; c < NB; ++c) {
    moms[c][0] = moms[c][1] = moms[c][2] = 0.0;
  }
  double w_cell, dw, jacob, modes[NVM];
  for (int k = s->prange.lower[cdim]; k <= s->prange.upper[cdim]; ++k) {
    idx[cdim] = k;
    case_vel_cell(s, k, &w_cell, &dw, &jacob);
    const double *arr_d = gkyl_array_cfetch(arr, gkyl_range_idx(&s->prange, idx));
    for (int c = 0; c < NB; ++c) {
      const double *coef = &arr_d[c * s->num_basis + q * NVM];
      for (int g = 0; g < 3; ++g) {
        double eta = gkyl_gauss_ordinates_3[g], w = w_cell + 0.5 * dw * eta;
        vel_modes(eta, modes);
        double val = (coef[0] * modes[0] + coef[1] * modes[1] + coef[2] * modes[2]) / jacob;
        double wt = 0.5 * dw * gkyl_gauss_weights_3[g];
        moms[c][0] += wt * val;
        moms[c][1] += wt * w * val;
        moms[c][2] += wt * w * w * val;
      }
      if (k == s->prange.lower[cdim]) {
        vel_modes(-1.0, modes);
        ends[c][0] = (coef[0] * modes[0] + coef[1] * modes[1] + coef[2] * modes[2]) / jacob;
      }
      if (k == s->prange.upper[cdim]) {
        vel_modes(1.0, modes);
        ends[c][1] = (coef[0] * modes[0] + coef[1] * modes[1] + coef[2] * modes[2]) / jacob;
      }
    }
  }
}

static void
test_moments(int cdim, bool stretched)
{
  struct lbo_case s;
  case_init(&s, cdim, 2, 6, -2.0, 2.5, stretched);
  TEST_CHECK(s.vel_map->is_identity == !stretched);
  double w_lo = s.w_ends[0], w_up = s.w_ends[1];
  case_randomize(&s);
  case_advance(&s);
  int nn = s.num_nodes;

  double err_mom = 0.0, max_mom = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    long cloc = gkyl_range_idx(&s.crange, iter.idx);
    const double *nu_d = gkyl_array_cfetch(s.nu, cloc), *prim_d = gkyl_array_cfetch(s.prim, cloc);
    for (int q = 0; q < nn; ++q) {
      double nu = nu_d[q], u = prim_d[q], vtsq = prim_d[nn + q];
      double mf[NB][3], mr[NB][3], ef[NB][2], er[NB][2];
      node_moments(&s, s.fnodal, iter.idx, q, mf, ef);
      node_moments(&s, s.rhs, iter.idx, q, mr, er);
      for (int c = 0; c < NB; ++c) {
        // the couplings are linear in the blocks, so their moments are the couplings of the moments
        double src[3];
        for (int n = 0; n < 3; ++n) {
          double h[NB];
          for (int b = 0; b < NB; ++b) {
            h[b] = mf[b][n];
          }
          src[n] = coupling(c, nu, vtsq, h);
        }
        double jump = ef[c][1] - ef[c][0], jump_w = w_up * ef[c][1] - w_lo * ef[c][0];
        double expected[3] = {
          src[0], -nu * (mf[c][1] - u * mf[c][0]) - nu * vtsq * jump + src[1],
          -2.0 * nu * (mf[c][2] - u * mf[c][1]) + 2.0 * nu * vtsq * (mf[c][0] - jump_w) + src[2]
        };
        for (int n = 0; n < 3; ++n) {
          err_mom = fmax(err_mom, fabs(mr[c][n] - expected[n]));
          max_mom = fmax(max_mom, fabs(expected[n]));
        }
      }
    }
  }
  TEST_CHECK(max_mom > 1.0);
  TEST_CHECK(err_mom < 1.0e-13 * max_mom);
  TEST_MSG("cdim %d: moments of the operator off by %g (largest %g)", cdim, err_mom, max_mom);

  // largest node rate: 2.5 (2/dw) nu |u - w_c| + 3 nu + 9 (2/dw)^2 nu vtsq, with the physical
  // center and width of the velocity cell
  double err_cfl = 0.0, max_cfl = 0.0;
  gkyl_range_iter_init(&iter, &s.prange);
  while (gkyl_range_iter_next(&iter)) {
    long cloc = gkyl_range_idx(&s.crange, iter.idx);
    const double *nu_d = gkyl_array_cfetch(s.nu, cloc), *prim_d = gkyl_array_cfetch(s.prim, cloc);
    double w_cell, dw, jacob, rate_max = 0.0;
    case_vel_cell(&s, iter.idx[cdim], &w_cell, &dw, &jacob);
    double rdv = 2.0 / dw;
    for (int q = 0; q < nn; ++q) {
      double rate = 2.5 * rdv * nu_d[q] * fabs(prim_d[q] - w_cell) + 3.0 * nu_d[q] +
                    9.0 * rdv * rdv * nu_d[q] * prim_d[nn + q];
      rate_max = fmax(rate_max, rate);
    }
    const double *cfl_d = gkyl_array_cfetch(s.cfl, gkyl_range_idx(&s.prange, iter.idx));
    err_cfl = fmax(err_cfl, fabs(cfl_d[0] - rate_max));
    max_cfl = fmax(max_cfl, rate_max);
  }
  TEST_CHECK(err_cfl < 1.0e-13 * max_cfl);
  TEST_MSG("CFL rate differs from the largest node rate by %g (largest %g)", err_cfl, max_cfl);

  case_release(&s);
}

// The nodes of the cells of a cdim-dimensional case, numbered cell by cell, laid out as the nodes
// of a 1x case with the same velocity grid: node g is node g % 2 of the 1x cell g / 2.
static void
test_nodes_uncoupled(int cdim, bool stretched)
{
  struct lbo_case s, s1;
  double w_lo = -2.0, w_up = 2.5;
  int num_vel = 6;
  case_init(&s, cdim, 2, num_vel, w_lo, w_up, stretched);
  case_randomize(&s);
  int nn = s.num_nodes, num_cells_1x = (int)s.crange.volume * nn / 2;
  case_init(&s1, 1, num_cells_1x, num_vel, w_lo, w_up, stretched);

  struct gkyl_range_iter iter;
  long cell = 0;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    long cloc = gkyl_range_idx(&s.crange, iter.idx);
    const double *nu_d = gkyl_array_cfetch(s.nu, cloc), *prim_d = gkyl_array_cfetch(s.prim, cloc);
    for (int q = 0; q < nn; ++q) {
      long node = cell * nn + q;
      int idx1[2] = {s1.crange.lower[0] + (int)(node / 2), 0}, q1 = (int)(node % 2);
      long cloc1 = gkyl_range_idx(&s1.crange, idx1);
      ((double *)gkyl_array_fetch(s1.nu, cloc1))[q1] = nu_d[q];
      double *prim1_d = gkyl_array_fetch(s1.prim, cloc1);
      prim1_d[q1] = prim_d[q];
      prim1_d[2 + q1] = prim_d[nn + q];
      int idx[GKYL_MAX_DIM];
      for (int d = 0; d < cdim; ++d) {
        idx[d] = iter.idx[d];
      }
      for (int k = 0; k < num_vel; ++k) {
        idx[cdim] = s.prange.lower[cdim] + k;
        idx1[1] = s1.prange.lower[1] + k;
        const double *f_d = gkyl_array_cfetch(s.fnodal, gkyl_range_idx(&s.prange, idx));
        double *f1_d = gkyl_array_fetch(s1.fnodal, gkyl_range_idx(&s1.prange, idx1));
        for (int c = 0; c < NB; ++c) {
          for (int j = 0; j < NVM; ++j) {
            f1_d[c * s1.num_basis + q1 * NVM + j] = f_d[c * s.num_basis + q * NVM + j];
          }
        }
      }
    }
    cell += 1;
  }
  case_advance(&s);
  case_advance(&s1);

  double err_rhs = 0.0, max_rhs = 0.0, err_cfl = 0.0;
  cell = 0;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    int idx[GKYL_MAX_DIM];
    for (int d = 0; d < cdim; ++d) {
      idx[d] = iter.idx[d];
    }
    for (int k = 0; k < num_vel; ++k) {
      idx[cdim] = s.prange.lower[cdim] + k;
      long ploc = gkyl_range_idx(&s.prange, idx);
      const double *rhs_d = gkyl_array_cfetch(s.rhs, ploc);
      double cfl_1x = 0.0;
      for (int q = 0; q < nn; ++q) {
        long node = cell * nn + q;
        int idx1[2] = {s1.crange.lower[0] + (int)(node / 2), s1.prange.lower[1] + k};
        int q1 = (int)(node % 2);
        long ploc1 = gkyl_range_idx(&s1.prange, idx1);
        const double *rhs1_d = gkyl_array_cfetch(s1.rhs, ploc1);
        for (int c = 0; c < NB; ++c) {
          for (int j = 0; j < NVM; ++j) {
            double val = rhs_d[c * s.num_basis + q * NVM + j];
            err_rhs = fmax(err_rhs, fabs(val - rhs1_d[c * s1.num_basis + q1 * NVM + j]));
            max_rhs = fmax(max_rhs, fabs(val));
          }
        }
        cfl_1x = fmax(cfl_1x, ((const double *)gkyl_array_cfetch(s1.cfl, ploc1))[0]);
      }
      err_cfl = fmax(err_cfl, fabs(((const double *)gkyl_array_cfetch(s.cfl, ploc))[0] - cfl_1x));
    }
    cell += 1;
  }
  TEST_CHECK(max_rhs > 1.0);
  TEST_CHECK(err_rhs < 1.0e-13 * max_rhs);
  TEST_MSG("cdim %d: operator differs from 1x by %g (largest %g)", cdim, err_rhs, max_rhs);
  TEST_CHECK(err_cfl == 0.0);
  TEST_MSG("cdim %d: CFL rate differs from 1x by %g", cdim, err_cfl);

  case_release(&s);
  case_release(&s1);
}

// Block c of the smooth state: a Gaussian of its own amplitude, center and width, with its first
// two derivatives.
static void
smooth_block(int c, double w, double *h, double *dh, double *ddh)
{
  double amp = 1.0 + 0.2 * c, center = 0.15 * (c - 3), var = 0.7 + 0.1 * c;
  double val = amp * exp(-0.5 * (w - center) * (w - center) / var);
  *h = val;
  *dh = -(w - center) / var * val;
  *ddh = ((w - center) * (w - center) / (var * var) - 1.0 / var) * val;
}

// Block c of the quadratic state, with its first two derivatives.
static void
quadratic_block(int c, double w, double *h, double *dh, double *ddh)
{
  double coef[3] = {1.0 + 0.3 * c, 0.4 - 0.2 * c, 0.5 + 0.1 * c * (c - 4)};
  *h = coef[0] + coef[1] * w + coef[2] * w * w;
  *dh = coef[1] + 2.0 * coef[2] * w;
  *ddh = 2.0 * coef[2];
}

typedef void (*block_func_t)(int c, double w, double *h, double *dh, double *ddh);

// Largest difference, over the velocity modes of the cells, nodes and blocks, between the operator
// and the projection of d_w[nu (w - u) h + nu vtsq d_w h] + S for the state block_func on a grid
// of num_vel cells to w_max; skip_ends leaves out the two cells at the ends of the grid.
static double
operator_error(
  int num_vel, double w_max, bool stretched, block_func_t block_func, bool skip_ends,
  double *max_val
)
{
  struct lbo_case s;
  case_init(&s, 1, 1, num_vel, -w_max, w_max, stretched);
  const double nu_n[2] = {2.0, 1.3}, u_n[2] = {0.3, -0.4}, vtsq_n[2] = {1.2, 0.8};
  int cidx[1] = {s.crange.lower[0]};
  long cloc = gkyl_range_idx(&s.crange, cidx);
  double *nu_d = gkyl_array_fetch(s.nu, cloc), *prim_d = gkyl_array_fetch(s.prim, cloc);
  for (int q = 0; q < 2; ++q) {
    nu_d[q] = nu_n[q];
    prim_d[q] = u_n[q];
    prim_d[2 + q] = vtsq_n[q];
  }

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, NB * s.num_basis, s.prange_ext.volume);
  gkyl_array_clear(ref, 0.0);
  double w_cell, dw, jacob, modes[NVM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.prange);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(&s.prange, iter.idx);
    double *f_d = gkyl_array_fetch(s.fnodal, ploc), *ref_d = gkyl_array_fetch(ref, ploc);
    case_vel_cell(&s, iter.idx[1], &w_cell, &dw, &jacob);
    for (int g = 0; g < 5; ++g) {
      double eta = gkyl_gauss_ordinates_5[g], w = w_cell + 0.5 * dw * eta;
      vel_modes(eta, modes);
      double h[NB], dh[NB], ddh[NB];
      for (int c = 0; c < NB; ++c) {
        block_func(c, w, &h[c], &dh[c], &ddh[c]);
      }
      for (int q = 0; q < 2; ++q) {
        for (int c = 0; c < NB; ++c) {
          double op = nu_n[q] * (h[c] + (w - u_n[q]) * dh[c]) + nu_n[q] * vtsq_n[q] * ddh[c] +
                      coupling(c, nu_n[q], vtsq_n[q], h);
          for (int j = 0; j < NVM; ++j) {
            f_d[c * s.num_basis + q * NVM + j] += jacob * gkyl_gauss_weights_5[g] * modes[j] * h[c];
            ref_d[c * s.num_basis + q * NVM + j] += gkyl_gauss_weights_5[g] * modes[j] * op;
          }
        }
      }
    }
  }
  case_advance(&s);

  double err = 0.0;
  *max_val = 0.0;
  gkyl_range_iter_init(&iter, &s.prange);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(&s.prange, iter.idx);
    const double *rhs_d = gkyl_array_cfetch(s.rhs, ploc), *ref_d = gkyl_array_cfetch(ref, ploc);
    case_vel_cell(&s, iter.idx[1], &w_cell, &dw, &jacob);
    bool is_end = iter.idx[1] == s.prange.lower[1] || iter.idx[1] == s.prange.upper[1];
    for (int i = 0; i < (skip_ends && is_end ? 0 : NB * s.num_basis); ++i) {
      err = fmax(err, fabs(rhs_d[i] / jacob - ref_d[i]));
      *max_val = fmax(*max_val, fabs(ref_d[i]));
    }
  }
  gkyl_array_release(ref);
  case_release(&s);
  return err;
}

// The largest difference of a mode falls by a factor near 4 when the cells are halved, on the
// uniform grid and on the cells of unequal width alike (which needs the recovery on the physical
// cells: one in the computational coordinate conserves but does not converge).
static void
test_smooth(bool stretched)
{
  double max_val[3];
  double err[3] = {
    operator_error(56, 7.0, stretched, smooth_block, false, &max_val[0]),
    operator_error(112, 7.0, stretched, smooth_block, false, &max_val[1]),
    operator_error(224, 7.0, stretched, smooth_block, false, &max_val[2])
  };
  TEST_CHECK(err[0] / err[1] > 3.0 && err[1] / err[2] > 3.0);
  TEST_MSG(
    "difference from the smooth operator at 56, 112, 224 velocity cells: %g %g %g (largest %g)",
    err[0], err[1], err[2], max_val[2]
  );
  TEST_CHECK(err[2] < 1.0e-3 * max_val[2]);
}

// The drag changes direction inside the grid (the node flows are 0.3 and -0.4), so both upwind
// choices are in the check.
static void
test_quadratic(bool stretched)
{
  double max_val, err = operator_error(12, 4.0, stretched, quadratic_block, true, &max_val);
  TEST_CHECK(max_val > 1.0);
  TEST_CHECK(err < 1.0e-12 * max_val);
  TEST_MSG("operator on quadratic blocks off by %g (largest %g)", err, max_val);
}

static void
test_moments_1x(void)
{
  test_moments(1, false);
}

static void
test_moments_2x(void)
{
  test_moments(2, false);
}

static void
test_moments_3x(void)
{
  test_moments(3, false);
}

static void
test_moments_vmap_1x(void)
{
  test_moments(1, true);
}

static void
test_moments_vmap_2x(void)
{
  test_moments(2, true);
}

static void
test_moments_vmap_3x(void)
{
  test_moments(3, true);
}

static void
test_nodes_uncoupled_2x(void)
{
  test_nodes_uncoupled(2, false);
}

static void
test_nodes_uncoupled_3x(void)
{
  test_nodes_uncoupled(3, false);
}

static void
test_nodes_uncoupled_vmap_2x(void)
{
  test_nodes_uncoupled(2, true);
}

static void
test_smooth_uniform(void)
{
  test_smooth(false);
}

static void
test_smooth_vmap(void)
{
  test_smooth(true);
}

static void
test_quadratic_uniform(void)
{
  test_quadratic(false);
}

static void
test_quadratic_vmap(void)
{
  test_quadratic(true);
}

#ifdef GKYL_HAVE_CUDA

// The increment and the rate of the operator on the device against those of the host, for a
// random frequency, primitive moments and distributions.
static void
test_device(int cdim, bool stretched)
{
  struct lbo_case s;
  case_init(&s, cdim, 3, 8, -4.0, 5.0, stretched);
  case_randomize(&s);
  case_advance(&s);

  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(
    &vel_grid, 1, &s.phase_grid.lower[cdim], &s.phase_grid.upper[cdim], &s.phase_grid.cells[cdim]
  );
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = stretched ? eval_stretched_vmap : 0, .ctx = &s.zeta_max},
  };
  struct gkyl_vlasov_velocity_map *vel_map_dev =
    gkyl_vlasov_velocity_map_new(&vel_grid, &s.vrange, &vel_basis, inp_vmap, false, true);

  const struct gkyl_array *arr_ho[5] = {s.nu, s.prim, s.fin, s.rhs_modal, s.cfl};
  struct gkyl_array *arr_dev[5];
  for (int i = 0; i < 5; ++i) {
    arr_dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho[i]->ncomp, arr_ho[i]->size);
    gkyl_array_copy(arr_dev[i], arr_ho[i]);
  }
  struct gkyl_dg_updater_lbo_pkpm_nodal *up_dev =
    gkyl_dg_updater_lbo_pkpm_nodal_inew(&(struct gkyl_dg_updater_lbo_pkpm_nodal_inp){
      .phase_grid = &s.phase_grid,
      .conf_basis = &s.cbasis,
      .phase_basis = &s.pbasis,
      .conf_range = &s.crange,
      .vel_range = &s.vrange,
      .vel_map = vel_map_dev,
      .nu = arr_dev[0],
      .prim_moms = arr_dev[1],
      .use_gpu = true,
    });
  gkyl_array_clear(arr_dev[3], 0.0);
  gkyl_array_clear(arr_dev[4], 0.0);
  gkyl_dg_updater_lbo_pkpm_nodal_advance(up_dev, &s.prange, arr_dev[2], arr_dev[4], arr_dev[3]);

  const char *names[5] = {"", "", "", "increment", "rate"};
  for (int i = 3; i < 5; ++i) {
    struct gkyl_array *out = gkyl_array_new(GKYL_DOUBLE, arr_ho[i]->ncomp, arr_ho[i]->size);
    gkyl_array_copy(out, arr_dev[i]);
    double max_val = 0.0, max_diff = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &s.prange);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&s.prange, iter.idx);
      const double *ho_d = gkyl_array_cfetch(arr_ho[i], loc), *dev_d = gkyl_array_cfetch(out, loc);
      for (int k = 0; k < out->ncomp; ++k) {
        max_val = fmax(max_val, fabs(ho_d[k]));
        max_diff = fmax(max_diff, fabs(ho_d[k] - dev_d[k]));
      }
    }
    TEST_CHECK(max_val > 0.1);
    TEST_CHECK(max_diff <= 1e-13 * max_val);
    TEST_MSG(
      "%dx %s: device differs from host by %g (largest value %g)", cdim, names[i], max_diff, max_val
    );
    gkyl_array_release(out);
  }

  gkyl_dg_updater_lbo_pkpm_nodal_release(up_dev);
  for (int i = 0; i < 5; ++i) {
    gkyl_array_release(arr_dev[i]);
  }
  gkyl_vlasov_velocity_map_release(vel_map_dev);
  case_release(&s);
}

static void
test_device_1x(void)
{
  test_device(1, false);
}

static void
test_device_vmap_2x(void)
{
  test_device(2, true);
}

static void
test_device_vmap_3x(void)
{
  test_device(3, true);
}

#endif

TEST_LIST = {
  {"moments_1x", test_moments_1x},
  {"moments_2x", test_moments_2x},
  {"moments_3x", test_moments_3x},
  {"moments_vmap_1x", test_moments_vmap_1x},
  {"moments_vmap_2x", test_moments_vmap_2x},
  {"moments_vmap_3x", test_moments_vmap_3x},
  {"nodes_uncoupled_2x", test_nodes_uncoupled_2x},
  {"nodes_uncoupled_3x", test_nodes_uncoupled_3x},
  {"nodes_uncoupled_vmap_2x", test_nodes_uncoupled_vmap_2x},
  {"smooth", test_smooth_uniform},
  {"smooth_vmap", test_smooth_vmap},
  {"quadratic", test_quadratic_uniform},
  {"quadratic_vmap", test_quadratic_vmap},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_vmap_2x", test_device_vmap_2x},
  {"device_vmap_3x", test_device_vmap_3x},
#endif
  {NULL, NULL}
};
