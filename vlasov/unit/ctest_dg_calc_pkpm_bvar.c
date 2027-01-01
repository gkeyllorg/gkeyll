// Tests of the nodal magnetic field unit vector (dg_calc_pkpm_bvar), of d_t B/|B| at its nodes and
// of its weak gradient on a grid mapped by mapc2p.
#include <math.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_geom.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_ten_moment.h>

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

// Records of the geometry of a grid without a map (the updaters always take them).
static struct gkyl_dg_metric_records *
identity_records(
  const struct gkyl_rect_grid *cgrid, const struct gkyl_range *clocal_ext,
  const struct gkyl_basis *cbasis
)
{
  return gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = cgrid,
    .conf_basis = cbasis,
    .range = clocal_ext,
  });
}

// Smooth, non-trivial field with all three components varying in every direction.
static void
eval_em(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xn[0], y = cdim > 1 ? xn[1] : 0.3, z = cdim > 2 ? xn[2] : -0.2;
  fout[0] = 0.5 * cos(x);
  fout[1] = -0.3 * sin(y);
  fout[2] = 0.1 * cos(z);
  fout[3] = 1.0 + 0.4 * sin(x) * cos(y);
  fout[4] = 0.6 * cos(x) * sin(z) + 0.2 * y;
  fout[5] = -0.5 + 0.3 * sin(y) * cos(z) + 0.1 * x;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

// Fill the 2^cdim Gauss-Legendre nodes of the reference cell.
static int
gl2_nodes(int cdim, double nodes[8][3])
{
  int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    long n = gkyl_range_idx(&node_range, node_iter.idx);
    for (int d = 0; d < cdim; ++d) {
      nodes[n][d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
    }
  }
  return node_range.volume;
}

static void
test_bvar(int cdim)
{
  int poly_order = 1;
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {16, 6, 4};
  int ghost[3] = {1, 1, 1};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  int nb = basis.num_basis;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_metric_records *rec = identity_records(&grid, &local_ext, &basis);

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(3 * nb, local_ext.volume);

  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 8, 8, eval_em, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, em);
  gkyl_proj_on_basis_release(proj);

  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .records = rec,
    .use_gpu = false,
  });
  gkyl_dg_calc_pkpm_bvar_advance(up, &local_ext, em, bvar);
  TEST_CHECK(gkyl_dg_calc_pkpm_bvar_num_null_b(up) == 0);

  double nodes[8][3];
  int nn = gl2_nodes(cdim, nodes);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc);
    const double *b_d = gkyl_array_cfetch(bvar, loc);

    for (int n = 0; n < nn; ++n) {
      double B[3], b[3];
      for (int i = 0; i < 3; ++i) {
        B[i] = basis.eval_expand(nodes[n], &em_d[(3 + i) * nb]);
        b[i] = basis.eval_expand(nodes[n], &b_d[i * nb]);
      }
      double magB = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
      // b is the interpolant of B/|B| at the construction nodes: exact there. The values at these
      // 2^cdim nodes fix the p = 1 expansion of b.
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(b[i] - B[i] / magB) < 1e-13);
        TEST_MSG("b[%d] = %.17g, B/|B| = %.17g", i, b[i], B[i] / magB);
      }
      TEST_CHECK(fabs(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] - 1.0) < 1e-13);
    }
  }

  // Null-field policy: B = 0 in one cell gives b = 0 there and counts every node.
  int idx0[3] = {local.lower[0], cdim > 1 ? local.lower[1] : 0, cdim > 2 ? local.lower[2] : 0};
  long loc0 = gkyl_range_idx(&local_ext, idx0);
  double *em0 = gkyl_array_fetch(em, loc0);
  for (int k = 3 * nb; k < 6 * nb; ++k) {
    em0[k] = 0.0;
  }
  gkyl_dg_calc_pkpm_bvar_advance(up, &local, em, bvar);
  TEST_CHECK(gkyl_dg_calc_pkpm_bvar_num_null_b(up) == nn);
  const double *b0 = gkyl_array_cfetch(bvar, loc0);
  for (int k = 0; k < 3 * nb; ++k) {
    TEST_CHECK(b0[k] == 0.0);
  }

  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_metric_records_release(rec);
  gkyl_array_release(bvar);
  gkyl_array_release(em);
}

// Time derivative of the field of eval_em (its magnetic part is what d_t B/|B| reads).
static void
eval_dt_em(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xn[0], y = cdim > 1 ? xn[1] : 0.3, z = cdim > 2 ? xn[2] : -0.2;
  for (int i = 0; i < 8; ++i) {
    fout[i] = 0.0;
  }
  fout[3] = 0.3 * cos(x + y);
  fout[4] = -0.7 + 0.2 * sin(z) * cos(x);
  fout[5] = 0.5 * sin(y) + 0.1 * x * z;
}

// d_t B/|B| at the Gauss-Legendre nodes of b: (a) the nodal quotient of d_t B by |B| there;
// (b) the product the force kernels form, (I - b b) . (d_t B/|B|) with the p=1 b, is at those
// nodes the time derivative of b itself (centred difference of the b updater along d_t B).
static void
test_dtB_over_magB(int cdim)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {8, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_metric_records *rec = identity_records(&grid, &local_ext, &basis);

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume), *dt_em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *out = mkarr(3 * nb, local_ext.volume), *bvar = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *em_p = mkarr(8 * nb, local_ext.volume), *em_m = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *b_p = mkarr(3 * nb, local_ext.volume), *b_m = mkarr(3 * nb, local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 8, 8, eval_em, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, em);
  gkyl_proj_on_basis_release(proj);
  proj = gkyl_proj_on_basis_new(&grid, &basis, 8, 8, eval_dt_em, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, dt_em);
  gkyl_proj_on_basis_release(proj);

  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .records = rec,
    .use_gpu = false,
  });
  TEST_CHECK(gkyl_dg_calc_pkpm_bvar_dtB_over_magB(up, &local, em, dt_em, out) == 0);
  gkyl_dg_calc_pkpm_bvar_advance(up, &local, em, bvar);
  double eps = 1e-6;
  gkyl_array_set(em_p, 1.0, em);
  gkyl_array_accumulate(em_p, eps, dt_em);
  gkyl_array_set(em_m, 1.0, em);
  gkyl_array_accumulate(em_m, -eps, dt_em);
  gkyl_dg_calc_pkpm_bvar_advance(up, &local, em_p, b_p);
  gkyl_dg_calc_pkpm_bvar_advance(up, &local, em_m, b_m);

  double nodes[8][3];
  int nn = gl2_nodes(cdim, nodes);
  double err_quot = 0.0, err_dtb = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc), *dt_d = gkyl_array_cfetch(dt_em, loc);
    const double *o_d = gkyl_array_cfetch(out, loc), *b_d = gkyl_array_cfetch(bvar, loc);
    const double *bp_d = gkyl_array_cfetch(b_p, loc), *bm_d = gkyl_array_cfetch(b_m, loc);
    for (int n = 0; n < nn; ++n) {
      double B[3], dB[3], o[3], b[3], db_fd[3];
      for (int i = 0; i < 3; ++i) {
        B[i] = basis.eval_expand(nodes[n], &em_d[(3 + i) * nb]);
        dB[i] = basis.eval_expand(nodes[n], &dt_d[(3 + i) * nb]);
        o[i] = basis.eval_expand(nodes[n], &o_d[i * nb]);
        b[i] = basis.eval_expand(nodes[n], &b_d[i * nb]);
        db_fd[i] = (basis.eval_expand(nodes[n], &bp_d[i * nb]) - basis.eval_expand(nodes[n], &bm_d[i * nb])) / (2.0 * eps);
      }
      double magB = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
      double bo = b[0] * o[0] + b[1] * o[1] + b[2] * o[2];
      for (int i = 0; i < 3; ++i) {
        err_quot = fmax(err_quot, fabs(o[i] - dB[i] / magB));
        err_dtb = fmax(err_dtb, fabs(o[i] - b[i] * bo - db_fd[i]));
      }
    }
  }
  TEST_CHECK(err_quot < 1e-13);
  TEST_MSG("cdim = %d: largest error of the nodal quotient %g", cdim, err_quot);
  TEST_CHECK(err_dtb < 1e-8);
  TEST_MSG("cdim = %d: largest difference of (I - bb).(d_t B/|B|) from d_t b at the nodes %g", cdim, err_dtb);

  struct gkyl_array *arrs[] = {em, dt_em, out, bvar, em_p, em_m, b_p, b_m};
  for (int i = 0; i < 8; ++i) {
    gkyl_array_release(arrs[i]);
  }
  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_metric_records_release(rec);
}

// A map that is not orthogonal: the dual vectors differ from node to node and from direction to
// direction.
static void
wavy_map(double t, const double *xc, double *xp, void *ctx)
{
  int cdim = *(int *)ctx;
  double u = xc[0], v = cdim > 1 ? xc[1] : 0.25, w = cdim > 2 ? xc[2] : 0.25, a = 0.04;
  double su = sin(2.0 * M_PI * u), sv = sin(2.0 * M_PI * v), sw = sin(2.0 * M_PI * w);
  xp[0] = u + a * su * sv * sw;
  if (cdim > 1) {
    xp[1] = v + a * su * sin(4.0 * M_PI * v) * sw;
  }
  if (cdim > 2) {
    xp[2] = w + a * su * sv * sin(4.0 * M_PI * w);
  }
}

// Coefficients of a field with three components, each a product of linear functions of the
// coordinates of the grid: continuous, and a p=1 expansion in every cell.
static const double lin_a[3][3] = {{0.7, -0.4, 1.1}, {-0.3, 0.9, 0.5}, {1.3, 0.6, -0.8}};
static const double lin_b[3][3] = {{0.5, 1.2, -0.7}, {0.8, -0.6, 0.4}, {-0.9, 0.3, 1.5}};

static void
eval_multilinear(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  for (int j = 0; j < 3; ++j) {
    fout[j] = 1.0;
    for (int d = 0; d < cdim; ++d) {
      fout[j] *= lin_a[j][d] + lin_b[j][d] * xn[d];
    }
  }
}

// Derivative of component j of the field of eval_multilinear along coordinate a of the grid.
static double
multilinear_deriv(int cdim, int j, int a, const double *xn)
{
  double deriv = lin_b[j][a];
  for (int d = 0; d < cdim; ++d) {
    deriv *= d == a ? 1.0 : lin_a[j][d] + lin_b[j][d] * xn[d];
  }
  return deriv;
}

// The weak gradient on a mapped grid: at every Gauss-Legendre node of a cell the expansions of
// gkyl_dg_calc_pkpm_bvar_grad take the weak gradients along the grid contracted with the dual
// vectors of the geometry at that node, d b_j / d x_i = sum_a e^a_i d_a b_j. For a continuous
// field that is a p=1 expansion in the coordinates of the grid, the gradients along the grid are
// its derivatives; for any field they are the weak gradients of the updater on the grid without
// the map.
static void
test_grad_map(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &grid,
    .range = &local_ext,
    .nquad = 2,
    .ncurl = 3,
    .mapc2p = wavy_map,
    .ctx = &cdim,
  });
  struct gkyl_dg_metric_records *rec = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .records = rec,
    .use_gpu = false,
  });
  struct gkyl_dg_metric_records *rec_grid = identity_records(&grid, &local_ext, &basis);
  struct gkyl_dg_calc_pkpm_bvar *up_grid = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .records = rec_grid,
    .use_gpu = false,
  });

  struct gkyl_array *q = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *grad = mkarr(cdim * 3 * nb, local_ext.volume);
  struct gkyl_array *grad_grid = mkarr(cdim * 3 * nb, local_ext.volume);
  long num_nodes = dgg->vol_quad_range.volume;
  TEST_CHECK(num_nodes == nb);

  // The continuous field.
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 2, 3, eval_multilinear, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, q);
  gkyl_proj_on_basis_release(proj);
  gkyl_dg_calc_pkpm_bvar_grad(up, &local, q, grad);
  double err_lin = 0.0, size_lin = 0.0, dual_skew = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    const double *grad_c = gkyl_array_cfetch(grad, gkyl_range_idx(&local_ext, iter.idx));
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    double xc[3];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    for (long n = 0; n < num_nodes; ++n) {
      const double *eta = &dgg->vol_ords[cdim * n];
      double xn[3];
      for (int d = 0; d < cdim; ++d) {
        xn[d] = xc[d] + 0.5 * grid.dx[d] * eta[d];
      }
      for (int i = 0; i < cdim; ++i) {
        for (int j = 0; j < 3; ++j) {
          double ref = 0.0;
          for (int a = 0; a < cdim; ++a) {
            ref += vg[n].dual[a].x[i] * multilinear_deriv(cdim, j, a, xn);
          }
          double val = basis.eval_expand(eta, &grad_c[(3 * i + j) * nb]);
          err_lin = fmax(err_lin, fabs(val - ref));
          size_lin = fmax(size_lin, fabs(ref));
        }
        for (int a = 0; a < i; ++a) {
          dual_skew = fmax(dual_skew, fabs(vg[n].dual[a].x[i] - vg[n].dual[i].x[a]));
        }
      }
    }
  }
  TEST_CHECK(cdim == 1 || dual_skew > 1.0e-3);
  TEST_CHECK(err_lin < 1.0e-12 * size_lin);
  TEST_MSG("%dx: weak gradient of the continuous field off by %g of %g", cdim, err_lin, size_lin);

  // Any field.
  srand(31 + cdim);
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *q_c = gkyl_array_fetch(q, gkyl_range_idx(&local_ext, iter.idx));
    for (int k = 0; k < 3 * nb; ++k) {
      q_c[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
  }
  gkyl_dg_calc_pkpm_bvar_grad(up, &local, q, grad);
  gkyl_dg_calc_pkpm_bvar_grad(up_grid, &local, q, grad_grid);
  double err_any = 0.0, size_any = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *grad_c = gkyl_array_cfetch(grad, loc);
    const double *grad_grid_c = gkyl_array_cfetch(grad_grid, loc);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long n = 0; n < num_nodes; ++n) {
      const double *eta = &dgg->vol_ords[cdim * n];
      for (int i = 0; i < cdim; ++i) {
        for (int j = 0; j < 3; ++j) {
          double ref = 0.0;
          for (int a = 0; a < cdim; ++a) {
            ref += vg[n].dual[a].x[i] * basis.eval_expand(eta, &grad_grid_c[(3 * a + j) * nb]);
          }
          double val = basis.eval_expand(eta, &grad_c[(3 * i + j) * nb]);
          err_any = fmax(err_any, fabs(val - ref));
          size_any = fmax(size_any, fabs(ref));
        }
      }
    }
  }
  TEST_CHECK(err_any < 1.0e-12 * size_any);
  TEST_MSG("%dx: weak gradient of the random field off by %g of %g", cdim, err_any, size_any);

  gkyl_array_release(grad_grid);
  gkyl_array_release(grad);
  gkyl_array_release(q);
  gkyl_dg_calc_pkpm_bvar_release(up_grid);
  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_metric_records_release(rec_grid);
  gkyl_dg_metric_records_release(rec);
  gkyl_dg_geom_release(dgg);
}

void test_grad_map_1x() { test_grad_map(1); }
void test_grad_map_2x() { test_grad_map(2); }
void test_grad_map_3x() { test_grad_map(3); }

void test_dtB_over_magB_1x() { test_dtB_over_magB(1); }
void test_dtB_over_magB_2x() { test_dtB_over_magB(2); }
void test_dtB_over_magB_3x() { test_dtB_over_magB(3); }

void test_bvar_1x() { test_bvar(1); }
void test_bvar_2x() { test_bvar(2); }
void test_bvar_3x() { test_bvar(3); }

TEST_LIST = {
  {"test_bvar_1x", test_bvar_1x},
  {"test_bvar_2x", test_bvar_2x},
  {"test_bvar_3x", test_bvar_3x},
  {"test_grad_map_1x", test_grad_map_1x},
  {"test_grad_map_2x", test_grad_map_2x},
  {"test_grad_map_3x", test_grad_map_3x},
  {"test_dtB_over_magB_1x", test_dtB_over_magB_1x},
  {"test_dtB_over_magB_2x", test_dtB_over_magB_2x},
  {"test_dtB_over_magB_3x", test_dtB_over_magB_3x},
  {NULL, NULL},
};
