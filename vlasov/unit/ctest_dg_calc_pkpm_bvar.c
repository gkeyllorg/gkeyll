// Tests of the nodal magnetic field unit vector (dg_calc_pkpm_bvar), of d_t B/|B| at its nodes, of
// its weak gradient on a grid mapped by mapc2p and of its exterior side on the edges.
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

// Node geometry of a grid without a map (the updaters always take one).
static struct gkyl_dg_node_geom *
identity_node_geom(
  const struct gkyl_rect_grid *cgrid, const struct gkyl_range *clocal_ext,
  const struct gkyl_basis *cbasis
)
{
  return gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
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
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &basis);

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(3 * nb, local_ext.volume);

  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 8, 8, eval_em, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, em);
  gkyl_proj_on_basis_release(proj);

  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng,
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
  gkyl_dg_node_geom_release(ng);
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
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &basis);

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
    .node_geom = ng,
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
  gkyl_dg_node_geom_release(ng);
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
  struct gkyl_dg_node_geom *ng = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng,
    .use_gpu = false,
  });
  struct gkyl_dg_node_geom *ng_grid = identity_node_geom(&grid, &local_ext, &basis);
  struct gkyl_dg_calc_pkpm_bvar *up_grid = gkyl_dg_calc_pkpm_bvar_inew(&(struct gkyl_dg_calc_pkpm_bvar_inp){
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng_grid,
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
  gkyl_dg_calc_pkpm_bvar_grad(up, &local, q, NULL, grad);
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
  gkyl_dg_calc_pkpm_bvar_grad(up, &local, q, NULL, grad);
  gkyl_dg_calc_pkpm_bvar_grad(up_grid, &local, q, NULL, grad_grid);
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
  gkyl_dg_node_geom_release(ng_grid);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
}

// ---- The field direction on the exterior side of the edges (gkyl_dg_calc_pkpm_bvar_edge).

// Value of the expansion over a face, [mode], at the point z_face of the face.
static double
face_eval(int cdim, const double *coef, const double *z_face)
{
  if (cdim == 1) {
    return coef[0];
  }
  struct gkyl_basis face_basis;
  gkyl_cart_modal_serendip(&face_basis, cdim - 1, 1);
  double modes[4], val = 0.0;
  face_basis.eval(z_face, modes);
  for (int a = 0; a < face_basis.num_basis; ++a) {
    val += modes[a] * coef[a];
  }
  return val;
}

// Value of the expansion of a cell, [mode], on its upper (z_dir = 1) or lower (z_dir = -1) face of
// direction dir at the point z_face of the face.
static double
cell_face_eval(
  const struct gkyl_basis *basis, int dir, double z_dir, const double *z_face, const double *coef
)
{
  double z[3], modes[8], val = 0.0;
  z[dir] = z_dir;
  for (int t = 0, dt = 0; dt < basis->ndim; ++dt) {
    if (dt != dir) {
      z[dt] = z_face[t++];
    }
  }
  basis->eval(z, modes);
  for (int m = 0; m < basis->num_basis; ++m) {
    val += modes[m] * coef[m];
  }
  return val;
}

// Set a field [E, B, phi, psi] whose B is the same vector everywhere.
static void
set_uniform_b(struct gkyl_array *em, int nb, const double *b_field)
{
  double c0 = sqrt((double)nb);
  gkyl_array_clear(em, 0.0);
  for (long i = 0; i < (long)em->size; ++i) {
    double *em_d = gkyl_array_fetch(em, i);
    for (int k = 0; k < 3; ++k) {
      em_d[(3 + k) * nb] = c0 * b_field[k];
    }
  }
}

// A map whose edges are curved: the normal of a wall differs from node to node of a face.
static void
curved_wall_map(double t, const double *xc, double *xp, void *ctx)
{
  int cdim = *(int *)ctx;
  double u = xc[0], v = cdim > 1 ? xc[1] : 0.25, w = cdim > 2 ? xc[2] : 0.25, a = 0.08;
  xp[0] = u + a * cos(1.3 * v + 0.4) * cos(0.9 * w);
  if (cdim > 1) {
    xp[1] = v + a * sin(1.7 * u + 0.2) * cos(w);
  }
  if (cdim > 2) {
    xp[2] = w + a * sin(u) * sin(1.1 * v + 0.3);
  }
}

// Unit normal of the surface of constant coordinate dir of curved_wall_map at the computational
// point xc: the gradient of that coordinate, row dir of the inverse of d x_i / d u_j (central
// differences), normalized.
static void
curved_wall_normal(int cdim, int dir, const double *xc, double *normal)
{
  double jac[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}, step = 1e-5;
  for (int j = 0; j < cdim; ++j) {
    double xc_p[3] = {0.0}, xc_m[3] = {0.0}, xp_p[3] = {0.0}, xp_m[3] = {0.0};
    for (int k = 0; k < cdim; ++k) {
      xc_p[k] = xc_m[k] = xc[k];
    }
    xc_p[j] += step;
    xc_m[j] -= step;
    curved_wall_map(0.0, xc_p, xp_p, &cdim);
    curved_wall_map(0.0, xc_m, xp_m, &cdim);
    for (int i = 0; i < cdim; ++i) {
      jac[i][j] = (xp_p[i] - xp_m[i]) / (2.0 * step);
    }
  }
  // row dir of the inverse: the cross product of the other two columns over the determinant
  int c1 = (dir + 1) % 3, c2 = (dir + 2) % 3;
  double row[3], mag = 0.0;
  for (int i = 0; i < 3; ++i) {
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    row[i] = jac[i1][c1] * jac[i2][c2] - jac[i2][c1] * jac[i1][c2];
    mag += row[i] * row[i];
  }
  mag = sqrt(mag);
  for (int i = 0; i < 3; ++i) {
    normal[i] = row[i] / mag;
  }
}

// On a mapped grid, at the Gauss-Legendre nodes of the faces of a wall, the exterior field direction
// of uniform evolved and external fields B_e and B_x is the unit vector along B_x + B_e', with
// B_e' the image of B_e in the wall of unit normal n (the frame of the node):
// B_e - 2 n (n . B_e) for a perfect electrical conductor, 2 n (n . B_e) - B_e for a symmetry
// plane. Without an external field that is the image of the field direction; without an evolved
// field it is the field direction itself. The lower edges are conductors, the upper ones symmetry
// planes.
static void
test_edge_wall(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, na = nb / 2;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &grid,
    .range = &local_ext,
    .nquad = 2,
    .ncurl = 3,
    .mapc2p = curved_wall_map,
    .ctx = &cdim,
  });
  struct gkyl_dg_node_geom *ng = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_calc_pkpm_bvar_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng,
    .use_gpu = false,
  };
  for (int d = 0; d < cdim; ++d) {
    inp.edge[d] = GKYL_DG_PKPM_BVAR_EDGE_PEC_WALL;
    inp.edge[d + cdim] = GKYL_DG_PKPM_BVAR_EDGE_SYM_WALL;
  }
  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&inp);

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *tot_em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar_edge = mkarr(3 * na, local_ext.volume);

  const double fields[3][2][3] = {
    {{0.7, -0.4, 0.5}, {0.3, 0.9, -0.6}}, // evolved and external
    {{0.7, -0.4, 0.5}, {0.0, 0.0, 0.0}}, // evolved alone
    {{0.0, 0.0, 0.0}, {0.3, 0.9, -0.6}} // external alone
  };
  double worst = 0.0, worst_image = 0.0, worst_same = 0.0, normal_spread = 0.0, worst_normal = 0.0;
  long num_checked = 0;
  for (int c = 0; c < 3; ++c) {
    const double *evolved = fields[c][0], *external = fields[c][1];
    double total[3], total_mag = 0.0;
    for (int k = 0; k < 3; ++k) {
      total[k] = evolved[k] + external[k];
      total_mag += total[k] * total[k];
    }
    total_mag = sqrt(total_mag);
    set_uniform_b(em, nb, evolved);
    set_uniform_b(tot_em, nb, total);
    gkyl_dg_calc_pkpm_bvar_advance(up, &local_ext, tot_em, bvar);
    gkyl_array_clear(bvar_edge, 0.0);
    gkyl_dg_calc_pkpm_bvar_edge(up, &local, em, tot_em, bvar, bvar_edge);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      for (int d = 0; d < cdim; ++d) {
        for (int edge = -1; edge <= 1; edge += 2) {
          if (iter.idx[d] != (edge < 0 ? local.lower[d] : local.upper[d])) {
            continue;
          }
          int idx_ghost[3];
          gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
          idx_ghost[d] += edge;
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          long loc_ghost = gkyl_range_idx(&local_ext, idx_ghost);
          const struct gkyl_gr_face_frame *frame = gkyl_dg_node_geom_face_frames(
            ng->face, ng->stride, ng->num_surf_nodes, d, edge < 0 ? loc : loc_ghost
          );
          const double *b_edge = gkyl_array_cfetch(bvar_edge, loc_ghost);
          int node_lower[3] = {0, 0, 0}, node_upper[3] = {0, 0, 0};
          for (int t = 0; t < cdim - 1; ++t) {
            node_upper[t] = 1;
          }
          struct gkyl_range node_range;
          gkyl_range_init(&node_range, cdim > 1 ? cdim - 1 : 1, node_lower, node_upper);
          struct gkyl_range_iter node_iter;
          gkyl_range_iter_init(&node_iter, &node_range);
          while (gkyl_range_iter_next(&node_iter)) {
            long i = gkyl_range_idx(&node_range, node_iter.idx);
            double z_face[3] = {0.0};
            for (int t = 0; t < cdim - 1; ++t) {
              z_face[t] = gkyl_gauss_ordinates_2[node_iter.idx[t]];
            }
            const double *normal = frame[i].norm;
            // the frame of the node is that of its position on the wall
            double xc[3] = {0.0}, cell_center[3], map_normal[3], along = 0.0;
            gkyl_rect_grid_cell_center(&grid, iter.idx, cell_center);
            xc[d] = edge < 0 ? grid.lower[d] : grid.upper[d];
            for (int t = 0, dt = 0; dt < cdim; ++dt) {
              if (dt != d) {
                xc[dt] = cell_center[dt] + 0.5 * grid.dx[dt] * z_face[t++];
              }
            }
            curved_wall_normal(cdim, d, xc, map_normal);
            for (int k = 0; k < 3; ++k) {
              along += normal[k] * map_normal[k];
            }
            for (int k = 0; k < 3; ++k) {
              worst_normal =
                fmax(worst_normal, fabs(normal[k] - (along < 0.0 ? -1.0 : 1.0) * map_normal[k]));
            }
            double evolved_normal = 0.0;
            for (int k = 0; k < 3; ++k) {
              evolved_normal += normal[k] * evolved[k];
              normal_spread = fmax(normal_spread, fabs(normal[k] - frame[0].norm[k]));
            }
            double expected[3], expected_mag = 0.0, image_b[3], b_normal = 0.0;
            for (int k = 0; k < 3; ++k) {
              double image = edge < 0 ? evolved[k] - 2.0 * normal[k] * evolved_normal :
                                        2.0 * normal[k] * evolved_normal - evolved[k];
              expected[k] = external[k] + image;
              expected_mag += expected[k] * expected[k];
              b_normal += normal[k] * total[k] / total_mag;
            }
            expected_mag = sqrt(expected_mag);
            for (int k = 0; k < 3; ++k) {
              double b = total[k] / total_mag;
              // the image of the field direction in the wall
              image_b[k] = edge < 0 ? b - 2.0 * normal[k] * b_normal : 2.0 * normal[k] * b_normal - b;
              double val = face_eval(cdim, &b_edge[k * na], z_face);
              worst = fmax(worst, fabs(val - expected[k] / expected_mag));
              if (c == 1) {
                worst_image = fmax(worst_image, fabs(val - image_b[k]));
              }
              if (c == 2) {
                worst_same = fmax(worst_same, fabs(val - b));
              }
            }
            num_checked += 1;
          }
        }
      }
    }
  }
  TEST_CHECK(num_checked > 0 && worst < 1e-13);
  TEST_MSG("%dx: %ld nodes, largest difference from the unit vector of B_x + B_e' %g", cdim, num_checked, worst);
  TEST_CHECK(worst_image < 1e-13 && worst_same < 1e-13);
  TEST_MSG("%dx: evolved alone %g from the image of b, external alone %g from b", cdim, worst_image, worst_same);
  // the normals of the nodes of a face differ on the map (a face of a 1x grid is one node), and
  // each is the normal of the wall at the position of its node
  TEST_CHECK(cdim == 1 || (normal_spread > 1e-3 && worst_normal < 0.1 * normal_spread));
  TEST_MSG(
    "%dx: normals of a face spread by %g, largest difference from the normal of the map %g", cdim,
    normal_spread, worst_normal
  );

  gkyl_array_release(em);
  gkyl_array_release(tot_em);
  gkyl_array_release(bvar);
  gkyl_array_release(bvar_edge);
  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
}

// The expansion of a cell, uniform along direction dir, through the values node_val of a field at
// the Gauss-Legendre nodes of a face of that direction (in row-major order of the directions
// across the face): its projection by the 2-point rule of the cell.
static void
uniform_cell_from_face(const struct gkyl_basis *basis, int dir, const double *node_val, double *coef)
{
  int cdim = basis->ndim, node_lower[3] = {0, 0, 0}, node_upper[3] = {0, 0, 0};
  for (int d = 0; d < cdim; ++d) {
    node_upper[d] = 1;
  }
  for (int m = 0; m < basis->num_basis; ++m) {
    coef[m] = 0.0;
  }
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    double z[3], modes[8];
    int face_node = 0;
    for (int d = 0; d < cdim; ++d) {
      z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      face_node = d == dir ? face_node : 2 * face_node + node_iter.idx[d];
    }
    basis->eval(z, modes);
    for (int m = 0; m < basis->num_basis; ++m) {
      coef[m] += modes[m] * node_val[face_node];
    }
  }
}

// On an edge with an exterior field direction the weak gradient of b takes the trace beyond the
// edge from that direction and does not read the ghost cell: on a mapped grid, with NaN in the
// ghost cells beyond those edges, it is the weak gradient of an updater without edges whose ghost
// cell has the exterior direction as its trace on the edge. The lower edge of the first direction
// has no exterior direction, and its ghost cell is read.
static void
test_grad_edge(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, na = nb / 2;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &grid,
    .range = &local_ext,
    .nquad = 2,
    .ncurl = 3,
    .mapc2p = curved_wall_map,
    .ctx = &cdim,
  });
  struct gkyl_dg_node_geom *ng = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_calc_pkpm_bvar_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng,
    .use_gpu = false,
  };
  struct gkyl_dg_calc_pkpm_bvar *up_ghost = gkyl_dg_calc_pkpm_bvar_inew(&inp);
  const enum gkyl_dg_pkpm_bvar_edge kinds[6] = {
    GKYL_DG_PKPM_BVAR_EDGE_NONE, GKYL_DG_PKPM_BVAR_EDGE_SKIN, GKYL_DG_PKPM_BVAR_EDGE_COPY,
    GKYL_DG_PKPM_BVAR_EDGE_GHOST, GKYL_DG_PKPM_BVAR_EDGE_PEC_WALL, GKYL_DG_PKPM_BVAR_EDGE_SYM_WALL
  };
  for (int d = 0; d < cdim; ++d) {
    inp.edge[d] = kinds[d];
    inp.edge[d + cdim] = kinds[3 + d];
  }
  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&inp);

  struct gkyl_array *bvar = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar_ghost = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar_edge = mkarr(3 * na, local_ext.volume);
  struct gkyl_array *grad = mkarr(cdim * 3 * nb, local_ext.volume);
  struct gkyl_array *grad_ghost = mkarr(cdim * 3 * nb, local_ext.volume);

  srand(53 + cdim);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *b_c = gkyl_array_fetch(bvar, loc), *b_edge = gkyl_array_fetch(bvar_edge, loc);
    for (int k = 0; k < 3 * nb; ++k) {
      b_c[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
    for (int k = 0; k < 3 * na; ++k) {
      b_edge[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
  }
  gkyl_array_copy(bvar_ghost, bvar);
  long num_edge_faces = 0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < cdim; ++d) {
      for (int edge = -1; edge <= 1; edge += 2) {
        if (iter.idx[d] != (edge < 0 ? local.lower[d] : local.upper[d]) ||
            inp.edge[edge < 0 ? d : d + cdim] == GKYL_DG_PKPM_BVAR_EDGE_NONE) {
          continue;
        }
        int idx_ghost[3];
        gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
        idx_ghost[d] += edge;
        long loc_ghost = gkyl_range_idx(&local_ext, idx_ghost);
        const double *b_edge = gkyl_array_cfetch(bvar_edge, loc_ghost);
        double *ghost_c = gkyl_array_fetch(bvar_ghost, loc_ghost);
        double *nan_c = gkyl_array_fetch(bvar, loc_ghost);
        for (int k = 0; k < 3; ++k) {
          double node_val[4];
          for (int i = 0; i < na; ++i) {
            // node i of the face, in row-major order of the directions across it
            double z_face[3] = {0.0};
            for (int t = 0; t < cdim - 1; ++t) {
              z_face[t] = gkyl_gauss_ordinates_2[(i >> (cdim - 2 - t)) & 1];
            }
            node_val[i] = face_eval(cdim, &b_edge[k * na], z_face);
          }
          uniform_cell_from_face(&basis, d, node_val, &ghost_c[k * nb]);
          for (int m = 0; m < nb; ++m) {
            nan_c[k * nb + m] = NAN;
          }
        }
        num_edge_faces += 1;
      }
    }
  }
  gkyl_dg_calc_pkpm_bvar_grad(up, &local, bvar, bvar_edge, grad);
  gkyl_dg_calc_pkpm_bvar_grad(up_ghost, &local, bvar_ghost, NULL, grad_ghost);
  double worst = 0.0, size = 0.0;
  bool finite = true;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *grad_c = gkyl_array_cfetch(grad, loc);
    const double *grad_ghost_c = gkyl_array_cfetch(grad_ghost, loc);
    for (int k = 0; k < cdim * 3 * nb; ++k) {
      finite = finite && isfinite(grad_c[k]);
      worst = fmax(worst, fabs(grad_c[k] - grad_ghost_c[k]));
      size = fmax(size, fabs(grad_ghost_c[k]));
    }
  }
  TEST_CHECK(num_edge_faces > 0 && finite && worst < 1.0e-13 * size);
  TEST_MSG("%dx: %ld edge faces, weak gradient off by %g of %g (finite: %d)", cdim, num_edge_faces, worst, size, finite);

  gkyl_array_release(grad_ghost);
  gkyl_array_release(grad);
  gkyl_array_release(bvar_edge);
  gkyl_array_release(bvar_ghost);
  gkyl_array_release(bvar);
  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_calc_pkpm_bvar_release(up_ghost);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
}

// On the lower edges (the boundary cell repeated) the exterior field direction is, at every point
// of the face, the field direction of the boundary cell on its opposite face; on the upper edges
// (a held field) it is that of the ghost cell on the face. The ghost cells beyond the lower edges
// hold no field direction. With through: on every edge (a field that continues through it) the
// exterior field direction is that of the boundary cell on the face, and no ghost cell holds one.
static void
test_edge_cells(int cdim, bool through)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, na = nb / 2;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &basis);
  struct gkyl_dg_calc_pkpm_bvar_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .node_geom = ng,
    .use_gpu = false,
  };
  for (int d = 0; d < cdim; ++d) {
    inp.edge[d] = through ? GKYL_DG_PKPM_BVAR_EDGE_SKIN : GKYL_DG_PKPM_BVAR_EDGE_COPY;
    inp.edge[d + cdim] = through ? GKYL_DG_PKPM_BVAR_EDGE_SKIN : GKYL_DG_PKPM_BVAR_EDGE_GHOST;
  }
  struct gkyl_dg_calc_pkpm_bvar *up = gkyl_dg_calc_pkpm_bvar_inew(&inp);

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar_edge = mkarr(3 * na, local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 8, 8, eval_em, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, em);
  gkyl_proj_on_basis_release(proj);
  gkyl_dg_calc_pkpm_bvar_advance(up, &local_ext, em, bvar);

  // expected values first: the ghost cells of the lower edges then lose their field direction
  const double points[2][2] = {{0.3, -0.7}, {-0.55, 0.9}};
  double worst = 0.0, size = 0.0;
  long num_checked = 0;
  for (int pass = 0; pass < 2; ++pass) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      for (int d = 0; d < cdim; ++d) {
        for (int edge = -1; edge <= 1; edge += 2) {
          if (iter.idx[d] != (edge < 0 ? local.lower[d] : local.upper[d])) {
            continue;
          }
          int idx_ghost[3];
          gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
          idx_ghost[d] += edge;
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          long loc_ghost = gkyl_range_idx(&local_ext, idx_ghost);
          if (pass == 0) {
            if (edge < 0 || through) {
              double *b_ghost = gkyl_array_fetch(bvar, loc_ghost);
              for (int k = 0; k < 3 * nb; ++k) {
                b_ghost[k] = NAN;
              }
            }
            continue;
          }
          const double *b_edge = gkyl_array_cfetch(bvar_edge, loc_ghost);
          for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < 3; ++k) {
              // lower edge: the boundary cell on its upper face; upper edge: the ghost cell on
              // its lower face; through: the boundary cell on the face of the edge
              const double *source = gkyl_array_cfetch(bvar, (edge < 0 || through) ? loc : loc_ghost);
              double z_dir = through ? (double)edge : (edge < 0 ? 1.0 : -1.0);
              double expected = cell_face_eval(&basis, d, z_dir, points[p], &source[k * nb]);
              double val = face_eval(cdim, &b_edge[k * na], points[p]);
              worst = fmax(worst, fabs(val - expected));
              size = fmax(size, fabs(expected));
            }
            num_checked += 1;
          }
        }
      }
    }
    if (pass == 0) {
      gkyl_array_clear(bvar_edge, 0.0);
      gkyl_dg_calc_pkpm_bvar_edge(up, &local, em, em, bvar, bvar_edge);
    }
  }
  TEST_CHECK(num_checked > 0 && size > 0.1 && worst < 1e-14);
  TEST_MSG("%dx: %ld points, largest difference %g of %g", cdim, num_checked, worst, size);

  gkyl_array_release(em);
  gkyl_array_release(bvar);
  gkyl_array_release(bvar_edge);
  gkyl_dg_calc_pkpm_bvar_release(up);
  gkyl_dg_node_geom_release(ng);
}

void test_edge_wall_1x() { test_edge_wall(1); }
void test_edge_wall_2x() { test_edge_wall(2); }
void test_edge_wall_3x() { test_edge_wall(3); }

void test_edge_copy_ghost_1x() { test_edge_cells(1, false); }
void test_edge_copy_ghost_2x() { test_edge_cells(2, false); }
void test_edge_copy_ghost_3x() { test_edge_cells(3, false); }

void test_edge_through_1x() { test_edge_cells(1, true); }
void test_edge_through_2x() { test_edge_cells(2, true); }
void test_edge_through_3x() { test_edge_cells(3, true); }

void test_grad_edge_1x() { test_grad_edge(1); }
void test_grad_edge_2x() { test_grad_edge(2); }
void test_grad_edge_3x() { test_grad_edge(3); }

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
  {"test_edge_wall_1x", test_edge_wall_1x},
  {"test_edge_wall_2x", test_edge_wall_2x},
  {"test_edge_wall_3x", test_edge_wall_3x},
  {"test_edge_copy_ghost_1x", test_edge_copy_ghost_1x},
  {"test_edge_copy_ghost_2x", test_edge_copy_ghost_2x},
  {"test_edge_copy_ghost_3x", test_edge_copy_ghost_3x},
  {"test_edge_through_1x", test_edge_through_1x},
  {"test_edge_through_2x", test_edge_through_2x},
  {"test_edge_through_3x", test_edge_through_3x},
  {"test_grad_edge_1x", test_grad_edge_1x},
  {"test_grad_edge_2x", test_grad_edge_2x},
  {"test_grad_edge_3x", test_grad_edge_3x},
  {NULL, NULL},
};
