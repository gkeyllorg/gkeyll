// Tests for the PKPM variables updater (gkyl_dg_calc_pkpm_vars).
//
// The source test uses inputs that are uniform in configuration space (only the cell-average
// / 0th orthonormal basis component is non-zero in each block): for a 1D p1 conf basis the
// orthonormal cell-average basis is psi_0 = 1/sqrt(2), so a field with physical value V is
// represented by setting component 0 to V*sqrt(2).
//
// Methods tested:
//   prim, grad_ln_n : the nodal quotients u = M/rho and grad(ln n) = grad(rho)/rho are the
//            weak divisions at p=1 (rho times the quotient, projected, is the numerator).
//   source : Lorentz force q/m (rho E + M x B) momentum source and M.E work.
//   diag : the pressure tensor, the heat flux and the pkpm variables of the output are the p=1
//            projections of their expressions in the coupling moments, b and the closures.
//   contra, dual, in_cell_grad : on a grid mapped by mapc2p, the components along the dual
//            vectors, the dual vectors and the gradients along the Cartesian directions take the
//            dual vectors of the geometry at the Gauss-Legendre nodes. On an edge with a flux
//            boundary condition the gradient takes the side beyond the edge from the boundary cell.
//
#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

// The weak gradient: the in-cell gradient with the whole jump of every face lifted into the cell.
static void
weak_grad(
  struct gkyl_dg_calc_pkpm_vars *vars, const struct gkyl_range *range, const struct gkyl_array *q,
  struct gkyl_array *grad
)
{
  struct gkyl_array *blend = gkyl_array_new(GKYL_DOUBLE, 3, grad->size);
  gkyl_array_clear(blend, 1.0);
  gkyl_dg_calc_pkpm_vars_in_cell_grad(vars, range, blend, q, true, grad);
  gkyl_array_release(blend);
}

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

// Set the cell-average (physical) value of block `blk` (each block has
// `nb` basis components) to `val` for *every* cell.  For a 1D p1 orthonormal
// basis psi_0 = 1/sqrt(2), so component 0 must hold val*sqrt(2).
static void
set_const_block(struct gkyl_array *arr, int blk, int nb, double val)
{
  gkyl_array_shiftc(arr, val * sqrt(2.0), blk * nb);
}

// Smooth positive state [rho, rho ux, rho uy, rho uz, E] for the quotient test.
static void
eval_quot_fluid(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xn[0], y = cdim > 1 ? xn[1] : 0.3, z = cdim > 2 ? xn[2] : -0.2;
  double rho = 1.5 + 0.6 * sin(2.0 * x) * cos(y) + 0.3 * cos(3.0 * z);
  fout[0] = rho;
  fout[1] = rho * (0.4 + 0.5 * cos(x + y));
  fout[2] = 0.7 * sin(y - z) + 0.2 * x;
  fout[3] = -0.3 + 0.4 * x * y;
  fout[4] = 3.0 + rho;
}

// The nodal quotients are the weak divisions at p=1: for a non-uniform positive rho the p=1
// projection of rho times the quotient reproduces the numerator, rho u = M (the flow of the
// primitive variables) and rho grad(ln n) = grad(rho) (the weak gradient of rho).
static void
test_quotients(int cdim)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &cbasis);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_inew(&(struct gkyl_dg_calc_pkpm_vars_inp){
      .conf_grid = &grid,
      .conf_basis = &cbasis,
      .node_geom = ng,
      .use_gpu = false,
    });

  struct gkyl_array *fluid = mkarr(5 * nb, local_ext.volume), *u = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *xi = mkarr(3 * nb, local_ext.volume), *rho3 = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *grad_rho = mkarr(cdim * 3 * nb, local_ext.volume),
                    *gln = mkarr(cdim * nb, local_ext.volume);
  struct gkyl_array *prod = mkarr(nb, local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &cbasis, 4, 5, eval_quot_fluid, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, fluid);
  gkyl_proj_on_basis_release(proj);

  int num_null = gkyl_dg_calc_pkpm_vars_prim(up, &local_ext, fluid, u, xi);
  TEST_CHECK(num_null == 0);
  gkyl_array_clear(rho3, 0.0);
  gkyl_array_set_offset(rho3, 1.0, fluid, 0);
  gkyl_array_clear(grad_rho, 0.0);
  weak_grad(up, &local, rho3, grad_rho);
  num_null = gkyl_dg_calc_pkpm_vars_grad_ln_n(up, &local, fluid, grad_rho, gln);
  TEST_CHECK(num_null == 0);

  double err_u = 0.0, max_m = 0.0, err_g = 0.0, max_g = 0.0;
  struct gkyl_range_iter iter;
  for (int i = 0; i < 3 + cdim; ++i) {
    // rho (block 0 of the fluid) times u_i or grad(ln n)_d, projected onto p=1
    if (i < 3) {
      gkyl_dg_mul_op_range(&cbasis, 0, prod, 0, fluid, i, u, &local);
    } else {
      gkyl_dg_mul_op_range(&cbasis, 0, prod, 0, fluid, i - 3, gln, &local);
    }
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      const double *pr = gkyl_array_cfetch(prod, loc);
      const double *num = i < 3 ?
                            (const double *)gkyl_array_cfetch(fluid, loc) + (1 + i) * nb :
                            (const double *)gkyl_array_cfetch(grad_rho, loc) + (i - 3) * 3 * nb;
      for (int k = 0; k < nb; ++k) {
        if (i < 3) {
          err_u = fmax(err_u, fabs(pr[k] - num[k]));
          max_m = fmax(max_m, fabs(num[k]));
        } else {
          err_g = fmax(err_g, fabs(pr[k] - num[k]));
          max_g = fmax(max_g, fabs(num[k]));
        }
      }
    }
  }
  TEST_CHECK(err_u < 1e-14 * max_m);
  TEST_MSG("cdim=%d: rho u - M = %g (|M| %g)", cdim, err_u, max_m);
  TEST_CHECK(max_g > 0.0 && err_g < 1e-14 * max_g);
  TEST_MSG("cdim=%d: rho grad(ln n) - grad(rho) = %g (|grad rho| %g)", cdim, err_g, max_g);

  gkyl_array_release(prod);
  gkyl_array_release(gln);
  gkyl_array_release(grad_rho);
  gkyl_array_release(rho3);
  gkyl_array_release(xi);
  gkyl_array_release(u);
  gkyl_array_release(fluid);
  gkyl_dg_calc_pkpm_vars_release(up);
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

// The components of a vector along the dual vectors of a mapped grid: at every Gauss-Legendre
// node of a cell the expansions of gkyl_dg_calc_pkpm_vars_contra take the value of the dual
// vector of the geometry at that node contracted with the vector there, and the expansions of
// gkyl_dg_calc_pkpm_vars_dual the components of the dual vector itself.
static void
test_contra(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis;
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
    .conf_basis = &cbasis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_inew(&(struct gkyl_dg_calc_pkpm_vars_inp){
      .conf_grid = &grid,
      .conf_basis = &cbasis,
      .node_geom = ng,
      .use_gpu = false,
    });

  struct gkyl_array *vec = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *vec_contra = mkarr(cdim * nb, local_ext.volume);
  srand(17 + cdim);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *v = gkyl_array_fetch(vec, gkyl_range_idx(&local_ext, iter.idx));
    for (int k = 0; k < 3 * nb; ++k) {
      v[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
  }
  gkyl_dg_calc_pkpm_vars_contra(up, &local, vec, vec_contra);
  struct gkyl_array *dual = mkarr(cdim * 3 * nb, local_ext.volume);
  gkyl_dg_calc_pkpm_vars_dual(up, &local, dual);

  long num_nodes = dgg->vol_quad_range.volume;
  TEST_CHECK(num_nodes == nb);
  double err = 0.0, err_dual = 0.0, dual_spread = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *v = gkyl_array_cfetch(vec, loc), *vc = gkyl_array_cfetch(vec_contra, loc);
    const double *dual_c = gkyl_array_cfetch(dual, loc);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long n = 0; n < num_nodes; ++n) {
      const double *eta = &dgg->vol_ords[cdim * n];
      double v_node[3];
      for (int i = 0; i < 3; ++i) {
        v_node[i] = cbasis.eval_expand(eta, &v[i * nb]);
      }
      for (int a = 0; a < cdim; ++a) {
        double ref = 0.0;
        for (int i = 0; i < 3; ++i) {
          ref += vg[n].dual[a].x[i] * v_node[i];
          double dual_node = cbasis.eval_expand(eta, &dual_c[(3 * a + i) * nb]);
          err_dual = fmax(err_dual, fabs(dual_node - vg[n].dual[a].x[i]));
        }
        err = fmax(err, fabs(cbasis.eval_expand(eta, &vc[a * nb]) - ref));
        dual_spread = fmax(dual_spread, fabs(vg[n].dual[a].x[a] - vg[0].dual[a].x[a]));
      }
    }
  }
  TEST_CHECK(dual_spread > 1.0e-3);
  TEST_CHECK(err < 1.0e-13);
  TEST_MSG("%dx: components along the dual vectors off by %g at the nodes", cdim, err);
  TEST_CHECK(err_dual < 1.0e-13);
  TEST_MSG("%dx: dual vectors off by %g at the nodes", cdim, err_dual);

  gkyl_array_release(dual);
  gkyl_array_release(vec_contra);
  gkyl_array_release(vec);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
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

// The gradient on a mapped grid: at every Gauss-Legendre node of a cell the expansions of
// gkyl_dg_calc_pkpm_vars_in_cell_grad take the gradients along the grid contracted with the dual
// vectors of the geometry at that node, d q_j / d x_i = sum_a e^a_i d_a q_j. For a continuous
// field that is a p=1 expansion in the coordinates of the grid, the gradients along the grid are
// its derivatives; for any field and any blend they are the gradients of the updater on the
// grid without the map.
static void
test_grad_map(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis;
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
    .conf_basis = &cbasis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  struct gkyl_dg_node_geom *ng_grid = identity_node_geom(&grid, &local_ext, &cbasis);
  struct gkyl_dg_calc_pkpm_vars_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &cbasis,
    .node_geom = ng,
    .use_gpu = false,
  };
  struct gkyl_dg_calc_pkpm_vars *up = gkyl_dg_calc_pkpm_vars_inew(&inp);
  inp.node_geom = ng_grid;
  struct gkyl_dg_calc_pkpm_vars *up_grid = gkyl_dg_calc_pkpm_vars_inew(&inp);

  struct gkyl_array *q = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *blend = mkarr(3, local_ext.volume);
  struct gkyl_array *grad = mkarr(cdim * 3 * nb, local_ext.volume);
  struct gkyl_array *grad_grid = mkarr(cdim * 3 * nb, local_ext.volume);
  long num_nodes = dgg->vol_quad_range.volume;
  TEST_CHECK(num_nodes == nb);

  // The continuous field: the jumps vanish, so the blend does not enter.
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &cbasis, 2, 3, eval_multilinear, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, q);
  gkyl_proj_on_basis_release(proj);
  gkyl_array_clear(blend, 0.3);
  gkyl_dg_calc_pkpm_vars_in_cell_grad(up, &local, blend, q, true, grad);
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
          double val = cbasis.eval_expand(eta, &grad_c[(3 * i + j) * nb]);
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
  TEST_MSG("%dx: gradient of the continuous field off by %g of %g", cdim, err_lin, size_lin);

  // Any field and any blend.
  srand(29 + cdim);
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *q_c = gkyl_array_fetch(q, loc), *blend_c = gkyl_array_fetch(blend, loc);
    for (int k = 0; k < 3 * nb; ++k) {
      q_c[k] = 2.0 * rand() / RAND_MAX - 1.0;
    }
    for (int d = 0; d < 3; ++d) {
      blend_c[d] = 1.0 * rand() / RAND_MAX;
    }
  }
  gkyl_dg_calc_pkpm_vars_in_cell_grad(up, &local, blend, q, true, grad);
  gkyl_dg_calc_pkpm_vars_in_cell_grad(up_grid, &local, blend, q, true, grad_grid);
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
            ref += vg[n].dual[a].x[i] * cbasis.eval_expand(eta, &grad_grid_c[(3 * a + j) * nb]);
          }
          double val = cbasis.eval_expand(eta, &grad_c[(3 * i + j) * nb]);
          err_any = fmax(err_any, fabs(val - ref));
          size_any = fmax(size_any, fabs(ref));
        }
      }
    }
  }
  TEST_CHECK(err_any < 1.0e-12 * size_any);
  TEST_MSG("%dx: gradient of the random field off by %g of %g", cdim, err_any, size_any);

  gkyl_array_release(grad_grid);
  gkyl_array_release(grad);
  gkyl_array_release(blend);
  gkyl_array_release(q);
  gkyl_dg_calc_pkpm_vars_release(up_grid);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_dg_node_geom_release(ng_grid);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
}

void
test_grad_map_1x()
{
  test_grad_map(1);
}

void
test_grad_map_2x()
{
  test_grad_map(2);
}

void
test_grad_map_3x()
{
  test_grad_map(3);
}

// A map whose edges are curved: the normal of an edge differs from node to node of a face.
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

// Set every cell of the extended range outside the range to NaN.
static void
ghost_nan(const struct gkyl_range *local, const struct gkyl_range *local_ext, struct gkyl_array *arr)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    bool inside = true;
    for (int d = 0; d < local->ndim; ++d) {
      inside = inside && iter.idx[d] >= local->lower[d] && iter.idx[d] <= local->upper[d];
    }
    if (!inside) {
      double *arr_c = gkyl_array_fetch(arr, gkyl_range_idx(local_ext, iter.idx));
      for (int k = 0; k < (int)arr->ncomp; ++k) {
        arr_c[k] = NAN;
      }
    }
  }
}

// On an edge with a flux boundary condition the gradient takes the side beyond the edge from the
// boundary cell and does not read the ghost cell: on a mapped grid whose edges are curved, with
// NaN in the ghost cells, it is the gradient of an updater without edge conditions whose ghost
// cell has on the edge, at the Gauss-Legendre nodes of the face, the trace of the boundary cell
// on its opposite face (copy), its trace on the edge (absorbing, reflecting), and for a vector at
// a reflecting wall the image q - 2 n (n . q) in the wall of unit normal n (the frame of the
// node). Each edge takes each condition in turn, for a vector and for three scalars.
static void
test_grad_edge(int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 4, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis, num_face_nodes = nb / 2;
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
    .conf_basis = &cbasis,
    .range = &local_ext,
    .dg_geom = dgg,
  });
  TEST_CHECK(ng->num_surf_nodes == num_face_nodes);
  struct gkyl_dg_calc_pkpm_vars_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &cbasis,
    .node_geom = ng,
    .use_gpu = false,
  };
  struct gkyl_dg_calc_pkpm_vars *up_ghost = gkyl_dg_calc_pkpm_vars_inew(&inp);

  struct gkyl_array *q = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *q_ghost = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *blend = mkarr(3, local_ext.volume);
  struct gkyl_array *grad = mkarr(cdim * 3 * nb, local_ext.volume);
  struct gkyl_array *grad_ghost = mkarr(cdim * 3 * nb, local_ext.volume);

  const enum gkyl_dg_fluid_flux_bc kinds[3] = {
    GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_ABSORB, GKYL_DG_FLUID_FLUX_BC_REFLECT
  };
  double worst = 0.0, size = 0.0, normal_spread = 0.0, image_size = 0.0;
  bool finite = true;
  srand(41 + cdim);
  for (int pattern = 0; pattern < 3; ++pattern) {
    for (int d = 0; d < cdim; ++d) {
      inp.bc[d] = kinds[(d + pattern) % 3];
      inp.bc[d + cdim] = kinds[(d + pattern + 1) % 3];
    }
    struct gkyl_dg_calc_pkpm_vars *up = gkyl_dg_calc_pkpm_vars_inew(&inp);
    for (int is_vector = 0; is_vector < 2; ++is_vector) {
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        double *q_c = gkyl_array_fetch(q, loc), *blend_c = gkyl_array_fetch(blend, loc);
        for (int k = 0; k < 3 * nb; ++k) {
          q_c[k] = 2.0 * rand() / RAND_MAX - 1.0;
        }
        for (int d = 0; d < 3; ++d) {
          blend_c[d] = 1.0 * rand() / RAND_MAX;
        }
      }
      gkyl_array_copy(q_ghost, q);
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const double *q_c = gkyl_array_cfetch(q, loc);
        for (int d = 0; d < cdim; ++d) {
          for (int edge = -1; edge <= 1; edge += 2) {
            if (iter.idx[d] != (edge < 0 ? local.lower[d] : local.upper[d])) {
              continue;
            }
            enum gkyl_dg_fluid_flux_bc bc = inp.bc[edge < 0 ? d : d + cdim];
            int idx_ghost[3];
            gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
            idx_ghost[d] += edge;
            long loc_ghost = gkyl_range_idx(&local_ext, idx_ghost);
            const struct gkyl_gr_face_frame *frame = gkyl_dg_node_geom_face_frames(
              ng->face, ng->stride, ng->num_surf_nodes, d, edge < 0 ? loc : loc_ghost
            );
            // the boundary cell is traced on the edge, and for a copy on its opposite face
            double z_edge = edge < 0 ? -1.0 : 1.0;
            double z_trace = bc == GKYL_DG_FLUID_FLUX_BC_COPY ? -z_edge : z_edge;
            double node_val[3][4];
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
              double z_face[3] = {0.0}, val[3], along = 0.0;
              for (int t = 0; t < cdim - 1; ++t) {
                z_face[t] = gkyl_gauss_ordinates_2[node_iter.idx[t]];
              }
              const double *normal = frame[i].norm;
              for (int k = 0; k < 3; ++k) {
                val[k] = cell_face_eval(&cbasis, d, z_trace, z_face, &q_c[k * nb]);
                along += normal[k] * val[k];
                normal_spread = fmax(normal_spread, fabs(normal[k] - frame[0].norm[k]));
              }
              bool image = is_vector && bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
              for (int k = 0; k < 3; ++k) {
                node_val[k][i] = image ? val[k] - 2.0 * normal[k] * along : val[k];
                image_size = fmax(image_size, fabs(node_val[k][i] - val[k]));
              }
            }
            double *ghost_c = gkyl_array_fetch(q_ghost, loc_ghost);
            for (int k = 0; k < 3; ++k) {
              uniform_cell_from_face(&cbasis, d, node_val[k], &ghost_c[k * nb]);
            }
          }
        }
      }
      ghost_nan(&local, &local_ext, q);
      gkyl_dg_calc_pkpm_vars_in_cell_grad(up, &local, blend, q, is_vector, grad);
      gkyl_dg_calc_pkpm_vars_in_cell_grad(up_ghost, &local, blend, q_ghost, is_vector, grad_ghost);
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
    }
    gkyl_dg_calc_pkpm_vars_release(up);
  }
  TEST_CHECK(finite && worst < 1.0e-13 * size);
  TEST_MSG(
    "%dx: gradient with edge conditions off by %g of %g (finite: %d)", cdim, worst, size, finite
  );
  // the image changes the flow, and the normals of the nodes of a face differ on the map (a face
  // of a 1x grid is one node)
  TEST_CHECK(image_size > 0.1 && (cdim == 1 || normal_spread > 1.0e-3));
  TEST_MSG(
    "%dx: image changes the vector by %g, normals differ by %g", cdim, image_size, normal_spread
  );

  gkyl_array_release(grad_ghost);
  gkyl_array_release(grad);
  gkyl_array_release(blend);
  gkyl_array_release(q_ghost);
  gkyl_array_release(q);
  gkyl_dg_calc_pkpm_vars_release(up_ghost);
  gkyl_dg_node_geom_release(ng);
  gkyl_dg_geom_release(dgg);
}

void
test_grad_edge_1x()
{
  test_grad_edge(1);
}

void
test_grad_edge_2x()
{
  test_grad_edge(2);
}

void
test_grad_edge_3x()
{
  test_grad_edge(3);
}

void
test_contra_1x()
{
  test_contra(1);
}

void
test_contra_2x()
{
  test_contra(2);
}

void
test_contra_3x()
{
  test_contra(3);
}

void
test_quotients_1x()
{
  test_quotients(1);
}
void
test_quotients_2x()
{
  test_quotients(2);
}
void
test_quotients_3x()
{
  test_quotients(3);
}

void
test_source_1x_p1()
{
  int poly_order = 1;
  double lower[] = {-1.0}, upper[] = {1.0};
  int cells[] = {6};
  int cdim = 1;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  int nb = cbasis.num_basis;

  int ghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &cbasis);

  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_inew(&(struct gkyl_dg_calc_pkpm_vars_inp){
      .conf_grid = &grid,
      .conf_basis = &cbasis,
      .node_geom = ng,
      .use_gpu = false,
    });

  // qmem = q/m*[Ex,Ey,Ez,Bx,By,Bz,phi,psi] (8 blocks).
  struct gkyl_array *qmem = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *euler = mkarr(5 * nb, local_ext.volume);
  struct gkyl_array *rhs = mkarr(5 * nb, local_ext.volume);
  struct gkyl_array *omega_p_sq = mkarr(1, local_ext.volume);
  struct gkyl_array *cflrate = mkarr(1, local_ext.volume);

  // Choose B along z only, E along x only, so source = rho*E + rhou x B.
  double rho = 3.0, energy = 10.0;
  double Ex = 2.0, Ey = 0.0, Ez = 0.0;
  double Bx = 0.0, By = 0.0, Bz = 5.0;
  double rhoux = 1.0, rhouy = 4.0, rhouz = -2.0;

  gkyl_array_clear(qmem, 0.0);
  set_const_block(qmem, 0, nb, Ex);
  set_const_block(qmem, 1, nb, Ey);
  set_const_block(qmem, 2, nb, Ez);
  set_const_block(qmem, 3, nb, Bx);
  set_const_block(qmem, 4, nb, By);
  set_const_block(qmem, 5, nb, Bz);

  gkyl_array_clear(euler, 0.0);
  set_const_block(euler, 0, nb, rho);
  set_const_block(euler, 1, nb, rhoux);
  set_const_block(euler, 2, nb, rhouy);
  set_const_block(euler, 3, nb, rhouz);
  set_const_block(euler, 4, nb, energy);

  // Plasma frequency below the rate of the force; the CFL rate starts below both.
  double omega_p = 2.0;
  gkyl_array_clear(omega_p_sq, omega_p * omega_p);
  gkyl_array_clear(cflrate, 1.0);
  gkyl_array_clear(rhs, 0.0);
  gkyl_dg_calc_pkpm_vars_source(up, &local, qmem, omega_p_sq, euler, cflrate, rhs);

  // Expected Lorentz-force cell-average source:
  //   out_x = rho*Ex + (rhouy*Bz - rhouz*By)
  //   out_y = rho*Ey + (rhouz*Bx - rhoux*Bz)
  //   out_z = rho*Ez + (rhoux*By - rhouy*Bx)
  double sx = rho * Ex + (rhouy * Bz - rhouz * By);
  double sy = rho * Ey + (rhouz * Bx - rhoux * Bz);
  double sz = rho * Ez + (rhoux * By - rhouy * Bx);
  double sE = rhoux * Ex + rhouy * Ey + rhouz * Ez; // energy source M.E
  double s2 = sqrt(2.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *o = gkyl_array_cfetch(rhs, loc);
    TEST_CHECK(gkyl_compare(o[0 * nb], 0.0, 1e-12));
    TEST_CHECK(gkyl_compare(o[1 * nb] / s2, sx, 1e-12));
    TEST_CHECK(gkyl_compare(o[2 * nb] / s2, sy, 1e-12));
    TEST_CHECK(gkyl_compare(o[3 * nb] / s2, sz, 1e-12));
    TEST_CHECK(gkyl_compare(o[4 * nb] / s2, sE, 1e-12));
  }

  // Rate of the source: the larger of omega_p + |q/m B| and sqrt(2 |f|^2/(rho e)), and the CFL
  // rate is raised to it only where it is larger.
  double e_int = energy - 0.5 * (rhoux * rhoux + rhouy * rhouy + rhouz * rhouz) / rho;
  double rate_accel = sqrt(2.0 * (sx * sx + sy * sy + sz * sz) / (rho * e_int));
  double rate_freq = omega_p + sqrt(Bx * Bx + By * By + Bz * Bz);
  TEST_CHECK(rate_accel > rate_freq);
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *c = gkyl_array_cfetch(cflrate, loc);
    TEST_CHECK(gkyl_compare(c[0], rate_accel, 1e-12));
  }
  omega_p = 7.0;
  gkyl_array_clear(omega_p_sq, omega_p * omega_p);
  gkyl_array_clear(cflrate, 1.0);
  gkyl_dg_calc_pkpm_vars_source(up, &local, qmem, omega_p_sq, euler, cflrate, rhs);
  rate_freq = omega_p + sqrt(Bx * Bx + By * By + Bz * Bz);
  TEST_CHECK(rate_freq > rate_accel);
  gkyl_array_clear(cflrate, 100.0);
  gkyl_range_iter_init(&iter, &local);
  gkyl_range_iter_next(&iter);
  double *c_first = gkyl_array_fetch(cflrate, gkyl_range_idx(&local, iter.idx));
  c_first[0] = 1.0;
  gkyl_dg_calc_pkpm_vars_source(up, &local, qmem, omega_p_sq, euler, cflrate, rhs);
  gkyl_range_iter_init(&iter, &local);
  bool is_first = true;
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *c = gkyl_array_cfetch(cflrate, loc);
    TEST_CHECK(gkyl_compare(c[0], is_first ? rate_freq : 100.0, 1e-12));
    is_first = false;
  }

  gkyl_array_release(cflrate);
  gkyl_array_release(omega_p_sq);
  gkyl_array_release(rhs);
  gkyl_array_release(euler);
  gkyl_array_release(qmem);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_dg_node_geom_release(ng);
}

// Coefficients of an arbitrary p=1 expansion in every block of every cell.
static void
fill_expansions(struct gkyl_array *arr, double shift)
{
  for (long loc = 0; loc < arr->size; ++loc) {
    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      d[k] = 0.3 + 0.5 * sin(shift + 1.7 * k + 0.37 * loc);
    }
  }
}

// The diagnostic arrays are the p=1 projections of the pressure tensor and heat flux of the fluid
// equations, P_ij = (p_par - p_perp) b_i b_j + p_perp delta_ij + s_i b_j + b_i s_j and
// q_i = b_i (q_par + 2 q_perp)/2 + r_i, and of the variables [u, xi^2 theta, xi alpha_0, div b,
// bb:grad u, xi^2 theta div b, xi, c]: the updater against a Gauss-Legendre projection of the same
// expressions (three nodes per direction integrate a product of four p=1 factors exactly).
static void
test_diag(int cdim)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {3, 2, 2}, ghost[3] = {0, 0, 0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_dg_node_geom *ng = identity_node_geom(&grid, &local_ext, &cbasis);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_inew(&(struct gkyl_dg_calc_pkpm_vars_inp){
      .conf_grid = &grid,
      .conf_basis = &cbasis,
      .node_geom = ng,
      .use_gpu = false,
    });

  long vol = local_ext.volume;
  struct gkyl_array *moms = mkarr(10 * nb, vol), *bvar = mkarr(3 * nb, vol);
  struct gkyl_array *grad_b = mkarr(cdim * 3 * nb, vol), *flow = mkarr(3 * nb, vol);
  struct gkyl_array *grad_u = mkarr(cdim * 3 * nb, vol), *theta = mkarr(nb, vol);
  struct gkyl_array *alpha_0 = mkarr(nb, vol), *xi = mkarr(3 * nb, vol), *c_h = mkarr(nb, vol);
  struct gkyl_array *prim_io = mkarr(9 * nb, vol), *vars_io = mkarr(10 * nb, vol);
  fill_expansions(moms, 0.1);
  fill_expansions(bvar, 0.2);
  fill_expansions(grad_b, 0.3);
  fill_expansions(flow, 0.4);
  fill_expansions(grad_u, 0.5);
  fill_expansions(theta, 0.6);
  fill_expansions(alpha_0, 0.7);
  fill_expansions(xi, 0.8);
  fill_expansions(c_h, 0.9);

  gkyl_dg_calc_pkpm_vars_diag(
    up, &local, moms, bvar, grad_b, flow, grad_u, theta, alpha_0, xi, c_h, prim_io, vars_io
  );

  static const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  const double *ordinates = gkyl_gauss_ordinates[3], *weights = gkyl_gauss_weights[3];
  int num_quad = cdim == 1 ? 3 : (cdim == 2 ? 9 : 27);
  double err_prim = 0.0, err_vars = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *moms_c = gkyl_array_cfetch(moms, loc), *bvar_c = gkyl_array_cfetch(bvar, loc);
    const double *grad_b_c = gkyl_array_cfetch(grad_b, loc), *flow_c = gkyl_array_cfetch(flow, loc);
    const double *grad_u_c = gkyl_array_cfetch(grad_u, loc),
                 *theta_c = gkyl_array_cfetch(theta, loc);
    const double *alpha_c = gkyl_array_cfetch(alpha_0, loc), *xi_c = gkyl_array_cfetch(xi, loc);
    const double *c_h_c = gkyl_array_cfetch(c_h, loc);
    double ref_prim[9 * 8] = {0.0}, ref_vars[10 * 8] = {0.0};
    for (int quad = 0; quad < num_quad; ++quad) {
      double node[3], wgt = 1.0, basis_at_node[8];
      for (int d = 0, rem = quad; d < cdim; ++d, rem /= 3) {
        node[d] = ordinates[rem % 3];
        wgt *= weights[rem % 3];
      }
      cbasis.eval(node, basis_at_node);
      double mq[10], bq[3], uq[3], div_b = 0.0, bb_grad_u = 0.0;
      for (int c = 0; c < 10; ++c) {
        mq[c] = cbasis.eval_expand(node, moms_c + c * nb);
      }
      for (int i = 0; i < 3; ++i) {
        bq[i] = cbasis.eval_expand(node, bvar_c + i * nb);
        uq[i] = cbasis.eval_expand(node, flow_c + i * nb);
      }
      for (int d = 0; d < cdim; ++d) {
        div_b += cbasis.eval_expand(node, grad_b_c + (d * 3 + d) * nb);
        for (int j = 0; j < 3; ++j) {
          bb_grad_u += bq[d] * bq[j] * cbasis.eval_expand(node, grad_u_c + (d * 3 + j) * nb);
        }
      }
      double ppar = mq[0], pperp = mq[1], qpar = mq[2], qperp = mq[3];
      const double *sq = mq + 4, *rq = mq + 7;
      double prim[9], vars[10];
      for (int c = 0; c < 6; ++c) {
        int i = ij[c][0], j = ij[c][1];
        prim[c] =
          (ppar - pperp) * bq[i] * bq[j] + (i == j ? pperp : 0.0) + sq[i] * bq[j] + bq[i] * sq[j];
      }
      for (int i = 0; i < 3; ++i) {
        prim[6 + i] = bq[i] * (0.5 * qpar + qperp) + rq[i];
        vars[i] = uq[i];
      }
      double xi_1 = cbasis.eval_expand(node, xi_c), xi_sq = cbasis.eval_expand(node, xi_c + nb);
      double tperp = xi_sq * cbasis.eval_expand(node, theta_c);
      vars[3] = tperp;
      vars[4] = xi_1 * cbasis.eval_expand(node, alpha_c);
      vars[5] = div_b;
      vars[6] = bb_grad_u;
      vars[7] = tperp * div_b;
      vars[8] = xi_1;
      vars[9] = cbasis.eval_expand(node, c_h_c);
      for (int k = 0; k < nb; ++k) {
        for (int c = 0; c < 9; ++c) {
          ref_prim[c * nb + k] += wgt * basis_at_node[k] * prim[c];
        }
        for (int c = 0; c < 10; ++c) {
          ref_vars[c * nb + k] += wgt * basis_at_node[k] * vars[c];
        }
      }
    }
    const double *out_prim = gkyl_array_cfetch(prim_io, loc);
    const double *out_vars = gkyl_array_cfetch(vars_io, loc);
    for (int k = 0; k < 9 * nb; ++k) {
      err_prim = fmax(err_prim, fabs(out_prim[k] - ref_prim[k]));
    }
    for (int k = 0; k < 10 * nb; ++k) {
      err_vars = fmax(err_vars, fabs(out_vars[k] - ref_vars[k]));
    }
  }
  TEST_CHECK(err_prim < 1e-13);
  TEST_MSG("cdim=%d: pressure tensor and heat flux against the projection: %g", cdim, err_prim);
  TEST_CHECK(err_vars < 1e-13);
  TEST_MSG("cdim=%d: pkpm variables against the projection: %g", cdim, err_vars);

  gkyl_array_release(vars_io);
  gkyl_array_release(prim_io);
  gkyl_array_release(c_h);
  gkyl_array_release(xi);
  gkyl_array_release(alpha_0);
  gkyl_array_release(theta);
  gkyl_array_release(grad_u);
  gkyl_array_release(flow);
  gkyl_array_release(grad_b);
  gkyl_array_release(bvar);
  gkyl_array_release(moms);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_dg_node_geom_release(ng);
}

void
test_diag_1x()
{
  test_diag(1);
}
void
test_diag_2x()
{
  test_diag(2);
}
void
test_diag_3x()
{
  test_diag(3);
}

TEST_LIST = {
  {"test_quotients_1x", test_quotients_1x},
  {"test_quotients_2x", test_quotients_2x},
  {"test_quotients_3x", test_quotients_3x},
  {"source_1x_p1", test_source_1x_p1},
  {"test_diag_1x", test_diag_1x},
  {"test_diag_2x", test_diag_2x},
  {"test_diag_3x", test_diag_3x},
  {"test_contra_1x", test_contra_1x},
  {"test_contra_2x", test_contra_2x},
  {"test_contra_3x", test_contra_3x},
  {"test_grad_map_1x", test_grad_map_1x},
  {"test_grad_map_2x", test_grad_map_2x},
  {"test_grad_map_3x", test_grad_map_3x},
  {"test_grad_edge_1x", test_grad_edge_1x},
  {"test_grad_edge_2x", test_grad_edge_2x},
  {"test_grad_edge_3x", test_grad_edge_3x},
  {NULL, NULL}
};
