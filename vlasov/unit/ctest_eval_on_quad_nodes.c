// Tests of gkyl_eval_on_quad_nodes: the values of a function at the Gauss-Legendre points of
// each cell.
//   - points: the values are those of the function at the (p+1)^ndim points of each cell in
//     row-major order (the last direction fastest), value after value at each point, at the time
//     given, in 1x, 2x and 3x at p = 1 and in 2x at p = 2, on a sub-range of the array;
//   - mapped: with a map from computational to physical coordinates the function is evaluated at
//     the mapped points;
//   - projection: at p = 1 the values are those at the points of the expansion that
//     gkyl_proj_on_basis gives with p + 1 points per direction, to round-off.
#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_eval_on_quad_nodes.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

// Two values of a function of position and time ([cdim] in ctx).
static void
eval_func(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xn[0], y = cdim > 1 ? xn[1] : 0.3, z = cdim > 2 ? xn[2] : -0.2;
  fout[0] = (1.0 + 0.5 * t) * sin(1.3 * x) * cos(0.7 * y) + 0.2 * z * z;
  fout[1] = exp(0.3 * x - 0.2 * y) + t * z;
}

// Stretched physical coordinates.
static void
map_c2p(const double *xcomp, double *xphys, void *ctx)
{
  int cdim = *(int *)ctx;
  for (int d = 0; d < cdim; ++d) {
    xphys[d] = xcomp[d] + 0.1 * (d + 1) * xcomp[d] * xcomp[d];
  }
}

// Largest difference between the samples and the function at the points of each cell, computed
// here from the cell centers (to round-off: the coordinates are computed twice); the cells outside
// the range keep the value they had.
static void
test_points(int cdim, int poly_order, bool mapped)
{
  double lower[3] = {-1.0, 0.5, -2.0}, upper[3] = {2.0, 1.5, 1.0}, tm = 0.4;
  int cells[3] = {5, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_tensor(&basis, cdim, poly_order);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int num_quad = poly_order + 1, num_nodes = gkyl_eval_on_quad_nodes_num_nodes(&basis);
  int num_nodes_expected = 1;
  for (int d = 0; d < cdim; ++d) {
    num_nodes_expected *= num_quad;
  }
  TEST_CHECK(num_nodes == num_nodes_expected);

  struct gkyl_eval_on_quad_nodes *up =
    gkyl_eval_on_quad_nodes_inew(&(struct gkyl_eval_on_quad_nodes_inp){
      .grid = &grid,
      .basis = &basis,
      .range = &local,
      .num_ret_vals = 2,
      .eval = eval_func,
      .ctx = &cdim,
      .c2p_func = mapped ? map_c2p : 0,
      .c2p_func_ctx = &cdim,
    });
  struct gkyl_array *out = gkyl_array_new(GKYL_DOUBLE, 2 * num_nodes, local_ext.volume);
  gkyl_array_clear(out, -7.0);
  gkyl_eval_on_quad_nodes_advance(up, tm, out);

  int node_shape[3] = {num_quad, num_quad, num_quad};
  struct gkyl_range node_range;
  gkyl_range_init_from_shape(&node_range, cdim, node_shape);
  double max_diff = 0.0;
  long num_untouched = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *o = gkyl_array_cfetch(out, gkyl_range_idx(&local_ext, iter.idx));
    if (!gkyl_range_contains_idx(&local, iter.idx)) {
      for (int k = 0; k < 2 * num_nodes; ++k) {
        num_untouched += o[k] == -7.0;
      }
      continue;
    }
    double xc[3];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    long q = 0; // row-major count of the points
    while (gkyl_range_iter_next(&node_iter)) {
      double xcomp[3], xphys[3], f[2];
      for (int d = 0; d < cdim; ++d) {
        xcomp[d] = xc[d] + 0.5 * grid.dx[d] * gkyl_gauss_ordinates[num_quad][node_iter.idx[d]];
        xphys[d] = xcomp[d];
      }
      if (mapped) {
        map_c2p(xcomp, xphys, &cdim);
      }
      eval_func(tm, xphys, f, &cdim);
      max_diff = fmax(max_diff, fabs(o[2 * q] - f[0]));
      max_diff = fmax(max_diff, fabs(o[2 * q + 1] - f[1]));
      q += 1;
    }
  }
  TEST_CHECK(max_diff < 1.0e-14);
  TEST_MSG("cdim=%d p=%d mapped=%d: largest difference %g", cdim, poly_order, mapped, max_diff);
  TEST_CHECK(num_untouched == 2 * num_nodes * (local_ext.volume - local.volume));

  gkyl_array_release(out);
  gkyl_eval_on_quad_nodes_release(up);
}

// p = 1: the samples against the values at the points of the projection with 2 points per
// direction.
static void
test_projection(int cdim)
{
  double lower[3] = {-1.0, 0.5, -2.0}, upper[3] = {2.0, 1.5, 1.0}, tm = 0.4;
  int cells[3] = {5, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  int num_basis = basis.num_basis, num_nodes = gkyl_eval_on_quad_nodes_num_nodes(&basis);

  struct gkyl_eval_on_quad_nodes *up =
    gkyl_eval_on_quad_nodes_inew(&(struct gkyl_eval_on_quad_nodes_inp){
      .grid = &grid,
      .basis = &basis,
      .range = &local,
      .num_ret_vals = 2,
      .eval = eval_func,
      .ctx = &cdim,
    });
  struct gkyl_array *nodal = gkyl_array_new(GKYL_DOUBLE, 2 * num_nodes, local_ext.volume);
  gkyl_eval_on_quad_nodes_advance(up, tm, nodal);

  struct gkyl_array *modal = gkyl_array_new(GKYL_DOUBLE, 2 * num_basis, local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 2, 2, eval_func, &cdim);
  gkyl_proj_on_basis_advance(proj, tm, &local, modal);

  int node_shape[3] = {2, 2, 2};
  struct gkyl_range node_range;
  gkyl_range_init_from_shape(&node_range, cdim, node_shape);
  double max_diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *o = gkyl_array_cfetch(nodal, loc), *m = gkyl_array_cfetch(modal, loc);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    long q = 0;
    while (gkyl_range_iter_next(&node_iter)) {
      double eta[3], basis_at_node[8];
      for (int d = 0; d < cdim; ++d) {
        eta[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      basis.eval(eta, basis_at_node);
      for (int c = 0; c < 2; ++c) {
        double val = 0.0;
        for (int k = 0; k < num_basis; ++k) {
          val += m[c * num_basis + k] * basis_at_node[k];
        }
        max_diff = fmax(max_diff, fabs(o[2 * q + c] - val));
      }
      q += 1;
    }
  }
  TEST_CHECK(max_diff < 1.0e-14);
  TEST_MSG("cdim=%d: largest difference to the projection %g", cdim, max_diff);

  gkyl_proj_on_basis_release(proj);
  gkyl_array_release(modal);
  gkyl_array_release(nodal);
  gkyl_eval_on_quad_nodes_release(up);
}

static void
test_points_1x(void)
{
  test_points(1, 1, false);
}

static void
test_points_2x(void)
{
  test_points(2, 1, false);
}

static void
test_points_3x(void)
{
  test_points(3, 1, false);
}

static void
test_points_2x_p2(void)
{
  test_points(2, 2, false);
}

static void
test_mapped_2x(void)
{
  test_points(2, 1, true);
}

static void
test_mapped_3x(void)
{
  test_points(3, 1, true);
}

static void
test_projection_1x(void)
{
  test_projection(1);
}

static void
test_projection_2x(void)
{
  test_projection(2);
}

static void
test_projection_3x(void)
{
  test_projection(3);
}

TEST_LIST = {{"points_1x", test_points_1x},         {"points_2x", test_points_2x},
             {"points_3x", test_points_3x},         {"points_2x_p2", test_points_2x_p2},
             {"mapped_2x", test_mapped_2x},         {"mapped_3x", test_mapped_3x},
             {"projection_1x", test_projection_1x}, {"projection_2x", test_projection_2x},
             {"projection_3x", test_projection_3x}, {NULL, NULL}};
