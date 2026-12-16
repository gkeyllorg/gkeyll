// Tests for the ghost cell averages of the characteristic slope limiter (gkyl_dg_limiter_ghost):
//   values : on a 2x grid whose cell averages are linear in the cell index, the ghost averages of
//            each edge are the linear extension of the averages (2 qbar_b - qbar_i), minus the
//            boundary-cell average for the components flagged odd; the other coefficients of the
//            ghost cells and every other cell are untouched.
//   linear : a state linear in space (Euler, 1x and 2x, p = 1) with copied ghost cells loses the
//            slopes of its boundary cells in the characteristic limiter; with the ghost averages of
//            the updater on every edge the limiter leaves the whole state unchanged, as it leaves
//            the interior cells.
//   wall   : on a polar grid (2x, mapped), with a vector that is radial with a magnitude set by
//            the radial index, plus a part along z linear in the cell index: the ghost average of
//            a wall along a ray is the vector of the grid turned by one more cell (the mirror
//            image of the boundary cell), that of a wall along an arc minus the boundary-cell
//            vector, and the part along z and the other components are extrapolated.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_euler.h>

// Cell average of component c in the cell idx of the values test (linear in the index).
static double
values_avg(int c, const int *idx)
{
  return 1.0 + c + (0.5 + 0.1 * c) * idx[0] - 0.25 * idx[1];
}

// Whether the cell idx is in the range r.
static bool
in_range(const struct gkyl_range *r, const int *idx)
{
  for (int d = 0; d < r->ndim; ++d) {
    if (idx[d] < r->lower[d] || idx[d] > r->upper[d]) {
      return false;
    }
  }
  return true;
}

static void
test_values()
{
  int cdim = 2, ncomp = 5;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  double lower[2] = {0.0, 0.0}, upper[2] = {1.0, 1.0};
  int cells[2] = {4, 3}, nghost[2] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, ncomp * nb, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *ref_d = gkyl_array_fetch(ref, gkyl_range_idx(&local_ext, iter.idx));
    for (int c = 0; c < ncomp; ++c) {
      ref_d[c * nb] = values_avg(c, iter.idx);
      for (int k = 1; k < nb; ++k) {
        ref_d[c * nb + k] = 100.0 + c * nb + k;
      }
    }
  }

  // Lower x: none odd; upper x: the x momentum; lower y: every momentum; upper y: none odd.
  bool odd_none[5] = {false}, odd_mx[5] = {false, true}, odd_m[5] = {false, true, true, true};
  const bool *is_odd[4] = {odd_none, odd_mx, odd_m, NULL};
  for (int e = 0; e < 4; ++e) {
    int dir = e / 2;
    enum gkyl_edge_loc edge = e % 2 == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
    struct gkyl_range skin_r, ghost_r;
    gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, nghost);
    struct gkyl_dg_limiter_ghost *up =
      gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
        .dir = dir,
        .edge = edge,
        .num_comp = ncomp,
        .num_basis = nb,
        .is_odd = is_odd[e],
        .range = &local,
        .range_ext = &local_ext,
        .ghost_r = &ghost_r,
        .use_gpu = false,
      });
    struct gkyl_array *state = gkyl_array_new(GKYL_DOUBLE, ncomp * nb, local_ext.volume);
    gkyl_array_copy(state, ref);
    gkyl_dg_limiter_ghost_advance(up, state);

    int step = edge == GKYL_LOWER_EDGE ? 1 : -1;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *s_d = gkyl_array_cfetch(state, lidx);
      const double *r_d = gkyl_array_cfetch(ref, lidx);
      bool is_ghost = in_range(&ghost_r, iter.idx);
      int bidx[2] = {iter.idx[0], iter.idx[1]};
      bidx[dir] += step;
      for (int c = 0; c < ncomp; ++c) {
        double expected = r_d[c * nb];
        if (is_ghost) {
          bool odd = is_odd[e] ? is_odd[e][c] : false;
          expected = odd ? -values_avg(c, bidx) : values_avg(c, iter.idx);
        }
        TEST_CHECK(gkyl_compare(s_d[c * nb], expected, 1e-14));
        TEST_MSG(
          "edge %d, cell (%d, %d), component %d: %.17g, expected %.17g", e, iter.idx[0],
          iter.idx[1], c, s_d[c * nb], expected
        );
        for (int k = 1; k < nb; ++k) {
          TEST_CHECK(s_d[c * nb + k] == r_d[c * nb + k]);
        }
      }
    }
    gkyl_array_release(state);
    gkyl_dg_limiter_ghost_release(up);
  }
  gkyl_array_release(ref);
}

// A linear state on a cdim-dimensional p = 1 grid, ghost cells copied from the boundary cells;
// limited without and with the ghost averages of the updater on every edge.
static void
test_linear(int cdim)
{
  int ncomp = 5;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  double lower[2] = {0.0, 0.0}, upper[2] = {1.0, 1.0};
  int cells[2] = {5, 4}, nghost[2] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .with_center = true,
    });
  struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = 5.0 / 3.0,
    .rp_type = WV_EULER_RP_ROE,
    .use_gpu = false,
  });
  struct gkyl_dg_fluid_limiter *limiter =
    gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
      .wv_eqn = eqn,
      .cbasis = &basis,
      .range = &local_ext,
      .records = records,
    });

  // State q_c(x) = a_c + sum_d b_{c,d} x_d: cell average c0 q_c(x_center), slope along d
  // c0 b_{c,d} dx_d / (2 sqrt(3)) (orthonormal basis on [-1, 1]^cdim).
  double c0 = sqrt((double)(1 << cdim));
  double a[5] = {1.0, 0.2, -0.1, 0.05, 3.0};
  double b[5][2] = {{0.3, -0.2}, {0.4, 0.1}, {-0.2, 0.3}, {0.1, 0.1}, {0.5, 0.4}};
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, ncomp * nb, local_ext.volume);
  gkyl_array_clear(ref, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[2];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    double *ref_d = gkyl_array_fetch(ref, gkyl_range_idx(&local_ext, iter.idx));
    for (int c = 0; c < ncomp; ++c) {
      double qc = a[c];
      for (int d = 0; d < cdim; ++d) {
        qc += b[c][d] * xc[d];
        ref_d[c * nb + 1 + d] = c0 * b[c][d] * grid.dx[d] / (2.0 * sqrt(3.0));
      }
      ref_d[c * nb] = c0 * qc;
    }
  }
  // Copy boundary conditions on every edge.
  for (int dir = 0; dir < cdim; ++dir) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, nghost);
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        int sidx[2] = {iter.idx[0], iter.idx[1]};
        sidx[dir] += e == 0 ? 1 : -1;
        gkyl_copy_double_arr(
          ncomp * nb, gkyl_array_cfetch(ref, gkyl_range_idx(&local_ext, sidx)),
          gkyl_array_fetch(ref, gkyl_range_idx(&local_ext, iter.idx))
        );
      }
    }
  }

  for (int with_ghost = 0; with_ghost < 2; ++with_ghost) {
    struct gkyl_array *state = gkyl_array_new(GKYL_DOUBLE, ncomp * nb, local_ext.volume);
    gkyl_array_copy(state, ref);
    int num_ghost = 0;
    struct gkyl_dg_limiter_ghost *ghost[4];
    for (int dir = 0; dir < cdim && with_ghost; ++dir) {
      for (int e = 0; e < 2; ++e) {
        enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
        struct gkyl_range skin_r, ghost_r;
        gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, nghost);
        ghost[num_ghost++] = gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
          .dir = dir,
          .edge = edge,
          .num_comp = ncomp,
          .num_basis = nb,
          .range = &local,
          .range_ext = &local_ext,
          .ghost_r = &ghost_r,
          .use_gpu = false,
        });
      }
    }
    gkyl_dg_fluid_limiter_advance(limiter, &local, num_ghost, ghost, state);
    for (int i = 0; i < num_ghost; ++i) {
      gkyl_dg_limiter_ghost_release(ghost[i]);
    }

    // Largest change of a slope over the interior cells and over the boundary cells.
    double max_int = 0.0, max_bnd = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      bool is_bnd = false;
      for (int d = 0; d < cdim; ++d) {
        is_bnd = is_bnd || iter.idx[d] == local.lower[d] || iter.idx[d] == local.upper[d];
      }
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *s_d = gkyl_array_cfetch(state, lidx);
      const double *r_d = gkyl_array_cfetch(ref, lidx);
      for (int k = 0; k < ncomp * nb; ++k) {
        double change = fabs(s_d[k] - r_d[k]);
        if (is_bnd) {
          max_bnd = fmax(max_bnd, change);
        } else {
          max_int = fmax(max_int, change);
        }
      }
    }
    TEST_CHECK(max_int == 0.0);
    TEST_MSG("%dx, ghost averages %d: interior change %g", cdim, with_ghost, max_int);
    if (with_ghost) {
      TEST_CHECK(max_bnd == 0.0);
    } else {
      TEST_CHECK(max_bnd > 1.0e-3);
    }
    TEST_MSG("%dx, ghost averages %d: boundary change %g", cdim, with_ghost, max_bnd);
    gkyl_array_release(state);
  }

  gkyl_array_release(ref);
  gkyl_dg_fluid_limiter_release(limiter);
  gkyl_wv_eqn_release(eqn);
  gkyl_dg_metric_records_release(records);
}

static void
test_linear_1x()
{
  test_linear(1);
}

static void
test_linear_2x()
{
  test_linear(2);
}

// Polar map of the wall test: (r, theta) to (x, y).
static void
wall_mapc2p(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] * cos(xc[1]);
  xp[1] = xc[0] * sin(xc[1]);
}

// Cell average of component c of the wall test in the cell idx whose center is at the angle th.
static double
wall_avg(int c, const int *idx, double th)
{
  double mag = 1.0 + 0.5 * idx[0];
  if (c == 1) {
    return mag * cos(th);
  }
  if (c == 2) {
    return mag * sin(th);
  }
  return 1.0 + c + 0.5 * idx[0] - 0.25 * idx[1];
}

static void
test_wall()
{
  int cdim = 2, ncomp = 5;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  double lower[2] = {1.0, 0.0}, upper[2] = {2.0, 0.5 * M_PI};
  int cells[2] = {3, 4}, nghost[2] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, wall_mapc2p, 0, false);

  struct gkyl_array *state = gkyl_array_new(GKYL_DOUBLE, ncomp * nb, local_ext.volume);
  gkyl_array_clear(state, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[2];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    double *s_d = gkyl_array_fetch(state, gkyl_range_idx(&local_ext, iter.idx));
    for (int c = 0; c < ncomp; ++c) {
      s_d[c * nb] = wall_avg(c, iter.idx, xc[1]);
    }
  }

  for (int dir = 0; dir < cdim; ++dir) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      int step = e == 0 ? 1 : -1;
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, nghost);
      struct gkyl_dg_limiter_ghost *up =
        gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
          .dir = dir,
          .edge = edge,
          .num_comp = ncomp,
          .num_basis = nb,
          .wall_geom = geom,
          .wall_vec_comp = 1,
          .range = &local,
          .range_ext = &local_ext,
          .ghost_r = &ghost_r,
          .use_gpu = false,
        });
      gkyl_dg_limiter_ghost_advance(up, state);
      gkyl_dg_limiter_ghost_release(up);

      double max_err = 0.0;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        int idx_b[2] = {iter.idx[0], iter.idx[1]}, idx_i[2] = {iter.idx[0], iter.idx[1]};
        idx_b[dir] += step;
        idx_i[dir] += 2 * step;
        double xc[2], xc_b[2], xc_i[2];
        gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
        gkyl_rect_grid_cell_center(&grid, idx_b, xc_b);
        gkyl_rect_grid_cell_center(&grid, idx_i, xc_i);
        const double *g_d = gkyl_array_cfetch(state, gkyl_range_idx(&local_ext, iter.idx));
        for (int c = 0; c < ncomp; ++c) {
          double expected = 2.0 * wall_avg(c, idx_b, xc_b[1]) - wall_avg(c, idx_i, xc_i[1]);
          if (c == 1 || c == 2) {
            // Along a ray: the vector of the boundary cell turned to the angle of the ghost cell.
            // Along an arc: minus the vector of the boundary cell.
            expected = dir == 1 ? wall_avg(c, idx_b, xc[1]) : -wall_avg(c, idx_b, xc_b[1]);
          }
          max_err = fmax(max_err, fabs(g_d[c * nb] - expected));
        }
      }
      TEST_CHECK(max_err < 1.0e-14);
      TEST_MSG("dir %d edge %d: largest error of a ghost average %g", dir, e, max_err);
    }
  }

  gkyl_array_release(state);
  gkyl_wave_geom_release(geom);
}

TEST_LIST = {
  {"values", test_values},
  {"linear_1x", test_linear_1x},
  {"linear_2x", test_linear_2x},
  {"wall", test_wall},
  {NULL, NULL}
};
