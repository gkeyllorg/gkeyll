// Tests for the ghost cell averages of the characteristic slope limiter (gkyl_dg_limiter_ghost):
//   values : on a 2x grid whose cell averages are linear in the cell index, the ghost averages of
//            each edge are the linear extension of the averages (2 qbar_b - qbar_i), minus the
//            boundary-cell average for the components flagged odd; the other coefficients of the
//            ghost cells and every other cell are untouched.
//   linear : a state linear in space (Euler, 1x and 2x, p = 1) with copied ghost cells loses the
//            slopes of its boundary cells in the characteristic limiter; with the ghost averages of
//            the updater on every edge the limiter leaves the whole state unchanged, as it leaves
//            the interior cells.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_limiter_ghost.h>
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
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, NULL, NULL, false);
  struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = 5.0 / 3.0,
    .rp_type = WV_EULER_RP_ROE,
    .use_gpu = false,
  });
  struct gkyl_dg_calc_fluid_vars *calc =
    gkyl_dg_calc_fluid_vars_inew(&(struct gkyl_dg_calc_fluid_vars_inp){
      .wv_eqn = eqn,
      .geom = geom,
      .cbasis = &basis,
      .use_gpu = false,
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
    for (int dir = 0; dir < cdim && with_ghost; ++dir) {
      for (int e = 0; e < 2; ++e) {
        enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
        struct gkyl_range skin_r, ghost_r;
        gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, nghost);
        struct gkyl_dg_limiter_ghost *up =
          gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
            .dir = dir,
            .edge = edge,
            .num_comp = ncomp,
            .num_basis = nb,
            .range = &local,
            .range_ext = &local_ext,
            .ghost_r = &ghost_r,
            .use_gpu = false,
          });
        gkyl_dg_limiter_ghost_advance(up, state);
        gkyl_dg_limiter_ghost_release(up);
      }
    }
    gkyl_dg_calc_fluid_vars_limiter(calc, &local, state);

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
  gkyl_dg_calc_fluid_vars_release(calc);
  gkyl_wv_eqn_release(eqn);
  gkyl_wave_geom_release(geom);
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

TEST_LIST = {
  {"values", test_values},
  {"linear_1x", test_linear_1x},
  {"linear_2x", test_linear_2x},
  {NULL, NULL}
};
