// Tests of the convection of the electric field with the bulk flow of its fluids,
// dE/dt + w div(E) = 0 (gkyl_bulk_convect_field).

#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_bulk_convect_field.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static const double wave_vec[2] = {2.0 * M_PI, 4.0 * M_PI}; // Wave vector of the solution.
static const double e0[3] = {1.0, 0.5, -0.4}; // Amplitude of the field at t = 0.

// Skewed periodic mapping of the unit square: the lines of the second coordinate lean.
static void
skewed_map(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  double h = 0.05 * sin(2.0 * M_PI * xc[0]) * sin(2.0 * M_PI * xc[1]);
  xp[0] = xc[0] + h;
  xp[1] = xc[1] + h;
}

// Exact solution for a constant velocity w: with E = e0 sin(k.x) at t = 0, div(E) = (k.e0) cos(k.x)
// moves with w, and E(t) = E(0) - w int div(E)(x - w s) ds.
static void
exact_field(double t, const double *w, const double *x, double *E)
{
  double phase = wave_vec[0] * x[0] + wave_vec[1] * x[1];
  double kw = wave_vec[0] * w[0] + wave_vec[1] * w[1];
  double ke = wave_vec[0] * e0[0] + wave_vec[1] * e0[1];
  double integral = kw == 0.0 ? t * cos(phase) : (sin(phase) - sin(phase - kw * t)) / kw;
  for (int c = 0; c < 3; ++c) {
    E[c] = e0[c] * sin(phase) - w[c] * ke * integral;
  }
}

// L1 error of the solution on an n x n periodic grid at t = 0.5, with symmetric sequences of sweeps.
static double
convect_error(int n, const double *w, evalf_t mapc2p)
{
  double lower[2] = {0.0, 0.0}, upper[2] = {1.0, 1.0};
  int cells[2] = {n, n}, nghost[2] = {2, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, nghost, &range_ext, &range);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8, range_ext.volume);
  struct gkyl_array *vel = gkyl_array_new(GKYL_DOUBLE, 3, range_ext.volume);
  gkyl_array_clear(em, 3.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range_ext, iter.idx);
    memcpy(gkyl_array_fetch(vel, loc), w, sizeof(double[3]));
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    memcpy(xp, xc, sizeof(xp));
    if (mapc2p) {
      mapc2p(0.0, xc, xp, 0);
    }
    exact_field(0.0, w, xp, gkyl_array_fetch(em, loc));
  }

  gkyl_bulk_convect_field *up = gkyl_bulk_convect_field_inew(&(struct gkyl_bulk_convect_field_inp){
    .grid = &grid,
    .range = &range,
    .range_ext = &range_ext,
    .mapc2p = mapc2p,
  });
  double t_end = 0.5;
  int num_steps = n;
  for (int k = 0; k < num_steps; ++k) {
    for (int m = 0; m < 4; ++m) {
      gkyl_bulk_convect_field_advance(
        up, m == 0 || m == 3 ? 0 : 1, 0.5 * t_end / num_steps, vel, em
      );
      // periodic ghost cells
      gkyl_range_iter_init(&iter, &range_ext);
      while (gkyl_range_iter_next(&iter)) {
        int idx[2];
        for (int d = 0; d < 2; ++d) {
          idx[d] = (iter.idx[d] - 1 + n) % n + 1;
        }
        if (idx[0] != iter.idx[0] || idx[1] != iter.idx[1]) {
          memcpy(
            gkyl_array_fetch(em, gkyl_range_idx(&range_ext, iter.idx)),
            gkyl_array_cfetch(em, gkyl_range_idx(&range_ext, idx)), sizeof(double[8])
          );
        }
      }
    }
  }

  double err = 0.0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(em, gkyl_range_idx(&range_ext, iter.idx));
    double xc[3] = {0.0}, xp[3] = {0.0}, exact[3];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    memcpy(xp, xc, sizeof(xp));
    if (mapc2p) {
      mapc2p(0.0, xc, xp, 0);
    }
    exact_field(t_end, w, xp, exact);
    for (int c = 0; c < 3; ++c) {
      err += fabs(q[c] - exact[c]) / (n * n);
    }
    for (int c = 3; c < 8; ++c) {
      TEST_CHECK(q[c] == 3.0);
    }
  }
  gkyl_bulk_convect_field_release(up);
  gkyl_array_release(em);
  gkyl_array_release(vel);
  return err;
}

static void
test_order(void)
{
  // along both directions, against one of them, with a component out of the plane, and with no
  // component along one direction
  double vel[3][3] = {{0.8, 0.3, 0.2}, {-0.7, 0.5, 0.0}, {0.0, 0.6, 0.3}};
  for (int k = 0; k < 3; ++k) {
    for (int is_mapped = 0; is_mapped < 2; ++is_mapped) {
      double e1 = convect_error(64, vel[k], is_mapped ? skewed_map : 0),
             e2 = convect_error(128, vel[k], is_mapped ? skewed_map : 0);
      double order = log2(e1 / e2);
      // the limiter acts at the extrema of the jumps
      TEST_CHECK(e2 < 2e-2 && order > 1.8);
      TEST_MSG("velocity %d, mapped %d: errors %g %g, order %g", k, is_mapped, e1, e2, order);
    }
  }
}

// L1 error of div(E) at t = 0 on an n x n periodic grid.
static double
divergence_error(int n, evalf_t mapc2p)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){n, n});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2}, &range_ext, &range);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8, range_ext.volume);
  struct gkyl_array *div = gkyl_array_new(GKYL_DOUBLE, 1, range_ext.volume);
  struct gkyl_array *exact = gkyl_array_new(GKYL_DOUBLE, 1, range_ext.volume);
  double w[3] = {0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range_ext, iter.idx);
    double xc[3] = {0.0}, xp[3] = {0.0};
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    memcpy(xp, xc, sizeof(xp));
    if (mapc2p) {
      mapc2p(0.0, xc, xp, 0);
    }
    exact_field(0.0, w, xp, gkyl_array_fetch(em, loc));
    ((double *)gkyl_array_fetch(exact, loc))[0] =
      (wave_vec[0] * e0[0] + wave_vec[1] * e0[1]) * cos(wave_vec[0] * xp[0] + wave_vec[1] * xp[1]);
  }
  gkyl_bulk_convect_field *up = gkyl_bulk_convect_field_inew(&(struct gkyl_bulk_convect_field_inp){
    .grid = &grid,
    .range = &range,
    .range_ext = &range_ext,
    .mapc2p = mapc2p,
  });
  gkyl_array_clear(div, 0.0);
  for (int d = 0; d < 2; ++d) {
    gkyl_bulk_convect_field_add_divergence(up, d, em, div);
  }
  double err = 0.0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range_ext, iter.idx);
    const double *d = gkyl_array_cfetch(div, loc), *ex = gkyl_array_cfetch(exact, loc);
    err += fabs(d[0] - ex[0]) / (n * n);
  }
  gkyl_bulk_convect_field_release(up);
  gkyl_array_release(em);
  gkyl_array_release(div);
  gkyl_array_release(exact);
  return err;
}

static void
test_divergence(void)
{
  for (int is_mapped = 0; is_mapped < 2; ++is_mapped) {
    double e1 = divergence_error(32, is_mapped ? skewed_map : 0),
           e2 = divergence_error(64, is_mapped ? skewed_map : 0);
    TEST_CHECK(e2 < 0.2 && fabs(log2(e1 / e2) - 2.0) < 0.1);
    TEST_MSG("mapped %d: errors %g %g, order %g", is_mapped, e1, e2, log2(e1 / e2));
  }
}

// Cells that are masked keep their field, and do not enter that of their neighbours.
static void
test_mask(void)
{
  int n = 16;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){n});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2}, &range_ext, &range);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8, range_ext.volume);
  struct gkyl_array *vel = gkyl_array_new(GKYL_DOUBLE, 3, range_ext.volume);
  struct gkyl_array *mask = gkyl_array_new(GKYL_DOUBLE, 1, range_ext.volume);
  gkyl_array_clear(vel, 0.5);
  for (long i = 0; i < range_ext.volume; ++i) {
    bool is_masked = i >= 8 && i < 12;
    ((double *)gkyl_array_fetch(mask, i))[0] = is_masked ? -1.0 : 1.0;
    double *q = gkyl_array_fetch(em, i);
    for (int c = 0; c < 8; ++c) {
      q[c] = is_masked ? NAN : 1.0;
    }
  }
  gkyl_bulk_convect_field *up = gkyl_bulk_convect_field_inew(&(struct gkyl_bulk_convect_field_inp){
    .grid = &grid,
    .range = &range,
    .range_ext = &range_ext,
    .mask = mask,
  });
  gkyl_bulk_convect_field_advance(up, 0, 0.05, vel, em);
  for (long i = 0; i < range_ext.volume; ++i) {
    const double *q = gkyl_array_cfetch(em, i);
    bool is_masked = i >= 8 && i < 12;
    TEST_CHECK(is_masked ? isnan(q[0]) : q[0] == 1.0 && q[1] == 1.0 && q[2] == 1.0);
  }
  gkyl_bulk_convect_field_release(up);
  gkyl_array_release(em);
  gkyl_array_release(vel);
  gkyl_array_release(mask);
}

TEST_LIST =
  {{"order", test_order}, {"divergence", test_divergence}, {"mask", test_mask}, {NULL, NULL}};
