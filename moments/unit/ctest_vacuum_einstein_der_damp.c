// Unit tests of the damping of the constraint D_kij - d_k gamma_ij / 2
// (gkyl_vacuum_einstein_der_damp).
#include <acutest.h>

#include <math.h>
#include <stdlib.h>

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vacuum_einstein_der_damp.h>
#include <gkyl_vacuum_einstein_frame.h>
#include <gkyl_wave_geom.h>

enum { NUM_EQN = 65 };

// Grid, geometry and state of a test: physical boundaries on every edge, whose ghost cells hold
// NaNs, which the update must not read.
struct damp_case {
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext;
  struct gkyl_wave_geom *geom;
  struct gkyl_array *q, *q0; // State, and the state before the update.
};

// Shear: the derivatives of a linear function of (x, y, z) are exact on it.
static void
mapc2p_shear(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] + (0.3 * xc[1]) - (0.2 * xc[2]);
  xp[1] = (0.1 * xc[0]) + (1.4 * xc[1]);
  xp[2] = (0.25 * xc[1]) + (0.8 * xc[2]);
}

// Gnomonic wedge: (x, y, z) = e^s (1, u, v) / sqrt(1 + u^2 + v^2).
static void
mapc2p_wedge(double t, const double *xc, double *xp, void *ctx)
{
  double rad_x = exp(xc[0]) / sqrt(1.0 + (xc[1] * xc[1]) + (xc[2] * xc[2]));
  xp[0] = rad_x;
  xp[1] = rad_x * xc[1];
  xp[2] = rad_x * xc[2];
}

static struct damp_case
damp_case_new(const double *lower, const double *upper, const int *cells, evalf_t mapc2p)
{
  struct damp_case dc;
  int nghost[3] = {2, 2, 2};
  gkyl_rect_grid_init(&dc.grid, 3, lower, upper, cells);
  gkyl_create_grid_ranges(&dc.grid, nghost, &dc.range_ext, &dc.range);
  dc.geom = gkyl_wave_geom_new(&dc.grid, &dc.range_ext, mapc2p, 0, false);
  dc.q = gkyl_array_new(GKYL_DOUBLE, NUM_EQN, dc.range_ext.volume);
  dc.q0 = gkyl_array_new(GKYL_DOUBLE, NUM_EQN, dc.range_ext.volume);
  double *q = dc.q->data;
  for (long i = 0; i < NUM_EQN * dc.range_ext.volume; i++) {
    q[i] = NAN;
  }
  return dc;
}

static void
damp_case_release(struct damp_case *dc)
{
  gkyl_wave_geom_release(dc->geom);
  gkyl_array_release(dc->q);
  gkyl_array_release(dc->q0);
}

static void
damp_case_advance(struct damp_case *dc, double excision_threshold, double kappa, double dt)
{
  gkyl_array_copy(dc->q0, dc->q);
  gkyl_vacuum_einstein_der_damp *damp =
    gkyl_vacuum_einstein_der_damp_inew(&(struct gkyl_vacuum_einstein_der_damp_inp){
      .grid = &dc->grid,
      .range = &dc->range,
      .range_ext = &dc->range_ext,
      .geom = dc->geom,
      .is_physical_edge = {{true, true}, {true, true}, {true, true}},
      .excision_threshold = excision_threshold,
      .kappa = kappa,
    });
  gkyl_vacuum_einstein_der_damp_advance(damp, dt, dc->q);
  gkyl_vacuum_einstein_der_damp_release(damp);
}

// Z_i = D_ir^r - D^r_ri - V_i of a state.
static void
z4_vector(const double *q, double z4_vect[3])
{
  double inv_metric[3][3];
  gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_metric);
  for (int i = 0; i < 3; i++) {
    z4_vect[i] = -q[49 + i];
    for (int r = 0; r < 3; r++) {
      for (int s = 0; s < 3; s++) {
        z4_vect[i] +=
          inv_metric[r][s] * (q[19 + (9 * i) + (3 * r) + s] - q[19 + (9 * s) + (3 * r) + i]);
      }
    }
  }
}

// Metric with linear components on a sheared grid of 5 x 4 x 3 cells: metric[i][j] = delta_ij +
// slope[k][i][j] x^k.
static void
linear_metric_init(struct damp_case *dc, double slope[3][3][3])
{
  srand(7);
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 3; i++) {
      for (int j = i; j < 3; j++) {
        slope[k][i][j] = slope[k][j][i] = 0.1 * ((2.0 * rand() / RAND_MAX) - 1.0);
      }
    }
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &dc->range);
  while (gkyl_range_iter_next(&iter)) {
    double *q = gkyl_array_fetch(dc->q, gkyl_range_idx(&dc->range_ext, iter.idx));
    double xc[3], xp[3];
    gkyl_rect_grid_cell_center(&dc->grid, iter.idx, xc);
    mapc2p_shear(0.0, xc, xp, 0);
    for (int m = 0; m < NUM_EQN; m++) {
      q[m] = 0.1 * ((2.0 * rand() / RAND_MAX) - 1.0);
    }
    q[9] = 0.2 + (0.6 * rand() / RAND_MAX);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        q[(3 * i) + j] = i == j ? 1.0 : 0.0;
        for (int k = 0; k < 3; k++) {
          q[(3 * i) + j] += slope[k][i][j] * xp[k];
        }
      }
    }
  }
}

void
test_linear_metric()
{
  // Every other component is random, and K_ij and D_kij are not symmetric. The constraint of the
  // symmetric part of D_kij takes the factor exp(-kappa alpha dt) in every cell, those of the
  // edges included; K_ij and D_kij become symmetric; the metric, alpha, A_k, the shift, B_k^i,
  // Theta and Z_i do not change.
  struct damp_case dc = damp_case_new(
    (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 0.8, 0.9}, (int[]){5, 4, 3}, mapc2p_shear
  );
  double slope[3][3][3], kappa = 1.7, dt = 0.4;
  linear_metric_init(&dc, slope);
  damp_case_advance(&dc, 0.0, kappa, dt);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &dc.range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&dc.range_ext, iter.idx);
    const double *q = gkyl_array_cfetch(dc.q, loc), *q0 = gkyl_array_cfetch(dc.q0, loc);
    double decay = exp(-kappa * q0[9] * dt);
    double z4_vect[3], z4_vect0[3];
    z4_vector(q, z4_vect);
    z4_vector(q0, z4_vect0);
    for (int i = 0; i < 3; i++) {
      TEST_CHECK(fabs(z4_vect[i] - z4_vect0[i]) < 1.0e-14);
      TEST_MSG("Z_%d: %.17g, expected %.17g", i, z4_vect[i], z4_vect0[i]);
      for (int j = 0; j < 3; j++) {
        int ij = (3 * i) + j, ji = (3 * j) + i;
        TEST_CHECK(fabs(q[ij] - q0[ij]) < 1.0e-15);
        TEST_CHECK(q[10 + ij] == 0.5 * (q0[10 + ij] + q0[10 + ji]));
        for (int k = 0; k < 3; k++) {
          double der = 0.5 * slope[k][i][j];
          double der0 = 0.5 * (q0[19 + (9 * k) + ij] + q0[19 + (9 * k) + ji]);
          double expected = der + (decay * (der0 - der));
          TEST_CHECK(fabs(q[19 + (9 * k) + ij] - expected) < 1.0e-14);
          TEST_MSG(
            "cell (%d, %d, %d), D_%d%d%d: %.17g, expected %.17g", iter.idx[0], iter.idx[1],
            iter.idx[2], k, i, j, q[19 + (9 * k) + ij], expected
          );
        }
      }
    }
    TEST_CHECK(q[9] == q0[9]);
    for (int m = 46; m < NUM_EQN; m++) {
      TEST_CHECK((m >= 49 && m < 52) || q[m] == q0[m]);
    }
  }
  damp_case_release(&dc);
}

void
test_excised_cells()
{
  // The cell (3, 2, 2) is excised, with a lapse below the threshold in one half of the test and
  // the zero state in the other: it is left as it is, D_kij of the cells whose difference takes it
  // is only made symmetric, and that of the other cells is damped.
  for (int n = 0; n < 2; n++) {
    struct damp_case dc = damp_case_new(
      (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 0.8, 0.9}, (int[]){5, 4, 3}, mapc2p_shear
    );
    double slope[3][3][3], threshold = 0.1;
    linear_metric_init(&dc, slope);
    int idx_ex[3] = {3, 2, 2};
    double *q_ex = gkyl_array_fetch(dc.q, gkyl_range_idx(&dc.range_ext, idx_ex));
    for (int m = 0; m < NUM_EQN; m++) {
      q_ex[m] = n == 0 ? q_ex[m] : 0.0;
    }
    q_ex[9] = n == 0 ? 0.05 : 0.0;
    damp_case_advance(&dc, threshold, 1.7, 0.4);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &dc.range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dc.range_ext, iter.idx);
      const double *q = gkyl_array_cfetch(dc.q, loc), *q0 = gkyl_array_cfetch(dc.q0, loc);
      // The cells whose difference takes the excised cell: along x the edge cells, whose
      // one-sided difference has three cells, and the neighbours; along y the first and the last
      // cell and the neighbours; along z the two neighbours.
      int num_same = 0, dir = -1;
      for (int d = 0; d < 3; d++) {
        num_same += iter.idx[d] == idx_ex[d];
        dir = iter.idx[d] == idx_ex[d] ? dir : d;
      }
      if (num_same == 3) {
        for (int m = 0; m < NUM_EQN; m++) {
          TEST_CHECK(q[m] == q0[m]);
        }
        continue;
      }
      bool takes_excised = num_same == 2;
      if (takes_excised) {
        int dist = abs(iter.idx[dir] - idx_ex[dir]);
        bool is_edge = iter.idx[dir] == 1 || iter.idx[dir] == dc.grid.cells[dir];
        takes_excised = dist == 1 || (dist == 2 && is_edge);
      }
      double change = 0.0;
      for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            int ij = 19 + (9 * k) + (3 * i) + j, ji = 19 + (9 * k) + (3 * j) + i;
            change = fmax(change, fabs(q[ij] - (0.5 * (q0[ij] + q0[ji]))));
          }
        }
      }
      TEST_CHECK(takes_excised ? change == 0.0 : change > 1.0e-3);
      TEST_MSG("cell (%d, %d, %d): change of D %g", iter.idx[0], iter.idx[1], iter.idx[2], change);
    }
    damp_case_release(&dc);
  }
}

// Largest error of 2 D_kij against the derivatives of a smooth metric on the gnomonic wedge, for a
// time-step that takes D_kij to the differences: over the inner cells (error[0]) and over those
// of the edges (error[1]).
static void
wedge_error(int num, double error[2])
{
  struct damp_case dc = damp_case_new(
    (double[]){-1.0, -0.4, -0.3}, (double[]){0.5, 0.4, 0.3}, (int[]){2 * num, num, num},
    mapc2p_wedge
  );
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &dc.range);
  while (gkyl_range_iter_next(&iter)) {
    double *q = gkyl_array_fetch(dc.q, gkyl_range_idx(&dc.range_ext, iter.idx));
    double xc[3], xp[3];
    gkyl_rect_grid_cell_center(&dc.grid, iter.idx, xc);
    mapc2p_wedge(0.0, xc, xp, 0);
    for (int m = 0; m < NUM_EQN; m++) {
      q[m] = 0.0;
    }
    q[9] = 1.0;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        q[(3 * i) + j] =
          (i == j ? 2.0 : 0.0) + (0.2 * sin((2.0 * xp[0]) - xp[1] + (0.5 * xp[2]) + i + j));
      }
    }
  }
  damp_case_advance(&dc, 0.0, 1.0, 100.0);

  error[0] = error[1] = 0.0;
  static const double wave_vec[3] = {2.0, -1.0, 0.5};
  gkyl_range_iter_init(&iter, &dc.range);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(dc.q, gkyl_range_idx(&dc.range_ext, iter.idx));
    double xc[3], xp[3];
    gkyl_rect_grid_cell_center(&dc.grid, iter.idx, xc);
    mapc2p_wedge(0.0, xc, xp, 0);
    int is_edge = 0;
    for (int d = 0; d < 3; d++) {
      is_edge = is_edge || iter.idx[d] == 1 || iter.idx[d] == dc.grid.cells[d];
    }
    for (int k = 0; k < 3; k++) {
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          double der = 0.2 * wave_vec[k] * cos((2.0 * xp[0]) - xp[1] + (0.5 * xp[2]) + i + j);
          error[is_edge] = fmax(error[is_edge], fabs((2.0 * q[19 + (9 * k) + (3 * i) + j]) - der));
        }
      }
    }
  }
  damp_case_release(&dc);
}

void
test_wedge_order()
{
  // Second order on a curved grid, at the one-sided differences of the edges too.
  double error_coarse[2], error_fine[2];
  wedge_error(12, error_coarse);
  wedge_error(24, error_fine);
  for (int e = 0; e < 2; e++) {
    double order = log2(error_coarse[e] / error_fine[e]);
    TEST_CHECK(order > 1.7 && order < 2.3);
    TEST_MSG(
      "%s cells: errors %g and %g, order %g", e == 0 ? "inner" : "edge", error_coarse[e],
      error_fine[e], order
    );
  }
}

TEST_LIST = {
  {"linear_metric", test_linear_metric},
  {"excised_cells", test_excised_cells},
  {"wedge_order", test_wedge_order},
  {NULL, NULL}
};
