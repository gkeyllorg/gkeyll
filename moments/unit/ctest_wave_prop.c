// Tests of the wave-propagation updater (gkyl_wave_prop) on one rank. The decomposition into ranks is
// tested by mctest_wave_prop.c.

#include <acutest.h>

#include <stdint.h>

#include <gkyl_array_reduce.h>
#include <gkyl_null_comm.h>
#include <gkyl_wv_apply_bc.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_vacuum_einstein.h>

#include "ctest_wave_prop_blocks.h"

// The sums of the conserved variables do not change on a periodic grid when cells next to its edges
// take the update of low order: both copies of a face on the edge have the same flux.
static void
test_periodic_conservation(void)
{
  struct gkyl_range global;
  gkyl_range_init(&global, 2, (int[]){1, 1}, (int[]){BLOCKS_NX, BLOCKS_NY});
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, (int[]){1, 1}, &global);
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});
  struct blocks b;
  blocks_init(&b, comm, &global);

  double sum0[5], sum1[5], mag[5];
  gkyl_array_reduce_range(sum0, b.q, GKYL_SUM, &b.range);
  gkyl_array_reduce_range(mag, b.q, GKYL_ABS_MAX, &b.range);
  long num_bad = blocks_advance(&b, 1.5e-4);
  gkyl_array_reduce_range(sum1, b.q, GKYL_SUM, &b.range);
  TEST_CHECK(num_bad > 0);
  TEST_MSG("cells that took the update of low order: %ld", num_bad);
  for (int c = 0; c < 5; ++c) {
    double scale = mag[c > 0 && c < 4 ? 1 : c] * b.range.volume;
    TEST_CHECK(fabs(sum1[c] - sum0[c]) < 1e-14 * scale);
    TEST_MSG("component %d: change %g of %g", c, sum1[c] - sum0[c], scale);
  }

  long num_bad_state = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &b.range);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(b.q, gkyl_range_idx(&b.range, iter.idx));
    double internal = q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0];
    num_bad_state += !(q[0] > 0.0 && internal > 0.0);
  }
  TEST_CHECK(num_bad_state == 0);
  blocks_release(&b);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp);
}

// Joint limiter of the vacuum Einstein object with the Roe flux (one factor per variable), set
// here on an object with the Lax flux.
static void
einstein_vars_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *wavesl,
  const double *waves, const double *wavesr, double *waves_out
)
{
  const int var_start[9] = {0, 9, 10, 19, 46, 49, 52, 55, 64};
  gkyl_wv_eqn_joint_limit_vars(
    8, var_start, eqn->num_waves, limiter, type, wavesl, waves, wavesr, waves_out
  );
}

// Uniform numbers in [-1, 1) from a fixed seed (xorshift64).
static double
rand_unit(uint64_t *seed)
{
  *seed ^= *seed << 13;
  *seed ^= *seed >> 7;
  *seed ^= *seed << 17;
  return 2.0 * ((double)(*seed >> 11) / 9007199254740992.0) - 1.0;
}

// An equation with a joint limiter and more than two waves, under the low-order flux only (two
// waves): the vacuum Einstein object with the Roe flux, whose low-order waves are those of the Lax
// flux, updates as the object with the Lax flux and the same joint limiter.
static void
test_joint_limiter_low_order(void)
{
  int nx = 32;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){nx});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2}, &range_ext, &range);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &range_ext, 0, 0, false);

  enum gkyl_wv_vacuum_einstein_rp rp_types[2] = {
    WV_VACUUM_EINSTEIN_RP_ROE, WV_VACUUM_EINSTEIN_RP_LAX
  };
  struct gkyl_wv_eqn *eqn[2];
  gkyl_wave_prop *slvr[2];
  for (int r = 0; r < 2; ++r) {
    eqn[r] = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .rp_type = rp_types[r],
      .use_joint_limiter = true,
    });
  }
  TEST_CHECK(eqn[0]->num_waves == 12 && eqn[0]->joint_limiter_func != 0);
  eqn[1]->joint_limiter_func = einstein_vars_limiter;
  for (int r = 0; r < 2; ++r) {
    slvr[r] = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
      .grid = &grid,
      .equation = eqn[r],
      .limiter = GKYL_MONOTONIZED_CENTERED,
      .num_up_dirs = 1,
      .update_dirs = {0},
      .cfl = 0.95,
      .force_low_order_flux = r == 0,
      .geom = geom,
    });
  }

  // Cells with random states (metric I + 0.1 S with S symmetric, lapse in [0.8, 1.2], the other
  // fields in [-0.1, 0.1]), ghost cells included.
  int meqn = eqn[0]->num_equations;
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, meqn, range_ext.volume);
  struct gkyl_array *qnew[2];
  uint64_t seed = 31;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *qc = gkyl_array_fetch(q, gkyl_range_idx(&range_ext, iter.idx));
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j <= i; ++j) {
        qc[3 * i + j] = (i == j ? 1.0 : 0.0) + 0.1 * rand_unit(&seed);
        qc[3 * j + i] = qc[3 * i + j];
      }
    }
    qc[9] = 1.0 + 0.2 * rand_unit(&seed);
    for (int m = 10; m < meqn; ++m) {
      qc[m] = 0.1 * rand_unit(&seed);
    }
  }
  for (int r = 0; r < 2; ++r) {
    qnew[r] = gkyl_array_new(GKYL_DOUBLE, meqn, range_ext.volume);
    gkyl_array_clear(qnew[r], 0.0);
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(slvr[r], 0.0, 0.1 * grid.dx[0], &range, 0, q, qnew[r]);
    TEST_CHECK(status.success);
  }

  long num_diff = 0;
  double max_change = 0.0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const double *q0 = gkyl_array_cfetch(qnew[0], loc), *q1 = gkyl_array_cfetch(qnew[1], loc);
    const double *qc = gkyl_array_cfetch(q, loc);
    for (int m = 0; m < meqn; ++m) {
      num_diff += q0[m] != q1[m];
      max_change = fmax(max_change, fabs(q1[m] - qc[m]));
    }
  }
  TEST_CHECK(num_diff == 0);
  TEST_MSG("components that differ: %ld", num_diff);
  TEST_CHECK(max_change > 0.0);

  for (int r = 0; r < 2; ++r) {
    gkyl_array_release(qnew[r]);
    gkyl_wave_prop_release(slvr[r]);
    gkyl_wv_eqn_release(eqn[r]);
  }
  gkyl_array_release(q);
  gkyl_wave_geom_release(geom);
}

// Map of the unit square with a stretch of y that varies with x.
static void
wavy_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]));
}

// The same map on the unit square, and another one beyond the edges of x.
static void
wavy_mapc2p_beyond(double t, const double *zc, double *xp, void *ctx)
{
  double out = zc[0] < 0.0 ? zc[0] : (zc[0] > 1.0 ? zc[0] - 1.0 : 0.0);
  xp[0] = zc[0] + 2.0 * out * fabs(out);
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]) + 3.0 * out * out);
}

// Smooth periodic state of the Euler equations on the unit square.
static void
smooth_euler_state(double gas_gamma, const double *xc, double *qc)
{
  double rho = 1.0 + 0.2 * sin(2.0 * M_PI * xc[0]) * cos(2.0 * M_PI * xc[1]);
  double pr = 1.0 + 0.1 * cos(2.0 * M_PI * xc[0]);
  double vel[3] = {
    0.3 + 0.1 * cos(2.0 * M_PI * xc[0]) + 0.05 * sin(2.0 * M_PI * xc[1]),
    0.2 * cos(2.0 * M_PI * xc[0]), 0.1
  };
  qc[0] = rho;
  for (int i = 0; i < 3; ++i) {
    qc[1 + i] = rho * vel[i];
  }
  qc[4] =
    pr / (gas_gamma - 1.0) + 0.5 * rho * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
}

// One sweep along x of the Euler equations on a grid of the unit square, mapped by mapc2p (0 for
// none), from the smooth state: the update with (index 0) and without (index 1) the flag of a
// geometry that varies, for the Roe, HLL and Lax fluxes, with the edges of x as physical boundaries
// if is_physical_edge. Returns the geometry, whose range has one more layer of cells on the upper
// side of x than the extended range.
static struct gkyl_wave_geom *
euler_sweeps(
  evalf_t mapc2p, bool is_physical_edge, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *range, const struct gkyl_range *range_ext, struct gkyl_array *q,
  struct gkyl_array *qnew[3][2]
)
{
  double gas_gamma = 1.4;
  struct gkyl_range range_geom;
  gkyl_range_init(
    &range_geom, 2, range_ext->lower, (int[]){range_ext->upper[0] + 1, range_ext->upper[1]}
  );
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(grid, &range_geom, mapc2p, 0, false);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[2];
    gkyl_rect_grid_cell_center(grid, iter.idx, xc);
    smooth_euler_state(gas_gamma, xc, gkyl_array_fetch(q, gkyl_range_idx(range_ext, iter.idx)));
  }

  enum gkyl_wv_euler_rp rp_types[3] = {WV_EULER_RP_ROE, WV_EULER_RP_HLL, WV_EULER_RP_LAX};
  for (int r = 0; r < 3; ++r) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
      .gas_gamma = gas_gamma,
      .rp_type = rp_types[r],
    });
    for (int v = 0; v < 2; ++v) {
      gkyl_wave_prop *slvr = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
        .grid = grid,
        .equation = eqn,
        .limiter = GKYL_MONOTONIZED_CENTERED,
        .num_up_dirs = 1,
        .update_dirs = {0},
        .cfl = 0.9,
        .update_range = range,
        .update_range_ext = range_ext,
        .is_geom_varying = v == 0,
        .is_physical_edge = {{is_physical_edge, is_physical_edge}},
        .geom = geom,
      });
      qnew[r][v] = gkyl_array_new(GKYL_DOUBLE, 5, range_ext->volume);
      gkyl_array_clear(qnew[r][v], 0.0);
      struct gkyl_wave_prop_status status =
        gkyl_wave_prop_advance(slvr, 0.0, 0.2 * grid->dx[0], range, 0, q, qnew[r][v]);
      TEST_CHECK(status.success);
      gkyl_wave_prop_release(slvr);
    }
    gkyl_wv_eqn_release(eqn);
  }
  return geom;
}

// On a grid without a map the flux of the state of a cell through its two faces is the same, and
// so are the terms of the variation of the geometry: the update with the flag of a geometry that
// varies equals the one without it to the bit, for every Riemann solver.
static void
test_geom_terms_uniform_geometry(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){16, 8});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2}, &range_ext, &range);
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_array *qnew[3][2];
  struct gkyl_wave_geom *geom = euler_sweeps(0, false, &grid, &range, &range_ext, q, qnew);

  for (int r = 0; r < 3; ++r) {
    long num_diff = 0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range_ext, iter.idx);
      const double *q0 = gkyl_array_cfetch(qnew[r][0], loc),
                   *q1 = gkyl_array_cfetch(qnew[r][1], loc);
      for (int m = 0; m < 5; ++m) {
        num_diff += q0[m] != q1[m];
      }
    }
    TEST_CHECK(num_diff == 0);
    TEST_MSG("solver %d: components that differ: %ld", r, num_diff);
    gkyl_array_release(qnew[r][0]);
    gkyl_array_release(qnew[r][1]);
  }
  gkyl_array_release(q);
  gkyl_wave_geom_release(geom);
}

// On a mapped grid, periodic along the sweep, a cell is advanced by the difference of the fluxes
// of its two faces: the sums of the conserved variables times the volumes of the cells do not
// change, for every Riemann solver, with the terms of the variation of the geometry in the
// second-order correction. Without the flag of a geometry that varies the cells are advanced by
// the fluctuations alone, and the sums change.
static void
test_geom_terms_conservation(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){16, 8});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2}, &range_ext, &range);
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_array *qnew[3][2];
  struct gkyl_wave_geom *geom =
    euler_sweeps(wavy_mapc2p, false, &grid, &range, &range_ext, q, qnew);

  for (int r = 0; r < 3; ++r) {
    double sum0[5] = {0.0}, sum1[2][5] = {{0.0}}, mag[5] = {0.0};
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range_ext, iter.idx);
      double kappa = gkyl_wave_geom_get(geom, iter.idx)->kappa;
      const double *qc = gkyl_array_cfetch(q, loc);
      for (int m = 0; m < 5; ++m) {
        sum0[m] += kappa * qc[m];
        mag[m] += kappa * fabs(qc[m]);
        for (int v = 0; v < 2; ++v) {
          sum1[v][m] += kappa * ((const double *)gkyl_array_cfetch(qnew[r][v], loc))[m];
        }
      }
    }
    // Density and energy (the momentum has the same scale as the density here).
    for (int m = 0; m < 5; m += 4) {
      TEST_CHECK(fabs(sum1[0][m] - sum0[m]) < 1.0e-13 * mag[m]);
      TEST_MSG("solver %d component %d: change %g of %g", r, m, sum1[0][m] - sum0[m], mag[m]);
      TEST_CHECK(fabs(sum1[1][m] - sum0[m]) > 1.0e-8 * mag[m]);
      TEST_MSG("solver %d component %d, fluctuations alone: change %g", r, m, sum1[1][m] - sum0[m]);
    }
    gkyl_array_release(qnew[r][0]);
    gkyl_array_release(qnew[r][1]);
  }
  gkyl_array_release(q);
  gkyl_wave_geom_release(geom);
}

// The geometry of the grid ends at the faces of its physical boundaries: with the edges of the
// sweep as physical boundaries, two maps that are the same up to these faces and differ beyond
// them give the same update to the bit, for every Riemann solver. Without, the geometry of the
// ghost cells enters the terms of the variation of the geometry and the updates differ.
static void
test_geom_terms_physical_edge(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){16, 8});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2}, &range_ext, &range);
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);

  for (int e = 0; e < 2; ++e) {
    bool is_physical_edge = e == 0;
    struct gkyl_array *qnew[3][2], *qnew_beyond[3][2];
    struct gkyl_wave_geom *geom =
      euler_sweeps(wavy_mapc2p, is_physical_edge, &grid, &range, &range_ext, q, qnew);
    struct gkyl_wave_geom *geom_beyond =
      euler_sweeps(wavy_mapc2p_beyond, is_physical_edge, &grid, &range, &range_ext, q, qnew_beyond);

    for (int r = 0; r < 3; ++r) {
      long num_diff = 0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &range);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&range_ext, iter.idx);
        const double *q0 = gkyl_array_cfetch(qnew[r][0], loc),
                     *q1 = gkyl_array_cfetch(qnew_beyond[r][0], loc);
        for (int m = 0; m < 5; ++m) {
          num_diff += q0[m] != q1[m];
        }
      }
      TEST_CHECK(is_physical_edge ? num_diff == 0 : num_diff > 0);
      TEST_MSG(
        "solver %d, physical edges %d: components that differ: %ld", r, is_physical_edge, num_diff
      );
      for (int v = 0; v < 2; ++v) {
        gkyl_array_release(qnew[r][v]);
        gkyl_array_release(qnew_beyond[r][v]);
      }
    }
    gkyl_wave_geom_release(geom);
    gkyl_wave_geom_release(geom_beyond);
  }
  gkyl_array_release(q);
}

// Map of the unit square to a sector of an annulus: x is the angle and y the radius, so that the
// edges of x are straight.
static void
fan_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  double r = 1.0 + zc[1], theta = 0.3 + 0.8 * zc[0];
  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
}

// The same map on the unit square, and another one beyond the edges of x.
static void
fan_mapc2p_beyond(double t, const double *zc, double *xp, void *ctx)
{
  double out = zc[0] < 0.0 ? zc[0] : (zc[0] > 1.0 ? zc[0] - 1.0 : 0.0);
  double r = 1.0 + zc[1] + 3.0 * out * out, theta = 0.3 + 0.8 * zc[0] + 2.0 * out * fabs(out);
  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
}

// Beyond a mirror edge the geometry is the mirror image of the geometry inside, whatever the map
// gives there: with the edges of x as mirror edges, a map of a sector of an annulus changed beyond
// these edges has the geometry of the sector continued in the angle, which is its own mirror image
// in a ray. With the mirror image of the state in the ghost cells (a reflecting wall), nothing
// crosses the edges but momentum: a sweep along x keeps the sums of the density and of the energy
// times the volumes of the cells, for every Riemann solver.
static void
test_geom_terms_mirror_edge(void)
{
  double gas_gamma = 1.4;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){16, 8});
  struct gkyl_range range, range_ext, range_geom;
  int nghost[2] = {2, 2};
  gkyl_create_grid_ranges(&grid, nghost, &range_ext, &range);
  gkyl_range_init(
    &range_geom, 2, range_ext.lower, (int[]){range_ext.upper[0] + 1, range_ext.upper[1]}
  );

  struct gkyl_wave_geom *geom_sector = gkyl_wave_geom_new(&grid, &range_geom, fan_mapc2p, 0, false);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_inew(&(struct gkyl_wave_geom_inp){
    .grid = &grid,
    .range = &range_geom,
    .mapc2p = fan_mapc2p_beyond,
    .is_mirror_edge = {{true, true}},
  });
  double max_diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range_geom);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(geom, iter.idx),
                                     *cg_sector = gkyl_wave_geom_get(geom_sector, iter.idx);
    max_diff = fmax(max_diff, fabs(cg->kappa - cg_sector->kappa));
    for (int d = 0; d < 2; ++d) {
      max_diff = fmax(max_diff, fabs(cg->lenr[d] - cg_sector->lenr[d]));
      for (int i = 0; i < 3; ++i) {
        max_diff = fmax(max_diff, fabs(cg->norm[d][i] - cg_sector->norm[d][i]));
        max_diff = fmax(max_diff, fabs(cg->tau1[d][i] - cg_sector->tau1[d][i]));
        max_diff = fmax(max_diff, fabs(cg->tau2[d][i] - cg_sector->tau2[d][i]));
      }
    }
  }
  TEST_CHECK(max_diff < 1.0e-12);
  TEST_MSG("largest difference of the geometry from that of the sector: %g", max_diff);

  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_array *qnew = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  enum gkyl_wv_euler_rp rp_types[3] = {WV_EULER_RP_ROE, WV_EULER_RP_HLL, WV_EULER_RP_LAX};
  for (int r = 0; r < 3; ++r) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
      .gas_gamma = gas_gamma,
      .rp_type = rp_types[r],
    });
    gkyl_range_iter_init(&iter, &range_ext);
    while (gkyl_range_iter_next(&iter)) {
      double xc[2];
      gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
      smooth_euler_state(gas_gamma, xc, gkyl_array_fetch(q, gkyl_range_idx(&range_ext, iter.idx)));
    }
    for (int e = 0; e < 2; ++e) {
      gkyl_wv_apply_bc *bc = gkyl_wv_apply_bc_new(
        &grid, eqn, geom, 0, e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, nghost, eqn->wall_bc_func,
        0
      );
      gkyl_wv_apply_bc_advance(bc, 0.0, &range, q);
      gkyl_wv_apply_bc_release(bc);
    }

    gkyl_wave_prop *slvr = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
      .grid = &grid,
      .equation = eqn,
      .limiter = GKYL_MONOTONIZED_CENTERED,
      .num_up_dirs = 1,
      .update_dirs = {0},
      .cfl = 0.9,
      .update_range = &range,
      .update_range_ext = &range_ext,
      .is_geom_varying = true,
      .geom = geom,
    });
    gkyl_array_clear(qnew, 0.0);
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(slvr, 0.0, 0.2 * grid.dx[0], &range, 0, q, qnew);
    TEST_CHECK(status.success);

    double sum0[5] = {0.0}, sum1[5] = {0.0}, mag[5] = {0.0};
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range_ext, iter.idx);
      double kappa = gkyl_wave_geom_get(geom, iter.idx)->kappa;
      const double *qc = gkyl_array_cfetch(q, loc), *qc_new = gkyl_array_cfetch(qnew, loc);
      for (int m = 0; m < 5; ++m) {
        sum0[m] += kappa * qc[m];
        sum1[m] += kappa * qc_new[m];
        mag[m] += kappa * fabs(qc[m]);
      }
    }
    // Density and energy; the walls take momentum.
    for (int m = 0; m < 5; m += 4) {
      TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1.0e-13 * mag[m]);
      TEST_MSG("solver %d, component %d: relative change %g", r, m, (sum1[m] - sum0[m]) / mag[m]);
    }
    TEST_CHECK(fabs(sum1[1] - sum0[1]) > 1.0e-6 * mag[1]);

    gkyl_wave_prop_release(slvr);
    gkyl_wv_eqn_release(eqn);
  }
  gkyl_array_release(q);
  gkyl_array_release(qnew);
  gkyl_wave_geom_release(geom);
  gkyl_wave_geom_release(geom_sector);
}

// The two walls of the Maxwell equations on mirror edges: with the image of the field in the ghost
// cells, the normal B vanishes on a perfectly conducting wall and the normal E on a symmetry wall,
// so that nothing crosses the edges of the correction potential whose flux they are (psi and phi):
// a sweep along x keeps the sum of that potential times the volumes of the cells, and not that of
// the other one.
static void
test_geom_terms_mirror_edge_field(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){16, 8});
  struct gkyl_range range, range_ext, range_geom;
  int nghost[2] = {2, 2};
  gkyl_create_grid_ranges(&grid, nghost, &range_ext, &range);
  gkyl_range_init(
    &range_geom, 2, range_ext.lower, (int[]){range_ext.upper[0] + 1, range_ext.upper[1]}
  );
  struct gkyl_wave_geom *geom = gkyl_wave_geom_inew(&(struct gkyl_wave_geom_inp){
    .grid = &grid,
    .range = &range_geom,
    .mapc2p = fan_mapc2p,
    .is_mirror_edge = {{true, true}},
  });
  struct gkyl_wv_eqn *eqn = gkyl_wv_maxwell_inew(&(struct gkyl_wv_maxwell_inp){
    .c = 1.0,
    .e_fact = 1.0,
    .b_fact = 1.0,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
  });
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 8, range_ext.volume);
  struct gkyl_array *qnew = gkyl_array_new(GKYL_DOUBLE, 8, range_ext.volume);

  // Perfectly conducting wall: psi (component 7) is kept; symmetry wall: phi (component 6).
  wv_bc_func_t wall_funcs[2] = {eqn->wall_bc_func, gkyl_wv_maxwell_sym_wall_bc};
  int kept[2] = {7, 6}, not_kept[2] = {6, 7};
  for (int w = 0; w < 2; ++w) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range_ext);
    while (gkyl_range_iter_next(&iter)) {
      double xc[2];
      gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
      double *qc = gkyl_array_fetch(q, gkyl_range_idx(&range_ext, iter.idx));
      for (int m = 0; m < 8; ++m) {
        qc[m] = 0.3 + 0.1 * m + 0.2 * sin(2.0 * M_PI * xc[0] + 0.7 * m) * cos(M_PI * xc[1] + m);
      }
    }
    for (int e = 0; e < 2; ++e) {
      gkyl_wv_apply_bc *bc = gkyl_wv_apply_bc_new(
        &grid, eqn, geom, 0, e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, nghost, wall_funcs[w], 0
      );
      gkyl_wv_apply_bc_advance(bc, 0.0, &range, q);
      gkyl_wv_apply_bc_release(bc);
    }
    gkyl_wave_prop *slvr = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
      .grid = &grid,
      .equation = eqn,
      .limiter = GKYL_MONOTONIZED_CENTERED,
      .num_up_dirs = 1,
      .update_dirs = {0},
      .cfl = 0.9,
      .update_range = &range,
      .update_range_ext = &range_ext,
      .is_geom_varying = true,
      .geom = geom,
    });
    gkyl_array_clear(qnew, 0.0);
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(slvr, 0.0, 0.2 * grid.dx[0], &range, 0, q, qnew);
    TEST_CHECK(status.success);

    double change[8] = {0.0}, mag[8] = {0.0};
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range_ext, iter.idx);
      double kappa = gkyl_wave_geom_get(geom, iter.idx)->kappa;
      const double *qc = gkyl_array_cfetch(q, loc), *qc_new = gkyl_array_cfetch(qnew, loc);
      for (int m = 0; m < 8; ++m) {
        change[m] += kappa * (qc_new[m] - qc[m]);
        mag[m] += kappa * fabs(qc[m]);
      }
    }
    TEST_CHECK(fabs(change[kept[w]]) < 1.0e-13 * mag[kept[w]]);
    TEST_MSG("wall %d: relative change of the kept potential %g", w, change[kept[w]] / mag[kept[w]]);
    TEST_CHECK(fabs(change[not_kept[w]]) > 1.0e-6 * mag[not_kept[w]]);
    gkyl_wave_prop_release(slvr);
  }
  gkyl_array_release(q);
  gkyl_array_release(qnew);
  gkyl_wv_eqn_release(eqn);
  gkyl_wave_geom_release(geom);
}

// Smooth map of the unit cube whose coordinate lines are oblique to the faces of the cells.
static void
oblique_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  int ndim = *(const int *)ctx;
  double z = ndim > 2 ? zc[2] : 0.0;
  xp[0] = zc[0] + 0.3 * zc[1] + 0.05 * sin(2.0 * M_PI * zc[0]) * cos(2.0 * M_PI * zc[1]) + 0.1 * z;
  xp[1] = zc[1] + 0.1 * sin(2.0 * M_PI * zc[0]) + 0.2 * z * z;
  if (ndim > 2) {
    xp[2] = z * (1.0 + 0.2 * zc[0]) + 0.1 * zc[1];
  }
}

// Correction of a cell after a sweep that leaves, in the momentum of the Euler equations, the
// extent of the cell the solver hands it.
static void
record_extent(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom_lo,
  const struct gkyl_wave_cell_geom *geom_up, int dir, const double *extent, double dtdx,
  const double *qin, double *qout
)
{
  for (int k = 0; k < 3; ++k) {
    qout[1 + k] = extent[k];
  }
}

// Largest distance, over the cells of a grid of the unit cube with num_cells cells along each of
// its ndim directions, mapped by oblique_mapc2p, between the extent of a cell along dir that the
// solver hands to the correction after a sweep and the vector from the centre of the lower face
// of the cell to the centre of its upper face, relative to the length of the vector.
static double
cell_extent_error(int ndim, int dir, int num_cells)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(
    &grid, ndim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0},
    (int[]){num_cells, num_cells, num_cells}
  );
  struct gkyl_range range, range_ext, range_geom;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2, 2}, &range_ext, &range);
  int geom_upper[3];
  for (int d = 0; d < ndim; ++d) {
    geom_upper[d] = range_ext.upper[d] + 1;
  }
  gkyl_range_init(&range_geom, ndim, range_ext.lower, geom_upper);
  struct gkyl_wave_geom *geom =
    gkyl_wave_geom_new(&grid, &range_geom, oblique_mapc2p, &ndim, false);

  struct gkyl_wv_eqn *eqn =
    gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){.gas_gamma = 1.4, .rp_type = WV_EULER_RP_ROE});
  eqn->sweep_corr_func = record_extent;
  gkyl_wave_prop *slvr = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
    .grid = &grid,
    .equation = eqn,
    .limiter = GKYL_MONOTONIZED_CENTERED,
    .num_up_dirs = 1,
    .update_dirs = {dir},
    .cfl = 0.9,
    .update_range = &range,
    .update_range_ext = &range_ext,
    .is_geom_varying = true,
    .geom = geom,
  });
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_array *qnew = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *qc = gkyl_array_fetch(q, gkyl_range_idx(&range_ext, iter.idx));
    qc[0] = 1.0;
    qc[1] = qc[2] = qc[3] = 0.0;
    qc[4] = 2.5;
  }
  gkyl_array_clear(qnew, 0.0);
  struct gkyl_wave_prop_status status =
    gkyl_wave_prop_advance(slvr, 0.0, 0.1 * grid.dx[dir], &range, 0, q, qnew);
  TEST_CHECK(status.success);

  double err = 0.0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    double zc[3] = {0.0, 0.0, 0.0}, x_lo[3] = {0.0, 0.0, 0.0}, x_up[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(&grid, iter.idx, zc);
    zc[dir] -= 0.5 * grid.dx[dir];
    oblique_mapc2p(0.0, zc, x_lo, &ndim);
    zc[dir] += grid.dx[dir];
    oblique_mapc2p(0.0, zc, x_up, &ndim);
    const double *qc = gkyl_array_cfetch(qnew, gkyl_range_idx(&range_ext, iter.idx));
    double diff2 = 0.0, len2 = 0.0;
    for (int k = 0; k < 3; ++k) {
      double true_extent = x_up[k] - x_lo[k];
      diff2 += (qc[1 + k] - true_extent) * (qc[1 + k] - true_extent);
      len2 += true_extent * true_extent;
    }
    err = fmax(err, sqrt(diff2 / len2));
  }

  gkyl_array_release(q);
  gkyl_array_release(qnew);
  gkyl_wave_prop_release(slvr);
  gkyl_wv_eqn_release(eqn);
  gkyl_wave_geom_release(geom);
  return err;
}

// The extent of a cell along the sweep that the solver hands to the correction after the sweep
// (sweep_corr_func) is the vector from the centre of the lower face of the cell to the centre of
// its upper face to second order in the size of the cell: on a map whose coordinate lines are
// oblique to the faces, in two and in three dimensions and along every direction, its relative
// error falls by more than three when the size of the cell halves (8 to 16 cells).
static void
test_sweep_corr_extent(void)
{
  for (int ndim = 2; ndim <= 3; ++ndim) {
    for (int dir = 0; dir < ndim; ++dir) {
      double err_coarse = cell_extent_error(ndim, dir, 8);
      double err_fine = cell_extent_error(ndim, dir, 16);
      TEST_CHECK(err_coarse < 0.03 && 3.0 * err_fine < err_coarse);
      TEST_MSG(
        "%dD, direction %d: relative error %g with 8 cells, %g with 16", ndim, dir, err_coarse,
        err_fine
      );
    }
  }
}

TEST_LIST = {
  {"periodic_conservation", test_periodic_conservation},
  {"joint_limiter_low_order", test_joint_limiter_low_order},
  {"geom_terms_uniform_geometry", test_geom_terms_uniform_geometry},
  {"geom_terms_conservation", test_geom_terms_conservation},
  {"geom_terms_physical_edge", test_geom_terms_physical_edge},
  {"geom_terms_mirror_edge", test_geom_terms_mirror_edge},
  {"geom_terms_mirror_edge_field", test_geom_terms_mirror_edge_field},
  {"sweep_corr_extent", test_sweep_corr_extent},
  {NULL, NULL}
};
