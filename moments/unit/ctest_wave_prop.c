// Tests of the wave-propagation updater (gkyl_wave_prop) on one rank. The decomposition into ranks is
// tested by mctest_wave_prop.c.

#include <acutest.h>

#include <stdint.h>

#include <gkyl_array_reduce.h>
#include <gkyl_null_comm.h>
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
    });
  }
  TEST_CHECK(eqn[0]->num_waves == 10 && eqn[0]->joint_limiter_func != 0);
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

TEST_LIST = {
  {"periodic_conservation", test_periodic_conservation},
  {"joint_limiter_low_order", test_joint_limiter_low_order},
  {NULL, NULL}
};
