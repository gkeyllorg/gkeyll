// Tests of the wave-propagation updater (gkyl_wave_prop) on one rank. The decomposition into ranks is
// tested by mctest_wave_prop.c.

#include <acutest.h>

#include <gkyl_array_reduce.h>
#include <gkyl_null_comm.h>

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

TEST_LIST = {{"periodic_conservation", test_periodic_conservation}, {NULL, NULL}};
