#pragma once

#include <gkyl_comm.h>

/**
 * Verify host companion ownership, ranks, decomposition and host-array operations.
 *
 * @param comm Owned source communicator; this helper releases it.
 * @param decomp Borrowed 1D decomposition with two cells per rank.
 */
static void
test_comm_host_companion(struct gkyl_comm *comm, const struct gkyl_rect_decomp *decomp)
{
  int rank, size;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &size);
  struct gkyl_comm *host = gkyl_comm_acquire_host(comm);
  gkyl_comm_release(comm);

  // The host reference must remain usable after releasing the original backend.
  int host_rank, host_size;
  gkyl_comm_get_rank(host, &host_rank);
  gkyl_comm_get_size(host, &host_size);
  TEST_CHECK(host_rank == rank && host_size == size);
  TEST_CHECK(host->has_decomp);
  double value = rank + 1, sum = 0;
  TEST_CHECK(gkyl_comm_allreduce(host, GKYL_DOUBLE, GKYL_SUM, 1, &value, &sum) == 0);
  TEST_CHECK(sum == size * (size + 1) / 2.0);

  // Use ordinary array communication, not its host-specialized fallback.
  struct gkyl_array *local = gkyl_array_new(GKYL_DOUBLE, 1, decomp->ranges[rank].volume);
  struct gkyl_array *global = gkyl_array_new(GKYL_DOUBLE, 1, decomp->parent_range.volume);
  gkyl_array_clear(local, value);
  TEST_CHECK(
    gkyl_comm_array_allgather(host, &decomp->ranges[rank], &decomp->parent_range, local, global) ==
    0
  );
  for (int i = 0; i < 2 * size; ++i) {
    const double *entry = gkyl_array_cfetch(global, i);
    TEST_CHECK(entry[0] == i / 2 + 1);
  }
  gkyl_array_release(local);
  gkyl_array_release(global);
  gkyl_comm_release(host);
}
