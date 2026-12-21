// Test of the wave-propagation updater (gkyl_wave_prop) with MPI: mpirun -np 4 mctest_wave_prop

#define TEST_MPI // initialize MPI in the acutest main()
#include <acutest.h>

#ifdef GKYL_HAVE_MPI

#include <mpi.h>

#include <gkyl_mpi_comm.h>
#include <gkyl_null_comm.h>

#include "ctest_wave_prop_blocks.h"

// The solution on the cells of each rank is, bit for bit, that of the whole grid on one rank, with
// cells next to the edges of the ranks that take the update of low order.
static void
test_decomposition(int nrank, const int *cuts)
{
  int size, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (size != nrank) {
    return;
  }
  struct gkyl_range global;
  gkyl_range_init(&global, 2, (int[]){1, 1}, (int[]){BLOCKS_NX, BLOCKS_NY});
  struct gkyl_rect_decomp *decomp1 = gkyl_rect_decomp_new_from_cuts(2, (int[]){1, 1}, &global);
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &global);
  struct gkyl_comm *comm1 = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp1});
  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  struct blocks whole, part;
  blocks_init(&whole, comm1, &global);
  blocks_init(&part, comm, &decomp->ranges[rank]);
  long num_bad = blocks_advance(&whole, 1.5e-4), num_bad_part = blocks_advance(&part, 1.5e-4);
  long num_bad_sum = 0;
  MPI_Allreduce(&num_bad_part, &num_bad_sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  TEST_CHECK(num_bad > 0 && num_bad_sum == num_bad);
  TEST_MSG("cells with the update of low order: %ld on one rank, %ld here", num_bad, num_bad_sum);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &part.range);
  long num_diff = 0;
  while (gkyl_range_iter_next(&iter)) {
    const double *a = gkyl_array_cfetch(whole.q, gkyl_range_idx(&whole.range, iter.idx));
    const double *b = gkyl_array_cfetch(part.q, gkyl_range_idx(&part.range, iter.idx));
    num_diff += memcmp(a, b, sizeof(double[5])) != 0;
  }
  TEST_CHECK(num_diff == 0);
  TEST_MSG("%ld cells of rank %d differ", num_diff, rank);

  blocks_release(&whole);
  blocks_release(&part);
  gkyl_comm_release(comm1);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp1);
  gkyl_rect_decomp_release(decomp);
}

static void
test_decomposition_2(void)
{
  test_decomposition(2, (int[]){2, 1});
  test_decomposition(2, (int[]){1, 2});
}

static void
test_decomposition_4(void)
{
  test_decomposition(4, (int[]){2, 2});
  test_decomposition(4, (int[]){1, 4});
}

TEST_LIST = {
  {"decomposition_2", test_decomposition_2},
  {"decomposition_4", test_decomposition_4},
  {NULL, NULL}
};

#else

// nothing to test if not building with MPI
TEST_LIST = {{NULL, NULL}};

#endif
