#define TEST_MPI
#include <acutest.h>

#ifdef GKYL_HAVE_MPI
#include <gkyl_array_ops.h>
#include <gkyl_multib_comm_conn.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#include <stdlib.h>
#include <string.h>

// Opt-in fatal-path check, run separately with GKYL_TEST_MULTIB_NCCL_CAPACITY
// set to "send" or "receive". The launcher must exit nonzero with the buffer
// limit diagnostic; a timeout is a failure. Ordinary test runs never abort.
static void
multib_comm_conn_capacity_dev(struct gkyl_comm *comm, const char *kind)
{
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  TEST_ASSERT(size >= 2);
  struct gkyl_array *array = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 1);
  struct gkyl_comm_conn connections[33];
  for (int index = 0; index < 33; ++index) {
    connections[index] = (struct gkyl_comm_conn){.rank = 1, .block_id = 1};
    gkyl_range_init(&connections[index].range, 1, (int[]){0}, (int[]){0});
  }
  int send_count = strcmp(kind, "send") == 0 ? 33 : 0;
  struct gkyl_multib_comm_conn *send = gkyl_multib_comm_conn_new(send_count, connections);
  struct gkyl_multib_comm_conn *recv = gkyl_multib_comm_conn_new(33 - send_count, connections);
  gkyl_multib_comm_conn_array_transfer(
    comm, rank == 0 ? 1 : 0, (int[]){0}, &send, &recv, &array, &array
  );
  MPI_Barrier(MPI_COMM_WORLD);
  TEST_CHECK(false); // Capacity rejection must abort before this point.
  gkyl_multib_comm_conn_release(send);
  gkyl_multib_comm_conn_release(recv);
  gkyl_array_release(array);
}
#endif

// Six blocks with ASDEX's connected sets {0,4}, {1,2,3}, {5}.
// Three ranks own {0,3}, {1,4}, {2,5}; a fourth rank is intentionally empty.
static const int connected_group[] = {0, 1, 1, 1, 0, 2};

static double
source_value(int iteration, int block, int cell, int component)
{
  return iteration * 100000 + block * 1000 + cell * 4 + component;
}

static void
multib_comm_conn_transfer_test(bool use_gpu, bool in_place)
{
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  TEST_CHECK(size >= 1 && size <= 4);
  if (size < 1 || size > 4) {
    return;
  }
  int owners = size < 3 ? size : 3;
  struct gkyl_comm *comm = 0;
#ifdef GKYL_HAVE_NCCL
  if (use_gpu) {
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  }
#endif
  if (!use_gpu) {
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  }
#ifdef GKYL_HAVE_NCCL
  const char *capacity_kind = getenv("GKYL_TEST_MULTIB_NCCL_CAPACITY");
  if (use_gpu && capacity_kind) {
    multib_comm_conn_capacity_dev(comm, capacity_kind);
  }
#endif

  struct gkyl_range parent;
  gkyl_range_init(&parent, 1, (int[]){0}, (int[]){1023});
  struct gkyl_array *host = gkyl_array_new(GKYL_DOUBLE, 4, parent.volume);
  struct gkyl_array *expected = gkyl_array_new(GKYL_DOUBLE, 4, parent.volume);
  struct gkyl_array *source[6], *destination[6];
  struct gkyl_multib_comm_conn *sends[6], *receives[6];
  int blocks[6], count = 0;
  for (int block = 0; block < 6; ++block) {
    if (block % owners == rank) {
      blocks[count++] = block;
    }
  }
  // Reuse the communicator's buffers, grow them, and permute the local blocks.
  for (int iteration = 0; iteration < 4; ++iteration) {
    for (int index = 0; index < count / 2; ++index) {
      int tmp = blocks[index];
      blocks[index] = blocks[count - index - 1];
      blocks[count - index - 1] = tmp;
    }
    for (int index = 0; index < count; ++index) {
      int block = blocks[index];
      for (int cell = 0; cell < parent.volume; ++cell) {
        double *value = gkyl_array_fetch(host, cell);
        for (int component = 0; component < 4; ++component) {
          value[component] = source_value(iteration, block, cell, component);
        }
      }
      source[index] = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 4, parent.volume) :
                                gkyl_array_new(GKYL_DOUBLE, 4, parent.volume);
      gkyl_array_copy(source[index], host);
      destination[index] = in_place ? gkyl_array_acquire(source[index]) :
                           use_gpu  ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 4, parent.volume) :
                                      gkyl_array_new(GKYL_DOUBLE, 4, parent.volume);
      if (!in_place) {
        gkyl_array_clear(destination[index], -1.0);
      }

      struct gkyl_comm_conn send_connections[7], recv_connections[7];
      int nconn = 0;
      // Reverse peer-block order as well: the transfer must not require sorting
      // by the caller. Two halo edges exercise the source-edge tie breaker.
      for (int peer_block = 5; peer_block >= 0; --peer_block) {
        if (connected_group[peer_block] != connected_group[block]) {
          continue;
        }
        for (int edge = 0; edge < (in_place ? 2 : 1); ++edge) {
          int send_cells = iteration == 0 ? 2 : iteration == 2 ? 8 : 4 * (block + 1);
          int recv_cells = iteration == 0 ? 2 : iteration == 2 ? 8 : 4 * (peer_block + 1);
          int source_start = edge * 32;
          int destination_start = 512 + peer_block * 64 + edge * 32;
          enum gkyl_oriented_edge source_edge =
            in_place ? (edge == 0 ? GKYL_LOWER_POSITIVE : GKYL_UPPER_POSITIVE) : 0;
          send_connections[nconn] = (struct gkyl_comm_conn){
            .sr = GKYL_COMM_CONN_SEND,
            .rank = peer_block % owners,
            .block_id = peer_block,
            .src_edge = source_edge,
            .tar_edge = source_edge,
          };
          recv_connections[nconn] = (struct gkyl_comm_conn){
            .sr = GKYL_COMM_CONN_RECV,
            .rank = peer_block % owners,
            .block_id = peer_block,
            .src_edge = source_edge,
            .tar_edge = source_edge,
          };
          gkyl_sub_range_init(
            &send_connections[nconn].range, &parent, (int[]){source_start},
            (int[]){source_start + send_cells - 1}
          );
          gkyl_sub_range_init(
            &recv_connections[nconn].range, &parent, (int[]){destination_start},
            (int[]){destination_start + recv_cells - 1}
          );
          ++nconn;
        }
      }
      // Empty connections must not consume a buffer or produce an NCCL call.
      send_connections[nconn] = (struct gkyl_comm_conn){
        .sr = GKYL_COMM_CONN_SEND,
        .rank = (rank + 1) % size,
        .block_id = block,
      };
      recv_connections[nconn] = send_connections[nconn];
      recv_connections[nconn].sr = GKYL_COMM_CONN_RECV;
      gkyl_sub_range_init(&send_connections[nconn].range, &parent, (int[]){1}, (int[]){0});
      recv_connections[nconn].range = send_connections[nconn].range;
      sends[index] = gkyl_multib_comm_conn_new(nconn + 1, send_connections);
      receives[index] = gkyl_multib_comm_conn_new(nconn + 1, recv_connections);
    }
    TEST_CHECK(
      gkyl_multib_comm_conn_array_transfer(
        comm, count, blocks, sends, receives, source, destination
      ) == 0
    );
    for (int index = 0; index < count; ++index) {
      int block = blocks[index];
      gkyl_array_clear(expected, -1.0);
      if (in_place) {
        for (int cell = 0; cell < parent.volume; ++cell) {
          double *value = gkyl_array_fetch(expected, cell);
          for (int component = 0; component < 4; ++component) {
            value[component] = source_value(iteration, block, cell, component);
          }
        }
      }
      // Independent oracle: check all cells, including untouched interiors.
      for (int source_block = 0; source_block < 6; ++source_block) {
        if (connected_group[source_block] != connected_group[block]) {
          continue;
        }
        int cells = iteration == 0 ? 2 : iteration == 2 ? 8 : 4 * (source_block + 1);
        for (int edge = 0; edge < (in_place ? 2 : 1); ++edge) {
          for (int cell = 0; cell < cells; ++cell) {
            double *value = gkyl_array_fetch(expected, 512 + source_block * 64 + edge * 32 + cell);
            for (int component = 0; component < 4; ++component) {
              value[component] = source_value(iteration, source_block, edge * 32 + cell, component);
            }
          }
        }
      }
      gkyl_array_copy(host, destination[index]);
      for (int cell = 0; cell < parent.volume; ++cell) {
        const double *actual = gkyl_array_cfetch(host, cell);
        const double *wanted = gkyl_array_cfetch(expected, cell);
        for (int component = 0; component < 4; ++component) {
          TEST_CHECK(actual[component] == wanted[component]);
          TEST_MSG(
            "rank %d block %d iteration %d cell %d component %d: %.0f != %.0f", rank, block,
            iteration, cell, component, actual[component], wanted[component]
          );
        }
      }
      gkyl_array_release(source[index]);
      gkyl_array_release(destination[index]);
      gkyl_multib_comm_conn_release(sends[index]);
      gkyl_multib_comm_conn_release(receives[index]);
    }
  }
  gkyl_array_release(host);
  gkyl_array_release(expected);
  gkyl_comm_release(comm);
}

static void
multib_comm_conn_allgather_ho(void)
{
  multib_comm_conn_transfer_test(false, false);
}
static void
multib_comm_conn_in_place_ho(void)
{
  multib_comm_conn_transfer_test(false, true);
}
#ifdef GKYL_HAVE_NCCL
static void
multib_comm_conn_allgather_dev(void)
{
  multib_comm_conn_transfer_test(true, false);
}
static void
multib_comm_conn_in_place_dev(void)
{
  multib_comm_conn_transfer_test(true, true);
}
#endif

TEST_LIST = {
  {"multib_comm_conn_allgather_ho", multib_comm_conn_allgather_ho},
  {"multib_comm_conn_in_place_ho", multib_comm_conn_in_place_ho},
#ifdef GKYL_HAVE_NCCL
  {"multib_comm_conn_allgather_dev", multib_comm_conn_allgather_dev},
  {"multib_comm_conn_in_place_dev", multib_comm_conn_in_place_dev},
#endif
  {NULL, NULL}
};
#else
TEST_LIST = {{NULL, NULL}};
#endif
