#define TEST_MPI
#include <acutest.h>
#include <gkyl_array_ops.h>
#include <gkyl_multib_comm_conn.h>
#include <gkyl_null_comm.h>
#ifdef GKYL_HAVE_MPI
#include <gkyl_mpi_comm.h>
#endif
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#include <stdlib.h>
#include <string.h>
#endif

/**
 * Encode a donor block, cell and component independently of rank placement.
 *
 * @param bid Global block index.
 * @param idx Global cell indices.
 * @param component Array component.
 * @return Exactly representable donor value.
 */
static double
multib_donor_value(int bid, const int *idx, int component)
{
  return 100000 * bid + 1000 * idx[0] + 10 * idx[1] + component;
}

/**
 * Check actual ghost values for aligned positive connections and partition layouts.
 *
 * @param use_mpi Use MPI rather than the serial communicator.
 * @param layout Opposite, lower/lower, upper/upper, cyclic, self-periodic, two-direction pair or same-side self.
 * @param dir Normal direction of the primary interface.
 * @param partition_dir Partition direction, or -1 for whole-block placement.
 * @param ghost_width Number of ghost layers in each direction.
 * @param use_gpu Transfer device arrays through NCCL; requires use_mpi.
 */
static void
multib_check_transfer(
  bool use_mpi, int layout, int dir, int partition_dir, int ghost_width, bool use_gpu
)
{
  struct gkyl_comm *comm = 0;
#ifdef GKYL_HAVE_MPI
  MPI_Comm transfer_comm = MPI_COMM_NULL;
  if (use_mpi) {
    // Exercise a split communicator with ranks ordered differently from WORLD.
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_split(MPI_COMM_WORLD, 0, -world_rank, &transfer_comm);
#ifdef GKYL_HAVE_NCCL
    if (use_gpu) {
      comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){.mpi_comm = transfer_comm});
    } else
#endif
    {
      comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = transfer_comm});
    }
  }
#endif
  if (!comm) {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){0});
  }
  int rank, size;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &size);
  TEST_ASSERT(size <= 4);

  // Every declared interface has an independent donor-value oracle below.
  int nblocks = layout == 4 || layout == 6 ? 1 : 2, cells[] = {8, 8}, cuts[] = {1, 1},
      ghost[] = {ghost_width, ghost_width};
  if (partition_dir >= 0) {
    cuts[partition_dir] = size;
  }
  int ncuts = cuts[0] * cuts[1];
  struct gkyl_block_connections topology[2] = {0};
  struct gkyl_rect_decomp *decomp[2];
  for (int bid = 0; bid < nblocks; ++bid) {
    int block_cells[] = {cells[0], cells[1]};
    if (layout != 5) {
      block_cells[dir] += 2 * bid;
    }
    decomp[bid] = gkyl_rect_decomp_new_from_cuts_and_cells(2, cuts, block_cells);
    for (int d = 0; d < 2; ++d) {
      for (int e = 0; e < 2; ++e) {
        topology[bid].connections[d][e].edge = GKYL_PHYSICAL;
      }
    }
  }
  for (int bid = 0; bid < nblocks; ++bid) {
    int peer = nblocks == 1 ? 0 : 1 - bid;
    for (int d = 0; d < 2; ++d) {
      if (d != dir && layout != 5) {
        continue;
      }
      for (int edge = 0; edge < 2; ++edge) {
        bool connected = layout == 3 || layout == 4 || layout == 6 ||
                         edge == (layout == 1 ? 0 :
                                  layout == 2 ? 1 :
                                                1 - bid);
        if (!connected) {
          continue;
        }
        int other_edge = layout == 1 || layout == 2 || layout == 6 ? edge : 1 - edge;
        topology[bid].connections[d][edge] = (struct gkyl_target_edge){
          .bid = peer,
          .dir = d,
          .edge = other_edge ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
        };
      }
    }
  }

  // Match the application's round-robin placement, including ranks with no blocks.
  int local_blocks[2], local_count = 0;
  struct gkyl_range local[2], extended[2];
  struct gkyl_array *values[2];
  struct gkyl_multib_comm_conn *send[2], *recv[2];
  for (int bid = 0; bid < nblocks; ++bid) {
    for (int brank = 0; brank < ncuts; ++brank) {
      if ((bid * ncuts + brank) % size != rank) {
        continue;
      }
      int slot = local_count++;
      local_blocks[slot] = bid;
      gkyl_create_ranges(&decomp[bid]->ranges[brank], ghost, &extended[slot], &local[slot]);
      values[slot] = gkyl_array_new(GKYL_DOUBLE, 3, extended[slot].volume);
      gkyl_array_clear(values[slot], -1);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local[slot]);
      while (gkyl_range_iter_next(&iter)) {
        double *value = gkyl_array_fetch(values[slot], gkyl_range_idx(&local[slot], iter.idx));
        for (int k = 0; k < 3; ++k) {
          value[k] = multib_donor_value(bid, iter.idx, k);
        }
      }

      send[slot] = gkyl_multib_comm_conn_new_send(bid, brank, ghost, &topology[bid], decomp);
      recv[slot] = gkyl_multib_comm_conn_new_recv(bid, brank, ghost, &topology[bid], decomp);
      struct gkyl_multib_comm_conn *connections[] = {send[slot], recv[slot]};
      for (int kind = 0; kind < 2; ++kind) {
        for (int n = 0; n < connections[kind]->num_comm_conn; ++n) {
          struct gkyl_comm_conn *entry = &connections[kind]->comm_conn[n];
          entry->rank = (entry->block_id * ncuts + entry->rank) % size;
          gkyl_sub_range_init(
            &entry->range, &extended[slot], entry->range.lower, entry->range.upper
          );
        }
        gkyl_multib_comm_conn_sort(connections[kind]);
      }
    }
  }

  // Keep the oracle on the host; stage only test fixtures across devices.
  if (use_gpu) {
    for (int slot = 0; slot < local_count; ++slot) {
      struct gkyl_array *host = values[slot];
      values[slot] = gkyl_array_cu_dev_new(GKYL_DOUBLE, host->ncomp, host->size);
      gkyl_array_copy(values[slot], host);
      gkyl_array_release(host);
    }
  }

  TEST_CHECK(
    gkyl_multib_comm_conn_array_transfer(
      comm, local_count, local_blocks, send, recv, values, values
    ) == 0
  );

  if (use_gpu) {
    for (int slot = 0; slot < local_count; ++slot) {
      struct gkyl_array *device = values[slot];
      values[slot] = gkyl_array_new(GKYL_DOUBLE, device->ncomp, device->size);
      gkyl_array_copy(values[slot], device);
      gkyl_array_release(device);
    }
  }

  // Check physical boundary ghosts too: no-connection faces must remain untouched.
  for (int slot = 0; slot < local_count; ++slot) {
    int bid = local_blocks[slot];
    for (int d = 0; d < 2; ++d) {
      for (int edge = 0; edge < 2; ++edge) {
        const struct gkyl_target_edge *target = &topology[bid].connections[d][edge];
        for (int tangential = local[slot].lower[1 - d]; tangential <= local[slot].upper[1 - d];
             ++tangential) {
          for (int depth = 1; depth <= ghost_width; ++depth) {
            int idx[2], donor[2];
            idx[d] = edge ? decomp[bid]->parent_range.upper[d] + depth : 1 - depth;

            idx[1 - d] = tangential;
            if (!gkyl_range_contains_idx(&extended[slot], idx)) {
              continue;
            }
            donor[d] = target->edge == GKYL_UPPER_POSITIVE ?
                         decomp[target->bid]->parent_range.upper[d] + 1 - depth :
                         depth;
            donor[1 - d] = tangential;
            const double *value =
              gkyl_array_cfetch(values[slot], gkyl_range_idx(&extended[slot], idx));
            for (int k = 0; k < 3; ++k) {
              double expected =
                target->edge == GKYL_PHYSICAL ? -1 : multib_donor_value(target->bid, donor, k);
              TEST_CHECK(value[k] == expected);
              TEST_MSG(
                "layout=%d dir=%d partition=%d rank=%d block=%d edge=%d cell=(%d,%d) component=%d: %.17g != %.17g",
                layout, dir, partition_dir, rank, bid, edge, idx[0], idx[1], k, value[k], expected
              );
            }
          }
        }
      }
    }
    gkyl_array_release(values[slot]);
    gkyl_multib_comm_conn_release(send[slot]);
    gkyl_multib_comm_conn_release(recv[slot]);
  }
  for (int bid = 0; bid < nblocks; ++bid) {
    gkyl_rect_decomp_release(decomp[bid]);
  }
  gkyl_comm_barrier(comm);
  gkyl_comm_release(comm);
#ifdef GKYL_HAVE_MPI
  if (transfer_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&transfer_comm);
  }
#endif
}

/**
 * Opposite faces, cyclic pairs and a self-periodic block preserve donor identity.
 */
static void
test_multib_opposite_transfer_ho(void)
{
  for (int layout = 0; layout <= 4; ++layout) {
    if (layout == 1 || layout == 2) {
      continue;
    }
    for (int dir = 0; dir < 2; ++dir) {
      multib_check_transfer(false, layout, dir, -1, 1, false);
      for (int partition = -1; partition < 2; ++partition) {
        multib_check_transfer(true, layout, dir, partition, 1, false);
      }
    }
  }
}

/**
 * Same-side faces must use the declared donor side even under normal partitioning.
 */
static void
test_multib_same_side_transfer_ho(void)
{
  for (int which = 0; which < 3; ++which) {
    int layout = which < 2 ? which + 1 : 6;
    for (int dir = 0; dir < 2; ++dir) {
      multib_check_transfer(false, layout, dir, -1, 1, false);
      for (int partition = -1; partition < 2; ++partition) {
        multib_check_transfer(true, layout, dir, partition, 1, false);
      }
    }
  }
}

/**
 * Two logical directions joining the same pair must not alias their messages.
 */
static void
test_multib_two_direction_transfer_ho(void)
{
  multib_check_transfer(false, 5, 0, -1, 1, false);
  for (int partition = -1; partition < 2; ++partition) {
    multib_check_transfer(true, 5, 0, partition, 1, false);
  }
}

/**
 * Two and three ghost layers preserve distance from every connected face,
 * including when the required skin spans more than one donor partition.
 */
static void
test_multib_multilayer_transfer_ho(void)
{
  for (int width = 2; width <= 3; ++width) {
    for (int layout = 0; layout <= 6; ++layout) {
      for (int dir = 0; dir < 2; ++dir) {
        multib_check_transfer(false, layout, dir, -1, width, false);
        for (int partition = -1; partition < 2; ++partition) {
          multib_check_transfer(true, layout, dir, partition, width, false);
        }
      }
    }
  }
}

/**
 * Verify rotated face matching independently of range construction or axis permutation.
 * Each connection transfers one cell selected from a different face, so the
 * donor values distinguish directions while the ranges need no reordering.
 *
 * @param use_mpi Use a split MPI communicator rather than serial transfers.
 * @param same_side Connect upper/upper faces instead of upper/lower faces.
 * @param use_gpu Transfer device arrays through NCCL; requires use_mpi.
 */
static void
multib_check_rotated_matching(bool use_mpi, bool same_side, bool use_gpu)
{
  struct gkyl_comm *comm = 0;
#ifdef GKYL_HAVE_MPI
  MPI_Comm transfer_comm = MPI_COMM_NULL;
  if (use_mpi) {
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_split(MPI_COMM_WORLD, 0, -world_rank, &transfer_comm);
#ifdef GKYL_HAVE_NCCL
    if (use_gpu) {
      comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){.mpi_comm = transfer_comm});
    } else
#endif
    {
      comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = transfer_comm});
    }
  }
#endif
  if (!comm) {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){0});
  }
  int rank, size;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &size);

  // Two distinct faces connect the same pair of blocks with crossed logical axes.
  struct gkyl_range extended, interior;
  gkyl_range_init(&extended, 2, (int[]){0, 0}, (int[]){5, 5});
  gkyl_sub_range_init(&interior, &extended, (int[]){1, 1}, (int[]){4, 4});
  int local_blocks[2], local_count = 0;
  struct gkyl_array *values[2];
  struct gkyl_multib_comm_conn *send[2], *recv[2];
  for (int bid = 0; bid < 2; ++bid) {
    if (bid % size != rank) {
      continue;
    }
    int slot = local_count++;
    local_blocks[slot] = bid;
    values[slot] = gkyl_array_new(GKYL_DOUBLE, 3, extended.volume);
    gkyl_array_clear(values[slot], -1);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &interior);
    while (gkyl_range_iter_next(&iter)) {
      double *value = gkyl_array_fetch(values[slot], gkyl_range_idx(&interior, iter.idx));
      for (int k = 0; k < 3; ++k) {
        value[k] = multib_donor_value(bid, iter.idx, k);
      }
    }

    struct gkyl_comm_conn send_entries[2], recv_entries[2];
    for (int dir = 0; dir < 2; ++dir) {
      bool upper = bid == 0 || same_side, peer_upper = bid == 1 || same_side;
      send_entries[dir] = (struct gkyl_comm_conn){
        .sr = GKYL_COMM_CONN_SEND,
        .block_id = 1 - bid,
        .rank = (1 - bid) % size,
        .src_dir = dir,
        .tar_dir = 1 - dir,
        .src_edge = upper ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
        .tar_edge = peer_upper ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
      };
      recv_entries[dir] = send_entries[dir];
      recv_entries[dir].sr = GKYL_COMM_CONN_RECV;
      int skin[] = {2, 2}, ghost[] = {2, 2};
      skin[dir] = upper ? 4 : 1;
      ghost[dir] = upper ? 5 : 0;
      gkyl_sub_range_init(&send_entries[dir].range, &extended, skin, skin);
      gkyl_sub_range_init(&recv_entries[dir].range, &extended, ghost, ghost);
    }
    send[slot] = gkyl_multib_comm_conn_new(2, send_entries);
    recv[slot] = gkyl_multib_comm_conn_new(2, recv_entries);
    gkyl_multib_comm_conn_sort(send[slot]);
    gkyl_multib_comm_conn_sort(recv[slot]);
    for (int face = 0; face < 2; ++face) {
      TEST_CHECK(send[slot]->comm_conn[face].src_dir == face);
      TEST_CHECK(recv[slot]->comm_conn[face].tar_dir == face);
    }
  }

  // Keep the oracle on the host; stage only test fixtures across devices.
  if (use_gpu) {
    for (int slot = 0; slot < local_count; ++slot) {
      struct gkyl_array *host = values[slot];
      values[slot] = gkyl_array_cu_dev_new(GKYL_DOUBLE, host->ncomp, host->size);
      gkyl_array_copy(values[slot], host);
      gkyl_array_release(host);
    }
  }

  TEST_CHECK(
    gkyl_multib_comm_conn_array_transfer(
      comm, local_count, local_blocks, send, recv, values, values
    ) == 0
  );

  if (use_gpu) {
    for (int slot = 0; slot < local_count; ++slot) {
      struct gkyl_array *device = values[slot];
      values[slot] = gkyl_array_new(GKYL_DOUBLE, device->ncomp, device->size);
      gkyl_array_copy(values[slot], device);
      gkyl_array_release(device);
    }
  }

  // Verify the donor face, not merely successful message completion.
  for (int slot = 0; slot < local_count; ++slot) {
    int bid = local_blocks[slot];
    for (int dir = 0; dir < 2; ++dir) {
      int ghost[] = {2, 2}, donor[] = {2, 2};
      ghost[dir] = bid == 0 || same_side ? 5 : 0;
      donor[1 - dir] = bid == 1 || same_side ? 4 : 1;
      const double *value = gkyl_array_cfetch(values[slot], gkyl_range_idx(&extended, ghost));
      for (int k = 0; k < 3; ++k) {
        TEST_CHECK(value[k] == multib_donor_value(1 - bid, donor, k));
        TEST_MSG(
          "block=%d local_dir=%d peer_dir=%d same_side=%d component=%d", bid, dir, 1 - dir,
          same_side, k
        );
      }
    }
    gkyl_array_release(values[slot]);
    gkyl_multib_comm_conn_release(send[slot]);
    gkyl_multib_comm_conn_release(recv[slot]);
  }
  gkyl_comm_barrier(comm);
  gkyl_comm_release(comm);
#ifdef GKYL_HAVE_MPI
  if (transfer_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&transfer_comm);
  }
#endif
}

/**
 * Rotated endpoint identities match in serial and MPI, including idle MPI ranks.
 */
static void
test_multib_rotated_matching_ho(void)
{
  for (int same_side = 0; same_side < 2; ++same_side) {
    multib_check_rotated_matching(false, same_side, false);
    multib_check_rotated_matching(true, same_side, false);
  }
}

#ifdef GKYL_HAVE_MPI
#ifdef GKYL_HAVE_NCCL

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
          // The in-place fixture models opposite faces; same-side normal
          // reversal is covered separately by the multilayer transfer tests.
          enum gkyl_oriented_edge target_edge =
            in_place ? (edge == 0 ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE) : 0;
          send_connections[nconn] = (struct gkyl_comm_conn){
            .sr = GKYL_COMM_CONN_SEND,
            .rank = peer_block % owners,
            .block_id = peer_block,
            .src_edge = source_edge,
            .tar_edge = target_edge,
          };
          recv_connections[nconn] = (struct gkyl_comm_conn){
            .sr = GKYL_COMM_CONN_RECV,
            .rank = peer_block % owners,
            .block_id = peer_block,
            .src_edge = target_edge,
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

#endif // GKYL_HAVE_MPI

#ifdef GKYL_HAVE_NCCL
/**
 * Check donor-direction ordering in NCCL across rotated endpoint identities.
 */
static void
test_multib_rotated_matching_dev(void)
{
  for (int same_side = 0; same_side < 2; ++same_side) {
    multib_check_rotated_matching(true, same_side, true);
  }
}

/**
 * Preserve same-side multilayer copies for remote and same-rank NCCL transfers.
 */
static void
test_multib_multilayer_transfer_dev(void)
{
  for (int width = 2; width <= 3; ++width) {
    for (int layout = 1; layout <= 2; ++layout) {
      for (int dir = 0; dir < 2; ++dir) {
        multib_check_transfer(true, layout, dir, -1, width, true);
        multib_check_transfer(true, layout, dir, dir, width, true);
      }
    }
  }
}
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_NCCL
  {"test_multib_rotated_matching_dev", test_multib_rotated_matching_dev},
  {"test_multib_multilayer_transfer_dev", test_multib_multilayer_transfer_dev},
#endif
#ifdef GKYL_HAVE_MPI
  {"multib_comm_conn_allgather_ho", multib_comm_conn_allgather_ho},
  {"multib_comm_conn_in_place_ho", multib_comm_conn_in_place_ho},
#ifdef GKYL_HAVE_NCCL
  {"multib_comm_conn_allgather_dev", multib_comm_conn_allgather_dev},
  {"multib_comm_conn_in_place_dev", multib_comm_conn_in_place_dev},
#endif
#endif

  {"test_multib_rotated_matching_ho", test_multib_rotated_matching_ho},
  {"test_multib_multilayer_transfer_ho", test_multib_multilayer_transfer_ho},
  {"test_multib_opposite_transfer_ho", test_multib_opposite_transfer_ho},
  {"test_multib_same_side_transfer_ho", test_multib_same_side_transfer_ho},
  {"test_multib_two_direction_transfer_ho", test_multib_two_direction_transfer_ho},
  {NULL, NULL}
};
