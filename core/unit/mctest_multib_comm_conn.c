#define TEST_MPI
#include <acutest.h>
#include <gkyl_array_ops.h>
#include <gkyl_multib_comm_conn.h>
#include <gkyl_null_comm.h>
#ifdef GKYL_HAVE_MPI
#include <gkyl_mpi_comm.h>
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
 */
static void
multib_check_transfer(bool use_mpi, int layout, int dir, int partition_dir, int ghost_width)
{
  struct gkyl_comm *comm = 0;
#ifdef GKYL_HAVE_MPI
  MPI_Comm transfer_comm = MPI_COMM_NULL;
  if (use_mpi) {
    // Exercise a split communicator with ranks ordered differently from WORLD.
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_split(MPI_COMM_WORLD, 0, -world_rank, &transfer_comm);
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = transfer_comm});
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

  TEST_CHECK(
    gkyl_multib_comm_conn_array_transfer(
      comm, local_count, local_blocks, send, recv, values, values
    ) == 0
  );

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
      multib_check_transfer(false, layout, dir, -1, 1);
      for (int partition = -1; partition < 2; ++partition) {
        multib_check_transfer(true, layout, dir, partition, 1);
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
      multib_check_transfer(false, layout, dir, -1, 1);
      for (int partition = -1; partition < 2; ++partition) {
        multib_check_transfer(true, layout, dir, partition, 1);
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
  multib_check_transfer(false, 5, 0, -1, 1);
  for (int partition = -1; partition < 2; ++partition) {
    multib_check_transfer(true, 5, 0, partition, 1);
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
        multib_check_transfer(false, layout, dir, -1, width);
        for (int partition = -1; partition < 2; ++partition) {
          multib_check_transfer(true, layout, dir, partition, width);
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
 */
static void
multib_check_rotated_matching(bool use_mpi, bool same_side)
{
  struct gkyl_comm *comm = 0;
#ifdef GKYL_HAVE_MPI
  MPI_Comm transfer_comm = MPI_COMM_NULL;
  if (use_mpi) {
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_split(MPI_COMM_WORLD, 0, -world_rank, &transfer_comm);
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = transfer_comm});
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

  TEST_CHECK(
    gkyl_multib_comm_conn_array_transfer(
      comm, local_count, local_blocks, send, recv, values, values
    ) == 0
  );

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
    multib_check_rotated_matching(false, same_side);
    multib_check_rotated_matching(true, same_side);
  }
}

TEST_LIST = {
  {"test_multib_rotated_matching_ho", test_multib_rotated_matching_ho},
  {"test_multib_multilayer_transfer_ho", test_multib_multilayer_transfer_ho},
  {"test_multib_opposite_transfer_ho", test_multib_opposite_transfer_ho},
  {"test_multib_same_side_transfer_ho", test_multib_same_side_transfer_ho},
  {"test_multib_two_direction_transfer_ho", test_multib_two_direction_transfer_ho},
  {NULL, NULL}
};
