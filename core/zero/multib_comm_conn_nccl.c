#include <gkyl_multib_comm_conn_priv.h>
#include <gkyl_comm_priv.h>

#ifdef GKYL_HAVE_NCCL

#include <gkyl_nccl_comm_priv.h>

struct multib_nccl_transfer {
  struct gkyl_array *array;
  const struct gkyl_range *range;
  size_t bytes;
  int peer, source_block, destination_block, source_edge;
};

/**
 * Compare transfers by peer, source block, destination block, and source edge.
 *
 * @param left First transfer to compare.
 * @param right Second transfer to compare.
 * @return True if left precedes right in communication order.
 */
static bool
multib_nccl_transfer_less(
  const struct multib_nccl_transfer *left, const struct multib_nccl_transfer *right
)
{
  if (left->peer != right->peer) {
    return left->peer < right->peer;
  }
  if (left->source_block != right->source_block) {
    return left->source_block < right->source_block;
  }
  if (left->destination_block != right->destination_block) {
    return left->destination_block < right->destination_block;
  }
  return left->source_edge < right->source_edge;
}

/**
 * Collect and stably sort nonempty remote transfers across all local blocks.
 * Abort the communicator if the transfer count exceeds MAX_RECV_NEIGH.
 *
 * @param nccl NCCL communicator providing the local rank and MPI communicator.
 * @param num_blocks_local Number of blocks on this rank.
 * @param local_blocks Global block IDs in local block order.
 * @param connections Send or receive connections in local block order.
 * @param arrays Source or destination arrays in local block order.
 * @param sending True for sends, false for receives.
 * @param transfers Output descriptors with capacity MAX_RECV_NEIGH; borrow array and range pointers.
 * @return Number of transfer descriptors written.
 */
static int
multib_nccl_transfers(
  struct nccl_comm *nccl, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **connections, struct gkyl_array **arrays, bool sending,
  struct multib_nccl_transfer *transfers
)
{
  int count = 0;
  for (int block = 0; block < num_blocks_local; ++block) {
    for (int index = 0; index < connections[block]->num_comm_conn; ++index) {
      const struct gkyl_comm_conn *conn = &connections[block]->comm_conn[index];
      size_t bytes = arrays[block]->esznc * conn->range.volume;
      if (conn->rank == nccl->rank || bytes == 0) {
        continue;
      }
      if (count == MAX_RECV_NEIGH) {
        fprintf(
          stderr, "Multiblock NCCL rank %d exceeds the %d %s buffer limit.\n", nccl->rank,
          MAX_RECV_NEIGH, sending ? "send" : "receive"
        );
        MPI_Abort(nccl->mcomm, EXIT_FAILURE);
        abort();
      }
      struct multib_nccl_transfer transfer = {
        .array = arrays[block],
        .range = &conn->range,
        .bytes = bytes,
        .peer = conn->rank,
        .source_block = sending ? local_blocks[block] : conn->block_id,
        .destination_block = sending ? conn->block_id : local_blocks[block],
        .source_edge = sending ? conn->src_edge : conn->tar_edge,
      };
      // NCCL has no message tags. Sort across ALL local blocks, so each peer's
      // sends and receives have the same block/edge order. Per-block sorting
      // alone transposes this order when a rank owns multiple connected blocks.
      // Preserve ties under the existing connection identity convention.
      int position = count;
      while (position > 0 && multib_nccl_transfer_less(&transfer, &transfers[position - 1])) {
        transfers[position] = transfers[position - 1];
        --position;
      }
      transfers[position] = transfer;
      ++count;
    }
  }
  return count;
}

int
gkyl_multib_comm_conn_array_transfer_nccl(
  struct gkyl_comm *comm, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **mbcc_send, struct gkyl_multib_comm_conn **mbcc_recv,
  struct gkyl_array **arr_send, struct gkyl_array **arr_recv
)
{
  struct nccl_comm *nccl = container_of(comm, struct nccl_comm, priv_comm.pub_comm);

  int my_rank;
  gkyl_comm_get_rank(comm, &my_rank);

  struct multib_nccl_transfer sends[MAX_RECV_NEIGH], receives[MAX_RECV_NEIGH];
  int nrecv = multib_nccl_transfers(
    nccl, num_blocks_local, local_blocks, mbcc_recv, arr_recv, false, receives
  );
  int nsend =
    multib_nccl_transfers(nccl, num_blocks_local, local_blocks, mbcc_send, arr_send, true, sends);

  // Prepare buffers and pack all remote sources before any destination writes.
  // CUDA allocation and packing must stay outside the NCCL group.
  for (int index = 0; index < nrecv; ++index) {
    if (gkyl_mem_buff_size(nccl->recv[index].buff) < receives[index].bytes) {
      gkyl_mem_buff_resize(nccl->recv[index].buff, receives[index].bytes);
    }
  }
  for (int index = 0; index < nsend; ++index) {
    if (gkyl_mem_buff_size(nccl->send[index].buff) < sends[index].bytes) {
      gkyl_mem_buff_resize(nccl->send[index].buff, sends[index].bytes);
    }
    gkyl_array_copy_to_buffer(
      gkyl_mem_buff_data(nccl->send[index].buff), sends[index].array, sends[index].range
    );
  }

  if (nrecv > 0 || nsend > 0) {
    checkNCCL(ncclGroupStart());
    for (int index = 0; index < nrecv; ++index) {
      checkNCCL(ncclRecv(
        gkyl_mem_buff_data(nccl->recv[index].buff), receives[index].bytes, ncclChar,
        receives[index].peer, nccl->ncomm, nccl->custream
      ));
    }
    for (int index = 0; index < nsend; ++index) {
      checkNCCL(ncclSend(
        gkyl_mem_buff_data(nccl->send[index].buff), sends[index].bytes, ncclChar, sends[index].peer,
        nccl->ncomm, nccl->custream
      ));
    }
    checkNCCL(ncclGroupEnd());
    // The communicator uses blocking enqueue mode, as in single-block sync.
    checkCuda(cudaStreamSynchronize(nccl->custream));
  }

  // Simply do a copy for the connections whose rank is the same as my rank.
  // This is the same code in gkyl_multib_comm_conn_array_transfer_null.
  for (int bI = 0; bI < num_blocks_local; ++bI) {
    int bid = local_blocks[bI];
    struct gkyl_multib_comm_conn *mbcc_r = mbcc_recv[bI];

    for (int nr = 0; nr < mbcc_r->num_comm_conn; ++nr) {
      int nid = mbcc_r->comm_conn[nr].rank;

      if (nid == my_rank) {
        int bid_src = mbcc_r->comm_conn[nr].block_id;
        struct gkyl_range *range_dest = &mbcc_r->comm_conn[nr].range;
        if (range_dest->volume == 0) {
          continue;
        }
        int e = mbcc_r->comm_conn[nr].tar_edge;

        // The send connections may not be ordered in the same way as the recvs.
        // Loop over the send connections and find the one from the same block.
        int bid_src_idx = -1;
        for (int cI = 0; cI < num_blocks_local; ++cI) {
          if (local_blocks[cI] == bid_src) {
            bid_src_idx = cI;
            break;
          }
        }
        struct gkyl_multib_comm_conn *mbcc_s = mbcc_send[bid_src_idx];
        int conn_src_idx = -1;
        for (int ns = 0; ns < mbcc_s->num_comm_conn; ++ns) {
          if (mbcc_s->comm_conn[ns].block_id == bid && mbcc_s->comm_conn[ns].src_edge == e) {
            conn_src_idx = ns;
            break;
          }
        }

        struct gkyl_range *range_src = &mbcc_s->comm_conn[conn_src_idx].range;

        gkyl_array_copy_range_to_range(arr_recv[bI], arr_send[bid_src_idx], range_dest, range_src);
      }
    }
  }

  // Unpack in the same order used to assign receive buffers.
  for (int index = 0; index < nrecv; ++index) {
    gkyl_array_copy_from_buffer(
      receives[index].array, gkyl_mem_buff_data(nccl->recv[index].buff), receives[index].range
    );
  }

  return 0;
}

#else

int
gkyl_multib_comm_conn_array_transfer_nccl(
  struct gkyl_comm *comm, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **mbcc_send, struct gkyl_multib_comm_conn **mbcc_recv,
  struct gkyl_array **arr_send, struct gkyl_array **arr_recv
)
{
  return 1;
}

#endif
