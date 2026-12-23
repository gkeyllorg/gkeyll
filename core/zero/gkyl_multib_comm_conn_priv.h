#pragma once

#include <gkyl_multib_comm_conn.h>
#include <gkyl_array_ops.h>

// Private header file for multib_comm_conn. Do not include in user-facing
// header files.

/**
 * Determine whether a same-side transfer must reverse its normal cell order.
 *
 * @param conn Send connection with the local array's indexing range.
 * @return True when more than one normal cell must be reversed.
 */
static inline bool
multib_comm_conn_needs_flip(const struct gkyl_comm_conn *conn)
{
  // Zero edge values mark aggregate connections, not a physical face pair.
  return (conn->src_edge == GKYL_LOWER_POSITIVE || conn->src_edge == GKYL_UPPER_POSITIVE) &&
         conn->src_edge == conn->tar_edge && gkyl_range_shape(&conn->range, conn->src_dir) > 1;
}

/**
 * Pack a send range in the receiving face's normal cell order.
 *
 * @param data Preallocated host/device buffer with room for the send range.
 * @param arr Source array on the same device as the buffer.
 * @param conn Send connection; same-side multilayer copies reverse normal order.
 */
void gkyl_multib_comm_conn_pack(
  void *data, const struct gkyl_array *arr, const struct gkyl_comm_conn *conn
);

/**
 * Copy a local connection, reversing normal order for a same-side face pair.
 *
 * @param out Destination array on the same device as inp.
 * @param inp Source array, whose skin must not overlap the destination ghost range.
 * @param out_range Destination ghost range with the same shape as the send range.
 * @param conn Send connection with the source array's indexing range.
 */
void gkyl_multib_comm_conn_copy(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *out_range,
  const struct gkyl_comm_conn *conn
);

#ifdef GKYL_HAVE_CUDA
/**
 * Pack a device range, reversing its normal cell order.
 *
 * @param data Device output buffer for range.volume cells.
 * @param arr Device source array.
 * @param range Source skin range.
 * @param dir Normal direction to reverse.
 */
void gkyl_multib_comm_conn_pack_flip_cu(
  void *data, const struct gkyl_array *arr, const struct gkyl_range *range, int dir
);

/**
 * Copy device skin to ghost cells, reversing normal cell order.
 *
 * @param out Device destination array.
 * @param inp Device source array.
 * @param out_range Destination ghost range.
 * @param inp_range Source skin range, matching the destination shape.
 * @param dir Normal direction to reverse.
 */
void gkyl_multib_comm_conn_copy_flip_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *out_range,
  const struct gkyl_range *inp_range, int dir
);
#endif

//
// Functions for a null_comm.
//
int gkyl_multib_comm_conn_array_transfer_null(
  struct gkyl_comm *comm, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **mbcc_send, struct gkyl_multib_comm_conn **mbcc_recv,
  struct gkyl_array **arr_send, struct gkyl_array **arr_recv
);

//
// Functions for a mpi_comm.
//
int gkyl_multib_comm_conn_array_transfer_mpi(
  struct gkyl_comm *comm, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **mbcc_send, struct gkyl_multib_comm_conn **mbcc_recv,
  struct gkyl_array **arr_send, struct gkyl_array **arr_recv
);

//
// Functions for a nccl_comm.
//
int gkyl_multib_comm_conn_array_transfer_nccl(
  struct gkyl_comm *comm, int num_blocks_local, const int *local_blocks,
  struct gkyl_multib_comm_conn **mbcc_send, struct gkyl_multib_comm_conn **mbcc_recv,
  struct gkyl_array **arr_send, struct gkyl_array **arr_recv
);
