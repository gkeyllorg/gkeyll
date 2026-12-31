extern "C" {
#include <gkyl_multib_comm_conn_priv.h>
}

/**
 * Pack each source cell into receiver order without changing its component bytes.
 *
 * @param data Device output buffer.
 * @param arr Device source array.
 * @param range Source skin range.
 * @param dir Normal direction to reverse.
 */
__global__ static void
multib_comm_conn_pack_flip_kernel(
  char *data, const struct gkyl_array *arr, struct gkyl_range range, int dir
)
{
  for (long cell = threadIdx.x + blockIdx.x * blockDim.x; cell < range.volume;
       cell += blockDim.x * gridDim.x) {
    int idx[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&range, cell, idx);
    idx[dir] = range.lower[dir] + range.upper[dir] - idx[dir];
    const char *src = (const char *)gkyl_array_cfetch(arr, gkyl_range_idx(&range, idx));
    for (size_t byte = 0; byte < arr->esznc; ++byte) {
      data[cell * arr->esznc + byte] = src[byte];
    }
  }
}

/**
 * Copy a device skin into a same-side ghost range in reversed normal order.
 *
 * @param out Device destination array.
 * @param inp Device source array.
 * @param out_range Destination ghost range.
 * @param inp_range Source skin range with matching shape.
 * @param dir Normal direction to reverse.
 */
__global__ static void
multib_comm_conn_copy_flip_kernel(
  struct gkyl_array *out, const struct gkyl_array *inp, struct gkyl_range out_range,
  struct gkyl_range inp_range, int dir
)
{
  for (long cell = threadIdx.x + blockIdx.x * blockDim.x; cell < out_range.volume;
       cell += blockDim.x * gridDim.x) {
    int idx_out[GKYL_MAX_DIM], idx_inp[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&out_range, cell, idx_out);
    for (int d = 0; d < inp_range.ndim; ++d) {
      idx_inp[d] = inp_range.lower[d] + idx_out[d] - out_range.lower[d];
    }
    idx_inp[dir] = inp_range.upper[dir] - (idx_out[dir] - out_range.lower[dir]);
    char *dest = (char *)gkyl_array_fetch(out, gkyl_range_idx(&out_range, idx_out));
    const char *src = (const char *)gkyl_array_cfetch(inp, gkyl_range_idx(&inp_range, idx_inp));
    for (size_t byte = 0; byte < inp->esznc; ++byte) {
      dest[byte] = src[byte];
    }
  }
}

void
gkyl_multib_comm_conn_pack_flip_cu(
  void *data, const struct gkyl_array *arr, const struct gkyl_range *range, int dir
)
{
  if (range->volume > 0) {
    multib_comm_conn_pack_flip_kernel<<<range->nblocks, range->nthreads>>>(
      (char *)data, arr->on_dev, *range, dir
    );
  }
}

void
gkyl_multib_comm_conn_copy_flip_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *out_range,
  const struct gkyl_range *inp_range, int dir
)
{
  if (out_range->volume > 0) {
    multib_comm_conn_copy_flip_kernel<<<out_range->nblocks, out_range->nthreads>>>(
      out->on_dev, inp->on_dev, *out_range, *inp_range, dir
    );
  }
}
