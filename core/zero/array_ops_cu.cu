/* -*- c++ -*- */

#include <atomic>
#include <curand_kernel.h>
#include <cstdio>
#include <math.h>
#include <stdint.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_util.h>
}

#include <cstdio>
#include <cassert>

// start ID for use in various loops
#define START_ID (threadIdx.x + blockIdx.x * blockDim.x)

// NOTE: This is duplicated in dg_bin_ops_cu. Should be cleaned up 01/05/22
static void
gkyl_get_array_range_kernel_launch_dims(dim3 *dimGrid, dim3 *dimBlock, gkyl_range range, int ncomp)
{
  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  int ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;
  // CUDA Max block size in x is 2^31 - 1, Max block size in y is 2^16-1
  // Thus, x block size should be bigger to avoid max block size limits
  dimBlock->y = GKYL_MIN2(ncomp * ac1, GKYL_DEFAULT_NUM_THREADS);
  dimGrid->y = gkyl_int_div_up(ncomp * ac1, dimBlock->y);
  dimBlock->x = gkyl_int_div_up(GKYL_DEFAULT_NUM_THREADS, ncomp * ac1);
  dimGrid->x = gkyl_int_div_up(range.volume, ac1 * dimBlock->x);
}

__global__ void
gkyl_array_clear_cu_kernel(struct gkyl_array *out, double val)
{
  double *out_d = (double *)out->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] = val;
  }
}

__global__ void
gkyl_array_accumulate_cu_kernel(struct gkyl_array *out, double a, const struct gkyl_array *inp)
{
  double *out_d = (double *)out->data;
  const double *inp_d = (const double *)inp->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] += a * inp_d[linc];
  }
}

__global__ void
gkyl_array_accumulate_offset_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int coff
)
{
  double *out_d = (double *)out->data;
  const double *inp_d = (const double *)inp->data;
  if (NCOM(out) < NCOM(inp)) {
    for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
      for (unsigned k = 0; k < NCOM(out); ++k) {
        out_d[linc * NCOM(out) + k] += a * inp_d[linc * NCOM(inp) + coff + k];
      }
    }
  } else {
    for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
      for (unsigned k = 0; k < NCOM(inp); ++k) {
        out_d[linc * NCOM(out) + coff + k] += a * inp_d[linc * NCOM(inp) + k];
      }
    }
  }
}

__global__ void
gkyl_array_set_cu_kernel(struct gkyl_array *out, double a, const struct gkyl_array *inp)
{
  double *out_d = (double *)out->data;
  const double *inp_d = (const double *)inp->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] = a * inp_d[linc];
  }
}

__global__ void
gkyl_array_set_offset_ncoeff_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int ncoeff, int inp_offset,
  int out_offset
)
{
  double *out_d = (double *)out->data;
  const double *inp_d = (const double *)inp->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (int k = 0; k < ncoeff; ++k) {
      out_d[linc * NCOM(out) + out_offset + k] = a * inp_d[linc * NCOM(inp) + inp_offset + k];
    }
  }
}

__global__ void
gkyl_array_scale_by_cell_cu_kernel(struct gkyl_array *out, const struct gkyl_array *a)
{
  double *out_d = (double *)out->data;
  const double *a_d = (double *)a->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] = a_d[linc / out->ncomp] * out_d[linc];
  }
}

__global__ void
gkyl_array_divide_by_cell_cu_kernel(struct gkyl_array *out, const struct gkyl_array *a)
{
  double *out_d = (double *)out->data;
  const double *a_d = (double *)a->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] = out_d[linc] / a_d[linc / out->ncomp];
  }
}

__global__ void
gkyl_array_shiftc_cu_kernel(struct gkyl_array *out, double a, unsigned k)
{
  double *out_d = (double *)out->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    out_d[linc * out->ncomp + k] = a + out_d[linc * out->ncomp + k];
  }
}

__global__ void
gkyl_array_min_by_cell_cu_kernel(struct gkyl_array *out, const struct gkyl_array *inp, double a)
{
  double *out_d = (double *)out->data;
  const double *inp_d = (const double *)inp->data;
  for (unsigned long linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    out_d[linc] = fmin(inp_d[linc], a);
  }
}

// Host-side wrappers for array operations
void
gkyl_array_clear_cu(struct gkyl_array *out, double val)
{
  gkyl_array_clear_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, val
  );
}

void
gkyl_array_accumulate_cu(struct gkyl_array *out, double a, const struct gkyl_array *inp)
{
  gkyl_array_accumulate_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev
  );
}

void
gkyl_array_accumulate_offset_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int coff
)
{
  int nblocks = gkyl_int_div_up(out->size, out->nthreads);
  gkyl_array_accumulate_offset_cu_kernel<<<nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, coff
  );
}

void
gkyl_array_set_cu(struct gkyl_array *out, double a, const struct gkyl_array *inp)
{
  gkyl_array_set_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev
  );
}

void
gkyl_array_set_offset_ncoeff_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int ncoeff, int inp_offset,
  int out_offset
)
{
  if (ncoeff == 0 || out->size == 0) {
    return;
  }
  int nblocks = gkyl_int_div_up(out->size, out->nthreads);
  gkyl_array_set_offset_ncoeff_cu_kernel<<<nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, ncoeff, inp_offset, out_offset
  );
}

void
gkyl_array_scale_cu(struct gkyl_array *out, double a)
{
  gkyl_array_set_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, out->on_dev
  );
}

void
gkyl_array_scale_by_cell_cu(struct gkyl_array *out, const struct gkyl_array *a)
{
  gkyl_array_scale_by_cell_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a->on_dev
  );
}

void
gkyl_array_divide_by_cell_cu(struct gkyl_array *out, const struct gkyl_array *a)
{
  gkyl_array_divide_by_cell_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a->on_dev
  );
}

void
gkyl_array_shiftc_cu(struct gkyl_array *out, double a, unsigned k)
{
  gkyl_array_shiftc_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, k
  );
}

void
gkyl_array_min_by_cell_cu(struct gkyl_array *out, const struct gkyl_array *inp, double a)
{
  gkyl_array_min_by_cell_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, inp->on_dev, a
  );
}

// Range-based methods
// Range-based methods need to inverse index from linc to idx.
// Must use gkyl_sub_range_inv_idx so that linc=0 maps to idxc={1,1,...}
// since range can be a subrange.
// Then, convert back to a linear index on the super-range.
// This super range can include ghost cells and thus linear index will have
// have jumps over ghost cells.

__global__ void
gkyl_array_clear_range_cu_kernel(struct gkyl_array *out, double val, struct gkyl_range range)
{
  long n = NCOM(out);
  int idx[GKYL_MAX_DIM];
  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2] = val;
    }
  }
}

__global__ void
gkyl_array_accumulate_range_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, struct gkyl_range range
)
{
  long outnc = NCOM(out), inpnc = NCOM(inp);
  long n = outnc < inpnc ? outnc : inpnc;
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  long c = linc2 % n;
  long idx1 = linc2 / n;
  // get corresponding linc1 index for inp and out
  // (one of these will not be contiguous if outnc!=inpnc)
  long linc2_in = c + inpnc * idx1;
  long linc2_out = c + outnc * idx1;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2_out] += a * inp_d[linc2_in];
    }
  }
}

__global__ void
gkyl_array_accumulate_offset_range_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int coff, struct gkyl_range range
)
{
  long outnc = NCOM(out), inpnc = NCOM(inp);
  long n;
  int outoff, inpoff;
  if (outnc < inpnc) {
    n = outnc;
    outoff = 0;
    inpoff = coff;
  } else {
    n = inpnc;
    outoff = coff;
    inpoff = 0;
  }
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  long c = linc2 % n;
  long idx1 = linc2 / n;
  // get corresponding linc1 index for inp and out
  // (one of these will not be contiguous if outnc!=inpnc)
  long linc2_in = c + inpnc * idx1;
  long linc2_out = c + outnc * idx1;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2_out + outoff] += a * inp_d[linc2_in + inpoff];
    }
  }
}

__global__ void
gkyl_array_set_range_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, struct gkyl_range out_range,
  struct gkyl_range inp_range
)
{
  long outnc = NCOM(out), inpnc = NCOM(inp);
  long n = outnc < inpnc ? outnc : inpnc;
  int idx_out[GKYL_MAX_DIM], idx_inp[GKYL_MAX_DIM];

  int ndim = inp_range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = inp_range.iac[ndim - 1] > 0 ? inp_range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  long c = linc2 % n;
  long idx1 = linc2 / n;
  // get corresponding linc1 index for inp and out
  // (one of these will not be contiguous if outnc!=inpnc)
  long linc2_in = c + inpnc * idx1;
  long linc2_out = c + outnc * idx1;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < inp_range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&out_range, ac1 * linc1, idx_out);
    gkyl_sub_range_inv_idx(&inp_range, ac1 * linc1, idx_inp);
    long start_out = gkyl_range_idx(&out_range, idx_out);
    long start_inp = gkyl_range_idx(&inp_range, idx_inp);

    double *out_d = (double *)gkyl_array_fetch(out, start_out);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start_inp);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2_out] = a * inp_d[linc2_in];
    }
  }
}

__global__ void
gkyl_array_set_offset_ncoeff_range_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int ncoeff, int inp_offset,
  int out_offset, struct gkyl_range range
)
{
  long outnc = NCOM(out), inpnc = NCOM(inp);
  long n = ncoeff;
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  long c = linc2 % n;
  long idx1 = linc2 / n;
  // get corresponding linc1 index for inp and out
  // (one of these will not be contiguous if outnc!=inpnc)
  long linc2_in = c + inpnc * idx1;
  long linc2_out = c + outnc * idx1;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2_out + out_offset] = a * inp_d[linc2_in + inp_offset];
    }
  }
}

__global__ void
gkyl_array_shiftc_range_cu_kernel(
  struct gkyl_array *out, double a, unsigned k, struct gkyl_range range
)
{
  long ncomp = NCOM(out);
  int idx[GKYL_MAX_DIM];
  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension).
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + ncomp*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    // do operation on contiguous data block
    if (linc2 * ncomp < ncomp * ac1) {
      out_d[linc2 * ncomp + k] += a;
    }
  }
}

__global__ void
gkyl_array_min_by_cell_range_cu_kernel(
  struct gkyl_array *out, const struct gkyl_array *inp, double a, struct gkyl_range range
)
{
  long ncomp = NCOM(out);
  int idx[GKYL_MAX_DIM];
  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension).
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + ncomp*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);
    // do operation on contiguous data block
    if (linc2 < ncomp * ac1) {
      out_d[linc2] = fmin(inp_d[linc2], a);
    }
  }
}

__global__ void
gkyl_array_copy_range_cu_kernel(
  struct gkyl_array *out, const struct gkyl_array *inp, struct gkyl_range out_range,
  struct gkyl_range inp_range
)
{
  int idx_out[GKYL_MAX_DIM], idx_inp[GKYL_MAX_DIM];
  long n = NCOM(out); // assume ncomp_in == ncomp_out
  int ndim = inp_range.ndim;
  // ac1 = size of last dimension in input range (fastest moving dimension)
  long ac1 = inp_range.iac[ndim - 1] > 0 ? inp_range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < inp_range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc1.
    // NOTE: the above necessarily applies only to inp_range
    gkyl_sub_range_inv_idx(&out_range, ac1 * linc1, idx_out);
    gkyl_sub_range_inv_idx(&inp_range, ac1 * linc1, idx_inp);
    long start_out = gkyl_range_idx(&out_range, idx_out);
    long start_inp = gkyl_range_idx(&inp_range, idx_inp);

    double *out_d = (double *)gkyl_array_fetch(out, start_out);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start_inp);
    // do operation on contiguous data block
    if (linc2 < n * ac1) {
      out_d[linc2] = inp_d[linc2];
    }
  }
}

__global__ void
gkyl_array_copy_to_buffer_cu_kernel(
  void *data, const struct gkyl_array *arr, struct gkyl_range range
)
{
  double *d_data = (double *)data;
  int idx[GKYL_MAX_DIM];
  long n = NCOM(arr); // assume ncomp_in == ncomp_out
  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so linear index of start of contiguous block is ac1*linc2.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    const double *arr_d = (const double *)gkyl_array_cfetch(arr, start);
    // read from contiguous data block
    if (linc2 < n * ac1) {
      d_data[linc2 + n * ac1 * linc1] = arr_d[linc2];
    }
  }
}

__global__ void
gkyl_array_copy_from_buffer_cu_kernel(
  struct gkyl_array *arr, const void *data, struct gkyl_range range
)
{
  int idx[GKYL_MAX_DIM];
  const double *d_data = (const double *)data;
  long n = NCOM(arr);

  // since input data is just a linear array, just stream through data linearly
  // linc = c + n*idx1 + n*ac1*idx2 + ...
  for (unsigned long linc = START_ID; linc < range.volume * n; linc += blockDim.x * gridDim.x) {
    int c = linc % n;
    long linc2 = linc / n; // = idx1 + ac1*idx2 + ...
    gkyl_sub_range_inv_idx(&range, linc2, idx);
    long start = gkyl_range_idx(&range, idx);

    double *arr_data = (double *)gkyl_array_fetch(arr, start);
    arr_data[c] = d_data[linc];
  }
}

__global__ void
gkyl_array_copy_to_buffer_fn_cu_kernel(
  void *data, const struct gkyl_array *arr, struct gkyl_range range, struct gkyl_array_copy_func *cf
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += blockDim.x * gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&range, idx);

    const double *inp = (const double *)gkyl_array_cfetch(arr, linc);
    double *out = (double *)gkyl_flat_fetch(data, arr->esznc * linc1);
    cf->func(arr->ncomp, out, inp, cf->ctx);
  }
}

__global__ void
gkyl_array_flip_copy_to_buffer_fn_cu_kernel(
  void *data, const struct gkyl_array *arr, int dir, struct gkyl_range range,
  struct gkyl_range buff_range, struct gkyl_array_copy_func *cf
)
{
  int idx[GKYL_MAX_DIM];
  int fidx[GKYL_MAX_DIM]; // flipped index

  int uplo = range.upper[dir] + range.lower[dir];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume;
       linc1 += blockDim.x * gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&range, linc1, idx);

    gkyl_copy_int_arr(range.ndim, idx, fidx);
    fidx[dir] = uplo - idx[dir];

    // convert back to a linear index on the super-range (with ghost cells)
    // linc and flipped linc (flinc) will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&range, idx);
    long flinc = gkyl_range_idx(&buff_range, fidx);

    const double *inp = (const double *)gkyl_array_cfetch(arr, linc);
    double *out = (double *)gkyl_flat_fetch(data, arr->esznc * flinc);
    cf->func(arr->ncomp, out, inp, cf->ctx);
  }
}

__global__ void
gkyl_array_max_by_cell_per_cell_avg_range_cu_kernel(
  struct gkyl_array *out, const struct gkyl_array *inp, struct gkyl_range range
)
{
  long outnc = NCOM(out), inpnc = NCOM(inp);
  // For ceil, we assume component counts match, or we limit to outnc
  long n = outnc;
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // In this kernel, linc2 corresponds directly to idx1 (the cell index in the contiguous strip)
  // We do not split by component 'c' here because the check on c=0 must gate the copy of c=1..N
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;

  // Note: linc2 acts as idx1 here.
  // We effectively handle all 'n' components for the cell at 'idx1' in this single thread.

  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index calculation (same as accumulate)
    // idx1 + ac1*idx2 + ...
    // We find the start linear index of the contiguous block (idx1=0)
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);

    // do operation on contiguous data block
    if (linc2 < ac1) {
      // Calculate specific cell pointers based on idx1 (linc2)
      // Note: out_d points to the start of the 'ac1' strip.
      // We offset by linc2 * n to get to the specific cell.
      long cell_offset_out = linc2 * outnc;
      long cell_offset_inp = linc2 * inpnc;

      // Check the condition on the 0-th component (Cell Average)
      if (out_d[cell_offset_out] < inp_d[cell_offset_inp]) {
        // If condition passed, copy ALL components for this cell
        for (int k = 0; k < n; ++k) {
          out_d[cell_offset_out + k] = inp_d[cell_offset_inp + k];
        }
      }
    }
  }
}

// Host-side wrappers for range-based array operations
void
gkyl_array_clear_range_cu(struct gkyl_array *out, double val, const struct gkyl_range *range)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, out->ncomp);

  gkyl_array_clear_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, val, *range
  );
}

void
gkyl_array_accumulate_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, min(out->ncomp, inp->ncomp));

  gkyl_array_accumulate_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, *range
  );
}

void
gkyl_array_accumulate_offset_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int coff,
  const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, min(out->ncomp, inp->ncomp));

  gkyl_array_accumulate_offset_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, coff, *range
  );
}

void
gkyl_array_set_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, min(out->ncomp, inp->ncomp));

  gkyl_array_set_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, *range, *range
  );
}

void
gkyl_array_set_range_to_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp,
  const struct gkyl_range *out_range, const struct gkyl_range *inp_range
)
{
  if (inp_range->volume > 0) {
    dim3 dimGrid, dimBlock;
    gkyl_get_array_range_kernel_launch_dims(
      &dimGrid, &dimBlock, *inp_range, min(out->ncomp, inp->ncomp)
    );

    gkyl_array_set_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
      out->on_dev, a, inp->on_dev, *out_range, *inp_range
    );
  }
}

void
gkyl_array_set_offset_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int coff,
  const struct gkyl_range *range
)
{
  gkyl_array_set_offset_ncoeff_range_cu(
    out, a, inp, min(out->ncomp, inp->ncomp), out->ncomp < inp->ncomp ? coff : 0,
    out->ncomp < inp->ncomp ? 0 : coff, range
  );
}

void
gkyl_array_set_offset_ncoeff_range_cu(
  struct gkyl_array *out, double a, const struct gkyl_array *inp, int ncoeff, int inp_offset,
  int out_offset, const struct gkyl_range *range
)
{
  if (ncoeff == 0 || range->volume == 0) {
    return;
  }
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, ncoeff);

  gkyl_array_set_offset_ncoeff_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, inp->on_dev, ncoeff, inp_offset, out_offset, *range
  );
}

void
gkyl_array_scale_range_cu(struct gkyl_array *out, double a, const struct gkyl_range *range)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, out->ncomp);

  gkyl_array_set_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, out->on_dev, *range, *range
  );
}

void
gkyl_array_shiftc_range_cu(
  struct gkyl_array *out, double a, unsigned k, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, 1);

  gkyl_array_shiftc_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, a, k, *range
  );
}

void
gkyl_array_min_by_cell_range_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, double a, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, out->ncomp);

  gkyl_array_min_by_cell_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, inp->on_dev, a, *range
  );
}

// Host-precomputed affine strip layout for zero-stack, coalesced double2 range copies.
struct copy_strip_desc {
  int n_outer;
  unsigned long off_out0;
  unsigned long off_inp0;
  unsigned long shape[GKYL_MAX_DIM];
  unsigned long stride_out[GKYL_MAX_DIM];
  unsigned long stride_inp[GKYL_MAX_DIM];
};

struct copy_strip_plan {
  struct copy_strip_desc desc;
  unsigned long nstrips;
  unsigned long strip_nelm;
  unsigned long total_nelm;
};

static bool
copy_range_can_use_strip_plan(
  const struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *out_range,
  const struct gkyl_range *inp_range
)
{
  if (out->type != GKYL_DOUBLE || inp->type != GKYL_DOUBLE) {
    return false;
  }
  if (out->ncomp != inp->ncomp || inp->ncomp == 0) {
    return false;
  }
  if (out_range->ndim != inp_range->ndim || out_range->ndim <= 0 ||
      out_range->ndim > GKYL_MAX_DIM) {
    return false;
  }
  for (int d = 0; d < inp_range->ndim; ++d) {
    if (gkyl_range_shape(out_range, d) != gkyl_range_shape(inp_range, d)) {
      return false;
    }
  }
  return true;
}

static struct copy_strip_plan
copy_build_strip_plan(
  const struct gkyl_range *out_range, const struct gkyl_range *inp_range, size_t ncomp
)
{
  struct copy_strip_plan plan = {};
  long delta = 1;
  int outer_end = inp_range->ndim;
  for (int d = inp_range->ndim - 1; d >= 0; --d) {
    long shape_d = gkyl_range_shape(inp_range, d);
    if (shape_d == 1 || (out_range->ac[d + 1] == delta && inp_range->ac[d + 1] == delta)) {
      delta *= shape_d;
      outer_end = d;
    } else {
      break;
    }
  }

  unsigned long nc = (unsigned long)ncomp;
  plan.desc.off_out0 = (unsigned long)gkyl_range_idx(out_range, out_range->lower) * nc;
  plan.desc.off_inp0 = (unsigned long)gkyl_range_idx(inp_range, inp_range->lower) * nc;
  plan.strip_nelm = (unsigned long)delta * nc;
  plan.total_nelm = (unsigned long)inp_range->volume * nc;
  plan.nstrips = (unsigned long)(inp_range->volume / delta);

  int n_outer = 0;
  for (int d = outer_end - 1; d >= 0; --d) {
    unsigned long sd = (unsigned long)gkyl_range_shape(inp_range, d);
    if (sd == 1UL) {
      continue;
    }
    unsigned long so = (unsigned long)out_range->ac[d + 1] * nc;
    unsigned long si = (unsigned long)inp_range->ac[d + 1] * nc;
    if (n_outer > 0 && so == plan.desc.shape[n_outer - 1] * plan.desc.stride_out[n_outer - 1] &&
        si == plan.desc.shape[n_outer - 1] * plan.desc.stride_inp[n_outer - 1]) {
      plan.desc.shape[n_outer - 1] *= sd;
    } else {
      plan.desc.shape[n_outer] = sd;
      plan.desc.stride_out[n_outer] = so;
      plan.desc.stride_inp[n_outer] = si;
      n_outer += 1;
    }
  }
  plan.desc.n_outer = n_outer;
  return plan;
}

static int
copy_cu_max_blocks(void)
{
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return 1024;
  }
  static std::atomic<int> cached_sm[64];
  if (dev >= 0 && dev < 64) {
    int sm = cached_sm[dev].load(std::memory_order_relaxed);
    if (sm > 0) {
      return sm * 8;
    }
  }
  int num_sms = 0;
  if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      num_sms <= 0) {
    return 1024;
  }
  if (dev >= 0 && dev < 64) {
    cached_sm[dev].store(num_sms, std::memory_order_relaxed);
  }
  return num_sms * 8;
}

static int
copy_cu_nblocks_1d(unsigned long nwork, int nthreads)
{
  unsigned long needed = (nwork + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  unsigned long cap = (unsigned long)copy_cu_max_blocks();
  if (needed > cap) {
    needed = cap;
  }
  return needed > 0UL ? (int)needed : 1;
}

static dim3
copy_cu_grid_2d(unsigned long nstrips, unsigned long strip_work, int nthreads)
{
  unsigned long cap = (unsigned long)copy_cu_max_blocks();
  unsigned long gy = nstrips < cap ? nstrips : cap;
  if (gy > 65535UL) {
    gy = 65535UL;
  }
  unsigned long needed_gx = (strip_work + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  unsigned long max_gx = cap / gy;
  if (max_gx < 1UL) {
    max_gx = 1UL;
  }
  unsigned long gx = needed_gx < max_gx ? needed_gx : max_gx;
  if (gx > 65535UL) {
    gx = 65535UL;
  }
  if (gx < 1UL) {
    gx = 1UL;
  }
  return dim3((unsigned int)gx, (unsigned int)gy, 1u);
}

static inline bool
copy_ptr_is_double2_aligned(const void *p)
{
  return (((uintptr_t)p) & 15u) == 0u;
}

static bool
copy_desc_strides_even(const struct copy_strip_desc *desc)
{
  for (int d = 0; d < desc->n_outer; ++d) {
    if ((desc->stride_out[d] & 1UL) != 0UL || (desc->stride_inp[d] & 1UL) != 0UL) {
      return false;
    }
  }
  return true;
}

static bool
copy_plan_is_self_noop(
  const struct gkyl_array *out, const struct gkyl_array *inp, const struct copy_strip_desc *desc
)
{
  if (out->data != inp->data || desc->off_out0 != desc->off_inp0) {
    return false;
  }
  for (int d = 0; d < desc->n_outer; ++d) {
    if (desc->stride_out[d] != desc->stride_inp[d]) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ static void
copy_strip_offsets(
  const struct copy_strip_desc &desc, unsigned long strip, unsigned long *off_out_p,
  unsigned long *off_inp_p
)
{
  unsigned long rem = strip;
  unsigned long off_out = desc.off_out0;
  unsigned long off_inp = desc.off_inp0;
#pragma unroll
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    if (d + 1 < desc.n_outer) {
      unsigned long sd = desc.shape[d];
      unsigned long q = rem % sd;
      rem /= sd;
      off_out += q * desc.stride_out[d];
      off_inp += q * desc.stride_inp[d];
    } else if (d + 1 == desc.n_outer) {
      off_out += rem * desc.stride_out[d];
      off_inp += rem * desc.stride_inp[d];
    }
  }
  *off_out_p = off_out;
  *off_inp_p = off_inp;
}

__global__ static void
gkyl_array_copy_flat_cu_kernel(double *out_d, const double *inp_d, unsigned long nelm)
{
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long linc = tid; linc < nelm; linc += stride) {
    out_d[linc] = inp_d[linc];
  }
}

__global__ static void
gkyl_array_copy_flat_vec2_cu_kernel(double *out_d, const double *inp_d, unsigned long nelm)
{
  unsigned long nvec = nelm >> 1;
  double2 *out_v = (double2 *)out_d;
  const double2 *inp_v = (const double2 *)inp_d;
  unsigned long tid = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long k = tid; k < nvec; k += stride) {
    out_v[k] = inp_v[k];
  }
  if ((nelm & 1UL) && tid == 0UL) {
    unsigned long tail = nelm - 1UL;
    out_d[tail] = inp_d[tail];
  }
}

__global__ static void
gkyl_array_copy_strided_cu_kernel(
  double *out_base, const double *inp_base, struct copy_strip_desc desc, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long tid_x = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride_x = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = (unsigned long)blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_out, off_inp;
    copy_strip_offsets(desc, strip, &off_out, &off_inp);
    double *out_d = out_base + off_out;
    const double *inp_d = inp_base + off_inp;
    for (unsigned long k = tid_x; k < strip_nelm; k += stride_x) {
      out_d[k] = inp_d[k];
    }
  }
}

__global__ static void
gkyl_array_copy_strided_vec2_cu_kernel(
  double *out_base, const double *inp_base, struct copy_strip_desc desc, unsigned long nstrips,
  unsigned long strip_nelm
)
{
  unsigned long nvec = strip_nelm >> 1;
  unsigned long tid_x = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * blockDim.x;
  unsigned long stride_x = (unsigned long)blockDim.x * gridDim.x;
  for (unsigned long strip = (unsigned long)blockIdx.y; strip < nstrips; strip += gridDim.y) {
    unsigned long off_out, off_inp;
    copy_strip_offsets(desc, strip, &off_out, &off_inp);
    double *out_d = out_base + off_out;
    const double *inp_d = inp_base + off_inp;
    double2 *out_v = (double2 *)out_d;
    const double2 *inp_v = (const double2 *)inp_d;
    for (unsigned long k = tid_x; k < nvec; k += stride_x) {
      out_v[k] = inp_v[k];
    }
    if ((strip_nelm & 1UL) && tid_x == 0UL) {
      unsigned long tail = strip_nelm - 1UL;
      out_d[tail] = inp_d[tail];
    }
  }
}

void
gkyl_array_copy_range_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  gkyl_array_copy_range_to_range_cu(out, inp, range, range);
}

void
gkyl_array_copy_range_to_range_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *out_range,
  const struct gkyl_range *inp_range
)
{
  if (inp_range->volume <= 0 || out_range->volume <= 0) {
    return;
  }

  if (copy_range_can_use_strip_plan(out, inp, out_range, inp_range)) {
    struct copy_strip_plan plan = copy_build_strip_plan(out_range, inp_range, inp->ncomp);
    if (plan.total_nelm == 0UL || copy_plan_is_self_noop(out, inp, &plan.desc)) {
      return;
    }

    double *out_base = (double *)out->data;
    const double *inp_base = (const double *)inp->data;
    const int nthreads = GKYL_DEFAULT_NUM_THREADS;

    if (plan.nstrips == 1UL) {
      double *out_p = out_base + plan.desc.off_out0;
      const double *inp_p = inp_base + plan.desc.off_inp0;
      if (plan.strip_nelm >= 2UL && copy_ptr_is_double2_aligned(out_p) &&
          copy_ptr_is_double2_aligned(inp_p)) {
        int nblocks = copy_cu_nblocks_1d(plan.strip_nelm >> 1, nthreads);
        gkyl_array_copy_flat_vec2_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          out_p, inp_p, plan.strip_nelm
        );
      } else {
        int nblocks = copy_cu_nblocks_1d(plan.strip_nelm, nthreads);
        gkyl_array_copy_flat_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          out_p, inp_p, plan.strip_nelm
        );
      }
      return;
    }

    bool use_vec2 = (plan.strip_nelm >= 2UL) && copy_ptr_is_double2_aligned(out_base) &&
                    copy_ptr_is_double2_aligned(inp_base) &&
                    (((plan.desc.off_out0 | plan.desc.off_inp0) & 1UL) == 0UL) &&
                    copy_desc_strides_even(&plan.desc);
    if (use_vec2) {
      dim3 grid = copy_cu_grid_2d(plan.nstrips, plan.strip_nelm >> 1, nthreads);
      gkyl_array_copy_strided_vec2_cu_kernel<<<grid, nthreads, 0, gkyl_cu_active_stream()>>>(
        out_base, inp_base, plan.desc, plan.nstrips, plan.strip_nelm
      );
    } else {
      dim3 grid = copy_cu_grid_2d(plan.nstrips, plan.strip_nelm, nthreads);
      gkyl_array_copy_strided_cu_kernel<<<grid, nthreads, 0, gkyl_cu_active_stream()>>>(
        out_base, inp_base, plan.desc, plan.nstrips, plan.strip_nelm
      );
    }
    return;
  }

  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *inp_range, inp->ncomp);

  gkyl_array_copy_range_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, inp->on_dev, *out_range, *inp_range
  );
}

void
gkyl_array_copy_to_buffer_cu(
  void *data, const struct gkyl_array *arr, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, arr->ncomp);

  gkyl_array_copy_to_buffer_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
    data, arr->on_dev, *range
  );
}

void
gkyl_array_copy_from_buffer_cu(
  struct gkyl_array *arr, const void *data, const struct gkyl_range *range
)
{
  int nelem = range->volume * arr->ncomp;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_int_div_up(nelem, nthreads);
  gkyl_array_copy_from_buffer_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    arr->on_dev, data, *range
  );
}

void
gkyl_array_copy_to_buffer_fn_cu(
  void *data, const struct gkyl_array *arr, const struct gkyl_range *range,
  struct gkyl_array_copy_func *cf
)
{
  if (range->volume > 0) {
    int nblocks = range->nblocks;
    int nthreads = range->nthreads;

    gkyl_array_copy_to_buffer_fn_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      data, arr->on_dev, *range, cf
    );
  }
}

void
gkyl_array_flip_copy_to_buffer_fn_cu(
  void *data, const struct gkyl_array *arr, int dir, const struct gkyl_range *range,
  struct gkyl_array_copy_func *cf
)
{
  if (range->volume > 0) {
    int nblocks = range->nblocks;
    int nthreads = range->nthreads;

    struct gkyl_range buff_range;
    gkyl_range_init(&buff_range, range->ndim, range->lower, range->upper);

    gkyl_array_flip_copy_to_buffer_fn_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      data, arr->on_dev, dir, *range, buff_range, cf
    );
  }
}

void
gkyl_array_max_by_cell_per_cell_avg_range_cu(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, 1);
  gkyl_array_max_by_cell_per_cell_avg_range_cu_kernel<<<
    dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(out->on_dev, inp->on_dev, *range);
}

// Each entry uses its own deterministic subsequence, independent of launch shape.
__global__ void
gkyl_array_randomize_cu_kernel(struct gkyl_array *out, double lo, double hi)
{
  double *out_d = (double *)out->data;
  for (size_t linc = START_ID; linc < NELM(out); linc += blockDim.x * gridDim.x) {
    curandStatePhilox4_32_10_t state;
    curand_init(42ULL, linc, 0, &state);
    double uniform = curand_uniform2_double(&state).x;
    out_d[linc] = lo == hi ? lo : fmin(hi, fmax(lo, fma(uniform, hi, (1.0 - uniform) * lo)));
  }
}

void
gkyl_array_randomize_cu(struct gkyl_array *out, double lo, double hi)
{
  if (NELM(out) == 0) {
    return;
  }
  gkyl_array_randomize_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, lo, hi
  );
}

__global__ void
gkyl_array_comp_op_abs_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  double *out_d = (double *)out->data;
  const double *in1_d = (const double *)in1->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (unsigned k = 0; k < NCOM(out); ++k) {
      out_d[linc * out->ncomp + k] = fabs(a * in1_d[linc * out->ncomp + k]);
    }
  }
}

__global__ void
gkyl_array_comp_op_inv_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  double *out_d = (double *)out->data;
  const double *in1_d = (const double *)in1->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (unsigned k = 0; k < NCOM(out); ++k) {
      out_d[linc * out->ncomp + k] = a / in1_d[linc * out->ncomp + k];
    }
  }
}

__global__ void
gkyl_array_comp_op_prod_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  double *out_d = (double *)out->data;
  const double *in1_d = (const double *)in1->data;
  const double *in2_d = (const double *)in2->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (unsigned k = 0; k < NCOM(out); ++k) {
      out_d[linc * out->ncomp + k] =
        a * in1_d[linc * out->ncomp + k] * in2_d[linc * out->ncomp + k] + b;
    }
  }
}

__global__ void
gkyl_array_comp_op_div_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  double *out_d = (double *)out->data;
  const double *in1_d = (const double *)in1->data;
  const double *in2_d = (const double *)in2->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (unsigned k = 0; k < NCOM(out); ++k) {
      out_d[linc * out->ncomp + k] =
        a * in1_d[linc * out->ncomp + k] / in2_d[linc * out->ncomp + k] + b;
    }
  }
}

__global__ void
gkyl_array_comp_op_axpby_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  double *out_d = (double *)out->data;
  const double *in1_d = (const double *)in1->data;
  const double *in2_d = (const double *)in2->data;
  for (unsigned long linc = START_ID; linc < NSIZE(out); linc += blockDim.x * gridDim.x) {
    for (unsigned k = 0; k < NCOM(out); ++k) {
      out_d[linc * out->ncomp + k] =
        a * in1_d[linc * out->ncomp + k] + b * in2_d[linc * out->ncomp + k];
    }
  }
}

void
gkyl_array_comp_op_cu(
  struct gkyl_array *out, enum gkyl_array_op op, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2
)
{
  switch (op) {
    case GKYL_ABS:
      gkyl_array_comp_op_abs_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, 0
      );
      return;
    case GKYL_INV:
      gkyl_array_comp_op_inv_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, 0
      );
      return;
    case GKYL_PROD:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_prod_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev
      );
      return;
    case GKYL_DIV:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_div_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev
      );
      return;
    case GKYL_AXPBY:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_axpby_cu_kernel<<<out->nblocks, out->nthreads, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev
      );
      return;
    default:
      assert(false);
      break;
  }
}

__global__ void
gkyl_array_comp_op_range_abs_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, struct gkyl_range range
)
{
  long nc = NCOM(out);
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so the first cell in the contiguous block is ac1*linc1.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *in1_d = (const double *)gkyl_array_cfetch(in1, start);
    // do operation on contiguous data block
    if (linc2 < nc * ac1) {
      out_d[linc2] = fabs(a * in1_d[linc2]);
    }
  }
}

__global__ void
gkyl_array_comp_op_range_inv_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, struct gkyl_range range
)
{
  long nc = NCOM(out);
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so the first cell in the contiguous block is ac1*linc1.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *in1_d = (const double *)gkyl_array_cfetch(in1, start);
    // do operation on contiguous data block
    if (linc2 < nc * ac1) {
      out_d[linc2] = a / in1_d[linc2];
    }
  }
}

__global__ void
gkyl_array_comp_op_range_prod_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, struct gkyl_range range
)
{
  long nc = NCOM(out);
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so the first cell in the contiguous block is ac1*linc1.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *in1_d = (const double *)gkyl_array_cfetch(in1, start);
    const double *in2_d = (const double *)gkyl_array_cfetch(in2, start);
    // do operation on contiguous data block
    if (linc2 < nc * ac1) {
      out_d[linc2] = a * in1_d[linc2] * in2_d[linc2] + b;
    }
  }
}

__global__ void
gkyl_array_comp_op_range_div_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, struct gkyl_range range
)
{
  long nc = NCOM(out);
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so the first cell in the contiguous block is ac1*linc1.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *in1_d = (const double *)gkyl_array_cfetch(in1, start);
    const double *in2_d = (const double *)gkyl_array_cfetch(in2, start);
    // do operation on contiguous data block
    if (linc2 < nc * ac1) {
      out_d[linc2] = a * in1_d[linc2] / in2_d[linc2] + b;
    }
  }
}

__global__ void
gkyl_array_comp_op_range_axpby_cu_kernel(
  struct gkyl_array *out, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, struct gkyl_range range
)
{
  long nc = NCOM(out);
  int idx[GKYL_MAX_DIM];

  int ndim = range.ndim;
  // ac1 = size of last dimension of range (fastest moving dimension)
  long ac1 = range.iac[ndim - 1] > 0 ? range.iac[ndim - 1] : 1;

  // 2D thread grid
  // linc2 = c + n*idx1 (contiguous data, including component index c, with idx1 = 0,.., ac1-1)
  long linc2 = threadIdx.y + blockIdx.y * blockDim.y;
  // linc1 = idx2 + ac2*idx3 + ...
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < range.volume / ac1;
       linc1 += gridDim.x * blockDim.x) {
    // full linear cell index (not including components) is
    // idx1 + ac1*idx2 + ac1*ac2*idx3 + ... = idx1 + ac1*linc1.
    // we want to find the start linear index of each contiguous data block,
    // which corresponds to idx1 = 0.
    // so the first cell in the contiguous block is ac1*linc1.
    gkyl_sub_range_inv_idx(&range, ac1 * linc1, idx);
    long start = gkyl_range_idx(&range, idx);

    double *out_d = (double *)gkyl_array_fetch(out, start);
    const double *in1_d = (const double *)gkyl_array_cfetch(in1, start);
    const double *in2_d = (const double *)gkyl_array_cfetch(in2, start);
    // do operation on contiguous data block
    if (linc2 < nc * ac1) {
      out_d[linc2] = a * in1_d[linc2] + b * in2_d[linc2];
    }
  }
}

void
gkyl_array_comp_op_range_cu(
  struct gkyl_array *out, enum gkyl_array_op op, double a, const struct gkyl_array *in1, double b,
  const struct gkyl_array *in2, const struct gkyl_range *range
)
{
  dim3 dimGrid, dimBlock;
  gkyl_get_array_range_kernel_launch_dims(&dimGrid, &dimBlock, *range, out->ncomp);

  switch (op) {
    case GKYL_ABS:
      gkyl_array_comp_op_range_abs_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, 0, *range
      );
      return;
    case GKYL_INV:
      gkyl_array_comp_op_range_inv_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, 0, *range
      );
      return;
    case GKYL_PROD:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_range_prod_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev, *range
      );
      return;
    case GKYL_DIV:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_range_div_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev, *range
      );
      return;
    case GKYL_AXPBY:
      assert(out->ncomp == in2->ncomp);
      assert(out->size == in2->size);
      gkyl_array_comp_op_range_axpby_cu_kernel<<<dimGrid, dimBlock, 0, gkyl_cu_active_stream()>>>(
        out->on_dev, a, in1->on_dev, b, in2->on_dev, *range
      );
      return;
    default:
      assert(false);
      break;
  }
}
