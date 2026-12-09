/* -*- c++ -*- */

#include <gkyl_array_reduce_cu_priv.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_array_dg_reduce.h>
#include <gkyl_array_dg_reduce_priv.h>
#include <gkyl_basis.h>
}

// Complete a reduction, synchronizing only when out_d is memory the host can read back (host,
// page-locked, managed, or unregistered host memory). A pure device pointer is consumed by later
// stream-ordered device work, so a full device synchronize there is an unnecessary pipeline stall.
// cudaPointerGetAttributes reports cudaErrorInvalidValue for plain host pointers on some drivers,
// so that error is always cleared before falling back to a synchronize.
static void
array_reduce_sync_out_cu(double *out_d)
{
  if (out_d == nullptr) {
    return;
  }
  cudaPointerAttributes attr;
  cudaError_t err = cudaPointerGetAttributes(&attr, out_d);
  if (err != cudaSuccess) {
    if (err == cudaErrorInvalidValue) {
      cudaGetLastError(); // clear only the invalid-pointer error for host memory.
    }
    if (gkyl_cu_capture_active()) {
      gkyl_cu_capture_abort_mark();
      return;
    }
    cudaDeviceSynchronize();
    return;
  }
  if (attr.type != cudaMemoryTypeDevice) {
    if (gkyl_cu_capture_active()) {
      gkyl_cu_capture_abort_mark();
      return;
    }
    cudaDeviceSynchronize();
  }
}

// Parent-array linear index of the loc-th cell of a (sub-)range. This mirrors
// gkyl_sub_range_inv_idx + gkyl_range_idx without materializing the index array,
// which would otherwise be spilled to the stack in these kernels.
__device__ static __forceinline__ long
array_reduce_range_start(const struct gkyl_range *range, long loc)
{
  long start = range->ac[0];
  long n = loc;
  for (int i = 1; i <= range->ndim; ++i) {
    start += ((int)(n / range->iac[i]) + range->lower[i - 1]) * range->ac[i];
    n = n % range->iac[i];
  }
  return start;
}

// The reduction kernels below run a grid-stride loop over chunks of blockDim.x cells with 64-bit
// cell indices, so that arrays and ranges of 2^32 or more cells are reduced in full with the grid
// capped by gkyl_array_grid_stride_nblocks. Each chunk is reduced by the block and combined into
// out with one atomic, exactly as one block of the one-cell-per-thread launch did, so the per-chunk
// partial results do not depend on the grid size. The chunk loop bounds are uniform across the
// block, so every thread of the block reaches each __syncthreads inside array_reduce_block.

template <unsigned int BLOCKSIZE>
__global__ void
dg_arrayMax_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = inp->size;
  size_t nComp = inp->ncomp;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const double *inp_d = (const double *)inp->data;

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = -DBL_MAX;
    if (linc < nCells) {
      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[linc * nComp + comp * basis->num_basis], arr_nodal, k);
        f = fmax(f, arr_nodal[k]);
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_MAX, true>(temp, f, &out[0]);
  }
}

template <unsigned int BLOCKSIZE>
__global__ void
dg_arrayMax_range_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range range
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = range.volume;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = -DBL_MAX;
    if (linc < nCells) {
      long start = array_reduce_range_start(&range, linc);
      const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);

      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[comp * basis->num_basis], arr_nodal, k);
        f = fmax(f, arr_nodal[k]);
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_MAX, true>(temp, f, &out[0]);
  }
}

void
gkyl_array_dg_reducec_max_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, -DBL_MAX);
  if (inp->size > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(inp->size, nthreads);
    dg_arrayMax_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis);
  }
  array_reduce_sync_out_cu(out_d);
}

void
gkyl_array_dg_reducec_range_max_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range *range
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, -DBL_MAX);
  if (range->volume > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(range->volume, nthreads);
    dg_arrayMax_range_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis, *range);
  }
  array_reduce_sync_out_cu(out_d);
}

template <unsigned int BLOCKSIZE>
__global__ void
dg_arrayMin_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = inp->size;
  size_t nComp = inp->ncomp;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const double *inp_d = (const double *)inp->data;

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = DBL_MAX;
    if (linc < nCells) {
      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[linc * nComp + comp * basis->num_basis], arr_nodal, k);
        f = fmin(f, arr_nodal[k]);
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_MIN, true>(temp, f, &out[0]);
  }
}

template <unsigned int BLOCKSIZE>
__global__ void
dg_arrayMin_range_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range range
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = range.volume;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = DBL_MAX;
    if (linc < nCells) {
      long start = array_reduce_range_start(&range, linc);
      const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);

      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[comp * basis->num_basis], arr_nodal, k);
        f = fmin(f, arr_nodal[k]);
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_MIN, true>(temp, f, &out[0]);
  }
}

void
gkyl_array_dg_reducec_min_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, DBL_MAX);
  if (inp->size > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(inp->size, nthreads);
    dg_arrayMin_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis);
  }
  array_reduce_sync_out_cu(out_d);
}

void
gkyl_array_dg_reducec_range_min_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range *range
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, DBL_MAX);
  if (range->volume > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(range->volume, nthreads);
    dg_arrayMin_range_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis, *range);
  }
  array_reduce_sync_out_cu(out_d);
}

template <unsigned int BLOCKSIZE>
__global__ void
dg_arraySum_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = inp->size;
  size_t nComp = inp->ncomp;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const double *inp_d = (const double *)inp->data;

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = 0;
    if (linc < nCells) {
      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[linc * nComp + comp * basis->num_basis], arr_nodal, k);
        f += arr_nodal[k];
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_SUM, true>(temp, f, &out[0]);
  }
}

template <unsigned int BLOCKSIZE>
__global__ void
dg_arraySum_range_blockRedAtomic_cub(
  const struct gkyl_array *inp, double *out, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range range
)
{
  // Specialize BlockReduce for type double.
  typedef cub::BlockReduce<double, BLOCKSIZE> BlockReduceT;

  // Allocate temporary storage in shared memory.
  __shared__ typename BlockReduceT::TempStorage temp;

  size_t nCells = range.volume;
  int num_nodes = basis->num_quad;
  const int num_nodes_max = 27; // MF 2025/01/15: hard coded to p=2 3x for now.

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t chunk = (size_t)blockIdx.x * blockDim.x; chunk < nCells; chunk += stride) {
    size_t linc = chunk + threadIdx.x;

    double f = 0;
    if (linc < nCells) {
      long start = array_reduce_range_start(&range, linc);
      const double *inp_d = (const double *)gkyl_array_cfetch(inp, start);

      double arr_nodal[num_nodes_max];
      for (int k = 0; k < num_nodes; ++k) {
        basis->modal_to_quad_nodal(&inp_d[comp * basis->num_basis], arr_nodal, k);
        f += arr_nodal[k];
      }
    }
    array_reduce_block<BLOCKSIZE, GKYL_SUM, true>(temp, f, &out[0]);
  }
}

void
gkyl_array_dg_reducec_sum_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, 0.0);
  if (inp->size > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(inp->size, nthreads);
    dg_arraySum_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis);
  }
  array_reduce_sync_out_cu(out_d);
}

void
gkyl_array_dg_reducec_range_sum_cu(
  double *out_d, const struct gkyl_array *inp, int comp, const struct gkyl_basis *basis,
  const struct gkyl_range *range
)
{
  const int nthreads = GKYL_DEFAULT_NUM_THREADS;
  array_reduce_init_cu_kernel<<<1, 1, 0, gkyl_cu_active_stream()>>>(out_d, 1, 0.0);
  if (range->volume > 0) {
    int nblocks = gkyl_array_grid_stride_nblocks(range->volume, nthreads);
    dg_arraySum_range_blockRedAtomic_cub<nthreads>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(inp->on_dev, out_d, comp, basis, *range);
  }
  array_reduce_sync_out_cu(out_d);
}
