/* -*- c++ -*- */

extern "C" {
#include <limits.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_proj_on_basis_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// One thread per (cell, coefficient) of the owned cells, coefficients fastest,
// so neighboring threads write neighboring doubles of a cell. Accumulating the
// sub-range linear index in a scalar avoids a dynamically indexed local array,
// keeping device resource usage at STACK:0 LOCAL:0.
__global__ static void
proj_on_basis_staged_scatter_cu_ker(
  struct gkyl_array *out, const double *GKYL_RESTRICT chunk, struct gkyl_range block, long first,
  long num_cells, int num_coeff
)
{
  unsigned long long num_elem = (unsigned long long)num_cells * (unsigned long long)num_coeff;
  for (unsigned long long linc = (unsigned long long)threadIdx.x +
                                 (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x;
       linc < num_elem; linc += (unsigned long long)blockDim.x * (unsigned long long)gridDim.x) {
    long cell = (long)(linc / (unsigned long long)num_coeff);
    int coeff = (int)(linc % (unsigned long long)num_coeff);
    long rem = first + cell;
    long out_idx = block.ac[0];
    for (int i = 1; i <= block.ndim; ++i) {
      long quot = rem / block.iac[i];
      rem %= block.iac[i];
      out_idx += (quot + (long)block.lower[i - 1]) * block.ac[i];
    }
    double *out_d = (double *)gkyl_array_fetch(out, out_idx);
    out_d[coeff] = chunk[(size_t)cell * out->ncomp + (size_t)coeff];
  }
}

void
proj_on_basis_staged_scatter_cu(
  struct gkyl_array *out, const double *chunk, const struct gkyl_range *block, long first,
  long num_cells, int num_coeff
)
{
  if (num_cells <= 0 || num_coeff <= 0) {
    return;
  }
  if (num_cells > LONG_MAX / (long)num_coeff) {
    gkyl_exit("proj_on_basis_staged_scatter_cu: element count overflow");
  }
  long num_elem = num_cells * (long)num_coeff;
  int num_blocks = gkyl_cu_nblocks_capped(num_elem, GKYL_DEFAULT_NUM_THREADS, 65535);
  proj_on_basis_staged_scatter_cu_ker<<<
    num_blocks, GKYL_DEFAULT_NUM_THREADS, 0, gkyl_cu_active_stream()>>>(
    out->on_dev, chunk, *block, first, num_cells, num_coeff
  );
}
