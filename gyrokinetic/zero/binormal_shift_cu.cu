extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_binormal_shift.h>
#include <gkyl_binormal_shift_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

__global__ static void
binormal_shift_advance_cu_ker(
  struct gkyl_binormal_shift up, const struct gkyl_array *fin, struct gkyl_array *fout, int num_blk
)
{
  int idx[GKYL_MAX_DIM];
  unsigned long num = up.local.volume * num_blk;
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < num;
       linc += blockDim.x * gridDim.x) {
    // Consecutive threads take consecutive cells of the same block.
    int blk = linc / up.local.volume;
    gkyl_sub_range_inv_idx(&up.local, linc % up.local.volume, idx);
    binormal_shift_cell(&up, fin, fout, idx, blk);
  }
}

void
binormal_shift_advance_cu(
  const struct gkyl_binormal_shift *up, const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  int num_blk = fin->ncomp / up->num_basis;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_int_div_up(up->local.volume * num_blk, nthreads);
  binormal_shift_advance_cu_ker<<<nblocks, nthreads>>>(*up, fin->on_dev, fout->on_dev, num_blk);
}
