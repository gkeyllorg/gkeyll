/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_util.h>
}

// One thread per block of a cell.
__global__ static void
dg_conf_nodal_apply_cu_kernel(
  const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op, struct gkyl_range range,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  dg_conf_nodal_kern_t kernel = dg_conf_nodal_op_kernel(up, op);
  int num_basis = dg_conf_nodal_op_num_basis(up, op);
  int num_blocks = fin->ncomp / num_basis;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < range.volume * num_blocks;
       linc += gridDim.x * blockDim.x) {
    int block = linc % num_blocks;
    gkyl_sub_range_inv_idx(&range, linc / num_blocks, idx);
    long loc = gkyl_range_idx(&range, idx);
    kernel(
      &((const double *)gkyl_array_cfetch(fin, loc))[block * num_basis],
      &((double *)gkyl_array_fetch(fout, loc))[block * num_basis]
    );
  }
}

void
dg_conf_nodal_apply_cu(
  const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op, const struct gkyl_range *range,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  long num_items = range->volume * (fin->ncomp / dg_conf_nodal_op_num_basis(up, op));
  int nthreads = range->nthreads;
  int nblocks = (num_items + nthreads - 1) / nthreads;
  dg_conf_nodal_apply_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, op, *range, fin->on_dev, fout->on_dev
  );
}

__global__ static void
dg_conf_nodal_set_cu_dev_ptrs(struct gkyl_dg_conf_nodal *up)
{
  dg_conf_nodal_choose_kernels(up);
}

struct gkyl_dg_conf_nodal *
gkyl_dg_conf_nodal_cu_dev_inew(const struct gkyl_dg_conf_nodal_inp *inp)
{
  struct gkyl_dg_conf_nodal *up = (struct gkyl_dg_conf_nodal *)gkyl_malloc(sizeof(*up));
  // The host copy keeps the host kernels: the updater converts host arrays too.
  dg_conf_nodal_setup(up, inp);
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_conf_nodal *up_cu = (struct gkyl_dg_conf_nodal *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  dg_conf_nodal_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
