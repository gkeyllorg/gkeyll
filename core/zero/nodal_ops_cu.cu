/* -*- c++ -*- */

#include "gkyl_util.h"
#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_basis_ser_kernels.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_nodal_ops_priv.h>
}

// Generic indirect calls via device basis function pointers (fallback).
struct nodal_ops_cu_basis_table {
  const struct gkyl_basis *cbasis;

  __device__ void n2m(const double *fnodal, double *fmodal) const
  {
    cbasis->nodal_to_modal(fnodal, fmodal);
  }

  __device__ double eval(const double *node, const double *fmodal) const
  {
    return cbasis->eval_expand(node, fmodal);
  }
};

// Direct p1 serendipity calls to avoid nvlink indirect-call stack inflation.
template <int NDIM> struct nodal_ops_cu_ser_p1 {
  __device__ void n2m(const double *fnodal, double *fmodal) const
  {
    if (NDIM == 1) {
      nodal_to_modal_1d_ser_p1(fnodal, fmodal);
    } else if (NDIM == 2) {
      nodal_to_modal_2d_ser_p1(fnodal, fmodal);
    } else {
      nodal_to_modal_3d_ser_p1(fnodal, fmodal);
    }
  }

  __device__ double eval(const double *node, const double *fmodal) const
  {
    if (NDIM == 1) {
      return eval_expand_1d_ser_p1(node, fmodal);
    } else if (NDIM == 2) {
      return eval_expand_2d_ser_p1(node, fmodal);
    } else {
      return eval_expand_3d_ser_p1(node, fmodal);
    }
  }
};

template <class BASIS_OP, int MAX_NB>
__global__ static void
gkyl_nodal_ops_n2m_cu_kernel(
  const struct gkyl_basis *cbasis, BASIS_OP bop, struct gkyl_rect_grid grid,
  struct gkyl_range nrange, struct gkyl_range update_range, const struct gkyl_array *nodes,
  int num_comp, const struct gkyl_array *nodal_fld, struct gkyl_array *modal_fld
)
{
  int idx[GKYL_MAX_DIM];
  int num_basis = cbasis->num_basis;
  int cpoly_order = cbasis->poly_order;
  double fnodal[MAX_NB]; // to store nodal function values

  int nidx[3];
  long lin_nidx[MAX_NB];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&update_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&update_range, idx);

    for (int i = 0; i < num_basis; ++i) {
      const double *temp = (const double *)gkyl_array_cfetch(nodes, i);
      for (int j = 0; j < grid.ndim; j++) {
        if (cpoly_order == 1) {
          nidx[j] = (idx[j] - update_range.lower[j]) + (temp[j] + 1) / 2;
        }
        if (cpoly_order == 2) {
          nidx[j] = 2 * (idx[j] - update_range.lower[j]) + (temp[j] + 1);
        }
      }
      lin_nidx[i] = gkyl_range_idx(&nrange, nidx);
    }

    double *arr_p = (double *)gkyl_array_fetch(modal_fld, linc);

    for (int i = 0; i < num_comp; ++i) {
      // gather contiguous nodal values for component i directly without large stack staging
      for (int k = 0; k < num_basis; ++k) {
        const double *temp = (const double *)gkyl_array_cfetch(nodal_fld, lin_nidx[k]);
        fnodal[k] = temp[i];
      }
      // transform to modal expansion
      bop.n2m(fnodal, &arr_p[(size_t)num_basis * (size_t)i]);
    }
  }
}

void
gkyl_nodal_ops_n2m_cu(
  const struct gkyl_nodal_ops *nodal_ops, const struct gkyl_basis *cbasis,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, int num_comp, const struct gkyl_array *nodal_fld,
  struct gkyl_array *modal_fld
)
{
  if (!nodal_ops || !grid || !nrange || !update_range || !nodal_fld || !modal_fld ||
      nrange->volume <= 0 || update_range->volume <= 0) {
    return;
  }
  if (gkyl_nodal_ops_n2m_fast_cu(
        nodal_ops->basis_type, grid->ndim, nodal_ops->poly_order, (int)nodal_ops->nodes->size,
        num_comp, nodal_ops->nodes, nrange, update_range, nodal_fld, modal_fld
      )) {
    return;
  }
  int nthreads = (update_range->nthreads > 0 && update_range->nthreads <= 1024) ?
                   update_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(update_range->volume, nthreads, 65535);

  if (nodal_ops->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && nodal_ops->poly_order == 1) {
    if (grid->ndim == 1) {
      gkyl_nodal_ops_n2m_cu_kernel<nodal_ops_cu_ser_p1<1>, 2>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          cbasis, nodal_ops_cu_ser_p1<1>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
          num_comp, nodal_fld->on_dev, modal_fld->on_dev
        );
      return;
    } else if (grid->ndim == 2) {
      gkyl_nodal_ops_n2m_cu_kernel<nodal_ops_cu_ser_p1<2>, 4>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          cbasis, nodal_ops_cu_ser_p1<2>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
          num_comp, nodal_fld->on_dev, modal_fld->on_dev
        );
      return;
    } else if (grid->ndim == 3) {
      gkyl_nodal_ops_n2m_cu_kernel<nodal_ops_cu_ser_p1<3>, 8>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          cbasis, nodal_ops_cu_ser_p1<3>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
          num_comp, nodal_fld->on_dev, modal_fld->on_dev
        );
      return;
    }
  }

  gkyl_nodal_ops_n2m_cu_kernel<nodal_ops_cu_basis_table, 20>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      cbasis, nodal_ops_cu_basis_table{cbasis}, *grid, *nrange, *update_range,
      nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev, modal_fld->on_dev
    );
}

template <class BASIS_OP>
__global__ static void
gkyl_nodal_ops_m2n_cu_kernel(
  const struct gkyl_basis *cbasis, BASIS_OP bop, struct gkyl_rect_grid grid,
  struct gkyl_range nrange, struct gkyl_range update_range, const struct gkyl_array *nodes,
  int num_comp, struct gkyl_array *nodal_fld, const struct gkyl_array *modal_fld
)
{
  int idx[GKYL_MAX_DIM];
  int midx[GKYL_MAX_DIM];
  int num_basis = cbasis->num_basis;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)nrange.volume;
       linc1 += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&nrange, linc1, idx);
    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&nrange, idx);
    int node_idx = 0;
    for (int j = 0; j < grid.ndim; j++) {
      int mod = j == 0 ? 1 : 0;
      if (idx[j] == nrange.upper[j]) {
        midx[j] = idx[j] + update_range.lower[j] - 1;
        node_idx += 2 * j + mod;
      } else {
        midx[j] = idx[j] + update_range.lower[j];
      }
    }
    long lidx = gkyl_range_idx(&update_range, midx);
    const double *arr_p = (const double *)gkyl_array_cfetch(modal_fld, lidx);
    double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
    const double *node_i = (const double *)gkyl_array_cfetch(nodes, node_idx);
    for (int j = 0; j < num_comp; ++j) {
      temp[j] = bop.eval(node_i, &arr_p[(size_t)j * (size_t)num_basis]);
    }
  }
}

void
gkyl_nodal_ops_m2n_cu(
  const struct gkyl_nodal_ops *nodal_ops, const struct gkyl_basis *cbasis,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, int num_comp, struct gkyl_array *nodal_fld,
  const struct gkyl_array *modal_fld
)
{
  if (!nodal_ops || !grid || !nrange || !update_range || !nodal_fld || !modal_fld ||
      nrange->volume <= 0 || update_range->volume <= 0) {
    return;
  }
  if (gkyl_nodal_ops_m2n_fast_cu(
        nodal_ops->basis_type, grid->ndim, nodal_ops->poly_order, (int)nodal_ops->nodes->size,
        num_comp, grid, nrange, update_range, nodal_ops->nodes, nodal_fld, modal_fld
      )) {
    return;
  }
  int nthreads = (nrange->nthreads > 0 && nrange->nthreads <= 1024) ? nrange->nthreads :
                                                                      GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(nrange->volume, nthreads, 65535);

  if (nodal_ops->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && nodal_ops->poly_order == 1) {
    if (grid->ndim == 1) {
      gkyl_nodal_ops_m2n_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        cbasis, nodal_ops_cu_ser_p1<1>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
        num_comp, nodal_fld->on_dev, modal_fld->on_dev
      );
      return;
    } else if (grid->ndim == 2) {
      gkyl_nodal_ops_m2n_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        cbasis, nodal_ops_cu_ser_p1<2>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
        num_comp, nodal_fld->on_dev, modal_fld->on_dev
      );
      return;
    } else if (grid->ndim == 3) {
      gkyl_nodal_ops_m2n_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        cbasis, nodal_ops_cu_ser_p1<3>{}, *grid, *nrange, *update_range, nodal_ops->nodes->on_dev,
        num_comp, nodal_fld->on_dev, modal_fld->on_dev
      );
      return;
    }
  }

  gkyl_nodal_ops_m2n_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    cbasis, nodal_ops_cu_basis_table{cbasis}, *grid, *nrange, *update_range,
    nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev, modal_fld->on_dev
  );
}

template <class BASIS_OP>
__global__ static void
gkyl_nodal_ops_m2n_deflated_cu_kernel(
  const struct gkyl_basis *deflated_cbasis, BASIS_OP bop, struct gkyl_rect_grid deflated_grid,
  struct gkyl_range nrange, struct gkyl_range def_nrange, struct gkyl_range deflated_update_range,
  const struct gkyl_array *nodes, int num_comp, struct gkyl_array *nodal_fld,
  const struct gkyl_array *deflated_modal_fld, int extra_idx
)
{
  int idx[GKYL_MAX_DIM];
  int midx[GKYL_MAX_DIM];
  int num_basis = deflated_cbasis->num_basis;
  idx[deflated_grid.ndim] = extra_idx;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)def_nrange.volume;
       linc1 += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    // inverse index from linc1 to idxc
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idxc={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&def_nrange, linc1, idx);
    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&nrange, idx);
    int node_idx = 0;
    for (int j = 0; j < deflated_grid.ndim; j++) {
      int mod = j == 0 ? 1 : 0;
      if (idx[j] == def_nrange.upper[j]) {
        midx[j] = idx[j] + deflated_update_range.lower[j] - 1;
        node_idx += 2 * j + mod;
      } else {
        midx[j] = idx[j] + deflated_update_range.lower[j];
      }
    }
    long lidx = gkyl_range_idx(&deflated_update_range, midx);
    const double *arr_p = (const double *)gkyl_array_cfetch(deflated_modal_fld, lidx);
    double *temp = (double *)gkyl_array_fetch(nodal_fld, linc);
    const double *node_i = (const double *)gkyl_array_cfetch(nodes, node_idx);
    for (int j = 0; j < num_comp; ++j) {
      temp[j] = bop.eval(node_i, &arr_p[(size_t)j * (size_t)num_basis]);
    }
  }
}

void
gkyl_nodal_ops_m2n_deflated_cu(
  const struct gkyl_nodal_ops *nodal_ops, const struct gkyl_basis *deflated_cbasis,
  const struct gkyl_rect_grid *deflated_grid, const struct gkyl_range *nrange,
  const struct gkyl_range *deflated_nrange, const struct gkyl_range *deflated_update_range,
  int num_comp, struct gkyl_array *nodal_fld, const struct gkyl_array *deflated_modal_fld,
  int extra_idx
)
{
  if (!nodal_ops || !deflated_grid || !nrange || !deflated_nrange || !deflated_update_range ||
      !nodal_fld || !deflated_modal_fld || nrange->volume <= 0 || deflated_nrange->volume <= 0 ||
      deflated_update_range->volume <= 0) {
    return;
  }
  if (gkyl_nodal_ops_m2n_deflated_fast_cu(
        nodal_ops->basis_type, deflated_grid->ndim, nodal_ops->poly_order,
        (int)nodal_ops->nodes->size, num_comp, deflated_grid, nrange, deflated_nrange,
        deflated_update_range, nodal_ops->nodes, nodal_fld, deflated_modal_fld, extra_idx
      )) {
    return;
  }
  int nthreads = (deflated_nrange->nthreads > 0 && deflated_nrange->nthreads <= 1024) ?
                   deflated_nrange->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(deflated_nrange->volume, nthreads, 65535);

  if (nodal_ops->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && nodal_ops->poly_order == 1) {
    if (deflated_grid->ndim == 1) {
      gkyl_nodal_ops_m2n_deflated_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        deflated_cbasis, nodal_ops_cu_ser_p1<1>{}, *deflated_grid, *nrange, *deflated_nrange,
        *deflated_update_range, nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev,
        deflated_modal_fld->on_dev, extra_idx
      );
      return;
    } else if (deflated_grid->ndim == 2) {
      gkyl_nodal_ops_m2n_deflated_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        deflated_cbasis, nodal_ops_cu_ser_p1<2>{}, *deflated_grid, *nrange, *deflated_nrange,
        *deflated_update_range, nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev,
        deflated_modal_fld->on_dev, extra_idx
      );
      return;
    } else if (deflated_grid->ndim == 3) {
      gkyl_nodal_ops_m2n_deflated_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        deflated_cbasis, nodal_ops_cu_ser_p1<3>{}, *deflated_grid, *nrange, *deflated_nrange,
        *deflated_update_range, nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev,
        deflated_modal_fld->on_dev, extra_idx
      );
      return;
    }
  }

  gkyl_nodal_ops_m2n_deflated_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    deflated_cbasis, nodal_ops_cu_basis_table{deflated_cbasis}, *deflated_grid, *nrange,
    *deflated_nrange, *deflated_update_range, nodal_ops->nodes->on_dev, num_comp, nodal_fld->on_dev,
    deflated_modal_fld->on_dev, extra_idx
  );
}
