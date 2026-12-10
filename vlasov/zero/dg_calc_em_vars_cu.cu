/* -*- c++ -*- */

#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_em_vars_priv.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_dg_calc_em_vars_set_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *temp_var
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * up->Ncomp;

    const double *em_d = (const double *)gkyl_array_cfetch(em, loc);
    int *cell_avg_magB2_d = (int *)gkyl_array_fetch(cell_avg_magB2, loc);

    up->em_calc_temp(em_d, (double *)gkyl_array_fetch(temp_var, loc));
    cell_avg_magB2_d[0] =
      up->em_set(count, As, xs, (const double *)gkyl_array_cfetch(temp_var, loc));
  }
}

__global__ static void
gkyl_dg_calc_em_vars_copy_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2, struct gkyl_array *out,
  struct gkyl_array *out_surf
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * up->Ncomp;

    const double *em_d = (const double *)gkyl_array_cfetch(em, loc);
    int *cell_avg_magB2_d = (int *)gkyl_array_fetch(cell_avg_magB2, loc);
    double *out_d = (double *)gkyl_array_fetch(out, loc);
    double *out_surf_d = (double *)gkyl_array_fetch(out_surf, loc);

    up->em_copy(count, xs, em_d, cell_avg_magB2_d, out_d, out_surf_d);
  }
}

void
gkyl_dg_calc_em_vars_advance_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *out, struct gkyl_array *out_surf
)
{
  gkyl_array_clear(up->temp_var, 0.0);
  struct gkyl_range conf_range = up->mem_range;

  gkyl_dg_calc_em_vars_set_cu_kernel<<<conf_range.nblocks, conf_range.nthreads>>>(
    up->on_dev, up->As->on_dev, up->xs->on_dev, conf_range, em->on_dev, cell_avg_magB2->on_dev,
    up->temp_var->on_dev
  );

  if (up->poly_order > 1) {
    bool status = gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    assert(status);
  }

  gkyl_dg_calc_em_vars_copy_cu_kernel<<<conf_range.nblocks, conf_range.nthreads>>>(
    up->on_dev, up->xs->on_dev, conf_range, em->on_dev, cell_avg_magB2->on_dev, out->on_dev,
    out_surf->on_dev
  );
}

__global__ void
gkyl_dg_calc_em_vars_div_b_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range conf_range, const struct gkyl_array *bvar_surf,
  const struct gkyl_array *bvar, struct gkyl_array *max_b, struct gkyl_array *div_b
)
{
  int cdim = up->cdim;
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&conf_range, idxc);

    const double *bvar_surf_c = (const double *)gkyl_array_cfetch(bvar_surf, linc);
    const double *bvar_d = (const double *)gkyl_array_cfetch(bvar, linc);

    double *max_b_d = (double *)gkyl_array_fetch(max_b, linc);
    double *div_b_d = (double *)gkyl_array_fetch(div_b, linc);

    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, idxc, idxl);
      gkyl_copy_int_arr(cdim, idxc, idxr);

      idxl[dir] = idxl[dir] - 1;
      idxr[dir] = idxr[dir] + 1;

      long linl = gkyl_range_idx(&conf_range, idxl);
      long linr = gkyl_range_idx(&conf_range, idxr);

      const double *bvar_surf_l = (const double *)gkyl_array_cfetch(bvar_surf, linl);
      const double *bvar_surf_r = (const double *)gkyl_array_cfetch(bvar_surf, linr);

      up->em_div_b[dir](
        up->conf_grid.dx, bvar_surf_l, bvar_surf_c, bvar_surf_r, bvar_d, max_b_d, div_b_d
      );
    }
  }
}

// Host-side wrapper for div(b) and max(|b_i|) variable calculations
void
gkyl_dg_calc_em_vars_div_b_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar, struct gkyl_array *max_b,
  struct gkyl_array *div_b
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_em_vars_div_b_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, bvar_surf->on_dev, bvar->on_dev, max_b->on_dev, div_b->on_dev
  );
}

__global__ void
gkyl_dg_calc_em_vars_limiter_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range conf_range, struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    em_vars_limiter_cell(up, &conf_range, idxc, em);
  }
}

__global__ void
gkyl_dg_calc_em_vars_divide_vol_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range mem_range, const struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < mem_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&mem_range, linc1, idxc);
    long loc = gkyl_range_idx(&mem_range, idxc);
    em_vars_divide_vol_cell(
      up, (const double *)gkyl_array_cfetch(up->vol_nodal, loc),
      (const double *)gkyl_array_cfetch(em, loc), (double *)gkyl_array_fetch(up->q, loc)
    );
  }
}

__global__ void
gkyl_dg_calc_em_vars_limiter_vol_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range conf_range, struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    em_vars_limiter_vol_cell(up, &conf_range, idxc, em);
  }
}

// Host-side wrapper for slope limiter of em variables
void
gkyl_dg_calc_em_vars_limiter_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (up->vol_nodal) {
    // The field divided by the volume element, in the cells of the limiter and their neighbors.
    assert(em->ncomp == up->q->ncomp);
    gkyl_dg_calc_em_vars_divide_vol_cu_kernel<<<up->mem_range.nblocks, up->mem_range.nthreads>>>(
      up->on_dev, up->mem_range, em->on_dev
    );
    gkyl_dg_calc_em_vars_limiter_vol_cu_kernel<<<nblocks, nthreads>>>(
      up->on_dev, *conf_range, em->on_dev
    );
    return;
  }
  gkyl_dg_calc_em_vars_limiter_cu_kernel<<<nblocks, nthreads>>>(up->on_dev, *conf_range, em->on_dev);
}

// CUDA kernel to set device pointers to em vars kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_calc_em_vars_set_cu_dev_ptrs(
  struct gkyl_dg_calc_em_vars *up, enum gkyl_basis_type b_type, int cdim, int poly_order,
  bool is_ExB, bool has_vol
)
{
  if (has_vol) {
    up->to_nodal = em_to_nodal_kernels[cdim - 1];
    up->to_modal = em_to_modal_kernels[cdim - 1];
  }
  if (is_ExB) {
    up->em_calc_temp = choose_em_calc_num_ExB_kern(b_type, cdim, poly_order);
    up->em_set = choose_em_set_ExB_kern(b_type, cdim, poly_order);
    up->em_copy = choose_em_copy_ExB_kern(b_type, cdim, poly_order);
  } else {
    up->em_calc_temp = choose_em_calc_BB_kern(b_type, cdim, poly_order);
    up->em_set = choose_em_set_bvar_kern(b_type, cdim, poly_order);
    up->em_copy = choose_em_copy_bvar_kern(b_type, cdim, poly_order);
    // Fetch the kernels in each direction
    for (int d = 0; d < cdim; ++d) {
      up->em_div_b[d] = choose_em_div_b_kern(d, b_type, cdim, poly_order);
      up->em_limiter[d] = choose_em_limiter_kern(d, cdim, poly_order);
    }
  }
}

gkyl_dg_calc_em_vars *
gkyl_dg_calc_em_vars_cu_dev_inew(const struct gkyl_dg_calc_em_vars_inp *inp)
{
  const struct gkyl_basis *cbasis = inp->cbasis;
  const struct gkyl_range *mem_range = inp->mem_range;
  const struct gkyl_array *center_frame = inp->center_frame;
  double limiter_fac = inp->limiter_fac;
  bool is_ExB = inp->is_ExB;
  struct gkyl_dg_calc_em_vars *up =
    (struct gkyl_dg_calc_em_vars *)gkyl_malloc(sizeof(gkyl_dg_calc_em_vars));

  up->conf_grid = *inp->conf_grid;
  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  int poly_order = cbasis->poly_order;
  enum gkyl_basis_type b_type = cbasis->b_type;
  up->cdim = cdim;
  up->poly_order = poly_order;
  up->mem_range = *mem_range;

  up->c = inp->c;
  // The device copy of the updater holds the device arrays; the host updater holds the arrays.
  struct gkyl_array *center_frame_ho = center_frame ? gkyl_array_acquire(center_frame) : 0;
  up->center_frame = center_frame_ho ? center_frame_ho->on_dev : 0;
  struct gkyl_array *vol_nodal_ho = 0, *q_ho = 0;
  if (inp->vol_nodal) {
    assert(poly_order == 1 && !is_ExB && inp->vol_nodal->ncomp == 1 << cdim);
    vol_nodal_ho = gkyl_array_acquire(inp->vol_nodal);
    q_ho = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nc, mem_range->volume);
  }
  up->vol_nodal = vol_nodal_ho ? vol_nodal_ho->on_dev : 0;
  up->q = q_ho ? q_ho->on_dev : 0;

  if (is_ExB) {
    up->Ncomp = 3;
  } else {
    up->Ncomp = 6;
  }

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = limiter_fac;
  }

  // There are Ncomp more linear systems to be solved
  // 6 components of bb and 3 components of E x B
  up->As = gkyl_nmat_cu_dev_new(up->Ncomp * mem_range->volume, nc, nc);
  up->xs = gkyl_nmat_cu_dev_new(up->Ncomp * mem_range->volume, nc, 1);
  up->mem = gkyl_nmat_linsolve_lu_cu_dev_new(up->As->num, up->As->nr);
  // 6 component temporary variable for either storing B_i B_j (for computing bb)
  // or (E x B)_i and B_i^2 (for computing E x B/|B|^2)
  up->temp_var = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nc, mem_range->volume);

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_em_vars *up_cu =
    (struct gkyl_dg_calc_em_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_em_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_em_vars), GKYL_CU_MEMCPY_H2D);

  dg_calc_em_vars_set_cu_dev_ptrs<<<1, 1>>>(
    up_cu, b_type, cdim, poly_order, is_ExB, vol_nodal_ho != 0
  );

  // set parent on_dev pointer
  up->on_dev = up_cu;

  up->center_frame = center_frame_ho;
  up->vol_nodal = vol_nodal_ho;
  up->q = q_ho;

  return up;
}
