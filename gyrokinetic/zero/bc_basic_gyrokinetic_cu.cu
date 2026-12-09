/* -*- c++ -*- */

extern "C" {
#include <gkyl_bc_basic_gyrokinetic.h>
#include <gkyl_bc_basic_gyrokinetic_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
}

__global__ static void
gkyl_bc_basic_gyrokinetic_create_set_cu_dev_ptrs(
  int dir, enum gkyl_edge_loc edge, int cdim, enum gkyl_gyrokinetic_bc_type bctype,
  const struct gkyl_basis *basis, int ncomp, struct dg_bc_ctx *ctx,
  struct gkyl_array_copy_func *fout
)
{
  ctx->dir = dir;
  ctx->edge = edge;
  ctx->cdim = cdim;
  ctx->basis = basis;
  ctx->ncomp = ncomp;

  switch (bctype) {
    case GKYL_BC_GK_SPECIES_COPY:
      fout->func = copy_bc;
      break;

    case GKYL_BC_GK_SPECIES_FIXED_FUNC:
      assert(basis->poly_order == 1); // MF 2025/11/03: Hardcoded for now.
      assert(basis->b_type == GKYL_BASIS_MODAL_GKHYBRID); // MF 2025/11/03: Hardcoded for now.
      fout->func = phase_boundary_value_bc;
      break;

    case GKYL_BC_GK_SPECIES_ABSORB:
      fout->func = species_absorb_bc;
      break;

    case GKYL_BC_GK_SPECIES_REFLECT:
      fout->func = species_reflect_bc;
      break;

    case GKYL_BC_GK_SPECIES_BOUNDARY_VALUE:
      assert(basis->poly_order == 1); // MF 2025/11/03: Hardcoded for now.
      assert(basis->b_type == GKYL_BASIS_MODAL_GKHYBRID); // MF 2025/11/03: Hardcoded for now.
      fout->func = phase_boundary_value_bc;
      break;

    case GKYL_BC_GK_FIELD_BOUNDARY_VALUE:
      assert(basis->poly_order == 1); // MF 2025/11/03: Hardcoded for now.
      fout->func = conf_boundary_value_bc;
      break;

    default:
      assert(false); // bctype not supported in bc_basic_gyrokinetic.
      break;
  }
  fout->ctx = ctx;
}

struct gkyl_array_copy_func *
gkyl_bc_basic_gyrokinetic_create_arr_copy_func_cu(
  int dir, enum gkyl_edge_loc edge, int cdim, enum gkyl_gyrokinetic_bc_type bctype,
  const struct gkyl_basis *basis, int ncomp
)
{
  // Create host context and bc func structs.
  struct dg_bc_ctx *ctx = (struct dg_bc_ctx *)gkyl_malloc(sizeof(struct dg_bc_ctx));
  struct gkyl_array_copy_func *fout =
    (struct gkyl_array_copy_func *)gkyl_malloc(sizeof(struct gkyl_array_copy_func));
  fout->ctx = ctx;

  fout->flags = 0;
  GKYL_SET_CU_ALLOC(fout->flags);

  // Create device context and bc func structs.
  struct dg_bc_ctx *ctx_cu = (struct dg_bc_ctx *)gkyl_cu_malloc(sizeof(struct dg_bc_ctx));
  struct gkyl_array_copy_func *fout_cu =
    (struct gkyl_array_copy_func *)gkyl_cu_malloc(sizeof(struct gkyl_array_copy_func));

  gkyl_cu_memcpy(ctx_cu, ctx, sizeof(struct dg_bc_ctx), GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(fout_cu, fout, sizeof(struct gkyl_array_copy_func), GKYL_CU_MEMCPY_H2D);

  fout->ctx_on_dev = ctx_cu;

  gkyl_bc_basic_gyrokinetic_create_set_cu_dev_ptrs<<<1, 1, 0, gkyl_cu_active_stream()>>>(
    dir, edge, cdim, bctype, basis, ncomp, ctx_cu, fout_cu
  );

  // Set parent on_dev pointer.
  fout->on_dev = fout_cu;
  return fout;
}

__global__ static void
bc_basic_gk_copy_cu_ker(
  struct gkyl_range skin_r, struct gkyl_range ghost_r, int ncomp, struct gkyl_array *f_arr
)
{
  int sidx[GKYL_MAX_DIM];
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_r, linc1, sidx);
    gkyl_sub_range_inv_idx(&ghost_r, linc1, gidx);
    const double *inp = (const double *)gkyl_array_cfetch(f_arr, gkyl_range_idx(&skin_r, sidx));
    double *out = (double *)gkyl_array_fetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    for (int c = 0; c < ncomp; c++) {
      out[c] = inp[c];
    }
  }
}

__global__ static void
bc_basic_gk_absorb_cu_ker(struct gkyl_range ghost_r, int ncomp, struct gkyl_array *f_arr)
{
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < ghost_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&ghost_r, linc1, gidx);
    double *out = (double *)gkyl_array_fetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    for (int c = 0; c < ncomp; c++) {
      out[c] = 0.0;
    }
  }
}

__global__ static void
bc_basic_gk_reflect_cu_ker(
  int cdim, struct gkyl_range skin_r, struct gkyl_range ghost_r, int ncomp,
  struct gkyl_bc_basic_gk_reflect_signs signs, struct gkyl_array *f_arr
)
{
  int sidx[GKYL_MAX_DIM];
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_r, linc1, sidx);
    for (int d = 0; d < skin_r.ndim; d++) {
      gidx[d] = ghost_r.lower[d] + (sidx[d] - skin_r.lower[d]);
    }
    gidx[cdim] = ghost_r.upper[cdim] - (sidx[cdim] - skin_r.lower[cdim]);

    const double *inp = (const double *)gkyl_array_cfetch(f_arr, gkyl_range_idx(&skin_r, sidx));
    double *out = (double *)gkyl_array_fetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    for (int c = 0; c < ncomp; c++) {
      out[c] = signs.s[c] < 0 ? -inp[c] : inp[c];
    }
  }
}

__global__ static void
bc_basic_gk_field_bval_cu_ker(
  int cdim, int dir, enum gkyl_edge_loc edge, struct gkyl_range skin_r, struct gkyl_range ghost_r,
  struct gkyl_array *f_arr
)
{
  int sidx[GKYL_MAX_DIM];
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_r, linc1, sidx);
    gkyl_sub_range_inv_idx(&ghost_r, linc1, gidx);
    const double *inp = (const double *)gkyl_array_cfetch(f_arr, gkyl_range_idx(&skin_r, sidx));
    double *out = (double *)gkyl_array_fetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    conf_boundary_value_bc_eval(cdim, dir, edge, out, inp);
  }
}

__global__ static void
bc_basic_gk_phase_bval_cu_ker(
  int pdim, int dir, enum gkyl_edge_loc edge, struct gkyl_range skin_r, struct gkyl_range ghost_r,
  struct gkyl_array *f_arr
)
{
  int sidx[GKYL_MAX_DIM];
  int gidx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_r, linc1, sidx);
    gkyl_sub_range_inv_idx(&ghost_r, linc1, gidx);
    const double *inp = (const double *)gkyl_array_cfetch(f_arr, gkyl_range_idx(&skin_r, sidx));
    double *out = (double *)gkyl_array_fetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    phase_boundary_value_bc_eval(pdim, dir, edge, out, inp);
  }
}

__global__ static void
bc_basic_gk_buffer_fixed_func_cu_ker(
  int pdim, int dir, enum gkyl_edge_loc edge, struct gkyl_range ghost_r, double *buff_data,
  const struct gkyl_array *f_arr
)
{
  int gidx[GKYL_MAX_DIM];
  size_t nc = f_arr->ncomp;
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < ghost_r.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&ghost_r, linc1, gidx);
    const double *inp = (const double *)gkyl_array_cfetch(f_arr, gkyl_range_idx(&ghost_r, gidx));
    double *out = buff_data + linc1 * nc;
    phase_boundary_value_bc_eval(pdim, dir, edge, out, inp);
  }
}

void
gkyl_bc_basic_gyrokinetic_buffer_fixed_func_cu(
  const struct gkyl_bc_basic_gyrokinetic *up, struct gkyl_array *buff_arr, struct gkyl_array *f_arr
)
{
  if (up->ghost_r->volume > 0) {
    int nblocks = up->ghost_r->nblocks, nthreads = up->ghost_r->nthreads;
    bc_basic_gk_buffer_fixed_func_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->pdim, up->dir, up->edge, *up->ghost_r, (double *)buff_arr->data, f_arr->on_dev
    );
  }
}

void
gkyl_bc_basic_gyrokinetic_advance_cu(
  const struct gkyl_bc_basic_gyrokinetic *up, struct gkyl_array *buff_arr, struct gkyl_array *f_arr
)
{
  if (up->bctype == GKYL_BC_GK_SPECIES_FIXED_FUNC) {
    gkyl_array_copy_from_buffer(f_arr, buff_arr->data, up->ghost_r);
    return;
  }

  if (up->skin_r->volume == 0) {
    return;
  }

  int nblocks = up->skin_r->nblocks, nthreads = up->skin_r->nthreads;
  switch (up->bctype) {
    case GKYL_BC_GK_SPECIES_COPY:
      bc_basic_gk_copy_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        *up->skin_r, *up->ghost_r, up->ncomp, f_arr->on_dev
      );
      break;

    case GKYL_BC_GK_SPECIES_ABSORB:
      bc_basic_gk_absorb_cu_ker<<<
        up->ghost_r->nblocks, up->ghost_r->nthreads, 0, gkyl_cu_active_stream()>>>(
        *up->ghost_r, up->ncomp, f_arr->on_dev
      );
      break;

    case GKYL_BC_GK_SPECIES_REFLECT:
      bc_basic_gk_reflect_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->cdim, *up->skin_r, *up->ghost_r, up->ncomp, up->reflect_signs, f_arr->on_dev
      );
      break;

    case GKYL_BC_GK_SPECIES_BOUNDARY_VALUE:
      bc_basic_gk_phase_bval_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->pdim, up->dir, up->edge, *up->skin_r, *up->ghost_r, f_arr->on_dev
      );
      break;

    case GKYL_BC_GK_FIELD_BOUNDARY_VALUE:
      bc_basic_gk_field_bval_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->cdim, up->dir, up->edge, *up->skin_r, *up->ghost_r, f_arr->on_dev
      );
      break;

    default:
      assert(false);
      break;
  }
}
