/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_array_integrate.h>
#include <gkyl_array_integrate_priv.h>
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of components the integral of one array has (e.g. the heat flux tensor).
enum { ARRAY_INTEGRATE_MAX_COMP = 10 };

__global__ static void
gkyl_array_integrate_set_ker_cu(
  struct gkyl_array_integrate *up, enum gkyl_array_integrate_op op, struct gkyl_basis basis
)
{
  int ndim = basis.ndim, poly_order = basis.poly_order;

  if (op == GKYL_ARRAY_INTEGRATE_OP_NONE) {
    up->kernel = gkyl_array_integrate_none_ker_list_ser[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_ABS) {
    up->kernel = gkyl_array_integrate_abs_ker_list_ser[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_SQ) {
    up->kernel = gkyl_array_integrate_sq_ker_list_ser[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_SQ_WEIGHTED) {
    // The tensor basis coincides with the serendipity basis in 1D and at p=1 (as on the host).
    bool tensor_is_ser = basis.b_type == GKYL_BASIS_MODAL_TENSOR && (ndim == 1 || poly_order == 1);
    if (basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY || tensor_is_ser) {
      up->kernel = gkyl_array_integrate_sq_weighted_ker_list_ser[ndim - 1].kernels[poly_order - 1];
    } else if (basis.b_type == GKYL_BASIS_MODAL_GKHYBRID) {
      up->kernel =
        gkyl_array_integrate_sq_weighted_ker_list_gkhyb[ndim - 1].kernels[poly_order - 1];
    }
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_GRAD_SQ) {
    up->kernel = gkyl_array_integrate_gradsq_ker_list[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_GRADPERP_SQ) {
    up->kernel = gkyl_array_integrate_gradperpsq_ker_list[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_EPS_GRADPERP_SQ) {
    up->kernel = gkyl_array_integrate_epsgradperpsq_ker_list[ndim - 1].kernels[poly_order - 1];
  } else if (op == GKYL_ARRAY_INTEGRATE_OP_EPS_GRAD_SQ) {
    up->kernel = gkyl_array_integrate_epsgradsq_ker_list[ndim - 1].kernels[poly_order - 1];
  } else {
    assert(false);
  }
}

struct gkyl_array_integrate *
gkyl_array_integrate_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, int num_comp,
  enum gkyl_array_integrate_op op
)
{
  // Allocate space for new updater.
  struct gkyl_array_integrate *up =
    (struct gkyl_array_integrate *)gkyl_malloc(sizeof(struct gkyl_array_integrate));

  up->op = op;
  up->num_basis = basis->num_basis;
  up->num_comp = num_comp;
  up->use_gpu = true;
  for (int d = 0; d < grid->ndim; ++d) {
    up->dxSq[d] = grid->dx[d] * grid->dx[d];
  }

  assert(basis->poly_order > 0); // Need to check normalization for p=0.

  int ndim = basis->ndim;
  up->vol = 1.0;
  for (unsigned d = 0; d < ndim; ++d) {
    up->vol *= grid->dx[d] / 2.0;
  }

  assert(num_comp <= ARRAY_INTEGRATE_MAX_COMP);
  up->red = gkyl_segmented_reduce_new(num_comp);

  // Copy struct to device.
  struct gkyl_array_integrate *up_cu =
    (struct gkyl_array_integrate *)gkyl_cu_malloc(sizeof(struct gkyl_array_integrate));
  gkyl_cu_memcpy(up_cu, up, sizeof(struct gkyl_array_integrate), GKYL_CU_MEMCPY_H2D);

  // Set the kernel.
  gkyl_array_integrate_set_ker_cu<<<1, 1>>>(up_cu, op, *basis);

  up->on_dev = up_cu;

  return up;
}

// Integral over a range as a segmented sum with a single segment whose elements are the cells.
struct array_integrate_op {
  struct gkyl_array_integrate *up; // Device copy (non-const: the kernels take a mutable dxSq).
  const struct gkyl_array *fin; // Integrand.
  const struct gkyl_array *weight; // Weight, or NULL.
  struct gkyl_range range; // Range integrated over.
  struct gkyl_range weight_range; // Range of the weight.
  double factor; // Factor multiplying the integral.
  double *out; // Integral of each component.

  struct seg_ctx {};

  __device__ seg_ctx segment(long seg) const
  {
    return seg_ctx{};
  }

  __device__ void accumulate(const seg_ctx &ctx, long linc, double *acc) const
  {
    int idx[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&range, linc, idx);
    const double *fptr = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&range, idx));
    const double *wptr = 0;
    if (weight) {
      int widx[GKYL_MAX_DIM];
      for (int d = 0; d < weight_range.ndim; d++) {
        widx[d] = idx[d];
      }
      wptr = (const double *)gkyl_array_cfetch(weight, gkyl_range_idx(&weight_range, widx));
    }
    up->kernel(up->dxSq, up->vol * factor, up->num_comp, up->num_basis, wptr, fptr, acc);
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    out[comp] = value;
  }
};

void
gkyl_array_integrate_advance_cu(
  gkyl_array_integrate *up, const struct gkyl_array *fin, double factor,
  const struct gkyl_array *weight, const struct gkyl_range *range,
  const struct gkyl_range *weight_range, double *out
)
{
  struct array_integrate_op op = {up->on_dev,
                                  fin->on_dev,
                                  weight ? weight->on_dev : NULL,
                                  *range,
                                  weight ? *weight_range : *range,
                                  factor,
                                  out};
  seg_reduce_sum<ARRAY_INTEGRATE_MAX_COMP>(up->red, op, 1, range->volume, up->num_comp);
  // device synchronize required because out may be host pinned memory
  cudaDeviceSynchronize();
}
