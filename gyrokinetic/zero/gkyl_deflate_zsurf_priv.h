// Private header: not for direct use
#pragma once

#include <math.h>
#include <gkyl_deflate_surf_kernels.h>
#include <assert.h>

struct gkyl_array;
struct gkyl_range;

typedef void (*deflate_zsurf_kernel)(const double *fld, double *deflated_fld);

typedef struct {
  deflate_zsurf_kernel kernels[3];
} deflate_zsurf_kernel_list;
typedef struct {
  deflate_zsurf_kernel_list list[2];
} deflate_zsurf_kernel_dim_list;

GKYL_CU_D static const deflate_zsurf_kernel_dim_list ser_deflate_zsurf_kernel_dim_list[] = {
  {.list = {{NULL, NULL, NULL}, {NULL, NULL, NULL}}},
  {.list = {{NULL, NULL, NULL}, {NULL, NULL, NULL}}},
  {
    .list =
      {{NULL, deflate_surfy_lower_2x_ser_p1, deflate_surfy_lower_2x_ser_p2},
       {NULL, deflate_surfy_upper_2x_ser_p1, deflate_surfy_upper_2x_ser_p2}},
  },
  {
    .list =
      {{NULL, deflate_surfz_lower_3x_ser_p1, deflate_surfz_lower_3x_ser_p2},
       {NULL, deflate_surfz_upper_3x_ser_p1, deflate_surfz_upper_3x_ser_p2}},
  },
};

struct gkyl_deflate_zsurf {
  int num_basis; // Number of basis functions in full basis
  int num_deflated_basis; // Number of basis functions in deflated basis
  int cdim; // Dimension of un-deflated grid
  enum gkyl_basis_type b_type; // Basis type
  int poly_order; // Polynomial order
  int edge; // Edge index (0 = lower, 1 = upper)
  deflate_zsurf_kernel kernel;
  uint32_t flags;
  struct gkyl_deflate_zsurf *on_dev; // pointer to itself or device data
  bool use_gpu;
};

static inline bool
deflate_zsurf_is_direct_p1(enum gkyl_basis_type b_type, int cdim, int edge, int poly_order)
{
  return b_type == GKYL_BASIS_MODAL_SERENDIPITY && poly_order == 1 && (cdim == 2 || cdim == 3) &&
         (edge == 0 || edge == 1);
}

GKYL_CU_D static deflate_zsurf_kernel
deflate_zsurf_choose_kernel(enum gkyl_basis_type basis_type, int dim, int edge, int poly_order)
{
  switch (basis_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_deflate_zsurf_kernel_dim_list[dim].list[edge].kernels[poly_order];

    default:
      assert(false);
      break;
  }

  return 0;
}

/**
 * Create new updater deflate a 2d (x,z)  or 3d (x,y,z) modal expansion to a 1d (x) modal expansion or 2d (x,y)
 * NV-GPU. See new() method for documentation.
 */
struct gkyl_deflate_zsurf *gkyl_deflate_zsurf_cu_dev_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *deflated_cbasis, int edge
);

#ifdef GKYL_HAVE_CUDA
EXTERN_C_BEG
/**
 * Positive activation probe for the non-RDC deflate_zsurf fast path
 * (gk_p2_deflate_fast_cu.cu): 2x/3x serendipity p=1,2 at the lower or upper edge.
 */
bool gkyl_deflate_zsurf_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int edge, int poly_order);

/**
 * Run one z-surface deflation through the fast path. Returns false for an unsupported basis/edge,
 * in which case the caller must launch the stock kernel.
 */
bool gkyl_deflate_zsurf_advance_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int edge, int poly_order, int num_basis,
  int num_deflated_basis, int zidx, const struct gkyl_range *range,
  const struct gkyl_range *deflated_range, const struct gkyl_array *field,
  struct gkyl_array *deflated_field, int ncomp
);
EXTERN_C_END
#endif
