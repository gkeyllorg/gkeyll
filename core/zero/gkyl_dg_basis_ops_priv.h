#pragma once

#include <gkyl_dg_basis_ops.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA
EXTERN_C_BEG
/**
 * Evaluate the an array containing a DG field
 * at a specific coordinate in the grid on the NVIDIA gpu. 
 *
 * @param arr Array with DG expansion.
 * @param coord Coordinate to evaluate at.
 * @param basis DG basis object (must be on the GPU if arr is on GPU).
 * @param grid Grid object.
 * @param rng Range object (should contain coord).
 * @param out Evaluation of the array at coord (on GPU if arr is on GPU).
 **/
void gkyl_dg_basis_ops_eval_array_at_coord_comp_cu(
  const struct gkyl_array *arr, const double *coord, const struct gkyl_basis *basis,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *rng, double *out
);

/**
 * Positive activation probe for the non-RDC eval_array_at_coord fast path
 * (dg_core_ops_fast_cu.cu): serendipity 1x/2x/3x p=0,1,2 and gkhyb 1x1v/1x2v/2x2v/3x2v p=1.
 */
bool gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
);

/**
 * Run the evaluation through the fast path. Returns false for an unsupported basis, in which case
 * the caller must launch the stock kernel.
 */
bool gkyl_dg_basis_ops_eval_array_at_coord_comp_fast_cu(
  const struct gkyl_array *arr, const double *coord, const struct gkyl_basis *basis,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *rng, double *out
);
EXTERN_C_END
#endif
