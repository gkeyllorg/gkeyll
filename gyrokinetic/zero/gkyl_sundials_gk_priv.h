#pragma once

#include <gkyl_sundials_gk.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <math.h>
#include <sundials/sundials_context.h>

struct gkyl_sundials_gk {
  SUNContext ctx; // Shared context; must outlive its vectors and steppers.
};

// One scale per modal field in a cell. rms_factor is 1/2^ndim for an orthonormal basis.
GKYL_CU_DH static inline void
sundials_gk_error_weight_cell(
  int ncomp, int num_basis, double rms_factor, double norm_factor, double rtol, double atol,
  const double *fin, double *weight
)
{
  for (int c = 0; c < ncomp; c += num_basis) {
    double norm = 0.0;
    for (int k = 0; k < num_basis; ++k) {
      norm += fin[c + k] * fin[c + k];
    }
    double w = sqrt(norm_factor * rms_factor) / (atol + rtol * sqrt(rms_factor * norm));
    for (int k = 0; k < num_basis; ++k) {
      weight[c + k] = w;
    }
  }
}

/**
 * Fill modal error weights on a species interior range, leaving ghosts untouched.
 *
 * @param fin Modal state, grouped by physical field.
 * @param weight Output weights with the same shape and memory location.
 * @param range Interior range with parent-array indexing.
 * @param num_basis Coefficients per physical field.
 * @param ndim Dimension of the reference cell.
 * @param norm_factor Composite scalar length divided by global cell-field count.
 * @param rtol Positive relative tolerance.
 * @param atol Positive absolute tolerance.
 */
void sundials_gk_error_weights(
  const struct gkyl_array *fin, struct gkyl_array *weight, const struct gkyl_range *range,
  int num_basis, int ndim, double norm_factor, double rtol, double atol
);

#ifdef GKYL_HAVE_CUDA
// Device implementation of sundials_gk_error_weights with the same arguments.
void sundials_gk_error_weights_cu(
  const struct gkyl_array *fin, struct gkyl_array *weight, const struct gkyl_range *range,
  int num_basis, int ndim, double norm_factor, double rtol, double atol
);
#endif
#endif
