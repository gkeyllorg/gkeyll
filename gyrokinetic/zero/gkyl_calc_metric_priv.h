#include <gkyl_calc_metric.h>
#include <gkyl_rect_grid.h>
#include <assert.h>
#include <math.h>
struct tok_wall_trial;

GKYL_CU_DH

struct gkyl_calc_metric {
  unsigned cdim; // Configuration-space dimension.
  unsigned cnum_basis; // Number of conf-space basis functions.
  unsigned poly_order; // Polynomial order of the basis.
  const struct gkyl_rect_grid *grid;
  bool exit_at_checks; // Whether to terminate if consistency checks fail.
  bool use_gpu;
  const int *num_cells;
  const struct gkyl_basis *cbasis;
  struct gkyl_nodal_ops *n2m;
  struct gkyl_range global;
  struct gkyl_range global_ext;
  struct gkyl_range local;
  struct gkyl_range local_ext;
  // Orientation learned from the block's interior R-Z mapping and reused on
  // physical radial surfaces, where a one-sided stencil is less reliable.
  int rz_expected_jacobian_sign;
  bool rz_jacobian_valid;
  bool rz_jacobian_guard_nonfatal;
  struct tok_wall_trial *wall_trial; // Borrowed construction-only trial context; NULL normally.
  bool is_verbose; // Report metric-identity residuals inside tolerance too.
};

/**
 * Measure the largest tangent–dual identity error in units of its local roundoff bound.
 *
 * @param tan Three Cartesian tangent vectors, stored consecutively.
 * @param dual Three Cartesian dual vectors, stored consecutively.
 * @param jac Volume factor used to form the duals.
 * @param pair Output tangent and dual indices of the largest scaled error (zero based).
 * @param product Output dot product for that pair.
 * @return Maximum scaled error, or -1 for an invalid basis or negative diagonal product.
 */
double gkyl_calc_metric_duality_residual(
  const double tan[9], const double dual[9], double jac, int pair[2], double *product
);
