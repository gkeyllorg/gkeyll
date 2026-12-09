// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

// Self-contained -rdc=false fast path (prim_bgk_cross_calc_fast_cu.cu).
// gkyl_prim_bgk_cross_calc_has_fast_cu reports whether the given basis has a
// direct kernel; gkyl_prim_bgk_cross_calc_advance_fast_cu returns true when it
// handled the call (and false to request the generic device path).
bool gkyl_prim_bgk_cross_calc_has_fast_cu(int ndim, int poly_order, enum gkyl_basis_type b_type);
bool gkyl_prim_bgk_cross_calc_advance_fast_cu(
  struct gkyl_basis basis, int vdim_phys, const struct gkyl_array *m0sdeltas, double massself,
  const struct gkyl_array *primsself, double massother, const struct gkyl_array *primsother,
  const struct gkyl_range *range, struct gkyl_array *crossprims
);
