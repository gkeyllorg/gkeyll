#pragma once

#include <gkyl_range.h>

// Adjacent FEM cells share nodes. Execute independent cell colors in order
// to reuse the generated assembly kernels without concurrent node updates.
GKYL_CU_DH static inline int
fem_assembly_num_colors(const struct gkyl_range *range, int ndim)
{
  int count = 1;
  for (int d = 0; d < ndim; d++) {
    int n = range->upper[d] - range->lower[d] + 1;
    count *= n > 1 ? 2 + n % 2 : 1;
  }
  return count;
}

GKYL_CU_DH static inline bool
fem_assembly_in_color(const struct gkyl_range *range, int ndim, const int *idx, int color)
{
  for (int d = 0; d < ndim; d++) {
    int n = range->upper[d] - range->lower[d] + 1;
    int nc = n > 1 ? 2 + n % 2 : 1;
    int i = idx[d] - range->lower[d];
    // A third color prevents the ends of an odd periodic grid from colliding.
    int cell_color = nc == 3 && i == n - 1 ? 2 : i % 2;
    if (cell_color != color % nc) {
      return false;
    }
    color /= nc;
  }
  return true;
}
