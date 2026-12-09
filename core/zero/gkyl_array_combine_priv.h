#pragma once

#include <gkyl_array_combine.h>

#ifdef GKYL_HAVE_CUDA

/**
 * Device version of gkyl_array_combine: out = c1*arr1 + c2*arr2 in one pass.
 *
 * @param out Output device array.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input device array.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input device array.
 */
void gkyl_array_combine_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2
);

/**
 * Device version of gkyl_array_combine3: out = c1*arr1 + c2*arr2 + c3*arr3 in one pass.
 *
 * @param out Output device array.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input device array.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input device array.
 * @param c3 Factor multiplying arr3.
 * @param arr3 Third input device array.
 */
void gkyl_array_combine3_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3
);

/**
 * Device version of gkyl_array_combine_range:
 * out[range] = c1*arr1[range] + c2*arr2[range2] in one pass.
 *
 * @param out Output device array indexed by range.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input device array indexed by range.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input device array indexed by range2.
 * @param range Range for out and arr1.
 * @param range2 Range for arr2 (non-NULL).
 */
void gkyl_array_combine_range_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *range, const struct gkyl_range *range2
);

/**
 * Device version of gkyl_array_combine3_range:
 * out[range] = c1*arr1[range] + c2*arr2[range] + c3*arr3[range3] in one pass.
 *
 * @param out Output device array indexed by range.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input device array indexed by range.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input device array indexed by range.
 * @param c3 Factor multiplying arr3.
 * @param arr3 Third input device array indexed by range3.
 * @param range Range for out, arr1, and arr2.
 * @param range3 Range for arr3 (non-NULL).
 */
void gkyl_array_combine3_range_cu(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3,
  const struct gkyl_range *range, const struct gkyl_range *range3
);

#endif
