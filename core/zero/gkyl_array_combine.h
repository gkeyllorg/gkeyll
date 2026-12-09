#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>

/**
 * Set out = c1*arr1 + c2*arr2 over the whole arrays, with the rounding of
 * gkyl_array_set(out, c1, arr1) followed by gkyl_array_accumulate(out, c2, arr2):
 * on the host it is those two calls. The device rounds c1*arr1 first, then adds
 * c2*arr2 using the build's floating-point contraction setting.
 * The arrays have the same size and element size; out may alias arr1 but not arr2.
 *
 * @param out Output array.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input array.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input array.
 * @return Pointer to out.
 */
struct gkyl_array *gkyl_array_combine(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2
);

/**
 * Set out = c1*arr1 + c2*arr2 + c3*arr3 over the whole arrays in one pass.
 * The device rounds c1*arr1 first, then accumulates c2*arr2 and c3*arr3 using
 * the build's floating-point contraction setting (matching gkyl_array_set
 * followed by two gkyl_array_accumulate calls bit for bit). On the host,
 * strict-FP builds (GKYL_FP_CONTRACT_OFF) match the three-call sequence and
 * the device bit for bit; fast-math builds may contract or reassociate within
 * standard rounding. The arrays have the same size and element size; out may
 * alias arr1, arr2, or arr3.
 *
 * @param out Output array.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input array.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input array.
 * @param c3 Factor multiplying arr3.
 * @param arr3 Third input array.
 * @return Pointer to out.
 */
struct gkyl_array *gkyl_array_combine3(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3
);

/**
 * Set out[range] = c1*arr1[range] + c2*arr2[range2] in one pass, leaving cells
 * outside @a range untouched. @a range and @a range2 must have the same shape
 * (if @a range2 is NULL, @a range is used). Supports out aliasing arr1 (and
 * arr2 when @a range2 indexes identically to @a range).
 *
 * @param out Output array indexed by range.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input array indexed by range.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input array indexed by range2 (or range if range2 is NULL).
 * @param range Range for out and arr1.
 * @param range2 Range for arr2 (NULL uses range).
 * @return Pointer to out.
 */
struct gkyl_array *gkyl_array_combine_range(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *range, const struct gkyl_range *range2
);

/**
 * Set out[range] = c1*arr1[range] + c2*arr2[range] + c3*arr3[range3] in one
 * pass, leaving cells outside @a range untouched. @a range and @a range3 must
 * have the same shape (if @a range3 is NULL, @a range is used). Supports out
 * aliasing arr1 or arr2 (and arr3 when @a range3 indexes identically to @a range).
 *
 * @param out Output array indexed by range.
 * @param c1 Factor multiplying arr1.
 * @param arr1 First input array indexed by range.
 * @param c2 Factor multiplying arr2.
 * @param arr2 Second input array indexed by range.
 * @param c3 Factor multiplying arr3.
 * @param arr3 Third input array indexed by range3 (or range if range3 is NULL).
 * @param range Range for out, arr1, and arr2.
 * @param range3 Range for arr3 (NULL uses range).
 * @return Pointer to out.
 */
struct gkyl_array *gkyl_array_combine3_range(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3,
  const struct gkyl_range *range, const struct gkyl_range *range3
);
