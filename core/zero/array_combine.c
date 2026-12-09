#include <gkyl_array_combine.h>
#include <gkyl_array_combine_priv.h>
#include <gkyl_array_ops.h>

#include <assert.h>

// Largest trailing block of cells that is contiguous in both range_a and range_b.
static long
combine_common_strip_cells(const struct gkyl_range *range_a, const struct gkyl_range *range_b)
{
  long delta = 1;
  for (int d = range_a->ndim - 1; d >= 0; --d) {
    long shape_d = gkyl_range_shape(range_a, d);
    if (shape_d == 1 || (range_a->ac[d + 1] == delta && range_b->ac[d + 1] == delta)) {
      delta *= shape_d;
    } else {
      break;
    }
  }
  return delta;
}

static void
assert_same_range_shape(const struct gkyl_range *range_a, const struct gkyl_range *range_b)
{
  assert(range_a->ndim == range_b->ndim);
  assert(range_a->volume == range_b->volume);
  for (int d = 0; d < range_a->ndim; ++d) {
    assert(gkyl_range_shape(range_a, d) == gkyl_range_shape(range_b, d));
  }
}

// True iff range_a and range_b map every in-range coordinate offset to the same linear index.
static bool
ranges_index_identically(const struct gkyl_range *range_a, const struct gkyl_range *range_b)
{
  if (range_a == range_b) {
    return true;
  }
  if (range_a->ndim != range_b->ndim || range_a->volume != range_b->volume) {
    return false;
  }
  if (range_a->volume == 0) {
    return true;
  }
  if (gkyl_range_idx(range_a, range_a->lower) != gkyl_range_idx(range_b, range_b->lower)) {
    return false;
  }
  for (int d = 0; d < range_a->ndim; ++d) {
    int shape_d = gkyl_range_shape(range_a, d);
    if (shape_d != gkyl_range_shape(range_b, d)) {
      return false;
    }
    if (shape_d > 1 && range_a->ac[d + 1] != range_b->ac[d + 1]) {
      return false;
    }
  }
  return true;
}

struct gkyl_array *
gkyl_array_combine(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2
)
{
  assert(out->type == GKYL_DOUBLE);
  assert(out->size == arr1->size && out->elemsz == arr1->elemsz);
  assert(out->size == arr2->size && out->elemsz == arr2->elemsz);
  assert(out->data != arr2->data);

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr1));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr2));
  if (gkyl_array_is_cu_dev(out)) {
    gkyl_array_combine_cu(out, c1, arr1, c2, arr2);
    return out;
  }
#endif

  return gkyl_array_accumulate(gkyl_array_set(out, c1, arr1), c2, arr2);
}

struct gkyl_array *
gkyl_array_combine3(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3
)
{
  assert(out->type == GKYL_DOUBLE);
  assert(out->size == arr1->size && out->elemsz == arr1->elemsz && out->ncomp == arr1->ncomp);
  assert(out->size == arr2->size && out->elemsz == arr2->elemsz && out->ncomp == arr2->ncomp);
  assert(out->size == arr3->size && out->elemsz == arr3->elemsz && out->ncomp == arr3->ncomp);

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr1));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr2));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr3));
  if (gkyl_array_is_cu_dev(out)) {
    gkyl_array_combine3_cu(out, c1, arr1, c2, arr2, c3, arr3);
    return out;
  }
#endif

  double *out_d = out->data;
  const double *arr1_d = arr1->data;
  const double *arr2_d = arr2->data;
  const double *arr3_d = arr3->data;
  size_t nelm = out->size * out->ncomp;
  for (size_t i = 0; i < nelm; ++i) {
    double a1 = arr1_d[i];
    double a2 = arr2_d[i];
    double a3 = arr3_d[i];
    double value = c1 * a1;
    value += c2 * a2;
    value += c3 * a3;
    out_d[i] = value;
  }
  return out;
}

struct gkyl_array *
gkyl_array_combine_range(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *range, const struct gkyl_range *range2
)
{
  const struct gkyl_range *r2 = range2 ? range2 : range;
  assert(out->type == GKYL_DOUBLE);
  assert(out->elemsz == arr1->elemsz && out->ncomp == arr1->ncomp);
  assert(out->elemsz == arr2->elemsz && out->ncomp == arr2->ncomp);
  assert_same_range_shape(range, r2);
  assert(out->data != arr2->data || ranges_index_identically(range, r2));
  if (range->volume == 0) {
    return out;
  }

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr1));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr2));
  if (gkyl_array_is_cu_dev(out)) {
    gkyl_array_combine_range_cu(out, c1, arr1, c2, arr2, range, r2);
    return out;
  }
#endif

  long delta = combine_common_strip_cells(range, r2);
  long nstrips = range->volume / delta;
  size_t strip_nelm = (size_t)delta * out->ncomp;
  int idx_a[GKYL_MAX_DIM], idx_b[GKYL_MAX_DIM];

  for (long strip = 0; strip < nstrips; ++strip) {
    gkyl_sub_range_inv_idx(range, strip * delta, idx_a);
    gkyl_sub_range_inv_idx(r2, strip * delta, idx_b);
    long start_a = gkyl_range_idx(range, idx_a);
    long start_b = gkyl_range_idx(r2, idx_b);

    double *out_d = gkyl_array_fetch(out, start_a);
    const double *arr1_d = gkyl_array_cfetch(arr1, start_a);
    const double *arr2_d = gkyl_array_cfetch(arr2, start_b);
    for (size_t k = 0; k < strip_nelm; ++k) {
      double a1 = arr1_d[k];
      double a2 = arr2_d[k];
      double value = c1 * a1;
      value += c2 * a2;
      out_d[k] = value;
    }
  }
  return out;
}

struct gkyl_array *
gkyl_array_combine3_range(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, double c3, const struct gkyl_array *arr3,
  const struct gkyl_range *range, const struct gkyl_range *range3
)
{
  const struct gkyl_range *r3 = range3 ? range3 : range;
  assert(out->type == GKYL_DOUBLE);
  assert(out->elemsz == arr1->elemsz && out->ncomp == arr1->ncomp);
  assert(out->elemsz == arr2->elemsz && out->ncomp == arr2->ncomp);
  assert(out->elemsz == arr3->elemsz && out->ncomp == arr3->ncomp);
  assert_same_range_shape(range, r3);
  assert(out->data != arr3->data || ranges_index_identically(range, r3));
  if (range->volume == 0) {
    return out;
  }

#ifdef GKYL_HAVE_CUDA
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr1));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr2));
  assert(gkyl_array_is_cu_dev(out) == gkyl_array_is_cu_dev(arr3));
  if (gkyl_array_is_cu_dev(out)) {
    gkyl_array_combine3_range_cu(out, c1, arr1, c2, arr2, c3, arr3, range, r3);
    return out;
  }
#endif

  long delta = combine_common_strip_cells(range, r3);
  long nstrips = range->volume / delta;
  size_t strip_nelm = (size_t)delta * out->ncomp;
  int idx_a[GKYL_MAX_DIM], idx_b[GKYL_MAX_DIM];

  for (long strip = 0; strip < nstrips; ++strip) {
    gkyl_sub_range_inv_idx(range, strip * delta, idx_a);
    gkyl_sub_range_inv_idx(r3, strip * delta, idx_b);
    long start_a = gkyl_range_idx(range, idx_a);
    long start_b = gkyl_range_idx(r3, idx_b);

    double *out_d = gkyl_array_fetch(out, start_a);
    const double *arr1_d = gkyl_array_cfetch(arr1, start_a);
    const double *arr2_d = gkyl_array_cfetch(arr2, start_a);
    const double *arr3_d = gkyl_array_cfetch(arr3, start_b);
    for (size_t k = 0; k < strip_nelm; ++k) {
      double a1 = arr1_d[k];
      double a2 = arr2_d[k];
      double a3 = arr3_d[k];
      double value = c1 * a1;
      value += c2 * a2;
      value += c3 * a3;
      out_d[k] = value;
    }
  }
  return out;
}
