#include <gkyl_alloc.h>
#include <gkyl_segmented_reduce.h>
#include <gkyl_segmented_reduce_priv.h>

struct gkyl_segmented_reduce *
gkyl_segmented_reduce_new(int max_nacc)
{
  struct gkyl_segmented_reduce *red = gkyl_malloc(sizeof(struct gkyl_segmented_reduce));
  red->max_nacc = max_nacc;
  // Large enough for any two-pass plan (see seg_reduce_plan), so the buffer never limits the
  // number of tiles and the summation order does not depend on it.
  red->capacity = 2L * SEG_REDUCE_TARGET_BLOCKS * max_nacc;
  red->buffer_dev = gkyl_cu_malloc(red->capacity * sizeof(double));
  return red;
}

void
gkyl_segmented_reduce_release(struct gkyl_segmented_reduce *red)
{
  if (red) {
    gkyl_cu_free(red->buffer_dev);
    gkyl_free(red);
  }
}
