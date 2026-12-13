#pragma once

#include <gkyl_sundials_gk.h>

#ifdef GKYL_HAVE_SUNDIALS
struct gkyl_array;
struct gkyl_comm;
struct gkyl_range;
struct sundials_gk_nvector;

/**
 * Wrap an array range as a SUNDIALS vector. Acquire array and communicator
 * references and copy the range. Operations touch only active cells.
 * Clones own independent arrays and share reduction buffers; operations within
 * a clone family must run sequentially.
 *
 * @param sgk Shared resources; must outlive the vector and its clones.
 * @param array Double array, on host or device.
 * @param range Active range with indexing inherited from array's parent range.
 * @param comm Communicator containing this vector's distributed entries.
 * @return Owned vector, or NULL if its SUNDIALS shell cannot be allocated.
 */
struct sundials_gk_nvector *gkyl_sundials_gk_nvector_new(
  struct gkyl_sundials_gk *sgk, struct gkyl_array *array, const struct gkyl_range *range,
  struct gkyl_comm *comm
);

/**
 * Obtain the array wrapped by a non-composite vector.
 *
 * @param vector Array vector created by this adapter, including clones.
 * @return Borrowed array; NULL for an empty clone.
 */
struct gkyl_array *gkyl_sundials_gk_nvector_array(const struct sundials_gk_nvector *vector);

/**
 * Release an array or composite vector. Application arrays and borrowed vectors
 * remain valid.
 *
 * @param vector Vector to release; NULL is accepted.
 */
void gkyl_sundials_gk_nvector_release(struct sundials_gk_nvector *vector);

/**
 * Combine array wrappers into an opaque composite vector. Array vectors are borrowed
 * and must outlive the composite; each vector performs its own global reductions.
 *
 * @param sgk Shared context; must outlive the composite.
 * @param num_nvectors Positive number of vectors.
 * @param nvectors Array wrappers; the pointer table is copied.
 * @return Owned composite, or NULL if its SUNDIALS shell cannot be allocated.
 */
struct sundials_gk_nvector *gkyl_sundials_gk_nvector_many_new(
  struct gkyl_sundials_gk *sgk, int num_nvectors, struct sundials_gk_nvector *const nvectors[]
);

#endif
