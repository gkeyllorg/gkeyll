#pragma once

// Object type
typedef struct gkyl_segmented_reduce gkyl_segmented_reduce;

/**
 * Create the persistent device buffer used by fixed-order segmented sums on
 * the GPU.
 *
 * A segmented sum computes, for every segment s < nseg and component k < nacc,
 * out(s,k) = sum over elements e < nelem of c(s,e,k). In Gkeyll a segment is
 * typically a configuration-space cell and an element one of its velocity-space
 * cells (a moment of f), or there is a single segment whose elements are the
 * cells of a range (the integral of an array). The summation order depends only
 * on nseg and nelem, never on scheduling or on the GPU model, so the sums are
 * bitwise reproducible. The reduction itself is seg_reduce_sum in
 * gkyl_segmented_reduce_cu_priv.h, which .cu files include. Only use this
 * object in builds with CUDA.
 *
 * @param max_nacc Largest number of components summed per segment.
 * @return New segmented reduction object.
 */
struct gkyl_segmented_reduce *gkyl_segmented_reduce_new(int max_nacc);

/**
 * Release the segmented reduction object and its device buffer.
 *
 * @param red Segmented reduction object, or NULL.
 */
void gkyl_segmented_reduce_release(struct gkyl_segmented_reduce *red);
