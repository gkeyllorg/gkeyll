#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

/**
 * Single-launch GPU broadcast of component comp_in (of length arr_out->ncomp) from
 * the lower parallel ghost plane of arr_in into all interior cells of arr_out.
 * Replaces the host O(Nz) gkyl_array_copy_range_to_range loop for 1x/2x/3x.
 *
 * @param arr_out Destination device array receiving the broadcast values.
 * @param arr_in Source device array containing the lower parallel ghost plane.
 * @param comp_in Starting component offset in arr_in to broadcast.
 * @param local_r Interior configuration-space range to populate.
 * @param lower_ghost_r Lower parallel ghost range supplying the source plane.
 */
void gkyl_gk_copy_lower_z_ghost_to_all_z_cu(
  struct gkyl_array *arr_out, const struct gkyl_array *arr_in, int comp_in,
  const struct gkyl_range *local_r, const struct gkyl_range *lower_ghost_r
);

#endif
