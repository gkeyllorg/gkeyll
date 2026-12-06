/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 1x/2x/3x lower-z-ghost broadcast kernel
// for Boltzmann species scaling.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_gk_boltzmann_scaling_1x.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_gk_copy_lower_z_ghost_to_all_z_ker(
  struct gkyl_array *GKYL_RESTRICT arr_out, const struct gkyl_array *GKYL_RESTRICT arr_in,
  int comp_in, struct gkyl_range local_r, struct gkyl_range lower_ghost_r
)
{
  int cdim = local_r.ndim;
  int idx_par = cdim - 1;
  int ncomp = arr_out->ncomp;
  int idx[GKYL_MAX_CDIM], idx_g[GKYL_MAX_CDIM];

  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < local_r.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&local_r, linc, idx);
    for (int d = 0; d < cdim; ++d) {
      idx_g[d] = idx[d];
    }
    idx_g[idx_par] = lower_ghost_r.lower[idx_par];

    long loc_out = gkyl_range_idx(&local_r, idx);
    long loc_in = gkyl_range_idx(&lower_ghost_r, idx_g);

    const double *src = (const double *)gkyl_array_cfetch(arr_in, loc_in) + comp_in;
    double *dst = (double *)gkyl_array_fetch(arr_out, loc_out);
    for (int k = 0; k < ncomp; ++k) {
      dst[k] = 1.0 * src[k];
    }
  }
}

extern "C" void
gkyl_gk_copy_lower_z_ghost_to_all_z_cu(
  struct gkyl_array *arr_out, const struct gkyl_array *arr_in, int comp_in,
  const struct gkyl_range *local_r, const struct gkyl_range *lower_ghost_r
)
{
  if (!local_r || !lower_ghost_r || local_r->volume <= 0 || lower_ghost_r->volume <= 0) {
    return;
  }
  gkyl_gk_copy_lower_z_ghost_to_all_z_ker<<<
    local_r->nblocks, local_r->nthreads, 0, gkyl_cu_active_stream()>>>(
    arr_out->on_dev, arr_in->on_dev, comp_in, *local_r, *lower_ghost_r
  );
}
