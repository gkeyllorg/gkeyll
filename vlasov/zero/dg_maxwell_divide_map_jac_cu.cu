/* -*- c++ -*- */

extern "C" {
#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_maxwell_divide_map_jac_priv.h>
#include <gkyl_util.h>
}

// One thread per cell.
__global__ static void
gkyl_dg_maxwell_divide_map_jac_cu_kernel(
  enum gkyl_basis_type b_type, int cdim, int poly_order, const struct gkyl_range conf_range,
  const struct gkyl_array *vol_map, const struct gkyl_array *em, struct gkyl_array *em_no_J
)
{
  maxwell_divide_map_jac_t divide_map_jac =
    dg_maxwell_divide_map_jac_choose_kern(b_type, cdim, poly_order);

  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    divide_map_jac(
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(vol_map, loc),
      (const double *)gkyl_array_cfetch(em, loc), (double *)gkyl_array_fetch(em_no_J, loc)
    );
  }
}

// Host-side wrapper for the fields without the Jacobian of the map on the device.
void
gkyl_dg_maxwell_divide_map_jac_cu(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_dg_metric_records *records, const struct gkyl_array *em,
  struct gkyl_array *em_no_J
)
{
  int nblocks = conf_range->nblocks, nthreads = conf_range->nthreads;
  gkyl_dg_maxwell_divide_map_jac_cu_kernel<<<nblocks, nthreads>>>(
    conf_basis->b_type, conf_basis->ndim, conf_basis->poly_order, *conf_range,
    records->vol_map->on_dev, em->on_dev, em_no_J->on_dev
  );
}
