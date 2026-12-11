#include <assert.h>

#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_maxwell_divide_map_jac_priv.h>
#include <gkyl_util.h>

void
gkyl_dg_maxwell_divide_map_jac(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_dg_metric_records *records, const struct gkyl_array *em,
  struct gkyl_array *em_no_J
)
{
  assert(records->is_mapped);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(em_no_J)) {
    gkyl_dg_maxwell_divide_map_jac_cu(conf_basis, conf_range, records, em, em_no_J);
    return;
  }
#endif
  maxwell_divide_map_jac_t divide_map_jac = dg_maxwell_divide_map_jac_choose_kern(
    conf_basis->b_type, conf_basis->ndim, conf_basis->poly_order
  );
  assert(divide_map_jac);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    divide_map_jac(
      gkyl_array_cfetch(records->vol_map, loc), gkyl_array_cfetch(em, loc),
      gkyl_array_fetch(em_no_J, loc)
    );
  }
}

#ifndef GKYL_HAVE_CUDA

void
gkyl_dg_maxwell_divide_map_jac_cu(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_dg_metric_records *records, const struct gkyl_array *em,
  struct gkyl_array *em_no_J
)
{
  assert(false);
}

#endif
