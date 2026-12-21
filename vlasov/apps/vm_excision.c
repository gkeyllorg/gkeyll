#include <gkyl_chart.h>
#include <gkyl_vlasov_priv.h>

// Whether the cell of the grid with index idx is excised: its center, taken to the Cartesian-like
// coordinates of the spacetime through the chart of the app, lies in the excision region. A cell
// beyond the edges of the grid is not.
static bool
vm_excision_cell_is_excised(
  const struct gkyl_vlasov_app *app, const struct vm_geom *vmg, const int *idx
)
{
  for (int d = 0; d < app->cdim; ++d) {
    if (idx[d] < app->global.lower[d] || idx[d] > app->global.upper[d]) {
      return false;
    }
  }
  double xc[3] = {0.0}, xp[3] = {0.0}, x_chart[3], x_cart[3];
  double jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_rect_grid_cell_center(&app->grid, idx, xc);
  vm_geom_chart_point(app, xc, xp);
  gkyl_chart_coords(&vmg->chart_ctx, xp, x_chart);
  gkyl_chart_to_cart(vmg->chart, vmg->chart_param, x_chart, x_cart, jac, jac_inv, hess);
  bool in_excision_region = false;
  vmg->spacetime->excision_region_func(
    vmg->spacetime, 0.0, x_cart[0], x_cart[1], x_cart[2], &in_excision_region
  );
  return in_excision_region;
}

// Mask that is true where the cell average of the array live (1 or 0 in each cell of the extended
// range; host array) is above one half.
static struct gkyl_dg_array_mask *
vm_excision_mask_new(const struct gkyl_vlasov_app *app, const struct gkyl_array *live_ho)
{
  struct gkyl_array *live = mkarr(app->use_gpu, 1, app->local_ext.volume);
  gkyl_array_copy(live, live_ho);
  // The threshold of the mask is that of the first coefficient of the expansion.
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
    .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
    .threshold = 0.5 / pow(sqrt(2.0), app->cdim),
    .conf_rng = &app->local_ext,
    .conf_rng_ext = &app->local_ext,
    .use_gpu = app->use_gpu,
  });
  gkyl_dg_array_mask_advance(mask, live);
  gkyl_array_release(live);
  return mask;
}

void
vm_excision_init(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg)
{
  vmg->excision_mask = 0;
  vmg->excision_geom_mask = 0;
  vmg->excision_live = 0;
  vmg->excision_live_dev = 0;
  vmg->excision_rim = 0;
  vmg->chart_ctx_excised = vmg->chart_ctx;
  vmg->chart_ctx_excised.spacetime = 0;
  if (!vm_app_inp->spacetime.use_excision) {
    return;
  }
  if (!vmg->spacetime) {
    gkyl_exit("vm_excision: excision (spacetime.use_excision) needs the spacetime of the app "
              "(spacetime.metric).");
  }

  struct gkyl_array *live_ho = mkarr(false, 1, app->local_ext.volume);
  struct gkyl_array *rim_ho = mkarr(false, 1, app->local_ext.volume);
  struct gkyl_array *geom_live_ho = mkarr(false, 1, app->local_ext.volume);
  gkyl_array_clear(live_ho, 1.0);
  gkyl_array_clear(rim_ho, 0.0);
  gkyl_array_clear(geom_live_ho, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!vm_excision_cell_is_excised(app, vmg, iter.idx)) {
      continue;
    }
    // An excised cell is on the rim when a cell of the grid across one of its faces is live.
    bool is_rim = false;
    for (int d = 0; d < app->cdim; ++d) {
      for (int side = -1; side <= 1; side += 2) {
        int idx_nb[GKYL_MAX_DIM];
        gkyl_copy_int_arr(app->cdim, iter.idx, idx_nb);
        idx_nb[d] += side;
        bool is_in_grid = idx_nb[d] >= app->global.lower[d] && idx_nb[d] <= app->global.upper[d];
        is_rim = is_rim || (is_in_grid && !vm_excision_cell_is_excised(app, vmg, idx_nb));
      }
    }
    long loc = gkyl_range_idx(&app->local_ext, iter.idx);
    double *live = gkyl_array_fetch(live_ho, loc);
    double *rim = gkyl_array_fetch(rim_ho, loc);
    double *geom_live = gkyl_array_fetch(geom_live_ho, loc);
    live[0] = 0.0;
    rim[0] = is_rim ? 1.0 : 0.0;
    geom_live[0] = is_rim ? 1.0 : 0.0;
  }
  vmg->excision_live = live_ho;
  if (app->use_gpu) {
    vmg->excision_live_dev = mkarr(true, 1, app->local_ext.volume);
    gkyl_array_copy(vmg->excision_live_dev, live_ho);
  } else {
    vmg->excision_live_dev = gkyl_array_acquire(live_ho);
  }
  vmg->excision_rim = rim_ho;
  vmg->excision_mask = vm_excision_mask_new(app, live_ho);
  vmg->excision_geom_mask = vm_excision_mask_new(app, geom_live_ho);
  gkyl_array_release(geom_live_ho);
}

void
vm_excision_empty(
  const struct gkyl_vlasov_app *app, const struct vm_geom *vmg, bool keep_rim,
  struct gkyl_array *arr
)
{
  struct gkyl_array *arr_ho = app->use_gpu ? mkarr(false, arr->ncomp, arr->size) :
                                             gkyl_array_acquire(arr);
  if (app->use_gpu) {
    gkyl_array_copy(arr_ho, arr);
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&app->local_ext, iter.idx);
    const double *live = gkyl_array_cfetch(vmg->excision_live, loc);
    const double *rim = gkyl_array_cfetch(vmg->excision_rim, loc);
    if (live[0] == 0.0 && !(keep_rim && rim[0] == 1.0)) {
      double *vals = gkyl_array_fetch(arr_ho, loc);
      for (int k = 0; k < (int)arr->ncomp; ++k) {
        vals[k] = 0.0;
      }
    }
  }
  if (app->use_gpu) {
    gkyl_array_copy(arr, arr_ho);
  }
  gkyl_array_release(arr_ho);
}

void
vm_excision_release(const struct vm_geom *vmg)
{
  if (vmg->excision_mask) {
    gkyl_dg_array_mask_release(vmg->excision_mask);
    gkyl_dg_array_mask_release(vmg->excision_geom_mask);
    gkyl_array_release(vmg->excision_live);
    gkyl_array_release(vmg->excision_live_dev);
    gkyl_array_release(vmg->excision_rim);
  }
}
