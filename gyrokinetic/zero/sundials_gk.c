#include <gkyl_sundials_gk_priv.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <gkyl_alloc.h>
#include <sundials/sundials_errors.h>

struct gkyl_sundials_gk *
gkyl_sundials_gk_new(void)
{
  struct gkyl_sundials_gk *sgk = gkyl_malloc(sizeof *sgk);

  sgk->ctx = NULL;

  if (SUNContext_Create(SUN_COMM_NULL, &sgk->ctx) != SUN_SUCCESS) {
    gkyl_free(sgk);
    return NULL;
  }

  return sgk;
}

void
gkyl_sundials_gk_release(struct gkyl_sundials_gk *sgk)
{
  if (sgk) {
    SUNContext_Free(&sgk->ctx);
    gkyl_free(sgk);
  }
}

void
sundials_gk_error_weights(
  const struct gkyl_array *fin, struct gkyl_array *weight, const struct gkyl_range *range,
  int num_basis, int ndim, double norm_factor, double rtol, double atol
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fin)) {
    sundials_gk_error_weights_cu(fin, weight, range, num_basis, ndim, norm_factor, rtol, atol);
    return;
  }
#endif
  double rms_factor = 1.0 / (1 << ndim);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    sundials_gk_error_weight_cell(
      fin->ncomp, num_basis, rms_factor, norm_factor, rtol, atol, gkyl_array_cfetch(fin, loc),
      gkyl_array_fetch(weight, loc)
    );
  }
}
#endif
