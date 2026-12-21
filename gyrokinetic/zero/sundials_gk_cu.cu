extern "C" {
#include <gkyl_sundials_gk_priv.h>
}

#ifdef GKYL_HAVE_SUNDIALS
__global__ static void
sundials_gk_error_weights_cu_ker(
  const struct gkyl_array *fin, struct gkyl_array *weight, struct gkyl_range range, int num_basis,
  double rms_factor, double norm_factor, double rtol, double atol
)
{
  int idx[GKYL_MAX_DIM];
  for (long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < range.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&range, linc, idx);
    long loc = gkyl_range_idx(&range, idx);
    sundials_gk_error_weight_cell(
      fin->ncomp, num_basis, rms_factor, norm_factor, rtol, atol,
      (const double *)gkyl_array_cfetch(fin, loc), (double *)gkyl_array_fetch(weight, loc)
    );
  }
}

void
sundials_gk_error_weights_cu(
  const struct gkyl_array *fin, struct gkyl_array *weight, const struct gkyl_range *range,
  int num_basis, int ndim, double norm_factor, double rtol, double atol
)
{
  sundials_gk_error_weights_cu_ker<<<range->nblocks, range->nthreads>>>(
    fin->on_dev, weight->on_dev, *range, num_basis, 1.0 / (1 << ndim), norm_factor, rtol, atol
  );
}
#endif
