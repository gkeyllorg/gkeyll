extern "C" {
#include <gkyl_gk_damping_rate_priv.h>
}

__global__ static void
gk_damping_rate_advance_kernel(
  struct gkyl_gk_damping_rate up, struct gkyl_range range, const struct gkyl_array *input,
  const struct gkyl_array *Jn, const struct gkyl_array *jacobgeo, struct gkyl_array *rate
)
{
  for (long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < range.volume;
       tid += blockDim.x * gridDim.x) {
    int idx[GKYL_MAX_CDIM];
    gkyl_sub_range_inv_idx(&range, tid, idx);
    long loc = gkyl_range_idx(&range, idx);
    gk_damping_rate_calc(
      &up, (const double *)gkyl_array_cfetch(input, loc),
      (const double *)gkyl_array_cfetch(Jn, loc), (const double *)gkyl_array_cfetch(jacobgeo, loc),
      (double *)gkyl_array_fetch(rate, loc)
    );
  }
}

__global__ static void
gk_damping_rate_cfl_kernel(
  struct gkyl_gk_damping_rate up, struct gkyl_range conf_range, struct gkyl_range phase_range,
  const struct gkyl_array *rate, struct gkyl_array *cflrate
)
{
  for (long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_range.volume;
       tid += blockDim.x * gridDim.x) {
    int idx[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&phase_range, tid, idx);
    long cloc = gkyl_range_idx(&conf_range, idx);
    long ploc = gkyl_range_idx(&phase_range, idx);
    double *cfl = (double *)gkyl_array_fetch(cflrate, ploc);
    cfl[0] += gk_damping_rate_bound(&up, (const double *)gkyl_array_cfetch(rate, cloc));
  }
}

void
gkyl_gk_damping_rate_advance_cu(
  const struct gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *input, const struct gkyl_array *Jn, const struct gkyl_array *jacobgeo,
  struct gkyl_array *rate
)
{
  struct gkyl_gk_damping_rate up_dev = *up;
  up_dev.basis_at_ords = up->basis_at_ords->on_dev;
  up_dev.weights = up->weights->on_dev;
  gk_damping_rate_advance_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up_dev, *conf_range, input->on_dev, Jn->on_dev, jacobgeo->on_dev, rate->on_dev
  );
}

void
gkyl_gk_damping_rate_cfl_cu(
  const struct gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *rate, struct gkyl_array *cflrate
)
{
  struct gkyl_gk_damping_rate up_dev = *up;
  up_dev.basis_max = up->basis_max->on_dev;
  gk_damping_rate_cfl_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up_dev, *conf_range, *phase_range, rate->on_dev, cflrate->on_dev
  );
}
