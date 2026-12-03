#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gk_damping_rate_priv.h>
#include <string.h>

gkyl_gk_damping_rate *
gkyl_gk_damping_rate_new(
  const struct gkyl_basis *basis, int num_quad, double density_floor, bool use_gpu
)
{
  if (!gkyl_is_dfinite(density_floor) || density_floor <= 0.0 || num_quad < basis->poly_order + 1) {
    gkyl_exit(
      "Density-normalized damping requires a positive density_floor and num_quad >= poly_order+1."
    );
  }
  if (basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY && basis->b_type != GKYL_BASIS_MODAL_TENSOR) {
    gkyl_exit("Density-normalized damping requires a modal Legendre configuration basis.");
  }
  struct gkyl_gk_damping_rate *up = gkyl_malloc(sizeof(*up));
  up->num_basis = basis->num_basis;
  up->density_floor = density_floor;
  up->use_gpu = use_gpu;
  int shape[GKYL_MAX_CDIM];
  for (int d = 0; d < basis->ndim; d++) {
    shape[d] = num_quad;
  }
  struct gkyl_range quad_range;
  gkyl_range_init_from_shape(&quad_range, basis->ndim, shape);
  up->tot_quad = quad_range.volume;
  double ordinates[num_quad], weights[num_quad];
  if (num_quad <= gkyl_gauss_max) {
    memcpy(ordinates, gkyl_gauss_ordinates[num_quad], sizeof(ordinates));
    memcpy(weights, gkyl_gauss_weights[num_quad], sizeof(weights));
  } else {
    gkyl_gauleg(-1.0, 1.0, ordinates, weights, num_quad);
  }
  struct gkyl_array *basis_ho = gkyl_array_new(GKYL_DOUBLE, up->num_basis, up->tot_quad);
  struct gkyl_array *weights_ho = gkyl_array_new(GKYL_DOUBLE, 1, up->tot_quad);
  struct gkyl_array *max_ho = gkyl_array_new(GKYL_DOUBLE, up->num_basis, 1);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &quad_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&quad_range, iter.idx);
    double x[GKYL_MAX_CDIM], weight = 1.0;
    for (int d = 0; d < basis->ndim; d++) {
      int q = iter.idx[d] - quad_range.lower[d];
      x[d] = ordinates[q];
      weight *= weights[q];
    }
    basis->eval(x, gkyl_array_fetch(basis_ho, loc));
    ((double *)gkyl_array_fetch(weights_ho, loc))[0] = weight;
  }
  double corner[GKYL_MAX_CDIM] = {1.0, 1.0, 1.0};
  basis->eval(corner, gkyl_array_fetch(max_ho, 0));
  double *max_vals = gkyl_array_fetch(max_ho, 0);
  for (int k = 0; k < up->num_basis; k++) {
    max_vals[k] = fabs(max_vals[k]);
  }
  up->basis_at_ords = basis_ho;
  up->weights = weights_ho;
  up->basis_max = max_ho;
  if (use_gpu) {
    up->basis_at_ords = gkyl_array_cu_dev_new(GKYL_DOUBLE, up->num_basis, up->tot_quad);
    up->weights = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, up->tot_quad);
    up->basis_max = gkyl_array_cu_dev_new(GKYL_DOUBLE, up->num_basis, 1);
    gkyl_array_copy(up->basis_at_ords, basis_ho);
    gkyl_array_copy(up->weights, weights_ho);
    gkyl_array_copy(up->basis_max, max_ho);
    gkyl_array_release(basis_ho);
    gkyl_array_release(weights_ho);
    gkyl_array_release(max_ho);
  }
  return up;
}

void
gkyl_gk_damping_rate_advance(
  const gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *input, const struct gkyl_array *Jn, const struct gkyl_array *jacobgeo,
  struct gkyl_array *rate
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_gk_damping_rate_advance_cu(up, conf_range, input, Jn, jacobgeo, rate);
    return;
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gk_damping_rate_calc(
      up, gkyl_array_cfetch(input, loc), gkyl_array_cfetch(Jn, loc),
      gkyl_array_cfetch(jacobgeo, loc), gkyl_array_fetch(rate, loc)
    );
  }
}

void
gkyl_gk_damping_rate_cfl(
  const gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *rate, struct gkyl_array *cflrate
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_gk_damping_rate_cfl_cu(up, conf_range, phase_range, rate, cflrate);
    return;
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long cloc = gkyl_range_idx(conf_range, iter.idx);
    long ploc = gkyl_range_idx(phase_range, iter.idx);
    double *cfl = gkyl_array_fetch(cflrate, ploc);
    cfl[0] += gk_damping_rate_bound(up, gkyl_array_cfetch(rate, cloc));
  }
}

void
gkyl_gk_damping_rate_release(gkyl_gk_damping_rate *up)
{
  gkyl_array_release(up->basis_at_ords);
  gkyl_array_release(up->weights);
  gkyl_array_release(up->basis_max);
  gkyl_free(up);
}
