#pragma once

#include <gkyl_gk_damping_rate.h>

struct gkyl_gk_damping_rate {
  int num_basis, tot_quad;
  double density_floor;
  bool use_gpu;
  struct gkyl_array *basis_at_ords, *weights, *basis_max;
};

// Shared CPU/CUDA quadrature projection for one configuration cell.
GKYL_CU_DH static inline void
gk_damping_rate_calc(
  const struct gkyl_gk_damping_rate *up, const double *input, const double *Jn,
  const double *jacobgeo, double *rate
)
{
  for (int k = 0; k < up->num_basis; k++) {
    rate[k] = 0.0;
  }
  for (int q = 0; q < up->tot_quad; q++) {
    const double *basis = (const double *)gkyl_array_cfetch(up->basis_at_ords, q);
    const double *weight = (const double *)gkyl_array_cfetch(up->weights, q);
    double R = 0.0, Jn_q = 0.0, J = 0.0;
    for (int k = 0; k < up->num_basis; k++) {
      R += input[k] * basis[k];
      Jn_q += Jn[k] * basis[k];
      J += jacobgeo[k] * basis[k];
    }
    double nu = R / fmax(Jn_q / J, up->density_floor);
    for (int k = 0; k < up->num_basis; k++) {
      rate[k] += weight[0] * nu * basis[k];
    }
  }
}

// Modal Legendre polynomials attain their absolute maxima at cell corners.
GKYL_CU_DH static inline double
gk_damping_rate_bound(const struct gkyl_gk_damping_rate *up, const double *rate)
{
  const double *basis_max = (const double *)gkyl_array_cfetch(up->basis_max, 0);
  double bound = 0.0;
  for (int k = 0; k < up->num_basis; k++) {
    bound += fabs(rate[k]) * basis_max[k];
  }
  return bound;
}

#ifdef GKYL_HAVE_CUDA
void gkyl_gk_damping_rate_advance_cu(
  const struct gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *input, const struct gkyl_array *Jn, const struct gkyl_array *jacobgeo,
  struct gkyl_array *rate
);
void gkyl_gk_damping_rate_cfl_cu(
  const struct gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *rate, struct gkyl_array *cflrate
);
#endif
