// Private header: not for direct use
#pragma once

#include <math.h>
#include <string.h>

#include <gkyl_basis.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_util.h>

// The Gauss-Legendre rule of a velocity cell and the p=2 basis in w at its ordinates: the
// quadrature of the projections of a Maxwellian in w (host and device; plain data, copied with
// the object that holds it).
struct pkpm_lte_quad {
  int num_quad; // Gauss-Legendre points per velocity cell
  double ordinates[gkyl_gauss_max]; // their ordinates on [-1, 1]
  double weights[gkyl_gauss_max]; // their weights
  double basis_at_ords[gkyl_gauss_max][PKPM_NUM_VEL_MODES]; // the p=2 basis in w at them
};

// The rule of num_quad points (host).
static inline void
pkpm_lte_quad_init(struct pkpm_lte_quad *quad, int num_quad)
{
  quad->num_quad = num_quad;
  memcpy(quad->ordinates, gkyl_gauss_ordinates[num_quad], sizeof(double[num_quad]));
  memcpy(quad->weights, gkyl_gauss_weights[num_quad], sizeof(double[num_quad]));
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  for (int g = 0; g < num_quad; ++g) {
    vel_basis.eval(&quad->ordinates[g], quad->basis_at_ords[g]);
  }
}

// The Maxwellian in w with primitive moments [n, u, vtsq] projected on the p=2 basis of the
// velocity cell with map vmap (physical center and half width of the cell from
// w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta); zero where vtsq is not positive.
GKYL_CU_DH static inline void
pkpm_lte_proj_cell(
  const struct pkpm_lte_quad *quad, const double *vmap, double n, double u, double vtsq,
  double *GKYL_RESTRICT coeff
)
{
  for (int j = 0; j < PKPM_NUM_VEL_MODES; ++j) {
    coeff[j] = 0.0;
  }
  if (vtsq > 0.0) {
    double wc = 0.7071067811865475 * vmap[0], half_dw = 1.224744871391589 * vmap[1];
    double fac = n / sqrt(2.0 * M_PI * vtsq);
    for (int g = 0; g < quad->num_quad; ++g) {
      double dw = wc + half_dw * quad->ordinates[g] - u;
      double f_g = quad->weights[g] * fac * exp(-0.5 * dw * dw / vtsq);
      for (int j = 0; j < PKPM_NUM_VEL_MODES; ++j) {
        coeff[j] += quad->basis_at_ords[g][j] * f_g;
      }
    }
  }
}
