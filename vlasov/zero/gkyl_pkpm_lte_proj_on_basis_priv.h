// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_lte_priv.h>
#include <gkyl_pkpm_lte_proj_on_basis.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_pkpm_lte_proj_on_basis {
  int cdim; // configuration-space dimensions
  int num_conf_basis; // number of configuration-space basis functions (and of nodes)
  int num_phase_basis; // number of phase-space basis functions
  double mass; // mass of the species
  struct pkpm_lte_quad quad; // quadrature of the projection in each velocity cell
  struct pkpm_vel_map vel_map; // velocity map of w
  dg_conf_nodal_kern_t conf_to_nodal; // configuration-space expansion to node values
  dg_conf_nodal_kern_t phase_to_modal; // accumulate the nodal form onto a phase-space expansion

  uint32_t flags;
  struct gkyl_pkpm_lte_proj_on_basis *on_dev; // pointer to itself or device data
};

// Moments of the LTE in the variables of the species at the configuration-space nodes of a cell:
// [n/n_s, (V - u).b/xi, (T/m)/xi^2], all zero at a node where n, n_s, xi or T/m is not positive.
GKYL_CU_DH static inline void
pkpm_lte_proj_on_basis_norm_moms(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const double *moms_lte, const double *rho,
  const double *u, const double *xi, const double *bvar, double norm[3][PKPM_MAX_CONF_BASIS]
)
{
  int nc = up->num_conf_basis;
  double lte_n[PKPM_PRIM_NUM_COMP][PKPM_MAX_CONF_BASIS];
  double rho_n[PKPM_MAX_CONF_BASIS], xi_n[PKPM_MAX_CONF_BASIS];
  double u_n[3][PKPM_MAX_CONF_BASIS], b_n[3][PKPM_MAX_CONF_BASIS];
  for (int c = 0; c < PKPM_PRIM_NUM_COMP; ++c) {
    up->conf_to_nodal(&moms_lte[c * nc], lte_n[c]);
  }
  up->conf_to_nodal(rho, rho_n);
  up->conf_to_nodal(xi, xi_n);
  for (int c = 0; c < 3; ++c) {
    up->conf_to_nodal(&u[c * nc], u_n[c]);
    up->conf_to_nodal(&bvar[c * nc], b_n[c]);
  }
  for (int q = 0; q < nc; ++q) {
    double n_spec = rho_n[q] / up->mass, n = lte_n[PKPM_PRIM_N][q];
    double vtsq = lte_n[PKPM_PRIM_VTSQ][q], xi_q = xi_n[q];
    if (n_spec > 0.0 && xi_q > 0.0 && n > 0.0 && vtsq > 0.0) {
      double du_par = 0.0;
      for (int i = 0; i < 3; ++i) {
        du_par += (lte_n[PKPM_PRIM_U + i][q] - u_n[i][q]) * b_n[i][q];
      }
      norm[0][q] = n / n_spec;
      norm[1][q] = du_par / xi_q;
      norm[2][q] = vtsq / (xi_q * xi_q);
    } else {
      norm[0][q] = norm[1][q] = norm[2][q] = 0.0;
    }
  }
}

// [F, G] of the LTE in one phase-space cell from its normalized moments at the configuration
// nodes: the Maxwellian in w projected on the p=2 basis of the velocity cell at each node, times
// the Jacobian of the cell (constant in it), and G = (T/m)/xi^2 F; then the nodal form to modes.
GKYL_CU_DH static inline void
pkpm_lte_proj_on_basis_cell(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const double norm[3][PKPM_MAX_CONF_BASIS],
  const double *vmap, double jacob, double *GKYL_RESTRICT f_lte
)
{
  int nc = up->num_conf_basis, np = up->num_phase_basis;
  double fn[PKPM_MAX_PHASE_BASIS], gn[PKPM_MAX_PHASE_BASIS];
  for (int q = 0; q < nc; ++q) {
    double coeff[PKPM_NUM_VEL_MODES], vtsq = norm[2][q];
    pkpm_lte_proj_cell(&up->quad, vmap, jacob * norm[0][q], norm[1][q], vtsq, coeff);
    for (int j = 0; j < PKPM_NUM_VEL_MODES; ++j) {
      fn[q * PKPM_NUM_VEL_MODES + j] = coeff[j];
      gn[q * PKPM_NUM_VEL_MODES + j] = vtsq * coeff[j];
    }
  }
  for (int k = 0; k < 2 * np; ++k) {
    f_lte[k] = 0.0;
  }
  up->phase_to_modal(fn, f_lte);
  up->phase_to_modal(gn, &f_lte[np]);
}

/**
 * Sizes, constants and quadrature of the updater (shared by the host and device constructors);
 * the kernels and the velocity map are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_lte_proj_on_basis_setup(
  struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_pkpm_lte_proj_on_basis_inp *inp
);

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_pkpm_lte_proj_on_basis_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_lte_proj_on_basis *gkyl_pkpm_lte_proj_on_basis_cu_dev_inew(
  const struct gkyl_pkpm_lte_proj_on_basis_inp *inp
);

/**
 * Device version of gkyl_pkpm_lte_proj_on_basis_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param phase_range Phase-space range.
 * @param moms_lte Physical moments of the LTE [n, V (3), T/m].
 * @param rho Mass density of the species.
 * @param u Flow velocity of the species.
 * @param xi Thermal speed of the species.
 * @param bvar Magnetic field unit vector.
 * @param f_lte Output [F, G] of the LTE, times the velocity-space Jacobian.
 */
void gkyl_pkpm_lte_proj_on_basis_advance_cu(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms_lte,
  const struct gkyl_array *rho, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *bvar, struct gkyl_array *f_lte
);
