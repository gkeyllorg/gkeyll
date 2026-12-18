#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_velocity_map.h>

// Object type
typedef struct gkyl_pkpm_lte_proj_on_basis gkyl_pkpm_lte_proj_on_basis;

// Input packaged as a struct
struct gkyl_pkpm_lte_proj_on_basis_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *phase_basis; // Phase-space basis (serendipity hybrid, p=2 in w).
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity map of the normalized velocity w (the identity map on a uniform grid).
  const struct gkyl_range *vel_range; // Velocity range of the arrays of the velocity map.
  double mass; // Mass of the species (its density is rho/mass).
  int num_quad; // Gauss-Legendre points per velocity cell (3 to gkyl_gauss_max).
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater that projects a local thermodynamic equilibrium (LTE) onto the normalized
 * distributions of a PKPM species. The LTE is the Maxwellian with the physical moments
 * [n, V (3), T/m]; in the variables of the species, w = (v_par - u.b)/xi with u, b and xi its
 * flow velocity, magnetic field unit vector and thermal speed, its parallel distribution per
 * particle of the species is the Maxwellian in w with
 *   density n/n_s, velocity (V - u).b/xi and temperature (T/m)/xi^2   (n_s = rho/mass),
 * and its perpendicular energy per xi^2 is (T/m)/xi^2 times it. The output is the pair [F, G] of
 * these two distributions, as the stored distributions hold them (times the velocity-space
 * Jacobian). The moments and the state of the species are evaluated at the 2^cdim interior
 * Gauss-Legendre nodes of configuration space (gkyl_dg_conf_nodal), where they form the
 * normalized moments pointwise (at p=1 the weak product and quotient have the pointwise values
 * there); at a node where n, n_s, xi or T/m is not positive the LTE is zero. In each velocity
 * cell the Maxwellian is projected on the p=2 basis in w with num_quad Gauss-Legendre points.
 *
 * @param inp Input parameters defined in gkyl_pkpm_lte_proj_on_basis_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_lte_proj_on_basis *gkyl_pkpm_lte_proj_on_basis_inew(
  const struct gkyl_pkpm_lte_proj_on_basis_inp *inp
);

/**
 * Project the LTE with the physical moments moms_lte = [n, V (3), T/m] (p=1 expansions) on the
 * normalized distributions of a species with the state rho, u, xi and bvar. Only the cells of
 * the phase-space range are written.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range (the configuration-space part of phase_range).
 * @param phase_range Phase-space range.
 * @param moms_lte Physical moments of the LTE [n, V (3), T/m].
 * @param rho Mass density of the species.
 * @param u Flow velocity of the species [ux, uy, uz].
 * @param xi Thermal speed of the species (the first expansion is used).
 * @param bvar Magnetic field unit vector [bx, by, bz].
 * @param f_lte Output [F, G] of the LTE, times the velocity-space Jacobian.
 */
void gkyl_pkpm_lte_proj_on_basis_advance(
  const struct gkyl_pkpm_lte_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms_lte,
  const struct gkyl_array *rho, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *bvar, struct gkyl_array *f_lte
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_pkpm_lte_proj_on_basis_release(struct gkyl_pkpm_lte_proj_on_basis *up);
