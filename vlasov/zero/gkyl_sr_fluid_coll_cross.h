#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_sr_fluid_coll_cross gkyl_sr_fluid_coll_cross;

// A species of the exchange.
struct gkyl_sr_fluid_coll_cross_species {
  double mass; // Species mass.
  const struct gkyl_wv_eqn *eqn; // Its SR Euler equation object (the equation of state).
  int num_partners; // Number of species it collides with.
  int partner[GKYL_MAX_SPECIES]; // Positions of its partners in the list of species.
  double coef[GKYL_MAX_SPECIES]; // Coefficient kappa with each partner.
};

// Input packaged as a struct
struct gkyl_sr_fluid_coll_cross_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1).
  int num_species; // Number of species.
  // The species (num_species of them). Every partner must list the species back, with the same
  // coefficient.
  const struct gkyl_sr_fluid_coll_cross_species *species;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the Coulomb collisions between special relativistic Euler fluids: the
 * four-momentum exchange of the Beliaev-Budker (relativistic Landau) collision operator between
 * drifting Maxwell-Juttner distributions, at the 2^cdim interior Gauss-Legendre nodes of
 * configuration space. For species a and b with four-velocities U, temperatures T and rest-frame
 * number densities n (c = 1),
 *
 *   R_a^nu = -kappa n_a n_b l^{nu mu} (U_a/T_a - U_b/T_b)_mu = -R_b^nu,
 *   kappa = q_a^2 q_b^2 ln(Lambda) / (8 pi eps0^2),
 *
 * with l^{nu mu}(Theta_a, Theta_b, U_a, U_b) the average of the collision kernel over the two
 * distributions, a symmetric positive semi-definite tensor: the species exchange momentum
 * (friction), heat, and the energy and momentum the heat carries, at any relative drift; the
 * exchange vanishes at a common flow and temperature and never lowers the total entropy. For
 * slow drifts of nonrelativistic species it is the Newtonian exchange of gkyl_pkpm_coll_cross
 * with the Spitzer frequencies nu_sr = alpha_E (m_s + m_r)/(2 m_s) n_r/(vtsq_s + vtsq_r)^(3/2),
 * for kappa = (3/4) sqrt(pi/2) m_s m_r alpha_E. The distributions are those of the Synge gas with
 * three velocity dimensions.
 *
 * @param inp Input parameters defined in gkyl_sr_fluid_coll_cross_inp struct.
 * @return New updater pointer.
 */
struct gkyl_sr_fluid_coll_cross *gkyl_sr_fluid_coll_cross_inew(
  const struct gkyl_sr_fluid_coll_cross_inp *inp
);

/**
 * Backward-Euler step of the exchange of every species with its partners at the nodes, with the
 * tensors l of the states before the step and U/T after it. The total momentum and the total
 * energy of the species are conserved at every node, the densities do not change, the total
 * entropy does not decrease, and the states after the step are admissible for any dt.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param fluid Fluid state [D, S (3), tau] times the Jacobian of each species, in the order of the
 *   creation of the updater (p=1 expansions), updated in place.
 */
void gkyl_sr_fluid_coll_cross_advance(
  const struct gkyl_sr_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_sr_fluid_coll_cross_release(struct gkyl_sr_fluid_coll_cross *up);
