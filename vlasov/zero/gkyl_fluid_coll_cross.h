#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_fluid_coll_cross gkyl_fluid_coll_cross;

// Largest number of species of an exchange with a pair not of the Greene closure (the Newton
// step), and of a source solve with collisions among special relativistic species.
#define GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES 4

// Collision model of a pair of species.
enum gkyl_fluid_coll_cross_model {
  // The exchange of the BGK and LBO collision operators (Greene closure), for a pair of Newtonian
  // species; its coefficient is the exchange coefficient K = 2 A_s A_r/(A_s + A_r),
  // A_s = rho_s nu_sr.
  GKYL_FLUID_COLL_CROSS_GREENE = 0,
  // Coulomb collisions (the Beliaev-Budker operator) between drifting Maxwell-Juttner
  // distributions, for a pair of special relativistic species; its coefficient is
  // kappa = q_s^2 q_r^2 ln(Lambda)/(8 pi eps0^2).
  GKYL_FLUID_COLL_CROSS_COULOMB
};

// A species of the exchange. The updater acquires the arrays at its creation and reads or writes
// their current values in every step; they must live where the updater does.
struct gkyl_fluid_coll_cross_species {
  double mass; // Species mass.
  // SR Euler equation object of a special relativistic species (its equation of state); NULL for
  // a Newtonian species, whose fluid state [rho, M (3), E] has three degrees of freedom.
  const struct gkyl_wv_eqn *sr_eqn;
  // Node values [n, u (3), vtsq] of a Newtonian species before the step (NULL for a special
  // relativistic species).
  const struct gkyl_array *prim;
  struct gkyl_array *temp_ratio; // Output: node values of the temperature before over after.
  int num_partners; // Number of species it collides with.
  int partner[GKYL_MAX_SPECIES]; // Positions of its partners in the list of species.
  enum gkyl_fluid_coll_cross_model model[GKYL_MAX_SPECIES]; // Collision model with each partner.
  // Node values of the coefficient of the pair with each partner (K or kappa). The coefficient
  // of a pair is read from the array of its first species in the list of species; that of the
  // other is not read (it may be NULL).
  const struct gkyl_array *coef[GKYL_MAX_SPECIES];
};

// Input packaged as a struct
struct gkyl_fluid_coll_cross_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1).
  int num_species; // Number of species.
  // The species (num_species of them). Every partner must list the species back, with the same
  // model.
  const struct gkyl_fluid_coll_cross_species *species;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the momentum and energy exchange between species with a fluid state
 * (Euler fluids and the fluid aspect of PKPM species, Newtonian with three degrees of freedom or
 * special relativistic), at the 2^cdim interior Gauss-Legendre nodes of configuration space. With
 * P = [energy, momentum] the densities of a species and beta = [-W, u]/T its inverse-temperature
 * four-vector (W = 1 for a Newtonian species), every pair exchanges
 *
 *   dP_s/dt = -L_sr (beta_s - beta_r) = -dP_r/dt,
 *
 * with L_sr a symmetric positive semi-definite matrix: momentum (friction), heat, and the
 * frictional heating, as one term that vanishes at a common flow and temperature and never lowers
 * the total entropy. The matrix is that of the collision model of the pair:
 *
 * - GKYL_FLUID_COLL_CROSS_GREENE, Newtonian species: the exchange of the BGK and LBO operators,
 *     R_s = K (u_r - u_s),  Q_s = u_s . R_s + K [3 (T_r - T_s) + m_r |u_r - u_s|^2]/(m_s + m_r),
 *   which is the matrix that is diagonal in the frame of the centre of mass of the pair.
 * - GKYL_FLUID_COLL_CROSS_COULOMB, special relativistic species (c = 1): the exchange of the
 *   Beliaev-Budker (relativistic Landau) operator between drifting Maxwell-Juttner distributions
 *   (Synge gas with three velocity dimensions), L = kappa n_s n_r l(Theta_s, Theta_r, U_s, U_r)
 *   with n the rest-frame number densities, at any temperatures and relative drift. For slow
 *   drifts of cold species it is the first model with the Spitzer frequencies
 *   nu_sr = alpha_E (m_s + m_r)/(2 m_s) n_r/(vtsq_s + vtsq_r)^(3/2), for
 *   kappa = (3/4) sqrt(pi/2) m_s m_r alpha_E.
 *
 * @param inp Input parameters defined in gkyl_fluid_coll_cross_inp struct.
 * @return New updater pointer.
 */
struct gkyl_fluid_coll_cross *gkyl_fluid_coll_cross_inew(const struct gkyl_fluid_coll_cross_inp *inp
);

/**
 * Backward-Euler step of the exchange of every species with its partners at the nodes. The total
 * momentum and the total energy of the species are conserved at every node, the densities do not
 * change, and the temperatures after the step are positive for any dt. The coefficients (and the
 * node values of the Newtonian species) are read from the arrays of the species of the updater,
 * and the temperature ratios are written to them.
 *
 * If every pair has the Greene closure the step is linear, with the exchange coefficients K_sr of
 * the state before the step:
 *
 *   rho_s (u_s' - u_s) = dt sum_r K_sr (u_r' - u_s')
 *   (3/2) n_s (T_s' - T_s) = dt sum_r K_sr [3 (T_r' - T_s') + m_r |u_r' - u_s'|^2] / (m_s + m_r)
 *                            + rho_s |u_s' - u_s|^2 / 2,
 *
 * two symmetric systems (a positive diagonal plus the Laplacian of the collisions) solved without
 * cancellation at any dt.
 *
 * Otherwise (any pair with Coulomb collisions) it is P_s' - P_s = -dt sum_r L_sr (beta_s' -
 * beta_r'), with the matrices L_sr of the states before the step and beta after it, solved by
 * Newton's method; it has one solution and the total entropy does not decrease.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param fluid Fluid state ([rho, M (3), E], or [D, S (3), tau] of a special relativistic
 *   species) times the Jacobian of each species, in the order of the creation of the updater (p=1
 *   expansions), updated in place.
 */
void gkyl_fluid_coll_cross_advance(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
);

/**
 * A further iteration of the step of gkyl_fluid_coll_cross_advance, from the same states: the
 * Newton solve takes its pair matrices at the states fluid_rate (those a previous iteration
 * predicted) instead of the states before the step. The linear step has no matrices; it reads its
 * exchange coefficients and node values from the arrays of the species, which the caller updates.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param fluid_rate Fluid state times the Jacobian of each species at which the pair matrices are
 *   evaluated, in the order of the creation of the updater.
 * @param fluid Fluid state times the Jacobian of each species before the step, updated in place.
 */
void gkyl_fluid_coll_cross_advance_at(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
);

/**
 * The momentum and energy each species gained from each of its partners in the step that
 * gkyl_fluid_coll_cross_advance (or gkyl_fluid_coll_cross_advance_at) just took over dt, for an
 * updater whose pairs all have the Greene closure (the linear step), from the node values of the
 * species after the step: the species s gained from its partner r
 *
 *   dt K_sr (u_r' - u_s')  and
 *   dt K_sr {(u_r' - u_s') . u_s' + [3 (T_r' - T_s') + m_r |u_r' - u_s'|^2] / (m_s + m_r)},
 *
 * with the exchange coefficients of the step. The two species of a pair gain opposite amounts,
 * and the gains of a species from all its partners sum to the changes of its momentum and energy
 * in the step. The gains are differences of flows and temperatures that the step brings together,
 * so their relative round-off grows with dt times the exchange rate.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param prim Node values [n, u (3), vtsq] of each species after the step, in the order of the
 *   creation of the updater.
 * @param transfer Output, for each species: four components for each of its partners (in their
 *   order in its input), the cell averages of the Jacobian times the momentum (3) and the energy
 *   gained from the partner.
 */
void gkyl_fluid_coll_cross_transfer(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  struct gkyl_array *const transfer[]
);

/**
 * The same for a step of the pairs in the source solve of the fluid-EM coupling
 * (gkyl_fluid_em_coupling_coll_node.h), from the averages of the solve [ubar (3), var, ebar]: the
 * species s gained from its partner r the momentum dt K_sr (ubar_r - ubar_s) and the energy
 *
 *   dt K_sr {(ubar_r - ubar_s) . ubar_s - var_s
 *            + [3 (Tbar_r - Tbar_s) + m_r (|ubar_r - ubar_s|^2 + var_s + var_r)] / (m_s + m_r)},
 *
 * with Tbar = ebar/(1.5 n). Not on the device, where the source step does not take the collisions.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step of the solve.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param prim Node values [n, u (3), vtsq] of each species (the density is read).
 * @param avg Averages of the solve for each species, 5 values per node, node after node.
 * @param transfer Output, as in gkyl_fluid_coll_cross_transfer.
 */
void gkyl_fluid_coll_cross_transfer_avg(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  const struct gkyl_array *const avg[], struct gkyl_array *const transfer[]
);

/**
 * The exchange of every species with its partners at given states: the closure of the step of
 * gkyl_fluid_coll_cross_advance evaluated at those states, with the coefficients in the arrays of
 * the species as the step reads them. Species s gains the energy R^0_s and the momentum R_s per
 * unit time,
 *
 *   [R^0, R]_s = -sum_r L_sr (beta_s - beta_r),
 *
 * with the pair matrices and beta of the states (for Newtonian pairs R_s = sum_r K_sr (u_r - u_s)
 * and R^0_s = u_s . R_s + sum_r K_sr [3 (T_r - T_s) + m_r |u_r - u_s|^2]/(m_s + m_r)). It writes
 * [R (3), R^0, Q], Q = R^0 - v . R the heating of the species in the frame of its flow, v = u/W
 * its three-velocity (W Q = -u_mu R^mu is the heating per unit volume and time in its rest frame,
 * a scalar). The gains of a pair are opposite: sum_s R_s = 0 and sum_s R^0_s = 0 at every node,
 * and sum_s W_s Q_s/T_s >= 0 is the production of the entropy (for Newtonian pairs
 * sum_s Q_s = sum over the pairs of K_sr |u_r - u_s|^2). A pair whose two species do not both have
 * a positive density and temperature at a node exchanges nothing there. Host only.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param fluid Fluid state times the Jacobian of each species, in the order of the creation of the
 *   updater (p=1 expansions).
 * @param exch Output for each species (a NULL entry is not written): the p=1 expansions of
 *   [R (3), R^0, Q], without the Jacobian.
 */
void gkyl_fluid_coll_cross_exchange(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *const fluid[],
  struct gkyl_array *const exch[]
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_fluid_coll_cross_release(struct gkyl_fluid_coll_cross *up);
