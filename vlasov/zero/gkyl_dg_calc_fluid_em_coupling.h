#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_fluid_em_coupling gkyl_dg_calc_fluid_em_coupling;

// Input packaged as a struct
struct gkyl_dg_calc_fluid_em_coupling_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1).
  const struct gkyl_range *conf_range; // Configuration-space range of the update.
  int num_species; // Number of fluid species in the update.
  const double *qbym; // Charge/mass of each fluid species (num_species values).
  // Whether the state of each species carries an energy, [rho, rho u, E] (num_species values);
  // false for an isothermal fluid, [rho, rho u]. NULL: all species carry one.
  const bool *has_energy;
  // Equation object of each species that is a special relativistic Euler fluid (gkyl_wv_sr_euler,
  // state [D, S, tau]) and NULL for the others (num_species values). NULL: no species is
  // relativistic. Its equation of state gives the isentrope of the solve. With use_gpu the
  // equation objects must be on the device.
  const struct gkyl_wv_eqn *const *sr_eqn;
  // The arrays below are acquired at the creation of the updater, which reads their current
  // values in every step; they must live where the updater does. The external fields, the
  // applied current and the resistive layer are values at the 2^cdim Gauss-Legendre nodes of
  // each cell (the nodes of the solve, in the order of gkyl_eval_on_quad_nodes), not expansions.
  // Expansions of the applied acceleration [ax, ay, az] of each species (num_species arrays).
  const struct gkyl_array *const *app_accel;
  // External electromagnetic fields [Ex, Ey, Ez, Bx, By, Bz] at the nodes (6 values per node,
  // node after node).
  const struct gkyl_array *ext_em;
  // Applied current [Jx, Jy, Jz] at the nodes (3 values per node, node after node). It adds to
  // the expansion of the other known currents of the step.
  const struct gkyl_array *app_current;
  // Expansions of the other known currents of the step [Jx, Jy, Jz]: the effective current of
  // the curl of B and the currents of species outside the solve.
  const struct gkyl_array *curl_current;
  // Resistive layer, the damping rate of E at the nodes (NULL: none).
  const struct gkyl_array *sigma;
  // The Jacobian of the grid at the nodes (one value per node), which the fluid states carry
  // (jacob) and the field and the other known currents carry (jacob_em). NULL: 1, as for a static
  // field given without it.
  const struct gkyl_array *jacob;
  const struct gkyl_array *jacob_em;
  // Collisions of the species with static species (NULL: none; not with a special relativistic
  // species). fric: for each species (num_species arrays) the 11 values per node
  // [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2] of its friction and temperature
  // relaxation, node after node (gkyl_fluid_coll_static_coefs; zeros for a species without static
  // partners). fric_avg: output of every step, for each species the 5 time averages per node
  // [ubar (3), psi |u^n - ubar|^2, ebar], from which the exchange with each static species follows
  // (gkyl_fluid_coll_static_transfer).
  const struct gkyl_array *const *fric;
  struct gkyl_array *const *fric_avg;
  double epsilon0; // Permittivity of free space.
  // True if the EM fields are static: the species currents do not enter the E rows (E then
  // changes only by the applied current and the other known currents).
  bool is_field_static;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater for the locally implicit (time-centered) fluid-Maxwell source update of p=1
 * DG fluids with state [rho, rho u, (E)], solved directly at each of the 2^cdim Gauss-Legendre
 * nodes of each cell (Wang et al. JCP 2020, appendix D) in the unknowns [Mbar_s, epsilon0 Ebar],
 * with a resistive layer dE/dt = -sigma E (sigma >= 0):
 *
 *   Mbar_s - dt/2 q_s/m_s (rho_s Ebar + Mbar_s x B^n)
 *     = M_s^n + dt/2 (q_s/m_s rho_s E_ext + rho_s a_s)
 *   epsilon0 Ebar + dt phi2 sum_s q_s/m_s Mbar_s = epsilon0 phi E^n - dt phi2 J_app
 *
 * then M^{n+1} = 2 Mbar - M^n, E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n, with
 * x = sigma dt, g2 = exp(-x), phi = (1 - g2)/x, phi2 = (1 - phi)/x (phi = 1, phi2 = 1/2 at x = 0:
 * the implicit midpoint rule). B^n includes B_ext, and J_app is the applied current plus the other
 * known currents. The parts along and across B are solved separately to avoid round-off
 * amplification at large omega_p dt and Omega dt. Without a layer the nodal solve equals the modal
 * solve with exact weak products. Node by node, sum_s |M_s|^2/(2 rho_s) + epsilon0 |E|^2/2
 * changes by -epsilon0 sigma int |E|^2 dt - dt J_app.Ebar; rho and B are unchanged.
 *
 * With collisions with static species (fric), species s has in addition the friction
 * -nu_s M_s + V_s and the relaxation of its internal energy e_s = (3/2) n_s T_s,
 * de_s/dt = -lam_s e_s + C_s + P_s (P_s its share of the frictional heating), integrated exactly
 * with the other forces at their time-centred values. With x_s = nu_s dt and g_s, phi_s, phi2_s
 * the coefficients above at x_s, dt/2 -> dt phi2_s and M_s^n -> phi_s M_s^n + dt phi2_s V_s in
 * the momentum equation, Mbar_s is the time average of the momentum, and
 * M_s^{n+1} = (phi_s/phi2_s) Mbar_s - (phi_s^2/phi2_s - g_s) M_s^n. The balances of the friction
 * and of the relaxation are steady states of the step for any dt, and e_s stays positive.
 *
 * A special relativistic species (sr_eqn) keeps D and its entropy: the solve above is iterated by
 * Newton's method on the secant inertia G_s of each such species, with rho_s -> D_s G_s and
 * q_s/m_s -> (q_s/m_s)/G_s, and tau gains the work of the field along the isentrope.
 *
 * On a mapped grid the fluid states carry the Jacobian of the grid (jacob) and so do the field and
 * the other known currents (jacob_em): the solve divides their node values by it, solves the
 * physical system and multiplies the new momenta, energies and E by it.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_fluid_em_coupling_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_fluid_em_coupling *gkyl_dg_calc_fluid_em_coupling_inew(
  const struct gkyl_dg_calc_fluid_em_coupling_inp *inp
);

/**
 * Advance the fluid state of every species and the electric field by the implicit source
 * update (in place): the momentum and E by the nodal implicit solve, the fluid energy by
 * the change of the bulk kinetic energy (the work of the field), and with collisions with
 * static species that of the internal energy; the density is unchanged.
 * The applied accelerations, the external fields, the known currents, the resistive layer and the
 * collisions with static species are read from the arrays given at the creation of the updater,
 * and the time averages of the collisions are written to fric_avg.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt Time step.
 * @param fluid Fluid state [rho, rho ux, rho uy, rho uz, E] of each species ([D, S, tau] of a
 *   relativistic species, no E without energy; num_species arrays, in the order of the creation),
 *   times jacob: old time in, new time out.
 * @param em EM fields times jacob_em: electric field at the old time in, new time out.
 */
void gkyl_dg_calc_fluid_em_coupling_advance(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
);

/**
 * Delete the updater for the implicit fluid-Maxwell source update.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_fluid_em_coupling_release(struct gkyl_dg_calc_fluid_em_coupling *up);
