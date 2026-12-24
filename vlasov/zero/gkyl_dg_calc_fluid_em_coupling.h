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
  // Collisions among the species (mass != NULL): friction, frictional heating and temperature
  // equilibration in the solve (gkyl_fluid_em_coupling_coll_node.h; Newtonian species whose state
  // carries an energy, three degrees of freedom). fric[n] may then be NULL, and so may
  // fric_avg[n], which is given for a species whose averages are read (of its partners too:
  // gkyl_fluid_coll_cross_transfer_avg). coef: the exchange
  // coefficient K of each pair at the nodes. force: expansions [Fx, Fy, Fz] of the force of the
  // transport step on each species, times jacob. share: output of every step, the part of that
  // force the solve took and its work over the step, expansions [P (3), W] times jacob, which the
  // transport step has to take back.
  const double *mass;
  int num_pairs;
  const int (*pair)[2];
  const struct gkyl_array *const *coef;
  const struct gkyl_array *const *force;
  struct gkyl_array *const *share;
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
 * Start of a run of a staggered split: replace the time-centred state (fluids and field, as
 * gkyl_dg_calc_fluid_em_coupling_advance takes them) by the state whose source step over dt has it
 * as its time-centred state (the mean of the states before and after the step), in the
 * time-centred part of the step: X - (dt/2) f(X) with the forces of the step at X, and with
 * collisions (among the species or with static ones) the same start of the internal energies with
 * the heat and the equilibration of the step. The motions of the species that their friction
 * relaxes within the step keep their velocities, and the species whose equilibration is stiff
 * move with their stiff partners. With collisions the time averages of the collisions (fric_avg)
 * are those whose gains over -dt/2 are the exchange of the start: the friction, the heat and the
 * equilibration at the flows and temperatures at which they give the start's change of the
 * momenta and of the internal energies (see fluid_em_coupling_coll_node_start). Host only.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt Step of the first source step.
 * @param fluid Fluid states, updated in place (the density does not change; a Newtonian species
 *   keeps its internal energy without collisions, a relativistic one its entropy).
 * @param em Field, updated in place (E; not if the field is static).
 */
void gkyl_dg_calc_fluid_em_coupling_start(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
);

/**
 * A blend of the states before and after a source step, (1 - w) X_old + w X, with that of the
 * internal energies (fluid_em_coupling_blend_{1,2,3}x_ser_p1): w = 1/2 is the time-centred state of
 * the step, w = tau/dt scales a step dt to an interval tau. Host only.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param w Weight of the states after the step.
 * @param fluid_old Fluid states before the step.
 * @param fluid Fluid states after the step in, the blended states out.
 * @param em_old Field before the step (NULL: no field).
 * @param em Field after the step in, the blended field out (E).
 */
void gkyl_dg_calc_fluid_em_coupling_blend(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double w, struct gkyl_array *const fluid_old[],
  struct gkyl_array *const fluid[], const struct gkyl_array *em_old, struct gkyl_array *em
);

/**
 * Set the step of the weights of the force shared with the transport step (collisions among the
 * species): 0 for that of the solve, as at creation. The half step of a staggered split that brings
 * the state to one time takes the weights of the full step.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt_share The step, or 0.
 */
void gkyl_dg_calc_fluid_em_coupling_set_share_dt(
  struct gkyl_dg_calc_fluid_em_coupling *up, double dt_share
);

/**
 * Delete the updater for the implicit fluid-Maxwell source update.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_fluid_em_coupling_release(struct gkyl_dg_calc_fluid_em_coupling *up);
