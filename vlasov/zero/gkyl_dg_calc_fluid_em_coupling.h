#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Number of components of the share of a species that a transport step of the staggered split takes
// back, expansions [P (3), W, D (3)] (gkyl_dg_calc_fluid_em_coupling_stage_share; at a node,
// FLUID_EM_COUPLING_COLL_NUM_SPLIT values).
#define GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE 7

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
  // carries an energy, three degrees of freedom; a species without one, an isothermal Euler or
  // ten-moment fluid, may be in the solve without a pair or a static partner, a spectator that
  // takes the Lorentz force). fric[n] may then be NULL, and so may
  // fric_avg[n], which is given for a species whose averages are read (of its partners too:
  // gkyl_fluid_coll_cross_transfer_avg). coef: the exchange
  // coefficient K of each pair at the nodes. share: output of advance with collisions among the
  // species, the part of the force the solve took and its work per unit time, expansions [P (3),
  // W] times jacob (NULL otherwise).
  // proj: output of every source step of a split with a share (gkyl_dg_calc_fluid_em_coupling_step:
  // collisions among the species, or collisions with static species, which then share the force
  // too), the projector of the share of the transport step after it at the nodes (num_species
  // values per node, node after node: proj[s] at node n, [proj_s0, ..., proj_s(num_species - 1)]),
  // which the stages of that step apply (gkyl_dg_calc_fluid_em_coupling_stage_share). Either share
  // or proj is needed with collisions; advance needs share, the step proj.
  // force: expansions [Fx, Fy, Fz] of the force of the transport step on each species, times
  // jacob, which the solve shares with collisions among the species and the source step of a split
  // takes in full (NULL: no source step of a split, no such collisions).
  // cv: the heat capacity per particle c of each species with collisions, e = c n T (1/(gamma - 1)
  // of an ideal gas; NULL: 3/2), so that the temperatures of the collisions are those of the
  // equations of state.
  const double *mass;
  const double *cv;
  int num_pairs;
  const int (*pair)[2];
  const struct gkyl_array *const *coef;
  const struct gkyl_array *const *force;
  struct gkyl_array *const *share;
  struct gkyl_array *const *proj;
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
 * Source step of a staggered split (vlasov_update_op_split.c): from the midpoint of the transport
 * step before, dt_old (0 at the start of a run), to that of the step after, dt_new. The momenta give
 * back the offset (dt_old/2)(F - P_old) of the transport step before (F its force, force; P_old the
 * share it took back, share_old), the solve over (dt_old + dt_new)/2 takes all of F and the change
 * of the share of the step before to the middle of the solve (from the change D of the share over
 * the stages of that step), and the momenta take the offset (dt_new/2)(F - P) of the step after, P
 * the share of F with the weights of max(dt_new, (dt_old + dt_new)/2), so that a motion the solve
 * takes with theta > 1/2 has all of F in it for any steps (its projector written to proj, which the
 * stages of the step after apply: gkyl_dg_calc_fluid_em_coupling_stage_share), so that an equilibrium of the
 * solve and the transport steps stays one for any sequence of steps, and the friction balances the
 * force of the transport step at the time of the field of the solve
 * (fluid_em_coupling_coll_node_split_step, fluid_em_coupling_sr_node_split_step,
 * fluid_em_coupling_sr_coll_node_split_step). The time averages (fric_avg) are those of the solve.
 * For dt_old = dt_new without collisions or relativistic species, the step is the solve over dt_new
 * (advance), the kicks then being the change of variables of the time-centred solve, and rep and
 * wshare are 0. Needs force, and proj with a share. Host only.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt_old Transport step before (0: the start of a run).
 * @param dt_new Transport step after.
 * @param is_sync The step of the output: dt_old = dt_new, the share that of share_old (proj is
 *   not written).
 * @param share_old Share of each species the transport step before took back, expansions [P (3),
 *   W, D (3)] times jacob (FLUID_EM_COUPLING_COLL_NUM_SPLIT components;
 *   gkyl_dg_calc_fluid_em_coupling_stage_share; NULL, or NULL for a species: none).
 * @param fluid Fluid states, updated in place (the density does not change).
 * @param em Field, updated in place (E; not if the field is static).
 * @param rep Output (NULL: none), the work of the kicks less that of the offsets at the
 *   time-centred flows, summed over the species: an expansion of one component times jacob.
 * @param wshare Output (NULL: none), the work of the impulse of the share in the solve at its
 *   time-centred flows, summed over the species: an expansion of one component times jacob. It
 *   differs from the work the transport steps take back with the share (W) by the change of the
 *   flows over a step.
 * @param em_mean Output (NULL: none), the time mean over the solve of the electric field at which
 *   the known currents do work, [Ex, Ey, Ez] as em: a known current J does the work
 *   -dt J . em_mean on the field. (E^n + E^{n+1})/2 of the time-centred solve, and the mean over
 *   the parts of the solve with collisions among relativistic species
 *   (fluid_em_coupling_sr_coll_node_solve_mode).
 * @return Number of nodes whose solve did not take the whole step (collisions among relativistic
 *   species, which then keep the states of the parts of the step found).
 */
int gkyl_dg_calc_fluid_em_coupling_step(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt_old, double dt_new, bool is_sync,
  const struct gkyl_array *const share_old[], struct gkyl_array *const fluid[],
  struct gkyl_array *em, struct gkyl_array *rep, struct gkyl_array *wshare,
  struct gkyl_array *em_mean
);

/**
 * A blend of the states before and after a source step, (1 - w) X_old + w X (0 <= w <= 1), with
 * that of the internal energies, or of the pressure tensors of ten-moment species (positive for
 * any such w), or, of a relativistic species, of its energies at the blended momentum on the
 * isentropes of the two states (fluid_em_coupling_blend_{1,2,3}x_ser_p1): w = 1/2 is the
 * time-centred state of the step. Host only.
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
 * The share of the force of a stage of the transport step of a staggered split that the source step
 * before it gave to its solve (vlasov_update_op_split.c): at the nodes, P_s = sum_r proj_sr fhat'_r
 * with the projector of the source step (proj of the last gkyl_dg_calc_fluid_em_coupling_step) and
 * the acceleration force fhat of the forward-Euler step of the stage, R_M - u R_rho (rho (u - u_0)
 * over the step; S - S_iso(q, u_0) of a relativistic species, fluid_em_coupling_sr_isen_momentum,
 * less its value at the state of the start of the stage, zero but for round-off), which leaves the
 * momentum that the change of the density carries at the velocity of the stage to the transport.
 * fhat' is fhat less the force I_s a_G of the common acceleration a_G = sum fhat/sum I of each group
 * of species that collide with each other (the pairs with a coefficient at the node) and with no
 * static species, with the inertias I of the stage (rho, D h W of a relativistic species): the
 * projector annihilates the force of a common acceleration at the inertias of the source step, and
 * fhat' is the same force at the inertias of the stage, so that a common acceleration has no share
 * when the composition of the stage differs from that of the source step (exactly the projector
 * at the inertias of the stage for a pair, and for a group whose relative motions are stiff; the
 * share sums to zero over each group). The right-hand side of the momentum loses P, and that of the
 * energy its work P . u at the velocity of the stage, so that the internal energy of the stage does
 * not change (D and the entropy of a relativistic species, to first order). A stiff relative motion
 * then does not move in the transport step: the solve balances its whole force. share accumulates
 * what the step takes, the realized share of the next source step: the SSP-RK3 mean of the shares
 * of the stages (weights 1/6, 1/6, 2/3) and its work, and D = P_2 - P_1, the share of the second
 * stage less that of the first, from which the next source step moves the share to the middle of
 * its solve by a linear extrapolation. The third stage scales D at each node by
 * |D|^2/(|D|^2 + 4 |Q|^2), Q = P_1 + P_2 - 2 P_3: 1 for a share linear in time, 1/(1 + theta^2)
 * for one that oscillates with a phase theta per step, whose extrapolation would grow it (the
 * share at the middle of the solve stays second order in dt). The squares are summed over each set
 * of species that the projector couples at the node, and the set takes one factor, so that its D
 * still sums to zero and the limit adds no momentum to a group with no static partner. Host only.
 *
 * @param up Updater for computing fluid-EM coupling (with a share and its projector).
 * @param dt Step of the stage (the forward-Euler step).
 * @param stage Stage of the SSP-RK3 step, 1, 2 or 3 (the first sets share, the others add to it).
 * @param fluid State of each species at the start of the stage (times jacob).
 * @param rhs Right-hand side of each species for the stage (times jacob), less the share out.
 * @param share Accumulated share of each species, expansions [P (3), W, D (3)] times jacob
 *   (FLUID_EM_COUPLING_COLL_NUM_SPLIT components; W = P . u).
 */
void gkyl_dg_calc_fluid_em_coupling_stage_share(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, int stage,
  const struct gkyl_array *const fluid[], struct gkyl_array *const rhs[],
  struct gkyl_array *const share[]
);

/**
 * The force of a transport step of a staggered split, the input of the source step after it: the
 * acceleration force at the nodes, (rho_1 (u_1 - u_0))/dt of a Newtonian species and
 * (S_1 - S_iso(q_1, u_0))/dt of a relativistic one (gkyl_dg_calc_fluid_em_coupling_stage_share),
 * plus the share that step took back (NULL: none). The momentum that the change of the density
 * carries is not a force: a fluid moving at a constant velocity has none. Host only.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt The transport step.
 * @param fluid_old States before the step (times jacob).
 * @param fluid_new States after the step (times jacob).
 * @param share Share the step took back, expansions [P (3), W, D (3)] times jacob (NULL, or NULL
 *   for a species: none; P is read).
 * @param force Output, expansions [Fx, Fy, Fz] times jacob of the force on each species.
 */
void gkyl_dg_calc_fluid_em_coupling_transport_force(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt,
  const struct gkyl_array *const fluid_old[], const struct gkyl_array *const fluid_new[],
  const struct gkyl_array *const share[], struct gkyl_array *const force[]
);

/**
 * Delete the updater for the implicit fluid-Maxwell source update.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_fluid_em_coupling_release(struct gkyl_dg_calc_fluid_em_coupling *up);
