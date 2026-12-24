#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fv_proj.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_wv_eqn.h>

// Part of a time step that an update of the sources covers.
enum gkyl_moment_step_part {
  GKYL_MOMENT_STEP_FIRST_HALF = 0,
  GKYL_MOMENT_STEP_SECOND_HALF,
  GKYL_MOMENT_STEP_WHOLE
};

struct gkyl_moment_em_coupling_data {
  enum gkyl_eqn_type type; // Equation type.

  double charge; // Species charge.
  double mass; // Species mass.

  double k0; // Closure parameter (for 10-moment equations only; defaults to 0.0).

  // Equation object of a special relativistic Euler species, for its equation of state, and of a
  // colliding Euler species, for its heat capacity 1/(gas_gamma - 1) (NULL: 3/2, gas_gamma = 5/3);
  // not read for the other species.
  const struct gkyl_wv_eqn *equation;
};

struct gkyl_moment_em_coupling_inp {
  const struct gkyl_rect_grid *grid; // Grid over which the equations are solved.
  int nfluids; // Number of fluid species.
  struct gkyl_moment_em_coupling_data param[GKYL_MAX_SPECIES]; // Data for each fluid species.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  bool static_field; // Is the plasma field static? If true, only J is updated to new time step.
  double
    t_ramp_E; // Ramp-up time for the linear ramp function for initializing external electric fields.
  double t_ramp_curr; // Ramp-up time for the linear ramp function for initializing applied currents.

  bool has_collision; // Run with collisions switched on.
  bool use_rel; // Assume special relativistic fluid species.

  // Matrix of scaling factors for collision frequencies, symmetric (nu_base_sr = nu_base_rs), such
  // that nu_sr = nu_base_sr rho_r, and nu_rs = nu_base_rs rho_s.
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];

  bool
    use_explicit_em_coupling; // Use the explicit source-solver for handling moment-EM coupling (not operational yet).

  bool has_nT_sources; // Run with number density and temperature sources.

  bool has_volume_sources; // Run with volume-based geometrical sources.
  double volume_gas_gamma; // Adiabatic index for volume-based geometrical sources.
  double volume_U0; // Initial comoving plasma velocity for volume-based geometrical sources.
  double
    volume_R0; // Initial radial distance from expansion/contraction center for volume-based geometrical sources.

  bool has_reactive_sources; // Run with reactive sources.
  double reactivity_gas_gamma; // Adiabatic index for reactive sources.
  double reactivity_specific_heat_capacity; // Specific heat capacity for reactive sources.
  double reactivity_energy_of_formation; // Energy of formation for reactive sources.
  double reactivity_ignition_temperature; // Ignition temperature for reactive sources.
  double reactivity_reaction_rate; // Reaction rate for reactive sources.

  bool
    has_einstein_medium_sources; // Run with coupled fluid-Einstein sources in plane-symmetric spacetimes.
  double
    medium_gas_gamma; // Adiabatic index for coupled fluid-Einstein sources in plane-symmetric spacetimes.
  double
    medium_kappa; // Stress-energy prefactor for coupled fluid-Einstein sources in plane-symmetric spacetimes.

  bool has_gr_twofluid_sources; // Run with general relativistic two-fluid source terms.
  double gr_twofluid_mass_elc; // Electron mass for general relativistic two-fluid equations.
  double gr_twofluid_mass_ion; // Ion mass for general relativistic two-fluid equations.
  double gr_twofluid_charge_elc; // Electron charge for general relativistic two-fluid equations.
  double gr_twofluid_charge_ion; // Ion charge for general relativistic two-fluid equations.
  double
    gr_twofluid_gas_gamma_elc; // Adiabatic index for electrons in general relativistic two-fluid equations.
  double
    gr_twofluid_gas_gamma_ion; // Adiabatic index for ions in general relativistic two-fluid equations.
  double
    gr_twofluid_e_fact; // Electric field divergence error propagation speed for general relativistic two-fluid equations.

  bool
    has_vacuum_einstein_sources; // Run with vacuum Einstein sources using the Bona-Masso formalism.
  double
    vacuum_einstein_excision_threshold; // Excision threshold (lapse) for vacuum Einstein equations using the Bona-Masso formalism.
  enum gkyl_spacetime_slicing
    vacuum_einstein_spacetime_slicing; // Spacetime slicing condition for vacuum Einstein equations using the Bona-Masso formalism.
  enum gkyl_spacetime_evolution
    vacuum_einstein_spacetime_evolution; // Spacetime evolution system for vacuum Einstein equations using the Bona-Masso formalism.

  bool
    has_vacuum_einstein_conformal_sources; // Run with vacuum Einstein sources using the conformal Bona-Masso formalism.
  double
    vacuum_einstein_conformal_excision_threshold; // Excision threshold (lapse) for vacuum Einstein equations using the conformal Bona-Masso formalism.
  enum gkyl_spacetime_slicing
    vacuum_einstein_conformal_spacetime_slicing; // Spacetime slicing condition for vacuum Einstein equations using the conformal Bona-Masso formalism.
  enum gkyl_spacetime_evolution
    vacuum_einstein_conformal_spacetime_evolution; // Spacetime evolution system for vacuum Einstein equations using the conformal Bona-Masso formalism.
};

// Moment-EM coupling object.
typedef struct gkyl_moment_em_coupling gkyl_moment_em_coupling;

/**
* Create a new moment-EM coupling object, used for integrating the electromagnetic source terms that appear in the multi-fluid equations.
*
* @param inp Input parameters for the moment-EM coupling object.
* @return Moment-EM coupling object.
*/
gkyl_moment_em_coupling *gkyl_moment_em_coupling_new(struct gkyl_moment_em_coupling_inp inp);

/**
 * Integrate the sources of the multi-fluid equations over a part of a time step. The electromagnetic
 * forces, the applied accelerations and the sources of the transport terms are solved together with
 * the electric field, centred in time (Wang et al., JCP 415, 2020; the solve of the DG fluids), for
 * Newtonian and special relativistic species: the step is stable for any plasma and cyclotron
 * frequency. The collisions between Euler fluids are part of this solve
 * (gkyl_fluid_em_coupling_coll_node.h, for any collision frequency). The other sources are split from this one: the two halves of a step take them in
 * opposite orders, and a whole step takes them in halves around the solve of the fluids with the
 * field.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param update_range Range of the cells to update.
 * @param fluid Fluid variables of each species (array size = nfluids), updated in place.
 * @param app_accel Applied acceleration of each species. For a scheme of second order it is the one
 *   at the middle of the part, as are the current, the field and the sources below.
 * @param p_rhs Rate of change of the fluid variables of each species by the transport terms
 *   (e.g., Braginskii transport for Euler/isothermal Euler; the heat flux of a ten-moment closure).
 * @param em Electromagnetic field, updated in place (0 for fluids without one).
 * @param app_current Applied current (0 without a field).
 * @param ext_em External electromagnetic field, e.g. of coils (0 without a field).
 * @param nT_sources Sources of the number density and the temperature of each species.
 * @param background Charge density of a background at rest that is not one of the fluids, which is
 *   the difference of epsilon_0 div(E) and the charge density rho_q of the fluids. With it, the
 *   fluids and the field are solved with the current relative to the bulk flow of the fluids,
 *   J - (rho_q + background) w, and the field equation lacks the other part of the current, which
 *   the caller takes as the convection of the field (gkyl_bulk_convect_field, with the velocity w of
 *   gkyl_moment_em_coupling_bulk_velocity): for relativistic flows. 0: the solve has the whole
 *   current.
 * @param coll_share Share of the sweeps on each species, updated in place: [balance (3), force (3)]
 *   per unit volume, the impulse the sweeps gave up that the solves have not given back and the
 *   force of the last sweep (gkyl_moment_em_coupling_take_share). With collisions the friction has
 *   to balance the force of the sweeps, so the solve gives the share back as a force over its time,
 *   with its energy at the velocity of the center of mass of the colliding species in place of the
 *   work of that force at their flows (the share moves no energy between the species): the share
 *   of the force of the last sweep, with the projector of the solve at the step of the split, over
 *   half of that step (dt/2 in the middle of the sweeps, the dt of either half outside them), so
 *   that it acts at the rate at which the sweeps of the same step take it for any sequence of steps,
 *   and, but in the second half of a step outside the sweeps, the balance as well; the balance loses
 *   what the solve gave. In the middle of the sweeps the solve so takes half of its impulse in
 *   advance from the sweep after it, which gives it back to the balance, and outside them the first
 *   half of a step gives back the change of the share over the step before. What the sweeps took
 *   and the solves gave then differ by the balance alone. 0: no share, as for fluids that no sweep
 *   moves; the diffusion of the species through each other is then too fast at large collision
 *   frequencies.
 * @param part Part of the step.
 */
void gkyl_moment_em_coupling_implicit_advance(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], struct gkyl_array *em,
  const struct gkyl_array *app_current, const struct gkyl_array *ext_em,
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES], const struct gkyl_array *background,
  struct gkyl_array *const *coll_share, enum gkyl_moment_step_part part
);

/**
 * Take the share of the force of a sweep off the fluids after it, for the next solves with
 * collisions (gkyl_moment_em_coupling_implicit_advance). The force of the sweep on a species is the
 * acceleration form of the change of its momentum, F = (M - rho u_old)/dt_sweep with u_old the
 * velocity before the sweep, so that the momentum the mass it moves carries is no force. Its share
 * is P = Pi F, Pi the projector of the friction among the species at the densities after the sweep
 * with the weights of dt_share (fluid_em_coupling_coll_proj; P sums to zero over each set of
 * colliding species). The fluids give up the impulse dt_sweep P, with its energy at the velocity of
 * the center of mass of the colliding species (the energy of a cell is kept, and the internal energy
 * of a species takes the energy of its motion relative to the center of mass, as in the friction),
 * the balance of coll_share accumulates it, and coll_share keeps F: the solves give back the share
 * of F with their own projector at their step, and the balance of what the sweeps took
 * (gkyl_moment_em_coupling_implicit_advance). A cell where that would leave an internal energy
 * below half of its value (at a strong shock) gives up no share, and keeps no force.
 *
 * @param mom_em Moment-EM coupling object (with collisions).
 * @param update_range Range of the cells.
 * @param dt_share Step of the weights of the share: the time step of the split.
 * @param dt_sweep Time of the sweep.
 * @param is_trial A trial sweep, which leaves the fluids and the balance as they are and sets the
 *   force of the share for the first solve of a run with the sources outside the sweeps.
 * @param fluid Fluids after the sweep, updated in place.
 * @param fluid_old Density and momentum of each species before the sweep (four components).
 * @param coll_share Share of each species, [balance (3), force (3)] per unit volume.
 */
void gkyl_moment_em_coupling_take_share(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *update_range, double dt_share,
  double dt_sweep, bool is_trial, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *fluid_old[GKYL_MAX_SPECIES],
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES]
);

/**
 * Velocity w of the bulk flow of the charged fluids: their momentum over their mass, or over their
 * energy (c = 1) for the relativistic ones. The implicit solve takes the same one from the fluids it
 * is given.
 *
 * @param mom_em Moment-EM coupling object.
 * @param range Range of the cells to compute it in.
 * @param fluid Fluid variables of each species (array size = nfluids).
 * @param vel On output, the velocity (three components).
 */
void gkyl_moment_em_coupling_bulk_velocity(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *range,
  struct gkyl_array *const fluid[], struct gkyl_array *vel
);

/**
* Integrate the electromagnetic source terms in the multi-fluid equation system using an explicit forcing solver (specifically either the strong
* stability-preserving third-order Runge-Kutta method or the simple first-order forward-Euler method). The gkyl_range object to be updated should be a
* (non-strict) subrange of the range over which the fluid variable array is defined (i.e. either the fluid variable array gkyl_range object itself, or
* a gkyl_range object initialized using the gkyl_sub_range_init method).
*
* @param mom_em Moment-EM coupling object.
* @param t_curr Current simulation time.
* @param dt Current stable time-step.
* @param update_range Range object over which to integrate the electromagnetic sources using an explicit time integration method.
* @param fluid Array of fluid variables (array size = nfluids).
* @param app_accel Array of acceleration terms to be applied to the fluid equations (for external forces).
* @param p_rhs Array of RHS/source terms to be applied to the pressure tensor (for the case of 10-moment gradient-based closure only).
* @param em Array of electromagnetic variables.
* @param app_current Array of current terms to be applied to the fluid equations (for external current driving).
* @param app_current1 Array of stage-1 current terms to be applied to the fluid equations (for stage-1 of external current driving).
* @param app_current2 Array of stage-2 current terms to be applied to the fluid equations (for stage-2 of external current driving).
* @param ext_em External electromagnetic variables (for EM fields coming from external sources, e.g. coils, capacitors, etc.).
* @param nT_sources Array of number density and temperature source terms.
* @param proj_app_curr The finite-volume projection routine for the external current.
* @param nstrang Indicator of which step in the Strang splitting we are currently considering.
*/
void gkyl_moment_em_coupling_explicit_advance(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], struct gkyl_array *em,
  const struct gkyl_array *app_current, const struct gkyl_array *app_current1,
  const struct gkyl_array *app_current2, const struct gkyl_array *ext_em,
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES], gkyl_fv_proj *proj_app_curr, int nstrang
);

/**
* Delete moment-EM coupling object.
*
* @param mom_em Moment-EM coupling object to delete.
*/
void gkyl_moment_em_coupling_release(gkyl_moment_em_coupling *mom_em);