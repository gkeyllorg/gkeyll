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

// Part of a time step that an update covers.
enum gkyl_moment_step_part {
  GKYL_MOMENT_STEP_FIRST_HALF = 0,
  GKYL_MOMENT_STEP_SECOND_HALF,
  GKYL_MOMENT_STEP_WHOLE
};

struct gkyl_moment_em_coupling_data {
  enum gkyl_eqn_type type; // Equation type.

  double charge; // Species charge.
  double mass; // Species mass.

  double nu0; // Relaxation parameter (for 10-moment equations only; defaults to 0.0).

  // Equation object of a colliding Euler species. The solve reads its adiabatic index for the
  // heat capacity 1/(gas_gamma - 1). NULL gives 3/2 (gas_gamma = 5/3).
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

  // Matrix of scaling factors for collision frequencies, symmetric (nu_base_sr = nu_base_rs) and
  // not negative. The frequencies are nu_sr = nu_base_sr rho_r and nu_rs = nu_base_rs rho_s.
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  // Pairs with Spitzer frequencies, symmetric. The frequencies of such a pair are those of
  // nu_base divided by (vtsq_s + vtsq_r)^(3/2), with vtsq = p/rho of the local state at the
  // middle of the step.
  bool nu_is_spitzer[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];

  bool
    use_explicit_em_coupling; // Use the explicit source-solver for handling moment-EM coupling (not operational yet).

  bool has_nT_sources; // Run with number density and temperature sources.

  bool has_volume_sources; // Run with volume-based geometrical sources.
  double volume_gas_gamma; // Adiabatic index for volume-based geometrical sources.
  double volume_U0; // Initial comoving plasma velocity for volume-based geometrical sources.
  double
    volume_R0; // Initial radial distance from expansion/contraction center for volume-based geometrical sources.

  bool has_resistive_layer_sources; // Run with resistive layer sources.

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

  bool
    has_gr_ultra_rel_sources; // Run with general relativistic source terms (Euler equations, ultra-relativistic equation of state).
  double
    gr_ultra_rel_gas_gamma; // Adiabatic index for general relativistic Euler equations (ultra-relativistic equation of state).

  bool
    has_gr_euler_sources; // Run with general relativistic source terms (Euler equations, general equation of state).
  double
    gr_euler_gas_gamma; // Adiabatic index for general relativistic Euler equations (general equation of state).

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

  bool
    has_gr_mhd_sources; // Run with general relativistic source terms (general relativistic magnetohydrodynamics equations).
  double gr_mhd_gas_gamma; // Adiabatic index for general relativistic magnetohydrodynamics equations.

  // Run the updater on the device. The device updater solves the fluids with the field, with or
  // without collisions and a resistive layer. It has no other sources and no explicit coupling.
  bool use_gpu;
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
 * Integrate the sources of the multi-fluid equations over a part of a time step. We solve the
 * electromagnetic forces, the applied accelerations and the sources of the transport terms
 * together with the electric field, centered in time (Wang et al., JCP 415, 2020). The solve is
 * stable for any plasma and cyclotron frequency. The collisions between Euler fluids are part of
 * this solve (gkyl_fluid_em_coupling_coll_node.h) for any collision frequency. A resistive layer
 * damps the electric field inside the solve.
 *
 * We split the other sources from this solve. The two halves of a step apply them in opposite
 * orders. A whole step applies them in halves around one fluid-field solve.
 *
 * With collisions, the friction must balance the force of the sweeps. The solve therefore gives
 * the share of that force back to the fluids as a force over its time step (see coll_share).
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param update_range Range of the cells to update.
 * @param fluid Fluid variables of each species (array size = nfluids), updated in place.
 * @param app_accel Applied acceleration of each species. A second-order scheme passes its value
 *   at the middle of the part. The same holds for the current, the external field and the
 *   sources below.
 * @param p_rhs Rate of change of the fluid variables of each species by the transport terms
 *   (Braginskii transport for Euler and isothermal Euler, the heat flux of a ten-moment closure).
 * @param sigma Conductivity of the resistive layer (NULL for none).
 * @param em Electromagnetic field, updated in place (NULL for fluids without a field).
 * @param app_current Applied current (NULL without a field).
 * @param ext_em External electromagnetic field, for example that of coils (NULL without a field).
 * @param nT_sources Sources of the number density and the temperature of each species.
 * @param coll_share Share of the sweeps on each species, updated in place. Each cell holds
 *   [balance (3), force (3)] per unit volume. The balance is the impulse that the sweeps gave up
 *   and the solves have not given back. The force is that of the last sweep. See
 *   gkyl_moment_em_coupling_take_share. The solve gives back the balance and half a step of the
 *   share of the stored force. The second half of a step with the sources outside the sweeps
 *   gives back no balance. NULL applies no share. The species then diffuse through each other too
 *   fast at large collision frequencies.
 * @param part Part of the step.
 */
void gkyl_moment_em_coupling_implicit_advance(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], const struct gkyl_array *sigma,
  struct gkyl_array *em, const struct gkyl_array *app_current, const struct gkyl_array *ext_em,
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES], struct gkyl_array *const *coll_share,
  enum gkyl_moment_step_part part
);

/**
 * Take the share of the force of a sweep off the fluids after the sweep. The solves with
 * collisions give it back (gkyl_moment_em_coupling_implicit_advance).
 *
 * The force of the sweep on a species is F = (M - rho u_old)/dt_sweep, with u_old the velocity
 * before the sweep. The momentum that the mass moved by the sweep carries is no force in this
 * form. The share is P = Pi F, with Pi the projector of the friction among the species at the
 * densities after the sweep and the weights of dt_share. P sums to zero over each set of
 * colliding species.
 *
 * The fluids give up the impulse dt_sweep P with its energy at the velocity of the center of
 * mass of the colliding species. The energy of a cell stays the same. The balance of coll_share
 * accumulates the impulse, and coll_share stores F. A cell gives up no share and stores no force
 * if the share would leave an internal energy below half of its value, as at a strong shock.
 *
 * @param mom_em Moment-EM coupling object, with collisions.
 * @param update_range Range of the cells.
 * @param dt_share Step of the weights of the share, the time step of the split.
 * @param dt_sweep Time of the sweep.
 * @param is_trial True for a trial sweep. A trial sweep leaves the fluids and the balance
 *   unchanged and stores the force for the first solve of a run with the sources outside the
 *   sweeps.
 * @param fluid Fluid variables of each species after the sweep, updated in place.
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
