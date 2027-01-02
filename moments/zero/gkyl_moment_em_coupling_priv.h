#pragma once

#include <string.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_sources_implicit_priv.h>
#include <gkyl_sources_explicit_priv.h>
#include <gkyl_gr_spacetime.h>

// Arrays of a device update. A pointer is NULL if the update has no such array.
struct gkyl_moment_em_coupling_cu_arrays {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES]; // Fluid variables of each species.
  const struct gkyl_array *fluid_old[GKYL_MAX_SPECIES]; // Fluids before a sweep.
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES]; // Applied accelerations.
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES]; // Sources of the transport terms.
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES]; // Share of the sweeps.
  struct gkyl_array *em; // Electromagnetic field.
  const struct gkyl_array *app_current; // Applied current.
  const struct gkyl_array *ext_em; // External electromagnetic field.
  const struct gkyl_array *sigma; // Conductivity of the resistive layer.
  bool has_coll_share; // True if the update applies the share of the sweeps.
};

// Launch of the device kernel that solves the fluids with the field in the cells of a range.
typedef void (*moment_em_coupling_advance_cu_t)(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt, enum gkyl_moment_step_part part,
  const struct gkyl_range *update_range, const struct gkyl_moment_em_coupling_cu_arrays *arr
);

// Launch of the device kernel that takes the share of a sweep off the fluids in the cells of a
// range.
typedef void (*moment_em_coupling_take_share_cu_t)(
  const gkyl_moment_em_coupling *mom_em, double dt_share, double dt_sweep, bool is_trial,
  const struct gkyl_range *update_range, const struct gkyl_moment_em_coupling_cu_arrays *arr
);

struct gkyl_moment_em_coupling {
  struct gkyl_rect_grid grid; // Grid over which the equations are solved.
  int ndim; // Number of grid dimensions.
  int nfluids; // Number of fluid species.
  struct gkyl_moment_em_coupling_data param[GKYL_MAX_SPECIES]; // Data for each fluid species.

  double qbym[GKYL_MAX_SPECIES]; // Charge to mass ratio of each species (0 for a neutral one).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  bool static_field; // Is the plasma field static? If true, only J is updated to new time step.
  bool ramp_app_E; // Use a linear ramp function for initializing external electric fields.
  double
    t_ramp_E; // Ramp-up time for the linear ramp function for initializing external electric fields.
  bool ramp_app_curr; // Use a linear ramp function for initializing applied currents.
  double t_ramp_curr; // Ramp-up time for the linear ramp function for initializing applied currents.

  bool has_collision; // Run with collisions switched on.
  bool use_rel; // Assume special relativistic fluid species.

  // Matrix of scaling factors for collision frequencies, symmetric (nu_base_sr = nu_base_rs) and
  // not negative. The frequencies are nu_sr = nu_base_sr rho_r and nu_rs = nu_base_rs rho_s.
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  // Pairs with Spitzer frequencies. The frequencies of such a pair are those of nu_base divided
  // by (vtsq_s + vtsq_r)^(3/2), with vtsq = p/rho of the local state at the middle of the step.
  bool nu_is_spitzer[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  // Heat capacity per particle c of each colliding species, with internal energy e = c n T. An
  // ideal gas has c = 1/(gas_gamma - 1).
  double coll_cv[GKYL_MAX_SPECIES];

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

  bool use_gpu; // True if the updater runs on the device.
  struct gkyl_moment_em_coupling *on_dev; // Copy of the object on the device, or the object itself.
  // Launches of the device kernels, compiled for the number of fluid species and for the solve
  // with or without collisions. The host object of a device updater holds them.
  moment_em_coupling_advance_cu_t advance_cu_func;
  moment_em_coupling_take_share_cu_t take_share_cu_func;
};

/**
 * Copy a moment-EM coupling object to the device and store the copy in on_dev. The function
 * chooses the device kernels of the object. The object must have no sources other than the solve
 * of the fluids with the field.
 *
 * @param mom_em Moment-EM coupling object on the host.
 */
void gkyl_moment_em_coupling_cu_dev_init(gkyl_moment_em_coupling *mom_em);

/**
 * Device version of gkyl_moment_em_coupling_implicit_advance. The arrays live on the device.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param update_range Range of the cells to update.
 * @param fluid Fluid variables of each species, updated in place.
 * @param app_accel Applied acceleration of each species.
 * @param p_rhs Rate of change of the fluid variables of each species by the transport terms.
 * @param sigma Conductivity of the resistive layer (NULL for none).
 * @param em Electromagnetic field, updated in place (NULL for fluids without a field).
 * @param app_current Applied current (NULL without a field).
 * @param ext_em External electromagnetic field (NULL without a field).
 * @param coll_share Share of the sweeps on each species, updated in place (NULL for none).
 * @param part Part of the step.
 */
void gkyl_moment_em_coupling_implicit_advance_cu(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], const struct gkyl_array *sigma,
  struct gkyl_array *em, const struct gkyl_array *app_current, const struct gkyl_array *ext_em,
  struct gkyl_array *const *coll_share, enum gkyl_moment_step_part part
);

/**
 * Device version of gkyl_moment_em_coupling_take_share. The arrays live on the device.
 *
 * @param mom_em Moment-EM coupling object, with collisions.
 * @param update_range Range of the cells.
 * @param dt_share Step of the weights of the share.
 * @param dt_sweep Time of the sweep.
 * @param is_trial True for a trial sweep.
 * @param fluid Fluid variables of each species after the sweep, updated in place.
 * @param fluid_old Density and momentum of each species before the sweep.
 * @param coll_share Share of each species, updated in place.
 */
void gkyl_moment_em_coupling_take_share_cu(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *update_range, double dt_share,
  double dt_sweep, bool is_trial, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *fluid_old[GKYL_MAX_SPECIES],
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES]
);
