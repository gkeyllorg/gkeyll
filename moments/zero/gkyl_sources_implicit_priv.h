#pragma once

#include <gkyl_util.h>

// Forward-declaration of the private gkyl_moment_em_coupling object type.
typedef struct gkyl_moment_em_coupling gkyl_moment_em_coupling;

/**
 * Forces on the fluids of a cell and the electric field over a time step: the Lorentz force of the
 * field, the applied accelerations and the sources of the transport terms, with the currents of
 * the fluids and the applied current in Ampere's law. The fluids and the electric field are solved
 * together, centred in time (fluid_em_coupling_node_solve, the solve of the DG fluids, and
 * fluid_em_coupling_sr_node_solve with relativistic species): the step keeps the energy of the
 * fluids and the field and is stable for any plasma and cyclotron frequency. The pressure tensor
 * of a ten-moment fluid rotates in the magnetic field and relaxes at the rate of its k0.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the step.
 * @param dt Time step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species, at the middle of the step.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms
 *   (Braginskii transport, the heat flux of a ten-moment closure); that of the density is not
 *   used, and a relativistic species takes none.
 * @param em Electromagnetic field, the electric field updated in place (0 for fluids without one).
 * @param app_current Applied current, at the middle of the step (not read without a field).
 * @param ext_em External electromagnetic field, at the middle of the step (not read without a
 *   field).
 * @param background Charge density of a background at rest, if the current is to be relative to the
 *   bulk flow (see gkyl_moment_em_coupling_implicit_advance; 0 for the whole current).
 */
void implicit_fluid_em_source_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *background
);

/**
 * The same with the collisions between the species, which are Euler fluids: the exchange of momentum,
 * the frictional heating and the exchange of heat, in one solve with the Lorentz force and Ampere's
 * law (fluid_em_coupling_coll_node_solve, the solve of the DG fluids). The friction balances the
 * electric field in it, and the force of the sweeps through the share of that force that the sweeps
 * took (implicit_fluid_em_coll_take_share), which the solve gives back. The step keeps the total
 * momentum and energy of the fluids and the field, and damps the relative flows at any collision
 * frequency.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the step.
 * @param dt Time step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species, at the middle of the step.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms.
 * @param em Electromagnetic field, the electric field updated in place (0 for fluids without one).
 * @param app_current Applied current, at the middle of the step (not read without a field).
 * @param ext_em External electromagnetic field, at the middle of the step (not read without a
 *   field).
 * @param coll_share_s Share of the sweeps of each species, [balance (3), force (3)] per unit volume,
 *   updated: the impulse the solve gives back is taken off the balance (see
 *   gkyl_moment_em_coupling_implicit_advance; 0: no share).
 * @param part Part of the step: the sweeps are after the first half of a step, before the second,
 *   and on both sides of a whole one.
 */
void implicit_fluid_em_coll_source_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, double *const *coll_share_s, enum gkyl_moment_step_part part
);

/**
 * The share of the force of a sweep taken off the fluids of a cell after it (see
 * gkyl_moment_em_coupling_take_share).
 *
 * @param mom_em Moment-EM coupling object (with collisions).
 * @param dt_share Step of the weights of the share.
 * @param dt_sweep Time of the sweep.
 * @param is_trial A trial sweep, which sets the force of the share and takes nothing.
 * @param fluid_s Fluid variables of each species after the sweep, updated in place.
 * @param fluid_old_s Density and momentum of each species before the sweep.
 * @param share_s Share of each species, [balance (3), force (3)]: the impulse taken is added to the
 *   balance, and the force is that of the sweep.
 */
void implicit_fluid_em_coll_take_share(
  const gkyl_moment_em_coupling *mom_em, double dt_share, double dt_sweep, bool is_trial,
  double *fluid_s[GKYL_MAX_SPECIES], const double *fluid_old_s[GKYL_MAX_SPECIES],
  double *share_s[GKYL_MAX_SPECIES]
);

/**
 * Velocity of the bulk flow of the charged fluids of a cell: their momentum over their mass, or over
 * their energy (c = 1) for the relativistic ones.
 *
 * @param mom_em Moment-EM coupling object.
 * @param fluid_s Fluid variables of each species.
 * @param vel On output, the velocity (three components).
 */
void fluid_bulk_velocity(
  const gkyl_moment_em_coupling *mom_em, double *const fluid_s[GKYL_MAX_SPECIES], double vel[3]
);

/**
 * All the sources of a cell over a part of a time step, split from each other. The two halves of a
 * step take them in opposite orders, and a whole step takes the others in halves around the solve of
 * the fluids with the electric field, so that the step is symmetric in time.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms.
 * @param em Electromagnetic field, updated in place (0 for fluids without one).
 * @param app_current Applied current.
 * @param ext_em External electromagnetic field.
 * @param nT_sources_s Sources of the number density and the temperature of each species.
 * @param background Charge density of a background at rest, if the current is to be relative to the
 *   bulk flow (see gkyl_moment_em_coupling_implicit_advance; 0 for the whole current).
 * @param coll_share_s Share the sweeps took from each species, updated (see
 *   gkyl_moment_em_coupling_implicit_advance; 0 for none).
 * @param part Part of the step.
 */
void implicit_source_coupling_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *nT_sources_s[GKYL_MAX_SPECIES], const double *background,
  double *const *coll_share_s, enum gkyl_moment_step_part part
);
