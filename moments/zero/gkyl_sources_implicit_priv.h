#pragma once

#include <gkyl_moment_em_coupling.h>
#include <gkyl_util.h>

// Forward-declaration of the private gkyl_moment_em_coupling object type.
typedef struct gkyl_moment_em_coupling gkyl_moment_em_coupling;

/**
 * Apply all the sources of a cell over a part of a time step. We split the sources from each
 * other. The two halves of a step apply them in opposite orders. A whole step applies the other
 * sources in halves around one fluid-field solve, which makes the step symmetric in time.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms.
 * @param em Electromagnetic field, updated in place (NULL for fluids without a field).
 * @param app_current Applied current.
 * @param ext_em External electromagnetic field.
 * @param sigma Conductivity of the resistive layer in the cell (NULL for none).
 * @param nT_sources_s Sources of the number density and the temperature of each species.
 * @param coll_share_s Share of the sweeps of each species, updated in place (NULL for none).
 * @param part Part of the step.
 */
void implicit_source_coupling_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *sigma, const double *nT_sources_s[GKYL_MAX_SPECIES],
  double *const *coll_share_s, enum gkyl_moment_step_part part
);
