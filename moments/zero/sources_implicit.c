#include <float.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_moment_em_coupling_priv.h>
#include <gkyl_sources_explicit_priv.h>
#include <gkyl_sources_fluid_em_priv.h>
#include <gkyl_sources_implicit_priv.h>

// Parts of the sources. We split them from each other.
enum source_part {
  SOURCE_PART_FLUID_EM = 0, // Fluid-field coupling, with the collisions.
  SOURCE_PART_NT,
  SOURCE_PART_VOLUME,
  SOURCE_PART_REACTIVE,
  SOURCE_PART_MEDIUM,
  SOURCE_PART_GR_ULTRA_REL,
  SOURCE_PART_GR_EULER,
  SOURCE_PART_GR_TWOFLUID,
  SOURCE_PART_VACUUM_EINSTEIN,
  SOURCE_PART_VACUUM_EINSTEIN_CONFORMAL,
  SOURCE_PART_GR_MHD,
  SOURCE_NUM_PARTS
};

void
implicit_source_coupling_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *sigma, const double *nT_sources_s[GKYL_MAX_SPECIES],
  double *const *coll_share_s, enum gkyl_moment_step_part part
)
{
  // The first half of a step takes the parts from first to last, and the second half from last
  // to first. A whole step takes them from last to first and back, with one fluid-field solve
  // over the whole step. Two fluid-field solves of half a step in a row would each turn an
  // unresolved plasma oscillation by nearly half a turn. Together they would leave a displacement
  // of the field in place, and the following steps would add theirs.
  int k_lower = part == GKYL_MOMENT_STEP_FIRST_HALF ? 0 : 1 - SOURCE_NUM_PARTS;
  int k_upper = part == GKYL_MOMENT_STEP_SECOND_HALF ? 0 : SOURCE_NUM_PARTS - 1;
  bool is_whole = part == GKYL_MOMENT_STEP_WHOLE;
  double t_whole = t_curr, dt_whole = dt;
  for (int k = k_lower; k <= k_upper; ++k) {
    if (is_whole) {
      t_curr = t_whole + (k > 0 ? 0.5 * dt_whole : 0.0);
      dt = k == 0 ? dt_whole : 0.5 * dt_whole;
    }
    switch ((enum source_part)abs(k)) {
      case SOURCE_PART_FLUID_EM:
        if (mom_em->has_collision) {
          implicit_fluid_em_coll_source_update(
            mom_em, mom_em->nfluids, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current,
            ext_em, sigma, coll_share_s, part
          );
        } else {
          implicit_fluid_em_source_update(
            mom_em, mom_em->nfluids, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current,
            ext_em, sigma
          );
        }
        break;

      case SOURCE_PART_NT:
        if (mom_em->has_nT_sources) {
          explicit_nT_source_update(mom_em, dt, fluid_s, nT_sources_s);
        }
        break;

      case SOURCE_PART_VOLUME:
        if (mom_em->has_volume_sources) {
          explicit_volume_source_update(mom_em, t_curr, dt, fluid_s, em, ext_em);
        }
        break;

      case SOURCE_PART_REACTIVE:
        if (mom_em->has_reactive_sources) {
          explicit_reactive_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_MEDIUM:
        if (mom_em->has_einstein_medium_sources) {
          explicit_medium_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_GR_ULTRA_REL:
        if (mom_em->has_gr_ultra_rel_sources) {
          explicit_gr_ultra_rel_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_GR_EULER:
        if (mom_em->has_gr_euler_sources) {
          explicit_gr_euler_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_GR_TWOFLUID:
        if (mom_em->has_gr_twofluid_sources) {
          explicit_gr_twofluid_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_VACUUM_EINSTEIN:
        if (mom_em->has_vacuum_einstein_sources) {
          explicit_vacuum_einstein_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_VACUUM_EINSTEIN_CONFORMAL:
        if (mom_em->has_vacuum_einstein_conformal_sources) {
          explicit_vacuum_einstein_conformal_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_GR_MHD:
        if (mom_em->has_gr_mhd_sources) {
          explicit_gr_mhd_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_NUM_PARTS:
        break;
    }
  }
}
