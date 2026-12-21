#include <gkyl_gk_species_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_app.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dynvec.h>
#include <gkyl_elem_type.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_dg_interpolate.h>
#include <gkyl_translate_dim.h>

#include <assert.h>
#include <time.h>

/**
 * Initialize fluid neutral species.
 * 
 * @param gk Input parameters from input files.
 * @param app Gyrokinetic app.
 * @param gkns Neutral species to initialize.
 */
void gk_neut_species_fluid_init(
  struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_species *gkns
);

/**
 * Initialize kinetic neutral species.
 * 
 * @param gk Input parameters from input files.
 * @param app Gyrokinetic app.
 * @param gkns Neutral species to initialize.
 */
void gk_neut_species_kinetic_init(
  struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_species *gkns
);

void gk_neut_species_write_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_write_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_calc_integrated_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm
);

void gk_neut_species_write_integrated_mom_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns
);

void gk_neut_species_write_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_write_init_only(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_write_mom_static(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_write_mom_init_only(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, double tm, int frame
);

void gk_neut_species_n_iter_corr_enabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gkns, int sidx
);

void gk_neut_species_n_iter_corr_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_species *gkns, int sidx
);

void gk_neut_species_release_static(const gkyl_gyrokinetic_app *app, const struct gk_species *gkns);

/**
 * Reduce neutral CFL rates to a rank-local stable timestep.
 *
 * @param app Gyrokinetic app.
 * @param gkns Neutral species.
 * @param cflrate Cellwise CFL frequency.
 * @return Stable timestep; DBL_MAX if there is no constraint.
 */
double gk_neut_species_cfl_dt(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *cflrate
);

/**
 * Finalize CFL accounting for dynamic species.
 *
 * @param app Gyrokinetic app.
 * @param gkns Species object.
 * @param fin Input state used for the RHS.
 * @param tstypes Selected time-stepping type mask.
 * @param cflrate Accumulated cellwise CFL rates, or NULL for an empty group.
 * @return Rank-local stable timestep; DBL_MAX for no constraint.
 */
double gk_neut_species_rhs_cfl_dynamic(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, const struct gkyl_array *fin,
  uint64_t tstypes, struct gkyl_array *cflrate
);
