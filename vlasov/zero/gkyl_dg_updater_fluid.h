#pragma once

#include <gkyl_dg_array_mask.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_euler.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_updater_fluid gkyl_dg_updater_fluid;

// return type for drag and diffusion timers
struct gkyl_dg_updater_fluid_tm {
  double fluid_tm; // time for fluid updates
};

// Input packaged as a struct
struct gkyl_dg_updater_fluid_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid.
  const struct gkyl_basis *cbasis; // Configuration-space basis functions.
  const struct gkyl_range *conf_range; // Configuration-space range.
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object: selects the fluid equation.
  // Wave geometry of the faces, on the range of the arrays, and position map (both REQUIRED for SR
  // Euler, ultra-relativistic SR Euler, Newtonian and SR MHD and ten-moment; the records of the
  // other Euler equations hold the geometry of the grid).
  const struct gkyl_wave_geom *geom;
  const struct gkyl_vlasov_position_map *pos_map;
  // Auxiliary arrays: struct gkyl_dg_advection_auxfields, gkyl_dg_euler_auxfields,
  // gkyl_dg_sr_euler_auxfields, gkyl_dg_sr_ultra_rel_euler_auxfields, gkyl_dg_gr_euler_auxfields,
  // gkyl_dg_sr_mhd_auxfields, gkyl_dg_gr_mhd_auxfields or gkyl_dg_canonical_pb_fluid_auxfields, by
  // the equation (the updater sets their conf_flux_surf); none for Newtonian MHD and ten-moment.
  void *aux_inp;
  // Numerical fluxes on the lower faces of each cell (REQUIRED; gkyl_dg_conf_flux_surf_num_comp
  // components on the extended range): the updater fills it in every advance, before the surface
  // terms read it.
  struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge (the Euler, isothermal Euler and general relativistic
  // Euler and MHD equations; none for the others): [d] the lower edge of direction d, [d + cdim]
  // the upper one. Set only on the ranks whose range holds that edge of the global domain.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  // Mask of the live cells (true: live, false: excised), or 0: every cell is live. An excised
  // cell is not updated, and a face between a live cell and an excised one takes the flux of
  // the flux boundary condition excision_bc of the surface of the excised cells (the general
  // relativistic Euler and MHD equations; see gkyl_dg_gr_euler_inp and gkyl_dg_gr_mhd_inp).
  struct gkyl_dg_array_mask *mask;
  enum gkyl_dg_fluid_flux_bc excision_bc;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater to update fluid equations using hyper dg.
 * Supports advection, isothermal Euler, Euler, SR Euler, ultra-relativistic SR Euler, GR Euler,
 * ultra-relativistic GR Euler, MHD (gkyl_dg_mhd.h), SR MHD (gkyl_dg_sr_mhd.h), GR MHD (gkyl_dg_gr_mhd.h),
 * ten-moment (gkyl_dg_ten_moment.h) and canonical Poisson-bracket fluids.
 * Every advance first computes the numerical flux and the CFL rate of each face once
 * (gkyl_dg_conf_flux_surf with the face-flux terms of the equation object: the interface flux of
 * the equation, or the flux of a flux boundary condition such as the absorbing wall), then the
 * volume terms and the surface terms, which read the stored fluxes of the two faces of each cell.
 * The CFL rate of a cell is that of its faces.
 *
 * @param inp Input parameters defined in gkyl_dg_updater_fluid_inp struct.
 * @return New fluid updater object
 */
gkyl_dg_updater_fluid *gkyl_dg_updater_fluid_inew(const struct gkyl_dg_updater_fluid_inp *inp);

/**
 * Acquire fluid equation object
 *
 * @param fluid fluid updater object
 * 
 * @return fluid equation object
 */
struct gkyl_dg_eqn *gkyl_dg_updater_fluid_acquire_eqn(const gkyl_dg_updater_fluid *fluid);

/**
 * Compute RHS of DG update. The update_rng MUST be a sub-range of the
 * range on which the array is defined. That is, it must be either the
 * same range as the array range, or one created using the
 * gkyl_sub_range_init method.
 *
 * @param fluid fluid updater object
 * @param update_rng Range on which to compute.
 * @param fIn Input to updater, with its ghost cells set
 * @param cflrate CFL scalar rate (frequency) array (units of 1/[T])
 * @param rhs RHS output
 */
void gkyl_dg_updater_fluid_advance(
  gkyl_dg_updater_fluid *fluid, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
);

/**
 * Return total time spent in drag and diffusion terms
 *
 * @param fluid Updater object
 * @return timers
 */
struct gkyl_dg_updater_fluid_tm gkyl_dg_updater_fluid_get_tm(const gkyl_dg_updater_fluid *fluid);

/**
 * Delete updater.
 *
 * @param fluid Updater to delete.
 */
void gkyl_dg_updater_fluid_release(gkyl_dg_updater_fluid *fluid);
