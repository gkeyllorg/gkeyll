#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_fluid_conf_flux_surf gkyl_dg_fluid_conf_flux_surf;

// Flux boundary conditions of a face on an edge of the domain.
enum gkyl_dg_fluid_flux_bc {
  GKYL_DG_FLUID_FLUX_BC_NONE = 0, // Interface flux with the ghost cell (ghost-cell BCs).
  // Absorbing wall (Euler and isothermal Euler): the flux of the particles of the local Maxwellian
  // of the boundary cell that move toward the wall.
  GKYL_DG_FLUID_FLUX_BC_ABSORB
};

// Input packaged as a struct
struct gkyl_dg_fluid_conf_flux_surf_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions.
  // Configuration-space range for indexing the arrays below (a sub-range of their extended range).
  const struct gkyl_range *conf_range;
  // Wave equation object: selects the fluid equation (advection, Euler, isothermal Euler, SR
  // Euler, GR Euler, canonical Poisson-bracket fluid) and is the Riemann solver of the Euler
  // systems.
  const struct gkyl_wv_eqn *wv_eqn;
  // Wave geometry of the faces (the Euler systems in flat space).
  const struct gkyl_wave_geom *geom;
  // Records of the geometry whose face frames, at the surface Gauss-Legendre nodes of the lower
  // faces of each cell, a record per node of every cell, the Riemann solvers of the GR Euler
  // systems take (gkyl_dg_metric_records with metric_func on the grid without a map).
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *u_i; // Advection velocity (advection).
  // Surface expansion of the characteristics on the lower faces of each cell, its sign at the
  // surface quadrature points and whether that sign is constant (canonical Poisson-bracket fluid).
  const struct gkyl_array *alpha_surf;
  const struct gkyl_array *sgn_alpha_surf;
  const struct gkyl_array *const_sgn_alpha;
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one. Set only on the ranks whose range holds that edge of the global domain.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new updater to compute the numerical fluxes of a DG fluid on the faces of the
 * configuration-space grid, with the layout of gkyl_dg_vlasov_conf_flux_surf: every face is
 * visited once, its flux is stored as an expansion on the surface basis on the lower face of each
 * cell (the flux of the upper face of the last cell of a direction is stored in the ghost cell
 * beyond it), and the surface term of the equation object reads the stored fluxes of the two
 * faces of a cell.
 *
 * The flux of an interface is that of the equation: the Riemann solver of the wave equation
 * object at the surface Gauss-Legendre points (Euler, isothermal Euler, SR Euler; GR Euler, in
 * the orthonormal frame of the face at each point and in the coordinates of the spacetime), or
 * the upwind
 * flux of the continuous characteristics (advection: the advection velocity; canonical
 * Poisson-bracket fluid: alpha_surf). A face with a flux boundary condition stores the flux of
 * that condition instead: the absorbing wall of the Euler and isothermal Euler fluids, the flux
 * of the particles of the local Maxwellian of the boundary cell that move toward the wall.
 *
 * @param inp Input parameters defined in gkyl_dg_fluid_conf_flux_surf_inp struct.
 * @return Pointer to the surface flux updater.
 */
struct gkyl_dg_fluid_conf_flux_surf *gkyl_dg_fluid_conf_flux_surf_inew(
  const struct gkyl_dg_fluid_conf_flux_surf_inp *inp
);

/**
 * Create a new updater to compute the numerical fluxes of a DG fluid on NV-GPU. See the inew()
 * method for documentation.
 *
 * @param inp Input parameters defined in gkyl_dg_fluid_conf_flux_surf_inp struct.
 * @return Pointer to the surface flux updater.
 */
struct gkyl_dg_fluid_conf_flux_surf *gkyl_dg_fluid_conf_flux_surf_cu_dev_inew(
  const struct gkyl_dg_fluid_conf_flux_surf_inp *inp
);

/**
 * Number of components per cell of the flux array of a fluid: cdim directions times the
 * equations times the surface basis functions.
 *
 * @param conf_basis Configuration-space basis functions.
 * @param num_equations Number of equations of the fluid.
 * @return Number of components.
 */
int gkyl_dg_fluid_conf_flux_surf_num_comp(const struct gkyl_basis *conf_basis, int num_equations);

/**
 * Compute the numerical fluxes on every face of the cells of a range.
 *
 * @param up Surface flux updater.
 * @param conf_range Configuration-space range to update: a sub-range of the extended range the
 *   arrays are defined on, with one layer of ghost cells beyond it in every direction.
 * @param fluid Input fluid state (the physical one on a position map), with its ghost cells set.
 * @param conf_flux_surf Output surface expansions of the fluxes: for each direction, each
 *   equation, on the lower face of the cell (gkyl_dg_fluid_conf_flux_surf_num_comp components).
 */
void gkyl_dg_fluid_conf_flux_surf_advance(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *conf_flux_surf
);

/**
 * Host-side wrapper for computing the numerical fluxes on device.
 *
 * @param up Surface flux updater.
 * @param conf_range Configuration-space range to update.
 * @param fluid Input fluid state.
 * @param conf_flux_surf Output surface expansions of the fluxes.
 */
void gkyl_dg_fluid_conf_flux_surf_advance_cu(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *conf_flux_surf
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_fluid_conf_flux_surf_release(struct gkyl_dg_fluid_conf_flux_surf *up);
