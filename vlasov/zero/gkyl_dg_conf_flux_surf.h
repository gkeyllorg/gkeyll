#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// Object type
typedef struct gkyl_dg_conf_flux_surf gkyl_dg_conf_flux_surf;

// Input of the updater.
struct gkyl_dg_conf_flux_surf_inp {
  const struct gkyl_rect_grid *conf_grid; // Configuration-space grid.
  const struct gkyl_dg_eqn *equation; // Equation object, with its face-flux terms set.
  // Mask of the live cells (true: live, false: excised), defined on the cells of the ranges the
  // updater is advanced on and on the ghost cells next to them. 0: every cell is live.
  struct gkyl_dg_array_mask *mask;
  bool use_gpu; // Whether the updater runs on the GPU.
};

/**
 * Create a new updater to compute the numerical fluxes of an equation on the faces of the
 * configuration-space grid. Every face is visited once: its flux is stored on the cell whose
 * lower face it is (the flux of the upper face of the last cell of a direction is stored in the
 * ghost cell beyond it), and the surface term of the equation object reads the stored fluxes of
 * the two faces of a cell (gkyl_hyper_dg).
 *
 * The flux of a face is that of the equation object: face_flux_term for an interface between two
 * cells, and boundary_face_flux_term of the edge for a face on an edge of the range with a flux
 * boundary condition (an edge without one takes the interface flux with the ghost cell). Each
 * returns the CFL rate of its face, stored like its flux; each cell takes, in each direction, the
 * larger of the rates of its two faces, and the rates of the directions add.
 *
 * With a mask, a face between a live cell and an excised one takes excision_face_flux_term of the
 * equation object, with the live cell as the boundary cell (without that term: the interface
 * flux with the state of the excised cell); a face between two excised cells, and
 * a face of an excised cell on an edge with a flux boundary condition, take no flux and no rate;
 * an excised cell takes no CFL rate.
 *
 * @param inp Input parameters.
 * @return Pointer to the surface flux updater.
 */
struct gkyl_dg_conf_flux_surf *gkyl_dg_conf_flux_surf_inew(
  const struct gkyl_dg_conf_flux_surf_inp *inp
);

/**
 * Create a new updater without a mask (every cell is live). See the inew() method for
 * documentation.
 *
 * @param conf_grid Configuration-space grid.
 * @param equation Equation object, with its face-flux terms set.
 * @param use_gpu bool to determine if on GPU.
 * @return Pointer to the surface flux updater.
 */
struct gkyl_dg_conf_flux_surf *gkyl_dg_conf_flux_surf_new(
  const struct gkyl_rect_grid *conf_grid, const struct gkyl_dg_eqn *equation, bool use_gpu
);

/**
 * Create a new updater to compute the numerical fluxes of an equation on NV-GPU. See the inew()
 * method for documentation.
 *
 * @param inp Input parameters, with the mask set (a mask of no type for no excised cells).
 * @return Pointer to the surface flux updater.
 */
struct gkyl_dg_conf_flux_surf *gkyl_dg_conf_flux_surf_cu_dev_inew(
  const struct gkyl_dg_conf_flux_surf_inp *inp
);

/**
 * Number of functions of the surface basis of a configuration-space basis (1 in 1x: the faces
 * are points).
 *
 * @param conf_basis Configuration-space basis functions.
 * @return Number of surface basis functions.
 */
int gkyl_dg_conf_flux_surf_num_surf_basis(const struct gkyl_basis *conf_basis);

/**
 * Number of components per cell of the flux array of a system of equations whose fluxes are
 * surface expansions: cdim directions times the equations times the surface basis functions.
 *
 * @param conf_basis Configuration-space basis functions.
 * @param num_equations Number of equations of the system.
 * @return Number of components.
 */
int gkyl_dg_conf_flux_surf_num_comp(const struct gkyl_basis *conf_basis, int num_equations);

/**
 * Compute the numerical fluxes and the CFL rates of every face of the cells of a range, and add
 * the CFL rate of each cell.
 *
 * @param up Surface flux updater.
 * @param conf_range Configuration-space range to update: a sub-range of the extended range the
 *   arrays are defined on (those of the equation object included), with one layer of ghost cells
 *   beyond it in every direction.
 * @param q Input state, with its ghost cells set.
 * @param rate_surf Output CFL rates of the faces: for each direction, on the lower face of the
 *   cell (cdim components; the rates of the upper faces of the last cells of a direction are in
 *   the ghost cells beyond them).
 * @param cflrate CFL rate of the cells of conf_range, incremented.
 * @param conf_flux_surf Output fluxes: for each direction, on the lower face of the cell (cdim
 *   times num_face_flux of the equation object components).
 */
void gkyl_dg_conf_flux_surf_advance(
  struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
);

/**
 * Host-side wrapper for computing the numerical fluxes and the CFL rates on device.
 *
 * @param up Surface flux updater.
 * @param conf_range Configuration-space range to update.
 * @param q Input state.
 * @param rate_surf Output CFL rates of the faces.
 * @param cflrate CFL rate of the cells, incremented.
 * @param conf_flux_surf Output fluxes.
 */
void gkyl_dg_conf_flux_surf_advance_cu(
  struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_conf_flux_surf_release(struct gkyl_dg_conf_flux_surf *up);
