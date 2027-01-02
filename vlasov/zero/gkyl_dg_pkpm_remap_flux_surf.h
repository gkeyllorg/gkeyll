#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_velocity_map.h>

// Object type
typedef struct gkyl_dg_pkpm_remap_flux_surf gkyl_dg_pkpm_remap_flux_surf;

// Input packaged as a struct
struct gkyl_dg_pkpm_remap_flux_surf_inp {
  const struct gkyl_rect_grid *phase_grid; // Phase-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis
    *phase_basis; // Phase-space basis functions (p=1 hybrid, one velocity dimension).
  // Node geometry of the configuration-space grid, with 2 nodes per direction in the
  // volume and num_face_nodes per direction of a face (the terms of the map on the faces).
  const struct gkyl_dg_node_geom *node_geom;
  const struct gkyl_range *vel_range; // Velocity-space range of the velocity map.
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity map of the normalized velocity (the identity map on a uniform grid).
  int num_face_nodes; // Gauss-Legendre nodes per transverse direction of a face (>= 3).
  // Flux boundary condition of each edge of the range the updater is advanced on: [d] the lower
  // edge of direction d, [d + cdim] the upper one. GKYL_DG_FLUID_FLUX_BC_NONE (the face flux with
  // the ghost cell), GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_ABSORB or
  // GKYL_DG_FLUID_FLUX_BC_REFLECT (a wall; the cell edges of the velocity grid are then mirrored
  // about zero).
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new updater computing the configuration-space face fluxes of PKPM: the kinetic flux of
 * the eight blocks [F, G, M0_perp, N_perp], the fluid flux [F_rho, F_x, F_y, F_z, F_E] and the
 * time-step rates of both, in one pass.
 *
 * The distributions are normalized by the fluid state of their own cell (density rho, flow u,
 * thermal speed xi, and the field direction b), with the velocity coordinate w measured from u in
 * units of xi. Two cells that share a face therefore hold their distributions in different
 * frames, and the same label w is a different physical velocity on the two sides.
 *
 * At every transverse Gauss node of a face, rho, u, xi and b are averaged across the face and the
 * two sides' blocks are mapped exactly to that face frame, on the supermesh of both sides' mapped
 * velocity grids and of the kinks of the HLL weights. The HLL flux is formed there; it is mapped
 * back and projected exactly onto each side's velocity cells, so the two sides of a face carry
 * different kinetic fluxes. The fluid flux is the face-frame moment of the same flux over the
 * union of the two grids.
 *
 * The result is the blend (1 - blend) remap + blend label-paired flux, where the label-paired
 * flux pairs the two sides at equal label w. blend is the largest share of the flux outside the
 * receiving side's velocity grid, over the momentum and energy shares and over both sides.
 *
 * Each cell owns its lower face in each direction, and the upper ghost cell owns the upper
 * boundary face: the fluxes, the blend and the rates of a face are stored on its owner.
 *
 * The blocks carry the Jacobian of the grid. At a node of a face the blocks of each side are their
 * trace times the reciprocal of the projection of the Jacobian of that side's cell, traced to the
 * node (rjac of struct gkyl_dg_map_face), and the fluxes of the node carry the area element of
 * the face. The rate of a face is the largest over its nodes of the speed times the area element
 * and the larger of the two reciprocals.
 *
 * A face of an edge with a flux boundary condition takes its exterior side from the boundary cell
 * and does not read the ghost cell: its field direction on the exterior side is the one the
 * field gives on the face (bvar_edge), evaluated at the nodes of the face. At a copy
 * edge the exterior side is the plasma of the boundary cell on its opposite face, at the same
 * transverse nodes (its blocks and fluid state there over its Jacobian there). At an absorbing
 * edge the exterior side has no distributions, and its fluid state, flow, thermal speed and theta
 * are the traces of the boundary cell on the edge. The rate of such a face takes the reciprocal of
 * the Jacobian of the boundary cell on the edge alone.
 *
 * At a reflecting edge the exterior side is the image of the boundary cell in the wall. Its frame
 * is that of the boundary cell on the edge with the component of the flow along the normal of each
 * node reversed and the field direction the field gives (bvar_edge), so the face frame is at rest
 * along the normal. Its blocks are the image of those of the boundary cell in the face frame: F
 * and G kept and the vector blocks reflected, within the plane across the field direction of the
 * face frame, along the normal; at the label w where the field is mirrored by the wall (the
 * components of the field direction along the normal have opposite signs on the two sides), and at
 * -w where the field goes through it. The flux of the face is then the flux of the boundary cell
 * through the face with nothing beyond it, returned at the image: no mass crosses the wall at any
 * node.
 *
 * @param inp Input parameters defined in gkyl_dg_pkpm_remap_flux_surf_inp struct.
 * @return Pointer to the updater.
 */
struct gkyl_dg_pkpm_remap_flux_surf *gkyl_dg_pkpm_remap_flux_surf_inew(
  const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp
);

/**
 * Create the updater on NV-GPU. See the inew method for documentation.
 *
 * @param inp Input parameters defined in gkyl_dg_pkpm_remap_flux_surf_inp struct.
 * @return Pointer to the updater.
 */
struct gkyl_dg_pkpm_remap_flux_surf *gkyl_dg_pkpm_remap_flux_surf_cu_dev_inew(
  const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp
);

/**
 * Compute the face fluxes and time-step rates. A face with a nonpositive trace of rho or xi at
 * any node, where the frame map does not exist, has blend = 1.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range of the interior cells.
 * @param conf_range_ext Extended configuration-space range (indexes the configuration arrays).
 * @param phase_range Phase-space range of the interior cells.
 * @param phase_range_ext Extended phase-space range (indexes the phase-space arrays).
 * @param bvar Input magnetic field unit vector [bx, by, bz].
 * @param bvar_edge Input field direction on the exterior side of the faces of the edges with a flux
 *   boundary condition: in the ghost cell beyond the face, its expansion over the face,
 *   [component][surface mode] (gkyl_dg_calc_pkpm_bvar_edge). Not read without such edges.
 * @param fluid Input physical fluid state [rho, rho ux, rho uy, rho uz, E] (first component used).
 * @param u Input flow velocity [ux, uy, uz].
 * @param xi Input thermal speed [xi, xi^2, p] (first component used).
 * @param theta Input T_perp/T.
 * @param fin Input Jacobian-weighted normalized distributions [F, G, M0_perp, N_perp].
 * @param conf_flux_surf Output kinetic fluxes, [dir][side][block][surface mode] on the owning
 *   cell of the face: side 0 is the flux the lower cell receives through its upper face, side 1
 *   the flux the upper cell receives through its lower face.
 * @param fluid_flux_surf Output fluid fluxes, [dir][component][surface mode].
 * @param rate_surf_f Output kinetic rate of the lower face per direction, [dir], on the owning
 *   phase cell: the largest speed bound over the face nodes and the velocity nodes of the cell,
 *   over the width of the narrower of the two configuration cells the face separates.
 * @param rate_surf_fluid Output fluid rate of the lower face per direction, [dir].
 * @param cflrate_f Kinetic rate, incremented in every cell, in each direction, by the larger of
 *   the rates of its two faces.
 * @param cflrate_fluid Fluid rate, incremented in the same way as cflrate_f.
 * @param blend Output weight of the label-paired flux of the lower face per direction, [dir].
 */
void gkyl_dg_pkpm_remap_flux_surf_advance(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid, const struct gkyl_array *u,
  const struct gkyl_array *xi, const struct gkyl_array *theta, const struct gkyl_array *fin,
  struct gkyl_array *conf_flux_surf, struct gkyl_array *fluid_flux_surf,
  struct gkyl_array *rate_surf_f, struct gkyl_array *rate_surf_fluid, struct gkyl_array *cflrate_f,
  struct gkyl_array *cflrate_fluid, struct gkyl_array *blend
);

/**
 * Compute the face fluxes and time-step rates on NV-GPU. See
 * gkyl_dg_pkpm_remap_flux_surf_advance for the documentation of the arguments.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range of the interior cells.
 * @param conf_range_ext Extended configuration-space range.
 * @param phase_range Phase-space range of the interior cells.
 * @param phase_range_ext Extended phase-space range.
 * @param bvar Input magnetic field unit vector.
 * @param bvar_edge Input field direction on the exterior side of the edge faces.
 * @param fluid Input physical fluid state.
 * @param u Input flow velocity.
 * @param xi Input thermal speed.
 * @param theta Input T_perp/T.
 * @param fin Input Jacobian-weighted normalized distributions.
 * @param conf_flux_surf Output kinetic fluxes.
 * @param fluid_flux_surf Output fluid fluxes.
 * @param rate_surf_f Output kinetic rate of the lower face per direction.
 * @param rate_surf_fluid Output fluid rate of the lower face per direction.
 * @param cflrate_f Kinetic rate, incremented in every cell.
 * @param cflrate_fluid Fluid rate, incremented in every cell.
 * @param blend Output weight of the label-paired flux of the lower face per direction.
 */
void gkyl_dg_pkpm_remap_flux_surf_advance_cu(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid, const struct gkyl_array *u,
  const struct gkyl_array *xi, const struct gkyl_array *theta, const struct gkyl_array *fin,
  struct gkyl_array *conf_flux_surf, struct gkyl_array *fluid_flux_surf,
  struct gkyl_array *rate_surf_f, struct gkyl_array *rate_surf_fluid, struct gkyl_array *cflrate_f,
  struct gkyl_array *cflrate_fluid, struct gkyl_array *blend
);

/**
 * Number of surface modes per block, direction and side of the kinetic flux (the array needs
 * 2 * 8 * cdim times this many components per cell).
 *
 * @param up Updater.
 * @return Surface modal basis size.
 */
int gkyl_dg_pkpm_remap_flux_surf_num_surf_basis(const struct gkyl_dg_pkpm_remap_flux_surf *up);

/**
 * Number of surface modes per component and direction of the fluid flux (the array needs
 * 5 * cdim times this many components per cell).
 *
 * @param up Updater.
 * @return Surface modal basis size.
 */
int gkyl_dg_pkpm_remap_flux_surf_num_surf_basis_fluid(const struct gkyl_dg_pkpm_remap_flux_surf *up
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_pkpm_remap_flux_surf_release(struct gkyl_dg_pkpm_remap_flux_surf *up);
