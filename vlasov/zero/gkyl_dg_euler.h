#pragma once

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

// Flux boundary conditions of a face on an edge of the domain.
enum gkyl_dg_fluid_flux_bc {
  GKYL_DG_FLUID_FLUX_BC_NONE = 0, // Interface flux with the ghost cell (ghost-cell BCs).
  // Absorbing wall (Euler and isothermal Euler): the flux of the particles of the local Maxwellian
  // of the boundary cell that move toward the wall.
  GKYL_DG_FLUID_FLUX_BC_ABSORB,
  // Copy: the flux of the Riemann solver between the trace of the boundary cell on the edge and its
  // trace on its opposite face, at the same surface nodes. On a uniform grid this is the flux with
  // the expansion of the boundary cell copied into the ghost cell. Where the momentum has its index
  // down in the basis of a chart or a spacetime, the trace on the opposite face keeps the
  // components of the momentum in the orthonormal frame of the coordinates.
  GKYL_DG_FLUID_FLUX_BC_COPY,
  // Reflecting wall: the flux of the Riemann solver between the trace of the boundary cell and its
  // reflection, the trace with the momentum along the normal of the face reversed (in a spacetime,
  // in the rest frame of the wall).
  GKYL_DG_FLUID_FLUX_BC_REFLECT,
  // Axis of the chart of the node geometry (in node geometry whose terms of the map carry sqrt(gamma)): an edge
  // whose faces have no area. Its flux and its CFL rate are zero, and no state is formed there.
  GKYL_DG_FLUID_FLUX_BC_AXIS
};

// Auxiliary arrays of the Euler equations as passed through the fluid updater (aux_inp of
// gkyl_dg_updater_fluid_inp).
struct gkyl_dg_euler_auxfields {
  const struct gkyl_dg_node_geom *node_geom; // Node geometry (see gkyl_dg_euler_inp).
};

// Input packaged as a struct
struct gkyl_dg_euler_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Configuration-space range for indexing the stored fluxes and the node geometry.
  const struct gkyl_range *conf_range;
  // Wave equation object (Euler or isothermal Euler): the system, its adiabatic index or thermal
  // speed, and the Riemann solver of its interfaces.
  const struct gkyl_wv_eqn *wv_eqn;
  // Node geometry of the grid (gkyl_dg_node_geom with poly_order + 1 nodes per
  // direction on the range of the arrays; REQUIRED): the metric and the terms of the map at the
  // volume nodes, the frames and the terms of the map at the surface nodes of the faces. The map is
  // that of mapc2p, a position map or the identity. With node geometry made with map_with_sqrt_det (a
  // chart of flat space whose metric varies) the volume term adds the momentum source of the
  // chart, from the gradient of the metric and the pressure factor of the node geometry.
  const struct gkyl_dg_node_geom *node_geom;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (REQUIRED).
  const struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one. Set only on the ranks whose range holds that edge of the global domain.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new Euler equation object: Euler, J [rho, S_x, S_y, S_z, E], or isothermal Euler,
 * J [rho, S_x, S_y, S_z], by the type of the wave equation object, with J the Jacobian of the map
 * of the grid (times sqrt(gamma) in a chart whose metric varies) and S the momentum in the basis
 * of the chart of the node geometry (the Cartesian components rho u in the Cartesian chart). Its surface
 * term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf fills with
 * the face-flux terms of the object, so it has no boundary surface term.
 *
 * The volume term and the fluxes are evaluated at the nodes of the node geometry. At a volume node the
 * state is that of the expansion times the reciprocal of the projection of J at the node; at a
 * node of a face each cell divides its trace by its own trace of the projection of J, the two
 * states are taken to the frame of the node, and the flux of the Riemann solver of the wave
 * equation object returns to the basis of the chart.
 *
 * On an edge of the domain with a flux boundary condition the flux is computed from the boundary
 * cell alone. On a copy edge it is that of the Riemann solver between the trace of the boundary
 * cell and the physical state of the boundary cell at the same nodes of its face opposite to the
 * edge (the trace there over the trace there of the projection of J), with the momentum components
 * as they are, in the basis of the chart; on a reflecting edge that between the trace of the
 * boundary cell and the trace with its normal momentum reversed; on an absorbing edge that of the
 * particles of the local Maxwellian of the boundary cell that move toward the wall.
 *
 * The CFL rate of a face is the largest over its nodes of (2p+1) s A max(1/J_l, 1/J_r)/dx, with A
 * the area element of the face, J_l and J_r the traces of the projections of J of its two cells,
 * and s the largest speed through the face: that of the Riemann solver, or the largest
 * characteristic speed of the boundary state along the normal (absorbing wall).
 *
 * @param inp Input parameters defined in gkyl_dg_euler_inp struct.
 * @return Pointer to euler equation object
 */
struct gkyl_dg_eqn *gkyl_dg_euler_inew(const struct gkyl_dg_euler_inp *inp);

/**
 * Create new Euler equation object on NV-GPU: see inew() method above for documentation.
 */
struct gkyl_dg_eqn *gkyl_dg_euler_cu_dev_inew(const struct gkyl_dg_euler_inp *inp);

/**
 * The flux through the absorbing wall at one edge, integrated over the wall face of each
 * boundary cell (with the area of the face on a map): the flux stored on the wall face, which
 * the surface term of the equation object reads. Component k of a cell is the integral of
 * the flux of component k of the state along the coordinate direction (negative when it leaves
 * through a lower wall, positive through an upper wall).
 *
 * @param eqn Euler equation object.
 * @param grid Configuration-space grid.
 * @param dir Direction of the wall.
 * @param edge -1 for the lower wall, +1 for the upper wall.
 * @param skin_range Range of the boundary cells of the edge.
 * @param flux_int Output: integrated wall flux of each boundary cell (num_equations components).
 */
void gkyl_dg_euler_wall_flux(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid, int dir, int edge,
  const struct gkyl_range *skin_range, struct gkyl_array *flux_int
);

/**
 * Device version of gkyl_dg_euler_wall_flux.
 */
void gkyl_dg_euler_wall_flux_cu(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid, int dir, int edge,
  const struct gkyl_range *skin_range, struct gkyl_array *flux_int
);
