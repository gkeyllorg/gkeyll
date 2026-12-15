#pragma once

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Flux boundary conditions of a face on an edge of the domain.
enum gkyl_dg_fluid_flux_bc {
  GKYL_DG_FLUID_FLUX_BC_NONE = 0, // Interface flux with the ghost cell (ghost-cell BCs).
  // Absorbing wall (Euler and isothermal Euler): the flux of the particles of the local Maxwellian
  // of the boundary cell that move toward the wall.
  GKYL_DG_FLUID_FLUX_BC_ABSORB,
  // Copy (Euler and isothermal Euler on a grid mapped by mapc2p): the flux of the Riemann solver
  // between the trace of the boundary cell on the edge and its trace on its opposite face, at the
  // same surface nodes. On a uniform grid this is the flux with the expansion of the boundary cell
  // copied into the ghost cell.
  GKYL_DG_FLUID_FLUX_BC_COPY,
  // Reflecting wall (Euler and isothermal Euler on a grid mapped by mapc2p): the flux of the
  // Riemann solver between the trace of the boundary cell and its reflection, the trace with the
  // momentum along the normal of the face reversed.
  GKYL_DG_FLUID_FLUX_BC_REFLECT,
  // Axis of the chart of the records (Euler and isothermal Euler on a grid mapped by mapc2p, in
  // records with map_with_sqrt_det): an edge whose faces have no area. Its flux and its CFL rate
  // are zero, and no state is formed there.
  GKYL_DG_FLUID_FLUX_BC_AXIS
};

// Auxiliary arrays of the Euler equations as passed through the fluid updater (aux_inp of
// gkyl_dg_updater_fluid_inp): the flow velocity and the pressure, or on a grid mapped by mapc2p
// the records of its geometry (see gkyl_dg_euler_inp).
struct gkyl_dg_euler_auxfields {
  const struct gkyl_array *u;
  const struct gkyl_array *p;
  const struct gkyl_dg_metric_records *records;
};

// Input packaged as a struct
struct gkyl_dg_euler_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions.
  const struct gkyl_range
    *conf_range; // Configuration-space range for indexing u, p and the position-map Jacobian.
  // Wave equation object (Euler or isothermal Euler): the system, its adiabatic index or thermal
  // speed, and the Riemann solver of its interfaces.
  const struct gkyl_wv_eqn *wv_eqn;
  // Wave geometry of the faces, on the range of the arrays (REQUIRED without records).
  const struct gkyl_wave_geom *geom;
  // Configuration-space position map (REQUIRED). On a non-identity map the state is the physical
  // one and each cell has its physical size J_d dx_d (the C^0 linear map has a constant J_d per
  // cell), so the update is the rate of the physical state.
  const struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *u; // Flow velocity [ux, uy, uz] (REQUIRED without records).
  const struct gkyl_array *p; // Pressure (REQUIRED without records).
  // Records of the geometry of a grid mapped by mapc2p, of a gkyl_dg_geom with poly_order + 1
  // nodes per direction on the range of the arrays, or 0 on a grid without that map. With records
  // the state is J times the physical state, J the Jacobian of the map, with the momentum in the
  // basis of the chart of the records; the position map is the identity, and geom, u and p are
  // not read. With records made with map_with_sqrt_det, J is the Jacobian of the map times
  // sqrt(gamma) of the chart, and the volume term adds the momentum source of the chart, from the
  // gradient of the metric and the pressure factor of the records.
  const struct gkyl_dg_metric_records *records;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (REQUIRED).
  const struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one. Set only on the ranks whose range holds that edge of the global domain.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new Euler equation object: Euler, [rho, rho ux, rho uy, rho uz, energy], or isothermal
 * Euler, [rho, rho ux, rho uy, rho uz], by the type of the wave equation object. Its surface
 * term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf fills with
 * the face-flux terms of the object, so it has no boundary surface term.
 *
 * The flux of an interface is that of the Riemann solver of the wave equation object at the
 * surface Gauss-Legendre points, and the flux of a face of an absorbing wall is that of the
 * particles of the local Maxwellian of the boundary cell that move toward the wall. The CFL rate
 * of a face is (2p+1) s max(1/J_l, 1/J_r)/dx, with J the position-map Jacobian of its two cells
 * and s the largest speed through the face over its surface Gauss-Legendre points: that of the
 * Riemann solver, or the largest characteristic speed of the boundary state along the normal
 * (absorbing wall).
 *
 * On a grid mapped by mapc2p (records) the volume term and the fluxes are evaluated at the nodes
 * of the records. At a volume node the state is that of the expansion times the reciprocal of the
 * projection of J at the node; at a node of a face each cell divides its trace by its own trace of
 * the projection of J, the two states are taken to the frame of the node, and the flux of the
 * Riemann solver returns to the basis of the chart. The flux of a copy or reflecting edge is that
 * of the Riemann solver between the trace of the boundary cell and the exterior state. On a copy
 * edge the exterior state is the physical state of the boundary cell at the same nodes of its
 * face opposite to the edge (the trace there over the trace there of the projection of J), with
 * the momentum components as they are, in the basis of the chart; on a reflecting edge it is the
 * trace of the boundary cell on the edge with its normal momentum reversed. The CFL rate of a
 * face is the largest over its nodes of (2p+1) s A max(1/J_l, 1/J_r)/dx, with A the area
 * element of the face and J_l, J_r the traces of the projections of J of its two cells.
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
 * boundary cell (with its physical area on a position map): the flux stored on the wall face,
 * which the surface term of the equation object reads. Component k of a cell is the integral of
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
