#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_eqn.h>

// Auxiliary arrays of the general relativistic Euler equations as passed through the fluid
// updater (aux_inp of gkyl_dg_updater_fluid_inp).
struct gkyl_dg_gr_euler_auxfields {
  const struct gkyl_array *prim; // Node primitive variables (see gkyl_dg_gr_euler_inp).
  // Records of the geometry (see gkyl_dg_gr_euler_inp).
  const struct gkyl_dg_metric_records *records;
};

// Input packaged as a struct
struct gkyl_dg_gr_euler_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Configuration-space range for indexing the arrays below.
  const struct gkyl_range *conf_range;
  // Wave equation object: gkyl_wv_gr_euler or gkyl_wv_gr_ultra_rel_euler, which selects the
  // system.
  const struct gkyl_wv_eqn *wv_eqn;
  // Configuration-space position map (required). Each cell has its physical size J_d dx_d
  // (constant J_d per cell), and the geometry is that of the physical positions of its nodes. The
  // identity on a grid mapped by mapc2p.
  const struct gkyl_vlasov_position_map *pos_map;
  // Records of the geometry from the metric of the spacetime (gkyl_dg_metric_records with
  // metric_func and with_fluid_terms; required): the metric, its gradient and an orthonormal frame
  // at the 2^cdim interior Gauss-Legendre nodes of each cell (node_geom), the frames of the faces
  // at the surface Gauss-Legendre nodes of the lower faces of each cell, a record per node of
  // every cell (face), and the pressure factor (press_fac). On the grid without a map, with the
  // Jacobian of pos_map: the factors of the traces (face_dens). On a grid mapped by mapc2p (the
  // records of a gkyl_dg_geom with 2 nodes per direction): the terms of the map, which carry
  // sqrt(gamma) (face_map and vol_map).
  const struct gkyl_dg_metric_records *records;
  // Primitive variables at the same nodes, in the node order of gkyl_dg_conf_nodal and in blocks
  // [v^x, v^y, v^z, J p, cs^2, 1/W^2], as computed by gkyl_dg_calc_gr_fluid_vars_advance from the
  // node values of the state (required); J is the factor of the state, sqrt(gamma) on the grid
  // without a map, the Jacobian of the map times sqrt(gamma) on a mapped grid.
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (required).
  const struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one, set only on the ranks whose range holds that edge of the global domain. An axis of the
  // chart (GKYL_DG_FLUID_FLUX_BC_AXIS): the faces have no area, take no flux, and no state is
  // formed on them. On a grid mapped by mapc2p, a copy (GKYL_DG_FLUID_FLUX_BC_COPY) or reflecting
  // (GKYL_DG_FLUID_FLUX_BC_REFLECT) edge: the Riemann flux between the trace of the boundary cell
  // and the exterior state (see gkyl_dg_gr_euler_inew).
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // Must be false: the object is host only.
};

/**
 * Create a new equation object of the general relativistic Euler equations on a fixed spacetime
 * at polynomial order 1, for the state sqrt(gamma) [D, S_x, S_y, S_z, tau] of a gas with a
 * rest-mass density (gkyl_wv_gr_euler.h) or the state sqrt(gamma) [E, S_x, S_y, S_z] of an
 * ultra-relativistic gas (gkyl_wv_gr_ultra_rel_euler.h), with the momentum index down in the
 * coordinate basis; on a grid mapped by mapc2p the state is J times them, J the Jacobian of the
 * map. The volume term is the Gauss-Legendre quadrature at the interior nodes of the
 * flux in the coordinates of the spacetime, lapse f - shift q, and of the geometric source of a
 * metric that does not depend on time, with the primitive variables recovered there; the surface
 * term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf fills with
 * the face-flux term of the object: the Riemann solver of the wave equation object at each
 * surface node, in the orthonormal frame of the face and in the coordinates of the spacetime,
 * with the CFL rate (2p+1) s max(1/J_l, 1/J_r)/dx of the face (J the position-map Jacobian of its
 * two cells, s the largest coordinate speed of the solver over the nodes). The state of a side of
 * a face is the trace of the state of its cell over the trace of the expansion of sqrt(gamma) of
 * that cell, and the flux carries sqrt(gamma) of the node (face_dens of the records); the pressure
 * terms of the momentum source are those of the weak derivative of alpha sqrt(gamma) taken with
 * the nodes of the fluxes (press_fac of the records). A uniform pressure at rest then gives no
 * rate of change of the momentum, to round-off. A face on an axis of the chart has no flux and no
 * CFL rate. There is no boundary surface term.
 *
 * On a grid mapped by mapc2p the volume term and the fluxes are evaluated at the nodes of the
 * records, whose terms of the map carry sqrt(gamma): at a volume node the flux along direction a
 * of the grid is rjac J e^a_i (lapse f^i - shift^i q) of the node value q of the state, rjac the
 * reciprocal of the projection of J sqrt(gamma) there; at a node of a face each cell divides its
 * trace by its own trace of that projection, and the Riemann solver works in the frame of the
 * node, whose lenr and shift carry the area element and sqrt(gamma). The pressure terms of the
 * momentum source are those of the weak divergence of alpha J sqrt(gamma) e^a_i (press_fac of the
 * records). The CFL rate of a face is the largest over its nodes of (2p+1) s max(rjac_l, rjac_r)
 * / dx, s the largest |lenr lambda - shift| of the solver there. The flux of a copy or reflecting
 * edge is that of the Riemann solver between the trace of the boundary cell and the exterior state.
 * On a copy edge the exterior state is the state of the boundary cell at the same nodes of its face
 * opposite to the edge (the trace there over the trace there of that projection), with the momentum
 * components as they are, in the basis of the chart; on a reflecting edge it is the trace of the
 * boundary cell on the edge with its normal momentum in the frame of the node reversed.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_euler_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_gr_euler_inew(const struct gkyl_dg_gr_euler_inp *inp);
