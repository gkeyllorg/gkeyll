#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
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
  // Records of the geometry of the grid in the spacetime (gkyl_dg_metric_records with metric_func,
  // with_fluid_terms and 2 nodes per direction; required): at the 2^cdim interior Gauss-Legendre
  // nodes of each cell the metric, its gradient and an orthonormal frame (node_geom), the terms of
  // the map of the grid, which carry sqrt(gamma) (vol_map), and the pressure factor (press_fac); at
  // the surface Gauss-Legendre nodes of the lower faces of each cell the frames of the face (face)
  // and the terms of the map (face_map). The map is that of mapc2p, a position map or the
  // identity.
  const struct gkyl_dg_metric_records *records;
  // Primitive variables at the interior nodes, in the node order of gkyl_dg_conf_nodal and in
  // blocks [v^x, v^y, v^z, J p, cs^2, 1/W^2], as computed by gkyl_dg_calc_gr_fluid_vars_advance
  // from the node values of the state (required); J is the factor of the state, the Jacobian of the
  // map times sqrt(gamma).
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (required).
  const struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one, set only on the ranks whose range holds that edge of the global domain. An axis of the
  // chart (GKYL_DG_FLUID_FLUX_BC_AXIS): the faces have no area, take no flux, and no state is
  // formed on them. A copy (GKYL_DG_FLUID_FLUX_BC_COPY) or reflecting
  // (GKYL_DG_FLUID_FLUX_BC_REFLECT) edge: the Riemann flux between the trace of the boundary cell
  // and the exterior state (see gkyl_dg_gr_euler_inew).
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  // Flux boundary condition of the surface of the excised cells, the faces between a live cell
  // and an excised one (gkyl_dg_conf_flux_surf with a mask): GKYL_DG_FLUID_FLUX_BC_COPY or
  // GKYL_DG_FLUID_FLUX_BC_REFLECT as on an edge, with the live cell as the boundary cell, or
  // GKYL_DG_FLUID_FLUX_BC_NONE, the interface flux with the state the excised cell holds.
  enum gkyl_dg_fluid_flux_bc excision_bc;
  // Whether the object lives on the device. The arrays above are then device arrays, and the wave
  // equation object must have been created with use_gpu (its equation of state on the device).
  bool use_gpu;
};

/**
 * Create a new equation object of the general relativistic Euler equations on a fixed spacetime
 * at polynomial order 1, for the state J [D, S_x, S_y, S_z, tau] of a gas with a rest-mass density
 * (gkyl_wv_gr_euler.h) or the state J [E, S_x, S_y, S_z] of an ultra-relativistic gas
 * (gkyl_wv_gr_ultra_rel_euler.h), with the momentum index down in the coordinate basis of the
 * spacetime and J the Jacobian of the map of the grid times sqrt(gamma).
 *
 * The volume term is the Gauss-Legendre quadrature at the interior nodes of the flux and of the
 * geometric source of a metric that does not depend on time, with the primitive variables
 * recovered there. At a node the flux along direction a of the grid is
 * rjac J e^a_i (lapse f^i - shift^i q) of the node value q of the state, with e^a the dual vectors
 * of the map and rjac the reciprocal of the projection of J there. The pressure terms of the
 * momentum source are those of the weak divergence of alpha J e^a_i taken with the nodes of the
 * fluxes (press_fac of the records): a uniform pressure at rest gives no rate of change of the
 * momentum, to round-off.
 *
 * The surface term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf
 * fills with the face-flux term of the object. At a node of a face each cell divides its trace by
 * its own trace of the projection of J, and the Riemann solver of the wave equation object works in
 * the orthonormal frame of the node and in the coordinates of the spacetime; the lenr and the shift
 * of the frame carry the area element of the face and sqrt(gamma). The CFL rate of a face is the
 * largest over its nodes of (2p+1) s max(rjac_l, rjac_r)/dx, s the largest |lenr lambda - shift| of
 * the solver there. A face on an axis of the chart has no flux and no CFL rate. The flux of a copy
 * edge is that of the Riemann solver between the trace of the boundary cell and the exterior
 * state, the state of the boundary cell at the same nodes of its face opposite to the edge (the
 * trace there over the trace there of the projection of J), with the momentum components as they
 * are, in the basis of the chart. A reflecting edge is a wall at rest in the coordinates of the
 * spacetime: its flux is that of the Riemann solver between the trace of the boundary cell and its
 * mirror image in the rest frame of the wall, which moves at shift/lenr along the normal in the
 * frame of the node. No rest mass and no energy at infinity cross it, with every solver. Such a
 * wall needs lenr > |shift| on its faces, that is faces outside of the horizons.
 * There is no boundary surface term.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_euler_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_gr_euler_inew(const struct gkyl_dg_gr_euler_inp *inp);

/**
 * Create the equation object of gkyl_dg_gr_euler_inew on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_euler_inp struct.
 * @return Pointer to the equation object (a host object whose on_dev is its device copy).
 */
struct gkyl_dg_eqn *gkyl_dg_gr_euler_cu_dev_inew(const struct gkyl_dg_gr_euler_inp *inp);
