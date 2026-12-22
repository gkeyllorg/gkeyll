#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Auxiliary arrays of the general relativistic MHD equations as passed through the fluid updater
// (aux_inp of gkyl_dg_updater_fluid_inp).
struct gkyl_dg_gr_mhd_auxfields {
  const struct gkyl_array *prim; // Node primitive variables (see gkyl_dg_gr_mhd_inp).
  // Records of the geometry (see gkyl_dg_gr_mhd_inp).
  const struct gkyl_dg_metric_records *records;
};

// Input packaged as a struct
struct gkyl_dg_gr_mhd_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Configuration-space range for indexing the arrays below.
  const struct gkyl_range *conf_range;
  // Wave equation object (gkyl_wv_gr_mhd), with the GLM correction or no divergence scheme (the
  // eight-wave scheme is finite-volume only).
  const struct gkyl_wv_eqn *wv_eqn;
  // Records of the geometry of the grid in the spacetime (gkyl_dg_metric_records with metric_func,
  // with_fluid_terms and 2 nodes per direction; required), as for gkyl_dg_gr_euler_inp.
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
  // chart (GKYL_DG_FLUID_FLUX_BC_AXIS): the faces have no area and take no flux. A copy
  // (GKYL_DG_FLUID_FLUX_BC_COPY) or reflecting (GKYL_DG_FLUID_FLUX_BC_REFLECT) edge: the flux
  // between the trace of the boundary cell and the exterior state (see gkyl_dg_gr_mhd_inew).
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
 * Create a new equation object of the general relativistic ideal MHD equations on a fixed spacetime
 * at polynomial order 1, for the state J [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]
 * (gkyl_wv_gr_mhd.h), with the momentum index down and the field index up in the coordinate basis
 * of the spacetime, J the Jacobian of the map of the grid times sqrt(gamma) and psi the potential
 * of the GLM correction.
 *
 * The volume term is the Gauss-Legendre quadrature at the interior nodes of the flux and of the
 * geometric source of a metric that does not depend on time, with the primitive variables
 * recovered there. At a node the flux along direction a of the grid is J e^a_i
 * (lapse F^i - shift^i q) of the state q = rjac times the node value, with e^a the dual vectors of
 * the map, rjac the reciprocal of the projection of J there and F^i the flux of the frame of the
 * Eulerian observer (the induction flux without the term shift^i B^j, as in the finite-volume
 * solver, whose source terms are those of gkyl_gr_mhd_source.h). The isotropic momentum flux p +
 * b^2/2 enters the momentum source with the pressure factor of the records: a uniform total
 * pressure at rest gives no rate of change of the momentum, to round-off.
 *
 * The surface term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf
 * fills with the face-flux term of the object. At a node of a face each cell divides its trace by
 * its own trace of the projection of J; the momentum goes to the orthonormal frame of the node
 * along its legs and the field along their reciprocals, and the Riemann solver of SR MHD (that of
 * the wave equation object: HLLD, HLL or Lax) acts there with the lenr and the shift of the
 * frame, which carry the area element of the face and sqrt(gamma), with the GLM waves of speed c_h
 * in the frame of the Eulerian observer. The CFL rate of a face is the largest over its nodes of
 * (2p+1) s max(rjac_l, rjac_r)/dx, s the largest |lenr lambda - shift| of the solver there. A face
 * on an axis of the chart has no flux and no CFL rate. The flux of a copy edge is that of the
 * Riemann solver between the trace of the boundary cell and the exterior state, the state of the
 * boundary cell at the same nodes of its face opposite to the edge, with its vectors taken along
 * the legs of the frames of the edge carried there. A reflecting edge is a perfectly conducting
 * wall at rest in the coordinates of the spacetime (gr_mhd_wall_numerical_flux): no rest mass, no
 * energy at infinity, no tangential momentum and no magnetic flux cross it, with every solver, and
 * with GLM the MHD part takes the normal field decoupled from the image (-B_n, psi), B_n* = 0, as
 * the interior faces do, and B_n and psi take the upwind flux of the GLM waves against the image.
 * Such a wall needs lenr > |shift| on its faces, that is faces outside of the horizons. There is no
 * boundary surface term.
 *
 * The speed c_h of the GLM correction is that of gkyl_dg_gr_mhd_set_glm_ch (initially that of the
 * wave equation object); the damping of psi is a source of the app.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_mhd_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_gr_mhd_inew(const struct gkyl_dg_gr_mhd_inp *inp);

/**
 * Create the equation object of gkyl_dg_gr_mhd_inew on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_mhd_inp struct.
 * @return Pointer to the equation object (a host object whose on_dev is its device copy).
 */
struct gkyl_dg_eqn *gkyl_dg_gr_mhd_cu_dev_inew(const struct gkyl_dg_gr_mhd_inp *inp);

/**
 * Set the speed of the GLM correction of the volume and face-flux terms (on the host object and on
 * its device copy). It must stay the same over the stages of a time step.
 *
 * @param eqn GR MHD equation object.
 * @param glm_ch Speed c_h (ignored without GLM).
 */
void gkyl_dg_gr_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch);
