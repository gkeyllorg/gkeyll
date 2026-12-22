#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Auxiliary arrays of the SR MHD equations as passed through the fluid updater (aux_inp of
// gkyl_dg_updater_fluid_inp).
struct gkyl_dg_sr_mhd_auxfields {
  const struct gkyl_dg_metric_records *records; // Records of the geometry (see gkyl_dg_sr_mhd_inp).
  const struct gkyl_array *prim; // Node primitive variables (see gkyl_dg_sr_mhd_inp).
};

// Input packaged as a struct
struct gkyl_dg_sr_mhd_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Configuration-space range for indexing the arrays and the records.
  const struct gkyl_range *conf_range;
  // SR MHD wave equation object (gkyl_wv_sr_mhd), with the GLM correction or no divergence scheme
  // (the eight-wave scheme is finite-volume only).
  const struct gkyl_wv_eqn *wv_eqn;
  // Records of the geometry of the grid (gkyl_dg_metric_records with 2 nodes per direction on the
  // range of the arrays, without the source of a chart; REQUIRED): the terms of the map at the
  // volume nodes, the frames and the terms of the map at the surface nodes of the faces. The map is
  // that of mapc2p, a position map or the identity.
  const struct gkyl_dg_metric_records *records;
  // Primitive variables at the 2^cdim interior Gauss-Legendre nodes of each cell, in the node order
  // of gkyl_dg_conf_nodal and in blocks [v_x, v_y, v_z, p, 1/W^2], as computed by
  // gkyl_dg_calc_mhd_vars_advance from the physical state, the state times the reciprocal of the
  // projection of J at the node (REQUIRED).
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (REQUIRED).
  const struct gkyl_array *conf_flux_surf;
  // Flux boundary condition of each edge (none, copy or reflect): [d] the lower edge of direction
  // d, [d + cdim] the upper one. Set only on the ranks whose range holds that edge of the global
  // domain.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new special relativistic ideal MHD equation object, J [D, S_i, tau, B_i, psi]
 * (gkyl_wv_sr_mhd.h), at polynomial order 1, with J the Jacobian of the map of the grid and the
 * Cartesian components of the momentum and of the field. The volume term is the Gauss-Legendre
 * quadrature of the flux at the volume nodes of the records, with the primitive variables recovered
 * there; the surface term reads the numerical fluxes stored on the faces, which
 * gkyl_dg_conf_flux_surf fills with the face-flux terms of the object, so it has no boundary
 * surface term.
 *
 * At a node of a face each cell divides its trace by its own trace of the projection of J, the two
 * states are taken to the frame of the node, and the flux of the Riemann solver of the wave
 * equation object (with the GLM waves of speed c_h), times the area element of the face, returns
 * to the Cartesian basis. On a copy edge the flux is that of the Riemann solver between the trace
 * of the boundary cell and its physical state at the same nodes of its face opposite to the edge;
 * on a reflecting edge, a perfectly conducting wall, that between the trace of the boundary cell
 * and the trace with its normal momentum and its normal field reversed.
 *
 * The CFL rate of a face is the largest over its nodes of (2p+1) s A max(1/J_l, 1/J_r)/dx, with A
 * the area element of the face, J_l and J_r the traces of the projections of J of its two cells,
 * and s the largest speed of the Riemann solver (at least c_h with GLM). The speed c_h of the GLM
 * correction is that of gkyl_dg_sr_mhd_set_glm_ch (initially that of the wave equation object). The
 * damping of psi is a source of the app (gkyl_dg_calc_mhd_vars_eqn_source).
 *
 * @param inp Input parameters defined in gkyl_dg_sr_mhd_inp struct.
 * @return Pointer to the SR MHD equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_sr_mhd_inew(const struct gkyl_dg_sr_mhd_inp *inp);

/**
 * Create a new SR MHD equation object that lives on NV-GPU: the arrays of the input and of the
 * records are on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_sr_mhd_inp struct.
 * @return Pointer to the SR MHD equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_sr_mhd_cu_dev_inew(const struct gkyl_dg_sr_mhd_inp *inp);

/**
 * Set the speed of the GLM correction of the volume and face-flux terms (on the host object and on
 * its device copy). It must stay the same over the stages of a time step.
 *
 * @param eqn SR MHD equation object.
 * @param glm_ch Speed c_h (ignored without GLM).
 */
void gkyl_dg_sr_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch);
