#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Auxiliary arrays of the ten-moment equations as passed through the fluid updater (aux_inp of
// gkyl_dg_updater_fluid_inp).
struct gkyl_dg_ten_moment_auxfields {
  // Records of the geometry (see gkyl_dg_ten_moment_inp).
  const struct gkyl_dg_metric_records *records;
};

// Input packaged as a struct
struct gkyl_dg_ten_moment_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Configuration-space range for indexing the arrays and the records.
  const struct gkyl_range *conf_range;
  const struct gkyl_wv_eqn *wv_eqn; // Ten-moment wave equation object (gkyl_wv_ten_moment).
  // Records of the geometry of the grid (gkyl_dg_metric_records with 2 nodes per direction on the
  // range of the arrays, without the source of a chart; REQUIRED): the terms of the map at the
  // volume nodes, the frames and the terms of the map at the surface nodes of the faces. The map is
  // that of mapc2p, a position map or the identity.
  const struct gkyl_dg_metric_records *records;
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
 * Create a new ten-moment equation object at polynomial order 1, for the state
 * J [rho, rho u_i, P_ij] (gkyl_wv_ten_moment.h, P = p + rho u u in the order 11, 12, 13, 22, 23,
 * 33), with J the Jacobian of the map of the grid and the Cartesian components of the momentum and
 * of the second moment. The volume term is the Gauss-Legendre quadrature of the flux at the volume
 * nodes of the records, from the state there; the surface term reads the numerical fluxes stored on
 * the faces, which gkyl_dg_conf_flux_surf fills with the face-flux terms of the object, so it has no
 * boundary surface term.
 *
 * At a node of a face each cell divides its trace by its own trace of the projection of J, the two
 * states are taken to the frame of the node (the momentum as a vector, the second moment as a
 * tensor), and the flux of the Riemann solver of the wave equation object (Roe or Lax), times the
 * area element of the face, returns to the Cartesian basis. On a copy edge the flux is that of the
 * Riemann solver between the trace of the boundary cell and its physical state at the same nodes of
 * its face opposite to the edge; on a reflecting edge, that between the trace of the boundary cell
 * and the trace with its normal momentum and the normal off-diagonal components of its second
 * moment reversed.
 *
 * The CFL rate of a face is the largest over its nodes of (2p+1) s A max(1/J_l, 1/J_r)/dx, with A
 * the area element of the face, J_l and J_r the traces of the projections of J of its two cells,
 * and s the largest speed of the Riemann solver and of the two states. The closure (the relaxation
 * of p to isotropy) and the rotation of p in a magnetic field are sources of the app
 * (gkyl_dg_calc_ten_moment_vars_pressure_source).
 *
 * @param inp Input parameters defined in gkyl_dg_ten_moment_inp struct.
 * @return Pointer to the ten-moment equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_ten_moment_inew(const struct gkyl_dg_ten_moment_inp *inp);

/**
 * Create a new ten-moment equation object that lives on NV-GPU: the arrays of the input and of the
 * records are on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_ten_moment_inp struct.
 * @return Pointer to the ten-moment equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_ten_moment_cu_dev_inew(const struct gkyl_dg_ten_moment_inp *inp);
