#pragma once

#include <gkyl_maxwell_frame.h>
#include <gkyl_wv_eqn.h>

// Input of the equation object.
struct gkyl_wv_gr_maxwell_inp {
  double e_fact; // Speed of the electric correction potential (in units of the speed of light).
  double b_fact; // Speed of the magnetic correction potential (in units of the speed of light).
  // Riemann solver: the Lax flux with the largest coordinate speed of the face
  // (GKYL_MAXWELL_FRAME_RP_DEFAULT) or the Roe flux, the flux of the exact solution of the Riemann
  // problem.
  enum gkyl_maxwell_frame_rp rp_type;
  // Boundary condition of the surface of an excision region, the faces between a masked (excised)
  // and a live cell: the masked side is a copy of the live side (GKYL_WV_EXCISION_COPY, the
  // default), empty (GKYL_WV_EXCISION_ABSORB) or the state the masked cell holds
  // (GKYL_WV_EXCISION_FIXED_FUNC).
  enum gkyl_wv_excision_bc excision_bc;
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new equation object for Maxwell's equations in a curved spacetime, solved in the frame
 * of each face (see gkyl_maxwell_frame.h), with the speed of light equal to 1. The state is
 * sqrt(gamma) [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi]. The geometry comes from a wave geometry
 * built with a spacetime, which the solver hands to the object face by face. The masked side of a
 * face next to a masked cell (the excision region of the spacetime) is that of excision_bc, and
 * the masked cell is left as it is.
 *
 * @param inp Input parameters.
 * @return Pointer to the equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_maxwell_inew(const struct gkyl_wv_gr_maxwell_inp *inp);

/**
 * Boundary condition of the surface of an excision region for the object.
 *
 * @param eqn GR Maxwell equation object.
 * @return Boundary condition of the faces between a masked (excised) and a live cell.
 */
enum gkyl_wv_excision_bc gkyl_wv_gr_maxwell_excision_bc(const struct gkyl_wv_eqn *eqn);

/**
 * Speed of the electric correction potential of the object.
 *
 * @param eqn GR Maxwell equation object.
 * @return Speed in units of the speed of light.
 */
double gkyl_wv_gr_maxwell_e_fact(const struct gkyl_wv_eqn *eqn);
