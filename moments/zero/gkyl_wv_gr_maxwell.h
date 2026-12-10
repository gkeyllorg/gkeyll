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
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new equation object for Maxwell's equations in a curved spacetime, solved in the frame
 * of each face (see gkyl_maxwell_frame.h), with the speed of light equal to 1. The state is
 * sqrt(gamma) [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi]. The geometry comes from a wave geometry
 * built with a spacetime, which the solver hands to the object face by face. A masked cell
 * (the excision region of the spacetime) is empty: the flux through a face next to it carries out
 * what leaves the unmasked cell and brings nothing in, and the masked cell is left as it is.
 *
 * @param inp Input parameters.
 * @return Pointer to the equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_maxwell_inew(const struct gkyl_wv_gr_maxwell_inp *inp);
