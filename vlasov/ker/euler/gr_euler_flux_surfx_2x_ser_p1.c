#include <gkyl_gr_euler_kernels.h> 
#include <gkyl_basis_ser_2x_p1_surfx1_eval_quad.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double gr_euler_flux_surfx_2x_ser_p1(const gkyl_gr_euler_inp *par, const double *dx, const double *jacob_pos_l, 
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // frame:      Orthonormal frame, lenr and shift of the interface at each of its 2 surface
  //             Gauss-Legendre nodes (the lower face of the right cell).
  // dens:       At each surface node, sqrt(gamma) of the node over the trace there of the
  //             expansion of sqrt(gamma) of the left cell (dens[2 i]) and of the right cell
  //             (dens[2 i + 1]): the traces of the states times these are the states of the
  //             two sides with sqrt(gamma) of the node.
  // fluid_l/r:  sqrt(gamma) [D, S_x, S_y, S_z, tau], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 2 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[4]; 
  const double *Sy_l = &fluid_l[8]; 
  const double *Sz_l = &fluid_l[12]; 
  const double *tau_l = &fluid_l[16]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[4]; 
  const double *Sy_r = &fluid_r[8]; 
  const double *Sz_r = &fluid_r[12]; 
  const double *tau_r = &fluid_r[16]; 

  double q_l[2][5] = {{0.0}}; 
  double q_l_local[2][5] = {{0.0}}; 
  double q_r[2][5] = {{0.0}}; 
  double q_r_local[2][5] = {{0.0}}; 
  double fhat_local[2][5] = {{0.0}}; 
  double fhat[2][5] = {{0.0}}; 
  double flux_D_quad[2] = {0.0}; 
  double flux_Sx_quad[2] = {0.0}; 
  double flux_Sy_quad[2] = {0.0}; 
  double flux_Sz_quad[2] = {0.0}; 
  double flux_tau_quad[2] = {0.0}; 

  q_l[0][0] = dens[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(D_l)); 
  q_l[0][1] = dens[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = dens[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = dens[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sz_l)); 
  q_l[0][4] = dens[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(tau_l)); 
  q_r[0][0] = dens[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(D_r)); 
  q_r[0][1] = dens[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = dens[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = dens[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sz_r)); 
  q_r[0][4] = dens[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(tau_r)); 
  gr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = dens[2]*(ser_2x_p1_surfx1_eval_quad_node_1_r(D_l)); 
  q_l[1][1] = dens[2]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = dens[2]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = dens[2]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sz_l)); 
  q_l[1][4] = dens[2]*(ser_2x_p1_surfx1_eval_quad_node_1_r(tau_l)); 
  q_r[1][0] = dens[3]*(ser_2x_p1_surfx1_eval_quad_node_1_l(D_r)); 
  q_r[1][1] = dens[3]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = dens[3]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = dens[3]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sz_r)); 
  q_r[1][4] = dens[3]*(ser_2x_p1_surfx1_eval_quad_node_1_l(tau_r)); 
  gr_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  gr_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  double amax = 0.0; 
  amax = fmax(amax, gr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[0], q_r_local[0], frame[0].lenr, frame[0].shift[0], fhat_local[0])); 
  amax = fmax(amax, gr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[1], q_r_local[1], frame[1].lenr, frame[1].shift[0], fhat_local[1])); 

  gr_euler_frame_rot_to_global(frame[0].tau1, frame[0].tau2, frame[0].norm, fhat_local[0], fhat[0]); 
  flux_D_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 
  flux_tau_quad[0] = fhat[0][4]; 

  gr_euler_frame_rot_to_global(frame[1].tau1, frame[1].tau2, frame[1].norm, fhat_local[1], fhat[1]); 
  flux_D_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 
  flux_tau_quad[1] = fhat[1][4]; 

  ser_2x_p1_upwind_quad_to_modal(flux_D_quad, &flux[0]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[2]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[4]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[6]); 
  ser_2x_p1_upwind_quad_to_modal(flux_tau_quad, &flux[8]); 

  const double jacob_pos_min = fmin(jacob_pos_l[0], jacob_pos_r[0]); 
  return 3.0*amax/(dx[0]*jacob_pos_min); 
} 
