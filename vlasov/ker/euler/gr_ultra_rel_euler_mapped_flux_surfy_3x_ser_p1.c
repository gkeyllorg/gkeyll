#include <gkyl_gr_ultra_rel_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx2_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (orthonormal triple with the index up, lenr and shift times the area element
  //             of the face and sqrt(gamma)).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [E, S_x, S_y, S_z], Fluid state in the cells left/right of the
  //             interface (momentum with the index down in the basis of the chart).
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_E, F_Sx, F_Sy, F_Sz], 4 modes each).
  // Returns the CFL rate of the interface.

  const double *E_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[8]; 
  const double *Sy_l = &fluid_l[16]; 
  const double *Sz_l = &fluid_l[24]; 

  const double *E_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[8]; 
  const double *Sy_r = &fluid_r[16]; 
  const double *Sz_r = &fluid_r[24]; 

  double q_l[4][4] = {{0.0}}; 
  double q_l_local[4][4] = {{0.0}}; 
  double q_r[4][4] = {{0.0}}; 
  double q_r_local[4][4] = {{0.0}}; 
  double fhat_local[4][4] = {{0.0}}; 
  double fhat[4][4] = {{0.0}}; 
  double flux_E_quad[4] = {0.0}; 
  double flux_Sx_quad[4] = {0.0}; 
  double flux_Sy_quad[4] = {0.0}; 
  double flux_Sz_quad[4] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_0_r(E_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_0_r(Sz_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_0_l(E_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_0_l(Sz_r)); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_1_r(E_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_1_r(Sz_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_1_l(E_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_1_l(Sz_r)); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  q_l[2][0] = map[2].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_2_r(E_l)); 
  q_l[2][1] = map[2].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_2_r(Sx_l)); 
  q_l[2][2] = map[2].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_2_r(Sy_l)); 
  q_l[2][3] = map[2].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_2_r(Sz_l)); 
  q_r[2][0] = map[2].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_2_l(E_r)); 
  q_r[2][1] = map[2].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_2_l(Sx_r)); 
  q_r[2][2] = map[2].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_2_l(Sy_r)); 
  q_r[2][3] = map[2].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_2_l(Sz_r)); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_l[2], q_l_local[2]); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_r[2], q_r_local[2]); 

  q_l[3][0] = map[3].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_3_r(E_l)); 
  q_l[3][1] = map[3].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_3_r(Sx_l)); 
  q_l[3][2] = map[3].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_3_r(Sy_l)); 
  q_l[3][3] = map[3].rjac[0]*(ser_3x_p1_surfx2_eval_quad_node_3_r(Sz_l)); 
  q_r[3][0] = map[3].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_3_l(E_r)); 
  q_r[3][1] = map[3].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_3_l(Sx_r)); 
  q_r[3][2] = map[3].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_3_l(Sy_r)); 
  q_r[3][3] = map[3].rjac[1]*(ser_3x_p1_surfx2_eval_quad_node_3_l(Sz_r)); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_l[3], q_l_local[3]); 
  gr_ultra_rel_euler_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_r[3], q_r_local[3]); 

  double rate = 0.0; 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*gr_ultra_rel_euler_numerical_flux(par->rp_type, par->gas_gamma, q_l_local[0], q_r_local[0], frame[0].lenr, frame[0].shift[0], fhat_local[0])); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*gr_ultra_rel_euler_numerical_flux(par->rp_type, par->gas_gamma, q_l_local[1], q_r_local[1], frame[1].lenr, frame[1].shift[0], fhat_local[1])); 
  rate = fmax(rate, fmax(map[2].rjac[0], map[2].rjac[1])*gr_ultra_rel_euler_numerical_flux(par->rp_type, par->gas_gamma, q_l_local[2], q_r_local[2], frame[2].lenr, frame[2].shift[0], fhat_local[2])); 
  rate = fmax(rate, fmax(map[3].rjac[0], map[3].rjac[1])*gr_ultra_rel_euler_numerical_flux(par->rp_type, par->gas_gamma, q_l_local[3], q_r_local[3], frame[3].lenr, frame[3].shift[0], fhat_local[3])); 

  gr_ultra_rel_euler_frame_rot_to_global(frame[0].tau1, frame[0].tau2, frame[0].norm, fhat_local[0], fhat[0]); 
  flux_E_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 

  gr_ultra_rel_euler_frame_rot_to_global(frame[1].tau1, frame[1].tau2, frame[1].norm, fhat_local[1], fhat[1]); 
  flux_E_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 

  gr_ultra_rel_euler_frame_rot_to_global(frame[2].tau1, frame[2].tau2, frame[2].norm, fhat_local[2], fhat[2]); 
  flux_E_quad[2] = fhat[2][0]; 
  flux_Sx_quad[2] = fhat[2][1]; 
  flux_Sy_quad[2] = fhat[2][2]; 
  flux_Sz_quad[2] = fhat[2][3]; 

  gr_ultra_rel_euler_frame_rot_to_global(frame[3].tau1, frame[3].tau2, frame[3].norm, fhat_local[3], fhat[3]); 
  flux_E_quad[3] = fhat[3][0]; 
  flux_Sx_quad[3] = fhat[3][1]; 
  flux_Sy_quad[3] = fhat[3][2]; 
  flux_Sz_quad[3] = fhat[3][3]; 

  ser_3x_p1_upwind_quad_to_modal(flux_E_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[12]); 

  return 3.0*rate/dx[1]; 
} 
