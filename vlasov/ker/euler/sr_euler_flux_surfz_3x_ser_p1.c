#include <gkyl_sr_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx3_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double sr_euler_flux_surfz_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [D, S_x, S_y, S_z, tau], Fluid state in the cells left/right of the
  //             interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 4 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[8]; 
  const double *Sy_l = &fluid_l[16]; 
  const double *Sz_l = &fluid_l[24]; 
  const double *tau_l = &fluid_l[32]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[8]; 
  const double *Sy_r = &fluid_r[16]; 
  const double *Sz_r = &fluid_r[24]; 
  const double *tau_r = &fluid_r[32]; 

  double q_l[4][5] = {{0.0}}; 
  double q_l_local[4][5] = {{0.0}}; 
  double q_r[4][5] = {{0.0}}; 
  double q_r_local[4][5] = {{0.0}}; 
  double smax[4] = {0.0}; 
  double fhat_local[4][5] = {{0.0}}; 
  double fhat[4][5] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 
  double flux_D_quad[4] = {0.0}; 
  double flux_Sx_quad[4] = {0.0}; 
  double flux_Sy_quad[4] = {0.0}; 
  double flux_Sz_quad[4] = {0.0}; 
  double flux_tau_quad[4] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(D_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sz_l)); 
  q_l[0][4] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(tau_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(D_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sz_r)); 
  q_r[0][4] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(tau_r)); 
  sr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  sr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(D_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sz_l)); 
  q_l[1][4] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(tau_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(D_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sz_r)); 
  q_r[1][4] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(tau_r)); 
  sr_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  sr_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  q_l[2][0] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(D_l)); 
  q_l[2][1] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sx_l)); 
  q_l[2][2] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sy_l)); 
  q_l[2][3] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sz_l)); 
  q_l[2][4] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(tau_l)); 
  q_r[2][0] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(D_r)); 
  q_r[2][1] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sx_r)); 
  q_r[2][2] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sy_r)); 
  q_r[2][3] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sz_r)); 
  q_r[2][4] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(tau_r)); 
  sr_euler_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_l[2], q_l_local[2]); 
  sr_euler_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_r[2], q_r_local[2]); 

  q_l[3][0] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(D_l)); 
  q_l[3][1] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sx_l)); 
  q_l[3][2] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sy_l)); 
  q_l[3][3] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sz_l)); 
  q_l[3][4] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(tau_l)); 
  q_r[3][0] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(D_r)); 
  q_r[3][1] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sx_r)); 
  q_r[3][2] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sy_r)); 
  q_r[3][3] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sz_r)); 
  q_r[3][4] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(tau_r)); 
  sr_euler_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_l[3], q_l_local[3]); 
  sr_euler_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_r[3], q_r_local[3]); 

  smax[0] = par->numerical_flux(&par->eos, q_l_local[0], q_r_local[0], fhat_local[0]); 
  smax[1] = par->numerical_flux(&par->eos, q_l_local[1], q_r_local[1], fhat_local[1]); 
  smax[2] = par->numerical_flux(&par->eos, q_l_local[2], q_r_local[2], fhat_local[2]); 
  smax[3] = par->numerical_flux(&par->eos, q_l_local[3], q_r_local[3], fhat_local[3]); 

  double rate = 0.0; 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] *= frame[0].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  sr_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*frame[0].lenr*smax[0]); 
  flux_D_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 
  flux_tau_quad[0] = fhat[0][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[1][i] *= frame[1].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[1].norm, frame[1].tau1, frame[1].tau2, conorm, cotau1, cotau2); 
  sr_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[1], fhat[1]); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*frame[1].lenr*smax[1]); 
  flux_D_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 
  flux_tau_quad[1] = fhat[1][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[2][i] *= frame[2].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[2].norm, frame[2].tau1, frame[2].tau2, conorm, cotau1, cotau2); 
  sr_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[2], fhat[2]); 
  rate = fmax(rate, fmax(map[2].rjac[0], map[2].rjac[1])*frame[2].lenr*smax[2]); 
  flux_D_quad[2] = fhat[2][0]; 
  flux_Sx_quad[2] = fhat[2][1]; 
  flux_Sy_quad[2] = fhat[2][2]; 
  flux_Sz_quad[2] = fhat[2][3]; 
  flux_tau_quad[2] = fhat[2][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[3][i] *= frame[3].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[3].norm, frame[3].tau1, frame[3].tau2, conorm, cotau1, cotau2); 
  sr_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[3], fhat[3]); 
  rate = fmax(rate, fmax(map[3].rjac[0], map[3].rjac[1])*frame[3].lenr*smax[3]); 
  flux_D_quad[3] = fhat[3][0]; 
  flux_Sx_quad[3] = fhat[3][1]; 
  flux_Sy_quad[3] = fhat[3][2]; 
  flux_Sz_quad[3] = fhat[3][3]; 
  flux_tau_quad[3] = fhat[3][4]; 

  ser_3x_p1_upwind_quad_to_modal(flux_D_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_tau_quad, &flux[16]); 

  return 3.0*rate/dx[2]; 
} 
