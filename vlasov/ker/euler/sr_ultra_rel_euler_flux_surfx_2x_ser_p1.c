#include <gkyl_sr_ultra_rel_euler_kernels.h> 
#include <gkyl_basis_ser_2x_p1_surfx1_eval_quad.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfx_2x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 2 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [E, S_x, S_y, S_z], Fluid state in the cells left/right of the
  //             interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_E, F_Sx, F_Sy, F_Sz], 2 modes each).
  // Returns the CFL rate of the interface.

  const double *E_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[4]; 
  const double *Sy_l = &fluid_l[8]; 
  const double *Sz_l = &fluid_l[12]; 

  const double *E_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[4]; 
  const double *Sy_r = &fluid_r[8]; 
  const double *Sz_r = &fluid_r[12]; 

  double q_l[2][4] = {{0.0}}; 
  double q_l_local[2][4] = {{0.0}}; 
  double q_r[2][4] = {{0.0}}; 
  double q_r_local[2][4] = {{0.0}}; 
  double smax[2] = {0.0}; 
  double fhat_local[2][4] = {{0.0}}; 
  double fhat[2][4] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 
  double flux_E_quad[2] = {0.0}; 
  double flux_Sx_quad[2] = {0.0}; 
  double flux_Sy_quad[2] = {0.0}; 
  double flux_Sz_quad[2] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(E_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_0_r(Sz_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(E_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_0_l(Sz_r)); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_1_r(E_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_2x_p1_surfx1_eval_quad_node_1_r(Sz_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_1_l(E_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_2x_p1_surfx1_eval_quad_node_1_l(Sz_r)); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  smax[0] = par->numerical_flux(par->gas_gamma, q_l_local[0], q_r_local[0], fhat_local[0]); 
  smax[1] = par->numerical_flux(par->gas_gamma, q_l_local[1], q_r_local[1], fhat_local[1]); 

  double rate = 0.0; 
  for (int i = 0; i < 4; ++i) { 
    fhat_local[0][i] *= frame[0].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  sr_ultra_rel_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*frame[0].lenr*smax[0]); 
  flux_E_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 

  for (int i = 0; i < 4; ++i) { 
    fhat_local[1][i] *= frame[1].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[1].norm, frame[1].tau1, frame[1].tau2, conorm, cotau1, cotau2); 
  sr_ultra_rel_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[1], fhat[1]); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*frame[1].lenr*smax[1]); 
  flux_E_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 

  ser_2x_p1_upwind_quad_to_modal(flux_E_quad, &flux[0]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[2]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[4]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[6]); 

  return 3.0*rate/dx[0]; 
} 
