#include <gkyl_mhd_kernels.h> 
#include <gkyl_basis_ser_2x_p1_surfx2_eval_quad.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double sr_mhd_flux_surfy_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver, equation of state, divergence scheme and speed c_h of the GLM
  //             correction of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 2 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi], Fluid state in the cells
  //             left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_D, F_Sx, F_Sy, F_Sz, F_tau, F_Bx, F_By, F_Bz, F_psi], 2 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[4]; 
  const double *Sy_l = &fluid_l[8]; 
  const double *Sz_l = &fluid_l[12]; 
  const double *tau_l = &fluid_l[16]; 
  const double *Bx_l = &fluid_l[20]; 
  const double *By_l = &fluid_l[24]; 
  const double *Bz_l = &fluid_l[28]; 
  const double *psi_l = &fluid_l[32]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[4]; 
  const double *Sy_r = &fluid_r[8]; 
  const double *Sz_r = &fluid_r[12]; 
  const double *tau_r = &fluid_r[16]; 
  const double *Bx_r = &fluid_r[20]; 
  const double *By_r = &fluid_r[24]; 
  const double *Bz_r = &fluid_r[28]; 
  const double *psi_r = &fluid_r[32]; 

  double q_l[2][9] = {{0.0}}; 
  double q_l_local[2][9] = {{0.0}}; 
  double q_r[2][9] = {{0.0}}; 
  double q_r_local[2][9] = {{0.0}}; 
  double smax[2] = {0.0}; 
  double fhat_local[2][9] = {{0.0}}; 
  double fhat[2][9] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 
  double flux_D_quad[2] = {0.0}; 
  double flux_Sx_quad[2] = {0.0}; 
  double flux_Sy_quad[2] = {0.0}; 
  double flux_Sz_quad[2] = {0.0}; 
  double flux_tau_quad[2] = {0.0}; 
  double flux_Bx_quad[2] = {0.0}; 
  double flux_By_quad[2] = {0.0}; 
  double flux_Bz_quad[2] = {0.0}; 
  double flux_psi_quad[2] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(D_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(Sz_l)); 
  q_l[0][4] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(tau_l)); 
  q_l[0][5] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(Bx_l)); 
  q_l[0][6] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(By_l)); 
  q_l[0][7] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(Bz_l)); 
  q_l[0][8] = map[0].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_0_r(psi_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(D_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(Sz_r)); 
  q_r[0][4] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(tau_r)); 
  q_r[0][5] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(Bx_r)); 
  q_r[0][6] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(By_r)); 
  q_r[0][7] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(Bz_r)); 
  q_r[0][8] = map[0].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_0_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(D_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(Sz_l)); 
  q_l[1][4] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(tau_l)); 
  q_l[1][5] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(Bx_l)); 
  q_l[1][6] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(By_l)); 
  q_l[1][7] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(Bz_l)); 
  q_l[1][8] = map[1].rjac[0]*(ser_2x_p1_surfx2_eval_quad_node_1_r(psi_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(D_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(Sz_r)); 
  q_r[1][4] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(tau_r)); 
  q_r[1][5] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(Bx_r)); 
  q_r[1][6] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(By_r)); 
  q_r[1][7] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(Bz_r)); 
  q_r[1][8] = map[1].rjac[1]*(ser_2x_p1_surfx2_eval_quad_node_1_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  gkyl_mhd_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  const struct gkyl_sr_mhd_face face0 = {.lenr = frame[0].lenr, .shift = 0.0}; 
  smax[0] = par->numerical_flux(par->divb, &par->eos, par->ch, &face0, q_l_local[0], q_r_local[0], fhat_local[0]); 
  const struct gkyl_sr_mhd_face face1 = {.lenr = frame[1].lenr, .shift = 0.0}; 
  smax[1] = par->numerical_flux(par->divb, &par->eos, par->ch, &face1, q_l_local[1], q_r_local[1], fhat_local[1]); 

  double rate = 0.0; 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*smax[0]); 
  flux_D_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 
  flux_tau_quad[0] = fhat[0][4]; 
  flux_Bx_quad[0] = fhat[0][5]; 
  flux_By_quad[0] = fhat[0][6]; 
  flux_Bz_quad[0] = fhat[0][7]; 
  flux_psi_quad[0] = fhat[0][8]; 

  gkyl_gr_metric_point_recip_triple(frame[1].norm, frame[1].tau1, frame[1].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[1], fhat[1]); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*smax[1]); 
  flux_D_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 
  flux_tau_quad[1] = fhat[1][4]; 
  flux_Bx_quad[1] = fhat[1][5]; 
  flux_By_quad[1] = fhat[1][6]; 
  flux_Bz_quad[1] = fhat[1][7]; 
  flux_psi_quad[1] = fhat[1][8]; 

  ser_2x_p1_upwind_quad_to_modal(flux_D_quad, &flux[0]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[2]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[4]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[6]); 
  ser_2x_p1_upwind_quad_to_modal(flux_tau_quad, &flux[8]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Bx_quad, &flux[10]); 
  ser_2x_p1_upwind_quad_to_modal(flux_By_quad, &flux[12]); 
  ser_2x_p1_upwind_quad_to_modal(flux_Bz_quad, &flux[14]); 
  ser_2x_p1_upwind_quad_to_modal(flux_psi_quad, &flux[16]); 

  return 3.0*rate/dx[1]; 
} 
