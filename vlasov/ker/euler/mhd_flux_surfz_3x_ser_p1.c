#include <gkyl_mhd_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx3_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver, adiabatic index, permeability, divergence scheme and speed c_h of the GLM
  //             correction of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], Fluid state in the cells
  //             left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_E, F_Bx, F_By, F_Bz, F_psi], 4 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[8]; 
  const double *rhouy_l = &fluid_l[16]; 
  const double *rhouz_l = &fluid_l[24]; 
  const double *E_l = &fluid_l[32]; 
  const double *Bx_l = &fluid_l[40]; 
  const double *By_l = &fluid_l[48]; 
  const double *Bz_l = &fluid_l[56]; 
  const double *psi_l = &fluid_l[64]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[8]; 
  const double *rhouy_r = &fluid_r[16]; 
  const double *rhouz_r = &fluid_r[24]; 
  const double *E_r = &fluid_r[32]; 
  const double *Bx_r = &fluid_r[40]; 
  const double *By_r = &fluid_r[48]; 
  const double *Bz_r = &fluid_r[56]; 
  const double *psi_r = &fluid_r[64]; 

  double q_l[4][9] = {{0.0}}; 
  double q_l_local[4][9] = {{0.0}}; 
  double q_r[4][9] = {{0.0}}; 
  double q_r_local[4][9] = {{0.0}}; 
  double smax[4] = {0.0}; 
  double fhat_local[4][9] = {{0.0}}; 
  double fhat[4][9] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 
  double flux_rho_quad[4] = {0.0}; 
  double flux_rhoux_quad[4] = {0.0}; 
  double flux_rhouy_quad[4] = {0.0}; 
  double flux_rhouz_quad[4] = {0.0}; 
  double flux_E_quad[4] = {0.0}; 
  double flux_Bx_quad[4] = {0.0}; 
  double flux_By_quad[4] = {0.0}; 
  double flux_Bz_quad[4] = {0.0}; 
  double flux_psi_quad[4] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rho_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhoux_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhouy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhouz_l)); 
  q_l[0][4] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(E_l)); 
  q_l[0][5] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Bx_l)); 
  q_l[0][6] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(By_l)); 
  q_l[0][7] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Bz_l)); 
  q_l[0][8] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(psi_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rho_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhoux_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhouy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhouz_r)); 
  q_r[0][4] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(E_r)); 
  q_r[0][5] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Bx_r)); 
  q_r[0][6] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(By_r)); 
  q_r[0][7] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Bz_r)); 
  q_r[0][8] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local[0], q_l_local[0]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rho_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhoux_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhouy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhouz_l)); 
  q_l[1][4] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(E_l)); 
  q_l[1][5] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Bx_l)); 
  q_l[1][6] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(By_l)); 
  q_l[1][7] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Bz_l)); 
  q_l[1][8] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(psi_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rho_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhoux_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhouy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhouz_r)); 
  q_r[1][4] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(E_r)); 
  q_r[1][5] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Bx_r)); 
  q_r[1][6] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(By_r)); 
  q_r[1][7] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Bz_r)); 
  q_r[1][8] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  gkyl_mhd_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local[1], q_l_local[1]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local[1], q_r_local[1]); 

  q_l[2][0] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rho_l)); 
  q_l[2][1] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhoux_l)); 
  q_l[2][2] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhouy_l)); 
  q_l[2][3] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhouz_l)); 
  q_l[2][4] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(E_l)); 
  q_l[2][5] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Bx_l)); 
  q_l[2][6] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(By_l)); 
  q_l[2][7] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Bz_l)); 
  q_l[2][8] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(psi_l)); 
  q_r[2][0] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rho_r)); 
  q_r[2][1] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhoux_r)); 
  q_r[2][2] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhouy_r)); 
  q_r[2][3] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhouz_r)); 
  q_r[2][4] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(E_r)); 
  q_r[2][5] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Bx_r)); 
  q_r[2][6] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(By_r)); 
  q_r[2][7] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Bz_r)); 
  q_r[2][8] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_l[2], q_l_local[2]); 
  gkyl_mhd_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_r[2], q_r_local[2]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local[2], q_l_local[2]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local[2], q_r_local[2]); 

  q_l[3][0] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rho_l)); 
  q_l[3][1] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhoux_l)); 
  q_l[3][2] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhouy_l)); 
  q_l[3][3] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhouz_l)); 
  q_l[3][4] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(E_l)); 
  q_l[3][5] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Bx_l)); 
  q_l[3][6] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(By_l)); 
  q_l[3][7] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Bz_l)); 
  q_l[3][8] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(psi_l)); 
  q_r[3][0] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rho_r)); 
  q_r[3][1] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhoux_r)); 
  q_r[3][2] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhouy_r)); 
  q_r[3][3] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhouz_r)); 
  q_r[3][4] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(E_r)); 
  q_r[3][5] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Bx_r)); 
  q_r[3][6] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(By_r)); 
  q_r[3][7] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Bz_r)); 
  q_r[3][8] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(psi_r)); 
  gkyl_mhd_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_l[3], q_l_local[3]); 
  gkyl_mhd_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_r[3], q_r_local[3]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local[3], q_l_local[3]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local[3], q_r_local[3]); 

  smax[0] = gkyl_mhd_frame_numerical_flux(par->waves, par->num_waves, par->divb, par->gas_gamma, par->ch, frame[0].lenr, q_l_local[0], q_r_local[0], fhat_local[0]); 
  smax[1] = gkyl_mhd_frame_numerical_flux(par->waves, par->num_waves, par->divb, par->gas_gamma, par->ch, frame[1].lenr, q_l_local[1], q_r_local[1], fhat_local[1]); 
  smax[2] = gkyl_mhd_frame_numerical_flux(par->waves, par->num_waves, par->divb, par->gas_gamma, par->ch, frame[2].lenr, q_l_local[2], q_r_local[2], fhat_local[2]); 
  smax[3] = gkyl_mhd_frame_numerical_flux(par->waves, par->num_waves, par->divb, par->gas_gamma, par->ch, frame[3].lenr, q_l_local[3], q_r_local[3], fhat_local[3]); 

  double rate = 0.0; 
  gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local[0], fhat_local[0]); 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*smax[0]); 
  flux_rho_quad[0] = fhat[0][0]; 
  flux_rhoux_quad[0] = fhat[0][1]; 
  flux_rhouy_quad[0] = fhat[0][2]; 
  flux_rhouz_quad[0] = fhat[0][3]; 
  flux_E_quad[0] = fhat[0][4]; 
  flux_Bx_quad[0] = fhat[0][5]; 
  flux_By_quad[0] = fhat[0][6]; 
  flux_Bz_quad[0] = fhat[0][7]; 
  flux_psi_quad[0] = fhat[0][8]; 

  gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local[1], fhat_local[1]); 
  gkyl_gr_metric_point_recip_triple(frame[1].norm, frame[1].tau1, frame[1].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[1], fhat[1]); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*smax[1]); 
  flux_rho_quad[1] = fhat[1][0]; 
  flux_rhoux_quad[1] = fhat[1][1]; 
  flux_rhouy_quad[1] = fhat[1][2]; 
  flux_rhouz_quad[1] = fhat[1][3]; 
  flux_E_quad[1] = fhat[1][4]; 
  flux_Bx_quad[1] = fhat[1][5]; 
  flux_By_quad[1] = fhat[1][6]; 
  flux_Bz_quad[1] = fhat[1][7]; 
  flux_psi_quad[1] = fhat[1][8]; 

  gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local[2], fhat_local[2]); 
  gkyl_gr_metric_point_recip_triple(frame[2].norm, frame[2].tau1, frame[2].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[2], fhat[2]); 
  rate = fmax(rate, fmax(map[2].rjac[0], map[2].rjac[1])*smax[2]); 
  flux_rho_quad[2] = fhat[2][0]; 
  flux_rhoux_quad[2] = fhat[2][1]; 
  flux_rhouy_quad[2] = fhat[2][2]; 
  flux_rhouz_quad[2] = fhat[2][3]; 
  flux_E_quad[2] = fhat[2][4]; 
  flux_Bx_quad[2] = fhat[2][5]; 
  flux_By_quad[2] = fhat[2][6]; 
  flux_Bz_quad[2] = fhat[2][7]; 
  flux_psi_quad[2] = fhat[2][8]; 

  gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local[3], fhat_local[3]); 
  gkyl_gr_metric_point_recip_triple(frame[3].norm, frame[3].tau1, frame[3].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[3], fhat[3]); 
  rate = fmax(rate, fmax(map[3].rjac[0], map[3].rjac[1])*smax[3]); 
  flux_rho_quad[3] = fhat[3][0]; 
  flux_rhoux_quad[3] = fhat[3][1]; 
  flux_rhouy_quad[3] = fhat[3][2]; 
  flux_rhouz_quad[3] = fhat[3][3]; 
  flux_E_quad[3] = fhat[3][4]; 
  flux_Bx_quad[3] = fhat[3][5]; 
  flux_By_quad[3] = fhat[3][6]; 
  flux_Bz_quad[3] = fhat[3][7]; 
  flux_psi_quad[3] = fhat[3][8]; 

  ser_3x_p1_upwind_quad_to_modal(flux_rho_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhoux_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_E_quad, &flux[16]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Bx_quad, &flux[20]); 
  ser_3x_p1_upwind_quad_to_modal(flux_By_quad, &flux[24]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Bz_quad, &flux[28]); 
  ser_3x_p1_upwind_quad_to_modal(flux_psi_quad, &flux[32]); 

  return 3.0*rate/dx[2]; 
} 
