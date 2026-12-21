#include <gkyl_gr_mhd_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx3_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double gr_mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver (enum gkyl_wv_sr_mhd_rp), divergence scheme, equation of state
  //             and speed c_h of the GLM correction of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (orthonormal triple with the index up, lenr and shift times the area element
  //             of the face and sqrt(gamma)).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], Fluid state in the cells
  //             left/right of the interface (momentum with the index down, field with the
  //             index up, in the basis of the chart).
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_D, F_Sx, F_Sy, F_Sz, F_tau, F_Bx, F_By, F_Bz, F_psi], 4 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[8]; 
  const double *Sy_l = &fluid_l[16]; 
  const double *Sz_l = &fluid_l[24]; 
  const double *tau_l = &fluid_l[32]; 
  const double *Bx_l = &fluid_l[40]; 
  const double *By_l = &fluid_l[48]; 
  const double *Bz_l = &fluid_l[56]; 
  const double *psi_l = &fluid_l[64]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[8]; 
  const double *Sy_r = &fluid_r[16]; 
  const double *Sz_r = &fluid_r[24]; 
  const double *tau_r = &fluid_r[32]; 
  const double *Bx_r = &fluid_r[40]; 
  const double *By_r = &fluid_r[48]; 
  const double *Bz_r = &fluid_r[56]; 
  const double *psi_r = &fluid_r[64]; 

  double q_l[4][9] = {{0.0}}; 
  double q_r[4][9] = {{0.0}}; 
  double fhat[4][9] = {{0.0}}; 
  double flux_D_quad[4] = {0.0}; 
  double flux_Sx_quad[4] = {0.0}; 
  double flux_Sy_quad[4] = {0.0}; 
  double flux_Sz_quad[4] = {0.0}; 
  double flux_tau_quad[4] = {0.0}; 
  double flux_Bx_quad[4] = {0.0}; 
  double flux_By_quad[4] = {0.0}; 
  double flux_Bz_quad[4] = {0.0}; 
  double flux_psi_quad[4] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(D_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sx_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Sz_l)); 
  q_l[0][4] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(tau_l)); 
  q_l[0][5] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Bx_l)); 
  q_l[0][6] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(By_l)); 
  q_l[0][7] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Bz_l)); 
  q_l[0][8] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(psi_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(D_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sx_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Sz_r)); 
  q_r[0][4] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(tau_r)); 
  q_r[0][5] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Bx_r)); 
  q_r[0][6] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(By_r)); 
  q_r[0][7] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Bz_r)); 
  q_r[0][8] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(psi_r)); 

  q_l[1][0] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(D_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sx_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Sz_l)); 
  q_l[1][4] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(tau_l)); 
  q_l[1][5] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Bx_l)); 
  q_l[1][6] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(By_l)); 
  q_l[1][7] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Bz_l)); 
  q_l[1][8] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(psi_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(D_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sx_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Sz_r)); 
  q_r[1][4] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(tau_r)); 
  q_r[1][5] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Bx_r)); 
  q_r[1][6] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(By_r)); 
  q_r[1][7] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Bz_r)); 
  q_r[1][8] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(psi_r)); 

  q_l[2][0] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(D_l)); 
  q_l[2][1] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sx_l)); 
  q_l[2][2] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sy_l)); 
  q_l[2][3] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Sz_l)); 
  q_l[2][4] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(tau_l)); 
  q_l[2][5] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Bx_l)); 
  q_l[2][6] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(By_l)); 
  q_l[2][7] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Bz_l)); 
  q_l[2][8] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(psi_l)); 
  q_r[2][0] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(D_r)); 
  q_r[2][1] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sx_r)); 
  q_r[2][2] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sy_r)); 
  q_r[2][3] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Sz_r)); 
  q_r[2][4] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(tau_r)); 
  q_r[2][5] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Bx_r)); 
  q_r[2][6] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(By_r)); 
  q_r[2][7] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Bz_r)); 
  q_r[2][8] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(psi_r)); 

  q_l[3][0] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(D_l)); 
  q_l[3][1] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sx_l)); 
  q_l[3][2] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sy_l)); 
  q_l[3][3] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Sz_l)); 
  q_l[3][4] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(tau_l)); 
  q_l[3][5] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Bx_l)); 
  q_l[3][6] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(By_l)); 
  q_l[3][7] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Bz_l)); 
  q_l[3][8] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(psi_l)); 
  q_r[3][0] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(D_r)); 
  q_r[3][1] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sx_r)); 
  q_r[3][2] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sy_r)); 
  q_r[3][3] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Sz_r)); 
  q_r[3][4] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(tau_r)); 
  q_r[3][5] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Bx_r)); 
  q_r[3][6] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(By_r)); 
  q_r[3][7] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Bz_r)); 
  q_r[3][8] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(psi_r)); 

  const enum gkyl_wv_sr_mhd_rp rp_type = (enum gkyl_wv_sr_mhd_rp)par->rp_type; 
  double rate = 0.0; 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*gr_mhd_node_face_flux(rp_type, par->divb, &par->eos, par->ch, &frame[0], q_l[0], q_r[0], fhat[0])); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*gr_mhd_node_face_flux(rp_type, par->divb, &par->eos, par->ch, &frame[1], q_l[1], q_r[1], fhat[1])); 
  rate = fmax(rate, fmax(map[2].rjac[0], map[2].rjac[1])*gr_mhd_node_face_flux(rp_type, par->divb, &par->eos, par->ch, &frame[2], q_l[2], q_r[2], fhat[2])); 
  rate = fmax(rate, fmax(map[3].rjac[0], map[3].rjac[1])*gr_mhd_node_face_flux(rp_type, par->divb, &par->eos, par->ch, &frame[3], q_l[3], q_r[3], fhat[3])); 

  flux_D_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 
  flux_tau_quad[0] = fhat[0][4]; 
  flux_Bx_quad[0] = fhat[0][5]; 
  flux_By_quad[0] = fhat[0][6]; 
  flux_Bz_quad[0] = fhat[0][7]; 
  flux_psi_quad[0] = fhat[0][8]; 
  flux_D_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 
  flux_tau_quad[1] = fhat[1][4]; 
  flux_Bx_quad[1] = fhat[1][5]; 
  flux_By_quad[1] = fhat[1][6]; 
  flux_Bz_quad[1] = fhat[1][7]; 
  flux_psi_quad[1] = fhat[1][8]; 
  flux_D_quad[2] = fhat[2][0]; 
  flux_Sx_quad[2] = fhat[2][1]; 
  flux_Sy_quad[2] = fhat[2][2]; 
  flux_Sz_quad[2] = fhat[2][3]; 
  flux_tau_quad[2] = fhat[2][4]; 
  flux_Bx_quad[2] = fhat[2][5]; 
  flux_By_quad[2] = fhat[2][6]; 
  flux_Bz_quad[2] = fhat[2][7]; 
  flux_psi_quad[2] = fhat[2][8]; 
  flux_D_quad[3] = fhat[3][0]; 
  flux_Sx_quad[3] = fhat[3][1]; 
  flux_Sy_quad[3] = fhat[3][2]; 
  flux_Sz_quad[3] = fhat[3][3]; 
  flux_tau_quad[3] = fhat[3][4]; 
  flux_Bx_quad[3] = fhat[3][5]; 
  flux_By_quad[3] = fhat[3][6]; 
  flux_Bz_quad[3] = fhat[3][7]; 
  flux_psi_quad[3] = fhat[3][8]; 

  ser_3x_p1_upwind_quad_to_modal(flux_D_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_tau_quad, &flux[16]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Bx_quad, &flux[20]); 
  ser_3x_p1_upwind_quad_to_modal(flux_By_quad, &flux[24]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Bz_quad, &flux[28]); 
  ser_3x_p1_upwind_quad_to_modal(flux_psi_quad, &flux[32]); 

  return 3.0*rate/dx[2]; 
} 
