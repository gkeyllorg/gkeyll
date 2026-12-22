#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH double sr_mhd_flux_surfx_1x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver, equation of state, divergence scheme and speed c_h of the GLM
  //             correction of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2, and lenr, the area
  //             element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi], Fluid state in the cells
  //             left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_D, F_Sx, F_Sy, F_Sz, F_tau, F_Bx, F_By, F_Bz, F_psi], 1 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[2]; 
  const double *Sy_l = &fluid_l[4]; 
  const double *Sz_l = &fluid_l[6]; 
  const double *tau_l = &fluid_l[8]; 
  const double *Bx_l = &fluid_l[10]; 
  const double *By_l = &fluid_l[12]; 
  const double *Bz_l = &fluid_l[14]; 
  const double *psi_l = &fluid_l[16]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[2]; 
  const double *Sy_r = &fluid_r[4]; 
  const double *Sz_r = &fluid_r[6]; 
  const double *tau_r = &fluid_r[8]; 
  const double *Bx_r = &fluid_r[10]; 
  const double *By_r = &fluid_r[12]; 
  const double *Bz_r = &fluid_r[14]; 
  const double *psi_r = &fluid_r[16]; 

  double q_l[1][9] = {{0.0}}; 
  double q_l_local[1][9] = {{0.0}}; 
  double q_r[1][9] = {{0.0}}; 
  double q_r_local[1][9] = {{0.0}}; 
  double smax[1] = {0.0}; 
  double fhat_local[1][9] = {{0.0}}; 
  double fhat[1][9] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 

  q_l[0][0] = map[0].rjac[0]*(1.224744871391589*D_l[1]+0.7071067811865475*D_l[0]); 
  q_l[0][1] = map[0].rjac[0]*(1.224744871391589*Sx_l[1]+0.7071067811865475*Sx_l[0]); 
  q_l[0][2] = map[0].rjac[0]*(1.224744871391589*Sy_l[1]+0.7071067811865475*Sy_l[0]); 
  q_l[0][3] = map[0].rjac[0]*(1.224744871391589*Sz_l[1]+0.7071067811865475*Sz_l[0]); 
  q_l[0][4] = map[0].rjac[0]*(1.224744871391589*tau_l[1]+0.7071067811865475*tau_l[0]); 
  q_l[0][5] = map[0].rjac[0]*(1.224744871391589*Bx_l[1]+0.7071067811865475*Bx_l[0]); 
  q_l[0][6] = map[0].rjac[0]*(1.224744871391589*By_l[1]+0.7071067811865475*By_l[0]); 
  q_l[0][7] = map[0].rjac[0]*(1.224744871391589*Bz_l[1]+0.7071067811865475*Bz_l[0]); 
  q_l[0][8] = map[0].rjac[0]*(1.224744871391589*psi_l[1]+0.7071067811865475*psi_l[0]); 
  q_r[0][0] = map[0].rjac[1]*(0.7071067811865475*D_r[0]-1.224744871391589*D_r[1]); 
  q_r[0][1] = map[0].rjac[1]*(0.7071067811865475*Sx_r[0]-1.224744871391589*Sx_r[1]); 
  q_r[0][2] = map[0].rjac[1]*(0.7071067811865475*Sy_r[0]-1.224744871391589*Sy_r[1]); 
  q_r[0][3] = map[0].rjac[1]*(0.7071067811865475*Sz_r[0]-1.224744871391589*Sz_r[1]); 
  q_r[0][4] = map[0].rjac[1]*(0.7071067811865475*tau_r[0]-1.224744871391589*tau_r[1]); 
  q_r[0][5] = map[0].rjac[1]*(0.7071067811865475*Bx_r[0]-1.224744871391589*Bx_r[1]); 
  q_r[0][6] = map[0].rjac[1]*(0.7071067811865475*By_r[0]-1.224744871391589*By_r[1]); 
  q_r[0][7] = map[0].rjac[1]*(0.7071067811865475*Bz_r[0]-1.224744871391589*Bz_r[1]); 
  q_r[0][8] = map[0].rjac[1]*(0.7071067811865475*psi_r[0]-1.224744871391589*psi_r[1]); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gkyl_mhd_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  const struct gkyl_sr_mhd_face face0 = {.lenr = frame[0].lenr, .shift = 0.0}; 
  smax[0] = par->numerical_flux(par->divb, &par->eos, par->ch, &face0, q_l_local[0], q_r_local[0], fhat_local[0]); 

  double rate = 0.0; 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*smax[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 
  flux[5] = fhat[0][5]; 
  flux[6] = fhat[0][6]; 
  flux[7] = fhat[0][7]; 
  flux[8] = fhat[0][8]; 

  return 3.0*rate/dx[0]; 
} 
