#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfx_1x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2, and lenr, the area
  //             element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [E, S_x, S_y, S_z], Fluid state in the cells left/right of the
  //             interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_E, F_Sx, F_Sy, F_Sz], 1 modes each).
  // Returns the CFL rate of the interface.

  const double *E_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[2]; 
  const double *Sy_l = &fluid_l[4]; 
  const double *Sz_l = &fluid_l[6]; 

  const double *E_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[2]; 
  const double *Sy_r = &fluid_r[4]; 
  const double *Sz_r = &fluid_r[6]; 

  double q_l[1][4] = {{0.0}}; 
  double q_l_local[1][4] = {{0.0}}; 
  double q_r[1][4] = {{0.0}}; 
  double q_r_local[1][4] = {{0.0}}; 
  double smax[1] = {0.0}; 
  double fhat_local[1][4] = {{0.0}}; 
  double fhat[1][4] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 

  q_l[0][0] = map[0].rjac[0]*(1.224744871391589*E_l[1]+0.7071067811865475*E_l[0]); 
  q_l[0][1] = map[0].rjac[0]*(1.224744871391589*Sx_l[1]+0.7071067811865475*Sx_l[0]); 
  q_l[0][2] = map[0].rjac[0]*(1.224744871391589*Sy_l[1]+0.7071067811865475*Sy_l[0]); 
  q_l[0][3] = map[0].rjac[0]*(1.224744871391589*Sz_l[1]+0.7071067811865475*Sz_l[0]); 
  q_r[0][0] = map[0].rjac[1]*(0.7071067811865475*E_r[0]-1.224744871391589*E_r[1]); 
  q_r[0][1] = map[0].rjac[1]*(0.7071067811865475*Sx_r[0]-1.224744871391589*Sx_r[1]); 
  q_r[0][2] = map[0].rjac[1]*(0.7071067811865475*Sy_r[0]-1.224744871391589*Sy_r[1]); 
  q_r[0][3] = map[0].rjac[1]*(0.7071067811865475*Sz_r[0]-1.224744871391589*Sz_r[1]); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  sr_ultra_rel_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  smax[0] = par->numerical_flux(par->gas_gamma, q_l_local[0], q_r_local[0], fhat_local[0]); 

  double rate = 0.0; 
  for (int i = 0; i < 4; ++i) { 
    fhat_local[0][i] *= frame[0].lenr; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  sr_ultra_rel_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*frame[0].lenr*smax[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 

  return 3.0*rate/dx[0]; 
} 
