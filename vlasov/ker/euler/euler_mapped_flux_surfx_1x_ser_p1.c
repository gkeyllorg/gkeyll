#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_mapped_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx,
    const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map,
    const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2 with the index up, and
  //             lenr, the area element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [rho, S_x, S_y, S_z, E], Fluid state in the cells left/right of the
  //             interface (momentum with the index down in the basis of the chart).
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid (5 components, 1 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[2]; 
  const double *rhouy_l = &fluid_l[4]; 
  const double *rhouz_l = &fluid_l[6]; 
  const double *energy_l = &fluid_l[8]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[2]; 
  const double *rhouy_r = &fluid_r[4]; 
  const double *rhouz_r = &fluid_r[6]; 
  const double *energy_r = &fluid_r[8]; 

  double q_l[1][5] = {{0.0}}; 
  double q_l_local[1][5] = {{0.0}}; 
  double q_r[1][5] = {{0.0}}; 
  double q_r_local[1][5] = {{0.0}}; 
  double delta[1][5] = {{0.0}}; 
  double waves[1][15] = {{0.0}}; 
  double speeds[1][3] = {{0.0}}; 
  double smax[1] = {0.0}; 
  double amdq_local[1][5] = {{0.0}}; 
  double apdq_local[1][5] = {{0.0}}; 
  double fhat_local[1][5] = {{0.0}}; 
  double fhat[1][5] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 

  q_l[0][0] = map[0].rjac[0]*(1.224744871391589*rho_l[1]+0.7071067811865475*rho_l[0]); 
  q_l[0][1] = map[0].rjac[0]*(1.224744871391589*rhoux_l[1]+0.7071067811865475*rhoux_l[0]); 
  q_l[0][2] = map[0].rjac[0]*(1.224744871391589*rhouy_l[1]+0.7071067811865475*rhouy_l[0]); 
  q_l[0][3] = map[0].rjac[0]*(1.224744871391589*rhouz_l[1]+0.7071067811865475*rhouz_l[0]); 
  q_l[0][4] = map[0].rjac[0]*(1.224744871391589*energy_l[1]+0.7071067811865475*energy_l[0]); 
  q_r[0][0] = map[0].rjac[1]*(0.7071067811865475*rho_r[0]-1.224744871391589*rho_r[1]); 
  q_r[0][1] = map[0].rjac[1]*(0.7071067811865475*rhoux_r[0]-1.224744871391589*rhoux_r[1]); 
  q_r[0][2] = map[0].rjac[1]*(0.7071067811865475*rhouy_r[0]-1.224744871391589*rhouy_r[1]); 
  q_r[0][3] = map[0].rjac[1]*(0.7071067811865475*rhouz_r[0]-1.224744871391589*rhouz_r[1]); 
  q_r[0][4] = map[0].rjac[1]*(0.7071067811865475*energy_r[0]-1.224744871391589*energy_r[1]); 
  gkyl_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gkyl_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    delta[0][i] = q_r_local[0][i] - q_l_local[0][i]; 
  } 

  for (int n = 0; n < 1; ++n) { 
    smax[n] = gkyl_euler_frame_waves(par->rp_type, par->gas_gamma, delta[n], q_l_local[n], q_r_local[n], waves[n], speeds[n]); 
  } 

  const int num_waves = gkyl_euler_frame_num_waves(par->rp_type); 
  double rate = 0.0; 
  for (int n = 0; n < 1; ++n) { 
    for (int i = 0; i < num_waves; ++i) { 
      speeds[n][i] *= frame[n].lenr; 
    } 
    gkyl_euler_frame_qfluct(num_waves, waves[n], speeds[n], amdq_local[n], apdq_local[n]); 
    rate = fmax(rate, fmax(map[n].rjac[0], map[n].rjac[1])*frame[n].lenr*smax[n]); 
  } 

  gkyl_euler_frame_flux(par->gas_gamma, q_l_local[0], fhat_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] = frame[0].lenr*fhat_local[0][i] + amdq_local[0][i]; 
  } 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  gkyl_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 

  return 3.0*rate/dx[0]; 
} 
