#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx,
    const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom,
    const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [rho, rho ux, rho uy, rho uz, energy], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 1 modes each).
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
  double amdq_local[1][5] = {{0.0}}; 
  double apdq_local[1][5] = {{0.0}}; 
  double fhat_local[1][5] = {{0.0}}; 
  double fhat[1][5] = {{0.0}}; 
  double lenr = geom->lenr[0]; 

  q_l[0][0] = 1.224744871391589*rho_l[1]+0.7071067811865475*rho_l[0]; 
  q_l[0][1] = 1.224744871391589*rhoux_l[1]+0.7071067811865475*rhoux_l[0]; 
  q_l[0][2] = 1.224744871391589*rhouy_l[1]+0.7071067811865475*rhouy_l[0]; 
  q_l[0][3] = 1.224744871391589*rhouz_l[1]+0.7071067811865475*rhouz_l[0]; 
  q_l[0][4] = 1.224744871391589*energy_l[1]+0.7071067811865475*energy_l[0]; 
  q_r[0][0] = 0.7071067811865475*rho_r[0]-1.224744871391589*rho_r[1]; 
  q_r[0][1] = 0.7071067811865475*rhoux_r[0]-1.224744871391589*rhoux_r[1]; 
  q_r[0][2] = 0.7071067811865475*rhouy_r[0]-1.224744871391589*rhouy_r[1]; 
  q_r[0][3] = 0.7071067811865475*rhouz_r[0]-1.224744871391589*rhouz_r[1]; 
  q_r[0][4] = 0.7071067811865475*energy_r[0]-1.224744871391589*energy_r[1]; 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_l[0], q_l_local[0]); 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_r[0], q_r_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    delta[0][i] = q_r_local[0][i] - q_l_local[0][i]; 
  } 

  double amax = 0.0; 
  for (int n = 0; n < 1; ++n) { 
    amax = fmax(amax, gkyl_euler_frame_waves(par->rp_type, par->gas_gamma, delta[n], q_l_local[n], q_r_local[n], waves[n], speeds[n])); 
  } 

  const int num_waves = gkyl_euler_frame_num_waves(par->rp_type); 
  for (int n = 0; n < 1; ++n) { 
    for (int i = 0; i < num_waves; ++i) { 
      speeds[n][i] *= lenr; 
    } 
    gkyl_euler_frame_qfluct(num_waves, waves[n], speeds[n], amdq_local[n], apdq_local[n]); 
  } 

  gkyl_euler_frame_flux(par->gas_gamma, q_l_local[0], fhat_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] = lenr*fhat_local[0][i] + amdq_local[0][i]; 
  } 
  gkyl_euler_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 

  const double jacob_pos_min = fmin(jacob_pos_l[0], jacob_pos_r[0]); 
  return 3.0*lenr*amax/(dx[0]*jacob_pos_min); 
} 
