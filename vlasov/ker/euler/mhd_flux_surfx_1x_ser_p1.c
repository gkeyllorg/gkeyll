#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH double mhd_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, 
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver, equation of state, divergence scheme and speed c_h of the GLM
  //             correction of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_E, F_Bx, F_By, F_Bz, F_psi], 1 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[2]; 
  const double *rhouy_l = &fluid_l[4]; 
  const double *rhouz_l = &fluid_l[6]; 
  const double *E_l = &fluid_l[8]; 
  const double *Bx_l = &fluid_l[10]; 
  const double *By_l = &fluid_l[12]; 
  const double *Bz_l = &fluid_l[14]; 
  const double *psi_l = &fluid_l[16]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[2]; 
  const double *rhouy_r = &fluid_r[4]; 
  const double *rhouz_r = &fluid_r[6]; 
  const double *E_r = &fluid_r[8]; 
  const double *Bx_r = &fluid_r[10]; 
  const double *By_r = &fluid_r[12]; 
  const double *Bz_r = &fluid_r[14]; 
  const double *psi_r = &fluid_r[16]; 

  double q_l[1][9] = {{0.0}}; 
  double q_l_local[1][9] = {{0.0}}; 
  double q_r[1][9] = {{0.0}}; 
  double q_r_local[1][9] = {{0.0}}; 
  double fhat_local[1][9] = {{0.0}}; 
  double fhat[1][9] = {{0.0}}; 
  const double lenr = geom->lenr[0]; 

  q_l[0][0] = 1.224744871391589*rho_l[1]+0.7071067811865475*rho_l[0]; 
  q_l[0][1] = 1.224744871391589*rhoux_l[1]+0.7071067811865475*rhoux_l[0]; 
  q_l[0][2] = 1.224744871391589*rhouy_l[1]+0.7071067811865475*rhouy_l[0]; 
  q_l[0][3] = 1.224744871391589*rhouz_l[1]+0.7071067811865475*rhouz_l[0]; 
  q_l[0][4] = 1.224744871391589*E_l[1]+0.7071067811865475*E_l[0]; 
  q_l[0][5] = 1.224744871391589*Bx_l[1]+0.7071067811865475*Bx_l[0]; 
  q_l[0][6] = 1.224744871391589*By_l[1]+0.7071067811865475*By_l[0]; 
  q_l[0][7] = 1.224744871391589*Bz_l[1]+0.7071067811865475*Bz_l[0]; 
  q_l[0][8] = 1.224744871391589*psi_l[1]+0.7071067811865475*psi_l[0]; 
  q_r[0][0] = 0.7071067811865475*rho_r[0]-1.224744871391589*rho_r[1]; 
  q_r[0][1] = 0.7071067811865475*rhoux_r[0]-1.224744871391589*rhoux_r[1]; 
  q_r[0][2] = 0.7071067811865475*rhouy_r[0]-1.224744871391589*rhouy_r[1]; 
  q_r[0][3] = 0.7071067811865475*rhouz_r[0]-1.224744871391589*rhouz_r[1]; 
  q_r[0][4] = 0.7071067811865475*E_r[0]-1.224744871391589*E_r[1]; 
  q_r[0][5] = 0.7071067811865475*Bx_r[0]-1.224744871391589*Bx_r[1]; 
  q_r[0][6] = 0.7071067811865475*By_r[0]-1.224744871391589*By_r[1]; 
  q_r[0][7] = 0.7071067811865475*Bz_r[0]-1.224744871391589*Bz_r[1]; 
  q_r[0][8] = 0.7071067811865475*psi_r[0]-1.224744871391589*psi_r[1]; 
  gkyl_mhd_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_l[0], q_l_local[0]); 
  gkyl_mhd_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_r[0], q_r_local[0]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local[0], q_l_local[0]); 
  gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local[0], q_r_local[0]); 

  double amax = 0.0; 
  amax = fmax(amax, gkyl_mhd_frame_numerical_flux((enum gkyl_wv_mhd_rp) par->rp_type, par->divb, par->gas_gamma, par->ch, lenr, q_l_local[0], q_r_local[0], fhat_local[0])); 

  gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local[0], fhat_local[0]); 
  gkyl_mhd_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 
  flux[5] = fhat[0][5]; 
  flux[6] = fhat[0][6]; 
  flux[7] = fhat[0][7]; 
  flux[8] = fhat[0][8]; 

  const double jacob_pos_min = fmin(jacob_pos_l[0], jacob_pos_r[0]); 
  return 3.0*amax/(dx[0]*jacob_pos_min); 
} 
