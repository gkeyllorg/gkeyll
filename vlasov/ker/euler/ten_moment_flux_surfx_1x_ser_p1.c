#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH double ten_moment_flux_surfx_1x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const double *jacob_pos_l, 
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz],
  //             Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //             1 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[2]; 
  const double *rhouy_l = &fluid_l[4]; 
  const double *rhouz_l = &fluid_l[6]; 
  const double *Pxx_l = &fluid_l[8]; 
  const double *Pxy_l = &fluid_l[10]; 
  const double *Pxz_l = &fluid_l[12]; 
  const double *Pyy_l = &fluid_l[14]; 
  const double *Pyz_l = &fluid_l[16]; 
  const double *Pzz_l = &fluid_l[18]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[2]; 
  const double *rhouy_r = &fluid_r[4]; 
  const double *rhouz_r = &fluid_r[6]; 
  const double *Pxx_r = &fluid_r[8]; 
  const double *Pxy_r = &fluid_r[10]; 
  const double *Pxz_r = &fluid_r[12]; 
  const double *Pyy_r = &fluid_r[14]; 
  const double *Pyz_r = &fluid_r[16]; 
  const double *Pzz_r = &fluid_r[18]; 

  double q_l[1][10] = {{0.0}}; 
  double q_l_local[1][10] = {{0.0}}; 
  double q_r[1][10] = {{0.0}}; 
  double q_r_local[1][10] = {{0.0}}; 
  double fhat_local[1][10] = {{0.0}}; 
  double fhat[1][10] = {{0.0}}; 
  const double lenr = geom->lenr[0]; 

  q_l[0][0] = 1.224744871391589*rho_l[1]+0.7071067811865475*rho_l[0]; 
  q_l[0][1] = 1.224744871391589*rhoux_l[1]+0.7071067811865475*rhoux_l[0]; 
  q_l[0][2] = 1.224744871391589*rhouy_l[1]+0.7071067811865475*rhouy_l[0]; 
  q_l[0][3] = 1.224744871391589*rhouz_l[1]+0.7071067811865475*rhouz_l[0]; 
  q_l[0][4] = 1.224744871391589*Pxx_l[1]+0.7071067811865475*Pxx_l[0]; 
  q_l[0][5] = 1.224744871391589*Pxy_l[1]+0.7071067811865475*Pxy_l[0]; 
  q_l[0][6] = 1.224744871391589*Pxz_l[1]+0.7071067811865475*Pxz_l[0]; 
  q_l[0][7] = 1.224744871391589*Pyy_l[1]+0.7071067811865475*Pyy_l[0]; 
  q_l[0][8] = 1.224744871391589*Pyz_l[1]+0.7071067811865475*Pyz_l[0]; 
  q_l[0][9] = 1.224744871391589*Pzz_l[1]+0.7071067811865475*Pzz_l[0]; 
  q_r[0][0] = 0.7071067811865475*rho_r[0]-1.224744871391589*rho_r[1]; 
  q_r[0][1] = 0.7071067811865475*rhoux_r[0]-1.224744871391589*rhoux_r[1]; 
  q_r[0][2] = 0.7071067811865475*rhouy_r[0]-1.224744871391589*rhouy_r[1]; 
  q_r[0][3] = 0.7071067811865475*rhouz_r[0]-1.224744871391589*rhouz_r[1]; 
  q_r[0][4] = 0.7071067811865475*Pxx_r[0]-1.224744871391589*Pxx_r[1]; 
  q_r[0][5] = 0.7071067811865475*Pxy_r[0]-1.224744871391589*Pxy_r[1]; 
  q_r[0][6] = 0.7071067811865475*Pxz_r[0]-1.224744871391589*Pxz_r[1]; 
  q_r[0][7] = 0.7071067811865475*Pyy_r[0]-1.224744871391589*Pyy_r[1]; 
  q_r[0][8] = 0.7071067811865475*Pyz_r[0]-1.224744871391589*Pyz_r[1]; 
  q_r[0][9] = 0.7071067811865475*Pzz_r[0]-1.224744871391589*Pzz_r[1]; 
  gkyl_ten_moment_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_l[0], q_l_local[0]); 
  gkyl_ten_moment_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q_r[0], q_r_local[0]); 

  double amax = 0.0; 
  amax = fmax(amax, gkyl_ten_moment_frame_numerical_flux((enum gkyl_wv_ten_moment_rp) par->rp_type, lenr, q_l_local[0], q_r_local[0], fhat_local[0])); 

  gkyl_ten_moment_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 
  flux[5] = fhat[0][5]; 
  flux[6] = fhat[0][6]; 
  flux[7] = fhat[0][7]; 
  flux[8] = fhat[0][8]; 
  flux[9] = fhat[0][9]; 

  const double jacob_pos_min = fmin(jacob_pos_l[0], jacob_pos_r[0]); 
  return 3.0*amax/(dx[0]*jacob_pos_min); 
} 
