#include <gkyl_iso_euler_kernels.h> 
#include <gkyl_wv_iso_euler_priv.h> 
GKYL_CU_DH void iso_euler_flux_surfx_1x_ser_p3(const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom,
    const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // wv_eqn:     Wave equation: the Riemann solver for the flux at the interface.
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [rho, rho ux, rho uy, rho uz], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz], 1 modes each).

  const double vt = container_of(wv_eqn, struct wv_iso_euler, eqn)->vt; 

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[4]; 
  const double *rhouy_l = &fluid_l[8]; 
  const double *rhouz_l = &fluid_l[12]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[4]; 
  const double *rhouy_r = &fluid_r[8]; 
  const double *rhouz_r = &fluid_r[12]; 

  double q_l[1][4] = {{0.0}}; 
  double q_l_local[1][4] = {{0.0}}; 
  double q_r[1][4] = {{0.0}}; 
  double q_r_local[1][4] = {{0.0}}; 
  double delta[1][4] = {{0.0}}; 
  double waves[1][12] = {{0.0}}; 
  double speeds[1][3] = {{0.0}}; 
  double amdq_local[1][4] = {{0.0}}; 
  double apdq_local[1][4] = {{0.0}}; 
  double fhat_local[1][4] = {{0.0}}; 
  double fhat[1][4] = {{0.0}}; 
  double lenr = geom->lenr[0]; 

  q_l[0][0] = 1.8708286933869707*rho_l[3]+1.5811388300841895*rho_l[2]+1.224744871391589*rho_l[1]+0.7071067811865475*rho_l[0]; 
  q_l[0][1] = 1.8708286933869707*rhoux_l[3]+1.5811388300841895*rhoux_l[2]+1.224744871391589*rhoux_l[1]+0.7071067811865475*rhoux_l[0]; 
  q_l[0][2] = 1.8708286933869707*rhouy_l[3]+1.5811388300841895*rhouy_l[2]+1.224744871391589*rhouy_l[1]+0.7071067811865475*rhouy_l[0]; 
  q_l[0][3] = 1.8708286933869707*rhouz_l[3]+1.5811388300841895*rhouz_l[2]+1.224744871391589*rhouz_l[1]+0.7071067811865475*rhouz_l[0]; 
  q_r[0][0] = -(1.8708286933869707*rho_r[3])+1.5811388300841895*rho_r[2]-1.224744871391589*rho_r[1]+0.7071067811865475*rho_r[0]; 
  q_r[0][1] = -(1.8708286933869707*rhoux_r[3])+1.5811388300841895*rhoux_r[2]-1.224744871391589*rhoux_r[1]+0.7071067811865475*rhoux_r[0]; 
  q_r[0][2] = -(1.8708286933869707*rhouy_r[3])+1.5811388300841895*rhouy_r[2]-1.224744871391589*rhouy_r[1]+0.7071067811865475*rhouy_r[0]; 
  q_r[0][3] = -(1.8708286933869707*rhouz_r[3])+1.5811388300841895*rhouz_r[2]-1.224744871391589*rhouz_r[1]+0.7071067811865475*rhouz_r[0]; 
  iso_euler_rot_to_local(wv_eqn, geom->tau1[0], geom->tau2[0], geom->norm[0], q_l[0], q_l_local[0]); 
  iso_euler_rot_to_local(wv_eqn, geom->tau1[0], geom->tau2[0], geom->norm[0], q_r[0], q_r_local[0]); 
  for (int i = 0; i < 4; ++i) { 
    delta[0][i] = q_r_local[0][i] - q_l_local[0][i]; 
  } 

  gkyl_wv_eqn_waves(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, delta[0], q_l_local[0], q_r_local[0], 1.0, 1.0, waves[0], speeds[0]); 

  for (int i = 0; i < 3; ++i) { 
    speeds[0][i] *= lenr; 
  } 
  gkyl_wv_eqn_qfluct(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, q_l_local[0], q_r_local[0], 1.0, 1.0, waves[0], speeds[0], amdq_local[0], apdq_local[0]); 

  iso_euler_flux(vt, q_l_local[0], fhat_local[0]); 
  for (int i = 0; i < 4; ++i) { 
    fhat_local[0][i] = lenr*fhat_local[0][i] + amdq_local[0][i]; 
  } 
  iso_euler_rot_to_global(wv_eqn, geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 

} 
