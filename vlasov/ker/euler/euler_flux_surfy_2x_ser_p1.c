#include <gkyl_euler_kernels.h> 
#include <gkyl_basis_ser_2x_p1_surfx2_eval_quad.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double euler_flux_surfy_2x_ser_p1(const gkyl_euler_inp *par, const double *dx,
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
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 2 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[4]; 
  const double *rhouy_l = &fluid_l[8]; 
  const double *rhouz_l = &fluid_l[12]; 
  const double *energy_l = &fluid_l[16]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[4]; 
  const double *rhouy_r = &fluid_r[8]; 
  const double *rhouz_r = &fluid_r[12]; 
  const double *energy_r = &fluid_r[16]; 

  double q_l[2][5] = {{0.0}}; 
  double q_l_local[2][5] = {{0.0}}; 
  double q_r[2][5] = {{0.0}}; 
  double q_r_local[2][5] = {{0.0}}; 
  double delta[2][5] = {{0.0}}; 
  double waves[2][15] = {{0.0}}; 
  double speeds[2][3] = {{0.0}}; 
  double amdq_local[2][5] = {{0.0}}; 
  double apdq_local[2][5] = {{0.0}}; 
  double fhat_local[2][5] = {{0.0}}; 
  double fhat[2][5] = {{0.0}}; 
  double lenr = geom->lenr[1]; 
  double flux_rho_quad[2] = {0.0}; 
  double flux_rhoux_quad[2] = {0.0}; 
  double flux_rhouy_quad[2] = {0.0}; 
  double flux_rhouz_quad[2] = {0.0}; 
  double flux_energy_quad[2] = {0.0}; 

  q_l[0][0] = ser_2x_p1_surfx2_eval_quad_node_0_r(rho_l); 
  q_l[0][1] = ser_2x_p1_surfx2_eval_quad_node_0_r(rhoux_l); 
  q_l[0][2] = ser_2x_p1_surfx2_eval_quad_node_0_r(rhouy_l); 
  q_l[0][3] = ser_2x_p1_surfx2_eval_quad_node_0_r(rhouz_l); 
  q_l[0][4] = ser_2x_p1_surfx2_eval_quad_node_0_r(energy_l); 
  q_r[0][0] = ser_2x_p1_surfx2_eval_quad_node_0_l(rho_r); 
  q_r[0][1] = ser_2x_p1_surfx2_eval_quad_node_0_l(rhoux_r); 
  q_r[0][2] = ser_2x_p1_surfx2_eval_quad_node_0_l(rhouy_r); 
  q_r[0][3] = ser_2x_p1_surfx2_eval_quad_node_0_l(rhouz_r); 
  q_r[0][4] = ser_2x_p1_surfx2_eval_quad_node_0_l(energy_r); 
  gkyl_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[0], q_l_local[0]); 
  gkyl_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[0], q_r_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    delta[0][i] = q_r_local[0][i] - q_l_local[0][i]; 
  } 

  q_l[1][0] = ser_2x_p1_surfx2_eval_quad_node_1_r(rho_l); 
  q_l[1][1] = ser_2x_p1_surfx2_eval_quad_node_1_r(rhoux_l); 
  q_l[1][2] = ser_2x_p1_surfx2_eval_quad_node_1_r(rhouy_l); 
  q_l[1][3] = ser_2x_p1_surfx2_eval_quad_node_1_r(rhouz_l); 
  q_l[1][4] = ser_2x_p1_surfx2_eval_quad_node_1_r(energy_l); 
  q_r[1][0] = ser_2x_p1_surfx2_eval_quad_node_1_l(rho_r); 
  q_r[1][1] = ser_2x_p1_surfx2_eval_quad_node_1_l(rhoux_r); 
  q_r[1][2] = ser_2x_p1_surfx2_eval_quad_node_1_l(rhouy_r); 
  q_r[1][3] = ser_2x_p1_surfx2_eval_quad_node_1_l(rhouz_r); 
  q_r[1][4] = ser_2x_p1_surfx2_eval_quad_node_1_l(energy_r); 
  gkyl_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[1], q_l_local[1]); 
  gkyl_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[1], q_r_local[1]); 
  for (int i = 0; i < 5; ++i) { 
    delta[1][i] = q_r_local[1][i] - q_l_local[1][i]; 
  } 

  double amax = 0.0; 
  for (int n = 0; n < 2; ++n) { 
    amax = fmax(amax, gkyl_euler_frame_waves(par->rp_type, par->gas_gamma, delta[n], q_l_local[n], q_r_local[n], waves[n], speeds[n])); 
  } 

  const int num_waves = gkyl_euler_frame_num_waves(par->rp_type); 
  for (int n = 0; n < 2; ++n) { 
    for (int i = 0; i < num_waves; ++i) { 
      speeds[n][i] *= lenr; 
    } 
    gkyl_euler_frame_qfluct(num_waves, waves[n], speeds[n], amdq_local[n], apdq_local[n]); 
  } 

  gkyl_euler_frame_flux(par->gas_gamma, q_l_local[0], fhat_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] = lenr*fhat_local[0][i] + amdq_local[0][i]; 
  } 
  gkyl_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[0], fhat[0]); 
  flux_rho_quad[0] = fhat[0][0]; 
  flux_rhoux_quad[0] = fhat[0][1]; 
  flux_rhouy_quad[0] = fhat[0][2]; 
  flux_rhouz_quad[0] = fhat[0][3]; 
  flux_energy_quad[0] = fhat[0][4]; 

  gkyl_euler_frame_flux(par->gas_gamma, q_l_local[1], fhat_local[1]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[1][i] = lenr*fhat_local[1][i] + amdq_local[1][i]; 
  } 
  gkyl_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[1], fhat[1]); 
  flux_rho_quad[1] = fhat[1][0]; 
  flux_rhoux_quad[1] = fhat[1][1]; 
  flux_rhouy_quad[1] = fhat[1][2]; 
  flux_rhouz_quad[1] = fhat[1][3]; 
  flux_energy_quad[1] = fhat[1][4]; 

  ser_2x_p1_upwind_quad_to_modal(flux_rho_quad, &flux[0]); 
  ser_2x_p1_upwind_quad_to_modal(flux_rhoux_quad, &flux[2]); 
  ser_2x_p1_upwind_quad_to_modal(flux_rhouy_quad, &flux[4]); 
  ser_2x_p1_upwind_quad_to_modal(flux_rhouz_quad, &flux[6]); 
  ser_2x_p1_upwind_quad_to_modal(flux_energy_quad, &flux[8]); 

  const double jacob_pos_min = fmin(jacob_pos_l[2], jacob_pos_r[2]); 
  return 3.0*lenr*amax/(dx[1]*jacob_pos_min); 
} 
