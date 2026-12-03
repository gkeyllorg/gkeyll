#include <gkyl_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx2_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH void euler_flux_surfy_3x_ser_p1(const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom,
    const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // wv_eqn:     Wave equation: the Riemann solver for the flux at the interface.
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [rho, rho ux, rho uy, rho uz, energy], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 4 modes each).

  const double gas_gamma = container_of(wv_eqn, struct wv_euler, eqn)->gas_gamma; 

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[8]; 
  const double *rhouy_l = &fluid_l[16]; 
  const double *rhouz_l = &fluid_l[24]; 
  const double *energy_l = &fluid_l[32]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[8]; 
  const double *rhouy_r = &fluid_r[16]; 
  const double *rhouz_r = &fluid_r[24]; 
  const double *energy_r = &fluid_r[32]; 

  double q_l[4][5] = {{0.0}}; 
  double q_l_local[4][5] = {{0.0}}; 
  double q_r[4][5] = {{0.0}}; 
  double q_r_local[4][5] = {{0.0}}; 
  double delta[4][5] = {{0.0}}; 
  double waves[4][15] = {{0.0}}; 
  double speeds[4][3] = {{0.0}}; 
  double amdq_local[4][5] = {{0.0}}; 
  double apdq_local[4][5] = {{0.0}}; 
  double fhat_local[4][5] = {{0.0}}; 
  double fhat[4][5] = {{0.0}}; 
  double lenr = geom->lenr[1]; 
  double flux_rho_quad[4] = {0.0}; 
  double flux_rhoux_quad[4] = {0.0}; 
  double flux_rhouy_quad[4] = {0.0}; 
  double flux_rhouz_quad[4] = {0.0}; 
  double flux_energy_quad[4] = {0.0}; 

  q_l[0][0] = ser_3x_p1_surfx2_eval_quad_node_0_r(rho_l); 
  q_l[0][1] = ser_3x_p1_surfx2_eval_quad_node_0_r(rhoux_l); 
  q_l[0][2] = ser_3x_p1_surfx2_eval_quad_node_0_r(rhouy_l); 
  q_l[0][3] = ser_3x_p1_surfx2_eval_quad_node_0_r(rhouz_l); 
  q_l[0][4] = ser_3x_p1_surfx2_eval_quad_node_0_r(energy_l); 
  q_r[0][0] = ser_3x_p1_surfx2_eval_quad_node_0_l(rho_r); 
  q_r[0][1] = ser_3x_p1_surfx2_eval_quad_node_0_l(rhoux_r); 
  q_r[0][2] = ser_3x_p1_surfx2_eval_quad_node_0_l(rhouy_r); 
  q_r[0][3] = ser_3x_p1_surfx2_eval_quad_node_0_l(rhouz_r); 
  q_r[0][4] = ser_3x_p1_surfx2_eval_quad_node_0_l(energy_r); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[0], q_l_local[0]); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[0], q_r_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    delta[0][i] = q_r_local[0][i] - q_l_local[0][i]; 
  } 

  q_l[1][0] = ser_3x_p1_surfx2_eval_quad_node_1_r(rho_l); 
  q_l[1][1] = ser_3x_p1_surfx2_eval_quad_node_1_r(rhoux_l); 
  q_l[1][2] = ser_3x_p1_surfx2_eval_quad_node_1_r(rhouy_l); 
  q_l[1][3] = ser_3x_p1_surfx2_eval_quad_node_1_r(rhouz_l); 
  q_l[1][4] = ser_3x_p1_surfx2_eval_quad_node_1_r(energy_l); 
  q_r[1][0] = ser_3x_p1_surfx2_eval_quad_node_1_l(rho_r); 
  q_r[1][1] = ser_3x_p1_surfx2_eval_quad_node_1_l(rhoux_r); 
  q_r[1][2] = ser_3x_p1_surfx2_eval_quad_node_1_l(rhouy_r); 
  q_r[1][3] = ser_3x_p1_surfx2_eval_quad_node_1_l(rhouz_r); 
  q_r[1][4] = ser_3x_p1_surfx2_eval_quad_node_1_l(energy_r); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[1], q_l_local[1]); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[1], q_r_local[1]); 
  for (int i = 0; i < 5; ++i) { 
    delta[1][i] = q_r_local[1][i] - q_l_local[1][i]; 
  } 

  q_l[2][0] = ser_3x_p1_surfx2_eval_quad_node_2_r(rho_l); 
  q_l[2][1] = ser_3x_p1_surfx2_eval_quad_node_2_r(rhoux_l); 
  q_l[2][2] = ser_3x_p1_surfx2_eval_quad_node_2_r(rhouy_l); 
  q_l[2][3] = ser_3x_p1_surfx2_eval_quad_node_2_r(rhouz_l); 
  q_l[2][4] = ser_3x_p1_surfx2_eval_quad_node_2_r(energy_l); 
  q_r[2][0] = ser_3x_p1_surfx2_eval_quad_node_2_l(rho_r); 
  q_r[2][1] = ser_3x_p1_surfx2_eval_quad_node_2_l(rhoux_r); 
  q_r[2][2] = ser_3x_p1_surfx2_eval_quad_node_2_l(rhouy_r); 
  q_r[2][3] = ser_3x_p1_surfx2_eval_quad_node_2_l(rhouz_r); 
  q_r[2][4] = ser_3x_p1_surfx2_eval_quad_node_2_l(energy_r); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[2], q_l_local[2]); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[2], q_r_local[2]); 
  for (int i = 0; i < 5; ++i) { 
    delta[2][i] = q_r_local[2][i] - q_l_local[2][i]; 
  } 

  q_l[3][0] = ser_3x_p1_surfx2_eval_quad_node_3_r(rho_l); 
  q_l[3][1] = ser_3x_p1_surfx2_eval_quad_node_3_r(rhoux_l); 
  q_l[3][2] = ser_3x_p1_surfx2_eval_quad_node_3_r(rhouy_l); 
  q_l[3][3] = ser_3x_p1_surfx2_eval_quad_node_3_r(rhouz_l); 
  q_l[3][4] = ser_3x_p1_surfx2_eval_quad_node_3_r(energy_l); 
  q_r[3][0] = ser_3x_p1_surfx2_eval_quad_node_3_l(rho_r); 
  q_r[3][1] = ser_3x_p1_surfx2_eval_quad_node_3_l(rhoux_r); 
  q_r[3][2] = ser_3x_p1_surfx2_eval_quad_node_3_l(rhouy_r); 
  q_r[3][3] = ser_3x_p1_surfx2_eval_quad_node_3_l(rhouz_r); 
  q_r[3][4] = ser_3x_p1_surfx2_eval_quad_node_3_l(energy_r); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[3], q_l_local[3]); 
  rot_to_local(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[3], q_r_local[3]); 
  for (int i = 0; i < 5; ++i) { 
    delta[3][i] = q_r_local[3][i] - q_l_local[3][i]; 
  } 

  gkyl_wv_eqn_waves(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, delta[0], q_l_local[0], q_r_local[0], 1.0, 1.0, waves[0], speeds[0]); 
  gkyl_wv_eqn_waves(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, delta[1], q_l_local[1], q_r_local[1], 1.0, 1.0, waves[1], speeds[1]); 
  gkyl_wv_eqn_waves(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, delta[2], q_l_local[2], q_r_local[2], 1.0, 1.0, waves[2], speeds[2]); 
  gkyl_wv_eqn_waves(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, delta[3], q_l_local[3], q_r_local[3], 1.0, 1.0, waves[3], speeds[3]); 

  for (int i = 0; i < 3; ++i) { 
    speeds[0][i] *= lenr; 
  } 
  gkyl_wv_eqn_qfluct(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, q_l_local[0], q_r_local[0], 1.0, 1.0, waves[0], speeds[0], amdq_local[0], apdq_local[0]); 
  for (int i = 0; i < 3; ++i) { 
    speeds[1][i] *= lenr; 
  } 
  gkyl_wv_eqn_qfluct(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, q_l_local[1], q_r_local[1], 1.0, 1.0, waves[1], speeds[1], amdq_local[1], apdq_local[1]); 
  for (int i = 0; i < 3; ++i) { 
    speeds[2][i] *= lenr; 
  } 
  gkyl_wv_eqn_qfluct(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, q_l_local[2], q_r_local[2], 1.0, 1.0, waves[2], speeds[2], amdq_local[2], apdq_local[2]); 
  for (int i = 0; i < 3; ++i) { 
    speeds[3][i] *= lenr; 
  } 
  gkyl_wv_eqn_qfluct(wv_eqn, GKYL_WV_HIGH_ORDER_FLUX, q_l_local[3], q_r_local[3], 1.0, 1.0, waves[3], speeds[3], amdq_local[3], apdq_local[3]); 

  gkyl_euler_flux(gas_gamma, q_l_local[0], fhat_local[0]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] = lenr*fhat_local[0][i] + amdq_local[0][i]; 
  } 
  rot_to_global(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[0], fhat[0]); 
  flux_rho_quad[0] = fhat[0][0]; 
  flux_rhoux_quad[0] = fhat[0][1]; 
  flux_rhouy_quad[0] = fhat[0][2]; 
  flux_rhouz_quad[0] = fhat[0][3]; 
  flux_energy_quad[0] = fhat[0][4]; 

  gkyl_euler_flux(gas_gamma, q_l_local[1], fhat_local[1]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[1][i] = lenr*fhat_local[1][i] + amdq_local[1][i]; 
  } 
  rot_to_global(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[1], fhat[1]); 
  flux_rho_quad[1] = fhat[1][0]; 
  flux_rhoux_quad[1] = fhat[1][1]; 
  flux_rhouy_quad[1] = fhat[1][2]; 
  flux_rhouz_quad[1] = fhat[1][3]; 
  flux_energy_quad[1] = fhat[1][4]; 

  gkyl_euler_flux(gas_gamma, q_l_local[2], fhat_local[2]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[2][i] = lenr*fhat_local[2][i] + amdq_local[2][i]; 
  } 
  rot_to_global(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[2], fhat[2]); 
  flux_rho_quad[2] = fhat[2][0]; 
  flux_rhoux_quad[2] = fhat[2][1]; 
  flux_rhouy_quad[2] = fhat[2][2]; 
  flux_rhouz_quad[2] = fhat[2][3]; 
  flux_energy_quad[2] = fhat[2][4]; 

  gkyl_euler_flux(gas_gamma, q_l_local[3], fhat_local[3]); 
  for (int i = 0; i < 5; ++i) { 
    fhat_local[3][i] = lenr*fhat_local[3][i] + amdq_local[3][i]; 
  } 
  rot_to_global(wv_eqn, geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[3], fhat[3]); 
  flux_rho_quad[3] = fhat[3][0]; 
  flux_rhoux_quad[3] = fhat[3][1]; 
  flux_rhouy_quad[3] = fhat[3][2]; 
  flux_rhouz_quad[3] = fhat[3][3]; 
  flux_energy_quad[3] = fhat[3][4]; 

  ser_3x_p1_upwind_quad_to_modal(flux_rho_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhoux_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_energy_quad, &flux[16]); 

} 
