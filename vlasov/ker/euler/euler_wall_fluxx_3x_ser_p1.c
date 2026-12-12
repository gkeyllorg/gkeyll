#include <gkyl_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx1_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double euler_wall_fluxx_3x_ser_p1(double gas_gamma, const double *dx, const double *jacob_pos,
    const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin,
    double* GKYL_RESTRICT flux_wall) 
{ 
  // gas_gamma:  Adiabatic index.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos:  Position-map Jacobian per configuration direction of the boundary cell
  //             (cdim blocks of 2 equal entries).
  // geom:       Geometry of the wall face.
  // edge:       -1 if the wall is the lower face of the boundary cell, +1 if its upper face.
  // fluid_skin: [rho, rho ux, rho uy, rho uz, energy], Fluid state of the boundary cell.
  // flux_wall:  Output surface expansion of the flux through the wall, along the coordinate
  //             direction ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 4 modes each).
  // Returns the CFL rate of the wall face.

  const double sgn = edge; 

  const double *rho_skin = &fluid_skin[0]; 
  const double *rhoux_skin = &fluid_skin[8]; 
  const double *rhouy_skin = &fluid_skin[16]; 
  const double *rhouz_skin = &fluid_skin[24]; 
  const double *energy_skin = &fluid_skin[32]; 

  double q[5] = {0.0}; 
  double q_local[5] = {0.0}; 
  double fhat_local[5] = {0.0}; 
  double fhat[5] = {0.0}; 
  double amax = 0.0; 
  double flux_rho_quad[4] = {0.0}; 
  double flux_rhoux_quad[4] = {0.0}; 
  double flux_rhouy_quad[4] = {0.0}; 
  double flux_rhouz_quad[4] = {0.0}; 
  double flux_energy_quad[4] = {0.0}; 

  if (edge == -1) { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_0_l(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_0_l(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_0_l(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_0_l(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_0_l(energy_skin); 
  } else { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_0_r(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_0_r(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_0_r(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_0_r(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_0_r(energy_skin); 
  } 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q, q_local); 
  gkyl_euler_frame_split_flux(gas_gamma, sgn, q_local, fhat_local); 
  amax = fmax(amax, gkyl_euler_frame_max_abs_speed(gas_gamma, q_local)); 
  gkyl_euler_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local, fhat); 
  flux_rho_quad[0] = fhat[0]; 
  flux_rhoux_quad[0] = fhat[1]; 
  flux_rhouy_quad[0] = fhat[2]; 
  flux_rhouz_quad[0] = fhat[3]; 
  flux_energy_quad[0] = fhat[4]; 

  if (edge == -1) { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_1_l(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_1_l(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_1_l(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_1_l(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_1_l(energy_skin); 
  } else { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_1_r(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_1_r(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_1_r(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_1_r(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_1_r(energy_skin); 
  } 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q, q_local); 
  gkyl_euler_frame_split_flux(gas_gamma, sgn, q_local, fhat_local); 
  amax = fmax(amax, gkyl_euler_frame_max_abs_speed(gas_gamma, q_local)); 
  gkyl_euler_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local, fhat); 
  flux_rho_quad[1] = fhat[0]; 
  flux_rhoux_quad[1] = fhat[1]; 
  flux_rhouy_quad[1] = fhat[2]; 
  flux_rhouz_quad[1] = fhat[3]; 
  flux_energy_quad[1] = fhat[4]; 

  if (edge == -1) { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_2_l(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_2_l(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_2_l(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_2_l(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_2_l(energy_skin); 
  } else { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_2_r(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_2_r(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_2_r(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_2_r(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_2_r(energy_skin); 
  } 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q, q_local); 
  gkyl_euler_frame_split_flux(gas_gamma, sgn, q_local, fhat_local); 
  amax = fmax(amax, gkyl_euler_frame_max_abs_speed(gas_gamma, q_local)); 
  gkyl_euler_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local, fhat); 
  flux_rho_quad[2] = fhat[0]; 
  flux_rhoux_quad[2] = fhat[1]; 
  flux_rhouy_quad[2] = fhat[2]; 
  flux_rhouz_quad[2] = fhat[3]; 
  flux_energy_quad[2] = fhat[4]; 

  if (edge == -1) { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_3_l(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_3_l(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_3_l(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_3_l(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_3_l(energy_skin); 
  } else { 
    q[0] = ser_3x_p1_surfx1_eval_quad_node_3_r(rho_skin); 
    q[1] = ser_3x_p1_surfx1_eval_quad_node_3_r(rhoux_skin); 
    q[2] = ser_3x_p1_surfx1_eval_quad_node_3_r(rhouy_skin); 
    q[3] = ser_3x_p1_surfx1_eval_quad_node_3_r(rhouz_skin); 
    q[4] = ser_3x_p1_surfx1_eval_quad_node_3_r(energy_skin); 
  } 
  gkyl_euler_frame_rot_to_local(geom->tau1[0], geom->tau2[0], geom->norm[0], q, q_local); 
  gkyl_euler_frame_split_flux(gas_gamma, sgn, q_local, fhat_local); 
  amax = fmax(amax, gkyl_euler_frame_max_abs_speed(gas_gamma, q_local)); 
  gkyl_euler_frame_rot_to_global(geom->tau1[0], geom->tau2[0], geom->norm[0], fhat_local, fhat); 
  flux_rho_quad[3] = fhat[0]; 
  flux_rhoux_quad[3] = fhat[1]; 
  flux_rhouy_quad[3] = fhat[2]; 
  flux_rhouz_quad[3] = fhat[3]; 
  flux_energy_quad[3] = fhat[4]; 

  ser_3x_p1_upwind_quad_to_modal(flux_rho_quad, &flux_wall[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhoux_quad, &flux_wall[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouy_quad, &flux_wall[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouz_quad, &flux_wall[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_energy_quad, &flux_wall[16]); 

  return 3.0*amax/(dx[0]*jacob_pos[0]); 
} 
