#include <gkyl_sr_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx2_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double sr_euler_flux_surfy_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const double *jacob_pos_l, 
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // geom:       Geometry of the interface (the lower face of the right cell).
  // fluid_l/r:  [D, S_x, S_y, S_z, tau], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 4 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[8]; 
  const double *Sy_l = &fluid_l[16]; 
  const double *Sz_l = &fluid_l[24]; 
  const double *tau_l = &fluid_l[32]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[8]; 
  const double *Sy_r = &fluid_r[16]; 
  const double *Sz_r = &fluid_r[24]; 
  const double *tau_r = &fluid_r[32]; 

  double q_l[4][5] = {{0.0}}; 
  double q_l_local[4][5] = {{0.0}}; 
  double q_r[4][5] = {{0.0}}; 
  double q_r_local[4][5] = {{0.0}}; 
  double fhat_local[4][5] = {{0.0}}; 
  double fhat[4][5] = {{0.0}}; 
  double lenr = geom->lenr[1]; 
  double flux_D_quad[4] = {0.0}; 
  double flux_Sx_quad[4] = {0.0}; 
  double flux_Sy_quad[4] = {0.0}; 
  double flux_Sz_quad[4] = {0.0}; 
  double flux_tau_quad[4] = {0.0}; 

  q_l[0][0] = ser_3x_p1_surfx2_eval_quad_node_0_r(D_l); 
  q_l[0][1] = ser_3x_p1_surfx2_eval_quad_node_0_r(Sx_l); 
  q_l[0][2] = ser_3x_p1_surfx2_eval_quad_node_0_r(Sy_l); 
  q_l[0][3] = ser_3x_p1_surfx2_eval_quad_node_0_r(Sz_l); 
  q_l[0][4] = ser_3x_p1_surfx2_eval_quad_node_0_r(tau_l); 
  q_r[0][0] = ser_3x_p1_surfx2_eval_quad_node_0_l(D_r); 
  q_r[0][1] = ser_3x_p1_surfx2_eval_quad_node_0_l(Sx_r); 
  q_r[0][2] = ser_3x_p1_surfx2_eval_quad_node_0_l(Sy_r); 
  q_r[0][3] = ser_3x_p1_surfx2_eval_quad_node_0_l(Sz_r); 
  q_r[0][4] = ser_3x_p1_surfx2_eval_quad_node_0_l(tau_r); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[0], q_l_local[0]); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[0], q_r_local[0]); 

  q_l[1][0] = ser_3x_p1_surfx2_eval_quad_node_1_r(D_l); 
  q_l[1][1] = ser_3x_p1_surfx2_eval_quad_node_1_r(Sx_l); 
  q_l[1][2] = ser_3x_p1_surfx2_eval_quad_node_1_r(Sy_l); 
  q_l[1][3] = ser_3x_p1_surfx2_eval_quad_node_1_r(Sz_l); 
  q_l[1][4] = ser_3x_p1_surfx2_eval_quad_node_1_r(tau_l); 
  q_r[1][0] = ser_3x_p1_surfx2_eval_quad_node_1_l(D_r); 
  q_r[1][1] = ser_3x_p1_surfx2_eval_quad_node_1_l(Sx_r); 
  q_r[1][2] = ser_3x_p1_surfx2_eval_quad_node_1_l(Sy_r); 
  q_r[1][3] = ser_3x_p1_surfx2_eval_quad_node_1_l(Sz_r); 
  q_r[1][4] = ser_3x_p1_surfx2_eval_quad_node_1_l(tau_r); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[1], q_l_local[1]); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[1], q_r_local[1]); 

  q_l[2][0] = ser_3x_p1_surfx2_eval_quad_node_2_r(D_l); 
  q_l[2][1] = ser_3x_p1_surfx2_eval_quad_node_2_r(Sx_l); 
  q_l[2][2] = ser_3x_p1_surfx2_eval_quad_node_2_r(Sy_l); 
  q_l[2][3] = ser_3x_p1_surfx2_eval_quad_node_2_r(Sz_l); 
  q_l[2][4] = ser_3x_p1_surfx2_eval_quad_node_2_r(tau_l); 
  q_r[2][0] = ser_3x_p1_surfx2_eval_quad_node_2_l(D_r); 
  q_r[2][1] = ser_3x_p1_surfx2_eval_quad_node_2_l(Sx_r); 
  q_r[2][2] = ser_3x_p1_surfx2_eval_quad_node_2_l(Sy_r); 
  q_r[2][3] = ser_3x_p1_surfx2_eval_quad_node_2_l(Sz_r); 
  q_r[2][4] = ser_3x_p1_surfx2_eval_quad_node_2_l(tau_r); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[2], q_l_local[2]); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[2], q_r_local[2]); 

  q_l[3][0] = ser_3x_p1_surfx2_eval_quad_node_3_r(D_l); 
  q_l[3][1] = ser_3x_p1_surfx2_eval_quad_node_3_r(Sx_l); 
  q_l[3][2] = ser_3x_p1_surfx2_eval_quad_node_3_r(Sy_l); 
  q_l[3][3] = ser_3x_p1_surfx2_eval_quad_node_3_r(Sz_l); 
  q_l[3][4] = ser_3x_p1_surfx2_eval_quad_node_3_r(tau_l); 
  q_r[3][0] = ser_3x_p1_surfx2_eval_quad_node_3_l(D_r); 
  q_r[3][1] = ser_3x_p1_surfx2_eval_quad_node_3_l(Sx_r); 
  q_r[3][2] = ser_3x_p1_surfx2_eval_quad_node_3_l(Sy_r); 
  q_r[3][3] = ser_3x_p1_surfx2_eval_quad_node_3_l(Sz_r); 
  q_r[3][4] = ser_3x_p1_surfx2_eval_quad_node_3_l(tau_r); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_l[3], q_l_local[3]); 
  sr_euler_frame_rot_to_local(geom->tau1[1], geom->tau2[1], geom->norm[1], q_r[3], q_r_local[3]); 

  double amax = 0.0; 
  amax = fmax(amax, sr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[0], q_r_local[0], fhat_local[0])); 
  amax = fmax(amax, sr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[1], q_r_local[1], fhat_local[1])); 
  amax = fmax(amax, sr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[2], q_r_local[2], fhat_local[2])); 
  amax = fmax(amax, sr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[3], q_r_local[3], fhat_local[3])); 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[0][i] *= lenr; 
  } 
  sr_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[0], fhat[0]); 
  flux_D_quad[0] = fhat[0][0]; 
  flux_Sx_quad[0] = fhat[0][1]; 
  flux_Sy_quad[0] = fhat[0][2]; 
  flux_Sz_quad[0] = fhat[0][3]; 
  flux_tau_quad[0] = fhat[0][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[1][i] *= lenr; 
  } 
  sr_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[1], fhat[1]); 
  flux_D_quad[1] = fhat[1][0]; 
  flux_Sx_quad[1] = fhat[1][1]; 
  flux_Sy_quad[1] = fhat[1][2]; 
  flux_Sz_quad[1] = fhat[1][3]; 
  flux_tau_quad[1] = fhat[1][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[2][i] *= lenr; 
  } 
  sr_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[2], fhat[2]); 
  flux_D_quad[2] = fhat[2][0]; 
  flux_Sx_quad[2] = fhat[2][1]; 
  flux_Sy_quad[2] = fhat[2][2]; 
  flux_Sz_quad[2] = fhat[2][3]; 
  flux_tau_quad[2] = fhat[2][4]; 

  for (int i = 0; i < 5; ++i) { 
    fhat_local[3][i] *= lenr; 
  } 
  sr_euler_frame_rot_to_global(geom->tau1[1], geom->tau2[1], geom->norm[1], fhat_local[3], fhat[3]); 
  flux_D_quad[3] = fhat[3][0]; 
  flux_Sx_quad[3] = fhat[3][1]; 
  flux_Sy_quad[3] = fhat[3][2]; 
  flux_Sz_quad[3] = fhat[3][3]; 
  flux_tau_quad[3] = fhat[3][4]; 

  ser_3x_p1_upwind_quad_to_modal(flux_D_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sx_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Sz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_tau_quad, &flux[16]); 

  const double jacob_pos_min = fmin(jacob_pos_l[2], jacob_pos_r[2]); 
  return 3.0*lenr*amax/(dx[1]*jacob_pos_min); 
} 
