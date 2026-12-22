#include <gkyl_ten_moment_kernels.h> 
#include <gkyl_basis_ser_3x_p1_surfx3_eval_quad.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double ten_moment_flux_surfz_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the left cell, rjac[1] of the right cell).
  // fluid_l/r:  J [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz],
  //             Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the direction of the
  //             grid ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //             4 modes each).
  // Returns the CFL rate of the interface.

  const double *rho_l = &fluid_l[0]; 
  const double *rhoux_l = &fluid_l[8]; 
  const double *rhouy_l = &fluid_l[16]; 
  const double *rhouz_l = &fluid_l[24]; 
  const double *Pxx_l = &fluid_l[32]; 
  const double *Pxy_l = &fluid_l[40]; 
  const double *Pxz_l = &fluid_l[48]; 
  const double *Pyy_l = &fluid_l[56]; 
  const double *Pyz_l = &fluid_l[64]; 
  const double *Pzz_l = &fluid_l[72]; 

  const double *rho_r = &fluid_r[0]; 
  const double *rhoux_r = &fluid_r[8]; 
  const double *rhouy_r = &fluid_r[16]; 
  const double *rhouz_r = &fluid_r[24]; 
  const double *Pxx_r = &fluid_r[32]; 
  const double *Pxy_r = &fluid_r[40]; 
  const double *Pxz_r = &fluid_r[48]; 
  const double *Pyy_r = &fluid_r[56]; 
  const double *Pyz_r = &fluid_r[64]; 
  const double *Pzz_r = &fluid_r[72]; 

  double q_l[4][10] = {{0.0}}; 
  double q_l_local[4][10] = {{0.0}}; 
  double q_r[4][10] = {{0.0}}; 
  double q_r_local[4][10] = {{0.0}}; 
  double smax[4] = {0.0}; 
  double fhat_local[4][10] = {{0.0}}; 
  double fhat[4][10] = {{0.0}}; 
  double conorm[3], cotau1[3], cotau2[3]; 
  double flux_rho_quad[4] = {0.0}; 
  double flux_rhoux_quad[4] = {0.0}; 
  double flux_rhouy_quad[4] = {0.0}; 
  double flux_rhouz_quad[4] = {0.0}; 
  double flux_Pxx_quad[4] = {0.0}; 
  double flux_Pxy_quad[4] = {0.0}; 
  double flux_Pxz_quad[4] = {0.0}; 
  double flux_Pyy_quad[4] = {0.0}; 
  double flux_Pyz_quad[4] = {0.0}; 
  double flux_Pzz_quad[4] = {0.0}; 

  q_l[0][0] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rho_l)); 
  q_l[0][1] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhoux_l)); 
  q_l[0][2] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhouy_l)); 
  q_l[0][3] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(rhouz_l)); 
  q_l[0][4] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pxx_l)); 
  q_l[0][5] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pxy_l)); 
  q_l[0][6] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pxz_l)); 
  q_l[0][7] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pyy_l)); 
  q_l[0][8] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pyz_l)); 
  q_l[0][9] = map[0].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_0_r(Pzz_l)); 
  q_r[0][0] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rho_r)); 
  q_r[0][1] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhoux_r)); 
  q_r[0][2] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhouy_r)); 
  q_r[0][3] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(rhouz_r)); 
  q_r[0][4] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pxx_r)); 
  q_r[0][5] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pxy_r)); 
  q_r[0][6] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pxz_r)); 
  q_r[0][7] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pyy_r)); 
  q_r[0][8] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pyz_r)); 
  q_r[0][9] = map[0].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_0_l(Pzz_r)); 
  gkyl_ten_moment_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gkyl_ten_moment_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  q_l[1][0] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rho_l)); 
  q_l[1][1] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhoux_l)); 
  q_l[1][2] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhouy_l)); 
  q_l[1][3] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(rhouz_l)); 
  q_l[1][4] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pxx_l)); 
  q_l[1][5] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pxy_l)); 
  q_l[1][6] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pxz_l)); 
  q_l[1][7] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pyy_l)); 
  q_l[1][8] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pyz_l)); 
  q_l[1][9] = map[1].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_1_r(Pzz_l)); 
  q_r[1][0] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rho_r)); 
  q_r[1][1] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhoux_r)); 
  q_r[1][2] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhouy_r)); 
  q_r[1][3] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(rhouz_r)); 
  q_r[1][4] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pxx_r)); 
  q_r[1][5] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pxy_r)); 
  q_r[1][6] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pxz_r)); 
  q_r[1][7] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pyy_r)); 
  q_r[1][8] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pyz_r)); 
  q_r[1][9] = map[1].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_1_l(Pzz_r)); 
  gkyl_ten_moment_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_l[1], q_l_local[1]); 
  gkyl_ten_moment_frame_rot_to_local(frame[1].tau1, frame[1].tau2, frame[1].norm, q_r[1], q_r_local[1]); 

  q_l[2][0] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rho_l)); 
  q_l[2][1] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhoux_l)); 
  q_l[2][2] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhouy_l)); 
  q_l[2][3] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(rhouz_l)); 
  q_l[2][4] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pxx_l)); 
  q_l[2][5] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pxy_l)); 
  q_l[2][6] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pxz_l)); 
  q_l[2][7] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pyy_l)); 
  q_l[2][8] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pyz_l)); 
  q_l[2][9] = map[2].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_2_r(Pzz_l)); 
  q_r[2][0] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rho_r)); 
  q_r[2][1] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhoux_r)); 
  q_r[2][2] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhouy_r)); 
  q_r[2][3] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(rhouz_r)); 
  q_r[2][4] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pxx_r)); 
  q_r[2][5] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pxy_r)); 
  q_r[2][6] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pxz_r)); 
  q_r[2][7] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pyy_r)); 
  q_r[2][8] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pyz_r)); 
  q_r[2][9] = map[2].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_2_l(Pzz_r)); 
  gkyl_ten_moment_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_l[2], q_l_local[2]); 
  gkyl_ten_moment_frame_rot_to_local(frame[2].tau1, frame[2].tau2, frame[2].norm, q_r[2], q_r_local[2]); 

  q_l[3][0] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rho_l)); 
  q_l[3][1] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhoux_l)); 
  q_l[3][2] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhouy_l)); 
  q_l[3][3] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(rhouz_l)); 
  q_l[3][4] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pxx_l)); 
  q_l[3][5] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pxy_l)); 
  q_l[3][6] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pxz_l)); 
  q_l[3][7] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pyy_l)); 
  q_l[3][8] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pyz_l)); 
  q_l[3][9] = map[3].rjac[0]*(ser_3x_p1_surfx3_eval_quad_node_3_r(Pzz_l)); 
  q_r[3][0] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rho_r)); 
  q_r[3][1] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhoux_r)); 
  q_r[3][2] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhouy_r)); 
  q_r[3][3] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(rhouz_r)); 
  q_r[3][4] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pxx_r)); 
  q_r[3][5] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pxy_r)); 
  q_r[3][6] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pxz_r)); 
  q_r[3][7] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pyy_r)); 
  q_r[3][8] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pyz_r)); 
  q_r[3][9] = map[3].rjac[1]*(ser_3x_p1_surfx3_eval_quad_node_3_l(Pzz_r)); 
  gkyl_ten_moment_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_l[3], q_l_local[3]); 
  gkyl_ten_moment_frame_rot_to_local(frame[3].tau1, frame[3].tau2, frame[3].norm, q_r[3], q_r_local[3]); 

  smax[0] = gkyl_ten_moment_frame_numerical_flux(par->waves, par->num_waves, frame[0].lenr, q_l_local[0], q_r_local[0], fhat_local[0]); 
  smax[1] = gkyl_ten_moment_frame_numerical_flux(par->waves, par->num_waves, frame[1].lenr, q_l_local[1], q_r_local[1], fhat_local[1]); 
  smax[2] = gkyl_ten_moment_frame_numerical_flux(par->waves, par->num_waves, frame[2].lenr, q_l_local[2], q_r_local[2], fhat_local[2]); 
  smax[3] = gkyl_ten_moment_frame_numerical_flux(par->waves, par->num_waves, frame[3].lenr, q_l_local[3], q_r_local[3], fhat_local[3]); 

  double rate = 0.0; 
  gkyl_gr_metric_point_recip_triple(frame[0].norm, frame[0].tau1, frame[0].tau2, conorm, cotau1, cotau2); 
  gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[0], fhat[0]); 
  rate = fmax(rate, fmax(map[0].rjac[0], map[0].rjac[1])*smax[0]); 
  flux_rho_quad[0] = fhat[0][0]; 
  flux_rhoux_quad[0] = fhat[0][1]; 
  flux_rhouy_quad[0] = fhat[0][2]; 
  flux_rhouz_quad[0] = fhat[0][3]; 
  flux_Pxx_quad[0] = fhat[0][4]; 
  flux_Pxy_quad[0] = fhat[0][5]; 
  flux_Pxz_quad[0] = fhat[0][6]; 
  flux_Pyy_quad[0] = fhat[0][7]; 
  flux_Pyz_quad[0] = fhat[0][8]; 
  flux_Pzz_quad[0] = fhat[0][9]; 

  gkyl_gr_metric_point_recip_triple(frame[1].norm, frame[1].tau1, frame[1].tau2, conorm, cotau1, cotau2); 
  gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[1], fhat[1]); 
  rate = fmax(rate, fmax(map[1].rjac[0], map[1].rjac[1])*smax[1]); 
  flux_rho_quad[1] = fhat[1][0]; 
  flux_rhoux_quad[1] = fhat[1][1]; 
  flux_rhouy_quad[1] = fhat[1][2]; 
  flux_rhouz_quad[1] = fhat[1][3]; 
  flux_Pxx_quad[1] = fhat[1][4]; 
  flux_Pxy_quad[1] = fhat[1][5]; 
  flux_Pxz_quad[1] = fhat[1][6]; 
  flux_Pyy_quad[1] = fhat[1][7]; 
  flux_Pyz_quad[1] = fhat[1][8]; 
  flux_Pzz_quad[1] = fhat[1][9]; 

  gkyl_gr_metric_point_recip_triple(frame[2].norm, frame[2].tau1, frame[2].tau2, conorm, cotau1, cotau2); 
  gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[2], fhat[2]); 
  rate = fmax(rate, fmax(map[2].rjac[0], map[2].rjac[1])*smax[2]); 
  flux_rho_quad[2] = fhat[2][0]; 
  flux_rhoux_quad[2] = fhat[2][1]; 
  flux_rhouy_quad[2] = fhat[2][2]; 
  flux_rhouz_quad[2] = fhat[2][3]; 
  flux_Pxx_quad[2] = fhat[2][4]; 
  flux_Pxy_quad[2] = fhat[2][5]; 
  flux_Pxz_quad[2] = fhat[2][6]; 
  flux_Pyy_quad[2] = fhat[2][7]; 
  flux_Pyz_quad[2] = fhat[2][8]; 
  flux_Pzz_quad[2] = fhat[2][9]; 

  gkyl_gr_metric_point_recip_triple(frame[3].norm, frame[3].tau1, frame[3].tau2, conorm, cotau1, cotau2); 
  gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local[3], fhat[3]); 
  rate = fmax(rate, fmax(map[3].rjac[0], map[3].rjac[1])*smax[3]); 
  flux_rho_quad[3] = fhat[3][0]; 
  flux_rhoux_quad[3] = fhat[3][1]; 
  flux_rhouy_quad[3] = fhat[3][2]; 
  flux_rhouz_quad[3] = fhat[3][3]; 
  flux_Pxx_quad[3] = fhat[3][4]; 
  flux_Pxy_quad[3] = fhat[3][5]; 
  flux_Pxz_quad[3] = fhat[3][6]; 
  flux_Pyy_quad[3] = fhat[3][7]; 
  flux_Pyz_quad[3] = fhat[3][8]; 
  flux_Pzz_quad[3] = fhat[3][9]; 

  ser_3x_p1_upwind_quad_to_modal(flux_rho_quad, &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhoux_quad, &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouy_quad, &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_rhouz_quad, &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pxx_quad, &flux[16]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pxy_quad, &flux[20]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pxz_quad, &flux[24]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pyy_quad, &flux[28]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pyz_quad, &flux[32]); 
  ser_3x_p1_upwind_quad_to_modal(flux_Pzz_quad, &flux[36]); 

  return 3.0*rate/dx[2]; 
} 
