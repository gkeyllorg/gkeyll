#include <gkyl_sr_euler_kernels.h> 
#include <gkyl_basis_ser_2x_p1_surfx1_eval_quad.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double sr_euler_surfx_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom_l, 
  const struct gkyl_wave_cell_geom *geom_r, const double *fluid_l, const double *fluid_c, 
  const double *fluid_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // wv_eqn:       SR Euler wave equation: the Riemann solver for the flux at the interfaces.
  // geom_l:       Geometry for the left surface update.
  // geom_r:       Geometry for the right surface update.
  // fluid_l/c/r:  [D, S_x, S_y, S_z, tau], Fluid input state vector in left/center/right cells.
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[4]; 
  const double *Sy_l = &fluid_l[8]; 
  const double *Sz_l = &fluid_l[12]; 
  const double *tau_l = &fluid_l[16]; 

  const double *D_c = &fluid_c[0]; 
  const double *Sx_c = &fluid_c[4]; 
  const double *Sy_c = &fluid_c[8]; 
  const double *Sz_c = &fluid_c[12]; 
  const double *tau_c = &fluid_c[16]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[4]; 
  const double *Sy_r = &fluid_r[8]; 
  const double *Sz_r = &fluid_r[12]; 
  const double *tau_r = &fluid_r[16]; 

  double *outD = &out[0]; 
  double *outSx = &out[4]; 
  double *outSy = &out[8]; 
  double *outSz = &out[12]; 
  double *outtau = &out[16]; 

  double q_lr[5] = {0.0}; 
  double q_lr_local[5] = {0.0}; 
  double q_cl[5] = {0.0}; 
  double q_cl_local[5] = {0.0}; 
  double q_cr[5] = {0.0}; 
  double q_cr_local[5] = {0.0}; 
  double q_rl[5] = {0.0}; 
  double q_rl_local[5] = {0.0}; 
  double fhat_l_local[5] = {0.0}; 
  double fhat_l[5] = {0.0}; 
  double lenr_l = geom_l->lenr[0]; 
  double fhat_r_local[5] = {0.0}; 
  double fhat_r[5] = {0.0}; 
  double lenr_r = geom_r->lenr[0]; 
  double flux_D_quad_l[2] = {0.0}; 
  double flux_D_l[2] = {0.0}; 
  double flux_D_quad_r[2] = {0.0}; 
  double flux_D_r[2] = {0.0}; 
  double flux_Sx_quad_l[2] = {0.0}; 
  double flux_Sx_l[2] = {0.0}; 
  double flux_Sx_quad_r[2] = {0.0}; 
  double flux_Sx_r[2] = {0.0}; 
  double flux_Sy_quad_l[2] = {0.0}; 
  double flux_Sy_l[2] = {0.0}; 
  double flux_Sy_quad_r[2] = {0.0}; 
  double flux_Sy_r[2] = {0.0}; 
  double flux_Sz_quad_l[2] = {0.0}; 
  double flux_Sz_l[2] = {0.0}; 
  double flux_Sz_quad_r[2] = {0.0}; 
  double flux_Sz_r[2] = {0.0}; 
  double flux_tau_quad_l[2] = {0.0}; 
  double flux_tau_l[2] = {0.0}; 
  double flux_tau_quad_r[2] = {0.0}; 
  double flux_tau_r[2] = {0.0}; 

  q_lr[0] = ser_2x_p1_surfx1_eval_quad_node_0_r(D_l); 
  q_lr[1] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sx_l); 
  q_lr[2] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sy_l); 
  q_lr[3] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sz_l); 
  q_lr[4] = ser_2x_p1_surfx1_eval_quad_node_0_r(tau_l); 
  q_cl[0] = ser_2x_p1_surfx1_eval_quad_node_0_l(D_c); 
  q_cl[1] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sx_c); 
  q_cl[2] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sy_c); 
  q_cl[3] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sz_c); 
  q_cl[4] = ser_2x_p1_surfx1_eval_quad_node_0_l(tau_c); 
  q_cr[0] = ser_2x_p1_surfx1_eval_quad_node_0_r(D_c); 
  q_cr[1] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sx_c); 
  q_cr[2] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sy_c); 
  q_cr[3] = ser_2x_p1_surfx1_eval_quad_node_0_r(Sz_c); 
  q_cr[4] = ser_2x_p1_surfx1_eval_quad_node_0_r(tau_c); 
  q_rl[0] = ser_2x_p1_surfx1_eval_quad_node_0_l(D_r); 
  q_rl[1] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sx_r); 
  q_rl[2] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sy_r); 
  q_rl[3] = ser_2x_p1_surfx1_eval_quad_node_0_l(Sz_r); 
  q_rl[4] = ser_2x_p1_surfx1_eval_quad_node_0_l(tau_r); 

  sr_euler_rot_to_local(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], q_lr, q_lr_local); 
  sr_euler_rot_to_local(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], q_cl, q_cl_local); 
  sr_euler_rot_to_local(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], q_cr, q_cr_local); 
  sr_euler_rot_to_local(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], q_rl, q_rl_local); 

  sr_euler_numerical_flux(wv_eqn, q_lr_local, q_cl_local, fhat_l_local); 
  sr_euler_numerical_flux(wv_eqn, q_cr_local, q_rl_local, fhat_r_local); 
  for (int i = 0; i < 5; ++i) { 
    fhat_l_local[i] *= lenr_l; 
    fhat_r_local[i] *= lenr_r; 
  } 
  sr_euler_rot_to_global(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], fhat_l_local, fhat_l); 
  sr_euler_rot_to_global(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], fhat_r_local, fhat_r); 
  flux_D_quad_l[0] = fhat_l[0]; 
  flux_D_quad_r[0] = fhat_r[0]; 
  flux_Sx_quad_l[0] = fhat_l[1]; 
  flux_Sx_quad_r[0] = fhat_r[1]; 
  flux_Sy_quad_l[0] = fhat_l[2]; 
  flux_Sy_quad_r[0] = fhat_r[2]; 
  flux_Sz_quad_l[0] = fhat_l[3]; 
  flux_Sz_quad_r[0] = fhat_r[3]; 
  flux_tau_quad_l[0] = fhat_l[4]; 
  flux_tau_quad_r[0] = fhat_r[4]; 

  q_lr[0] = ser_2x_p1_surfx1_eval_quad_node_1_r(D_l); 
  q_lr[1] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sx_l); 
  q_lr[2] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sy_l); 
  q_lr[3] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sz_l); 
  q_lr[4] = ser_2x_p1_surfx1_eval_quad_node_1_r(tau_l); 
  q_cl[0] = ser_2x_p1_surfx1_eval_quad_node_1_l(D_c); 
  q_cl[1] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sx_c); 
  q_cl[2] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sy_c); 
  q_cl[3] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sz_c); 
  q_cl[4] = ser_2x_p1_surfx1_eval_quad_node_1_l(tau_c); 
  q_cr[0] = ser_2x_p1_surfx1_eval_quad_node_1_r(D_c); 
  q_cr[1] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sx_c); 
  q_cr[2] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sy_c); 
  q_cr[3] = ser_2x_p1_surfx1_eval_quad_node_1_r(Sz_c); 
  q_cr[4] = ser_2x_p1_surfx1_eval_quad_node_1_r(tau_c); 
  q_rl[0] = ser_2x_p1_surfx1_eval_quad_node_1_l(D_r); 
  q_rl[1] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sx_r); 
  q_rl[2] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sy_r); 
  q_rl[3] = ser_2x_p1_surfx1_eval_quad_node_1_l(Sz_r); 
  q_rl[4] = ser_2x_p1_surfx1_eval_quad_node_1_l(tau_r); 

  sr_euler_rot_to_local(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], q_lr, q_lr_local); 
  sr_euler_rot_to_local(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], q_cl, q_cl_local); 
  sr_euler_rot_to_local(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], q_cr, q_cr_local); 
  sr_euler_rot_to_local(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], q_rl, q_rl_local); 

  sr_euler_numerical_flux(wv_eqn, q_lr_local, q_cl_local, fhat_l_local); 
  sr_euler_numerical_flux(wv_eqn, q_cr_local, q_rl_local, fhat_r_local); 
  for (int i = 0; i < 5; ++i) { 
    fhat_l_local[i] *= lenr_l; 
    fhat_r_local[i] *= lenr_r; 
  } 
  sr_euler_rot_to_global(wv_eqn, geom_l->tau1[0], geom_l->tau2[0], geom_l->norm[0], fhat_l_local, fhat_l); 
  sr_euler_rot_to_global(wv_eqn, geom_r->tau1[0], geom_r->tau2[0], geom_r->norm[0], fhat_r_local, fhat_r); 
  flux_D_quad_l[1] = fhat_l[0]; 
  flux_D_quad_r[1] = fhat_r[0]; 
  flux_Sx_quad_l[1] = fhat_l[1]; 
  flux_Sx_quad_r[1] = fhat_r[1]; 
  flux_Sy_quad_l[1] = fhat_l[2]; 
  flux_Sy_quad_r[1] = fhat_r[2]; 
  flux_Sz_quad_l[1] = fhat_l[3]; 
  flux_Sz_quad_r[1] = fhat_r[3]; 
  flux_tau_quad_l[1] = fhat_l[4]; 
  flux_tau_quad_r[1] = fhat_r[4]; 

  ser_2x_p1_upwind_quad_to_modal(flux_D_quad_l, flux_D_l); 
  ser_2x_p1_upwind_quad_to_modal(flux_D_quad_r, flux_D_r); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sx_quad_l, flux_Sx_l); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sx_quad_r, flux_Sx_r); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sy_quad_l, flux_Sy_l); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sy_quad_r, flux_Sy_r); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sz_quad_l, flux_Sz_l); 
  ser_2x_p1_upwind_quad_to_modal(flux_Sz_quad_r, flux_Sz_r); 
  ser_2x_p1_upwind_quad_to_modal(flux_tau_quad_l, flux_tau_l); 
  ser_2x_p1_upwind_quad_to_modal(flux_tau_quad_r, flux_tau_r); 

  outD[0] += (0.7071067811865475*flux_D_l[0]-0.7071067811865475*flux_D_r[0])*dx1; 
  outD[1] += -(1.224744871391589*(flux_D_r[0]+flux_D_l[0])*dx1); 
  outD[2] += (0.7071067811865475*flux_D_l[1]-0.7071067811865475*flux_D_r[1])*dx1; 
  outD[3] += -(1.224744871391589*(flux_D_r[1]+flux_D_l[1])*dx1); 

  outSx[0] += (0.7071067811865475*flux_Sx_l[0]-0.7071067811865475*flux_Sx_r[0])*dx1; 
  outSx[1] += -(1.224744871391589*(flux_Sx_r[0]+flux_Sx_l[0])*dx1); 
  outSx[2] += (0.7071067811865475*flux_Sx_l[1]-0.7071067811865475*flux_Sx_r[1])*dx1; 
  outSx[3] += -(1.224744871391589*(flux_Sx_r[1]+flux_Sx_l[1])*dx1); 

  outSy[0] += (0.7071067811865475*flux_Sy_l[0]-0.7071067811865475*flux_Sy_r[0])*dx1; 
  outSy[1] += -(1.224744871391589*(flux_Sy_r[0]+flux_Sy_l[0])*dx1); 
  outSy[2] += (0.7071067811865475*flux_Sy_l[1]-0.7071067811865475*flux_Sy_r[1])*dx1; 
  outSy[3] += -(1.224744871391589*(flux_Sy_r[1]+flux_Sy_l[1])*dx1); 

  outSz[0] += (0.7071067811865475*flux_Sz_l[0]-0.7071067811865475*flux_Sz_r[0])*dx1; 
  outSz[1] += -(1.224744871391589*(flux_Sz_r[0]+flux_Sz_l[0])*dx1); 
  outSz[2] += (0.7071067811865475*flux_Sz_l[1]-0.7071067811865475*flux_Sz_r[1])*dx1; 
  outSz[3] += -(1.224744871391589*(flux_Sz_r[1]+flux_Sz_l[1])*dx1); 

  outtau[0] += (0.7071067811865475*flux_tau_l[0]-0.7071067811865475*flux_tau_r[0])*dx1; 
  outtau[1] += -(1.224744871391589*(flux_tau_r[0]+flux_tau_l[0])*dx1); 
  outtau[2] += (0.7071067811865475*flux_tau_l[1]-0.7071067811865475*flux_tau_r[1])*dx1; 
  outtau[3] += -(1.224744871391589*(flux_tau_r[1]+flux_tau_l[1])*dx1); 

  return 0.; 
} 
