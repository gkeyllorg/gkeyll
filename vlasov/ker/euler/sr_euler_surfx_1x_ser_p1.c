#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH double sr_euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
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
  const double *Sx_l = &fluid_l[2]; 
  const double *Sy_l = &fluid_l[4]; 
  const double *Sz_l = &fluid_l[6]; 
  const double *tau_l = &fluid_l[8]; 

  const double *D_c = &fluid_c[0]; 
  const double *Sx_c = &fluid_c[2]; 
  const double *Sy_c = &fluid_c[4]; 
  const double *Sz_c = &fluid_c[6]; 
  const double *tau_c = &fluid_c[8]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[2]; 
  const double *Sy_r = &fluid_r[4]; 
  const double *Sz_r = &fluid_r[6]; 
  const double *tau_r = &fluid_r[8]; 

  double *outD = &out[0]; 
  double *outSx = &out[2]; 
  double *outSy = &out[4]; 
  double *outSz = &out[6]; 
  double *outtau = &out[8]; 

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
  double flux_D_l[1] = {0.0}; 
  double flux_D_r[1] = {0.0}; 
  double flux_Sx_l[1] = {0.0}; 
  double flux_Sx_r[1] = {0.0}; 
  double flux_Sy_l[1] = {0.0}; 
  double flux_Sy_r[1] = {0.0}; 
  double flux_Sz_l[1] = {0.0}; 
  double flux_Sz_r[1] = {0.0}; 
  double flux_tau_l[1] = {0.0}; 
  double flux_tau_r[1] = {0.0}; 

  q_lr[0] = 1.224744871391589*D_l[1]+0.7071067811865475*D_l[0]; 
  q_lr[1] = 1.224744871391589*Sx_l[1]+0.7071067811865475*Sx_l[0]; 
  q_lr[2] = 1.224744871391589*Sy_l[1]+0.7071067811865475*Sy_l[0]; 
  q_lr[3] = 1.224744871391589*Sz_l[1]+0.7071067811865475*Sz_l[0]; 
  q_lr[4] = 1.224744871391589*tau_l[1]+0.7071067811865475*tau_l[0]; 
  q_cl[0] = 0.7071067811865475*D_c[0]-1.224744871391589*D_c[1]; 
  q_cl[1] = 0.7071067811865475*Sx_c[0]-1.224744871391589*Sx_c[1]; 
  q_cl[2] = 0.7071067811865475*Sy_c[0]-1.224744871391589*Sy_c[1]; 
  q_cl[3] = 0.7071067811865475*Sz_c[0]-1.224744871391589*Sz_c[1]; 
  q_cl[4] = 0.7071067811865475*tau_c[0]-1.224744871391589*tau_c[1]; 
  q_cr[0] = 1.224744871391589*D_c[1]+0.7071067811865475*D_c[0]; 
  q_cr[1] = 1.224744871391589*Sx_c[1]+0.7071067811865475*Sx_c[0]; 
  q_cr[2] = 1.224744871391589*Sy_c[1]+0.7071067811865475*Sy_c[0]; 
  q_cr[3] = 1.224744871391589*Sz_c[1]+0.7071067811865475*Sz_c[0]; 
  q_cr[4] = 1.224744871391589*tau_c[1]+0.7071067811865475*tau_c[0]; 
  q_rl[0] = 0.7071067811865475*D_r[0]-1.224744871391589*D_r[1]; 
  q_rl[1] = 0.7071067811865475*Sx_r[0]-1.224744871391589*Sx_r[1]; 
  q_rl[2] = 0.7071067811865475*Sy_r[0]-1.224744871391589*Sy_r[1]; 
  q_rl[3] = 0.7071067811865475*Sz_r[0]-1.224744871391589*Sz_r[1]; 
  q_rl[4] = 0.7071067811865475*tau_r[0]-1.224744871391589*tau_r[1]; 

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
  flux_D_l[0] = fhat_l[0]; 
  flux_D_r[0] = fhat_r[0]; 
  flux_Sx_l[0] = fhat_l[1]; 
  flux_Sx_r[0] = fhat_r[1]; 
  flux_Sy_l[0] = fhat_l[2]; 
  flux_Sy_r[0] = fhat_r[2]; 
  flux_Sz_l[0] = fhat_l[3]; 
  flux_Sz_r[0] = fhat_r[3]; 
  flux_tau_l[0] = fhat_l[4]; 
  flux_tau_r[0] = fhat_r[4]; 

  outD[0] += (0.7071067811865475*flux_D_l[0]-0.7071067811865475*flux_D_r[0])*dx1; 
  outD[1] += -(1.224744871391589*(flux_D_r[0]+flux_D_l[0])*dx1); 

  outSx[0] += (0.7071067811865475*flux_Sx_l[0]-0.7071067811865475*flux_Sx_r[0])*dx1; 
  outSx[1] += -(1.224744871391589*(flux_Sx_r[0]+flux_Sx_l[0])*dx1); 

  outSy[0] += (0.7071067811865475*flux_Sy_l[0]-0.7071067811865475*flux_Sy_r[0])*dx1; 
  outSy[1] += -(1.224744871391589*(flux_Sy_r[0]+flux_Sy_l[0])*dx1); 

  outSz[0] += (0.7071067811865475*flux_Sz_l[0]-0.7071067811865475*flux_Sz_r[0])*dx1; 
  outSz[1] += -(1.224744871391589*(flux_Sz_r[0]+flux_Sz_l[0])*dx1); 

  outtau[0] += (0.7071067811865475*flux_tau_l[0]-0.7071067811865475*flux_tau_r[0])*dx1; 
  outtau[1] += -(1.224744871391589*(flux_tau_r[0]+flux_tau_l[0])*dx1); 

  return 0.; 
} 
