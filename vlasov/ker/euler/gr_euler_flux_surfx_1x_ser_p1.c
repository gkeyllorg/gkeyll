#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH double gr_euler_flux_surfx_1x_ser_p1(const gkyl_gr_euler_inp *par, const double *dx, const double *jacob_pos_l, 
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, 
  const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the interface.
  // dx[NDIM]:   Cell spacing (computational).
  // jacob_pos_l/r: Position-map Jacobian per configuration direction of the cells left/right
  //             of the interface (cdim blocks of 2 equal entries).
  // frame:      Orthonormal frame, lenr and shift of the interface at each of its 1 surface
  //             Gauss-Legendre nodes (the lower face of the right cell).
  // dens:       At each surface node, sqrt(gamma) of the node over the trace there of the
  //             expansion of sqrt(gamma) of the left cell (dens[2 i]) and of the right cell
  //             (dens[2 i + 1]): the traces of the states times these are the states of the
  //             two sides with sqrt(gamma) of the node.
  // fluid_l/r:  sqrt(gamma) [D, S_x, S_y, S_z, tau], Fluid state in the cells left/right of the interface.
  // flux:       Output surface expansion of the numerical flux, along the coordinate
  //             direction ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 1 modes each).
  // Returns the CFL rate of the interface.

  const double *D_l = &fluid_l[0]; 
  const double *Sx_l = &fluid_l[2]; 
  const double *Sy_l = &fluid_l[4]; 
  const double *Sz_l = &fluid_l[6]; 
  const double *tau_l = &fluid_l[8]; 

  const double *D_r = &fluid_r[0]; 
  const double *Sx_r = &fluid_r[2]; 
  const double *Sy_r = &fluid_r[4]; 
  const double *Sz_r = &fluid_r[6]; 
  const double *tau_r = &fluid_r[8]; 

  double q_l[1][5] = {{0.0}}; 
  double q_l_local[1][5] = {{0.0}}; 
  double q_r[1][5] = {{0.0}}; 
  double q_r_local[1][5] = {{0.0}}; 
  double fhat_local[1][5] = {{0.0}}; 
  double fhat[1][5] = {{0.0}}; 

  q_l[0][0] = dens[0]*(1.224744871391589*D_l[1]+0.7071067811865475*D_l[0]); 
  q_l[0][1] = dens[0]*(1.224744871391589*Sx_l[1]+0.7071067811865475*Sx_l[0]); 
  q_l[0][2] = dens[0]*(1.224744871391589*Sy_l[1]+0.7071067811865475*Sy_l[0]); 
  q_l[0][3] = dens[0]*(1.224744871391589*Sz_l[1]+0.7071067811865475*Sz_l[0]); 
  q_l[0][4] = dens[0]*(1.224744871391589*tau_l[1]+0.7071067811865475*tau_l[0]); 
  q_r[0][0] = dens[1]*(0.7071067811865475*D_r[0]-1.224744871391589*D_r[1]); 
  q_r[0][1] = dens[1]*(0.7071067811865475*Sx_r[0]-1.224744871391589*Sx_r[1]); 
  q_r[0][2] = dens[1]*(0.7071067811865475*Sy_r[0]-1.224744871391589*Sy_r[1]); 
  q_r[0][3] = dens[1]*(0.7071067811865475*Sz_r[0]-1.224744871391589*Sz_r[1]); 
  q_r[0][4] = dens[1]*(0.7071067811865475*tau_r[0]-1.224744871391589*tau_r[1]); 
  gr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_l[0], q_l_local[0]); 
  gr_euler_frame_rot_to_local(frame[0].tau1, frame[0].tau2, frame[0].norm, q_r[0], q_r_local[0]); 

  double amax = 0.0; 
  amax = fmax(amax, gr_euler_numerical_flux(par->rp_type, &par->eos, q_l_local[0], q_r_local[0], frame[0].lenr, frame[0].shift[0], fhat_local[0])); 

  gr_euler_frame_rot_to_global(frame[0].tau1, frame[0].tau2, frame[0].norm, fhat_local[0], fhat[0]); 
  flux[0] = fhat[0][0]; 
  flux[1] = fhat[0][1]; 
  flux[2] = fhat[0][2]; 
  flux[3] = fhat[0][3]; 
  flux[4] = fhat[0][4]; 

  const double jacob_pos_min = fmin(jacob_pos_l[0], jacob_pos_r[0]); 
  return 3.0*amax/(dx[0]*jacob_pos_min); 
} 
