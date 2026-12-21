#include <gkyl_gr_euler_kernels.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double gr_euler_edge_flux_surfx_3x_ser_p1(const gkyl_gr_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, 
  int edge_sign, int ext_side, int is_wall, 
  const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the face.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (orthonormal triple with the index up, lenr and shift times the area element
  //             of the face and sqrt(gamma)).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // frame_ext:  Legs along which the momentum of the exterior trace is taken at the same nodes:
  //             norm, tau1, tau2 of frame_ext[i] at node i (the rest is not read).
  // map_ext:    Terms of the map of the grid at the same nodes of the face of the boundary cell
  //             on its side ext_side.
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_side:   Face of the boundary cell whose trace gives the exterior state (-1: its lower
  //             face; +1: its upper face).
  // is_wall:    1: the edge is a wall at rest in the coordinates of the spacetime; 0: it is open
  //             to the exterior state.
  // fluid_skin: J [D, S_x, S_y, S_z, tau], Fluid state of the boundary cell (momentum
  //             with the index down in the basis of the chart).
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 4 modes each).
  // Returns the CFL rate of the face.

  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 
  // The same for the face of the exterior trace: rjac[1] on the lower face of the cell, rjac[0]
  // on its upper face.
  const double es_ext = ext_side; 
  const int side_ext = (1 - ext_side)/2; 

  const double *D_skin = &fluid_skin[0]; 
  const double *Sx_skin = &fluid_skin[8]; 
  const double *Sy_skin = &fluid_skin[16]; 
  const double *Sz_skin = &fluid_skin[24]; 
  const double *tau_skin = &fluid_skin[32]; 

  double q[4][5]; 
  double q_ext[4][5]; 
  q[0][0] = (0.3535533905932737*D_skin[6]-0.3535533905932737*D_skin[3]-0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es*(0.6123724356957944*D_skin[7]-0.6123724356957944*D_skin[5]-0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q_ext[0][0] = (0.3535533905932737*D_skin[6]-0.3535533905932737*D_skin[3]-0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es_ext*(0.6123724356957944*D_skin[7]-0.6123724356957944*D_skin[5]-0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q[1][0] = (-(0.3535533905932737*D_skin[6])+0.3535533905932737*D_skin[3]-0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es*(-(0.6123724356957944*D_skin[7])+0.6123724356957944*D_skin[5]-0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q_ext[1][0] = (-(0.3535533905932737*D_skin[6])+0.3535533905932737*D_skin[3]-0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es_ext*(-(0.6123724356957944*D_skin[7])+0.6123724356957944*D_skin[5]-0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q[2][0] = (-(0.3535533905932737*D_skin[6])-0.3535533905932737*D_skin[3]+0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es*(-(0.6123724356957944*D_skin[7])-0.6123724356957944*D_skin[5]+0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q_ext[2][0] = (-(0.3535533905932737*D_skin[6])-0.3535533905932737*D_skin[3]+0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es_ext*(-(0.6123724356957944*D_skin[7])-0.6123724356957944*D_skin[5]+0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q[3][0] = (0.3535533905932737*D_skin[6]+0.3535533905932737*D_skin[3]+0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es*(0.6123724356957944*D_skin[7]+0.6123724356957944*D_skin[5]+0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q_ext[3][0] = (0.3535533905932737*D_skin[6]+0.3535533905932737*D_skin[3]+0.3535533905932737*D_skin[2]+0.3535533905932737*D_skin[0])+es_ext*(0.6123724356957944*D_skin[7]+0.6123724356957944*D_skin[5]+0.6123724356957944*D_skin[4]+0.6123724356957944*D_skin[1]); 
  q[0][1] = (0.3535533905932737*Sx_skin[6]-0.3535533905932737*Sx_skin[3]-0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es*(0.6123724356957944*Sx_skin[7]-0.6123724356957944*Sx_skin[5]-0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q_ext[0][1] = (0.3535533905932737*Sx_skin[6]-0.3535533905932737*Sx_skin[3]-0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es_ext*(0.6123724356957944*Sx_skin[7]-0.6123724356957944*Sx_skin[5]-0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q[1][1] = (-(0.3535533905932737*Sx_skin[6])+0.3535533905932737*Sx_skin[3]-0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es*(-(0.6123724356957944*Sx_skin[7])+0.6123724356957944*Sx_skin[5]-0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q_ext[1][1] = (-(0.3535533905932737*Sx_skin[6])+0.3535533905932737*Sx_skin[3]-0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es_ext*(-(0.6123724356957944*Sx_skin[7])+0.6123724356957944*Sx_skin[5]-0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q[2][1] = (-(0.3535533905932737*Sx_skin[6])-0.3535533905932737*Sx_skin[3]+0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es*(-(0.6123724356957944*Sx_skin[7])-0.6123724356957944*Sx_skin[5]+0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q_ext[2][1] = (-(0.3535533905932737*Sx_skin[6])-0.3535533905932737*Sx_skin[3]+0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es_ext*(-(0.6123724356957944*Sx_skin[7])-0.6123724356957944*Sx_skin[5]+0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q[3][1] = (0.3535533905932737*Sx_skin[6]+0.3535533905932737*Sx_skin[3]+0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es*(0.6123724356957944*Sx_skin[7]+0.6123724356957944*Sx_skin[5]+0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q_ext[3][1] = (0.3535533905932737*Sx_skin[6]+0.3535533905932737*Sx_skin[3]+0.3535533905932737*Sx_skin[2]+0.3535533905932737*Sx_skin[0])+es_ext*(0.6123724356957944*Sx_skin[7]+0.6123724356957944*Sx_skin[5]+0.6123724356957944*Sx_skin[4]+0.6123724356957944*Sx_skin[1]); 
  q[0][2] = (0.3535533905932737*Sy_skin[6]-0.3535533905932737*Sy_skin[3]-0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es*(0.6123724356957944*Sy_skin[7]-0.6123724356957944*Sy_skin[5]-0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q_ext[0][2] = (0.3535533905932737*Sy_skin[6]-0.3535533905932737*Sy_skin[3]-0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es_ext*(0.6123724356957944*Sy_skin[7]-0.6123724356957944*Sy_skin[5]-0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q[1][2] = (-(0.3535533905932737*Sy_skin[6])+0.3535533905932737*Sy_skin[3]-0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es*(-(0.6123724356957944*Sy_skin[7])+0.6123724356957944*Sy_skin[5]-0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q_ext[1][2] = (-(0.3535533905932737*Sy_skin[6])+0.3535533905932737*Sy_skin[3]-0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es_ext*(-(0.6123724356957944*Sy_skin[7])+0.6123724356957944*Sy_skin[5]-0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q[2][2] = (-(0.3535533905932737*Sy_skin[6])-0.3535533905932737*Sy_skin[3]+0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es*(-(0.6123724356957944*Sy_skin[7])-0.6123724356957944*Sy_skin[5]+0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q_ext[2][2] = (-(0.3535533905932737*Sy_skin[6])-0.3535533905932737*Sy_skin[3]+0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es_ext*(-(0.6123724356957944*Sy_skin[7])-0.6123724356957944*Sy_skin[5]+0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q[3][2] = (0.3535533905932737*Sy_skin[6]+0.3535533905932737*Sy_skin[3]+0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es*(0.6123724356957944*Sy_skin[7]+0.6123724356957944*Sy_skin[5]+0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q_ext[3][2] = (0.3535533905932737*Sy_skin[6]+0.3535533905932737*Sy_skin[3]+0.3535533905932737*Sy_skin[2]+0.3535533905932737*Sy_skin[0])+es_ext*(0.6123724356957944*Sy_skin[7]+0.6123724356957944*Sy_skin[5]+0.6123724356957944*Sy_skin[4]+0.6123724356957944*Sy_skin[1]); 
  q[0][3] = (0.3535533905932737*Sz_skin[6]-0.3535533905932737*Sz_skin[3]-0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es*(0.6123724356957944*Sz_skin[7]-0.6123724356957944*Sz_skin[5]-0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q_ext[0][3] = (0.3535533905932737*Sz_skin[6]-0.3535533905932737*Sz_skin[3]-0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es_ext*(0.6123724356957944*Sz_skin[7]-0.6123724356957944*Sz_skin[5]-0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q[1][3] = (-(0.3535533905932737*Sz_skin[6])+0.3535533905932737*Sz_skin[3]-0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es*(-(0.6123724356957944*Sz_skin[7])+0.6123724356957944*Sz_skin[5]-0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q_ext[1][3] = (-(0.3535533905932737*Sz_skin[6])+0.3535533905932737*Sz_skin[3]-0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es_ext*(-(0.6123724356957944*Sz_skin[7])+0.6123724356957944*Sz_skin[5]-0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q[2][3] = (-(0.3535533905932737*Sz_skin[6])-0.3535533905932737*Sz_skin[3]+0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es*(-(0.6123724356957944*Sz_skin[7])-0.6123724356957944*Sz_skin[5]+0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q_ext[2][3] = (-(0.3535533905932737*Sz_skin[6])-0.3535533905932737*Sz_skin[3]+0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es_ext*(-(0.6123724356957944*Sz_skin[7])-0.6123724356957944*Sz_skin[5]+0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q[3][3] = (0.3535533905932737*Sz_skin[6]+0.3535533905932737*Sz_skin[3]+0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es*(0.6123724356957944*Sz_skin[7]+0.6123724356957944*Sz_skin[5]+0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q_ext[3][3] = (0.3535533905932737*Sz_skin[6]+0.3535533905932737*Sz_skin[3]+0.3535533905932737*Sz_skin[2]+0.3535533905932737*Sz_skin[0])+es_ext*(0.6123724356957944*Sz_skin[7]+0.6123724356957944*Sz_skin[5]+0.6123724356957944*Sz_skin[4]+0.6123724356957944*Sz_skin[1]); 
  q[0][4] = (0.3535533905932737*tau_skin[6]-0.3535533905932737*tau_skin[3]-0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es*(0.6123724356957944*tau_skin[7]-0.6123724356957944*tau_skin[5]-0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q_ext[0][4] = (0.3535533905932737*tau_skin[6]-0.3535533905932737*tau_skin[3]-0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es_ext*(0.6123724356957944*tau_skin[7]-0.6123724356957944*tau_skin[5]-0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q[1][4] = (-(0.3535533905932737*tau_skin[6])+0.3535533905932737*tau_skin[3]-0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es*(-(0.6123724356957944*tau_skin[7])+0.6123724356957944*tau_skin[5]-0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q_ext[1][4] = (-(0.3535533905932737*tau_skin[6])+0.3535533905932737*tau_skin[3]-0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es_ext*(-(0.6123724356957944*tau_skin[7])+0.6123724356957944*tau_skin[5]-0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q[2][4] = (-(0.3535533905932737*tau_skin[6])-0.3535533905932737*tau_skin[3]+0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es*(-(0.6123724356957944*tau_skin[7])-0.6123724356957944*tau_skin[5]+0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q_ext[2][4] = (-(0.3535533905932737*tau_skin[6])-0.3535533905932737*tau_skin[3]+0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es_ext*(-(0.6123724356957944*tau_skin[7])-0.6123724356957944*tau_skin[5]+0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q[3][4] = (0.3535533905932737*tau_skin[6]+0.3535533905932737*tau_skin[3]+0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es*(0.6123724356957944*tau_skin[7]+0.6123724356957944*tau_skin[5]+0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 
  q_ext[3][4] = (0.3535533905932737*tau_skin[6]+0.3535533905932737*tau_skin[3]+0.3535533905932737*tau_skin[2]+0.3535533905932737*tau_skin[0])+es_ext*(0.6123724356957944*tau_skin[7]+0.6123724356957944*tau_skin[5]+0.6123724356957944*tau_skin[4]+0.6123724356957944*tau_skin[1]); 

  double flux_n[5][4]; 
  double rate = 0.0; 
  for (int i = 0; i < 4; ++i) { 
    const double rjac = map[i].rjac[side]; 
    const double rjac_ext = map_ext[i].rjac[side_ext]; 
    double q_local[5], q_ext_local[5], fhat_local[5], fhat[5]; 
    for (int k = 0; k < 5; ++k) { 
      q[i][k] *= rjac; 
      q_ext[i][k] *= rjac_ext; 
    } 
    gr_euler_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    gr_euler_frame_rot_to_local(frame_ext[i].tau1, frame_ext[i].tau2, frame_ext[i].norm, q_ext[i], q_ext_local); 
    double s = gr_euler_edge_numerical_flux(par->numerical_flux, &par->eos, frame[i].lenr, frame[i].shift[0], 
      edge_sign, is_wall, q_local, q_ext_local, fhat_local); 
    rate = fmax(rate, rjac*s); 
    gr_euler_frame_rot_to_global(frame[i].tau1, frame[i].tau2, frame[i].norm, fhat_local, fhat); 
    for (int k = 0; k < 5; ++k) { 
      flux_n[k][i] = fhat[k]; 
    } 
  } 

  ser_3x_p1_upwind_quad_to_modal(flux_n[0], &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[1], &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[2], &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[3], &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[4], &flux[16]); 

  return 3.0*rate/dx[0]; 
} 
