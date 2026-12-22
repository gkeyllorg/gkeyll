#include <gkyl_ten_moment_kernels.h> 
#include <gkyl_basis_ser_3x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double ten_moment_edge_flux_surfz_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, 
  int edge_sign, int ext_side, int is_wall, 
  const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver of the flux at the face.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 4 surface Gauss-Legendre nodes) takes frame[i]
  //             (norm, tau1, tau2, and lenr, the area element of the face).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // frame_ext:  Legs along which the momentum and the second moment of the exterior trace are
  //             taken at the same nodes: norm, tau1, tau2 of frame_ext[i] at node i (the rest
  //             is not read).
  // map_ext:    Terms of the map of the grid at the same nodes of the face of the boundary cell
  //             on its side ext_side.
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_side:   Face of the boundary cell whose trace is the exterior state of a copy edge
  //             (-1: its lower face; +1: its upper face).
  // is_wall:    1: reflecting wall; 0: copy edge.
  // fluid_skin: J [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz],
  //             Fluid state of the boundary cell.
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //             4 modes each).
  // Returns the CFL rate of the face.

  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 
  // The same for the face of the exterior trace: rjac[1] on the lower face of the cell, rjac[0]
  // on its upper face.
  const double es_ext = ext_side; 
  const int side_ext = (1 - ext_side)/2; 

  const double *rho_skin = &fluid_skin[0]; 
  const double *rhoux_skin = &fluid_skin[8]; 
  const double *rhouy_skin = &fluid_skin[16]; 
  const double *rhouz_skin = &fluid_skin[24]; 
  const double *Pxx_skin = &fluid_skin[32]; 
  const double *Pxy_skin = &fluid_skin[40]; 
  const double *Pxz_skin = &fluid_skin[48]; 
  const double *Pyy_skin = &fluid_skin[56]; 
  const double *Pyz_skin = &fluid_skin[64]; 
  const double *Pzz_skin = &fluid_skin[72]; 

  double q[4][10]; 
  double q_ext[4][10]; 
  q[0][0] = (0.3535533905932737*rho_skin[4]-0.3535533905932737*rho_skin[2]-0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es*(0.6123724356957944*rho_skin[7]-0.6123724356957944*rho_skin[6]-0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q_ext[0][0] = (0.3535533905932737*rho_skin[4]-0.3535533905932737*rho_skin[2]-0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es_ext*(0.6123724356957944*rho_skin[7]-0.6123724356957944*rho_skin[6]-0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q[1][0] = (-(0.3535533905932737*rho_skin[4])+0.3535533905932737*rho_skin[2]-0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es*(-(0.6123724356957944*rho_skin[7])+0.6123724356957944*rho_skin[6]-0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q_ext[1][0] = (-(0.3535533905932737*rho_skin[4])+0.3535533905932737*rho_skin[2]-0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es_ext*(-(0.6123724356957944*rho_skin[7])+0.6123724356957944*rho_skin[6]-0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q[2][0] = (-(0.3535533905932737*rho_skin[4])-0.3535533905932737*rho_skin[2]+0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es*(-(0.6123724356957944*rho_skin[7])-0.6123724356957944*rho_skin[6]+0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q_ext[2][0] = (-(0.3535533905932737*rho_skin[4])-0.3535533905932737*rho_skin[2]+0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es_ext*(-(0.6123724356957944*rho_skin[7])-0.6123724356957944*rho_skin[6]+0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q[3][0] = (0.3535533905932737*rho_skin[4]+0.3535533905932737*rho_skin[2]+0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es*(0.6123724356957944*rho_skin[7]+0.6123724356957944*rho_skin[6]+0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q_ext[3][0] = (0.3535533905932737*rho_skin[4]+0.3535533905932737*rho_skin[2]+0.3535533905932737*rho_skin[1]+0.3535533905932737*rho_skin[0])+es_ext*(0.6123724356957944*rho_skin[7]+0.6123724356957944*rho_skin[6]+0.6123724356957944*rho_skin[5]+0.6123724356957944*rho_skin[3]); 
  q[0][1] = (0.3535533905932737*rhoux_skin[4]-0.3535533905932737*rhoux_skin[2]-0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es*(0.6123724356957944*rhoux_skin[7]-0.6123724356957944*rhoux_skin[6]-0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q_ext[0][1] = (0.3535533905932737*rhoux_skin[4]-0.3535533905932737*rhoux_skin[2]-0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es_ext*(0.6123724356957944*rhoux_skin[7]-0.6123724356957944*rhoux_skin[6]-0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q[1][1] = (-(0.3535533905932737*rhoux_skin[4])+0.3535533905932737*rhoux_skin[2]-0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es*(-(0.6123724356957944*rhoux_skin[7])+0.6123724356957944*rhoux_skin[6]-0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q_ext[1][1] = (-(0.3535533905932737*rhoux_skin[4])+0.3535533905932737*rhoux_skin[2]-0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es_ext*(-(0.6123724356957944*rhoux_skin[7])+0.6123724356957944*rhoux_skin[6]-0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q[2][1] = (-(0.3535533905932737*rhoux_skin[4])-0.3535533905932737*rhoux_skin[2]+0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es*(-(0.6123724356957944*rhoux_skin[7])-0.6123724356957944*rhoux_skin[6]+0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q_ext[2][1] = (-(0.3535533905932737*rhoux_skin[4])-0.3535533905932737*rhoux_skin[2]+0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es_ext*(-(0.6123724356957944*rhoux_skin[7])-0.6123724356957944*rhoux_skin[6]+0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q[3][1] = (0.3535533905932737*rhoux_skin[4]+0.3535533905932737*rhoux_skin[2]+0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es*(0.6123724356957944*rhoux_skin[7]+0.6123724356957944*rhoux_skin[6]+0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q_ext[3][1] = (0.3535533905932737*rhoux_skin[4]+0.3535533905932737*rhoux_skin[2]+0.3535533905932737*rhoux_skin[1]+0.3535533905932737*rhoux_skin[0])+es_ext*(0.6123724356957944*rhoux_skin[7]+0.6123724356957944*rhoux_skin[6]+0.6123724356957944*rhoux_skin[5]+0.6123724356957944*rhoux_skin[3]); 
  q[0][2] = (0.3535533905932737*rhouy_skin[4]-0.3535533905932737*rhouy_skin[2]-0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es*(0.6123724356957944*rhouy_skin[7]-0.6123724356957944*rhouy_skin[6]-0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q_ext[0][2] = (0.3535533905932737*rhouy_skin[4]-0.3535533905932737*rhouy_skin[2]-0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es_ext*(0.6123724356957944*rhouy_skin[7]-0.6123724356957944*rhouy_skin[6]-0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q[1][2] = (-(0.3535533905932737*rhouy_skin[4])+0.3535533905932737*rhouy_skin[2]-0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es*(-(0.6123724356957944*rhouy_skin[7])+0.6123724356957944*rhouy_skin[6]-0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q_ext[1][2] = (-(0.3535533905932737*rhouy_skin[4])+0.3535533905932737*rhouy_skin[2]-0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es_ext*(-(0.6123724356957944*rhouy_skin[7])+0.6123724356957944*rhouy_skin[6]-0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q[2][2] = (-(0.3535533905932737*rhouy_skin[4])-0.3535533905932737*rhouy_skin[2]+0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es*(-(0.6123724356957944*rhouy_skin[7])-0.6123724356957944*rhouy_skin[6]+0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q_ext[2][2] = (-(0.3535533905932737*rhouy_skin[4])-0.3535533905932737*rhouy_skin[2]+0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es_ext*(-(0.6123724356957944*rhouy_skin[7])-0.6123724356957944*rhouy_skin[6]+0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q[3][2] = (0.3535533905932737*rhouy_skin[4]+0.3535533905932737*rhouy_skin[2]+0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es*(0.6123724356957944*rhouy_skin[7]+0.6123724356957944*rhouy_skin[6]+0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q_ext[3][2] = (0.3535533905932737*rhouy_skin[4]+0.3535533905932737*rhouy_skin[2]+0.3535533905932737*rhouy_skin[1]+0.3535533905932737*rhouy_skin[0])+es_ext*(0.6123724356957944*rhouy_skin[7]+0.6123724356957944*rhouy_skin[6]+0.6123724356957944*rhouy_skin[5]+0.6123724356957944*rhouy_skin[3]); 
  q[0][3] = (0.3535533905932737*rhouz_skin[4]-0.3535533905932737*rhouz_skin[2]-0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es*(0.6123724356957944*rhouz_skin[7]-0.6123724356957944*rhouz_skin[6]-0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q_ext[0][3] = (0.3535533905932737*rhouz_skin[4]-0.3535533905932737*rhouz_skin[2]-0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es_ext*(0.6123724356957944*rhouz_skin[7]-0.6123724356957944*rhouz_skin[6]-0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q[1][3] = (-(0.3535533905932737*rhouz_skin[4])+0.3535533905932737*rhouz_skin[2]-0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es*(-(0.6123724356957944*rhouz_skin[7])+0.6123724356957944*rhouz_skin[6]-0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q_ext[1][3] = (-(0.3535533905932737*rhouz_skin[4])+0.3535533905932737*rhouz_skin[2]-0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es_ext*(-(0.6123724356957944*rhouz_skin[7])+0.6123724356957944*rhouz_skin[6]-0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q[2][3] = (-(0.3535533905932737*rhouz_skin[4])-0.3535533905932737*rhouz_skin[2]+0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es*(-(0.6123724356957944*rhouz_skin[7])-0.6123724356957944*rhouz_skin[6]+0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q_ext[2][3] = (-(0.3535533905932737*rhouz_skin[4])-0.3535533905932737*rhouz_skin[2]+0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es_ext*(-(0.6123724356957944*rhouz_skin[7])-0.6123724356957944*rhouz_skin[6]+0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q[3][3] = (0.3535533905932737*rhouz_skin[4]+0.3535533905932737*rhouz_skin[2]+0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es*(0.6123724356957944*rhouz_skin[7]+0.6123724356957944*rhouz_skin[6]+0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q_ext[3][3] = (0.3535533905932737*rhouz_skin[4]+0.3535533905932737*rhouz_skin[2]+0.3535533905932737*rhouz_skin[1]+0.3535533905932737*rhouz_skin[0])+es_ext*(0.6123724356957944*rhouz_skin[7]+0.6123724356957944*rhouz_skin[6]+0.6123724356957944*rhouz_skin[5]+0.6123724356957944*rhouz_skin[3]); 
  q[0][4] = (0.3535533905932737*Pxx_skin[4]-0.3535533905932737*Pxx_skin[2]-0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es*(0.6123724356957944*Pxx_skin[7]-0.6123724356957944*Pxx_skin[6]-0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q_ext[0][4] = (0.3535533905932737*Pxx_skin[4]-0.3535533905932737*Pxx_skin[2]-0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es_ext*(0.6123724356957944*Pxx_skin[7]-0.6123724356957944*Pxx_skin[6]-0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q[1][4] = (-(0.3535533905932737*Pxx_skin[4])+0.3535533905932737*Pxx_skin[2]-0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es*(-(0.6123724356957944*Pxx_skin[7])+0.6123724356957944*Pxx_skin[6]-0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q_ext[1][4] = (-(0.3535533905932737*Pxx_skin[4])+0.3535533905932737*Pxx_skin[2]-0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es_ext*(-(0.6123724356957944*Pxx_skin[7])+0.6123724356957944*Pxx_skin[6]-0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q[2][4] = (-(0.3535533905932737*Pxx_skin[4])-0.3535533905932737*Pxx_skin[2]+0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es*(-(0.6123724356957944*Pxx_skin[7])-0.6123724356957944*Pxx_skin[6]+0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q_ext[2][4] = (-(0.3535533905932737*Pxx_skin[4])-0.3535533905932737*Pxx_skin[2]+0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es_ext*(-(0.6123724356957944*Pxx_skin[7])-0.6123724356957944*Pxx_skin[6]+0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q[3][4] = (0.3535533905932737*Pxx_skin[4]+0.3535533905932737*Pxx_skin[2]+0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es*(0.6123724356957944*Pxx_skin[7]+0.6123724356957944*Pxx_skin[6]+0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q_ext[3][4] = (0.3535533905932737*Pxx_skin[4]+0.3535533905932737*Pxx_skin[2]+0.3535533905932737*Pxx_skin[1]+0.3535533905932737*Pxx_skin[0])+es_ext*(0.6123724356957944*Pxx_skin[7]+0.6123724356957944*Pxx_skin[6]+0.6123724356957944*Pxx_skin[5]+0.6123724356957944*Pxx_skin[3]); 
  q[0][5] = (0.3535533905932737*Pxy_skin[4]-0.3535533905932737*Pxy_skin[2]-0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es*(0.6123724356957944*Pxy_skin[7]-0.6123724356957944*Pxy_skin[6]-0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q_ext[0][5] = (0.3535533905932737*Pxy_skin[4]-0.3535533905932737*Pxy_skin[2]-0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es_ext*(0.6123724356957944*Pxy_skin[7]-0.6123724356957944*Pxy_skin[6]-0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q[1][5] = (-(0.3535533905932737*Pxy_skin[4])+0.3535533905932737*Pxy_skin[2]-0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es*(-(0.6123724356957944*Pxy_skin[7])+0.6123724356957944*Pxy_skin[6]-0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q_ext[1][5] = (-(0.3535533905932737*Pxy_skin[4])+0.3535533905932737*Pxy_skin[2]-0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es_ext*(-(0.6123724356957944*Pxy_skin[7])+0.6123724356957944*Pxy_skin[6]-0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q[2][5] = (-(0.3535533905932737*Pxy_skin[4])-0.3535533905932737*Pxy_skin[2]+0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es*(-(0.6123724356957944*Pxy_skin[7])-0.6123724356957944*Pxy_skin[6]+0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q_ext[2][5] = (-(0.3535533905932737*Pxy_skin[4])-0.3535533905932737*Pxy_skin[2]+0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es_ext*(-(0.6123724356957944*Pxy_skin[7])-0.6123724356957944*Pxy_skin[6]+0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q[3][5] = (0.3535533905932737*Pxy_skin[4]+0.3535533905932737*Pxy_skin[2]+0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es*(0.6123724356957944*Pxy_skin[7]+0.6123724356957944*Pxy_skin[6]+0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q_ext[3][5] = (0.3535533905932737*Pxy_skin[4]+0.3535533905932737*Pxy_skin[2]+0.3535533905932737*Pxy_skin[1]+0.3535533905932737*Pxy_skin[0])+es_ext*(0.6123724356957944*Pxy_skin[7]+0.6123724356957944*Pxy_skin[6]+0.6123724356957944*Pxy_skin[5]+0.6123724356957944*Pxy_skin[3]); 
  q[0][6] = (0.3535533905932737*Pxz_skin[4]-0.3535533905932737*Pxz_skin[2]-0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es*(0.6123724356957944*Pxz_skin[7]-0.6123724356957944*Pxz_skin[6]-0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q_ext[0][6] = (0.3535533905932737*Pxz_skin[4]-0.3535533905932737*Pxz_skin[2]-0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es_ext*(0.6123724356957944*Pxz_skin[7]-0.6123724356957944*Pxz_skin[6]-0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q[1][6] = (-(0.3535533905932737*Pxz_skin[4])+0.3535533905932737*Pxz_skin[2]-0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es*(-(0.6123724356957944*Pxz_skin[7])+0.6123724356957944*Pxz_skin[6]-0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q_ext[1][6] = (-(0.3535533905932737*Pxz_skin[4])+0.3535533905932737*Pxz_skin[2]-0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es_ext*(-(0.6123724356957944*Pxz_skin[7])+0.6123724356957944*Pxz_skin[6]-0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q[2][6] = (-(0.3535533905932737*Pxz_skin[4])-0.3535533905932737*Pxz_skin[2]+0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es*(-(0.6123724356957944*Pxz_skin[7])-0.6123724356957944*Pxz_skin[6]+0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q_ext[2][6] = (-(0.3535533905932737*Pxz_skin[4])-0.3535533905932737*Pxz_skin[2]+0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es_ext*(-(0.6123724356957944*Pxz_skin[7])-0.6123724356957944*Pxz_skin[6]+0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q[3][6] = (0.3535533905932737*Pxz_skin[4]+0.3535533905932737*Pxz_skin[2]+0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es*(0.6123724356957944*Pxz_skin[7]+0.6123724356957944*Pxz_skin[6]+0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q_ext[3][6] = (0.3535533905932737*Pxz_skin[4]+0.3535533905932737*Pxz_skin[2]+0.3535533905932737*Pxz_skin[1]+0.3535533905932737*Pxz_skin[0])+es_ext*(0.6123724356957944*Pxz_skin[7]+0.6123724356957944*Pxz_skin[6]+0.6123724356957944*Pxz_skin[5]+0.6123724356957944*Pxz_skin[3]); 
  q[0][7] = (0.3535533905932737*Pyy_skin[4]-0.3535533905932737*Pyy_skin[2]-0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es*(0.6123724356957944*Pyy_skin[7]-0.6123724356957944*Pyy_skin[6]-0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q_ext[0][7] = (0.3535533905932737*Pyy_skin[4]-0.3535533905932737*Pyy_skin[2]-0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es_ext*(0.6123724356957944*Pyy_skin[7]-0.6123724356957944*Pyy_skin[6]-0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q[1][7] = (-(0.3535533905932737*Pyy_skin[4])+0.3535533905932737*Pyy_skin[2]-0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es*(-(0.6123724356957944*Pyy_skin[7])+0.6123724356957944*Pyy_skin[6]-0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q_ext[1][7] = (-(0.3535533905932737*Pyy_skin[4])+0.3535533905932737*Pyy_skin[2]-0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es_ext*(-(0.6123724356957944*Pyy_skin[7])+0.6123724356957944*Pyy_skin[6]-0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q[2][7] = (-(0.3535533905932737*Pyy_skin[4])-0.3535533905932737*Pyy_skin[2]+0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es*(-(0.6123724356957944*Pyy_skin[7])-0.6123724356957944*Pyy_skin[6]+0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q_ext[2][7] = (-(0.3535533905932737*Pyy_skin[4])-0.3535533905932737*Pyy_skin[2]+0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es_ext*(-(0.6123724356957944*Pyy_skin[7])-0.6123724356957944*Pyy_skin[6]+0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q[3][7] = (0.3535533905932737*Pyy_skin[4]+0.3535533905932737*Pyy_skin[2]+0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es*(0.6123724356957944*Pyy_skin[7]+0.6123724356957944*Pyy_skin[6]+0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q_ext[3][7] = (0.3535533905932737*Pyy_skin[4]+0.3535533905932737*Pyy_skin[2]+0.3535533905932737*Pyy_skin[1]+0.3535533905932737*Pyy_skin[0])+es_ext*(0.6123724356957944*Pyy_skin[7]+0.6123724356957944*Pyy_skin[6]+0.6123724356957944*Pyy_skin[5]+0.6123724356957944*Pyy_skin[3]); 
  q[0][8] = (0.3535533905932737*Pyz_skin[4]-0.3535533905932737*Pyz_skin[2]-0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es*(0.6123724356957944*Pyz_skin[7]-0.6123724356957944*Pyz_skin[6]-0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q_ext[0][8] = (0.3535533905932737*Pyz_skin[4]-0.3535533905932737*Pyz_skin[2]-0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es_ext*(0.6123724356957944*Pyz_skin[7]-0.6123724356957944*Pyz_skin[6]-0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q[1][8] = (-(0.3535533905932737*Pyz_skin[4])+0.3535533905932737*Pyz_skin[2]-0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es*(-(0.6123724356957944*Pyz_skin[7])+0.6123724356957944*Pyz_skin[6]-0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q_ext[1][8] = (-(0.3535533905932737*Pyz_skin[4])+0.3535533905932737*Pyz_skin[2]-0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es_ext*(-(0.6123724356957944*Pyz_skin[7])+0.6123724356957944*Pyz_skin[6]-0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q[2][8] = (-(0.3535533905932737*Pyz_skin[4])-0.3535533905932737*Pyz_skin[2]+0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es*(-(0.6123724356957944*Pyz_skin[7])-0.6123724356957944*Pyz_skin[6]+0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q_ext[2][8] = (-(0.3535533905932737*Pyz_skin[4])-0.3535533905932737*Pyz_skin[2]+0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es_ext*(-(0.6123724356957944*Pyz_skin[7])-0.6123724356957944*Pyz_skin[6]+0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q[3][8] = (0.3535533905932737*Pyz_skin[4]+0.3535533905932737*Pyz_skin[2]+0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es*(0.6123724356957944*Pyz_skin[7]+0.6123724356957944*Pyz_skin[6]+0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q_ext[3][8] = (0.3535533905932737*Pyz_skin[4]+0.3535533905932737*Pyz_skin[2]+0.3535533905932737*Pyz_skin[1]+0.3535533905932737*Pyz_skin[0])+es_ext*(0.6123724356957944*Pyz_skin[7]+0.6123724356957944*Pyz_skin[6]+0.6123724356957944*Pyz_skin[5]+0.6123724356957944*Pyz_skin[3]); 
  q[0][9] = (0.3535533905932737*Pzz_skin[4]-0.3535533905932737*Pzz_skin[2]-0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es*(0.6123724356957944*Pzz_skin[7]-0.6123724356957944*Pzz_skin[6]-0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q_ext[0][9] = (0.3535533905932737*Pzz_skin[4]-0.3535533905932737*Pzz_skin[2]-0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es_ext*(0.6123724356957944*Pzz_skin[7]-0.6123724356957944*Pzz_skin[6]-0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q[1][9] = (-(0.3535533905932737*Pzz_skin[4])+0.3535533905932737*Pzz_skin[2]-0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es*(-(0.6123724356957944*Pzz_skin[7])+0.6123724356957944*Pzz_skin[6]-0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q_ext[1][9] = (-(0.3535533905932737*Pzz_skin[4])+0.3535533905932737*Pzz_skin[2]-0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es_ext*(-(0.6123724356957944*Pzz_skin[7])+0.6123724356957944*Pzz_skin[6]-0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q[2][9] = (-(0.3535533905932737*Pzz_skin[4])-0.3535533905932737*Pzz_skin[2]+0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es*(-(0.6123724356957944*Pzz_skin[7])-0.6123724356957944*Pzz_skin[6]+0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q_ext[2][9] = (-(0.3535533905932737*Pzz_skin[4])-0.3535533905932737*Pzz_skin[2]+0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es_ext*(-(0.6123724356957944*Pzz_skin[7])-0.6123724356957944*Pzz_skin[6]+0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q[3][9] = (0.3535533905932737*Pzz_skin[4]+0.3535533905932737*Pzz_skin[2]+0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es*(0.6123724356957944*Pzz_skin[7]+0.6123724356957944*Pzz_skin[6]+0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 
  q_ext[3][9] = (0.3535533905932737*Pzz_skin[4]+0.3535533905932737*Pzz_skin[2]+0.3535533905932737*Pzz_skin[1]+0.3535533905932737*Pzz_skin[0])+es_ext*(0.6123724356957944*Pzz_skin[7]+0.6123724356957944*Pzz_skin[6]+0.6123724356957944*Pzz_skin[5]+0.6123724356957944*Pzz_skin[3]); 

  double flux_n[10][4]; 
  double rate = 0.0; 
  for (int i = 0; i < 4; ++i) { 
    const double rjac = map[i].rjac[side]; 
    const double rjac_ext = map_ext[i].rjac[side_ext]; 
    double q_local[10], q_ext_local[10], fhat_local[10], fhat[10], conorm[3], cotau1[3], cotau2[3]; 
    for (int k = 0; k < 10; ++k) { 
      q[i][k] *= rjac; 
      q_ext[i][k] *= rjac_ext; 
    } 
    gkyl_ten_moment_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    gkyl_ten_moment_frame_rot_to_local(frame_ext[i].tau1, frame_ext[i].tau2, frame_ext[i].norm, q_ext[i], q_ext_local); 
    double s = gkyl_ten_moment_frame_edge_numerical_flux(par->waves, par->num_waves, frame[i].lenr, 
      edge_sign, is_wall, q_local, q_ext_local, fhat_local); 
    rate = fmax(rate, rjac*s); 
    gkyl_gr_metric_point_recip_triple(frame[i].norm, frame[i].tau1, frame[i].tau2, conorm, cotau1, cotau2); 
    gkyl_ten_moment_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local, fhat); 
    for (int k = 0; k < 10; ++k) { 
      flux_n[k][i] = fhat[k]; 
    } 
  } 

  ser_3x_p1_upwind_quad_to_modal(flux_n[0], &flux[0]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[1], &flux[4]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[2], &flux[8]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[3], &flux[12]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[4], &flux[16]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[5], &flux[20]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[6], &flux[24]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[7], &flux[28]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[8], &flux[32]); 
  ser_3x_p1_upwind_quad_to_modal(flux_n[9], &flux[36]); 

  return 3.0*rate/dx[2]; 
} 
