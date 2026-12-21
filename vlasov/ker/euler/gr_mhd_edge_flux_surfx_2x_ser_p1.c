#include <gkyl_gr_mhd_kernels.h> 
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double gr_mhd_edge_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, 
  int edge_sign, int ext_side, int is_wall, 
  const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver (enum gkyl_wv_sr_mhd_rp), divergence scheme, equation of state
  //             and speed c_h of the GLM correction of the flux at the face.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frames of the face: node i (of 2 surface Gauss-Legendre nodes) takes frame[i]
  //             (orthonormal triple with the index up, lenr and shift times the area element
  //             of the face and sqrt(gamma)).
  // map:        Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // frame_ext:  Legs along which the exterior trace is taken at the same nodes: norm, tau1,
  //             tau2 of frame_ext[i] at node i (the rest is not read).
  // map_ext:    Terms of the map of the grid at the same nodes of the face of the boundary cell
  //             on its side ext_side.
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_side:   Face of the boundary cell whose trace gives the exterior state (-1: its lower
  //             face; +1: its upper face).
  // is_wall:    1: the edge is a perfectly conducting wall at rest in the coordinates of the
  //             spacetime; 0: it is open to the exterior state.
  // fluid_skin: J [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], Fluid state of the boundary
  //             cell (momentum with the index down, field with the index up, in the basis
  //             of the chart).
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             ([F_D, F_Sx, F_Sy, F_Sz, F_tau, F_Bx, F_By, F_Bz, F_psi], 2 modes each).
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
  const double *Sx_skin = &fluid_skin[4]; 
  const double *Sy_skin = &fluid_skin[8]; 
  const double *Sz_skin = &fluid_skin[12]; 
  const double *tau_skin = &fluid_skin[16]; 
  const double *Bx_skin = &fluid_skin[20]; 
  const double *By_skin = &fluid_skin[24]; 
  const double *Bz_skin = &fluid_skin[28]; 
  const double *psi_skin = &fluid_skin[32]; 

  double q[2][9]; 
  double q_ext[2][9]; 
  q[0][0] = (0.5*D_skin[0]-0.5*D_skin[2])+es*(0.8660254037844386*D_skin[1]-0.8660254037844386*D_skin[3]); 
  q_ext[0][0] = (0.5*D_skin[0]-0.5*D_skin[2])+es_ext*(0.8660254037844386*D_skin[1]-0.8660254037844386*D_skin[3]); 
  q[1][0] = (0.5*D_skin[2]+0.5*D_skin[0])+es*(0.8660254037844386*D_skin[3]+0.8660254037844386*D_skin[1]); 
  q_ext[1][0] = (0.5*D_skin[2]+0.5*D_skin[0])+es_ext*(0.8660254037844386*D_skin[3]+0.8660254037844386*D_skin[1]); 
  q[0][1] = (0.5*Sx_skin[0]-0.5*Sx_skin[2])+es*(0.8660254037844386*Sx_skin[1]-0.8660254037844386*Sx_skin[3]); 
  q_ext[0][1] = (0.5*Sx_skin[0]-0.5*Sx_skin[2])+es_ext*(0.8660254037844386*Sx_skin[1]-0.8660254037844386*Sx_skin[3]); 
  q[1][1] = (0.5*Sx_skin[2]+0.5*Sx_skin[0])+es*(0.8660254037844386*Sx_skin[3]+0.8660254037844386*Sx_skin[1]); 
  q_ext[1][1] = (0.5*Sx_skin[2]+0.5*Sx_skin[0])+es_ext*(0.8660254037844386*Sx_skin[3]+0.8660254037844386*Sx_skin[1]); 
  q[0][2] = (0.5*Sy_skin[0]-0.5*Sy_skin[2])+es*(0.8660254037844386*Sy_skin[1]-0.8660254037844386*Sy_skin[3]); 
  q_ext[0][2] = (0.5*Sy_skin[0]-0.5*Sy_skin[2])+es_ext*(0.8660254037844386*Sy_skin[1]-0.8660254037844386*Sy_skin[3]); 
  q[1][2] = (0.5*Sy_skin[2]+0.5*Sy_skin[0])+es*(0.8660254037844386*Sy_skin[3]+0.8660254037844386*Sy_skin[1]); 
  q_ext[1][2] = (0.5*Sy_skin[2]+0.5*Sy_skin[0])+es_ext*(0.8660254037844386*Sy_skin[3]+0.8660254037844386*Sy_skin[1]); 
  q[0][3] = (0.5*Sz_skin[0]-0.5*Sz_skin[2])+es*(0.8660254037844386*Sz_skin[1]-0.8660254037844386*Sz_skin[3]); 
  q_ext[0][3] = (0.5*Sz_skin[0]-0.5*Sz_skin[2])+es_ext*(0.8660254037844386*Sz_skin[1]-0.8660254037844386*Sz_skin[3]); 
  q[1][3] = (0.5*Sz_skin[2]+0.5*Sz_skin[0])+es*(0.8660254037844386*Sz_skin[3]+0.8660254037844386*Sz_skin[1]); 
  q_ext[1][3] = (0.5*Sz_skin[2]+0.5*Sz_skin[0])+es_ext*(0.8660254037844386*Sz_skin[3]+0.8660254037844386*Sz_skin[1]); 
  q[0][4] = (0.5*tau_skin[0]-0.5*tau_skin[2])+es*(0.8660254037844386*tau_skin[1]-0.8660254037844386*tau_skin[3]); 
  q_ext[0][4] = (0.5*tau_skin[0]-0.5*tau_skin[2])+es_ext*(0.8660254037844386*tau_skin[1]-0.8660254037844386*tau_skin[3]); 
  q[1][4] = (0.5*tau_skin[2]+0.5*tau_skin[0])+es*(0.8660254037844386*tau_skin[3]+0.8660254037844386*tau_skin[1]); 
  q_ext[1][4] = (0.5*tau_skin[2]+0.5*tau_skin[0])+es_ext*(0.8660254037844386*tau_skin[3]+0.8660254037844386*tau_skin[1]); 
  q[0][5] = (0.5*Bx_skin[0]-0.5*Bx_skin[2])+es*(0.8660254037844386*Bx_skin[1]-0.8660254037844386*Bx_skin[3]); 
  q_ext[0][5] = (0.5*Bx_skin[0]-0.5*Bx_skin[2])+es_ext*(0.8660254037844386*Bx_skin[1]-0.8660254037844386*Bx_skin[3]); 
  q[1][5] = (0.5*Bx_skin[2]+0.5*Bx_skin[0])+es*(0.8660254037844386*Bx_skin[3]+0.8660254037844386*Bx_skin[1]); 
  q_ext[1][5] = (0.5*Bx_skin[2]+0.5*Bx_skin[0])+es_ext*(0.8660254037844386*Bx_skin[3]+0.8660254037844386*Bx_skin[1]); 
  q[0][6] = (0.5*By_skin[0]-0.5*By_skin[2])+es*(0.8660254037844386*By_skin[1]-0.8660254037844386*By_skin[3]); 
  q_ext[0][6] = (0.5*By_skin[0]-0.5*By_skin[2])+es_ext*(0.8660254037844386*By_skin[1]-0.8660254037844386*By_skin[3]); 
  q[1][6] = (0.5*By_skin[2]+0.5*By_skin[0])+es*(0.8660254037844386*By_skin[3]+0.8660254037844386*By_skin[1]); 
  q_ext[1][6] = (0.5*By_skin[2]+0.5*By_skin[0])+es_ext*(0.8660254037844386*By_skin[3]+0.8660254037844386*By_skin[1]); 
  q[0][7] = (0.5*Bz_skin[0]-0.5*Bz_skin[2])+es*(0.8660254037844386*Bz_skin[1]-0.8660254037844386*Bz_skin[3]); 
  q_ext[0][7] = (0.5*Bz_skin[0]-0.5*Bz_skin[2])+es_ext*(0.8660254037844386*Bz_skin[1]-0.8660254037844386*Bz_skin[3]); 
  q[1][7] = (0.5*Bz_skin[2]+0.5*Bz_skin[0])+es*(0.8660254037844386*Bz_skin[3]+0.8660254037844386*Bz_skin[1]); 
  q_ext[1][7] = (0.5*Bz_skin[2]+0.5*Bz_skin[0])+es_ext*(0.8660254037844386*Bz_skin[3]+0.8660254037844386*Bz_skin[1]); 
  q[0][8] = (0.5*psi_skin[0]-0.5*psi_skin[2])+es*(0.8660254037844386*psi_skin[1]-0.8660254037844386*psi_skin[3]); 
  q_ext[0][8] = (0.5*psi_skin[0]-0.5*psi_skin[2])+es_ext*(0.8660254037844386*psi_skin[1]-0.8660254037844386*psi_skin[3]); 
  q[1][8] = (0.5*psi_skin[2]+0.5*psi_skin[0])+es*(0.8660254037844386*psi_skin[3]+0.8660254037844386*psi_skin[1]); 
  q_ext[1][8] = (0.5*psi_skin[2]+0.5*psi_skin[0])+es_ext*(0.8660254037844386*psi_skin[3]+0.8660254037844386*psi_skin[1]); 

  const enum gkyl_wv_sr_mhd_rp rp_type = (enum gkyl_wv_sr_mhd_rp)par->rp_type; 
  double flux_n[9][2]; 
  double rate = 0.0; 
  for (int i = 0; i < 2; ++i) { 
    const double rjac = map[i].rjac[side]; 
    const double rjac_ext = map_ext[i].rjac[side_ext]; 
    double fhat[9]; 
    for (int k = 0; k < 9; ++k) { 
      q[i][k] *= rjac; 
      q_ext[i][k] *= rjac_ext; 
    } 
    double s = gr_mhd_node_edge_flux(rp_type, par->divb, &par->eos, par->ch, &frame[i], &frame_ext[i], 
      edge_sign, is_wall, q[i], q_ext[i], fhat); 
    rate = fmax(rate, rjac*s); 
    for (int k = 0; k < 9; ++k) { 
      flux_n[k][i] = fhat[k]; 
    } 
  } 

  ser_2x_p1_upwind_quad_to_modal(flux_n[0], &flux[0]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[1], &flux[2]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[2], &flux[4]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[3], &flux[6]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[4], &flux[8]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[5], &flux[10]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[6], &flux[12]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[7], &flux[14]); 
  ser_2x_p1_upwind_quad_to_modal(flux_n[8], &flux[16]); 

  return 3.0*rate/dx[0]; 
} 
