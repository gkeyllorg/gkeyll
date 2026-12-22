#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH double mhd_edge_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, 
  const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, 
  int edge_sign, int ext_side, int is_wall, 
  const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver, adiabatic index, permeability, divergence scheme and speed c_h of the GLM
  //             correction of the flux at the face.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2, and lenr, the area
  //             element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // frame_ext:  Legs along which the momentum and the field of the exterior trace are taken at
  //             the same nodes: norm, tau1, tau2 of frame_ext[i] at node i (the rest is not
  //             read).
  // map_ext:    Terms of the map of the grid at the same nodes of the face of the boundary cell
  //             on its side ext_side.
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_side:   Face of the boundary cell whose trace is the exterior state of a copy edge
  //             (-1: its lower face; +1: its upper face).
  // is_wall:    1: perfectly conducting reflecting wall; 0: copy edge.
  // fluid_skin: J [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], Fluid state of the boundary
  //             cell.
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_E, F_Bx, F_By, F_Bz, F_psi], 1 modes each).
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
  const double *rhoux_skin = &fluid_skin[2]; 
  const double *rhouy_skin = &fluid_skin[4]; 
  const double *rhouz_skin = &fluid_skin[6]; 
  const double *E_skin = &fluid_skin[8]; 
  const double *Bx_skin = &fluid_skin[10]; 
  const double *By_skin = &fluid_skin[12]; 
  const double *Bz_skin = &fluid_skin[14]; 
  const double *psi_skin = &fluid_skin[16]; 

  double q[1][9]; 
  double q_ext[1][9]; 
  q[0][0] = (0.7071067811865475*rho_skin[0])+es*(1.224744871391589*rho_skin[1]); 
  q_ext[0][0] = (0.7071067811865475*rho_skin[0])+es_ext*(1.224744871391589*rho_skin[1]); 
  q[0][1] = (0.7071067811865475*rhoux_skin[0])+es*(1.224744871391589*rhoux_skin[1]); 
  q_ext[0][1] = (0.7071067811865475*rhoux_skin[0])+es_ext*(1.224744871391589*rhoux_skin[1]); 
  q[0][2] = (0.7071067811865475*rhouy_skin[0])+es*(1.224744871391589*rhouy_skin[1]); 
  q_ext[0][2] = (0.7071067811865475*rhouy_skin[0])+es_ext*(1.224744871391589*rhouy_skin[1]); 
  q[0][3] = (0.7071067811865475*rhouz_skin[0])+es*(1.224744871391589*rhouz_skin[1]); 
  q_ext[0][3] = (0.7071067811865475*rhouz_skin[0])+es_ext*(1.224744871391589*rhouz_skin[1]); 
  q[0][4] = (0.7071067811865475*E_skin[0])+es*(1.224744871391589*E_skin[1]); 
  q_ext[0][4] = (0.7071067811865475*E_skin[0])+es_ext*(1.224744871391589*E_skin[1]); 
  q[0][5] = (0.7071067811865475*Bx_skin[0])+es*(1.224744871391589*Bx_skin[1]); 
  q_ext[0][5] = (0.7071067811865475*Bx_skin[0])+es_ext*(1.224744871391589*Bx_skin[1]); 
  q[0][6] = (0.7071067811865475*By_skin[0])+es*(1.224744871391589*By_skin[1]); 
  q_ext[0][6] = (0.7071067811865475*By_skin[0])+es_ext*(1.224744871391589*By_skin[1]); 
  q[0][7] = (0.7071067811865475*Bz_skin[0])+es*(1.224744871391589*Bz_skin[1]); 
  q_ext[0][7] = (0.7071067811865475*Bz_skin[0])+es_ext*(1.224744871391589*Bz_skin[1]); 
  q[0][8] = (0.7071067811865475*psi_skin[0])+es*(1.224744871391589*psi_skin[1]); 
  q_ext[0][8] = (0.7071067811865475*psi_skin[0])+es_ext*(1.224744871391589*psi_skin[1]); 

  double flux_n[9][1]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    const double rjac = map[i].rjac[side]; 
    const double rjac_ext = map_ext[i].rjac[side_ext]; 
    double q_local[9], q_ext_local[9], fhat_local[9], fhat[9], conorm[3], cotau1[3], cotau2[3]; 
    for (int k = 0; k < 9; ++k) { 
      q[i][k] *= rjac; 
      q_ext[i][k] *= rjac_ext; 
    } 
    gkyl_mhd_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    gkyl_mhd_frame_rot_to_local(frame_ext[i].tau1, frame_ext[i].tau2, frame_ext[i].norm, q_ext[i], q_ext_local); 
    gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_local, q_local); 
    gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_ext_local, q_ext_local); 
    double s = gkyl_mhd_frame_edge_numerical_flux(par->waves, par->num_waves, par->divb, par->gas_gamma, 
      par->ch, frame[i].lenr, edge_sign, is_wall, q_local, q_ext_local, fhat_local); 
    gkyl_mhd_frame_scale_field(par->sqrt_mu0, fhat_local, fhat_local); 
    rate = fmax(rate, rjac*s); 
    gkyl_gr_metric_point_recip_triple(frame[i].norm, frame[i].tau1, frame[i].tau2, conorm, cotau1, cotau2); 
    gkyl_mhd_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local, fhat); 
    for (int k = 0; k < 9; ++k) { 
      flux_n[k][i] = fhat[k]; 
    } 
  } 

  flux[0] = flux_n[0][0]; 
  flux[1] = flux_n[1][0]; 
  flux[2] = flux_n[2][0]; 
  flux[3] = flux_n[3][0]; 
  flux[4] = flux_n[4][0]; 
  flux[5] = flux_n[5][0]; 
  flux[6] = flux_n[6][0]; 
  flux[7] = flux_n[7][0]; 
  flux[8] = flux_n[8][0]; 

  return 3.0*rate/dx[0]; 
} 
