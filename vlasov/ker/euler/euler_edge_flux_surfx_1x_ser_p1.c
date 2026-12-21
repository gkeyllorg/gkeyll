#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_edge_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx,
    const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map,
    const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext,
    int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin,
    double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2 with the index up, and
  //             lenr, the area element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // frame_ext:  Legs along which the momentum of the exterior trace is taken at the same nodes:
  //             norm, tau1, tau2 of frame_ext[i] at node i (the rest is not read).
  // map_ext:    Terms of the map of the grid at the same nodes of the face of the boundary cell
  //             on its side ext_side.
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_side:   Face of the boundary cell whose trace is the exterior state of an open edge
  //             (-1: its lower face; +1: its upper face).
  // edge_type:  Open edge, reflecting wall or absorbing wall.
  // fluid_skin: J [rho, S_x, S_y, S_z, E], Fluid state of the boundary cell (momentum
  //             with the index down in the basis of the chart).
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             (5 components, 1 modes each).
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
  const double *energy_skin = &fluid_skin[8]; 

  double q[1][5]; 
  double q_ext[1][5]; 
  q[0][0] = (0.7071067811865475*rho_skin[0])+es*(1.224744871391589*rho_skin[1]); 
  q_ext[0][0] = (0.7071067811865475*rho_skin[0])+es_ext*(1.224744871391589*rho_skin[1]); 
  q[0][1] = (0.7071067811865475*rhoux_skin[0])+es*(1.224744871391589*rhoux_skin[1]); 
  q_ext[0][1] = (0.7071067811865475*rhoux_skin[0])+es_ext*(1.224744871391589*rhoux_skin[1]); 
  q[0][2] = (0.7071067811865475*rhouy_skin[0])+es*(1.224744871391589*rhouy_skin[1]); 
  q_ext[0][2] = (0.7071067811865475*rhouy_skin[0])+es_ext*(1.224744871391589*rhouy_skin[1]); 
  q[0][3] = (0.7071067811865475*rhouz_skin[0])+es*(1.224744871391589*rhouz_skin[1]); 
  q_ext[0][3] = (0.7071067811865475*rhouz_skin[0])+es_ext*(1.224744871391589*rhouz_skin[1]); 
  q[0][4] = (0.7071067811865475*energy_skin[0])+es*(1.224744871391589*energy_skin[1]); 
  q_ext[0][4] = (0.7071067811865475*energy_skin[0])+es_ext*(1.224744871391589*energy_skin[1]); 

  double flux_n[5][1]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    const double rjac = map[i].rjac[side]; 
    const double rjac_ext = map_ext[i].rjac[side_ext]; 
    double q_local[5], q_ext_local[5], fhat_local[5], fhat[5], conorm[3], cotau1[3], cotau2[3]; 
    for (int k = 0; k < 5; ++k) { 
      q[i][k] *= rjac; 
      q_ext[i][k] *= rjac_ext; 
    } 
    gkyl_euler_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    gkyl_euler_frame_rot_to_local(frame_ext[i].tau1, frame_ext[i].tau2, frame_ext[i].norm, q_ext[i], q_ext_local); 
    double s = gkyl_euler_frame_edge_numerical_flux(par->waves, par->num_waves, par->gas_gamma, frame[i].lenr, edge_sign, edge_type, 
      q_local, q_ext_local, fhat_local); 
    rate = fmax(rate, rjac*s); 
    gkyl_gr_metric_point_recip_triple(frame[i].norm, frame[i].tau1, frame[i].tau2, conorm, cotau1, cotau2); 
    gkyl_euler_frame_rot_to_global(cotau1, cotau2, conorm, fhat_local, fhat); 
    for (int k = 0; k < 5; ++k) { 
      flux_n[k][i] = fhat[k]; 
    } 
  } 

  flux[0] = flux_n[0][0]; 
  flux[1] = flux_n[1][0]; 
  flux[2] = flux_n[2][0]; 
  flux[3] = flux_n[3][0]; 
  flux[4] = flux_n[4][0]; 

  return 3.0*rate/dx[0]; 
} 
