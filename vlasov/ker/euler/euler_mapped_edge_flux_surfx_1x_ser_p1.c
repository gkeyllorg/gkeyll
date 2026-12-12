#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_mapped_edge_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx,
    const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, int edge_sign,
    double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and adiabatic index.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (norm, tau1, tau2 with the index up, and
  //             lenr, the area element of the face).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_sign:   Sign of the normal momentum of the exterior state (+1: a copy of the trace of
  //             the boundary cell; -1: its reflection in a wall).
  // fluid_skin: J [rho, S_x, S_y, S_z, E], Fluid state of the boundary cell (momentum
  //             with the index down in the basis of the chart).
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             (5 components, 1 modes each).
  // Returns the CFL rate of the face.

  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 

  const double *rho_skin = &fluid_skin[0]; 
  const double *rhoux_skin = &fluid_skin[2]; 
  const double *rhouy_skin = &fluid_skin[4]; 
  const double *rhouz_skin = &fluid_skin[6]; 
  const double *energy_skin = &fluid_skin[8]; 

  double q[1][5]; 
  q[0][0] = (0.7071067811865475*rho_skin[0])+es*(1.224744871391589*rho_skin[1]); 
  q[0][1] = (0.7071067811865475*rhoux_skin[0])+es*(1.224744871391589*rhoux_skin[1]); 
  q[0][2] = (0.7071067811865475*rhouy_skin[0])+es*(1.224744871391589*rhouy_skin[1]); 
  q[0][3] = (0.7071067811865475*rhouz_skin[0])+es*(1.224744871391589*rhouz_skin[1]); 
  q[0][4] = (0.7071067811865475*energy_skin[0])+es*(1.224744871391589*energy_skin[1]); 

  double flux_n[5][1]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    const double rjac = map[i].rjac[side]; 
    double q_local[5], fhat_local[5], fhat[5], conorm[3], cotau1[3], cotau2[3]; 
    for (int k = 0; k < 5; ++k) { 
      q[i][k] *= rjac; 
    } 
    gkyl_euler_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    double s = gkyl_euler_frame_edge_numerical_flux(par->rp_type, par->gas_gamma, frame[i].lenr, edge_sign, ext_sign, 
      q_local, fhat_local); 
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
