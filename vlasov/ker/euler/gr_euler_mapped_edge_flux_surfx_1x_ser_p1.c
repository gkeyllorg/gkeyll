#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH double gr_euler_mapped_edge_flux_surfx_1x_ser_p1(const gkyl_gr_euler_inp *par, const double *dx, 
  const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, int edge_sign, 
  double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux) 
{ 
  // par:        Riemann solver and equation of state of the flux at the face.
  // dx[NDIM]:   Cell spacing (computational).
  // frame:      Frame of the face, a point: frame[0] (orthonormal triple with the index up,
  //             lenr and shift times the area element of the face and sqrt(gamma)).
  // map:        Terms of the map of the grid at the face: map[0]
  //             (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // edge_sign:  -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //             the upper edge (the boundary cell is left of it).
  // ext_sign:   Sign of the normal momentum of the exterior state (+1: a copy of the trace of
  //             the boundary cell; -1: its mirror image in the frame of the face).
  // fluid_skin: J [D, S_x, S_y, S_z, tau], Fluid state of the boundary cell (momentum
  //             with the index down in the basis of the chart).
  // flux:       Output surface expansion of the flux, along the direction of the grid
  //             ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 1 modes each).
  // Returns the CFL rate of the face.

  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 

  const double *D_skin = &fluid_skin[0]; 
  const double *Sx_skin = &fluid_skin[2]; 
  const double *Sy_skin = &fluid_skin[4]; 
  const double *Sz_skin = &fluid_skin[6]; 
  const double *tau_skin = &fluid_skin[8]; 

  double q[1][5]; 
  q[0][0] = (0.7071067811865475*D_skin[0])+es*(1.224744871391589*D_skin[1]); 
  q[0][1] = (0.7071067811865475*Sx_skin[0])+es*(1.224744871391589*Sx_skin[1]); 
  q[0][2] = (0.7071067811865475*Sy_skin[0])+es*(1.224744871391589*Sy_skin[1]); 
  q[0][3] = (0.7071067811865475*Sz_skin[0])+es*(1.224744871391589*Sz_skin[1]); 
  q[0][4] = (0.7071067811865475*tau_skin[0])+es*(1.224744871391589*tau_skin[1]); 

  double flux_n[5][1]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    const double rjac = map[i].rjac[side]; 
    double q_local[5], fhat_local[5], fhat[5]; 
    for (int k = 0; k < 5; ++k) { 
      q[i][k] *= rjac; 
    } 
    gr_euler_frame_rot_to_local(frame[i].tau1, frame[i].tau2, frame[i].norm, q[i], q_local); 
    double s = gr_euler_edge_numerical_flux(par->rp_type, &par->eos, frame[i].lenr, frame[i].shift[0], 
      edge_sign, ext_sign, q_local, fhat_local); 
    rate = fmax(rate, rjac*s); 
    gr_euler_frame_rot_to_global(frame[i].tau1, frame[i].tau2, frame[i].norm, fhat_local, fhat); 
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
