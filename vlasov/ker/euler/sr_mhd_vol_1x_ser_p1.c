#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void sr_mhd_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // par:       Equation of state, divergence scheme and speed c_h of the GLM correction.
  // fluid:     [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
  const double ch = par->divb == GKYL_MHD_DIVB_GLM ? par->ch : 0.0; 

  double qn[18]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[10], &qn[10]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[14], &qn[14]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[16], &qn[16]); 

  double fluxx[18]; 
  for (int q = 0; q < 2; ++q) { 
    const double qq[9] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q], qn[8 + q], qn[10 + q], qn[12 + q], qn[14 + q], qn[16 + q]}; 
    struct gkyl_sr_mhd_prim pq; 
    gkyl_sr_mhd_frame_prim(&par->eos, qq, &pq); 
    // Direction x along the normal: vector components in the order (x, y, z). 
    const double qx[9] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q], qn[8 + q], qn[10 + q], qn[12 + q], qn[14 + q], qn[16 + q]}; 
    double fx[9]; 
    struct gkyl_sr_mhd_prim px = pq; 
    px.u[0] = pq.u[0]; 
    px.v[0] = pq.v[0]; 
    px.b[0] = pq.b[0]; 
    px.u[1] = pq.u[1]; 
    px.v[1] = pq.v[1]; 
    px.b[1] = pq.b[1]; 
    px.u[2] = pq.u[2]; 
    px.v[2] = pq.v[2]; 
    px.b[2] = pq.b[2]; 
    gkyl_sr_mhd_frame_flux(ch, qx, &px, fx); 
    fluxx[q] = fx[0]; 
    fluxx[2 + q] = fx[1]; 
    fluxx[4 + q] = fx[2]; 
    fluxx[6 + q] = fx[3]; 
    fluxx[8 + q] = fx[4]; 
    fluxx[10 + q] = fx[5]; 
    fluxx[12 + q] = fx[6]; 
    fluxx[14 + q] = fx[7]; 
    fluxx[16 + q] = fx[8]; 
  } 

  double *outD = &out[0]; 
  outD[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outSx = &out[2]; 
  outSx[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outSy = &out[4]; 
  outSy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outSz = &out[6]; 
  outSz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  double *outtau = &out[8]; 
  outtau[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10; 

  double *outBx = &out[10]; 
  outBx[1] += 1.224744871391589*fluxx[11]*dx10+1.224744871391589*fluxx[10]*dx10; 

  double *outBy = &out[12]; 
  outBy[1] += 1.224744871391589*fluxx[13]*dx10+1.224744871391589*fluxx[12]*dx10; 

  double *outBz = &out[14]; 
  outBz[1] += 1.224744871391589*fluxx[15]*dx10+1.224744871391589*fluxx[14]*dx10; 

  double *outpsi = &out[16]; 
  outpsi[1] += 1.224744871391589*fluxx[17]*dx10+1.224744871391589*fluxx[16]*dx10; 

} 
