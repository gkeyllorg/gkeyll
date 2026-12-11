#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_flux_surfx_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx,
    const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face,
    int face_stride, const struct gkyl_dg_map_face *map, int map_stride, const double *em_l,
    const double *em_r, double* GKYL_RESTRICT flux) 
{ 
  // meq:           Riemann solver (rp_type), fraction tau of the Roe dissipation, speed of
  //                light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:      Cell spacing.
  // jacob_pos_l/r: Position-map Jacobian of the cells left/right of the interface.
  // face:          Prepared faces of the interface: node i (of 1 surface Gauss-Legendre nodes)
  //                takes face[i*face_stride].
  // face_stride:   1 for a face per node, 0 for one face of all nodes.
  // map:           Terms of the map of the grid at the nodes of the interface: node i takes
  //                map[i*map_stride] (rjac[0] of the left cell, rjac[1] of the right cell).
  // map_stride:    1 for terms per node, 0 for one set of terms of all nodes.
  // em_l/r:        [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian, in the cells left/right
  //                of the interface.
  // flux:          Output surface expansion of the numerical flux, along the coordinate
  //                direction (8 components, 1 modes each).
  // Returns the CFL rate of the interface.

  const double rjac_l = 1.0/jacob_pos_l[0]; 
  const double rjac_r = 1.0/jacob_pos_r[0]; 
  double rjac_l_n[1], rjac_r_n[1]; 
  for (int i = 0; i < 1; ++i) { 
    rjac_l_n[i] = rjac_l*map[i*map_stride].rjac[0]; 
    rjac_r_n[i] = rjac_r*map[i*map_stride].rjac[1]; 
  } 

  const double *ex_l = &em_l[0]; 
  const double *ey_l = &em_l[4]; 
  const double *ez_l = &em_l[8]; 
  const double *bx_l = &em_l[12]; 
  const double *by_l = &em_l[16]; 
  const double *bz_l = &em_l[20]; 
  const double *phi_l = &em_l[24]; 
  const double *psi_l = &em_l[28]; 

  const double *ex_r = &em_r[0]; 
  const double *ey_r = &em_r[4]; 
  const double *ez_r = &em_r[8]; 
  const double *bx_r = &em_r[12]; 
  const double *by_r = &em_r[16]; 
  const double *bz_r = &em_r[20]; 
  const double *phi_r = &em_r[24]; 
  const double *psi_r = &em_r[28]; 

  double q_l[8]; 
  double q_r[8]; 
  q_l[0] = rjac_l_n[0]*(1.8708286933869707*ex_l[3]+1.5811388300841895*ex_l[2]+1.224744871391589*ex_l[1]+0.7071067811865475*ex_l[0]); 
  q_l[1] = rjac_l_n[0]*(1.8708286933869707*ey_l[3]+1.5811388300841895*ey_l[2]+1.224744871391589*ey_l[1]+0.7071067811865475*ey_l[0]); 
  q_l[2] = rjac_l_n[0]*(1.8708286933869707*ez_l[3]+1.5811388300841895*ez_l[2]+1.224744871391589*ez_l[1]+0.7071067811865475*ez_l[0]); 
  q_l[3] = rjac_l_n[0]*(1.8708286933869707*bx_l[3]+1.5811388300841895*bx_l[2]+1.224744871391589*bx_l[1]+0.7071067811865475*bx_l[0]); 
  q_l[4] = rjac_l_n[0]*(1.8708286933869707*by_l[3]+1.5811388300841895*by_l[2]+1.224744871391589*by_l[1]+0.7071067811865475*by_l[0]); 
  q_l[5] = rjac_l_n[0]*(1.8708286933869707*bz_l[3]+1.5811388300841895*bz_l[2]+1.224744871391589*bz_l[1]+0.7071067811865475*bz_l[0]); 
  q_l[6] = rjac_l_n[0]*(1.8708286933869707*phi_l[3]+1.5811388300841895*phi_l[2]+1.224744871391589*phi_l[1]+0.7071067811865475*phi_l[0]); 
  q_l[7] = rjac_l_n[0]*(1.8708286933869707*psi_l[3]+1.5811388300841895*psi_l[2]+1.224744871391589*psi_l[1]+0.7071067811865475*psi_l[0]); 

  q_r[0] = rjac_r_n[0]*(-(1.8708286933869707*ex_r[3])+1.5811388300841895*ex_r[2]-1.224744871391589*ex_r[1]+0.7071067811865475*ex_r[0]); 
  q_r[1] = rjac_r_n[0]*(-(1.8708286933869707*ey_r[3])+1.5811388300841895*ey_r[2]-1.224744871391589*ey_r[1]+0.7071067811865475*ey_r[0]); 
  q_r[2] = rjac_r_n[0]*(-(1.8708286933869707*ez_r[3])+1.5811388300841895*ez_r[2]-1.224744871391589*ez_r[1]+0.7071067811865475*ez_r[0]); 
  q_r[3] = rjac_r_n[0]*(-(1.8708286933869707*bx_r[3])+1.5811388300841895*bx_r[2]-1.224744871391589*bx_r[1]+0.7071067811865475*bx_r[0]); 
  q_r[4] = rjac_r_n[0]*(-(1.8708286933869707*by_r[3])+1.5811388300841895*by_r[2]-1.224744871391589*by_r[1]+0.7071067811865475*by_r[0]); 
  q_r[5] = rjac_r_n[0]*(-(1.8708286933869707*bz_r[3])+1.5811388300841895*bz_r[2]-1.224744871391589*bz_r[1]+0.7071067811865475*bz_r[0]); 
  q_r[6] = rjac_r_n[0]*(-(1.8708286933869707*phi_r[3])+1.5811388300841895*phi_r[2]-1.224744871391589*phi_r[1]+0.7071067811865475*phi_r[0]); 
  q_r[7] = rjac_r_n[0]*(-(1.8708286933869707*psi_r[3])+1.5811388300841895*psi_r[2]-1.224744871391589*psi_r[1]+0.7071067811865475*psi_r[0]); 

  double flux_n[8]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    double fhat[8]; 
    double s = gkyl_maxwell_frame_face_flux(meq->rp_type, meq->tau, meq->c, &face[i*face_stride], 
      &q_l[8*i], &q_r[8*i], fhat); 
    rate = fmax(rate, 7.0*fmax(rjac_l_n[i], rjac_r_n[i])*s); 
    for (int k = 0; k < 8; ++k) { 
      flux_n[k*1 + i] = fhat[k]; 
    } 
  } 

  flux[0] = flux_n[0]; 
  flux[1] = flux_n[1]; 
  flux[2] = flux_n[2]; 
  flux[3] = flux_n[3]; 
  flux[4] = flux_n[4]; 
  flux[5] = flux_n[5]; 
  flux[6] = flux_n[6]; 
  flux[7] = flux_n[7]; 

  return rate/dx[0]; 
} 
