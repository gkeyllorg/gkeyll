#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx,
    const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign,
    const double *sign, const double *em, double* GKYL_RESTRICT flux) 
{ 
  // meq:       Riemann solver (numerical_flux), fraction tau of the Roe dissipation, speed of light c
  //            and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:  Cell spacing.
  // face:      Prepared faces of the boundary face: node i (of 1 surface Gauss-Legendre
  //            nodes) takes face[i].
  // map:       Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //            (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // edge_sign: -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //            the upper edge (the boundary cell is left of it).
  // sign:      Signs of the components of the reflection in the frame of the face.
  // em:        [Ex, Ey, Ez, Bx, By, Bz, phi, psi] without the Jacobian of the map
  //            (maxwell_divide_map_jac), in the boundary cell.
  // flux:      Output surface expansion of the numerical flux, along the coordinate
  //            direction (8 components, 1 modes each).
  // Returns the CFL rate of the face.

  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 

  const double *ex_c = &em[0]; 
  const double *ey_c = &em[4]; 
  const double *ez_c = &em[8]; 
  const double *bx_c = &em[12]; 
  const double *by_c = &em[16]; 
  const double *bz_c = &em[20]; 
  const double *phi_c = &em[24]; 
  const double *psi_c = &em[28]; 

  double q[8]; 
  q[0] = (1.5811388300841895*ex_c[2]+0.7071067811865475*ex_c[0])+es*(1.8708286933869707*ex_c[3]+1.224744871391589*ex_c[1]); 
  q[1] = (1.5811388300841895*ey_c[2]+0.7071067811865475*ey_c[0])+es*(1.8708286933869707*ey_c[3]+1.224744871391589*ey_c[1]); 
  q[2] = (1.5811388300841895*ez_c[2]+0.7071067811865475*ez_c[0])+es*(1.8708286933869707*ez_c[3]+1.224744871391589*ez_c[1]); 
  q[3] = (1.5811388300841895*bx_c[2]+0.7071067811865475*bx_c[0])+es*(1.8708286933869707*bx_c[3]+1.224744871391589*bx_c[1]); 
  q[4] = (1.5811388300841895*by_c[2]+0.7071067811865475*by_c[0])+es*(1.8708286933869707*by_c[3]+1.224744871391589*by_c[1]); 
  q[5] = (1.5811388300841895*bz_c[2]+0.7071067811865475*bz_c[0])+es*(1.8708286933869707*bz_c[3]+1.224744871391589*bz_c[1]); 
  q[6] = (1.5811388300841895*phi_c[2]+0.7071067811865475*phi_c[0])+es*(1.8708286933869707*phi_c[3]+1.224744871391589*phi_c[1]); 
  q[7] = (1.5811388300841895*psi_c[2]+0.7071067811865475*psi_c[0])+es*(1.8708286933869707*psi_c[3]+1.224744871391589*psi_c[1]); 

  double flux_n[8]; 
  double rate = 0.0; 
  for (int i = 0; i < 1; ++i) { 
    double fhat[8]; 
    double s = gkyl_maxwell_frame_face_wall_flux(meq->numerical_flux, meq->tau, meq->c, &face[i], sign, 
      edge_sign, &q[8*i], fhat); 
    rate = fmax(rate, 7.0*map[i].rjac[side]*s); 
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
