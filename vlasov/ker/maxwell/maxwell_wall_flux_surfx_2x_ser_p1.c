#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_wall_flux_surfx_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx,
    const double *jacob_pos, const struct gkyl_maxwell_frame_face *face, int face_stride,
    const struct gkyl_dg_map_face *map, int map_stride, int edge_sign, const double *sign,
    const double *em, double* GKYL_RESTRICT flux) 
{ 
  // meq:           Riemann solver (rp_type), fraction tau of the Roe dissipation, speed of
  //                light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:      Cell spacing.
  // jacob_pos:     Position-map Jacobian of the boundary cell.
  // face:          Prepared faces of the boundary face: node i (of 2 surface Gauss-Legendre
  //                nodes) takes face[i*face_stride].
  // face_stride:   1 for a face per node, 0 for one face of all nodes.
  // map:           Terms of the map of the grid at the nodes of the face: node i takes
  //                map[i*map_stride] (rjac[0] of the cell left of the face, rjac[1] of the cell
  //                right of it).
  // map_stride:    1 for terms per node, 0 for one set of terms of all nodes.
  // edge_sign:     -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //                the upper edge (the boundary cell is left of it).
  // sign:          Signs of the components of the reflection in the frame of the face.
  // em:            [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian, in the boundary cell.
  // flux:          Output surface expansion of the numerical flux, along the coordinate
  //                direction (8 components, 2 modes each).
  // Returns the CFL rate of the face.

  const double rjac_pos = 1.0/jacob_pos[0]; 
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

  double q[16]; 
  q[0] = (0.5*ex_c[0]-0.5*ex_c[2])+es*(0.8660254037844386*ex_c[1]-0.8660254037844386*ex_c[3]); 
  q[8] = (0.5*ex_c[2]+0.5*ex_c[0])+es*(0.8660254037844386*ex_c[3]+0.8660254037844386*ex_c[1]); 
  q[1] = (0.5*ey_c[0]-0.5*ey_c[2])+es*(0.8660254037844386*ey_c[1]-0.8660254037844386*ey_c[3]); 
  q[9] = (0.5*ey_c[2]+0.5*ey_c[0])+es*(0.8660254037844386*ey_c[3]+0.8660254037844386*ey_c[1]); 
  q[2] = (0.5*ez_c[0]-0.5*ez_c[2])+es*(0.8660254037844386*ez_c[1]-0.8660254037844386*ez_c[3]); 
  q[10] = (0.5*ez_c[2]+0.5*ez_c[0])+es*(0.8660254037844386*ez_c[3]+0.8660254037844386*ez_c[1]); 
  q[3] = (0.5*bx_c[0]-0.5*bx_c[2])+es*(0.8660254037844386*bx_c[1]-0.8660254037844386*bx_c[3]); 
  q[11] = (0.5*bx_c[2]+0.5*bx_c[0])+es*(0.8660254037844386*bx_c[3]+0.8660254037844386*bx_c[1]); 
  q[4] = (0.5*by_c[0]-0.5*by_c[2])+es*(0.8660254037844386*by_c[1]-0.8660254037844386*by_c[3]); 
  q[12] = (0.5*by_c[2]+0.5*by_c[0])+es*(0.8660254037844386*by_c[3]+0.8660254037844386*by_c[1]); 
  q[5] = (0.5*bz_c[0]-0.5*bz_c[2])+es*(0.8660254037844386*bz_c[1]-0.8660254037844386*bz_c[3]); 
  q[13] = (0.5*bz_c[2]+0.5*bz_c[0])+es*(0.8660254037844386*bz_c[3]+0.8660254037844386*bz_c[1]); 
  q[6] = (0.5*phi_c[0]-0.5*phi_c[2])+es*(0.8660254037844386*phi_c[1]-0.8660254037844386*phi_c[3]); 
  q[14] = (0.5*phi_c[2]+0.5*phi_c[0])+es*(0.8660254037844386*phi_c[3]+0.8660254037844386*phi_c[1]); 
  q[7] = (0.5*psi_c[0]-0.5*psi_c[2])+es*(0.8660254037844386*psi_c[1]-0.8660254037844386*psi_c[3]); 
  q[15] = (0.5*psi_c[2]+0.5*psi_c[0])+es*(0.8660254037844386*psi_c[3]+0.8660254037844386*psi_c[1]); 

  double flux_n[16]; 
  double rate = 0.0; 
  for (int i = 0; i < 2; ++i) { 
    double rjac = rjac_pos*map[i*map_stride].rjac[side]; 
    double q_i[8]; 
    for (int k = 0; k < 8; ++k) { 
      q_i[k] = rjac*q[8*i + k]; 
    } 
    double fhat[8]; 
    double s = gkyl_maxwell_frame_face_wall_flux(meq->rp_type, meq->tau, meq->c, &face[i*face_stride], 
      sign, edge_sign, q_i, fhat); 
    rate = fmax(rate, 3.0*rjac*s); 
    for (int k = 0; k < 8; ++k) { 
      flux_n[k*2 + i] = fhat[k]; 
    } 
  } 

  flux[0] = 0.7071067811865475*flux_n[1]+0.7071067811865475*flux_n[0]; 
  flux[1] = 0.7071067811865475*flux_n[1]-0.7071067811865475*flux_n[0]; 
  flux[2] = 0.7071067811865475*flux_n[3]+0.7071067811865475*flux_n[2]; 
  flux[3] = 0.7071067811865475*flux_n[3]-0.7071067811865475*flux_n[2]; 
  flux[4] = 0.7071067811865475*flux_n[5]+0.7071067811865475*flux_n[4]; 
  flux[5] = 0.7071067811865475*flux_n[5]-0.7071067811865475*flux_n[4]; 
  flux[6] = 0.7071067811865475*flux_n[7]+0.7071067811865475*flux_n[6]; 
  flux[7] = 0.7071067811865475*flux_n[7]-0.7071067811865475*flux_n[6]; 
  flux[8] = 0.7071067811865475*flux_n[9]+0.7071067811865475*flux_n[8]; 
  flux[9] = 0.7071067811865475*flux_n[9]-0.7071067811865475*flux_n[8]; 
  flux[10] = 0.7071067811865475*flux_n[11]+0.7071067811865475*flux_n[10]; 
  flux[11] = 0.7071067811865475*flux_n[11]-0.7071067811865475*flux_n[10]; 
  flux[12] = 0.7071067811865475*flux_n[13]+0.7071067811865475*flux_n[12]; 
  flux[13] = 0.7071067811865475*flux_n[13]-0.7071067811865475*flux_n[12]; 
  flux[14] = 0.7071067811865475*flux_n[15]+0.7071067811865475*flux_n[14]; 
  flux[15] = 0.7071067811865475*flux_n[15]-0.7071067811865475*flux_n[14]; 

  return rate/dx[0]; 
} 
