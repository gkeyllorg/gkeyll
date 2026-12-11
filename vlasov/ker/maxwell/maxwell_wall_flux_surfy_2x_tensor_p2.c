#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_wall_flux_surfy_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx,
    const double *jacob_pos, const struct gkyl_maxwell_frame_face *face, int face_stride,
    const struct gkyl_dg_map_face *map, int map_stride, int edge_sign, const double *sign,
    const double *em, double* GKYL_RESTRICT flux) 
{ 
  // meq:           Riemann solver (rp_type), fraction tau of the Roe dissipation, speed of
  //                light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:      Cell spacing.
  // jacob_pos:     Position-map Jacobian of the boundary cell.
  // face:          Prepared faces of the boundary face: node i (of 3 surface Gauss-Legendre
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
  //                direction (8 components, 3 modes each).
  // Returns the CFL rate of the face.

  const double rjac_pos = 1.0/jacob_pos[3]; 
  const double es = edge_sign; 
  // The boundary cell takes rjac[1] of the terms of the map on the lower edge, rjac[0] on the
  // upper edge.
  const int side = (1 - edge_sign)/2; 

  const double *ex_c = &em[0]; 
  const double *ey_c = &em[9]; 
  const double *ez_c = &em[18]; 
  const double *bx_c = &em[27]; 
  const double *by_c = &em[36]; 
  const double *bz_c = &em[45]; 
  const double *phi_c = &em[54]; 
  const double *psi_c = &em[63]; 

  double q[24]; 
  q[0] = (ex_c[8]-1.5*ex_c[7]+1.118033988749895*ex_c[5]+0.4472135954999579*ex_c[4]-0.6708203932499369*ex_c[1]+0.5*ex_c[0])+es*(0.7745966692414833*ex_c[6]-1.1618950038622249*ex_c[3]+0.8660254037844386*ex_c[2]); 
  q[8] = (-(1.25*ex_c[8])+1.118033988749895*ex_c[5]-0.5590169943749475*ex_c[4]+0.5*ex_c[0])+es*(0.8660254037844386*ex_c[2]-0.9682458365518543*ex_c[6]); 
  q[16] = (ex_c[8]+1.5*ex_c[7]+1.118033988749895*ex_c[5]+0.4472135954999579*ex_c[4]+0.6708203932499369*ex_c[1]+0.5*ex_c[0])+es*(0.7745966692414833*ex_c[6]+1.1618950038622249*ex_c[3]+0.8660254037844386*ex_c[2]); 
  q[1] = (ey_c[8]-1.5*ey_c[7]+1.118033988749895*ey_c[5]+0.4472135954999579*ey_c[4]-0.6708203932499369*ey_c[1]+0.5*ey_c[0])+es*(0.7745966692414833*ey_c[6]-1.1618950038622249*ey_c[3]+0.8660254037844386*ey_c[2]); 
  q[9] = (-(1.25*ey_c[8])+1.118033988749895*ey_c[5]-0.5590169943749475*ey_c[4]+0.5*ey_c[0])+es*(0.8660254037844386*ey_c[2]-0.9682458365518543*ey_c[6]); 
  q[17] = (ey_c[8]+1.5*ey_c[7]+1.118033988749895*ey_c[5]+0.4472135954999579*ey_c[4]+0.6708203932499369*ey_c[1]+0.5*ey_c[0])+es*(0.7745966692414833*ey_c[6]+1.1618950038622249*ey_c[3]+0.8660254037844386*ey_c[2]); 
  q[2] = (ez_c[8]-1.5*ez_c[7]+1.118033988749895*ez_c[5]+0.4472135954999579*ez_c[4]-0.6708203932499369*ez_c[1]+0.5*ez_c[0])+es*(0.7745966692414833*ez_c[6]-1.1618950038622249*ez_c[3]+0.8660254037844386*ez_c[2]); 
  q[10] = (-(1.25*ez_c[8])+1.118033988749895*ez_c[5]-0.5590169943749475*ez_c[4]+0.5*ez_c[0])+es*(0.8660254037844386*ez_c[2]-0.9682458365518543*ez_c[6]); 
  q[18] = (ez_c[8]+1.5*ez_c[7]+1.118033988749895*ez_c[5]+0.4472135954999579*ez_c[4]+0.6708203932499369*ez_c[1]+0.5*ez_c[0])+es*(0.7745966692414833*ez_c[6]+1.1618950038622249*ez_c[3]+0.8660254037844386*ez_c[2]); 
  q[3] = (bx_c[8]-1.5*bx_c[7]+1.118033988749895*bx_c[5]+0.4472135954999579*bx_c[4]-0.6708203932499369*bx_c[1]+0.5*bx_c[0])+es*(0.7745966692414833*bx_c[6]-1.1618950038622249*bx_c[3]+0.8660254037844386*bx_c[2]); 
  q[11] = (-(1.25*bx_c[8])+1.118033988749895*bx_c[5]-0.5590169943749475*bx_c[4]+0.5*bx_c[0])+es*(0.8660254037844386*bx_c[2]-0.9682458365518543*bx_c[6]); 
  q[19] = (bx_c[8]+1.5*bx_c[7]+1.118033988749895*bx_c[5]+0.4472135954999579*bx_c[4]+0.6708203932499369*bx_c[1]+0.5*bx_c[0])+es*(0.7745966692414833*bx_c[6]+1.1618950038622249*bx_c[3]+0.8660254037844386*bx_c[2]); 
  q[4] = (by_c[8]-1.5*by_c[7]+1.118033988749895*by_c[5]+0.4472135954999579*by_c[4]-0.6708203932499369*by_c[1]+0.5*by_c[0])+es*(0.7745966692414833*by_c[6]-1.1618950038622249*by_c[3]+0.8660254037844386*by_c[2]); 
  q[12] = (-(1.25*by_c[8])+1.118033988749895*by_c[5]-0.5590169943749475*by_c[4]+0.5*by_c[0])+es*(0.8660254037844386*by_c[2]-0.9682458365518543*by_c[6]); 
  q[20] = (by_c[8]+1.5*by_c[7]+1.118033988749895*by_c[5]+0.4472135954999579*by_c[4]+0.6708203932499369*by_c[1]+0.5*by_c[0])+es*(0.7745966692414833*by_c[6]+1.1618950038622249*by_c[3]+0.8660254037844386*by_c[2]); 
  q[5] = (bz_c[8]-1.5*bz_c[7]+1.118033988749895*bz_c[5]+0.4472135954999579*bz_c[4]-0.6708203932499369*bz_c[1]+0.5*bz_c[0])+es*(0.7745966692414833*bz_c[6]-1.1618950038622249*bz_c[3]+0.8660254037844386*bz_c[2]); 
  q[13] = (-(1.25*bz_c[8])+1.118033988749895*bz_c[5]-0.5590169943749475*bz_c[4]+0.5*bz_c[0])+es*(0.8660254037844386*bz_c[2]-0.9682458365518543*bz_c[6]); 
  q[21] = (bz_c[8]+1.5*bz_c[7]+1.118033988749895*bz_c[5]+0.4472135954999579*bz_c[4]+0.6708203932499369*bz_c[1]+0.5*bz_c[0])+es*(0.7745966692414833*bz_c[6]+1.1618950038622249*bz_c[3]+0.8660254037844386*bz_c[2]); 
  q[6] = (phi_c[8]-1.5*phi_c[7]+1.118033988749895*phi_c[5]+0.4472135954999579*phi_c[4]-0.6708203932499369*phi_c[1]+0.5*phi_c[0])+es*(0.7745966692414833*phi_c[6]-1.1618950038622249*phi_c[3]+0.8660254037844386*phi_c[2]); 
  q[14] = (-(1.25*phi_c[8])+1.118033988749895*phi_c[5]-0.5590169943749475*phi_c[4]+0.5*phi_c[0])+es*(0.8660254037844386*phi_c[2]-0.9682458365518543*phi_c[6]); 
  q[22] = (phi_c[8]+1.5*phi_c[7]+1.118033988749895*phi_c[5]+0.4472135954999579*phi_c[4]+0.6708203932499369*phi_c[1]+0.5*phi_c[0])+es*(0.7745966692414833*phi_c[6]+1.1618950038622249*phi_c[3]+0.8660254037844386*phi_c[2]); 
  q[7] = (psi_c[8]-1.5*psi_c[7]+1.118033988749895*psi_c[5]+0.4472135954999579*psi_c[4]-0.6708203932499369*psi_c[1]+0.5*psi_c[0])+es*(0.7745966692414833*psi_c[6]-1.1618950038622249*psi_c[3]+0.8660254037844386*psi_c[2]); 
  q[15] = (-(1.25*psi_c[8])+1.118033988749895*psi_c[5]-0.5590169943749475*psi_c[4]+0.5*psi_c[0])+es*(0.8660254037844386*psi_c[2]-0.9682458365518543*psi_c[6]); 
  q[23] = (psi_c[8]+1.5*psi_c[7]+1.118033988749895*psi_c[5]+0.4472135954999579*psi_c[4]+0.6708203932499369*psi_c[1]+0.5*psi_c[0])+es*(0.7745966692414833*psi_c[6]+1.1618950038622249*psi_c[3]+0.8660254037844386*psi_c[2]); 

  double flux_n[24]; 
  double rate = 0.0; 
  for (int i = 0; i < 3; ++i) { 
    double rjac = rjac_pos*map[i*map_stride].rjac[side]; 
    double q_i[8]; 
    for (int k = 0; k < 8; ++k) { 
      q_i[k] = rjac*q[8*i + k]; 
    } 
    double fhat[8]; 
    double s = gkyl_maxwell_frame_face_wall_flux(meq->rp_type, meq->tau, meq->c, &face[i*face_stride], 
      sign, edge_sign, q_i, fhat); 
    rate = fmax(rate, 5.0*rjac*s); 
    for (int k = 0; k < 8; ++k) { 
      flux_n[k*3 + i] = fhat[k]; 
    } 
  } 

  flux[0] = 0.39283710065919303*flux_n[2]+0.6285393610547091*flux_n[1]+0.39283710065919303*flux_n[0]; 
  flux[1] = 0.5270462766947298*flux_n[2]-0.5270462766947298*flux_n[0]; 
  flux[2] = 0.35136418446315326*flux_n[2]-0.7027283689263066*flux_n[1]+0.35136418446315326*flux_n[0]; 
  flux[3] = 0.39283710065919303*flux_n[5]+0.6285393610547091*flux_n[4]+0.39283710065919303*flux_n[3]; 
  flux[4] = 0.5270462766947298*flux_n[5]-0.5270462766947298*flux_n[3]; 
  flux[5] = 0.35136418446315326*flux_n[5]-0.7027283689263066*flux_n[4]+0.35136418446315326*flux_n[3]; 
  flux[6] = 0.39283710065919303*flux_n[8]+0.6285393610547091*flux_n[7]+0.39283710065919303*flux_n[6]; 
  flux[7] = 0.5270462766947298*flux_n[8]-0.5270462766947298*flux_n[6]; 
  flux[8] = 0.35136418446315326*flux_n[8]-0.7027283689263066*flux_n[7]+0.35136418446315326*flux_n[6]; 
  flux[9] = 0.39283710065919303*flux_n[11]+0.6285393610547091*flux_n[10]+0.39283710065919303*flux_n[9]; 
  flux[10] = 0.5270462766947298*flux_n[11]-0.5270462766947298*flux_n[9]; 
  flux[11] = 0.35136418446315326*flux_n[11]-0.7027283689263066*flux_n[10]+0.35136418446315326*flux_n[9]; 
  flux[12] = 0.39283710065919303*flux_n[14]+0.6285393610547091*flux_n[13]+0.39283710065919303*flux_n[12]; 
  flux[13] = 0.5270462766947298*flux_n[14]-0.5270462766947298*flux_n[12]; 
  flux[14] = 0.35136418446315326*flux_n[14]-0.7027283689263066*flux_n[13]+0.35136418446315326*flux_n[12]; 
  flux[15] = 0.39283710065919303*flux_n[17]+0.6285393610547091*flux_n[16]+0.39283710065919303*flux_n[15]; 
  flux[16] = 0.5270462766947298*flux_n[17]-0.5270462766947298*flux_n[15]; 
  flux[17] = 0.35136418446315326*flux_n[17]-0.7027283689263066*flux_n[16]+0.35136418446315326*flux_n[15]; 
  flux[18] = 0.39283710065919303*flux_n[20]+0.6285393610547091*flux_n[19]+0.39283710065919303*flux_n[18]; 
  flux[19] = 0.5270462766947298*flux_n[20]-0.5270462766947298*flux_n[18]; 
  flux[20] = 0.35136418446315326*flux_n[20]-0.7027283689263066*flux_n[19]+0.35136418446315326*flux_n[18]; 
  flux[21] = 0.39283710065919303*flux_n[23]+0.6285393610547091*flux_n[22]+0.39283710065919303*flux_n[21]; 
  flux[22] = 0.5270462766947298*flux_n[23]-0.5270462766947298*flux_n[21]; 
  flux[23] = 0.35136418446315326*flux_n[23]-0.7027283689263066*flux_n[22]+0.35136418446315326*flux_n[21]; 

  return rate/dx[1]; 
} 
