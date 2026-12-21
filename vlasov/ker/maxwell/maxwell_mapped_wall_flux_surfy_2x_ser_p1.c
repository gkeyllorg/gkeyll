#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx,
    const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign,
    const double *sign, const double *em, double* GKYL_RESTRICT flux) 
{ 
  // meq:       Riemann solver (numerical_flux), fraction tau of the Roe dissipation, speed of light c
  //            and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:  Cell spacing.
  // face:      Prepared faces of the boundary face: node i (of 3 surface Gauss-Legendre
  //            nodes) takes face[i].
  // map:       Terms of the map of the grid at the nodes of the face: node i takes map[i]
  //            (rjac[0] of the cell left of the face, rjac[1] of the cell right of it).
  // edge_sign: -1: the face is on the lower edge (the boundary cell is right of it); +1: on
  //            the upper edge (the boundary cell is left of it).
  // sign:      Signs of the components of the reflection in the frame of the face.
  // em:        [Ex, Ey, Ez, Bx, By, Bz, phi, psi] without the Jacobian of the map
  //            (maxwell_divide_map_jac), in the boundary cell.
  // flux:      Output surface expansion of the numerical flux, along the coordinate
  //            direction (8 components, 2 modes each).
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

  double q[24]; 
  q[0] = (0.5*ex_c[0]-0.6708203932499369*ex_c[1])+es*(0.8660254037844386*ex_c[2]-1.1618950038622249*ex_c[3]); 
  q[8] = (0.5*ex_c[0])+es*(0.8660254037844386*ex_c[2]); 
  q[16] = (0.6708203932499369*ex_c[1]+0.5*ex_c[0])+es*(1.1618950038622249*ex_c[3]+0.8660254037844386*ex_c[2]); 
  q[1] = (0.5*ey_c[0]-0.6708203932499369*ey_c[1])+es*(0.8660254037844386*ey_c[2]-1.1618950038622249*ey_c[3]); 
  q[9] = (0.5*ey_c[0])+es*(0.8660254037844386*ey_c[2]); 
  q[17] = (0.6708203932499369*ey_c[1]+0.5*ey_c[0])+es*(1.1618950038622249*ey_c[3]+0.8660254037844386*ey_c[2]); 
  q[2] = (0.5*ez_c[0]-0.6708203932499369*ez_c[1])+es*(0.8660254037844386*ez_c[2]-1.1618950038622249*ez_c[3]); 
  q[10] = (0.5*ez_c[0])+es*(0.8660254037844386*ez_c[2]); 
  q[18] = (0.6708203932499369*ez_c[1]+0.5*ez_c[0])+es*(1.1618950038622249*ez_c[3]+0.8660254037844386*ez_c[2]); 
  q[3] = (0.5*bx_c[0]-0.6708203932499369*bx_c[1])+es*(0.8660254037844386*bx_c[2]-1.1618950038622249*bx_c[3]); 
  q[11] = (0.5*bx_c[0])+es*(0.8660254037844386*bx_c[2]); 
  q[19] = (0.6708203932499369*bx_c[1]+0.5*bx_c[0])+es*(1.1618950038622249*bx_c[3]+0.8660254037844386*bx_c[2]); 
  q[4] = (0.5*by_c[0]-0.6708203932499369*by_c[1])+es*(0.8660254037844386*by_c[2]-1.1618950038622249*by_c[3]); 
  q[12] = (0.5*by_c[0])+es*(0.8660254037844386*by_c[2]); 
  q[20] = (0.6708203932499369*by_c[1]+0.5*by_c[0])+es*(1.1618950038622249*by_c[3]+0.8660254037844386*by_c[2]); 
  q[5] = (0.5*bz_c[0]-0.6708203932499369*bz_c[1])+es*(0.8660254037844386*bz_c[2]-1.1618950038622249*bz_c[3]); 
  q[13] = (0.5*bz_c[0])+es*(0.8660254037844386*bz_c[2]); 
  q[21] = (0.6708203932499369*bz_c[1]+0.5*bz_c[0])+es*(1.1618950038622249*bz_c[3]+0.8660254037844386*bz_c[2]); 
  q[6] = (0.5*phi_c[0]-0.6708203932499369*phi_c[1])+es*(0.8660254037844386*phi_c[2]-1.1618950038622249*phi_c[3]); 
  q[14] = (0.5*phi_c[0])+es*(0.8660254037844386*phi_c[2]); 
  q[22] = (0.6708203932499369*phi_c[1]+0.5*phi_c[0])+es*(1.1618950038622249*phi_c[3]+0.8660254037844386*phi_c[2]); 
  q[7] = (0.5*psi_c[0]-0.6708203932499369*psi_c[1])+es*(0.8660254037844386*psi_c[2]-1.1618950038622249*psi_c[3]); 
  q[15] = (0.5*psi_c[0])+es*(0.8660254037844386*psi_c[2]); 
  q[23] = (0.6708203932499369*psi_c[1]+0.5*psi_c[0])+es*(1.1618950038622249*psi_c[3]+0.8660254037844386*psi_c[2]); 

  double flux_n[24]; 
  double rate = 0.0; 
  for (int i = 0; i < 3; ++i) { 
    double fhat[8]; 
    double s = gkyl_maxwell_frame_face_wall_flux(meq->numerical_flux, meq->tau, meq->c, &face[i], sign, 
      edge_sign, &q[8*i], fhat); 
    rate = fmax(rate, 3.0*map[i].rjac[side]*s); 
    for (int k = 0; k < 8; ++k) { 
      flux_n[k*3 + i] = fhat[k]; 
    } 
  } 

  flux[0] = 0.39283710065919303*flux_n[2]+0.6285393610547091*flux_n[1]+0.39283710065919303*flux_n[0]; 
  flux[1] = 0.5270462766947298*flux_n[2]-0.5270462766947298*flux_n[0]; 
  flux[2] = 0.39283710065919303*flux_n[5]+0.6285393610547091*flux_n[4]+0.39283710065919303*flux_n[3]; 
  flux[3] = 0.5270462766947298*flux_n[5]-0.5270462766947298*flux_n[3]; 
  flux[4] = 0.39283710065919303*flux_n[8]+0.6285393610547091*flux_n[7]+0.39283710065919303*flux_n[6]; 
  flux[5] = 0.5270462766947298*flux_n[8]-0.5270462766947298*flux_n[6]; 
  flux[6] = 0.39283710065919303*flux_n[11]+0.6285393610547091*flux_n[10]+0.39283710065919303*flux_n[9]; 
  flux[7] = 0.5270462766947298*flux_n[11]-0.5270462766947298*flux_n[9]; 
  flux[8] = 0.39283710065919303*flux_n[14]+0.6285393610547091*flux_n[13]+0.39283710065919303*flux_n[12]; 
  flux[9] = 0.5270462766947298*flux_n[14]-0.5270462766947298*flux_n[12]; 
  flux[10] = 0.39283710065919303*flux_n[17]+0.6285393610547091*flux_n[16]+0.39283710065919303*flux_n[15]; 
  flux[11] = 0.5270462766947298*flux_n[17]-0.5270462766947298*flux_n[15]; 
  flux[12] = 0.39283710065919303*flux_n[20]+0.6285393610547091*flux_n[19]+0.39283710065919303*flux_n[18]; 
  flux[13] = 0.5270462766947298*flux_n[20]-0.5270462766947298*flux_n[18]; 
  flux[14] = 0.39283710065919303*flux_n[23]+0.6285393610547091*flux_n[22]+0.39283710065919303*flux_n[21]; 
  flux[15] = 0.5270462766947298*flux_n[23]-0.5270462766947298*flux_n[21]; 

  return rate/dx[1]; 
} 
