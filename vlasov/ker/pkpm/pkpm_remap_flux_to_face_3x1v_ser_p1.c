#include <gkyl_pkpm_remap_flux_kernels.h> 
#include <gkyl_pkpm_harm_coeffs.h> 
GKYL_CU_DH void pkpm_remap_flux_to_face_3x1v_ser_p1(const double *psi, const double *rot, const double *fwd,
  const double *G, double* GKYL_RESTRICT X, double* GKYL_RESTRICT Y) 
{ 
  // psi:  Transverse modes at the node times the reciprocal of the Jacobian of the 
  //       configuration-space grid of the side there. 
  // rot:  Frame of the node: rot[3*a + i], component i of vector a. 
  // fwd:  Factors of the change of frame from the side to the face frame (PKPM_FRAME_*). 
  // G:    Modal traces of the eight blocks of one velocity cell of the side: 
  //       G[c*12 + a*3 + m], a transverse mode, m Legendre mode in w. 
  // X:    Output blocks at the node in the frame of the side, Legendre coefficients in w, 
  //       the vector blocks in the frame of the node: X[m*8 + c] of [1, eta, 3 eta^2 - 1]. 
  // Y:    Output blocks at the node in the face frame, Y[m*8 + c]. 
  double W[24]; 
  for (int c = 0; c < 8; ++c) { 
    const double *g = &G[c*12]; 
    W[c] = 0.7071067811865475*(psi[0]*g[0]+psi[1]*g[3]+psi[2]*g[6]+psi[3]*g[9]); 
    W[8+c] = 1.224744871391589*(psi[0]*g[1]+psi[1]*g[4]+psi[2]*g[7]+psi[3]*g[10]); 
    W[16+c] = 0.7905694150420947*(psi[0]*g[2]+psi[1]*g[5]+psi[2]*g[8]+psi[3]*g[11]); 
  } 
  pkpm_harm_to_frame(rot, &W[0], &X[0]); 
  pkpm_harm_to_frame(rot, &W[8], &X[8]); 
  pkpm_harm_to_frame(rot, &W[16], &X[16]); 
  pkpm_harm_frame_change(&X[0], fwd, &Y[0]); 
  pkpm_harm_frame_change(&X[8], fwd, &Y[8]); 
  pkpm_harm_frame_change(&X[16], fwd, &Y[16]); 
} 
