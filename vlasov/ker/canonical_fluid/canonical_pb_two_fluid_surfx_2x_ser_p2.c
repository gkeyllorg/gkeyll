#include <gkyl_canonical_fluid_kernels.h>
GKYL_CU_DH double canonical_pb_two_fluid_surfx_2x_ser_p2(const double *w, const double *dxv, 
  const double *alpha_surf_l, const double *alpha_surf_r, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // alpha_surf_l: Surface expansion of phase space flux on the left.
  // alpha_surf_r: Surface expansion of phase space flux on the right.
  // flux_l,flux_r: Surface expansions of the upwind flux through the lower and the upper face of the cell.
  // out: output increment in center cell.

  double rdx2 = 2.0/dxv[0];

  const double *alphaL = &alpha_surf_l[0];
  const double *alphaR = &alpha_surf_r[0];

  double *out1 = &out[0]; 
  const double *Ghat1L = &flux_l[0];
  const double *Ghat1R = &flux_r[0];
  out1[0] += (0.7071067811865475*Ghat1L[0]-0.7071067811865475*Ghat1R[0])*rdx2; 
  out1[1] += (-(1.224744871391589*Ghat1R[0])-1.224744871391589*Ghat1L[0])*rdx2; 
  out1[2] += (0.7071067811865475*Ghat1L[1]-0.7071067811865475*Ghat1R[1])*rdx2; 
  out1[3] += (-(1.224744871391589*Ghat1R[1])-1.224744871391589*Ghat1L[1])*rdx2; 
  out1[4] += (1.5811388300841895*Ghat1L[0]-1.5811388300841895*Ghat1R[0])*rdx2; 
  out1[5] += (0.7071067811865475*Ghat1L[2]-0.7071067811865475*Ghat1R[2])*rdx2; 
  out1[6] += (1.5811388300841898*Ghat1L[1]-1.5811388300841898*Ghat1R[1])*rdx2; 
  out1[7] += (-(1.224744871391589*Ghat1R[2])-1.224744871391589*Ghat1L[2])*rdx2; 

  double *out2 = &out[8]; 
  const double *Ghat2L = &flux_l[3];
  const double *Ghat2R = &flux_r[3];
  out2[0] += (0.7071067811865475*Ghat2L[0]-0.7071067811865475*Ghat2R[0])*rdx2; 
  out2[1] += (-(1.224744871391589*Ghat2R[0])-1.224744871391589*Ghat2L[0])*rdx2; 
  out2[2] += (0.7071067811865475*Ghat2L[1]-0.7071067811865475*Ghat2R[1])*rdx2; 
  out2[3] += (-(1.224744871391589*Ghat2R[1])-1.224744871391589*Ghat2L[1])*rdx2; 
  out2[4] += (1.5811388300841895*Ghat2L[0]-1.5811388300841895*Ghat2R[0])*rdx2; 
  out2[5] += (0.7071067811865475*Ghat2L[2]-0.7071067811865475*Ghat2R[2])*rdx2; 
  out2[6] += (1.5811388300841898*Ghat2L[1]-1.5811388300841898*Ghat2R[1])*rdx2; 
  out2[7] += (-(1.224744871391589*Ghat2R[2])-1.224744871391589*Ghat2L[2])*rdx2; 

  double cflFreq = fmax(fabs(alphaL[0]), fabs(alphaR[0])); 
  return 1.7677669529663687*rdx2*cflFreq; 

} 
