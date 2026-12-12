#include <gkyl_canonical_fluid_kernels.h>
GKYL_CU_DH double canonical_pb_two_fluid_surfy_2x_ser_p2(const double *w, const double *dxv, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // flux_l,flux_r: Surface expansions of the upwind flux through the lower and the upper face of the cell.
  // out: output increment in center cell.

  double rdy2 = 2.0/dxv[1];

  double *out1 = &out[0]; 
  const double *Ghat1L = &flux_l[0];
  const double *Ghat1R = &flux_r[0];
  out1[0] += (0.7071067811865475*Ghat1L[0]-0.7071067811865475*Ghat1R[0])*rdy2; 
  out1[1] += (0.7071067811865475*Ghat1L[1]-0.7071067811865475*Ghat1R[1])*rdy2; 
  out1[2] += (-(1.224744871391589*Ghat1R[0])-1.224744871391589*Ghat1L[0])*rdy2; 
  out1[3] += (-(1.224744871391589*Ghat1R[1])-1.224744871391589*Ghat1L[1])*rdy2; 
  out1[4] += (0.7071067811865475*Ghat1L[2]-0.7071067811865475*Ghat1R[2])*rdy2; 
  out1[5] += (1.5811388300841895*Ghat1L[0]-1.5811388300841895*Ghat1R[0])*rdy2; 
  out1[6] += (-(1.224744871391589*Ghat1R[2])-1.224744871391589*Ghat1L[2])*rdy2; 
  out1[7] += (1.5811388300841898*Ghat1L[1]-1.5811388300841898*Ghat1R[1])*rdy2; 

  double *out2 = &out[8]; 
  const double *Ghat2L = &flux_l[3];
  const double *Ghat2R = &flux_r[3];
  out2[0] += (0.7071067811865475*Ghat2L[0]-0.7071067811865475*Ghat2R[0])*rdy2; 
  out2[1] += (0.7071067811865475*Ghat2L[1]-0.7071067811865475*Ghat2R[1])*rdy2; 
  out2[2] += (-(1.224744871391589*Ghat2R[0])-1.224744871391589*Ghat2L[0])*rdy2; 
  out2[3] += (-(1.224744871391589*Ghat2R[1])-1.224744871391589*Ghat2L[1])*rdy2; 
  out2[4] += (0.7071067811865475*Ghat2L[2]-0.7071067811865475*Ghat2R[2])*rdy2; 
  out2[5] += (1.5811388300841895*Ghat2L[0]-1.5811388300841895*Ghat2R[0])*rdy2; 
  out2[6] += (-(1.224744871391589*Ghat2R[2])-1.224744871391589*Ghat2L[2])*rdy2; 
  out2[7] += (1.5811388300841898*Ghat2L[1]-1.5811388300841898*Ghat2R[1])*rdy2; 

  return 0.; 

} 
