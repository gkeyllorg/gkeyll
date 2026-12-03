#include <gkyl_canonical_fluid_kernels.h>
GKYL_CU_DH double canonical_pb_surfy_2x_ser_p1(const double *w, const double *dxv, 
  const double *alpha_surf_l, const double *alpha_surf_r, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // alpha_surf_l: Surface expansion of phase space flux on the left.
  // alpha_surf_r: Surface expansion of phase space flux on the right.
  // flux_l,flux_r: Surface expansions of the upwind flux through the lower and the upper face of the cell.
  // out: output increment in center cell.

  double rdy2 = 2.0/dxv[1];

  const double *alphaL = &alpha_surf_l[2];
  const double *alphaR = &alpha_surf_r[2];

  const double *GhatL = &flux_l[0];
  const double *GhatR = &flux_r[0];
  out[0] += (0.7071067811865475*GhatL[0]-0.7071067811865475*GhatR[0])*rdy2; 
  out[1] += (0.7071067811865475*GhatL[1]-0.7071067811865475*GhatR[1])*rdy2; 
  out[2] += (-(1.224744871391589*GhatR[0])-1.224744871391589*GhatL[0])*rdy2; 
  out[3] += (-(1.224744871391589*GhatR[1])-1.224744871391589*GhatL[1])*rdy2; 

  double cflFreq = fmax(fabs(alphaL[0]), fabs(alphaR[0])); 
  return 1.0606601717798212*rdy2*cflFreq; 

} 
