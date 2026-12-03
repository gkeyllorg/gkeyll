#include <gkyl_advection_kernels.h> 
GKYL_CU_DH double advection_surfx_2x_tensor_p3(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing.
  // flux_l/r:  Surface expansions of the upwind flux through the lower/upper face of the cell
  //            (4 modes each).
  // out:       Incremented function in the cell.
  const double dx1 = 2.0/dxv[0]; 

  out[0] += (0.7071067811865475*flux_l[0]-0.7071067811865475*flux_r[0])*dx1; 
  out[1] += -(1.224744871391589*(flux_r[0]+flux_l[0])*dx1); 
  out[2] += (0.7071067811865475*flux_l[1]-0.7071067811865475*flux_r[1])*dx1; 
  out[3] += -(1.224744871391589*(flux_r[1]+flux_l[1])*dx1); 
  out[4] += (1.5811388300841895*flux_l[0]-1.5811388300841895*flux_r[0])*dx1; 
  out[5] += (0.7071067811865475*flux_l[2]-0.7071067811865475*flux_r[2])*dx1; 
  out[6] += (1.5811388300841898*flux_l[1]-1.5811388300841898*flux_r[1])*dx1; 
  out[7] += -(1.224744871391589*(flux_r[2]+flux_l[2])*dx1); 
  out[8] += -(1.8708286933869707*(flux_r[0]+flux_l[0])*dx1); 
  out[9] += (0.7071067811865475*flux_l[3]-0.7071067811865475*flux_r[3])*dx1; 
  out[10] += (1.5811388300841895*flux_l[2]-1.5811388300841895*flux_r[2])*dx1; 
  out[11] += -(1.8708286933869707*(flux_r[1]+flux_l[1])*dx1); 
  out[12] += -(1.2247448713915887*(flux_r[3]+flux_l[3])*dx1); 
  out[13] += -(1.8708286933869704*(flux_r[2]+flux_l[2])*dx1); 
  out[14] += (1.5811388300841895*flux_l[3]-1.5811388300841895*flux_r[3])*dx1; 
  out[15] += -(1.8708286933869707*(flux_r[3]+flux_l[3])*dx1); 

  return 0.;

} 
