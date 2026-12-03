#include <gkyl_advection_kernels.h> 
GKYL_CU_DH double advection_surfx_3x_tensor_p2(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing.
  // flux_l/r:  Surface expansions of the upwind flux through the lower/upper face of the cell
  //            (9 modes each).
  // out:       Incremented function in the cell.
  const double dx1 = 2.0/dxv[0]; 

  out[0] += (0.7071067811865475*flux_l[0]-0.7071067811865475*flux_r[0])*dx1; 
  out[1] += -(1.224744871391589*(flux_r[0]+flux_l[0])*dx1); 
  out[2] += (0.7071067811865475*flux_l[1]-0.7071067811865475*flux_r[1])*dx1; 
  out[3] += (0.7071067811865475*flux_l[2]-0.7071067811865475*flux_r[2])*dx1; 
  out[4] += -(1.224744871391589*(flux_r[1]+flux_l[1])*dx1); 
  out[5] += -(1.224744871391589*(flux_r[2]+flux_l[2])*dx1); 
  out[6] += (0.7071067811865475*flux_l[3]-0.7071067811865475*flux_r[3])*dx1; 
  out[7] += (1.5811388300841895*flux_l[0]-1.5811388300841895*flux_r[0])*dx1; 
  out[8] += (0.7071067811865475*flux_l[4]-0.7071067811865475*flux_r[4])*dx1; 
  out[9] += (0.7071067811865475*flux_l[5]-0.7071067811865475*flux_r[5])*dx1; 
  out[10] += -(1.224744871391589*(flux_r[3]+flux_l[3])*dx1); 
  out[11] += (1.5811388300841898*flux_l[1]-1.5811388300841898*flux_r[1])*dx1; 
  out[12] += -(1.224744871391589*(flux_r[4]+flux_l[4])*dx1); 
  out[13] += (1.5811388300841898*flux_l[2]-1.5811388300841898*flux_r[2])*dx1; 
  out[14] += (0.7071067811865475*flux_l[6]-0.7071067811865475*flux_r[6])*dx1; 
  out[15] += -(1.224744871391589*(flux_r[5]+flux_l[5])*dx1); 
  out[16] += (0.7071067811865475*flux_l[7]-0.7071067811865475*flux_r[7])*dx1; 
  out[17] += (1.5811388300841895*flux_l[3]-1.5811388300841895*flux_r[3])*dx1; 
  out[18] += -(1.224744871391589*(flux_r[6]+flux_l[6])*dx1); 
  out[19] += -(1.224744871391589*(flux_r[7]+flux_l[7])*dx1); 
  out[20] += (1.5811388300841895*flux_l[4]-1.5811388300841895*flux_r[4])*dx1; 
  out[21] += (1.5811388300841895*flux_l[5]-1.5811388300841895*flux_r[5])*dx1; 
  out[22] += (0.7071067811865475*flux_l[8]-0.7071067811865475*flux_r[8])*dx1; 
  out[23] += (1.5811388300841898*flux_l[6]-1.5811388300841898*flux_r[6])*dx1; 
  out[24] += (1.5811388300841898*flux_l[7]-1.5811388300841898*flux_r[7])*dx1; 
  out[25] += -(1.224744871391589*(flux_r[8]+flux_l[8])*dx1); 
  out[26] += (1.5811388300841895*flux_l[8]-1.5811388300841895*flux_r[8])*dx1; 

  return 0.;

} 
