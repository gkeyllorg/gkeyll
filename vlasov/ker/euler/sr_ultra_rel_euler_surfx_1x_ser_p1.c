#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH double sr_ultra_rel_euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_E, F_Sx, F_Sy, F_Sz], 1 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *flux_E_l = &flux_l[0]; 
  const double *flux_Sx_l = &flux_l[1]; 
  const double *flux_Sy_l = &flux_l[2]; 
  const double *flux_Sz_l = &flux_l[3]; 

  const double *flux_E_r = &flux_r[0]; 
  const double *flux_Sx_r = &flux_r[1]; 
  const double *flux_Sy_r = &flux_r[2]; 
  const double *flux_Sz_r = &flux_r[3]; 

  double *outE = &out[0]; 
  double *outSx = &out[2]; 
  double *outSy = &out[4]; 
  double *outSz = &out[6]; 

  outE[0] += (0.7071067811865475*flux_E_l[0]-0.7071067811865475*flux_E_r[0])*dx1; 
  outE[1] += -(1.224744871391589*(flux_E_r[0]+flux_E_l[0])*dx1); 

  outSx[0] += (0.7071067811865475*flux_Sx_l[0]-0.7071067811865475*flux_Sx_r[0])*dx1; 
  outSx[1] += -(1.224744871391589*(flux_Sx_r[0]+flux_Sx_l[0])*dx1); 

  outSy[0] += (0.7071067811865475*flux_Sy_l[0]-0.7071067811865475*flux_Sy_r[0])*dx1; 
  outSy[1] += -(1.224744871391589*(flux_Sy_r[0]+flux_Sy_l[0])*dx1); 

  outSz[0] += (0.7071067811865475*flux_Sz_l[0]-0.7071067811865475*flux_Sz_r[0])*dx1; 
  outSz[1] += -(1.224744871391589*(flux_Sz_r[0]+flux_Sz_l[0])*dx1); 

  return 0.; 
} 
