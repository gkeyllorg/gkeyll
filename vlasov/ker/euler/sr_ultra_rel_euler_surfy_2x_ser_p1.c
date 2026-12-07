#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH double sr_ultra_rel_euler_surfy_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_E, F_Sx, F_Sy, F_Sz], 2 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[1]*jacob_pos[2]); 

  const double *flux_E_l = &flux_l[0]; 
  const double *flux_Sx_l = &flux_l[2]; 
  const double *flux_Sy_l = &flux_l[4]; 
  const double *flux_Sz_l = &flux_l[6]; 

  const double *flux_E_r = &flux_r[0]; 
  const double *flux_Sx_r = &flux_r[2]; 
  const double *flux_Sy_r = &flux_r[4]; 
  const double *flux_Sz_r = &flux_r[6]; 

  double *outE = &out[0]; 
  double *outSx = &out[4]; 
  double *outSy = &out[8]; 
  double *outSz = &out[12]; 

  outE[0] += (0.7071067811865475*flux_E_l[0]-0.7071067811865475*flux_E_r[0])*dx1; 
  outE[1] += (0.7071067811865475*flux_E_l[1]-0.7071067811865475*flux_E_r[1])*dx1; 
  outE[2] += -(1.224744871391589*(flux_E_r[0]+flux_E_l[0])*dx1); 
  outE[3] += -(1.224744871391589*(flux_E_r[1]+flux_E_l[1])*dx1); 

  outSx[0] += (0.7071067811865475*flux_Sx_l[0]-0.7071067811865475*flux_Sx_r[0])*dx1; 
  outSx[1] += (0.7071067811865475*flux_Sx_l[1]-0.7071067811865475*flux_Sx_r[1])*dx1; 
  outSx[2] += -(1.224744871391589*(flux_Sx_r[0]+flux_Sx_l[0])*dx1); 
  outSx[3] += -(1.224744871391589*(flux_Sx_r[1]+flux_Sx_l[1])*dx1); 

  outSy[0] += (0.7071067811865475*flux_Sy_l[0]-0.7071067811865475*flux_Sy_r[0])*dx1; 
  outSy[1] += (0.7071067811865475*flux_Sy_l[1]-0.7071067811865475*flux_Sy_r[1])*dx1; 
  outSy[2] += -(1.224744871391589*(flux_Sy_r[0]+flux_Sy_l[0])*dx1); 
  outSy[3] += -(1.224744871391589*(flux_Sy_r[1]+flux_Sy_l[1])*dx1); 

  outSz[0] += (0.7071067811865475*flux_Sz_l[0]-0.7071067811865475*flux_Sz_r[0])*dx1; 
  outSz[1] += (0.7071067811865475*flux_Sz_l[1]-0.7071067811865475*flux_Sz_r[1])*dx1; 
  outSz[2] += -(1.224744871391589*(flux_Sz_r[0]+flux_Sz_l[0])*dx1); 
  outSz[3] += -(1.224744871391589*(flux_Sz_r[1]+flux_Sz_l[1])*dx1); 

  return 0.; 
} 
