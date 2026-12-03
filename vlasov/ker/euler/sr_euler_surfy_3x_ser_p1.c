#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH double sr_euler_surfy_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_D, F_Sx, F_Sy, F_Sz, F_tau], 4 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[1]*jacob_pos[2]); 

  const double *flux_D_l = &flux_l[0]; 
  const double *flux_Sx_l = &flux_l[4]; 
  const double *flux_Sy_l = &flux_l[8]; 
  const double *flux_Sz_l = &flux_l[12]; 
  const double *flux_tau_l = &flux_l[16]; 

  const double *flux_D_r = &flux_r[0]; 
  const double *flux_Sx_r = &flux_r[4]; 
  const double *flux_Sy_r = &flux_r[8]; 
  const double *flux_Sz_r = &flux_r[12]; 
  const double *flux_tau_r = &flux_r[16]; 

  double *outD = &out[0]; 
  double *outSx = &out[8]; 
  double *outSy = &out[16]; 
  double *outSz = &out[24]; 
  double *outtau = &out[32]; 

  outD[0] += (0.7071067811865475*flux_D_l[0]-0.7071067811865475*flux_D_r[0])*dx1; 
  outD[1] += (0.7071067811865475*flux_D_l[1]-0.7071067811865475*flux_D_r[1])*dx1; 
  outD[2] += -(1.224744871391589*(flux_D_r[0]+flux_D_l[0])*dx1); 
  outD[3] += (0.7071067811865475*flux_D_l[2]-0.7071067811865475*flux_D_r[2])*dx1; 
  outD[4] += -(1.224744871391589*(flux_D_r[1]+flux_D_l[1])*dx1); 
  outD[5] += (0.7071067811865475*flux_D_l[3]-0.7071067811865475*flux_D_r[3])*dx1; 
  outD[6] += -(1.224744871391589*(flux_D_r[2]+flux_D_l[2])*dx1); 
  outD[7] += -(1.224744871391589*(flux_D_r[3]+flux_D_l[3])*dx1); 

  outSx[0] += (0.7071067811865475*flux_Sx_l[0]-0.7071067811865475*flux_Sx_r[0])*dx1; 
  outSx[1] += (0.7071067811865475*flux_Sx_l[1]-0.7071067811865475*flux_Sx_r[1])*dx1; 
  outSx[2] += -(1.224744871391589*(flux_Sx_r[0]+flux_Sx_l[0])*dx1); 
  outSx[3] += (0.7071067811865475*flux_Sx_l[2]-0.7071067811865475*flux_Sx_r[2])*dx1; 
  outSx[4] += -(1.224744871391589*(flux_Sx_r[1]+flux_Sx_l[1])*dx1); 
  outSx[5] += (0.7071067811865475*flux_Sx_l[3]-0.7071067811865475*flux_Sx_r[3])*dx1; 
  outSx[6] += -(1.224744871391589*(flux_Sx_r[2]+flux_Sx_l[2])*dx1); 
  outSx[7] += -(1.224744871391589*(flux_Sx_r[3]+flux_Sx_l[3])*dx1); 

  outSy[0] += (0.7071067811865475*flux_Sy_l[0]-0.7071067811865475*flux_Sy_r[0])*dx1; 
  outSy[1] += (0.7071067811865475*flux_Sy_l[1]-0.7071067811865475*flux_Sy_r[1])*dx1; 
  outSy[2] += -(1.224744871391589*(flux_Sy_r[0]+flux_Sy_l[0])*dx1); 
  outSy[3] += (0.7071067811865475*flux_Sy_l[2]-0.7071067811865475*flux_Sy_r[2])*dx1; 
  outSy[4] += -(1.224744871391589*(flux_Sy_r[1]+flux_Sy_l[1])*dx1); 
  outSy[5] += (0.7071067811865475*flux_Sy_l[3]-0.7071067811865475*flux_Sy_r[3])*dx1; 
  outSy[6] += -(1.224744871391589*(flux_Sy_r[2]+flux_Sy_l[2])*dx1); 
  outSy[7] += -(1.224744871391589*(flux_Sy_r[3]+flux_Sy_l[3])*dx1); 

  outSz[0] += (0.7071067811865475*flux_Sz_l[0]-0.7071067811865475*flux_Sz_r[0])*dx1; 
  outSz[1] += (0.7071067811865475*flux_Sz_l[1]-0.7071067811865475*flux_Sz_r[1])*dx1; 
  outSz[2] += -(1.224744871391589*(flux_Sz_r[0]+flux_Sz_l[0])*dx1); 
  outSz[3] += (0.7071067811865475*flux_Sz_l[2]-0.7071067811865475*flux_Sz_r[2])*dx1; 
  outSz[4] += -(1.224744871391589*(flux_Sz_r[1]+flux_Sz_l[1])*dx1); 
  outSz[5] += (0.7071067811865475*flux_Sz_l[3]-0.7071067811865475*flux_Sz_r[3])*dx1; 
  outSz[6] += -(1.224744871391589*(flux_Sz_r[2]+flux_Sz_l[2])*dx1); 
  outSz[7] += -(1.224744871391589*(flux_Sz_r[3]+flux_Sz_l[3])*dx1); 

  outtau[0] += (0.7071067811865475*flux_tau_l[0]-0.7071067811865475*flux_tau_r[0])*dx1; 
  outtau[1] += (0.7071067811865475*flux_tau_l[1]-0.7071067811865475*flux_tau_r[1])*dx1; 
  outtau[2] += -(1.224744871391589*(flux_tau_r[0]+flux_tau_l[0])*dx1); 
  outtau[3] += (0.7071067811865475*flux_tau_l[2]-0.7071067811865475*flux_tau_r[2])*dx1; 
  outtau[4] += -(1.224744871391589*(flux_tau_r[1]+flux_tau_l[1])*dx1); 
  outtau[5] += (0.7071067811865475*flux_tau_l[3]-0.7071067811865475*flux_tau_r[3])*dx1; 
  outtau[6] += -(1.224744871391589*(flux_tau_r[2]+flux_tau_l[2])*dx1); 
  outtau[7] += -(1.224744871391589*(flux_tau_r[3]+flux_tau_l[3])*dx1); 

  return 0.; 
} 
