#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH double ten_moment_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //               1 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[1]; 
  const double *flux_rhouy_l = &flux_l[2]; 
  const double *flux_rhouz_l = &flux_l[3]; 
  const double *flux_Pxx_l = &flux_l[4]; 
  const double *flux_Pxy_l = &flux_l[5]; 
  const double *flux_Pxz_l = &flux_l[6]; 
  const double *flux_Pyy_l = &flux_l[7]; 
  const double *flux_Pyz_l = &flux_l[8]; 
  const double *flux_Pzz_l = &flux_l[9]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[1]; 
  const double *flux_rhouy_r = &flux_r[2]; 
  const double *flux_rhouz_r = &flux_r[3]; 
  const double *flux_Pxx_r = &flux_r[4]; 
  const double *flux_Pxy_r = &flux_r[5]; 
  const double *flux_Pxz_r = &flux_r[6]; 
  const double *flux_Pyy_r = &flux_r[7]; 
  const double *flux_Pyz_r = &flux_r[8]; 
  const double *flux_Pzz_r = &flux_r[9]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[2]; 
  double *outrhouy = &out[4]; 
  double *outrhouz = &out[6]; 
  double *outPxx = &out[8]; 
  double *outPxy = &out[10]; 
  double *outPxz = &out[12]; 
  double *outPyy = &out[14]; 
  double *outPyz = &out[16]; 
  double *outPzz = &out[18]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 

  outPxx[0] += (0.7071067811865475*flux_Pxx_l[0]-0.7071067811865475*flux_Pxx_r[0])*dx1; 
  outPxx[1] += -(1.224744871391589*(flux_Pxx_r[0]+flux_Pxx_l[0])*dx1); 

  outPxy[0] += (0.7071067811865475*flux_Pxy_l[0]-0.7071067811865475*flux_Pxy_r[0])*dx1; 
  outPxy[1] += -(1.224744871391589*(flux_Pxy_r[0]+flux_Pxy_l[0])*dx1); 

  outPxz[0] += (0.7071067811865475*flux_Pxz_l[0]-0.7071067811865475*flux_Pxz_r[0])*dx1; 
  outPxz[1] += -(1.224744871391589*(flux_Pxz_r[0]+flux_Pxz_l[0])*dx1); 

  outPyy[0] += (0.7071067811865475*flux_Pyy_l[0]-0.7071067811865475*flux_Pyy_r[0])*dx1; 
  outPyy[1] += -(1.224744871391589*(flux_Pyy_r[0]+flux_Pyy_l[0])*dx1); 

  outPyz[0] += (0.7071067811865475*flux_Pyz_l[0]-0.7071067811865475*flux_Pyz_r[0])*dx1; 
  outPyz[1] += -(1.224744871391589*(flux_Pyz_r[0]+flux_Pyz_l[0])*dx1); 

  outPzz[0] += (0.7071067811865475*flux_Pzz_l[0]-0.7071067811865475*flux_Pzz_r[0])*dx1; 
  outPzz[1] += -(1.224744871391589*(flux_Pzz_r[0]+flux_Pzz_l[0])*dx1); 

  return 0.; 
} 
