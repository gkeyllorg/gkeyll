#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH double ten_moment_surfx_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //               2 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[2]; 
  const double *flux_rhouy_l = &flux_l[4]; 
  const double *flux_rhouz_l = &flux_l[6]; 
  const double *flux_Pxx_l = &flux_l[8]; 
  const double *flux_Pxy_l = &flux_l[10]; 
  const double *flux_Pxz_l = &flux_l[12]; 
  const double *flux_Pyy_l = &flux_l[14]; 
  const double *flux_Pyz_l = &flux_l[16]; 
  const double *flux_Pzz_l = &flux_l[18]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[2]; 
  const double *flux_rhouy_r = &flux_r[4]; 
  const double *flux_rhouz_r = &flux_r[6]; 
  const double *flux_Pxx_r = &flux_r[8]; 
  const double *flux_Pxy_r = &flux_r[10]; 
  const double *flux_Pxz_r = &flux_r[12]; 
  const double *flux_Pyy_r = &flux_r[14]; 
  const double *flux_Pyz_r = &flux_r[16]; 
  const double *flux_Pzz_r = &flux_r[18]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[4]; 
  double *outrhouy = &out[8]; 
  double *outrhouz = &out[12]; 
  double *outPxx = &out[16]; 
  double *outPxy = &out[20]; 
  double *outPxz = &out[24]; 
  double *outPyy = &out[28]; 
  double *outPyz = &out[32]; 
  double *outPzz = &out[36]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 
  outrho[2] += (0.7071067811865475*flux_rho_l[1]-0.7071067811865475*flux_rho_r[1])*dx1; 
  outrho[3] += -(1.224744871391589*(flux_rho_r[1]+flux_rho_l[1])*dx1); 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 
  outrhoux[2] += (0.7071067811865475*flux_rhoux_l[1]-0.7071067811865475*flux_rhoux_r[1])*dx1; 
  outrhoux[3] += -(1.224744871391589*(flux_rhoux_r[1]+flux_rhoux_l[1])*dx1); 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 
  outrhouy[2] += (0.7071067811865475*flux_rhouy_l[1]-0.7071067811865475*flux_rhouy_r[1])*dx1; 
  outrhouy[3] += -(1.224744871391589*(flux_rhouy_r[1]+flux_rhouy_l[1])*dx1); 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 
  outrhouz[2] += (0.7071067811865475*flux_rhouz_l[1]-0.7071067811865475*flux_rhouz_r[1])*dx1; 
  outrhouz[3] += -(1.224744871391589*(flux_rhouz_r[1]+flux_rhouz_l[1])*dx1); 

  outPxx[0] += (0.7071067811865475*flux_Pxx_l[0]-0.7071067811865475*flux_Pxx_r[0])*dx1; 
  outPxx[1] += -(1.224744871391589*(flux_Pxx_r[0]+flux_Pxx_l[0])*dx1); 
  outPxx[2] += (0.7071067811865475*flux_Pxx_l[1]-0.7071067811865475*flux_Pxx_r[1])*dx1; 
  outPxx[3] += -(1.224744871391589*(flux_Pxx_r[1]+flux_Pxx_l[1])*dx1); 

  outPxy[0] += (0.7071067811865475*flux_Pxy_l[0]-0.7071067811865475*flux_Pxy_r[0])*dx1; 
  outPxy[1] += -(1.224744871391589*(flux_Pxy_r[0]+flux_Pxy_l[0])*dx1); 
  outPxy[2] += (0.7071067811865475*flux_Pxy_l[1]-0.7071067811865475*flux_Pxy_r[1])*dx1; 
  outPxy[3] += -(1.224744871391589*(flux_Pxy_r[1]+flux_Pxy_l[1])*dx1); 

  outPxz[0] += (0.7071067811865475*flux_Pxz_l[0]-0.7071067811865475*flux_Pxz_r[0])*dx1; 
  outPxz[1] += -(1.224744871391589*(flux_Pxz_r[0]+flux_Pxz_l[0])*dx1); 
  outPxz[2] += (0.7071067811865475*flux_Pxz_l[1]-0.7071067811865475*flux_Pxz_r[1])*dx1; 
  outPxz[3] += -(1.224744871391589*(flux_Pxz_r[1]+flux_Pxz_l[1])*dx1); 

  outPyy[0] += (0.7071067811865475*flux_Pyy_l[0]-0.7071067811865475*flux_Pyy_r[0])*dx1; 
  outPyy[1] += -(1.224744871391589*(flux_Pyy_r[0]+flux_Pyy_l[0])*dx1); 
  outPyy[2] += (0.7071067811865475*flux_Pyy_l[1]-0.7071067811865475*flux_Pyy_r[1])*dx1; 
  outPyy[3] += -(1.224744871391589*(flux_Pyy_r[1]+flux_Pyy_l[1])*dx1); 

  outPyz[0] += (0.7071067811865475*flux_Pyz_l[0]-0.7071067811865475*flux_Pyz_r[0])*dx1; 
  outPyz[1] += -(1.224744871391589*(flux_Pyz_r[0]+flux_Pyz_l[0])*dx1); 
  outPyz[2] += (0.7071067811865475*flux_Pyz_l[1]-0.7071067811865475*flux_Pyz_r[1])*dx1; 
  outPyz[3] += -(1.224744871391589*(flux_Pyz_r[1]+flux_Pyz_l[1])*dx1); 

  outPzz[0] += (0.7071067811865475*flux_Pzz_l[0]-0.7071067811865475*flux_Pzz_r[0])*dx1; 
  outPzz[1] += -(1.224744871391589*(flux_Pzz_r[0]+flux_Pzz_l[0])*dx1); 
  outPzz[2] += (0.7071067811865475*flux_Pzz_l[1]-0.7071067811865475*flux_Pzz_r[1])*dx1; 
  outPzz[3] += -(1.224744871391589*(flux_Pzz_r[1]+flux_Pzz_l[1])*dx1); 

  return 0.; 
} 
