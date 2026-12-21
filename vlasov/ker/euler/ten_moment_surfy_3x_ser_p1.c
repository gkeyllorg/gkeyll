#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH double ten_moment_surfy_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_Pxx, F_Pxy, F_Pxz, F_Pyy, F_Pyz, F_Pzz],
  //               4 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[1]*jacob_pos[2]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[4]; 
  const double *flux_rhouy_l = &flux_l[8]; 
  const double *flux_rhouz_l = &flux_l[12]; 
  const double *flux_Pxx_l = &flux_l[16]; 
  const double *flux_Pxy_l = &flux_l[20]; 
  const double *flux_Pxz_l = &flux_l[24]; 
  const double *flux_Pyy_l = &flux_l[28]; 
  const double *flux_Pyz_l = &flux_l[32]; 
  const double *flux_Pzz_l = &flux_l[36]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[4]; 
  const double *flux_rhouy_r = &flux_r[8]; 
  const double *flux_rhouz_r = &flux_r[12]; 
  const double *flux_Pxx_r = &flux_r[16]; 
  const double *flux_Pxy_r = &flux_r[20]; 
  const double *flux_Pxz_r = &flux_r[24]; 
  const double *flux_Pyy_r = &flux_r[28]; 
  const double *flux_Pyz_r = &flux_r[32]; 
  const double *flux_Pzz_r = &flux_r[36]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[8]; 
  double *outrhouy = &out[16]; 
  double *outrhouz = &out[24]; 
  double *outPxx = &out[32]; 
  double *outPxy = &out[40]; 
  double *outPxz = &out[48]; 
  double *outPyy = &out[56]; 
  double *outPyz = &out[64]; 
  double *outPzz = &out[72]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += (0.7071067811865475*flux_rho_l[1]-0.7071067811865475*flux_rho_r[1])*dx1; 
  outrho[2] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 
  outrho[3] += (0.7071067811865475*flux_rho_l[2]-0.7071067811865475*flux_rho_r[2])*dx1; 
  outrho[4] += -(1.224744871391589*(flux_rho_r[1]+flux_rho_l[1])*dx1); 
  outrho[5] += (0.7071067811865475*flux_rho_l[3]-0.7071067811865475*flux_rho_r[3])*dx1; 
  outrho[6] += -(1.224744871391589*(flux_rho_r[2]+flux_rho_l[2])*dx1); 
  outrho[7] += -(1.224744871391589*(flux_rho_r[3]+flux_rho_l[3])*dx1); 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += (0.7071067811865475*flux_rhoux_l[1]-0.7071067811865475*flux_rhoux_r[1])*dx1; 
  outrhoux[2] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 
  outrhoux[3] += (0.7071067811865475*flux_rhoux_l[2]-0.7071067811865475*flux_rhoux_r[2])*dx1; 
  outrhoux[4] += -(1.224744871391589*(flux_rhoux_r[1]+flux_rhoux_l[1])*dx1); 
  outrhoux[5] += (0.7071067811865475*flux_rhoux_l[3]-0.7071067811865475*flux_rhoux_r[3])*dx1; 
  outrhoux[6] += -(1.224744871391589*(flux_rhoux_r[2]+flux_rhoux_l[2])*dx1); 
  outrhoux[7] += -(1.224744871391589*(flux_rhoux_r[3]+flux_rhoux_l[3])*dx1); 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += (0.7071067811865475*flux_rhouy_l[1]-0.7071067811865475*flux_rhouy_r[1])*dx1; 
  outrhouy[2] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 
  outrhouy[3] += (0.7071067811865475*flux_rhouy_l[2]-0.7071067811865475*flux_rhouy_r[2])*dx1; 
  outrhouy[4] += -(1.224744871391589*(flux_rhouy_r[1]+flux_rhouy_l[1])*dx1); 
  outrhouy[5] += (0.7071067811865475*flux_rhouy_l[3]-0.7071067811865475*flux_rhouy_r[3])*dx1; 
  outrhouy[6] += -(1.224744871391589*(flux_rhouy_r[2]+flux_rhouy_l[2])*dx1); 
  outrhouy[7] += -(1.224744871391589*(flux_rhouy_r[3]+flux_rhouy_l[3])*dx1); 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += (0.7071067811865475*flux_rhouz_l[1]-0.7071067811865475*flux_rhouz_r[1])*dx1; 
  outrhouz[2] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 
  outrhouz[3] += (0.7071067811865475*flux_rhouz_l[2]-0.7071067811865475*flux_rhouz_r[2])*dx1; 
  outrhouz[4] += -(1.224744871391589*(flux_rhouz_r[1]+flux_rhouz_l[1])*dx1); 
  outrhouz[5] += (0.7071067811865475*flux_rhouz_l[3]-0.7071067811865475*flux_rhouz_r[3])*dx1; 
  outrhouz[6] += -(1.224744871391589*(flux_rhouz_r[2]+flux_rhouz_l[2])*dx1); 
  outrhouz[7] += -(1.224744871391589*(flux_rhouz_r[3]+flux_rhouz_l[3])*dx1); 

  outPxx[0] += (0.7071067811865475*flux_Pxx_l[0]-0.7071067811865475*flux_Pxx_r[0])*dx1; 
  outPxx[1] += (0.7071067811865475*flux_Pxx_l[1]-0.7071067811865475*flux_Pxx_r[1])*dx1; 
  outPxx[2] += -(1.224744871391589*(flux_Pxx_r[0]+flux_Pxx_l[0])*dx1); 
  outPxx[3] += (0.7071067811865475*flux_Pxx_l[2]-0.7071067811865475*flux_Pxx_r[2])*dx1; 
  outPxx[4] += -(1.224744871391589*(flux_Pxx_r[1]+flux_Pxx_l[1])*dx1); 
  outPxx[5] += (0.7071067811865475*flux_Pxx_l[3]-0.7071067811865475*flux_Pxx_r[3])*dx1; 
  outPxx[6] += -(1.224744871391589*(flux_Pxx_r[2]+flux_Pxx_l[2])*dx1); 
  outPxx[7] += -(1.224744871391589*(flux_Pxx_r[3]+flux_Pxx_l[3])*dx1); 

  outPxy[0] += (0.7071067811865475*flux_Pxy_l[0]-0.7071067811865475*flux_Pxy_r[0])*dx1; 
  outPxy[1] += (0.7071067811865475*flux_Pxy_l[1]-0.7071067811865475*flux_Pxy_r[1])*dx1; 
  outPxy[2] += -(1.224744871391589*(flux_Pxy_r[0]+flux_Pxy_l[0])*dx1); 
  outPxy[3] += (0.7071067811865475*flux_Pxy_l[2]-0.7071067811865475*flux_Pxy_r[2])*dx1; 
  outPxy[4] += -(1.224744871391589*(flux_Pxy_r[1]+flux_Pxy_l[1])*dx1); 
  outPxy[5] += (0.7071067811865475*flux_Pxy_l[3]-0.7071067811865475*flux_Pxy_r[3])*dx1; 
  outPxy[6] += -(1.224744871391589*(flux_Pxy_r[2]+flux_Pxy_l[2])*dx1); 
  outPxy[7] += -(1.224744871391589*(flux_Pxy_r[3]+flux_Pxy_l[3])*dx1); 

  outPxz[0] += (0.7071067811865475*flux_Pxz_l[0]-0.7071067811865475*flux_Pxz_r[0])*dx1; 
  outPxz[1] += (0.7071067811865475*flux_Pxz_l[1]-0.7071067811865475*flux_Pxz_r[1])*dx1; 
  outPxz[2] += -(1.224744871391589*(flux_Pxz_r[0]+flux_Pxz_l[0])*dx1); 
  outPxz[3] += (0.7071067811865475*flux_Pxz_l[2]-0.7071067811865475*flux_Pxz_r[2])*dx1; 
  outPxz[4] += -(1.224744871391589*(flux_Pxz_r[1]+flux_Pxz_l[1])*dx1); 
  outPxz[5] += (0.7071067811865475*flux_Pxz_l[3]-0.7071067811865475*flux_Pxz_r[3])*dx1; 
  outPxz[6] += -(1.224744871391589*(flux_Pxz_r[2]+flux_Pxz_l[2])*dx1); 
  outPxz[7] += -(1.224744871391589*(flux_Pxz_r[3]+flux_Pxz_l[3])*dx1); 

  outPyy[0] += (0.7071067811865475*flux_Pyy_l[0]-0.7071067811865475*flux_Pyy_r[0])*dx1; 
  outPyy[1] += (0.7071067811865475*flux_Pyy_l[1]-0.7071067811865475*flux_Pyy_r[1])*dx1; 
  outPyy[2] += -(1.224744871391589*(flux_Pyy_r[0]+flux_Pyy_l[0])*dx1); 
  outPyy[3] += (0.7071067811865475*flux_Pyy_l[2]-0.7071067811865475*flux_Pyy_r[2])*dx1; 
  outPyy[4] += -(1.224744871391589*(flux_Pyy_r[1]+flux_Pyy_l[1])*dx1); 
  outPyy[5] += (0.7071067811865475*flux_Pyy_l[3]-0.7071067811865475*flux_Pyy_r[3])*dx1; 
  outPyy[6] += -(1.224744871391589*(flux_Pyy_r[2]+flux_Pyy_l[2])*dx1); 
  outPyy[7] += -(1.224744871391589*(flux_Pyy_r[3]+flux_Pyy_l[3])*dx1); 

  outPyz[0] += (0.7071067811865475*flux_Pyz_l[0]-0.7071067811865475*flux_Pyz_r[0])*dx1; 
  outPyz[1] += (0.7071067811865475*flux_Pyz_l[1]-0.7071067811865475*flux_Pyz_r[1])*dx1; 
  outPyz[2] += -(1.224744871391589*(flux_Pyz_r[0]+flux_Pyz_l[0])*dx1); 
  outPyz[3] += (0.7071067811865475*flux_Pyz_l[2]-0.7071067811865475*flux_Pyz_r[2])*dx1; 
  outPyz[4] += -(1.224744871391589*(flux_Pyz_r[1]+flux_Pyz_l[1])*dx1); 
  outPyz[5] += (0.7071067811865475*flux_Pyz_l[3]-0.7071067811865475*flux_Pyz_r[3])*dx1; 
  outPyz[6] += -(1.224744871391589*(flux_Pyz_r[2]+flux_Pyz_l[2])*dx1); 
  outPyz[7] += -(1.224744871391589*(flux_Pyz_r[3]+flux_Pyz_l[3])*dx1); 

  outPzz[0] += (0.7071067811865475*flux_Pzz_l[0]-0.7071067811865475*flux_Pzz_r[0])*dx1; 
  outPzz[1] += (0.7071067811865475*flux_Pzz_l[1]-0.7071067811865475*flux_Pzz_r[1])*dx1; 
  outPzz[2] += -(1.224744871391589*(flux_Pzz_r[0]+flux_Pzz_l[0])*dx1); 
  outPzz[3] += (0.7071067811865475*flux_Pzz_l[2]-0.7071067811865475*flux_Pzz_r[2])*dx1; 
  outPzz[4] += -(1.224744871391589*(flux_Pzz_r[1]+flux_Pzz_l[1])*dx1); 
  outPzz[5] += (0.7071067811865475*flux_Pzz_l[3]-0.7071067811865475*flux_Pzz_r[3])*dx1; 
  outPzz[6] += -(1.224744871391589*(flux_Pzz_r[2]+flux_Pzz_l[2])*dx1); 
  outPzz[7] += -(1.224744871391589*(flux_Pzz_r[3]+flux_Pzz_l[3])*dx1); 

  return 0.; 
} 
