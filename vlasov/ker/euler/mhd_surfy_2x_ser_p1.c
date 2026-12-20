#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH double mhd_surfy_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               2 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_E, F_Bx, F_By, F_Bz, F_psi], 2 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[1]*jacob_pos[2]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[2]; 
  const double *flux_rhouy_l = &flux_l[4]; 
  const double *flux_rhouz_l = &flux_l[6]; 
  const double *flux_E_l = &flux_l[8]; 
  const double *flux_Bx_l = &flux_l[10]; 
  const double *flux_By_l = &flux_l[12]; 
  const double *flux_Bz_l = &flux_l[14]; 
  const double *flux_psi_l = &flux_l[16]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[2]; 
  const double *flux_rhouy_r = &flux_r[4]; 
  const double *flux_rhouz_r = &flux_r[6]; 
  const double *flux_E_r = &flux_r[8]; 
  const double *flux_Bx_r = &flux_r[10]; 
  const double *flux_By_r = &flux_r[12]; 
  const double *flux_Bz_r = &flux_r[14]; 
  const double *flux_psi_r = &flux_r[16]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[4]; 
  double *outrhouy = &out[8]; 
  double *outrhouz = &out[12]; 
  double *outE = &out[16]; 
  double *outBx = &out[20]; 
  double *outBy = &out[24]; 
  double *outBz = &out[28]; 
  double *outpsi = &out[32]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += (0.7071067811865475*flux_rho_l[1]-0.7071067811865475*flux_rho_r[1])*dx1; 
  outrho[2] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 
  outrho[3] += -(1.224744871391589*(flux_rho_r[1]+flux_rho_l[1])*dx1); 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += (0.7071067811865475*flux_rhoux_l[1]-0.7071067811865475*flux_rhoux_r[1])*dx1; 
  outrhoux[2] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 
  outrhoux[3] += -(1.224744871391589*(flux_rhoux_r[1]+flux_rhoux_l[1])*dx1); 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += (0.7071067811865475*flux_rhouy_l[1]-0.7071067811865475*flux_rhouy_r[1])*dx1; 
  outrhouy[2] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 
  outrhouy[3] += -(1.224744871391589*(flux_rhouy_r[1]+flux_rhouy_l[1])*dx1); 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += (0.7071067811865475*flux_rhouz_l[1]-0.7071067811865475*flux_rhouz_r[1])*dx1; 
  outrhouz[2] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 
  outrhouz[3] += -(1.224744871391589*(flux_rhouz_r[1]+flux_rhouz_l[1])*dx1); 

  outE[0] += (0.7071067811865475*flux_E_l[0]-0.7071067811865475*flux_E_r[0])*dx1; 
  outE[1] += (0.7071067811865475*flux_E_l[1]-0.7071067811865475*flux_E_r[1])*dx1; 
  outE[2] += -(1.224744871391589*(flux_E_r[0]+flux_E_l[0])*dx1); 
  outE[3] += -(1.224744871391589*(flux_E_r[1]+flux_E_l[1])*dx1); 

  outBx[0] += (0.7071067811865475*flux_Bx_l[0]-0.7071067811865475*flux_Bx_r[0])*dx1; 
  outBx[1] += (0.7071067811865475*flux_Bx_l[1]-0.7071067811865475*flux_Bx_r[1])*dx1; 
  outBx[2] += -(1.224744871391589*(flux_Bx_r[0]+flux_Bx_l[0])*dx1); 
  outBx[3] += -(1.224744871391589*(flux_Bx_r[1]+flux_Bx_l[1])*dx1); 

  outBy[0] += (0.7071067811865475*flux_By_l[0]-0.7071067811865475*flux_By_r[0])*dx1; 
  outBy[1] += (0.7071067811865475*flux_By_l[1]-0.7071067811865475*flux_By_r[1])*dx1; 
  outBy[2] += -(1.224744871391589*(flux_By_r[0]+flux_By_l[0])*dx1); 
  outBy[3] += -(1.224744871391589*(flux_By_r[1]+flux_By_l[1])*dx1); 

  outBz[0] += (0.7071067811865475*flux_Bz_l[0]-0.7071067811865475*flux_Bz_r[0])*dx1; 
  outBz[1] += (0.7071067811865475*flux_Bz_l[1]-0.7071067811865475*flux_Bz_r[1])*dx1; 
  outBz[2] += -(1.224744871391589*(flux_Bz_r[0]+flux_Bz_l[0])*dx1); 
  outBz[3] += -(1.224744871391589*(flux_Bz_r[1]+flux_Bz_l[1])*dx1); 

  outpsi[0] += (0.7071067811865475*flux_psi_l[0]-0.7071067811865475*flux_psi_r[0])*dx1; 
  outpsi[1] += (0.7071067811865475*flux_psi_l[1]-0.7071067811865475*flux_psi_r[1])*dx1; 
  outpsi[2] += -(1.224744871391589*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outpsi[3] += -(1.224744871391589*(flux_psi_r[1]+flux_psi_l[1])*dx1); 

  return 0.; 
} 
