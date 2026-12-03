#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_surfx_1x_ser_p3(const double *w, const double *dxv, const double *jacob_pos,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               4 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 1 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[1]; 
  const double *flux_rhouy_l = &flux_l[2]; 
  const double *flux_rhouz_l = &flux_l[3]; 
  const double *flux_energy_l = &flux_l[4]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[1]; 
  const double *flux_rhouy_r = &flux_r[2]; 
  const double *flux_rhouz_r = &flux_r[3]; 
  const double *flux_energy_r = &flux_r[4]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[4]; 
  double *outrhouy = &out[8]; 
  double *outrhouz = &out[12]; 
  double *outenergy = &out[16]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 
  outrho[2] += (1.5811388300841895*flux_rho_l[0]-1.5811388300841895*flux_rho_r[0])*dx1; 
  outrho[3] += -(1.8708286933869707*(flux_rho_r[0]+flux_rho_l[0])*dx1); 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 
  outrhoux[2] += (1.5811388300841895*flux_rhoux_l[0]-1.5811388300841895*flux_rhoux_r[0])*dx1; 
  outrhoux[3] += -(1.8708286933869707*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 
  outrhouy[2] += (1.5811388300841895*flux_rhouy_l[0]-1.5811388300841895*flux_rhouy_r[0])*dx1; 
  outrhouy[3] += -(1.8708286933869707*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 
  outrhouz[2] += (1.5811388300841895*flux_rhouz_l[0]-1.5811388300841895*flux_rhouz_r[0])*dx1; 
  outrhouz[3] += -(1.8708286933869707*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 

  outenergy[0] += (0.7071067811865475*flux_energy_l[0]-0.7071067811865475*flux_energy_r[0])*dx1; 
  outenergy[1] += -(1.224744871391589*(flux_energy_r[0]+flux_energy_l[0])*dx1); 
  outenergy[2] += (1.5811388300841895*flux_energy_l[0]-1.5811388300841895*flux_energy_r[0])*dx1; 
  outenergy[3] += -(1.8708286933869707*(flux_energy_r[0]+flux_energy_l[0])*dx1); 

  return 0.;

} 
