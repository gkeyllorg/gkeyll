#include <gkyl_euler_kernels.h> 
GKYL_CU_DH double euler_surfx_2x_tensor_p2(const double *w, const double *dxv, const double *jacob_pos,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dxv[NDIM]:    Cell spacing (computational).
  // jacob_pos:    Position-map Jacobian per configuration direction of the cell (cdim blocks of
  //               3 equal entries): its physical size in direction d is J_d dxv[d].
  // flux_l/r:     Surface expansions of the numerical flux through the lower/upper face of the
  //               cell ([F_rho, F_rhoux, F_rhouy, F_rhouz, F_energy], 3 modes each).
  // out:          Incremented output.

  const double dx1 = 2.0/(dxv[0]*jacob_pos[0]); 

  const double *flux_rho_l = &flux_l[0]; 
  const double *flux_rhoux_l = &flux_l[3]; 
  const double *flux_rhouy_l = &flux_l[6]; 
  const double *flux_rhouz_l = &flux_l[9]; 
  const double *flux_energy_l = &flux_l[12]; 

  const double *flux_rho_r = &flux_r[0]; 
  const double *flux_rhoux_r = &flux_r[3]; 
  const double *flux_rhouy_r = &flux_r[6]; 
  const double *flux_rhouz_r = &flux_r[9]; 
  const double *flux_energy_r = &flux_r[12]; 

  double *outrho = &out[0]; 
  double *outrhoux = &out[9]; 
  double *outrhouy = &out[18]; 
  double *outrhouz = &out[27]; 
  double *outenergy = &out[36]; 

  outrho[0] += (0.7071067811865475*flux_rho_l[0]-0.7071067811865475*flux_rho_r[0])*dx1; 
  outrho[1] += -(1.224744871391589*(flux_rho_r[0]+flux_rho_l[0])*dx1); 
  outrho[2] += (0.7071067811865475*flux_rho_l[1]-0.7071067811865475*flux_rho_r[1])*dx1; 
  outrho[3] += -(1.224744871391589*(flux_rho_r[1]+flux_rho_l[1])*dx1); 
  outrho[4] += (1.5811388300841895*flux_rho_l[0]-1.5811388300841895*flux_rho_r[0])*dx1; 
  outrho[5] += (0.7071067811865475*flux_rho_l[2]-0.7071067811865475*flux_rho_r[2])*dx1; 
  outrho[6] += (1.5811388300841898*flux_rho_l[1]-1.5811388300841898*flux_rho_r[1])*dx1; 
  outrho[7] += -(1.224744871391589*(flux_rho_r[2]+flux_rho_l[2])*dx1); 
  outrho[8] += (1.5811388300841895*flux_rho_l[2]-1.5811388300841895*flux_rho_r[2])*dx1; 

  outrhoux[0] += (0.7071067811865475*flux_rhoux_l[0]-0.7071067811865475*flux_rhoux_r[0])*dx1; 
  outrhoux[1] += -(1.224744871391589*(flux_rhoux_r[0]+flux_rhoux_l[0])*dx1); 
  outrhoux[2] += (0.7071067811865475*flux_rhoux_l[1]-0.7071067811865475*flux_rhoux_r[1])*dx1; 
  outrhoux[3] += -(1.224744871391589*(flux_rhoux_r[1]+flux_rhoux_l[1])*dx1); 
  outrhoux[4] += (1.5811388300841895*flux_rhoux_l[0]-1.5811388300841895*flux_rhoux_r[0])*dx1; 
  outrhoux[5] += (0.7071067811865475*flux_rhoux_l[2]-0.7071067811865475*flux_rhoux_r[2])*dx1; 
  outrhoux[6] += (1.5811388300841898*flux_rhoux_l[1]-1.5811388300841898*flux_rhoux_r[1])*dx1; 
  outrhoux[7] += -(1.224744871391589*(flux_rhoux_r[2]+flux_rhoux_l[2])*dx1); 
  outrhoux[8] += (1.5811388300841895*flux_rhoux_l[2]-1.5811388300841895*flux_rhoux_r[2])*dx1; 

  outrhouy[0] += (0.7071067811865475*flux_rhouy_l[0]-0.7071067811865475*flux_rhouy_r[0])*dx1; 
  outrhouy[1] += -(1.224744871391589*(flux_rhouy_r[0]+flux_rhouy_l[0])*dx1); 
  outrhouy[2] += (0.7071067811865475*flux_rhouy_l[1]-0.7071067811865475*flux_rhouy_r[1])*dx1; 
  outrhouy[3] += -(1.224744871391589*(flux_rhouy_r[1]+flux_rhouy_l[1])*dx1); 
  outrhouy[4] += (1.5811388300841895*flux_rhouy_l[0]-1.5811388300841895*flux_rhouy_r[0])*dx1; 
  outrhouy[5] += (0.7071067811865475*flux_rhouy_l[2]-0.7071067811865475*flux_rhouy_r[2])*dx1; 
  outrhouy[6] += (1.5811388300841898*flux_rhouy_l[1]-1.5811388300841898*flux_rhouy_r[1])*dx1; 
  outrhouy[7] += -(1.224744871391589*(flux_rhouy_r[2]+flux_rhouy_l[2])*dx1); 
  outrhouy[8] += (1.5811388300841895*flux_rhouy_l[2]-1.5811388300841895*flux_rhouy_r[2])*dx1; 

  outrhouz[0] += (0.7071067811865475*flux_rhouz_l[0]-0.7071067811865475*flux_rhouz_r[0])*dx1; 
  outrhouz[1] += -(1.224744871391589*(flux_rhouz_r[0]+flux_rhouz_l[0])*dx1); 
  outrhouz[2] += (0.7071067811865475*flux_rhouz_l[1]-0.7071067811865475*flux_rhouz_r[1])*dx1; 
  outrhouz[3] += -(1.224744871391589*(flux_rhouz_r[1]+flux_rhouz_l[1])*dx1); 
  outrhouz[4] += (1.5811388300841895*flux_rhouz_l[0]-1.5811388300841895*flux_rhouz_r[0])*dx1; 
  outrhouz[5] += (0.7071067811865475*flux_rhouz_l[2]-0.7071067811865475*flux_rhouz_r[2])*dx1; 
  outrhouz[6] += (1.5811388300841898*flux_rhouz_l[1]-1.5811388300841898*flux_rhouz_r[1])*dx1; 
  outrhouz[7] += -(1.224744871391589*(flux_rhouz_r[2]+flux_rhouz_l[2])*dx1); 
  outrhouz[8] += (1.5811388300841895*flux_rhouz_l[2]-1.5811388300841895*flux_rhouz_r[2])*dx1; 

  outenergy[0] += (0.7071067811865475*flux_energy_l[0]-0.7071067811865475*flux_energy_r[0])*dx1; 
  outenergy[1] += -(1.224744871391589*(flux_energy_r[0]+flux_energy_l[0])*dx1); 
  outenergy[2] += (0.7071067811865475*flux_energy_l[1]-0.7071067811865475*flux_energy_r[1])*dx1; 
  outenergy[3] += -(1.224744871391589*(flux_energy_r[1]+flux_energy_l[1])*dx1); 
  outenergy[4] += (1.5811388300841895*flux_energy_l[0]-1.5811388300841895*flux_energy_r[0])*dx1; 
  outenergy[5] += (0.7071067811865475*flux_energy_l[2]-0.7071067811865475*flux_energy_r[2])*dx1; 
  outenergy[6] += (1.5811388300841898*flux_energy_l[1]-1.5811388300841898*flux_energy_r[1])*dx1; 
  outenergy[7] += -(1.224744871391589*(flux_energy_r[2]+flux_energy_l[2])*dx1); 
  outenergy[8] += (1.5811388300841895*flux_energy_l[2]-1.5811388300841895*flux_energy_r[2])*dx1; 

  return 0.;

} 
