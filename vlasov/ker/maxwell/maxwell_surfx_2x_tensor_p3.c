#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_surfx_2x_tensor_p3(const double *w, const double *dx,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dx[NDIM]:     Cell spacing (computational).
  // flux_l/r:     Surface expansions of the numerical fluxes through the lower faces of the cell
  //               and of the cell to the right, for each direction ([Ex, Ey, Ez, Bx, By, Bz,
  //               phi, psi], 4 modes each); this kernel reads those of direction x.
  // out:          Incremented output.

  const double dx1 = 2.0/dx[0]; 

  const double *flux_ex_l = &flux_l[0]; 
  const double *flux_ey_l = &flux_l[4]; 
  const double *flux_ez_l = &flux_l[8]; 
  const double *flux_bx_l = &flux_l[12]; 
  const double *flux_by_l = &flux_l[16]; 
  const double *flux_bz_l = &flux_l[20]; 
  const double *flux_phi_l = &flux_l[24]; 
  const double *flux_psi_l = &flux_l[28]; 

  const double *flux_ex_r = &flux_r[0]; 
  const double *flux_ey_r = &flux_r[4]; 
  const double *flux_ez_r = &flux_r[8]; 
  const double *flux_bx_r = &flux_r[12]; 
  const double *flux_by_r = &flux_r[16]; 
  const double *flux_bz_r = &flux_r[20]; 
  const double *flux_phi_r = &flux_r[24]; 
  const double *flux_psi_r = &flux_r[28]; 

  double *outEx = &out[0]; 
  double *outEy = &out[16]; 
  double *outEz = &out[32]; 
  double *outBx = &out[48]; 
  double *outBy = &out[64]; 
  double *outBz = &out[80]; 
  double *outPhi = &out[96]; 
  double *outPsi = &out[112]; 

  outEx[0] += (0.7071067811865475*flux_ex_l[0]-0.7071067811865475*flux_ex_r[0])*dx1; 
  outEx[1] += -(1.224744871391589*(flux_ex_r[0]+flux_ex_l[0])*dx1); 
  outEx[2] += (0.7071067811865475*flux_ex_l[1]-0.7071067811865475*flux_ex_r[1])*dx1; 
  outEx[3] += -(1.224744871391589*(flux_ex_r[1]+flux_ex_l[1])*dx1); 
  outEx[4] += (1.5811388300841895*flux_ex_l[0]-1.5811388300841895*flux_ex_r[0])*dx1; 
  outEx[5] += (0.7071067811865475*flux_ex_l[2]-0.7071067811865475*flux_ex_r[2])*dx1; 
  outEx[6] += (1.5811388300841898*flux_ex_l[1]-1.5811388300841898*flux_ex_r[1])*dx1; 
  outEx[7] += -(1.224744871391589*(flux_ex_r[2]+flux_ex_l[2])*dx1); 
  outEx[8] += -(1.8708286933869707*(flux_ex_r[0]+flux_ex_l[0])*dx1); 
  outEx[9] += (0.7071067811865475*flux_ex_l[3]-0.7071067811865475*flux_ex_r[3])*dx1; 
  outEx[10] += (1.5811388300841895*flux_ex_l[2]-1.5811388300841895*flux_ex_r[2])*dx1; 
  outEx[11] += -(1.8708286933869707*(flux_ex_r[1]+flux_ex_l[1])*dx1); 
  outEx[12] += -(1.2247448713915887*(flux_ex_r[3]+flux_ex_l[3])*dx1); 
  outEx[13] += -(1.8708286933869704*(flux_ex_r[2]+flux_ex_l[2])*dx1); 
  outEx[14] += (1.5811388300841895*flux_ex_l[3]-1.5811388300841895*flux_ex_r[3])*dx1; 
  outEx[15] += -(1.8708286933869707*(flux_ex_r[3]+flux_ex_l[3])*dx1); 

  outEy[0] += (0.7071067811865475*flux_ey_l[0]-0.7071067811865475*flux_ey_r[0])*dx1; 
  outEy[1] += -(1.224744871391589*(flux_ey_r[0]+flux_ey_l[0])*dx1); 
  outEy[2] += (0.7071067811865475*flux_ey_l[1]-0.7071067811865475*flux_ey_r[1])*dx1; 
  outEy[3] += -(1.224744871391589*(flux_ey_r[1]+flux_ey_l[1])*dx1); 
  outEy[4] += (1.5811388300841895*flux_ey_l[0]-1.5811388300841895*flux_ey_r[0])*dx1; 
  outEy[5] += (0.7071067811865475*flux_ey_l[2]-0.7071067811865475*flux_ey_r[2])*dx1; 
  outEy[6] += (1.5811388300841898*flux_ey_l[1]-1.5811388300841898*flux_ey_r[1])*dx1; 
  outEy[7] += -(1.224744871391589*(flux_ey_r[2]+flux_ey_l[2])*dx1); 
  outEy[8] += -(1.8708286933869707*(flux_ey_r[0]+flux_ey_l[0])*dx1); 
  outEy[9] += (0.7071067811865475*flux_ey_l[3]-0.7071067811865475*flux_ey_r[3])*dx1; 
  outEy[10] += (1.5811388300841895*flux_ey_l[2]-1.5811388300841895*flux_ey_r[2])*dx1; 
  outEy[11] += -(1.8708286933869707*(flux_ey_r[1]+flux_ey_l[1])*dx1); 
  outEy[12] += -(1.2247448713915887*(flux_ey_r[3]+flux_ey_l[3])*dx1); 
  outEy[13] += -(1.8708286933869704*(flux_ey_r[2]+flux_ey_l[2])*dx1); 
  outEy[14] += (1.5811388300841895*flux_ey_l[3]-1.5811388300841895*flux_ey_r[3])*dx1; 
  outEy[15] += -(1.8708286933869707*(flux_ey_r[3]+flux_ey_l[3])*dx1); 

  outEz[0] += (0.7071067811865475*flux_ez_l[0]-0.7071067811865475*flux_ez_r[0])*dx1; 
  outEz[1] += -(1.224744871391589*(flux_ez_r[0]+flux_ez_l[0])*dx1); 
  outEz[2] += (0.7071067811865475*flux_ez_l[1]-0.7071067811865475*flux_ez_r[1])*dx1; 
  outEz[3] += -(1.224744871391589*(flux_ez_r[1]+flux_ez_l[1])*dx1); 
  outEz[4] += (1.5811388300841895*flux_ez_l[0]-1.5811388300841895*flux_ez_r[0])*dx1; 
  outEz[5] += (0.7071067811865475*flux_ez_l[2]-0.7071067811865475*flux_ez_r[2])*dx1; 
  outEz[6] += (1.5811388300841898*flux_ez_l[1]-1.5811388300841898*flux_ez_r[1])*dx1; 
  outEz[7] += -(1.224744871391589*(flux_ez_r[2]+flux_ez_l[2])*dx1); 
  outEz[8] += -(1.8708286933869707*(flux_ez_r[0]+flux_ez_l[0])*dx1); 
  outEz[9] += (0.7071067811865475*flux_ez_l[3]-0.7071067811865475*flux_ez_r[3])*dx1; 
  outEz[10] += (1.5811388300841895*flux_ez_l[2]-1.5811388300841895*flux_ez_r[2])*dx1; 
  outEz[11] += -(1.8708286933869707*(flux_ez_r[1]+flux_ez_l[1])*dx1); 
  outEz[12] += -(1.2247448713915887*(flux_ez_r[3]+flux_ez_l[3])*dx1); 
  outEz[13] += -(1.8708286933869704*(flux_ez_r[2]+flux_ez_l[2])*dx1); 
  outEz[14] += (1.5811388300841895*flux_ez_l[3]-1.5811388300841895*flux_ez_r[3])*dx1; 
  outEz[15] += -(1.8708286933869707*(flux_ez_r[3]+flux_ez_l[3])*dx1); 

  outBx[0] += (0.7071067811865475*flux_bx_l[0]-0.7071067811865475*flux_bx_r[0])*dx1; 
  outBx[1] += -(1.224744871391589*(flux_bx_r[0]+flux_bx_l[0])*dx1); 
  outBx[2] += (0.7071067811865475*flux_bx_l[1]-0.7071067811865475*flux_bx_r[1])*dx1; 
  outBx[3] += -(1.224744871391589*(flux_bx_r[1]+flux_bx_l[1])*dx1); 
  outBx[4] += (1.5811388300841895*flux_bx_l[0]-1.5811388300841895*flux_bx_r[0])*dx1; 
  outBx[5] += (0.7071067811865475*flux_bx_l[2]-0.7071067811865475*flux_bx_r[2])*dx1; 
  outBx[6] += (1.5811388300841898*flux_bx_l[1]-1.5811388300841898*flux_bx_r[1])*dx1; 
  outBx[7] += -(1.224744871391589*(flux_bx_r[2]+flux_bx_l[2])*dx1); 
  outBx[8] += -(1.8708286933869707*(flux_bx_r[0]+flux_bx_l[0])*dx1); 
  outBx[9] += (0.7071067811865475*flux_bx_l[3]-0.7071067811865475*flux_bx_r[3])*dx1; 
  outBx[10] += (1.5811388300841895*flux_bx_l[2]-1.5811388300841895*flux_bx_r[2])*dx1; 
  outBx[11] += -(1.8708286933869707*(flux_bx_r[1]+flux_bx_l[1])*dx1); 
  outBx[12] += -(1.2247448713915887*(flux_bx_r[3]+flux_bx_l[3])*dx1); 
  outBx[13] += -(1.8708286933869704*(flux_bx_r[2]+flux_bx_l[2])*dx1); 
  outBx[14] += (1.5811388300841895*flux_bx_l[3]-1.5811388300841895*flux_bx_r[3])*dx1; 
  outBx[15] += -(1.8708286933869707*(flux_bx_r[3]+flux_bx_l[3])*dx1); 

  outBy[0] += (0.7071067811865475*flux_by_l[0]-0.7071067811865475*flux_by_r[0])*dx1; 
  outBy[1] += -(1.224744871391589*(flux_by_r[0]+flux_by_l[0])*dx1); 
  outBy[2] += (0.7071067811865475*flux_by_l[1]-0.7071067811865475*flux_by_r[1])*dx1; 
  outBy[3] += -(1.224744871391589*(flux_by_r[1]+flux_by_l[1])*dx1); 
  outBy[4] += (1.5811388300841895*flux_by_l[0]-1.5811388300841895*flux_by_r[0])*dx1; 
  outBy[5] += (0.7071067811865475*flux_by_l[2]-0.7071067811865475*flux_by_r[2])*dx1; 
  outBy[6] += (1.5811388300841898*flux_by_l[1]-1.5811388300841898*flux_by_r[1])*dx1; 
  outBy[7] += -(1.224744871391589*(flux_by_r[2]+flux_by_l[2])*dx1); 
  outBy[8] += -(1.8708286933869707*(flux_by_r[0]+flux_by_l[0])*dx1); 
  outBy[9] += (0.7071067811865475*flux_by_l[3]-0.7071067811865475*flux_by_r[3])*dx1; 
  outBy[10] += (1.5811388300841895*flux_by_l[2]-1.5811388300841895*flux_by_r[2])*dx1; 
  outBy[11] += -(1.8708286933869707*(flux_by_r[1]+flux_by_l[1])*dx1); 
  outBy[12] += -(1.2247448713915887*(flux_by_r[3]+flux_by_l[3])*dx1); 
  outBy[13] += -(1.8708286933869704*(flux_by_r[2]+flux_by_l[2])*dx1); 
  outBy[14] += (1.5811388300841895*flux_by_l[3]-1.5811388300841895*flux_by_r[3])*dx1; 
  outBy[15] += -(1.8708286933869707*(flux_by_r[3]+flux_by_l[3])*dx1); 

  outBz[0] += (0.7071067811865475*flux_bz_l[0]-0.7071067811865475*flux_bz_r[0])*dx1; 
  outBz[1] += -(1.224744871391589*(flux_bz_r[0]+flux_bz_l[0])*dx1); 
  outBz[2] += (0.7071067811865475*flux_bz_l[1]-0.7071067811865475*flux_bz_r[1])*dx1; 
  outBz[3] += -(1.224744871391589*(flux_bz_r[1]+flux_bz_l[1])*dx1); 
  outBz[4] += (1.5811388300841895*flux_bz_l[0]-1.5811388300841895*flux_bz_r[0])*dx1; 
  outBz[5] += (0.7071067811865475*flux_bz_l[2]-0.7071067811865475*flux_bz_r[2])*dx1; 
  outBz[6] += (1.5811388300841898*flux_bz_l[1]-1.5811388300841898*flux_bz_r[1])*dx1; 
  outBz[7] += -(1.224744871391589*(flux_bz_r[2]+flux_bz_l[2])*dx1); 
  outBz[8] += -(1.8708286933869707*(flux_bz_r[0]+flux_bz_l[0])*dx1); 
  outBz[9] += (0.7071067811865475*flux_bz_l[3]-0.7071067811865475*flux_bz_r[3])*dx1; 
  outBz[10] += (1.5811388300841895*flux_bz_l[2]-1.5811388300841895*flux_bz_r[2])*dx1; 
  outBz[11] += -(1.8708286933869707*(flux_bz_r[1]+flux_bz_l[1])*dx1); 
  outBz[12] += -(1.2247448713915887*(flux_bz_r[3]+flux_bz_l[3])*dx1); 
  outBz[13] += -(1.8708286933869704*(flux_bz_r[2]+flux_bz_l[2])*dx1); 
  outBz[14] += (1.5811388300841895*flux_bz_l[3]-1.5811388300841895*flux_bz_r[3])*dx1; 
  outBz[15] += -(1.8708286933869707*(flux_bz_r[3]+flux_bz_l[3])*dx1); 

  outPhi[0] += (0.7071067811865475*flux_phi_l[0]-0.7071067811865475*flux_phi_r[0])*dx1; 
  outPhi[1] += -(1.224744871391589*(flux_phi_r[0]+flux_phi_l[0])*dx1); 
  outPhi[2] += (0.7071067811865475*flux_phi_l[1]-0.7071067811865475*flux_phi_r[1])*dx1; 
  outPhi[3] += -(1.224744871391589*(flux_phi_r[1]+flux_phi_l[1])*dx1); 
  outPhi[4] += (1.5811388300841895*flux_phi_l[0]-1.5811388300841895*flux_phi_r[0])*dx1; 
  outPhi[5] += (0.7071067811865475*flux_phi_l[2]-0.7071067811865475*flux_phi_r[2])*dx1; 
  outPhi[6] += (1.5811388300841898*flux_phi_l[1]-1.5811388300841898*flux_phi_r[1])*dx1; 
  outPhi[7] += -(1.224744871391589*(flux_phi_r[2]+flux_phi_l[2])*dx1); 
  outPhi[8] += -(1.8708286933869707*(flux_phi_r[0]+flux_phi_l[0])*dx1); 
  outPhi[9] += (0.7071067811865475*flux_phi_l[3]-0.7071067811865475*flux_phi_r[3])*dx1; 
  outPhi[10] += (1.5811388300841895*flux_phi_l[2]-1.5811388300841895*flux_phi_r[2])*dx1; 
  outPhi[11] += -(1.8708286933869707*(flux_phi_r[1]+flux_phi_l[1])*dx1); 
  outPhi[12] += -(1.2247448713915887*(flux_phi_r[3]+flux_phi_l[3])*dx1); 
  outPhi[13] += -(1.8708286933869704*(flux_phi_r[2]+flux_phi_l[2])*dx1); 
  outPhi[14] += (1.5811388300841895*flux_phi_l[3]-1.5811388300841895*flux_phi_r[3])*dx1; 
  outPhi[15] += -(1.8708286933869707*(flux_phi_r[3]+flux_phi_l[3])*dx1); 

  outPsi[0] += (0.7071067811865475*flux_psi_l[0]-0.7071067811865475*flux_psi_r[0])*dx1; 
  outPsi[1] += -(1.224744871391589*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outPsi[2] += (0.7071067811865475*flux_psi_l[1]-0.7071067811865475*flux_psi_r[1])*dx1; 
  outPsi[3] += -(1.224744871391589*(flux_psi_r[1]+flux_psi_l[1])*dx1); 
  outPsi[4] += (1.5811388300841895*flux_psi_l[0]-1.5811388300841895*flux_psi_r[0])*dx1; 
  outPsi[5] += (0.7071067811865475*flux_psi_l[2]-0.7071067811865475*flux_psi_r[2])*dx1; 
  outPsi[6] += (1.5811388300841898*flux_psi_l[1]-1.5811388300841898*flux_psi_r[1])*dx1; 
  outPsi[7] += -(1.224744871391589*(flux_psi_r[2]+flux_psi_l[2])*dx1); 
  outPsi[8] += -(1.8708286933869707*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outPsi[9] += (0.7071067811865475*flux_psi_l[3]-0.7071067811865475*flux_psi_r[3])*dx1; 
  outPsi[10] += (1.5811388300841895*flux_psi_l[2]-1.5811388300841895*flux_psi_r[2])*dx1; 
  outPsi[11] += -(1.8708286933869707*(flux_psi_r[1]+flux_psi_l[1])*dx1); 
  outPsi[12] += -(1.2247448713915887*(flux_psi_r[3]+flux_psi_l[3])*dx1); 
  outPsi[13] += -(1.8708286933869704*(flux_psi_r[2]+flux_psi_l[2])*dx1); 
  outPsi[14] += (1.5811388300841895*flux_psi_l[3]-1.5811388300841895*flux_psi_r[3])*dx1; 
  outPsi[15] += -(1.8708286933869707*(flux_psi_r[3]+flux_psi_l[3])*dx1); 

  return 0.;

} 
