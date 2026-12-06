#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_surfx_2x_tensor_p2(const double *w, const double *dx,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dx[NDIM]:     Cell spacing (computational).
  // flux_l/r:     Surface expansions of the numerical fluxes through the lower faces of the cell
  //               and of the cell to the right, for each direction ([Ex, Ey, Ez, Bx, By, Bz,
  //               phi, psi], 3 modes each); this kernel reads those of direction x.
  // out:          Incremented output.

  const double dx1 = 2.0/dx[0]; 

  const double *flux_ex_l = &flux_l[0]; 
  const double *flux_ey_l = &flux_l[3]; 
  const double *flux_ez_l = &flux_l[6]; 
  const double *flux_bx_l = &flux_l[9]; 
  const double *flux_by_l = &flux_l[12]; 
  const double *flux_bz_l = &flux_l[15]; 
  const double *flux_phi_l = &flux_l[18]; 
  const double *flux_psi_l = &flux_l[21]; 

  const double *flux_ex_r = &flux_r[0]; 
  const double *flux_ey_r = &flux_r[3]; 
  const double *flux_ez_r = &flux_r[6]; 
  const double *flux_bx_r = &flux_r[9]; 
  const double *flux_by_r = &flux_r[12]; 
  const double *flux_bz_r = &flux_r[15]; 
  const double *flux_phi_r = &flux_r[18]; 
  const double *flux_psi_r = &flux_r[21]; 

  double *outEx = &out[0]; 
  double *outEy = &out[9]; 
  double *outEz = &out[18]; 
  double *outBx = &out[27]; 
  double *outBy = &out[36]; 
  double *outBz = &out[45]; 
  double *outPhi = &out[54]; 
  double *outPsi = &out[63]; 

  outEx[0] += (0.7071067811865475*flux_ex_l[0]-0.7071067811865475*flux_ex_r[0])*dx1; 
  outEx[1] += -(1.224744871391589*(flux_ex_r[0]+flux_ex_l[0])*dx1); 
  outEx[2] += (0.7071067811865475*flux_ex_l[1]-0.7071067811865475*flux_ex_r[1])*dx1; 
  outEx[3] += -(1.224744871391589*(flux_ex_r[1]+flux_ex_l[1])*dx1); 
  outEx[4] += (1.5811388300841895*flux_ex_l[0]-1.5811388300841895*flux_ex_r[0])*dx1; 
  outEx[5] += (0.7071067811865475*flux_ex_l[2]-0.7071067811865475*flux_ex_r[2])*dx1; 
  outEx[6] += (1.5811388300841898*flux_ex_l[1]-1.5811388300841898*flux_ex_r[1])*dx1; 
  outEx[7] += -(1.224744871391589*(flux_ex_r[2]+flux_ex_l[2])*dx1); 
  outEx[8] += (1.5811388300841895*flux_ex_l[2]-1.5811388300841895*flux_ex_r[2])*dx1; 

  outEy[0] += (0.7071067811865475*flux_ey_l[0]-0.7071067811865475*flux_ey_r[0])*dx1; 
  outEy[1] += -(1.224744871391589*(flux_ey_r[0]+flux_ey_l[0])*dx1); 
  outEy[2] += (0.7071067811865475*flux_ey_l[1]-0.7071067811865475*flux_ey_r[1])*dx1; 
  outEy[3] += -(1.224744871391589*(flux_ey_r[1]+flux_ey_l[1])*dx1); 
  outEy[4] += (1.5811388300841895*flux_ey_l[0]-1.5811388300841895*flux_ey_r[0])*dx1; 
  outEy[5] += (0.7071067811865475*flux_ey_l[2]-0.7071067811865475*flux_ey_r[2])*dx1; 
  outEy[6] += (1.5811388300841898*flux_ey_l[1]-1.5811388300841898*flux_ey_r[1])*dx1; 
  outEy[7] += -(1.224744871391589*(flux_ey_r[2]+flux_ey_l[2])*dx1); 
  outEy[8] += (1.5811388300841895*flux_ey_l[2]-1.5811388300841895*flux_ey_r[2])*dx1; 

  outEz[0] += (0.7071067811865475*flux_ez_l[0]-0.7071067811865475*flux_ez_r[0])*dx1; 
  outEz[1] += -(1.224744871391589*(flux_ez_r[0]+flux_ez_l[0])*dx1); 
  outEz[2] += (0.7071067811865475*flux_ez_l[1]-0.7071067811865475*flux_ez_r[1])*dx1; 
  outEz[3] += -(1.224744871391589*(flux_ez_r[1]+flux_ez_l[1])*dx1); 
  outEz[4] += (1.5811388300841895*flux_ez_l[0]-1.5811388300841895*flux_ez_r[0])*dx1; 
  outEz[5] += (0.7071067811865475*flux_ez_l[2]-0.7071067811865475*flux_ez_r[2])*dx1; 
  outEz[6] += (1.5811388300841898*flux_ez_l[1]-1.5811388300841898*flux_ez_r[1])*dx1; 
  outEz[7] += -(1.224744871391589*(flux_ez_r[2]+flux_ez_l[2])*dx1); 
  outEz[8] += (1.5811388300841895*flux_ez_l[2]-1.5811388300841895*flux_ez_r[2])*dx1; 

  outBx[0] += (0.7071067811865475*flux_bx_l[0]-0.7071067811865475*flux_bx_r[0])*dx1; 
  outBx[1] += -(1.224744871391589*(flux_bx_r[0]+flux_bx_l[0])*dx1); 
  outBx[2] += (0.7071067811865475*flux_bx_l[1]-0.7071067811865475*flux_bx_r[1])*dx1; 
  outBx[3] += -(1.224744871391589*(flux_bx_r[1]+flux_bx_l[1])*dx1); 
  outBx[4] += (1.5811388300841895*flux_bx_l[0]-1.5811388300841895*flux_bx_r[0])*dx1; 
  outBx[5] += (0.7071067811865475*flux_bx_l[2]-0.7071067811865475*flux_bx_r[2])*dx1; 
  outBx[6] += (1.5811388300841898*flux_bx_l[1]-1.5811388300841898*flux_bx_r[1])*dx1; 
  outBx[7] += -(1.224744871391589*(flux_bx_r[2]+flux_bx_l[2])*dx1); 
  outBx[8] += (1.5811388300841895*flux_bx_l[2]-1.5811388300841895*flux_bx_r[2])*dx1; 

  outBy[0] += (0.7071067811865475*flux_by_l[0]-0.7071067811865475*flux_by_r[0])*dx1; 
  outBy[1] += -(1.224744871391589*(flux_by_r[0]+flux_by_l[0])*dx1); 
  outBy[2] += (0.7071067811865475*flux_by_l[1]-0.7071067811865475*flux_by_r[1])*dx1; 
  outBy[3] += -(1.224744871391589*(flux_by_r[1]+flux_by_l[1])*dx1); 
  outBy[4] += (1.5811388300841895*flux_by_l[0]-1.5811388300841895*flux_by_r[0])*dx1; 
  outBy[5] += (0.7071067811865475*flux_by_l[2]-0.7071067811865475*flux_by_r[2])*dx1; 
  outBy[6] += (1.5811388300841898*flux_by_l[1]-1.5811388300841898*flux_by_r[1])*dx1; 
  outBy[7] += -(1.224744871391589*(flux_by_r[2]+flux_by_l[2])*dx1); 
  outBy[8] += (1.5811388300841895*flux_by_l[2]-1.5811388300841895*flux_by_r[2])*dx1; 

  outBz[0] += (0.7071067811865475*flux_bz_l[0]-0.7071067811865475*flux_bz_r[0])*dx1; 
  outBz[1] += -(1.224744871391589*(flux_bz_r[0]+flux_bz_l[0])*dx1); 
  outBz[2] += (0.7071067811865475*flux_bz_l[1]-0.7071067811865475*flux_bz_r[1])*dx1; 
  outBz[3] += -(1.224744871391589*(flux_bz_r[1]+flux_bz_l[1])*dx1); 
  outBz[4] += (1.5811388300841895*flux_bz_l[0]-1.5811388300841895*flux_bz_r[0])*dx1; 
  outBz[5] += (0.7071067811865475*flux_bz_l[2]-0.7071067811865475*flux_bz_r[2])*dx1; 
  outBz[6] += (1.5811388300841898*flux_bz_l[1]-1.5811388300841898*flux_bz_r[1])*dx1; 
  outBz[7] += -(1.224744871391589*(flux_bz_r[2]+flux_bz_l[2])*dx1); 
  outBz[8] += (1.5811388300841895*flux_bz_l[2]-1.5811388300841895*flux_bz_r[2])*dx1; 

  outPhi[0] += (0.7071067811865475*flux_phi_l[0]-0.7071067811865475*flux_phi_r[0])*dx1; 
  outPhi[1] += -(1.224744871391589*(flux_phi_r[0]+flux_phi_l[0])*dx1); 
  outPhi[2] += (0.7071067811865475*flux_phi_l[1]-0.7071067811865475*flux_phi_r[1])*dx1; 
  outPhi[3] += -(1.224744871391589*(flux_phi_r[1]+flux_phi_l[1])*dx1); 
  outPhi[4] += (1.5811388300841895*flux_phi_l[0]-1.5811388300841895*flux_phi_r[0])*dx1; 
  outPhi[5] += (0.7071067811865475*flux_phi_l[2]-0.7071067811865475*flux_phi_r[2])*dx1; 
  outPhi[6] += (1.5811388300841898*flux_phi_l[1]-1.5811388300841898*flux_phi_r[1])*dx1; 
  outPhi[7] += -(1.224744871391589*(flux_phi_r[2]+flux_phi_l[2])*dx1); 
  outPhi[8] += (1.5811388300841895*flux_phi_l[2]-1.5811388300841895*flux_phi_r[2])*dx1; 

  outPsi[0] += (0.7071067811865475*flux_psi_l[0]-0.7071067811865475*flux_psi_r[0])*dx1; 
  outPsi[1] += -(1.224744871391589*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outPsi[2] += (0.7071067811865475*flux_psi_l[1]-0.7071067811865475*flux_psi_r[1])*dx1; 
  outPsi[3] += -(1.224744871391589*(flux_psi_r[1]+flux_psi_l[1])*dx1); 
  outPsi[4] += (1.5811388300841895*flux_psi_l[0]-1.5811388300841895*flux_psi_r[0])*dx1; 
  outPsi[5] += (0.7071067811865475*flux_psi_l[2]-0.7071067811865475*flux_psi_r[2])*dx1; 
  outPsi[6] += (1.5811388300841898*flux_psi_l[1]-1.5811388300841898*flux_psi_r[1])*dx1; 
  outPsi[7] += -(1.224744871391589*(flux_psi_r[2]+flux_psi_l[2])*dx1); 
  outPsi[8] += (1.5811388300841895*flux_psi_l[2]-1.5811388300841895*flux_psi_r[2])*dx1; 

  return 0.;

} 
