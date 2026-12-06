#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_surfz_3x_ser_p1(const double *w, const double *dx,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dx[NDIM]:     Cell spacing (computational).
  // flux_l/r:     Surface expansions of the numerical fluxes through the lower faces of the cell
  //               and of the cell to the right, for each direction ([Ex, Ey, Ez, Bx, By, Bz,
  //               phi, psi], 4 modes each); this kernel reads those of direction z.
  // out:          Incremented output.

  const double dx1 = 2.0/dx[2]; 

  const double *flux_ex_l = &flux_l[64]; 
  const double *flux_ey_l = &flux_l[68]; 
  const double *flux_ez_l = &flux_l[72]; 
  const double *flux_bx_l = &flux_l[76]; 
  const double *flux_by_l = &flux_l[80]; 
  const double *flux_bz_l = &flux_l[84]; 
  const double *flux_phi_l = &flux_l[88]; 
  const double *flux_psi_l = &flux_l[92]; 

  const double *flux_ex_r = &flux_r[64]; 
  const double *flux_ey_r = &flux_r[68]; 
  const double *flux_ez_r = &flux_r[72]; 
  const double *flux_bx_r = &flux_r[76]; 
  const double *flux_by_r = &flux_r[80]; 
  const double *flux_bz_r = &flux_r[84]; 
  const double *flux_phi_r = &flux_r[88]; 
  const double *flux_psi_r = &flux_r[92]; 

  double *outEx = &out[0]; 
  double *outEy = &out[8]; 
  double *outEz = &out[16]; 
  double *outBx = &out[24]; 
  double *outBy = &out[32]; 
  double *outBz = &out[40]; 
  double *outPhi = &out[48]; 
  double *outPsi = &out[56]; 

  outEx[0] += (0.7071067811865475*flux_ex_l[0]-0.7071067811865475*flux_ex_r[0])*dx1; 
  outEx[1] += (0.7071067811865475*flux_ex_l[1]-0.7071067811865475*flux_ex_r[1])*dx1; 
  outEx[2] += (0.7071067811865475*flux_ex_l[2]-0.7071067811865475*flux_ex_r[2])*dx1; 
  outEx[3] += -(1.224744871391589*(flux_ex_r[0]+flux_ex_l[0])*dx1); 
  outEx[4] += (0.7071067811865475*flux_ex_l[3]-0.7071067811865475*flux_ex_r[3])*dx1; 
  outEx[5] += -(1.224744871391589*(flux_ex_r[1]+flux_ex_l[1])*dx1); 
  outEx[6] += -(1.224744871391589*(flux_ex_r[2]+flux_ex_l[2])*dx1); 
  outEx[7] += -(1.224744871391589*(flux_ex_r[3]+flux_ex_l[3])*dx1); 

  outEy[0] += (0.7071067811865475*flux_ey_l[0]-0.7071067811865475*flux_ey_r[0])*dx1; 
  outEy[1] += (0.7071067811865475*flux_ey_l[1]-0.7071067811865475*flux_ey_r[1])*dx1; 
  outEy[2] += (0.7071067811865475*flux_ey_l[2]-0.7071067811865475*flux_ey_r[2])*dx1; 
  outEy[3] += -(1.224744871391589*(flux_ey_r[0]+flux_ey_l[0])*dx1); 
  outEy[4] += (0.7071067811865475*flux_ey_l[3]-0.7071067811865475*flux_ey_r[3])*dx1; 
  outEy[5] += -(1.224744871391589*(flux_ey_r[1]+flux_ey_l[1])*dx1); 
  outEy[6] += -(1.224744871391589*(flux_ey_r[2]+flux_ey_l[2])*dx1); 
  outEy[7] += -(1.224744871391589*(flux_ey_r[3]+flux_ey_l[3])*dx1); 

  outEz[0] += (0.7071067811865475*flux_ez_l[0]-0.7071067811865475*flux_ez_r[0])*dx1; 
  outEz[1] += (0.7071067811865475*flux_ez_l[1]-0.7071067811865475*flux_ez_r[1])*dx1; 
  outEz[2] += (0.7071067811865475*flux_ez_l[2]-0.7071067811865475*flux_ez_r[2])*dx1; 
  outEz[3] += -(1.224744871391589*(flux_ez_r[0]+flux_ez_l[0])*dx1); 
  outEz[4] += (0.7071067811865475*flux_ez_l[3]-0.7071067811865475*flux_ez_r[3])*dx1; 
  outEz[5] += -(1.224744871391589*(flux_ez_r[1]+flux_ez_l[1])*dx1); 
  outEz[6] += -(1.224744871391589*(flux_ez_r[2]+flux_ez_l[2])*dx1); 
  outEz[7] += -(1.224744871391589*(flux_ez_r[3]+flux_ez_l[3])*dx1); 

  outBx[0] += (0.7071067811865475*flux_bx_l[0]-0.7071067811865475*flux_bx_r[0])*dx1; 
  outBx[1] += (0.7071067811865475*flux_bx_l[1]-0.7071067811865475*flux_bx_r[1])*dx1; 
  outBx[2] += (0.7071067811865475*flux_bx_l[2]-0.7071067811865475*flux_bx_r[2])*dx1; 
  outBx[3] += -(1.224744871391589*(flux_bx_r[0]+flux_bx_l[0])*dx1); 
  outBx[4] += (0.7071067811865475*flux_bx_l[3]-0.7071067811865475*flux_bx_r[3])*dx1; 
  outBx[5] += -(1.224744871391589*(flux_bx_r[1]+flux_bx_l[1])*dx1); 
  outBx[6] += -(1.224744871391589*(flux_bx_r[2]+flux_bx_l[2])*dx1); 
  outBx[7] += -(1.224744871391589*(flux_bx_r[3]+flux_bx_l[3])*dx1); 

  outBy[0] += (0.7071067811865475*flux_by_l[0]-0.7071067811865475*flux_by_r[0])*dx1; 
  outBy[1] += (0.7071067811865475*flux_by_l[1]-0.7071067811865475*flux_by_r[1])*dx1; 
  outBy[2] += (0.7071067811865475*flux_by_l[2]-0.7071067811865475*flux_by_r[2])*dx1; 
  outBy[3] += -(1.224744871391589*(flux_by_r[0]+flux_by_l[0])*dx1); 
  outBy[4] += (0.7071067811865475*flux_by_l[3]-0.7071067811865475*flux_by_r[3])*dx1; 
  outBy[5] += -(1.224744871391589*(flux_by_r[1]+flux_by_l[1])*dx1); 
  outBy[6] += -(1.224744871391589*(flux_by_r[2]+flux_by_l[2])*dx1); 
  outBy[7] += -(1.224744871391589*(flux_by_r[3]+flux_by_l[3])*dx1); 

  outBz[0] += (0.7071067811865475*flux_bz_l[0]-0.7071067811865475*flux_bz_r[0])*dx1; 
  outBz[1] += (0.7071067811865475*flux_bz_l[1]-0.7071067811865475*flux_bz_r[1])*dx1; 
  outBz[2] += (0.7071067811865475*flux_bz_l[2]-0.7071067811865475*flux_bz_r[2])*dx1; 
  outBz[3] += -(1.224744871391589*(flux_bz_r[0]+flux_bz_l[0])*dx1); 
  outBz[4] += (0.7071067811865475*flux_bz_l[3]-0.7071067811865475*flux_bz_r[3])*dx1; 
  outBz[5] += -(1.224744871391589*(flux_bz_r[1]+flux_bz_l[1])*dx1); 
  outBz[6] += -(1.224744871391589*(flux_bz_r[2]+flux_bz_l[2])*dx1); 
  outBz[7] += -(1.224744871391589*(flux_bz_r[3]+flux_bz_l[3])*dx1); 

  outPhi[0] += (0.7071067811865475*flux_phi_l[0]-0.7071067811865475*flux_phi_r[0])*dx1; 
  outPhi[1] += (0.7071067811865475*flux_phi_l[1]-0.7071067811865475*flux_phi_r[1])*dx1; 
  outPhi[2] += (0.7071067811865475*flux_phi_l[2]-0.7071067811865475*flux_phi_r[2])*dx1; 
  outPhi[3] += -(1.224744871391589*(flux_phi_r[0]+flux_phi_l[0])*dx1); 
  outPhi[4] += (0.7071067811865475*flux_phi_l[3]-0.7071067811865475*flux_phi_r[3])*dx1; 
  outPhi[5] += -(1.224744871391589*(flux_phi_r[1]+flux_phi_l[1])*dx1); 
  outPhi[6] += -(1.224744871391589*(flux_phi_r[2]+flux_phi_l[2])*dx1); 
  outPhi[7] += -(1.224744871391589*(flux_phi_r[3]+flux_phi_l[3])*dx1); 

  outPsi[0] += (0.7071067811865475*flux_psi_l[0]-0.7071067811865475*flux_psi_r[0])*dx1; 
  outPsi[1] += (0.7071067811865475*flux_psi_l[1]-0.7071067811865475*flux_psi_r[1])*dx1; 
  outPsi[2] += (0.7071067811865475*flux_psi_l[2]-0.7071067811865475*flux_psi_r[2])*dx1; 
  outPsi[3] += -(1.224744871391589*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outPsi[4] += (0.7071067811865475*flux_psi_l[3]-0.7071067811865475*flux_psi_r[3])*dx1; 
  outPsi[5] += -(1.224744871391589*(flux_psi_r[1]+flux_psi_l[1])*dx1); 
  outPsi[6] += -(1.224744871391589*(flux_psi_r[2]+flux_psi_l[2])*dx1); 
  outPsi[7] += -(1.224744871391589*(flux_psi_r[3]+flux_psi_l[3])*dx1); 

  return 0.;

} 
