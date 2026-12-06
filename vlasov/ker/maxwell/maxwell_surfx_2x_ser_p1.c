#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH double maxwell_surfx_2x_ser_p1(const double *w, const double *dx,
    const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:      Cell-center coordinates.
  // dx[NDIM]:     Cell spacing (computational).
  // flux_l/r:     Surface expansions of the numerical fluxes through the lower faces of the cell
  //               and of the cell to the right, for each direction ([Ex, Ey, Ez, Bx, By, Bz,
  //               phi, psi], 2 modes each); this kernel reads those of direction x.
  // out:          Incremented output.

  const double dx1 = 2.0/dx[0]; 

  const double *flux_ex_l = &flux_l[0]; 
  const double *flux_ey_l = &flux_l[2]; 
  const double *flux_ez_l = &flux_l[4]; 
  const double *flux_bx_l = &flux_l[6]; 
  const double *flux_by_l = &flux_l[8]; 
  const double *flux_bz_l = &flux_l[10]; 
  const double *flux_phi_l = &flux_l[12]; 
  const double *flux_psi_l = &flux_l[14]; 

  const double *flux_ex_r = &flux_r[0]; 
  const double *flux_ey_r = &flux_r[2]; 
  const double *flux_ez_r = &flux_r[4]; 
  const double *flux_bx_r = &flux_r[6]; 
  const double *flux_by_r = &flux_r[8]; 
  const double *flux_bz_r = &flux_r[10]; 
  const double *flux_phi_r = &flux_r[12]; 
  const double *flux_psi_r = &flux_r[14]; 

  double *outEx = &out[0]; 
  double *outEy = &out[4]; 
  double *outEz = &out[8]; 
  double *outBx = &out[12]; 
  double *outBy = &out[16]; 
  double *outBz = &out[20]; 
  double *outPhi = &out[24]; 
  double *outPsi = &out[28]; 

  outEx[0] += (0.7071067811865475*flux_ex_l[0]-0.7071067811865475*flux_ex_r[0])*dx1; 
  outEx[1] += -(1.224744871391589*(flux_ex_r[0]+flux_ex_l[0])*dx1); 
  outEx[2] += (0.7071067811865475*flux_ex_l[1]-0.7071067811865475*flux_ex_r[1])*dx1; 
  outEx[3] += -(1.224744871391589*(flux_ex_r[1]+flux_ex_l[1])*dx1); 

  outEy[0] += (0.7071067811865475*flux_ey_l[0]-0.7071067811865475*flux_ey_r[0])*dx1; 
  outEy[1] += -(1.224744871391589*(flux_ey_r[0]+flux_ey_l[0])*dx1); 
  outEy[2] += (0.7071067811865475*flux_ey_l[1]-0.7071067811865475*flux_ey_r[1])*dx1; 
  outEy[3] += -(1.224744871391589*(flux_ey_r[1]+flux_ey_l[1])*dx1); 

  outEz[0] += (0.7071067811865475*flux_ez_l[0]-0.7071067811865475*flux_ez_r[0])*dx1; 
  outEz[1] += -(1.224744871391589*(flux_ez_r[0]+flux_ez_l[0])*dx1); 
  outEz[2] += (0.7071067811865475*flux_ez_l[1]-0.7071067811865475*flux_ez_r[1])*dx1; 
  outEz[3] += -(1.224744871391589*(flux_ez_r[1]+flux_ez_l[1])*dx1); 

  outBx[0] += (0.7071067811865475*flux_bx_l[0]-0.7071067811865475*flux_bx_r[0])*dx1; 
  outBx[1] += -(1.224744871391589*(flux_bx_r[0]+flux_bx_l[0])*dx1); 
  outBx[2] += (0.7071067811865475*flux_bx_l[1]-0.7071067811865475*flux_bx_r[1])*dx1; 
  outBx[3] += -(1.224744871391589*(flux_bx_r[1]+flux_bx_l[1])*dx1); 

  outBy[0] += (0.7071067811865475*flux_by_l[0]-0.7071067811865475*flux_by_r[0])*dx1; 
  outBy[1] += -(1.224744871391589*(flux_by_r[0]+flux_by_l[0])*dx1); 
  outBy[2] += (0.7071067811865475*flux_by_l[1]-0.7071067811865475*flux_by_r[1])*dx1; 
  outBy[3] += -(1.224744871391589*(flux_by_r[1]+flux_by_l[1])*dx1); 

  outBz[0] += (0.7071067811865475*flux_bz_l[0]-0.7071067811865475*flux_bz_r[0])*dx1; 
  outBz[1] += -(1.224744871391589*(flux_bz_r[0]+flux_bz_l[0])*dx1); 
  outBz[2] += (0.7071067811865475*flux_bz_l[1]-0.7071067811865475*flux_bz_r[1])*dx1; 
  outBz[3] += -(1.224744871391589*(flux_bz_r[1]+flux_bz_l[1])*dx1); 

  outPhi[0] += (0.7071067811865475*flux_phi_l[0]-0.7071067811865475*flux_phi_r[0])*dx1; 
  outPhi[1] += -(1.224744871391589*(flux_phi_r[0]+flux_phi_l[0])*dx1); 
  outPhi[2] += (0.7071067811865475*flux_phi_l[1]-0.7071067811865475*flux_phi_r[1])*dx1; 
  outPhi[3] += -(1.224744871391589*(flux_phi_r[1]+flux_phi_l[1])*dx1); 

  outPsi[0] += (0.7071067811865475*flux_psi_l[0]-0.7071067811865475*flux_psi_r[0])*dx1; 
  outPsi[1] += -(1.224744871391589*(flux_psi_r[0]+flux_psi_l[0])*dx1); 
  outPsi[2] += (0.7071067811865475*flux_psi_l[1]-0.7071067811865475*flux_psi_r[1])*dx1; 
  outPsi[3] += -(1.224744871391589*(flux_psi_r[1]+flux_psi_l[1])*dx1); 

  return 0.;

} 
