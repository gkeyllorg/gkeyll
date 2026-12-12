#include <gkyl_canonical_fluid_kernels.h>
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double canonical_pb_flux_surfx_2x_ser_p1(const double *dx, const double *alpha_surf, const double *sgn_alpha_surf, 
  const int *const_sgn_alpha, const double *fl, const double *fc, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: cell length.
  // alpha_surf: Surface expansion of phase space flux on the interface (the lower faces of the cell c).
  // sgn_alpha_surf: sign(alpha_surf) at quadrature points.
  // const_sgn_alpha: Boolean array true if sign(alpha_surf) is only one sign, either +1 or -1.
  // fl,fc: input state vector in the cell left of the interface and in the cell that owns it.
  // flux: output surface expansion of the upwind flux (2 modes).
  // Returns the CFL rate of the interface.

  double rdx2 = 2.0/dx[0];

  const double *alphaL = &alpha_surf[0];
  const double *sgn_alpha_surfL = &sgn_alpha_surf[0];
  const int *const_sgn_alphaL = &const_sgn_alpha[0];

  for (int i = 0; i < 2; ++i) flux[i] = 0.0; 

  double fUpL[2] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  fUpL[0] = 1.224744871391589*fl[1]+0.7071067811865475*fl[0]; 
  fUpL[1] = 1.224744871391589*fl[3]+0.7071067811865475*fl[2]; 
    } else { 
  fUpL[0] = 0.7071067811865475*fc[0]-1.224744871391589*fc[1]; 
  fUpL[1] = 0.7071067811865475*fc[2]-1.224744871391589*fc[3]; 
    } 
  } else { 
  double f_lr[2] = {0.};
  double f_cl[2] = {0.};
  double sgn_alphaUpL[2] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p1_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.224744871391589*fl[1]+0.7071067811865475*fl[0]; 
  f_lr[1] = 1.224744871391589*fl[3]+0.7071067811865475*fl[2]; 

  f_cl[0] = 0.7071067811865475*fc[0]-1.224744871391589*fc[1]; 
  f_cl[1] = 0.7071067811865475*fc[2]-1.224744871391589*fc[3]; 

  fUpL[0] = (0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  fUpL[1] = (0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[1]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 

  } 
  double *GhatL = &flux[0];
  GhatL[0] = 0.7071067811865475*alphaL[0]*fUpL[0]; 
  GhatL[1] = 0.7071067811865475*alphaL[0]*fUpL[1]; 

  return 1.0606601717798212*rdx2*fabs(alphaL[0]); 
} 
