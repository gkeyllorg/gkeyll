#include <gkyl_canonical_fluid_kernels.h>
#include <gkyl_basis_ser_2x_p1_upwind_quad_to_modal.h> 
GKYL_CU_DH double canonical_pb_two_fluid_flux_surfx_2x_ser_p1(const double *dx, const double *alpha_surf, const double *sgn_alpha_surf, 
  const int *const_sgn_alpha, const double *fl, const double *fc, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: cell length.
  // alpha_surf: Surface expansion of phase space flux on the interface (the lower faces of the cell c).
  // sgn_alpha_surf: sign(alpha_surf) at quadrature points.
  // const_sgn_alpha: Boolean array true if sign(alpha_surf) is only one sign, either +1 or -1.
  // fl,fc: input state vector in the cell left of the interface and in the cell that owns it.
  // flux: output surface expansion of the upwind flux (2 modes per fluid).
  // Returns the CFL rate of the interface.

  double rdx2 = 2.0/dx[0];

  const double *alphaL = &alpha_surf[0];
  const double *sgn_alpha_surfL = &sgn_alpha_surf[0];
  const int *const_sgn_alphaL = &const_sgn_alpha[0];

  for (int i = 0; i < 4; ++i) flux[i] = 0.0; 

  const double *f1l = &fl[0]; 
  const double *f1c = &fc[0]; 
  double f1UpL[2] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  f1UpL[0] = 1.224744871391589*f1l[1]+0.7071067811865475*f1l[0]; 
  f1UpL[1] = 1.224744871391589*f1l[3]+0.7071067811865475*f1l[2]; 
    } else { 
  f1UpL[0] = 0.7071067811865475*f1c[0]-1.224744871391589*f1c[1]; 
  f1UpL[1] = 0.7071067811865475*f1c[2]-1.224744871391589*f1c[3]; 
    } 
  } else { 
  double f_lr[2] = {0.};
  double f_cl[2] = {0.};
  double sgn_alphaUpL[2] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p1_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.224744871391589*f1l[1]+0.7071067811865475*f1l[0]; 
  f_lr[1] = 1.224744871391589*f1l[3]+0.7071067811865475*f1l[2]; 

  f_cl[0] = 0.7071067811865475*f1c[0]-1.224744871391589*f1c[1]; 
  f_cl[1] = 0.7071067811865475*f1c[2]-1.224744871391589*f1c[3]; 

  f1UpL[0] = (0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  f1UpL[1] = (0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[1]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 

  } 
  double *Ghat1L = &flux[0];
  Ghat1L[0] = 0.7071067811865475*alphaL[0]*f1UpL[0]; 
  Ghat1L[1] = 0.7071067811865475*alphaL[0]*f1UpL[1]; 

  const double *f2l = &fl[4]; 
  const double *f2c = &fc[4]; 
  double f2UpL[2] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  f2UpL[0] = 1.224744871391589*f2l[1]+0.7071067811865475*f2l[0]; 
  f2UpL[1] = 1.224744871391589*f2l[3]+0.7071067811865475*f2l[2]; 
    } else { 
  f2UpL[0] = 0.7071067811865475*f2c[0]-1.224744871391589*f2c[1]; 
  f2UpL[1] = 0.7071067811865475*f2c[2]-1.224744871391589*f2c[3]; 
    } 
  } else { 
  double f_lr[2] = {0.};
  double f_cl[2] = {0.};
  double sgn_alphaUpL[2] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p1_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.224744871391589*f2l[1]+0.7071067811865475*f2l[0]; 
  f_lr[1] = 1.224744871391589*f2l[3]+0.7071067811865475*f2l[2]; 

  f_cl[0] = 0.7071067811865475*f2c[0]-1.224744871391589*f2c[1]; 
  f_cl[1] = 0.7071067811865475*f2c[2]-1.224744871391589*f2c[3]; 

  f2UpL[0] = (0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  f2UpL[1] = (0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[1]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 

  } 
  double *Ghat2L = &flux[2];
  Ghat2L[0] = 0.7071067811865475*alphaL[0]*f2UpL[0]; 
  Ghat2L[1] = 0.7071067811865475*alphaL[0]*f2UpL[1]; 

  return 1.0606601717798212*rdx2*fabs(alphaL[0]); 
} 
