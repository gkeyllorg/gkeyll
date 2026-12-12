#include <gkyl_canonical_fluid_kernels.h>
#include <gkyl_basis_ser_2x_p2_upwind_quad_to_modal.h> 
GKYL_CU_DH double canonical_pb_two_fluid_flux_surfx_2x_ser_p2(const double *dx, const double *alpha_surf, const double *sgn_alpha_surf, 
  const int *const_sgn_alpha, const double *fl, const double *fc, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: cell length.
  // alpha_surf: Surface expansion of phase space flux on the interface (the lower faces of the cell c).
  // sgn_alpha_surf: sign(alpha_surf) at quadrature points.
  // const_sgn_alpha: Boolean array true if sign(alpha_surf) is only one sign, either +1 or -1.
  // fl,fc: input state vector in the cell left of the interface and in the cell that owns it.
  // flux: output surface expansion of the upwind flux (3 modes per fluid).
  // Returns the CFL rate of the interface.

  double rdx2 = 2.0/dx[0];

  const double *alphaL = &alpha_surf[0];
  const double *sgn_alpha_surfL = &sgn_alpha_surf[0];
  const int *const_sgn_alphaL = &const_sgn_alpha[0];

  for (int i = 0; i < 6; ++i) flux[i] = 0.0; 

  const double *f1l = &fl[0]; 
  const double *f1c = &fc[0]; 
  double f1UpL[3] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  f1UpL[0] = 1.5811388300841895*f1l[4]+1.224744871391589*f1l[1]+0.7071067811865475*f1l[0]; 
  f1UpL[1] = 1.5811388300841898*f1l[6]+1.224744871391589*f1l[3]+0.7071067811865475*f1l[2]; 
  f1UpL[2] = 1.224744871391589*f1l[7]+0.7071067811865475*f1l[5]; 
    } else { 
  f1UpL[0] = 1.5811388300841895*f1c[4]-1.224744871391589*f1c[1]+0.7071067811865475*f1c[0]; 
  f1UpL[1] = 1.5811388300841898*f1c[6]-1.224744871391589*f1c[3]+0.7071067811865475*f1c[2]; 
  f1UpL[2] = 0.7071067811865475*f1c[5]-1.224744871391589*f1c[7]; 
    } 
  } else { 
  double f_lr[3] = {0.};
  double f_cl[3] = {0.};
  double sgn_alphaUpL[3] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p2_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.5811388300841895*f1l[4]+1.224744871391589*f1l[1]+0.7071067811865475*f1l[0]; 
  f_lr[1] = 1.5811388300841898*f1l[6]+1.224744871391589*f1l[3]+0.7071067811865475*f1l[2]; 
  f_lr[2] = 1.224744871391589*f1l[7]+0.7071067811865475*f1l[5]; 

  f_cl[0] = 1.5811388300841895*f1c[4]-1.224744871391589*f1c[1]+0.7071067811865475*f1c[0]; 
  f_cl[1] = 1.5811388300841898*f1c[6]-1.224744871391589*f1c[3]+0.7071067811865475*f1c[2]; 
  f_cl[2] = 0.7071067811865475*f1c[5]-1.224744871391589*f1c[7]; 

  f1UpL[0] = (0.3535533905932737*f_lr[2]-0.3535533905932737*f_cl[2])*sgn_alphaUpL[2]+(0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  f1UpL[1] = (0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[2]+sgn_alphaUpL[1]*(0.3162277660168379*f_lr[2]-0.3162277660168379*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 
  f1UpL[2] = (0.22587697572631277*f_lr[2]-0.22587697572631277*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[2]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[2]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[2]+(0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[1]; 

  } 
  double *Ghat1L = &flux[0];
  Ghat1L[0] = 0.7071067811865475*(alphaL[1]*f1UpL[1]+alphaL[0]*f1UpL[0]); 
  Ghat1L[1] = 0.6324555320336759*alphaL[1]*f1UpL[2]+0.7071067811865475*(alphaL[0]*f1UpL[1]+f1UpL[0]*alphaL[1]); 
  Ghat1L[2] = 0.7071067811865475*alphaL[0]*f1UpL[2]+0.6324555320336759*alphaL[1]*f1UpL[1]; 

  const double *f2l = &fl[8]; 
  const double *f2c = &fc[8]; 
  double f2UpL[3] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  f2UpL[0] = 1.5811388300841895*f2l[4]+1.224744871391589*f2l[1]+0.7071067811865475*f2l[0]; 
  f2UpL[1] = 1.5811388300841898*f2l[6]+1.224744871391589*f2l[3]+0.7071067811865475*f2l[2]; 
  f2UpL[2] = 1.224744871391589*f2l[7]+0.7071067811865475*f2l[5]; 
    } else { 
  f2UpL[0] = 1.5811388300841895*f2c[4]-1.224744871391589*f2c[1]+0.7071067811865475*f2c[0]; 
  f2UpL[1] = 1.5811388300841898*f2c[6]-1.224744871391589*f2c[3]+0.7071067811865475*f2c[2]; 
  f2UpL[2] = 0.7071067811865475*f2c[5]-1.224744871391589*f2c[7]; 
    } 
  } else { 
  double f_lr[3] = {0.};
  double f_cl[3] = {0.};
  double sgn_alphaUpL[3] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p2_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.5811388300841895*f2l[4]+1.224744871391589*f2l[1]+0.7071067811865475*f2l[0]; 
  f_lr[1] = 1.5811388300841898*f2l[6]+1.224744871391589*f2l[3]+0.7071067811865475*f2l[2]; 
  f_lr[2] = 1.224744871391589*f2l[7]+0.7071067811865475*f2l[5]; 

  f_cl[0] = 1.5811388300841895*f2c[4]-1.224744871391589*f2c[1]+0.7071067811865475*f2c[0]; 
  f_cl[1] = 1.5811388300841898*f2c[6]-1.224744871391589*f2c[3]+0.7071067811865475*f2c[2]; 
  f_cl[2] = 0.7071067811865475*f2c[5]-1.224744871391589*f2c[7]; 

  f2UpL[0] = (0.3535533905932737*f_lr[2]-0.3535533905932737*f_cl[2])*sgn_alphaUpL[2]+(0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  f2UpL[1] = (0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[2]+sgn_alphaUpL[1]*(0.3162277660168379*f_lr[2]-0.3162277660168379*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 
  f2UpL[2] = (0.22587697572631277*f_lr[2]-0.22587697572631277*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[2]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[2]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[2]+(0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[1]; 

  } 
  double *Ghat2L = &flux[3];
  Ghat2L[0] = 0.7071067811865475*(alphaL[1]*f2UpL[1]+alphaL[0]*f2UpL[0]); 
  Ghat2L[1] = 0.6324555320336759*alphaL[1]*f2UpL[2]+0.7071067811865475*(alphaL[0]*f2UpL[1]+f2UpL[0]*alphaL[1]); 
  Ghat2L[2] = 0.7071067811865475*alphaL[0]*f2UpL[2]+0.6324555320336759*alphaL[1]*f2UpL[1]; 

  return 1.7677669529663687*rdx2*fabs(alphaL[0]); 
} 
