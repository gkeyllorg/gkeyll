#include <gkyl_canonical_fluid_kernels.h>
#include <gkyl_basis_ser_2x_p2_upwind_quad_to_modal.h> 
GKYL_CU_DH double canonical_pb_flux_surfy_2x_ser_p2(const double *dx, const double *alpha_surf, const double *sgn_alpha_surf, 
  const int *const_sgn_alpha, const double *fl, const double *fc, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: cell length.
  // alpha_surf: Surface expansion of phase space flux on the interface (the lower faces of the cell c).
  // sgn_alpha_surf: sign(alpha_surf) at quadrature points.
  // const_sgn_alpha: Boolean array true if sign(alpha_surf) is only one sign, either +1 or -1.
  // fl,fc: input state vector in the cell left of the interface and in the cell that owns it.
  // flux: output surface expansion of the upwind flux (3 modes).
  // Returns the CFL rate of the interface.

  double rdy2 = 2.0/dx[1];

  const double *alphaL = &alpha_surf[3];
  const double *sgn_alpha_surfL = &sgn_alpha_surf[3];
  const int *const_sgn_alphaL = &const_sgn_alpha[1];

  for (int i = 0; i < 3; ++i) flux[i] = 0.0; 

  double fUpL[3] = {0.};
  if (const_sgn_alphaL[0] == 1) {  
    if (sgn_alpha_surfL[0] == 1.0) {  
  fUpL[0] = 1.5811388300841895*fl[5]+1.224744871391589*fl[2]+0.7071067811865475*fl[0]; 
  fUpL[1] = 1.5811388300841898*fl[7]+1.224744871391589*fl[3]+0.7071067811865475*fl[1]; 
  fUpL[2] = 1.224744871391589*fl[6]+0.7071067811865475*fl[4]; 
    } else { 
  fUpL[0] = 1.5811388300841895*fc[5]-1.224744871391589*fc[2]+0.7071067811865475*fc[0]; 
  fUpL[1] = 1.5811388300841898*fc[7]-1.224744871391589*fc[3]+0.7071067811865475*fc[1]; 
  fUpL[2] = 0.7071067811865475*fc[4]-1.224744871391589*fc[6]; 
    } 
  } else { 
  double f_lr[3] = {0.};
  double f_cl[3] = {0.};
  double sgn_alphaUpL[3] = {0.};
  // Project tensor nodal quadrature basis back onto modal basis. 
  ser_2x_p2_upwind_quad_to_modal(sgn_alpha_surfL, sgn_alphaUpL); 

  f_lr[0] = 1.5811388300841895*fl[5]+1.224744871391589*fl[2]+0.7071067811865475*fl[0]; 
  f_lr[1] = 1.5811388300841898*fl[7]+1.224744871391589*fl[3]+0.7071067811865475*fl[1]; 
  f_lr[2] = 1.224744871391589*fl[6]+0.7071067811865475*fl[4]; 

  f_cl[0] = 1.5811388300841895*fc[5]-1.224744871391589*fc[2]+0.7071067811865475*fc[0]; 
  f_cl[1] = 1.5811388300841898*fc[7]-1.224744871391589*fc[3]+0.7071067811865475*fc[1]; 
  f_cl[2] = 0.7071067811865475*fc[4]-1.224744871391589*fc[6]; 

  fUpL[0] = (0.3535533905932737*f_lr[2]-0.3535533905932737*f_cl[2])*sgn_alphaUpL[2]+(0.3535533905932737*f_lr[1]-0.3535533905932737*f_cl[1])*sgn_alphaUpL[1]+(0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[0]+0.5*(f_lr[0]+f_cl[0]); 
  fUpL[1] = (0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[2]+sgn_alphaUpL[1]*(0.3162277660168379*f_lr[2]-0.3162277660168379*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[1]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[1]; 
  fUpL[2] = (0.22587697572631277*f_lr[2]-0.22587697572631277*f_cl[2]+0.3535533905932737*f_lr[0]-0.3535533905932737*f_cl[0])*sgn_alphaUpL[2]+(0.3535533905932737*sgn_alphaUpL[0]+0.5)*f_lr[2]+(0.5-0.3535533905932737*sgn_alphaUpL[0])*f_cl[2]+(0.3162277660168379*f_lr[1]-0.3162277660168379*f_cl[1])*sgn_alphaUpL[1]; 

  } 
  double *GhatL = &flux[0];
  GhatL[0] = 0.7071067811865475*(alphaL[1]*fUpL[1]+alphaL[0]*fUpL[0]); 
  GhatL[1] = 0.6324555320336759*alphaL[1]*fUpL[2]+0.7071067811865475*(alphaL[0]*fUpL[1]+fUpL[0]*alphaL[1]); 
  GhatL[2] = 0.7071067811865475*alphaL[0]*fUpL[2]+0.6324555320336759*alphaL[1]*fUpL[1]; 

  return 1.7677669529663687*rdy2*fabs(alphaL[0]); 
} 
