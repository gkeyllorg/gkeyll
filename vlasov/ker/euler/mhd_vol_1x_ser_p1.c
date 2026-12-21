#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void mhd_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // par:       Equation of state, divergence scheme and speed c_h of the GLM correction.
  // fluid:     [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
  const double ch = par->divb == GKYL_MHD_DIVB_GLM ? par->ch : 0.0; 

  double qn[18]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[10], &qn[10]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[14], &qn[14]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[16], &qn[16]); 
  // The field and psi in the units of the frame header (over sqrt(mu_0)). 
  for (int i = 10; i < 18; ++i) qn[i] *= par->rsqrt_mu0; 

  double fluxx[18]; 
  for (int q = 0; q < 2; ++q) { 
    // Direction x along the normal: vector components in the order (x, y, z). 
    const double qx[9] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q], qn[8 + q], qn[10 + q], qn[12 + q], qn[14 + q], qn[16 + q]}; 
    double fx[9]; 
    gkyl_mhd_frame_flux(par->gas_gamma, ch, qx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[2 + q] = fx[1]; 
    fluxx[4 + q] = fx[2]; 
    fluxx[6 + q] = fx[3]; 
    fluxx[8 + q] = fx[4]; 
    fluxx[10 + q] = par->sqrt_mu0*fx[5]; 
    fluxx[12 + q] = par->sqrt_mu0*fx[6]; 
    fluxx[14 + q] = par->sqrt_mu0*fx[7]; 
    fluxx[16 + q] = par->sqrt_mu0*fx[8]; 
  } 

  double *outrho = &out[0]; 
  outrho[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outrhoux = &out[2]; 
  outrhoux[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outrhouy = &out[4]; 
  outrhouy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outrhouz = &out[6]; 
  outrhouz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  double *outE = &out[8]; 
  outE[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10; 

  double *outBx = &out[10]; 
  outBx[1] += 1.224744871391589*fluxx[11]*dx10+1.224744871391589*fluxx[10]*dx10; 

  double *outBy = &out[12]; 
  outBy[1] += 1.224744871391589*fluxx[13]*dx10+1.224744871391589*fluxx[12]*dx10; 

  double *outBz = &out[14]; 
  outBz[1] += 1.224744871391589*fluxx[15]*dx10+1.224744871391589*fluxx[14]*dx10; 

  double *outpsi = &out[16]; 
  outpsi[1] += 1.224744871391589*fluxx[17]*dx10+1.224744871391589*fluxx[16]*dx10; 

} 
