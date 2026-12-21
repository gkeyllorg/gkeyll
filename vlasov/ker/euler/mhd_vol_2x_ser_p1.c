#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void mhd_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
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
  const double dx11 = 2.0/(dxv[1]*jacob_pos[2]); 
  const double ch = par->divb == GKYL_MHD_DIVB_GLM ? par->ch : 0.0; 

  double qn[36]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[20], &qn[20]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[24], &qn[24]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[28], &qn[28]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[32], &qn[32]); 
  // The field and psi in the units of the frame header (over sqrt(mu_0)). 
  for (int i = 20; i < 36; ++i) qn[i] *= par->rsqrt_mu0; 

  double fluxx[36]; 
  double fluxy[36]; 
  for (int q = 0; q < 4; ++q) { 
    // Direction x along the normal: vector components in the order (x, y, z). 
    const double qx[9] = {qn[q], qn[4 + q], qn[8 + q], qn[12 + q], qn[16 + q], qn[20 + q], qn[24 + q], qn[28 + q], qn[32 + q]}; 
    double fx[9]; 
    gkyl_mhd_frame_flux(par->gas_gamma, ch, qx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[4 + q] = fx[1]; 
    fluxx[8 + q] = fx[2]; 
    fluxx[12 + q] = fx[3]; 
    fluxx[16 + q] = fx[4]; 
    fluxx[20 + q] = par->sqrt_mu0*fx[5]; 
    fluxx[24 + q] = par->sqrt_mu0*fx[6]; 
    fluxx[28 + q] = par->sqrt_mu0*fx[7]; 
    fluxx[32 + q] = par->sqrt_mu0*fx[8]; 
    // Direction y along the normal: vector components in the order (y, z, x). 
    const double qy[9] = {qn[q], qn[8 + q], qn[12 + q], qn[4 + q], qn[16 + q], qn[24 + q], qn[28 + q], qn[20 + q], qn[32 + q]}; 
    double fy[9]; 
    gkyl_mhd_frame_flux(par->gas_gamma, ch, qy, fy); 
    fluxy[q] = fy[0]; 
    fluxy[8 + q] = fy[1]; 
    fluxy[12 + q] = fy[2]; 
    fluxy[4 + q] = fy[3]; 
    fluxy[16 + q] = fy[4]; 
    fluxy[24 + q] = par->sqrt_mu0*fy[5]; 
    fluxy[28 + q] = par->sqrt_mu0*fy[6]; 
    fluxy[20 + q] = par->sqrt_mu0*fy[7]; 
    fluxy[32 + q] = par->sqrt_mu0*fy[8]; 
  } 

  double *outrho = &out[0]; 
  outrho[1] += 0.8660254037844386*fluxx[3]*dx10+0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10+0.8660254037844386*fluxx[0]*dx10; 
  outrho[2] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11+0.8660254037844386*fluxy[1]*dx11+0.8660254037844386*fluxy[0]*dx11; 
  outrho[3] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11-0.8660254037844386*fluxy[1]*dx11-0.8660254037844386*fluxy[0]*dx11+0.8660254037844386*fluxx[3]*dx10-0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10-0.8660254037844386*fluxx[0]*dx10; 

  double *outrhoux = &out[4]; 
  outrhoux[1] += 0.8660254037844386*fluxx[7]*dx10+0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10+0.8660254037844386*fluxx[4]*dx10; 
  outrhoux[2] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11+0.8660254037844386*fluxy[5]*dx11+0.8660254037844386*fluxy[4]*dx11; 
  outrhoux[3] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11-0.8660254037844386*fluxy[5]*dx11-0.8660254037844386*fluxy[4]*dx11+0.8660254037844386*fluxx[7]*dx10-0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10-0.8660254037844386*fluxx[4]*dx10; 

  double *outrhouy = &out[8]; 
  outrhouy[1] += 0.8660254037844386*fluxx[11]*dx10+0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10+0.8660254037844386*fluxx[8]*dx10; 
  outrhouy[2] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11+0.8660254037844386*fluxy[9]*dx11+0.8660254037844386*fluxy[8]*dx11; 
  outrhouy[3] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11-0.8660254037844386*fluxy[9]*dx11-0.8660254037844386*fluxy[8]*dx11+0.8660254037844386*fluxx[11]*dx10-0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10-0.8660254037844386*fluxx[8]*dx10; 

  double *outrhouz = &out[12]; 
  outrhouz[1] += 0.8660254037844386*fluxx[15]*dx10+0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10+0.8660254037844386*fluxx[12]*dx10; 
  outrhouz[2] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11+0.8660254037844386*fluxy[13]*dx11+0.8660254037844386*fluxy[12]*dx11; 
  outrhouz[3] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11-0.8660254037844386*fluxy[13]*dx11-0.8660254037844386*fluxy[12]*dx11+0.8660254037844386*fluxx[15]*dx10-0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10-0.8660254037844386*fluxx[12]*dx10; 

  double *outE = &out[16]; 
  outE[1] += 0.8660254037844386*fluxx[19]*dx10+0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10+0.8660254037844386*fluxx[16]*dx10; 
  outE[2] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11+0.8660254037844386*fluxy[17]*dx11+0.8660254037844386*fluxy[16]*dx11; 
  outE[3] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11-0.8660254037844386*fluxy[17]*dx11-0.8660254037844386*fluxy[16]*dx11+0.8660254037844386*fluxx[19]*dx10-0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10-0.8660254037844386*fluxx[16]*dx10; 

  double *outBx = &out[20]; 
  outBx[1] += 0.8660254037844386*fluxx[23]*dx10+0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10+0.8660254037844386*fluxx[20]*dx10; 
  outBx[2] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11+0.8660254037844386*fluxy[21]*dx11+0.8660254037844386*fluxy[20]*dx11; 
  outBx[3] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11-0.8660254037844386*fluxy[21]*dx11-0.8660254037844386*fluxy[20]*dx11+0.8660254037844386*fluxx[23]*dx10-0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10-0.8660254037844386*fluxx[20]*dx10; 

  double *outBy = &out[24]; 
  outBy[1] += 0.8660254037844386*fluxx[27]*dx10+0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10+0.8660254037844386*fluxx[24]*dx10; 
  outBy[2] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11+0.8660254037844386*fluxy[25]*dx11+0.8660254037844386*fluxy[24]*dx11; 
  outBy[3] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11-0.8660254037844386*fluxy[25]*dx11-0.8660254037844386*fluxy[24]*dx11+0.8660254037844386*fluxx[27]*dx10-0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10-0.8660254037844386*fluxx[24]*dx10; 

  double *outBz = &out[28]; 
  outBz[1] += 0.8660254037844386*fluxx[31]*dx10+0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10+0.8660254037844386*fluxx[28]*dx10; 
  outBz[2] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11+0.8660254037844386*fluxy[29]*dx11+0.8660254037844386*fluxy[28]*dx11; 
  outBz[3] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11-0.8660254037844386*fluxy[29]*dx11-0.8660254037844386*fluxy[28]*dx11+0.8660254037844386*fluxx[31]*dx10-0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10-0.8660254037844386*fluxx[28]*dx10; 

  double *outpsi = &out[32]; 
  outpsi[1] += 0.8660254037844386*fluxx[35]*dx10+0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10+0.8660254037844386*fluxx[32]*dx10; 
  outpsi[2] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11+0.8660254037844386*fluxy[33]*dx11+0.8660254037844386*fluxy[32]*dx11; 
  outpsi[3] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11-0.8660254037844386*fluxy[33]*dx11-0.8660254037844386*fluxy[32]*dx11+0.8660254037844386*fluxx[35]*dx10-0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10-0.8660254037844386*fluxx[32]*dx10; 

} 
