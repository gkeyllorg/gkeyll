#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH void ten_moment_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const gkyl_ten_moment_inp *par, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // par:       Riemann solver (not used by the volume term).
  // fluid:     [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz],
  //            Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 

  double qn[20]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[10], &qn[10]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[14], &qn[14]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[16], &qn[16]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[18], &qn[18]); 

  double fluxx[20]; 
  for (int q = 0; q < 2; ++q) { 
    // Direction x along the normal: axes in the order (x, y, z). 
    const double qx[10] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q], qn[8 + q], qn[10 + q], qn[12 + q], qn[14 + q], qn[16 + q], qn[18 + q]}; 
    double fx[10]; 
    gkyl_ten_moment_frame_flux(qx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[2 + q] = fx[1]; 
    fluxx[4 + q] = fx[2]; 
    fluxx[6 + q] = fx[3]; 
    fluxx[8 + q] = fx[4]; 
    fluxx[10 + q] = fx[5]; 
    fluxx[12 + q] = fx[6]; 
    fluxx[14 + q] = fx[7]; 
    fluxx[16 + q] = fx[8]; 
    fluxx[18 + q] = fx[9]; 
  } 

  double *outrho = &out[0]; 
  outrho[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outrhoux = &out[2]; 
  outrhoux[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outrhouy = &out[4]; 
  outrhouy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outrhouz = &out[6]; 
  outrhouz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  double *outPxx = &out[8]; 
  outPxx[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10; 

  double *outPxy = &out[10]; 
  outPxy[1] += 1.224744871391589*fluxx[11]*dx10+1.224744871391589*fluxx[10]*dx10; 

  double *outPxz = &out[12]; 
  outPxz[1] += 1.224744871391589*fluxx[13]*dx10+1.224744871391589*fluxx[12]*dx10; 

  double *outPyy = &out[14]; 
  outPyy[1] += 1.224744871391589*fluxx[15]*dx10+1.224744871391589*fluxx[14]*dx10; 

  double *outPyz = &out[16]; 
  outPyz[1] += 1.224744871391589*fluxx[17]*dx10+1.224744871391589*fluxx[16]*dx10; 

  double *outPzz = &out[18]; 
  outPzz[1] += 1.224744871391589*fluxx[19]*dx10+1.224744871391589*fluxx[18]*dx10; 

} 
