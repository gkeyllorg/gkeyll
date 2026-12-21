#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH void ten_moment_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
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
  const double dx11 = 2.0/(dxv[1]*jacob_pos[2]); 

  double qn[40]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[20], &qn[20]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[24], &qn[24]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[28], &qn[28]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[32], &qn[32]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[36], &qn[36]); 

  double fluxx[40]; 
  double fluxy[40]; 
  for (int q = 0; q < 4; ++q) { 
    // Direction x along the normal: axes in the order (x, y, z). 
    const double qx[10] = {qn[q], qn[4 + q], qn[8 + q], qn[12 + q], qn[16 + q], qn[20 + q], qn[24 + q], qn[28 + q], qn[32 + q], qn[36 + q]}; 
    double fx[10]; 
    gkyl_ten_moment_frame_flux(qx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[4 + q] = fx[1]; 
    fluxx[8 + q] = fx[2]; 
    fluxx[12 + q] = fx[3]; 
    fluxx[16 + q] = fx[4]; 
    fluxx[20 + q] = fx[5]; 
    fluxx[24 + q] = fx[6]; 
    fluxx[28 + q] = fx[7]; 
    fluxx[32 + q] = fx[8]; 
    fluxx[36 + q] = fx[9]; 
    // Direction y along the normal: axes in the order (y, z, x). 
    const double qy[10] = {qn[q], qn[8 + q], qn[12 + q], qn[4 + q], qn[28 + q], qn[32 + q], qn[20 + q], qn[36 + q], qn[24 + q], qn[16 + q]}; 
    double fy[10]; 
    gkyl_ten_moment_frame_flux(qy, fy); 
    fluxy[q] = fy[0]; 
    fluxy[8 + q] = fy[1]; 
    fluxy[12 + q] = fy[2]; 
    fluxy[4 + q] = fy[3]; 
    fluxy[28 + q] = fy[4]; 
    fluxy[32 + q] = fy[5]; 
    fluxy[20 + q] = fy[6]; 
    fluxy[36 + q] = fy[7]; 
    fluxy[24 + q] = fy[8]; 
    fluxy[16 + q] = fy[9]; 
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

  double *outPxx = &out[16]; 
  outPxx[1] += 0.8660254037844386*fluxx[19]*dx10+0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10+0.8660254037844386*fluxx[16]*dx10; 
  outPxx[2] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11+0.8660254037844386*fluxy[17]*dx11+0.8660254037844386*fluxy[16]*dx11; 
  outPxx[3] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11-0.8660254037844386*fluxy[17]*dx11-0.8660254037844386*fluxy[16]*dx11+0.8660254037844386*fluxx[19]*dx10-0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10-0.8660254037844386*fluxx[16]*dx10; 

  double *outPxy = &out[20]; 
  outPxy[1] += 0.8660254037844386*fluxx[23]*dx10+0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10+0.8660254037844386*fluxx[20]*dx10; 
  outPxy[2] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11+0.8660254037844386*fluxy[21]*dx11+0.8660254037844386*fluxy[20]*dx11; 
  outPxy[3] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11-0.8660254037844386*fluxy[21]*dx11-0.8660254037844386*fluxy[20]*dx11+0.8660254037844386*fluxx[23]*dx10-0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10-0.8660254037844386*fluxx[20]*dx10; 

  double *outPxz = &out[24]; 
  outPxz[1] += 0.8660254037844386*fluxx[27]*dx10+0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10+0.8660254037844386*fluxx[24]*dx10; 
  outPxz[2] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11+0.8660254037844386*fluxy[25]*dx11+0.8660254037844386*fluxy[24]*dx11; 
  outPxz[3] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11-0.8660254037844386*fluxy[25]*dx11-0.8660254037844386*fluxy[24]*dx11+0.8660254037844386*fluxx[27]*dx10-0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10-0.8660254037844386*fluxx[24]*dx10; 

  double *outPyy = &out[28]; 
  outPyy[1] += 0.8660254037844386*fluxx[31]*dx10+0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10+0.8660254037844386*fluxx[28]*dx10; 
  outPyy[2] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11+0.8660254037844386*fluxy[29]*dx11+0.8660254037844386*fluxy[28]*dx11; 
  outPyy[3] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11-0.8660254037844386*fluxy[29]*dx11-0.8660254037844386*fluxy[28]*dx11+0.8660254037844386*fluxx[31]*dx10-0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10-0.8660254037844386*fluxx[28]*dx10; 

  double *outPyz = &out[32]; 
  outPyz[1] += 0.8660254037844386*fluxx[35]*dx10+0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10+0.8660254037844386*fluxx[32]*dx10; 
  outPyz[2] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11+0.8660254037844386*fluxy[33]*dx11+0.8660254037844386*fluxy[32]*dx11; 
  outPyz[3] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11-0.8660254037844386*fluxy[33]*dx11-0.8660254037844386*fluxy[32]*dx11+0.8660254037844386*fluxx[35]*dx10-0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10-0.8660254037844386*fluxx[32]*dx10; 

  double *outPzz = &out[36]; 
  outPzz[1] += 0.8660254037844386*fluxx[39]*dx10+0.8660254037844386*fluxx[38]*dx10+0.8660254037844386*fluxx[37]*dx10+0.8660254037844386*fluxx[36]*dx10; 
  outPzz[2] += 0.8660254037844386*fluxy[39]*dx11+0.8660254037844386*fluxy[38]*dx11+0.8660254037844386*fluxy[37]*dx11+0.8660254037844386*fluxy[36]*dx11; 
  outPzz[3] += 0.8660254037844386*fluxy[39]*dx11+0.8660254037844386*fluxy[38]*dx11-0.8660254037844386*fluxy[37]*dx11-0.8660254037844386*fluxy[36]*dx11+0.8660254037844386*fluxx[39]*dx10-0.8660254037844386*fluxx[38]*dx10+0.8660254037844386*fluxx[37]*dx10-0.8660254037844386*fluxx[36]*dx10; 

} 
