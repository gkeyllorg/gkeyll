#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH void ten_moment_vol_1x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, 
  const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // dxv[NDIM]: Cell spacing (computational).
  // map:       Terms of the map of the grid at the 2 volume Gauss-Legendre nodes (node order
  //            of gkyl_dg_conf_nodal): node q takes map[q] (J e^a_i and rjac).
  // fluid:     J [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz],
  //            Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 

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
    // The physical state at the node. 
    const double rjac = map[q].rjac; 
    double qv[10]; 
    for (int m = 0; m < 10; ++m) { 
      qv[m] = rjac*qn[2*m + q]; 
    } 
    double f[10]; 
    // Direction x of the grid: J e^x_i F^i. 
    gkyl_ten_moment_frame_dir_flux(map[q].jac_dual[0], qv, f); 
    for (int m = 0; m < 10; ++m) { 
      fluxx[2*m + q] = f[m]; 
    } 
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
