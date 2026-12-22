#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void sr_mhd_vol_1x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dxv, 
  const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // par:       Divergence scheme and speed c_h of the GLM correction.
  // dxv[NDIM]: Cell spacing (computational).
  // map:       Terms of the map of the grid at the 2 volume Gauss-Legendre nodes (node order
  //            of gkyl_dg_conf_nodal): node q takes map[q] (J e^a_i and rjac).
  // prim:      Primitive variables of the physical state at the same nodes, in blocks
  //            [v_x, v_y, v_z, p, 1/W^2].
  // fluid:     J [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 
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

  double fluxx[18]; 
  for (int q = 0; q < 2; ++q) { 
    // The physical state at the node. 
    const double rjac = map[q].rjac; 
    double qv[9]; 
    for (int m = 0; m < 9; ++m) { 
      qv[m] = rjac*qn[2*m + q]; 
    } 
    const double pv[5] = {prim[q], prim[2 + q], prim[4 + q], prim[6 + q], prim[8 + q]}; 
    double f[9]; 
    // Direction x of the grid: J e^x_i F^i. 
    gkyl_sr_mhd_frame_dir_flux(ch, map[q].jac_dual[0], qv, pv, f); 
    for (int m = 0; m < 9; ++m) { 
      fluxx[2*m + q] = f[m]; 
    } 
  } 

  double *outD = &out[0]; 
  outD[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outSx = &out[2]; 
  outSx[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outSy = &out[4]; 
  outSy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outSz = &out[6]; 
  outSz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  double *outtau = &out[8]; 
  outtau[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10; 

  double *outBx = &out[10]; 
  outBx[1] += 1.224744871391589*fluxx[11]*dx10+1.224744871391589*fluxx[10]*dx10; 

  double *outBy = &out[12]; 
  outBy[1] += 1.224744871391589*fluxx[13]*dx10+1.224744871391589*fluxx[12]*dx10; 

  double *outBz = &out[14]; 
  outBz[1] += 1.224744871391589*fluxx[15]*dx10+1.224744871391589*fluxx[14]*dx10; 

  double *outpsi = &out[16]; 
  outpsi[1] += 1.224744871391589*fluxx[17]*dx10+1.224744871391589*fluxx[16]*dx10; 

} 
