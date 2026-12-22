#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH void sr_euler_vol_1x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, 
  const double *prim, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // dxv[NDIM]: Cell spacing (computational).
  // map:       Terms of the map of the grid at the 2 volume Gauss-Legendre nodes (node order
  //            of gkyl_dg_conf_nodal): node q takes map[q] (J e^a_i and rjac).
  // prim:      Primitive variables of the physical state at the same nodes, in blocks
  //            [v_x, v_y, v_z, p, cs^2].
  // fluid:     J [D, S_x, S_y, S_z, tau], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 

  double qn[10]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 
  const double *vel[3] = {&prim[0], &prim[2], &prim[4]}; 
  const double *p = &prim[6]; 

  double fluxx[10]; 
  for (int q = 0; q < 2; ++q) { 
    const double rjac = map[q].rjac; 
    const double vx = vel[0][q], vy = vel[1][q], vz = vel[2][q]; 
    // Direction x of the grid: J e^x_i F^i. 
    const double *jex = map[q].jac_dual[0]; 
    const double jvx = jex[0]*vx + jex[1]*vy + jex[2]*vz; 
    const double wx = rjac*jvx; 
    fluxx[q] = qn[q]*wx; 
    fluxx[2 + q] = qn[2 + q]*wx + p[q]*jex[0]; 
    fluxx[4 + q] = qn[4 + q]*wx + p[q]*jex[1]; 
    fluxx[6 + q] = qn[6 + q]*wx + p[q]*jex[2]; 
    fluxx[8 + q] = (rjac*qn[8 + q] + p[q])*jvx; 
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

} 
