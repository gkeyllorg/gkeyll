#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH void sr_euler_vol_2x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, 
  const double *prim, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // dxv[NDIM]: Cell spacing (computational).
  // map:       Terms of the map of the grid at the 4 volume Gauss-Legendre nodes (node order
  //            of gkyl_dg_conf_nodal): node q takes map[q] (J e^a_i and rjac).
  // prim:      Primitive variables of the physical state at the same nodes, in blocks
  //            [v_x, v_y, v_z, p, cs^2].
  // fluid:     J [D, S_x, S_y, S_z, tau], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 
  const double dx11 = 2.0/dxv[1]; 

  double qn[20]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 
  const double *vel[3] = {&prim[0], &prim[4], &prim[8]}; 
  const double *p = &prim[12]; 

  double fluxx[20]; 
  double fluxy[20]; 
  for (int q = 0; q < 4; ++q) { 
    const double rjac = map[q].rjac; 
    const double vx = vel[0][q], vy = vel[1][q], vz = vel[2][q]; 
    // Direction x of the grid: J e^x_i F^i. 
    const double *jex = map[q].jac_dual[0]; 
    const double jvx = jex[0]*vx + jex[1]*vy + jex[2]*vz; 
    const double wx = rjac*jvx; 
    fluxx[q] = qn[q]*wx; 
    fluxx[4 + q] = qn[4 + q]*wx + p[q]*jex[0]; 
    fluxx[8 + q] = qn[8 + q]*wx + p[q]*jex[1]; 
    fluxx[12 + q] = qn[12 + q]*wx + p[q]*jex[2]; 
    fluxx[16 + q] = (rjac*qn[16 + q] + p[q])*jvx; 
    // Direction y of the grid: J e^y_i F^i. 
    const double *jey = map[q].jac_dual[1]; 
    const double jvy = jey[0]*vx + jey[1]*vy + jey[2]*vz; 
    const double wy = rjac*jvy; 
    fluxy[q] = qn[q]*wy; 
    fluxy[4 + q] = qn[4 + q]*wy + p[q]*jey[0]; 
    fluxy[8 + q] = qn[8 + q]*wy + p[q]*jey[1]; 
    fluxy[12 + q] = qn[12 + q]*wy + p[q]*jey[2]; 
    fluxy[16 + q] = (rjac*qn[16 + q] + p[q])*jvy; 
  } 

  double *outD = &out[0]; 
  outD[1] += 0.8660254037844386*fluxx[3]*dx10+0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10+0.8660254037844386*fluxx[0]*dx10; 
  outD[2] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11+0.8660254037844386*fluxy[1]*dx11+0.8660254037844386*fluxy[0]*dx11; 
  outD[3] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11-0.8660254037844386*fluxy[1]*dx11-0.8660254037844386*fluxy[0]*dx11+0.8660254037844386*fluxx[3]*dx10-0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10-0.8660254037844386*fluxx[0]*dx10; 

  double *outSx = &out[4]; 
  outSx[1] += 0.8660254037844386*fluxx[7]*dx10+0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10+0.8660254037844386*fluxx[4]*dx10; 
  outSx[2] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11+0.8660254037844386*fluxy[5]*dx11+0.8660254037844386*fluxy[4]*dx11; 
  outSx[3] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11-0.8660254037844386*fluxy[5]*dx11-0.8660254037844386*fluxy[4]*dx11+0.8660254037844386*fluxx[7]*dx10-0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10-0.8660254037844386*fluxx[4]*dx10; 

  double *outSy = &out[8]; 
  outSy[1] += 0.8660254037844386*fluxx[11]*dx10+0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10+0.8660254037844386*fluxx[8]*dx10; 
  outSy[2] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11+0.8660254037844386*fluxy[9]*dx11+0.8660254037844386*fluxy[8]*dx11; 
  outSy[3] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11-0.8660254037844386*fluxy[9]*dx11-0.8660254037844386*fluxy[8]*dx11+0.8660254037844386*fluxx[11]*dx10-0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10-0.8660254037844386*fluxx[8]*dx10; 

  double *outSz = &out[12]; 
  outSz[1] += 0.8660254037844386*fluxx[15]*dx10+0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10+0.8660254037844386*fluxx[12]*dx10; 
  outSz[2] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11+0.8660254037844386*fluxy[13]*dx11+0.8660254037844386*fluxy[12]*dx11; 
  outSz[3] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11-0.8660254037844386*fluxy[13]*dx11-0.8660254037844386*fluxy[12]*dx11+0.8660254037844386*fluxx[15]*dx10-0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10-0.8660254037844386*fluxx[12]*dx10; 

  double *outtau = &out[16]; 
  outtau[1] += 0.8660254037844386*fluxx[19]*dx10+0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10+0.8660254037844386*fluxx[16]*dx10; 
  outtau[2] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11+0.8660254037844386*fluxy[17]*dx11+0.8660254037844386*fluxy[16]*dx11; 
  outtau[3] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11-0.8660254037844386*fluxy[17]*dx11-0.8660254037844386*fluxy[16]*dx11+0.8660254037844386*fluxx[19]*dx10-0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10-0.8660254037844386*fluxx[16]*dx10; 

} 
