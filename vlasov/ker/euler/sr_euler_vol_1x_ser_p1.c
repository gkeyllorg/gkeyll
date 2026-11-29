#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH double sr_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *prim, 
  const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // prim:      Primitive variables at the 2 interior Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal), in blocks [v_x, v_y, v_z, p, cs^2].
  // fluid:     [D, S_x, S_y, S_z, tau], Fluid input state vector.
  // out:       Incremented output.
  // Returns the CFL frequency, sum_d (2p+1) max |lambda_d| / dx_d over the nodes.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 

  double qn[10]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 
  const double *vel[3] = {&prim[0], &prim[2], &prim[4]}; 
  const double *p = &prim[6], *cs2 = &prim[8]; 

  double fluxx[10]; 
  double amax[1] = {0.0}; 
  for (int q = 0; q < 2; ++q) { 
    const double v2 = vel[0][q]*vel[0][q] + vel[1][q]*vel[1][q] + vel[2][q]*vel[2][q]; 
    const double vx = vel[0][q]; 
    fluxx[q] = qn[q]*vx; 
    fluxx[2 + q] = qn[2 + q]*vx + p[q]; 
    fluxx[4 + q] = qn[4 + q]*vx; 
    fluxx[6 + q] = qn[6 + q]*vx; 
    fluxx[8 + q] = (qn[8 + q] + p[q])*vx; 
    amax[0] = fmax(amax[0], sr_euler_max_speed_dir(vx, v2, cs2[q])); 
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

  return 1.5*(dx10*amax[0]); 
} 
