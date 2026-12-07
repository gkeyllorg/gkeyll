#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH double sr_ultra_rel_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, double gas_gamma, const double *prim, 
  const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // gas_gamma: Adiabatic index.
  // prim:      Primitive variables at the 2 interior Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal), in blocks [v_x, v_y, v_z, p, 1/W^2].
  // fluid:     [E, S_x, S_y, S_z], Fluid input state vector.
  // out:       Incremented output.
  // Returns the CFL frequency, sum_d (2p+1) max |lambda_d| / dx_d over the nodes.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 

  double qn[8]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  const double *vel[3] = {&prim[0], &prim[2], &prim[4]}; 
  const double *p = &prim[6], *w2inv = &prim[8]; 

  double fluxx[8]; 
  double amax[1] = {0.0}; 
  for (int q = 0; q < 2; ++q) { 
    // Direction x along the normal: vector components in the order (x, y, z). 
    const double qx[4] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q]}; 
    struct sr_ultra_rel_euler_prim primx; 
    primx.p = p[q]; 
    primx.v[0] = vel[0][q]; 
    primx.v[1] = vel[1][q]; 
    primx.v[2] = vel[2][q]; 
    primx.w2inv = w2inv[q]; 
    double fx[4]; 
    sr_ultra_rel_euler_flux(qx, &primx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[2 + q] = fx[1]; 
    fluxx[4 + q] = fx[2]; 
    fluxx[6 + q] = fx[3]; 
    amax[0] = fmax(amax[0], sr_ultra_rel_euler_max_abs_speed_prim(gas_gamma, &primx)); 
  } 

  double *outE = &out[0]; 
  outE[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outSx = &out[2]; 
  outSx[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outSy = &out[4]; 
  outSy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outSz = &out[6]; 
  outSz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  return 1.5*(dx10*amax[0]); 
} 
