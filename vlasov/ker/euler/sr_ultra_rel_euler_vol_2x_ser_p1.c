#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH double sr_ultra_rel_euler_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, double gas_gamma, const double *prim, 
  const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // gas_gamma: Adiabatic index.
  // prim:      Primitive variables at the 4 interior Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal), in blocks [v_x, v_y, v_z, p, 1/W^2].
  // fluid:     [E, S_x, S_y, S_z], Fluid input state vector.
  // out:       Incremented output.
  // Returns the CFL frequency, sum_d (2p+1) max |lambda_d| / dx_d over the nodes.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
  const double dx11 = 2.0/(dxv[1]*jacob_pos[2]); 

  double qn[16]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  const double *vel[3] = {&prim[0], &prim[4], &prim[8]}; 
  const double *p = &prim[12], *w2inv = &prim[16]; 

  double fluxx[16]; 
  double fluxy[16]; 
  double amax[2] = {0.0}; 
  for (int q = 0; q < 4; ++q) { 
    // Direction x along the normal: vector components in the order (x, y, z). 
    const double qx[4] = {qn[q], qn[4 + q], qn[8 + q], qn[12 + q]}; 
    struct sr_ultra_rel_euler_prim primx; 
    primx.p = p[q]; 
    primx.v[0] = vel[0][q]; 
    primx.v[1] = vel[1][q]; 
    primx.v[2] = vel[2][q]; 
    primx.w2inv = w2inv[q]; 
    double fx[4]; 
    sr_ultra_rel_euler_flux(qx, &primx, fx); 
    fluxx[q] = fx[0]; 
    fluxx[4 + q] = fx[1]; 
    fluxx[8 + q] = fx[2]; 
    fluxx[12 + q] = fx[3]; 
    amax[0] = fmax(amax[0], sr_ultra_rel_euler_max_abs_speed_prim(gas_gamma, &primx)); 
    // Direction y along the normal: vector components in the order (y, z, x). 
    const double qy[4] = {qn[q], qn[8 + q], qn[12 + q], qn[4 + q]}; 
    struct sr_ultra_rel_euler_prim primy; 
    primy.p = p[q]; 
    primy.v[0] = vel[1][q]; 
    primy.v[1] = vel[2][q]; 
    primy.v[2] = vel[0][q]; 
    primy.w2inv = w2inv[q]; 
    double fy[4]; 
    sr_ultra_rel_euler_flux(qy, &primy, fy); 
    fluxy[q] = fy[0]; 
    fluxy[8 + q] = fy[1]; 
    fluxy[12 + q] = fy[2]; 
    fluxy[4 + q] = fy[3]; 
    amax[1] = fmax(amax[1], sr_ultra_rel_euler_max_abs_speed_prim(gas_gamma, &primy)); 
  } 

  double *outE = &out[0]; 
  outE[1] += 0.8660254037844386*fluxx[3]*dx10+0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10+0.8660254037844386*fluxx[0]*dx10; 
  outE[2] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11+0.8660254037844386*fluxy[1]*dx11+0.8660254037844386*fluxy[0]*dx11; 
  outE[3] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11-0.8660254037844386*fluxy[1]*dx11-0.8660254037844386*fluxy[0]*dx11+0.8660254037844386*fluxx[3]*dx10-0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10-0.8660254037844386*fluxx[0]*dx10; 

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

  return 1.5*(dx10*amax[0] + dx11*amax[1]); 
} 
