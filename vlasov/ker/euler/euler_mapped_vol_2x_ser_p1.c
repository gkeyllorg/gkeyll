#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void euler_mapped_vol_2x_ser_p1(double gas_gamma, const double *dxv,
    const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
    const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // gas_gamma: Adiabatic index.
  // dxv[NDIM]: Cell spacing (computational).
  // metric:    Metric of the chart at the 4 volume Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal): node n takes metric[n].
  // map:       Terms of the map of the grid at the same nodes: node n takes map[n].
  // fluid:     J [rho, S_x, S_y, S_z, E], Fluid input state vector (momentum with the
  //            index down in the basis of the chart).
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 
  const double dx11 = 2.0/dxv[1]; 

  double qn[20]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 

  double fluxx[20]; 
  double fluxy[20]; 
  for (int n = 0; n < 4; ++n) { 
    const double *gi = metric[n].metric_inv; 
    const double rjac = map[n].rjac; 
    const double rho = qn[n], sx = qn[4 + n], sy = qn[8 + n], sz = qn[12 + n]; 
    const double en = qn[16 + n]; 
    // Velocity with the index up, v^j = gamma^jk S_k / rho, and the pressure. 
    const double rrho = 1.0/rho; 
    const double vx = (gi[0]*sx + gi[1]*sy + gi[2]*sz)*rrho; 
    const double vy = (gi[1]*sx + gi[3]*sy + gi[4]*sz)*rrho; 
    const double vz = (gi[2]*sx + gi[4]*sy + gi[5]*sz)*rrho; 
    const double pr = (gas_gamma - 1.0)*(en - 0.5*(sx*vx + sy*vy + sz*vz)); 
    const double pj = rjac*pr; 
    // Direction x of the grid: rjac J e^x_j F^j. 
    const double *jex = map[n].jac_dual[0]; 
    const double wx = rjac*(jex[0]*vx + jex[1]*vy + jex[2]*vz); 
    fluxx[n] = rho*wx; 
    fluxx[4 + n] = sx*wx + pj*jex[0]; 
    fluxx[8 + n] = sy*wx + pj*jex[1]; 
    fluxx[12 + n] = sz*wx + pj*jex[2]; 
    fluxx[16 + n] = (en + pr)*wx; 
    // Direction y of the grid: rjac J e^y_j F^j. 
    const double *jey = map[n].jac_dual[1]; 
    const double wy = rjac*(jey[0]*vx + jey[1]*vy + jey[2]*vz); 
    fluxy[n] = rho*wy; 
    fluxy[4 + n] = sx*wy + pj*jey[0]; 
    fluxy[8 + n] = sy*wy + pj*jey[1]; 
    fluxy[12 + n] = sz*wy + pj*jey[2]; 
    fluxy[16 + n] = (en + pr)*wy; 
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

  double *outenergy = &out[16]; 
  outenergy[1] += 0.8660254037844386*fluxx[19]*dx10+0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10+0.8660254037844386*fluxx[16]*dx10; 
  outenergy[2] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11+0.8660254037844386*fluxy[17]*dx11+0.8660254037844386*fluxy[16]*dx11; 
  outenergy[3] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11-0.8660254037844386*fluxy[17]*dx11-0.8660254037844386*fluxy[16]*dx11+0.8660254037844386*fluxx[19]*dx10-0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10-0.8660254037844386*fluxx[16]*dx10; 

} 
