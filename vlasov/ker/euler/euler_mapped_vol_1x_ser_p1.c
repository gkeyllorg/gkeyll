#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void euler_mapped_vol_1x_ser_p1(double gas_gamma, const double *dxv,
    const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
    const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // gas_gamma: Adiabatic index.
  // dxv[NDIM]: Cell spacing (computational).
  // metric:    Metric of the chart at the 2 volume Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal): node n takes metric[n].
  // map:       Terms of the map of the grid at the same nodes: node n takes map[n].
  // fluid:     J [rho, S_x, S_y, S_z, E], Fluid input state vector (momentum with the
  //            index down in the basis of the chart).
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 

  double qn[10]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 

  double fluxx[10]; 
  for (int n = 0; n < 2; ++n) { 
    const double *gi = metric[n].metric_inv; 
    const double rjac = map[n].rjac; 
    const double rho = qn[n], sx = qn[2 + n], sy = qn[4 + n], sz = qn[6 + n]; 
    const double en = qn[8 + n]; 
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
    fluxx[2 + n] = sx*wx + pj*jex[0]; 
    fluxx[4 + n] = sy*wx + pj*jex[1]; 
    fluxx[6 + n] = sz*wx + pj*jex[2]; 
    fluxx[8 + n] = (en + pr)*wx; 
  } 

  double *outrho = &out[0]; 
  outrho[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outrhoux = &out[2]; 
  outrhoux[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10; 

  double *outrhouy = &out[4]; 
  outrhouy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10; 

  double *outrhouz = &out[6]; 
  outrhouz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10; 

  double *outenergy = &out[8]; 
  outenergy[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10; 

} 
