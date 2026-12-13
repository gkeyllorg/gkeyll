#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void euler_mapped_source_2x_ser_p1(double gas_gamma,
    const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
    const struct gkyl_dg_chart_source *src, const double *fluid,
    double* GKYL_RESTRICT out) 
{ 
  // gas_gamma: Adiabatic index.
  // metric:    Metric of the chart at the 4 volume Gauss-Legendre nodes (node order of
  //            gkyl_dg_conf_nodal): node n takes metric[n].
  // map:       Terms of the map of the grid at the same nodes: node n takes map[n].
  // src:       Gradient of the metric of the chart and pressure factor at the same
  //            nodes: node n takes src[n].
  // fluid:     J [rho, S_x, S_y, S_z, E], Fluid input state vector (momentum with the
  //            index down in the basis of the chart; J that of the map times
  //            sqrt(gamma)).
  // out:       Incremented output.

  double qn[20]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 

  double source[12]; 
  for (int n = 0; n < 4; ++n) { 
    const double *gi = metric[n].metric_inv; 
    const double rho = qn[n], sx = qn[4 + n], sy = qn[8 + n], sz = qn[12 + n]; 
    const double en = qn[16 + n]; 
    // Velocity with the index up, v^j = gamma^jk S_k / rho, and the pressure. 
    const double rrho = 1.0/rho; 
    const double vx = (gi[0]*sx + gi[1]*sy + gi[2]*sz)*rrho; 
    const double vy = (gi[1]*sx + gi[3]*sy + gi[4]*sz)*rrho; 
    const double vz = (gi[2]*sx + gi[4]*sy + gi[5]*sz)*rrho; 
    const double pr = map[n].rjac*(gas_gamma - 1.0)*(en - 0.5*(sx*vx + sy*vy + sz*vz)); 
    for (int i = 0; i < 3; ++i) { 
      // d_i gamma_jk in the order xx, xy, xz, yy, yz, zz. 
      const double *dg = src[n].dmetric[i]; 
      const double vdgv = dg[0]*vx*vx + dg[3]*vy*vy + dg[5]*vz*vz + 2.0*(dg[1]*vx*vy + dg[2]*vx*vz + dg[4]*vy*vz); 
      source[i*4 + n] = 0.5*rho*vdgv + pr*src[n].press_fac[i]; 
    } 
  } 

  double *outrhoux = &out[4]; 
  outrhoux[0] += 0.5*source[3]+0.5*source[2]+0.5*source[1]+0.5*source[0]; 
  outrhoux[1] += 0.5*source[3]+0.5*source[2]-0.5*source[1]-0.5*source[0]; 
  outrhoux[2] += 0.5*source[3]-0.5*source[2]+0.5*source[1]-0.5*source[0]; 
  outrhoux[3] += 0.5*source[3]-0.5*source[2]-0.5*source[1]+0.5*source[0]; 

  double *outrhouy = &out[8]; 
  outrhouy[0] += 0.5*source[7]+0.5*source[6]+0.5*source[5]+0.5*source[4]; 
  outrhouy[1] += 0.5*source[7]+0.5*source[6]-0.5*source[5]-0.5*source[4]; 
  outrhouy[2] += 0.5*source[7]-0.5*source[6]+0.5*source[5]-0.5*source[4]; 
  outrhouy[3] += 0.5*source[7]-0.5*source[6]-0.5*source[5]+0.5*source[4]; 

  double *outrhouz = &out[12]; 
  outrhouz[0] += 0.5*source[11]+0.5*source[10]+0.5*source[9]+0.5*source[8]; 
  outrhouz[1] += 0.5*source[11]+0.5*source[10]-0.5*source[9]-0.5*source[8]; 
  outrhouz[2] += 0.5*source[11]-0.5*source[10]+0.5*source[9]-0.5*source[8]; 
  outrhouz[3] += 0.5*source[11]-0.5*source[10]-0.5*source[9]+0.5*source[8]; 

} 
