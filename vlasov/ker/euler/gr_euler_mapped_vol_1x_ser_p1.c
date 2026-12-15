#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH void gr_euler_mapped_vol_1x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, 
  const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, 
  double* GKYL_RESTRICT out) 
{ 
  // dxv[NDIM]: Cell spacing (computational).
  // geom:      Metric, its gradient and an orthonormal frame at the 2 volume Gauss-Legendre
  //            nodes (node order of gkyl_dg_conf_nodal).
  // map:       Terms of the map of the grid at the same nodes (J e^a_i and rjac, J the
  //            Jacobian of the map times sqrt(gamma)): node q takes map[q].
  // press_fac: At each node, 3 values: for each momentum component, rjac times the weak
  //            divergence of alpha J e^a_i (nodes of the fluxes of the solve) minus
  //            d_i (alpha sqrt(gamma)) / sqrt(gamma) at the node.
  // prim:      Primitive variables at the same nodes, in blocks
  //            [v^x, v^y, v^z, p/rjac, cs^2, 1/W^2].
  // fluid:     J [D, S_x, S_y, S_z, tau], Fluid input state vector (momentum with the index
  //            down in the basis of the chart).
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 

  double qn[10]; 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[2], &qn[2]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[6], &qn[6]); 
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(&fluid[8], &qn[8]); 

  double fluxx[10]; 
  double src[10]; 
  for (int q = 0; q < 2; ++q) { 
    const struct gkyl_gr_metric_point *mp = &geom[q].metric; 
    const struct gkyl_gr_face_frame *fr = &geom[q].frame; 
    const double qv[5] = {qn[q], qn[2 + q], qn[4 + q], qn[6 + q], qn[8 + q]}; 
    const double pv[6] = {prim[q], prim[2 + q], prim[4 + q], prim[6 + q], prim[8 + q], prim[10 + q]}; 

    // Geometric source: the momentum and the energy. 
    double rate_mom[3]; 
    src[q] = 0.0; 
    src[8 + q] = gr_euler_source_node_rate(mp, fr->norm, fr->tau1, fr->tau2, &qv[1], qv[4] + qv[0], pv, rate_mom); 
    src[2 + q] = rate_mom[0] + pv[3]*press_fac[3*q + 0]; 
    src[4 + q] = rate_mom[1] + pv[3]*press_fac[3*q + 1]; 
    src[6 + q] = rate_mom[2] + pv[3]*press_fac[3*q + 2]; 

    double f[5]; 
    // Direction x of the grid: rjac J e^x_i (alpha f^i - beta^i q). 
    gr_euler_node_flux_mapped(mp->lapse, mp->shift, map[q].rjac, map[q].jac_dual[0], qv, pv, f); 
    fluxx[q] = f[0]; 
    fluxx[2 + q] = f[1]; 
    fluxx[4 + q] = f[2]; 
    fluxx[6 + q] = f[3]; 
    fluxx[8 + q] = f[4]; 
  } 

  double *outD = &out[0]; 
  outD[1] += 1.224744871391589*fluxx[1]*dx10+1.224744871391589*fluxx[0]*dx10; 

  double *outSx = &out[2]; 
  outSx[0] += 0.7071067811865475*src[3]+0.7071067811865475*src[2]; 
  outSx[1] += 1.224744871391589*fluxx[3]*dx10+1.224744871391589*fluxx[2]*dx10+0.7071067811865475*src[3]-0.7071067811865475*src[2]; 

  double *outSy = &out[4]; 
  outSy[0] += 0.7071067811865475*src[5]+0.7071067811865475*src[4]; 
  outSy[1] += 1.224744871391589*fluxx[5]*dx10+1.224744871391589*fluxx[4]*dx10+0.7071067811865475*src[5]-0.7071067811865475*src[4]; 

  double *outSz = &out[6]; 
  outSz[0] += 0.7071067811865475*src[7]+0.7071067811865475*src[6]; 
  outSz[1] += 1.224744871391589*fluxx[7]*dx10+1.224744871391589*fluxx[6]*dx10+0.7071067811865475*src[7]-0.7071067811865475*src[6]; 

  double *outtau = &out[8]; 
  outtau[0] += 0.7071067811865475*src[9]+0.7071067811865475*src[8]; 
  outtau[1] += 1.224744871391589*fluxx[9]*dx10+1.224744871391589*fluxx[8]*dx10+0.7071067811865475*src[9]-0.7071067811865475*src[8]; 

} 
