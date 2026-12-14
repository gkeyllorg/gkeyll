#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH void gr_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, 
  const struct gkyl_gr_node_geom *geom, const double *press_fac, const double *prim, const double *fluid, 
  double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // geom:      Metric, its gradient and an orthonormal frame at the 2 interior Gauss-Legendre
  //            nodes (node order of gkyl_dg_conf_nodal).
  // press_fac: At each node, 3 values: for each momentum component, the weak derivative of
  //            alpha sqrt(gamma) (nodes of the fluxes of the solve) minus its derivative at
  //            the node, over sqrt(gamma).
  // prim:      Primitive variables at the same nodes, in blocks
  //            [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
  // fluid:     sqrt(gamma) [D, S_x, S_y, S_z, tau], Fluid input state vector.
  // out:       Incremented output.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 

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

    double f[5], lm, lp; 
    // Direction x: gamma^xx = sum_a e_a^x e_a^x. 
    gr_euler_node_flux(mp->lapse, mp->shift, fr->norm[0]*fr->norm[0] + fr->tau1[0]*fr->tau1[0] + fr->tau2[0]*fr->tau2[0], 0, qv, pv, f, &lm, &lp); 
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
