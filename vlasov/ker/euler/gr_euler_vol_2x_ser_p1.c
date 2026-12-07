#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH double gr_euler_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_gr_node_geom *geom, const double *prim, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing (computational).
  // jacob_pos: Position-map Jacobian per configuration direction (cdim blocks of 2 equal
  //            entries): the physical size of the cell in direction d is J_d dxv[d].
  // wv_eqn:    Wave equation object of the system.
  // geom:      Metric, its gradient and an orthonormal frame at the 4 interior Gauss-Legendre
  //            nodes (node order of gkyl_dg_conf_nodal).
  // prim:      Primitive variables at the same nodes, in blocks
  //            [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
  // fluid:     sqrt(gamma) [D, S_x, S_y, S_z, tau], Fluid input state vector.
  // out:       Incremented output.
  // Returns the CFL frequency, sum_d (2p+1) max |lenr_d lambda_d - shift_d| / dx_d over the nodes.

  const double dx10 = 2.0/(dxv[0]*jacob_pos[0]); 
  const double dx11 = 2.0/(dxv[1]*jacob_pos[2]); 

  double qn[20]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 

  double fluxx[20]; 
  double fluxy[20]; 
  double src[20]; 
  double amax[2] = {0.0}; 
  for (int q = 0; q < 4; ++q) { 
    const struct gkyl_gr_metric_point *mp = &geom[q].metric; 
    const struct gkyl_gr_face_frame *fr = &geom[q].frame; 
    const double qv[5] = {qn[q], qn[4 + q], qn[8 + q], qn[12 + q], qn[16 + q]}; 
    const double pv[6] = {prim[q], prim[4 + q], prim[8 + q], prim[12 + q], prim[16 + q], prim[20 + q]}; 

    // Geometric source: the momentum and the energy. 
    double rate_mom[3]; 
    src[q] = 0.0; 
    src[16 + q] = gr_euler_source_node_rate(mp, fr->norm, fr->tau1, fr->tau2, &qv[1], qv[4] + qv[0], pv, rate_mom); 
    src[4 + q] = rate_mom[0]; 
    src[8 + q] = rate_mom[1]; 
    src[12 + q] = rate_mom[2]; 

    double f[5], lm, lp; 
    // Direction x: gamma^xx = sum_a e_a^x e_a^x. 
    gr_euler_node_flux(mp->lapse, mp->shift, fr->norm[0]*fr->norm[0] + fr->tau1[0]*fr->tau1[0] + fr->tau2[0]*fr->tau2[0], 0, qv, pv, f, &lm, &lp); 
    fluxx[q] = f[0]; 
    fluxx[4 + q] = f[1]; 
    fluxx[8 + q] = f[2]; 
    fluxx[12 + q] = f[3]; 
    fluxx[16 + q] = f[4]; 
    amax[0] = fmax(amax[0], fmax(fabs(lm), fabs(lp))); 
    // Direction y: gamma^yy = sum_a e_a^y e_a^y. 
    gr_euler_node_flux(mp->lapse, mp->shift, fr->norm[1]*fr->norm[1] + fr->tau1[1]*fr->tau1[1] + fr->tau2[1]*fr->tau2[1], 1, qv, pv, f, &lm, &lp); 
    fluxy[q] = f[0]; 
    fluxy[4 + q] = f[1]; 
    fluxy[8 + q] = f[2]; 
    fluxy[12 + q] = f[3]; 
    fluxy[16 + q] = f[4]; 
    amax[1] = fmax(amax[1], fmax(fabs(lm), fabs(lp))); 
  } 

  double *outD = &out[0]; 
  outD[1] += 0.8660254037844386*fluxx[3]*dx10+0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10+0.8660254037844386*fluxx[0]*dx10; 
  outD[2] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11+0.8660254037844386*fluxy[1]*dx11+0.8660254037844386*fluxy[0]*dx11; 
  outD[3] += 0.8660254037844386*fluxy[3]*dx11+0.8660254037844386*fluxy[2]*dx11-0.8660254037844386*fluxy[1]*dx11-0.8660254037844386*fluxy[0]*dx11+0.8660254037844386*fluxx[3]*dx10-0.8660254037844386*fluxx[2]*dx10+0.8660254037844386*fluxx[1]*dx10-0.8660254037844386*fluxx[0]*dx10; 

  double *outSx = &out[4]; 
  outSx[0] += 0.5*src[7]+0.5*src[6]+0.5*src[5]+0.5*src[4]; 
  outSx[1] += 0.8660254037844386*fluxx[7]*dx10+0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10+0.8660254037844386*fluxx[4]*dx10+0.5*src[7]+0.5*src[6]-0.5*src[5]-0.5*src[4]; 
  outSx[2] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11+0.8660254037844386*fluxy[5]*dx11+0.8660254037844386*fluxy[4]*dx11+0.5*src[7]-0.5*src[6]+0.5*src[5]-0.5*src[4]; 
  outSx[3] += 0.8660254037844386*fluxy[7]*dx11+0.8660254037844386*fluxy[6]*dx11-0.8660254037844386*fluxy[5]*dx11-0.8660254037844386*fluxy[4]*dx11+0.8660254037844386*fluxx[7]*dx10-0.8660254037844386*fluxx[6]*dx10+0.8660254037844386*fluxx[5]*dx10-0.8660254037844386*fluxx[4]*dx10+0.5*src[7]-0.5*src[6]-0.5*src[5]+0.5*src[4]; 

  double *outSy = &out[8]; 
  outSy[0] += 0.5*src[11]+0.5*src[10]+0.5*src[9]+0.5*src[8]; 
  outSy[1] += 0.8660254037844386*fluxx[11]*dx10+0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10+0.8660254037844386*fluxx[8]*dx10+0.5*src[11]+0.5*src[10]-0.5*src[9]-0.5*src[8]; 
  outSy[2] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11+0.8660254037844386*fluxy[9]*dx11+0.8660254037844386*fluxy[8]*dx11+0.5*src[11]-0.5*src[10]+0.5*src[9]-0.5*src[8]; 
  outSy[3] += 0.8660254037844386*fluxy[11]*dx11+0.8660254037844386*fluxy[10]*dx11-0.8660254037844386*fluxy[9]*dx11-0.8660254037844386*fluxy[8]*dx11+0.8660254037844386*fluxx[11]*dx10-0.8660254037844386*fluxx[10]*dx10+0.8660254037844386*fluxx[9]*dx10-0.8660254037844386*fluxx[8]*dx10+0.5*src[11]-0.5*src[10]-0.5*src[9]+0.5*src[8]; 

  double *outSz = &out[12]; 
  outSz[0] += 0.5*src[15]+0.5*src[14]+0.5*src[13]+0.5*src[12]; 
  outSz[1] += 0.8660254037844386*fluxx[15]*dx10+0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10+0.8660254037844386*fluxx[12]*dx10+0.5*src[15]+0.5*src[14]-0.5*src[13]-0.5*src[12]; 
  outSz[2] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11+0.8660254037844386*fluxy[13]*dx11+0.8660254037844386*fluxy[12]*dx11+0.5*src[15]-0.5*src[14]+0.5*src[13]-0.5*src[12]; 
  outSz[3] += 0.8660254037844386*fluxy[15]*dx11+0.8660254037844386*fluxy[14]*dx11-0.8660254037844386*fluxy[13]*dx11-0.8660254037844386*fluxy[12]*dx11+0.8660254037844386*fluxx[15]*dx10-0.8660254037844386*fluxx[14]*dx10+0.8660254037844386*fluxx[13]*dx10-0.8660254037844386*fluxx[12]*dx10+0.5*src[15]-0.5*src[14]-0.5*src[13]+0.5*src[12]; 

  double *outtau = &out[16]; 
  outtau[0] += 0.5*src[19]+0.5*src[18]+0.5*src[17]+0.5*src[16]; 
  outtau[1] += 0.8660254037844386*fluxx[19]*dx10+0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10+0.8660254037844386*fluxx[16]*dx10+0.5*src[19]+0.5*src[18]-0.5*src[17]-0.5*src[16]; 
  outtau[2] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11+0.8660254037844386*fluxy[17]*dx11+0.8660254037844386*fluxy[16]*dx11+0.5*src[19]-0.5*src[18]+0.5*src[17]-0.5*src[16]; 
  outtau[3] += 0.8660254037844386*fluxy[19]*dx11+0.8660254037844386*fluxy[18]*dx11-0.8660254037844386*fluxy[17]*dx11-0.8660254037844386*fluxy[16]*dx11+0.8660254037844386*fluxx[19]*dx10-0.8660254037844386*fluxx[18]*dx10+0.8660254037844386*fluxx[17]*dx10-0.8660254037844386*fluxx[16]*dx10+0.5*src[19]-0.5*src[18]-0.5*src[17]+0.5*src[16]; 

  return 1.5*(dx10*amax[0] + dx11*amax[1]); 
} 
