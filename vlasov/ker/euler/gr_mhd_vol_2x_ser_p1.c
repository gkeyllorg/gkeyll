#include <gkyl_gr_mhd_kernels.h> 
GKYL_CU_DH void gr_mhd_vol_2x_ser_p1(const gkyl_gr_mhd_inp *par, const double *dxv, 
  const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, 
  const double *prim, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // par:       Divergence scheme and speed c_h of the GLM correction.
  // dxv[NDIM]: Cell spacing (computational).
  // geom:      Metric, its gradient and an orthonormal frame at the 4 volume Gauss-Legendre
  //            nodes (node order of gkyl_dg_conf_nodal).
  // map:       Terms of the map of the grid at the same nodes (J e^a_i and rjac, J the
  //            Jacobian of the map times sqrt(gamma)): node q takes map[q].
  // press_fac: At each node, 3 values: for each momentum component, rjac times the weak
  //            divergence of alpha J e^a_i (nodes of the fluxes of the solve) minus
  //            d_i (alpha sqrt(gamma)) / sqrt(gamma) at the node.
  // prim:      Primitive variables at the same nodes, in blocks
  //            [v^x, v^y, v^z, p/rjac, cs^2, 1/W^2].
  // fluid:     J [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], Fluid input state vector (momentum with
  //            the index down, field with the index up, in the basis of the chart).
  // out:       Incremented output.

  const double dx10 = 2.0/dxv[0]; 
  const double dx11 = 2.0/dxv[1]; 
  const double ch = par->divb == GKYL_MHD_DIVB_GLM ? par->ch : 0.0; 

  double qn[36]; 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[0], &qn[0]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[4], &qn[4]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[8], &qn[8]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[12], &qn[12]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[16], &qn[16]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[20], &qn[20]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[24], &qn[24]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[28], &qn[28]); 
  dg_conf_nodal_conf_to_nodal_2x_ser_p1(&fluid[32], &qn[32]); 

  double fluxx[36]; 
  double fluxy[36]; 
  double src[36]; 
  for (int q = 0; q < 4; ++q) { 
    const struct gkyl_gr_metric_point *mp = &geom[q].metric; 
    const struct gkyl_gr_face_frame *fr = &geom[q].frame; 
    const double qv[9] = {qn[q], qn[4 + q], qn[8 + q], qn[12 + q], qn[16 + q], qn[20 + q], qn[24 + q], qn[28 + q], qn[32 + q]}; 
    const double pv[6] = {prim[q], prim[4 + q], prim[8 + q], prim[12 + q], prim[16 + q], prim[20 + q]}; 
    struct gr_mhd_node_field fld; 
    gr_mhd_node_field_init(mp, fr->norm, fr->tau1, fr->tau2, map[q].rjac, qv, pv, &fld); 

    // Geometric source: the momentum, the energy, the field and psi. 
    double s[9]; 
    gr_mhd_source_node_rate(ch, mp, map[q].rjac, qv, pv, &fld, s); 
    const double pstar = fld.pstar/map[q].rjac; 
    src[q] = s[0]; 
    src[4 + q] = s[1] + pstar*press_fac[3*q + 0]; 
    src[8 + q] = s[2] + pstar*press_fac[3*q + 1]; 
    src[12 + q] = s[3] + pstar*press_fac[3*q + 2]; 
    src[16 + q] = s[4]; 
    src[20 + q] = s[5]; 
    src[24 + q] = s[6]; 
    src[28 + q] = s[7]; 
    src[32 + q] = s[8]; 

    double f[9]; 
    // Direction x of the grid: rjac J e^x_i (alpha f^i - beta^i q). 
    gr_mhd_node_flux(ch, mp->lapse, mp->shift, map[q].rjac, map[q].jac_dual[0], qv, pv, &fld, f); 
    fluxx[q] = f[0]; 
    fluxx[4 + q] = f[1]; 
    fluxx[8 + q] = f[2]; 
    fluxx[12 + q] = f[3]; 
    fluxx[16 + q] = f[4]; 
    fluxx[20 + q] = f[5]; 
    fluxx[24 + q] = f[6]; 
    fluxx[28 + q] = f[7]; 
    fluxx[32 + q] = f[8]; 
    // Direction y of the grid: rjac J e^y_i (alpha f^i - beta^i q). 
    gr_mhd_node_flux(ch, mp->lapse, mp->shift, map[q].rjac, map[q].jac_dual[1], qv, pv, &fld, f); 
    fluxy[q] = f[0]; 
    fluxy[4 + q] = f[1]; 
    fluxy[8 + q] = f[2]; 
    fluxy[12 + q] = f[3]; 
    fluxy[16 + q] = f[4]; 
    fluxy[20 + q] = f[5]; 
    fluxy[24 + q] = f[6]; 
    fluxy[28 + q] = f[7]; 
    fluxy[32 + q] = f[8]; 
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

  double *outBx = &out[20]; 
  outBx[0] += 0.5*src[23]+0.5*src[22]+0.5*src[21]+0.5*src[20]; 
  outBx[1] += 0.8660254037844386*fluxx[23]*dx10+0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10+0.8660254037844386*fluxx[20]*dx10+0.5*src[23]+0.5*src[22]-0.5*src[21]-0.5*src[20]; 
  outBx[2] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11+0.8660254037844386*fluxy[21]*dx11+0.8660254037844386*fluxy[20]*dx11+0.5*src[23]-0.5*src[22]+0.5*src[21]-0.5*src[20]; 
  outBx[3] += 0.8660254037844386*fluxy[23]*dx11+0.8660254037844386*fluxy[22]*dx11-0.8660254037844386*fluxy[21]*dx11-0.8660254037844386*fluxy[20]*dx11+0.8660254037844386*fluxx[23]*dx10-0.8660254037844386*fluxx[22]*dx10+0.8660254037844386*fluxx[21]*dx10-0.8660254037844386*fluxx[20]*dx10+0.5*src[23]-0.5*src[22]-0.5*src[21]+0.5*src[20]; 

  double *outBy = &out[24]; 
  outBy[0] += 0.5*src[27]+0.5*src[26]+0.5*src[25]+0.5*src[24]; 
  outBy[1] += 0.8660254037844386*fluxx[27]*dx10+0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10+0.8660254037844386*fluxx[24]*dx10+0.5*src[27]+0.5*src[26]-0.5*src[25]-0.5*src[24]; 
  outBy[2] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11+0.8660254037844386*fluxy[25]*dx11+0.8660254037844386*fluxy[24]*dx11+0.5*src[27]-0.5*src[26]+0.5*src[25]-0.5*src[24]; 
  outBy[3] += 0.8660254037844386*fluxy[27]*dx11+0.8660254037844386*fluxy[26]*dx11-0.8660254037844386*fluxy[25]*dx11-0.8660254037844386*fluxy[24]*dx11+0.8660254037844386*fluxx[27]*dx10-0.8660254037844386*fluxx[26]*dx10+0.8660254037844386*fluxx[25]*dx10-0.8660254037844386*fluxx[24]*dx10+0.5*src[27]-0.5*src[26]-0.5*src[25]+0.5*src[24]; 

  double *outBz = &out[28]; 
  outBz[0] += 0.5*src[31]+0.5*src[30]+0.5*src[29]+0.5*src[28]; 
  outBz[1] += 0.8660254037844386*fluxx[31]*dx10+0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10+0.8660254037844386*fluxx[28]*dx10+0.5*src[31]+0.5*src[30]-0.5*src[29]-0.5*src[28]; 
  outBz[2] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11+0.8660254037844386*fluxy[29]*dx11+0.8660254037844386*fluxy[28]*dx11+0.5*src[31]-0.5*src[30]+0.5*src[29]-0.5*src[28]; 
  outBz[3] += 0.8660254037844386*fluxy[31]*dx11+0.8660254037844386*fluxy[30]*dx11-0.8660254037844386*fluxy[29]*dx11-0.8660254037844386*fluxy[28]*dx11+0.8660254037844386*fluxx[31]*dx10-0.8660254037844386*fluxx[30]*dx10+0.8660254037844386*fluxx[29]*dx10-0.8660254037844386*fluxx[28]*dx10+0.5*src[31]-0.5*src[30]-0.5*src[29]+0.5*src[28]; 

  double *outpsi = &out[32]; 
  outpsi[0] += 0.5*src[35]+0.5*src[34]+0.5*src[33]+0.5*src[32]; 
  outpsi[1] += 0.8660254037844386*fluxx[35]*dx10+0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10+0.8660254037844386*fluxx[32]*dx10+0.5*src[35]+0.5*src[34]-0.5*src[33]-0.5*src[32]; 
  outpsi[2] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11+0.8660254037844386*fluxy[33]*dx11+0.8660254037844386*fluxy[32]*dx11+0.5*src[35]-0.5*src[34]+0.5*src[33]-0.5*src[32]; 
  outpsi[3] += 0.8660254037844386*fluxy[35]*dx11+0.8660254037844386*fluxy[34]*dx11-0.8660254037844386*fluxy[33]*dx11-0.8660254037844386*fluxy[32]*dx11+0.8660254037844386*fluxx[35]*dx10-0.8660254037844386*fluxx[34]*dx10+0.8660254037844386*fluxx[33]*dx10-0.8660254037844386*fluxx[32]*dx10+0.5*src[35]-0.5*src[34]-0.5*src[33]+0.5*src[32]; 

} 
