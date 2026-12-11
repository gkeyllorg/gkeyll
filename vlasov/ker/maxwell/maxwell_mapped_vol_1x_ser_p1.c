#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_mapped_vol_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx,
    const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em,
    double* GKYL_RESTRICT out) 
{ 
  // meq:    Speed of light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]: Cell spacing.
  // metric: Metric at the nodes: node i (of 3 volume Gauss-Legendre nodes) takes metric[i].
  // map:    Terms of the map of the grid at the nodes: node i takes map[i].
  // em:     [Ex, Ey, Ez, Bx, By, Bz, phi, psi] without the Jacobian of the map
  //         (maxwell_divide_map_jac).
  // out:    Incremented output (the time derivative of the fields times the Jacobian).

  const double *ex = &em[0]; 
  const double *ey = &em[2]; 
  const double *ez = &em[4]; 
  const double *bx = &em[6]; 
  const double *by = &em[8]; 
  const double *bz = &em[10]; 
  const double *ph = &em[12]; 
  const double *ps = &em[14]; 

  double *outEx = &out[0]; 
  double *outEy = &out[2]; 
  double *outEz = &out[4]; 
  double *outBx = &out[6]; 
  double *outBy = &out[8]; 
  double *outBz = &out[10]; 
  double *outPh = &out[12]; 
  double *outPs = &out[14]; 

  const double rdx_x = 2.0/dx[0]; 

  double q_n[24]; 
  q_n[0] = 0.7071067811865475*ex[0]-0.9486832980505137*ex[1]; 
  q_n[8] = 0.7071067811865475*ex[0]; 
  q_n[16] = 0.9486832980505137*ex[1]+0.7071067811865475*ex[0]; 
  q_n[1] = 0.7071067811865475*ey[0]-0.9486832980505137*ey[1]; 
  q_n[9] = 0.7071067811865475*ey[0]; 
  q_n[17] = 0.9486832980505137*ey[1]+0.7071067811865475*ey[0]; 
  q_n[2] = 0.7071067811865475*ez[0]-0.9486832980505137*ez[1]; 
  q_n[10] = 0.7071067811865475*ez[0]; 
  q_n[18] = 0.9486832980505137*ez[1]+0.7071067811865475*ez[0]; 
  q_n[3] = 0.7071067811865475*bx[0]-0.9486832980505137*bx[1]; 
  q_n[11] = 0.7071067811865475*bx[0]; 
  q_n[19] = 0.9486832980505137*bx[1]+0.7071067811865475*bx[0]; 
  q_n[4] = 0.7071067811865475*by[0]-0.9486832980505137*by[1]; 
  q_n[12] = 0.7071067811865475*by[0]; 
  q_n[20] = 0.9486832980505137*by[1]+0.7071067811865475*by[0]; 
  q_n[5] = 0.7071067811865475*bz[0]-0.9486832980505137*bz[1]; 
  q_n[13] = 0.7071067811865475*bz[0]; 
  q_n[21] = 0.9486832980505137*bz[1]+0.7071067811865475*bz[0]; 
  q_n[6] = 0.7071067811865475*ph[0]-0.9486832980505137*ph[1]; 
  q_n[14] = 0.7071067811865475*ph[0]; 
  q_n[22] = 0.9486832980505137*ph[1]+0.7071067811865475*ph[0]; 
  q_n[7] = 0.7071067811865475*ps[0]-0.9486832980505137*ps[1]; 
  q_n[15] = 0.7071067811865475*ps[0]; 
  q_n[23] = 0.9486832980505137*ps[1]+0.7071067811865475*ps[0]; 

  double flux_n[24]; 
  for (int i = 0; i < 3; ++i) { 
    double f[3][8]; 
    gkyl_maxwell_node_flux(meq->c, meq->chi, meq->gamma, &metric[i], &q_n[8*i], f); 
    for (int d = 0; d < 1; ++d) { 
      for (int k = 0; k < 8; ++k) { 
        flux_n[(8*d + k)*3 + i] = map[i].jac_dual[d][0]*f[0][k]; 
      } 
    } 
  } 

  outEx[1] += (0.6804138174397718*flux_n[2]+1.0886621079036354*flux_n[1]+0.6804138174397718*flux_n[0])*rdx_x; 

  outEy[1] += (0.6804138174397718*flux_n[5]+1.0886621079036354*flux_n[4]+0.6804138174397718*flux_n[3])*rdx_x; 

  outEz[1] += (0.6804138174397718*flux_n[8]+1.0886621079036354*flux_n[7]+0.6804138174397718*flux_n[6])*rdx_x; 

  outBx[1] += (0.6804138174397718*flux_n[11]+1.0886621079036354*flux_n[10]+0.6804138174397718*flux_n[9])*rdx_x; 

  outBy[1] += (0.6804138174397718*flux_n[14]+1.0886621079036354*flux_n[13]+0.6804138174397718*flux_n[12])*rdx_x; 

  outBz[1] += (0.6804138174397718*flux_n[17]+1.0886621079036354*flux_n[16]+0.6804138174397718*flux_n[15])*rdx_x; 

  outPh[1] += (0.6804138174397718*flux_n[20]+1.0886621079036354*flux_n[19]+0.6804138174397718*flux_n[18])*rdx_x; 

  outPs[1] += (0.6804138174397718*flux_n[23]+1.0886621079036354*flux_n[22]+0.6804138174397718*flux_n[21])*rdx_x; 

} 
