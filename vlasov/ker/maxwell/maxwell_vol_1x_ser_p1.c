#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_vol_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos,
    const struct gkyl_gr_node_metric *metric, int metric_stride, const struct gkyl_dg_map_vol *map,
    int map_stride, const double *q, double* GKYL_RESTRICT out) 
{ 
  // meq:           Speed of light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:      Cell spacing.
  // jacob_pos:     Position-map Jacobian of the cell.
  // metric:        Metric at the nodes: node i (of 2 volume Gauss-Legendre nodes) takes
  //                metric[i*metric_stride].
  // metric_stride: 1 for a metric per node, 0 for one metric of all nodes.
  // map:           Terms of the map of the grid at the nodes: node i takes map[i*map_stride].
  // map_stride:    1 for terms per node, 0 for one set of terms of all nodes.
  // q:             [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian.
  // out:           Incremented output.

  const double *ex = &q[0]; 
  const double *ey = &q[2]; 
  const double *ez = &q[4]; 
  const double *bx = &q[6]; 
  const double *by = &q[8]; 
  const double *bz = &q[10]; 
  const double *ph = &q[12]; 
  const double *ps = &q[14]; 

  double *outEx = &out[0]; 
  double *outEy = &out[2]; 
  double *outEz = &out[4]; 
  double *outBx = &out[6]; 
  double *outBy = &out[8]; 
  double *outBz = &out[10]; 
  double *outPh = &out[12]; 
  double *outPs = &out[14]; 

  const double rdx_x = 2.0/(dx[0]*jacob_pos[0]); 

  double q_n[16]; 
  q_n[0] = 0.7071067811865475*ex[0]-0.7071067811865475*ex[1]; 
  q_n[8] = 0.7071067811865475*ex[1]+0.7071067811865475*ex[0]; 
  q_n[1] = 0.7071067811865475*ey[0]-0.7071067811865475*ey[1]; 
  q_n[9] = 0.7071067811865475*ey[1]+0.7071067811865475*ey[0]; 
  q_n[2] = 0.7071067811865475*ez[0]-0.7071067811865475*ez[1]; 
  q_n[10] = 0.7071067811865475*ez[1]+0.7071067811865475*ez[0]; 
  q_n[3] = 0.7071067811865475*bx[0]-0.7071067811865475*bx[1]; 
  q_n[11] = 0.7071067811865475*bx[1]+0.7071067811865475*bx[0]; 
  q_n[4] = 0.7071067811865475*by[0]-0.7071067811865475*by[1]; 
  q_n[12] = 0.7071067811865475*by[1]+0.7071067811865475*by[0]; 
  q_n[5] = 0.7071067811865475*bz[0]-0.7071067811865475*bz[1]; 
  q_n[13] = 0.7071067811865475*bz[1]+0.7071067811865475*bz[0]; 
  q_n[6] = 0.7071067811865475*ph[0]-0.7071067811865475*ph[1]; 
  q_n[14] = 0.7071067811865475*ph[1]+0.7071067811865475*ph[0]; 
  q_n[7] = 0.7071067811865475*ps[0]-0.7071067811865475*ps[1]; 
  q_n[15] = 0.7071067811865475*ps[1]+0.7071067811865475*ps[0]; 

  double flux_n[16]; 
  for (int i = 0; i < 2; ++i) { 
    const struct gkyl_dg_map_vol *map_i = &map[i*map_stride]; 
    double q_i[8]; 
    for (int k = 0; k < 8; ++k) { 
      q_i[k] = map_i->rjac*q_n[8*i + k]; 
    } 
    double f[3][8]; 
    gkyl_maxwell_node_flux(meq->c, meq->chi, meq->gamma, &metric[i*metric_stride], q_i, f); 
    for (int d = 0; d < 1; ++d) { 
      for (int k = 0; k < 8; ++k) { 
        flux_n[(8*d + k)*2 + i] = map_i->jac_dual[d][0]*f[0][k]; 
      } 
    } 
  } 

  outEx[1] += 1.224744871391589*(flux_n[1]+flux_n[0])*rdx_x; 

  outEy[1] += 1.224744871391589*(flux_n[3]+flux_n[2])*rdx_x; 

  outEz[1] += 1.224744871391589*(flux_n[5]+flux_n[4])*rdx_x; 

  outBx[1] += 1.224744871391589*(flux_n[7]+flux_n[6])*rdx_x; 

  outBy[1] += 1.224744871391589*(flux_n[9]+flux_n[8])*rdx_x; 

  outBz[1] += 1.224744871391589*(flux_n[11]+flux_n[10])*rdx_x; 

  outPh[1] += 1.224744871391589*(flux_n[13]+flux_n[12])*rdx_x; 

  outPs[1] += 1.224744871391589*(flux_n[15]+flux_n[14])*rdx_x; 

} 
