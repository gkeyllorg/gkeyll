#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_vol_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos,
    const struct gkyl_gr_node_metric *metric, int metric_stride, const struct gkyl_dg_map_vol *map,
    int map_stride, const double *q, double* GKYL_RESTRICT out) 
{ 
  // meq:           Speed of light c and correction speeds chi, gamma (in units of c).
  // dx[NDIM]:      Cell spacing.
  // jacob_pos:     Position-map Jacobian of the cell.
  // metric:        Metric at the nodes: node i (of 4 volume Gauss-Legendre nodes) takes
  //                metric[i*metric_stride].
  // metric_stride: 1 for a metric per node, 0 for one metric of all nodes.
  // map:           Terms of the map of the grid at the nodes: node i takes map[i*map_stride].
  // map_stride:    1 for terms per node, 0 for one set of terms of all nodes.
  // q:             [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian.
  // out:           Incremented output.

  const double *ex = &q[0]; 
  const double *ey = &q[4]; 
  const double *ez = &q[8]; 
  const double *bx = &q[12]; 
  const double *by = &q[16]; 
  const double *bz = &q[20]; 
  const double *ph = &q[24]; 
  const double *ps = &q[28]; 

  double *outEx = &out[0]; 
  double *outEy = &out[4]; 
  double *outEz = &out[8]; 
  double *outBx = &out[12]; 
  double *outBy = &out[16]; 
  double *outBz = &out[20]; 
  double *outPh = &out[24]; 
  double *outPs = &out[28]; 

  const double rdx_x = 2.0/(dx[0]*jacob_pos[0]); 
  const double rdx_y = 2.0/(dx[1]*jacob_pos[2]); 

  double q_n[32]; 
  q_n[0] = 0.5*ex[3]-0.5*ex[2]-0.5*ex[1]+0.5*ex[0]; 
  q_n[8] = -(0.5*ex[3])+0.5*ex[2]-0.5*ex[1]+0.5*ex[0]; 
  q_n[16] = -(0.5*ex[3])-0.5*ex[2]+0.5*ex[1]+0.5*ex[0]; 
  q_n[24] = 0.5*ex[3]+0.5*ex[2]+0.5*ex[1]+0.5*ex[0]; 
  q_n[1] = 0.5*ey[3]-0.5*ey[2]-0.5*ey[1]+0.5*ey[0]; 
  q_n[9] = -(0.5*ey[3])+0.5*ey[2]-0.5*ey[1]+0.5*ey[0]; 
  q_n[17] = -(0.5*ey[3])-0.5*ey[2]+0.5*ey[1]+0.5*ey[0]; 
  q_n[25] = 0.5*ey[3]+0.5*ey[2]+0.5*ey[1]+0.5*ey[0]; 
  q_n[2] = 0.5*ez[3]-0.5*ez[2]-0.5*ez[1]+0.5*ez[0]; 
  q_n[10] = -(0.5*ez[3])+0.5*ez[2]-0.5*ez[1]+0.5*ez[0]; 
  q_n[18] = -(0.5*ez[3])-0.5*ez[2]+0.5*ez[1]+0.5*ez[0]; 
  q_n[26] = 0.5*ez[3]+0.5*ez[2]+0.5*ez[1]+0.5*ez[0]; 
  q_n[3] = 0.5*bx[3]-0.5*bx[2]-0.5*bx[1]+0.5*bx[0]; 
  q_n[11] = -(0.5*bx[3])+0.5*bx[2]-0.5*bx[1]+0.5*bx[0]; 
  q_n[19] = -(0.5*bx[3])-0.5*bx[2]+0.5*bx[1]+0.5*bx[0]; 
  q_n[27] = 0.5*bx[3]+0.5*bx[2]+0.5*bx[1]+0.5*bx[0]; 
  q_n[4] = 0.5*by[3]-0.5*by[2]-0.5*by[1]+0.5*by[0]; 
  q_n[12] = -(0.5*by[3])+0.5*by[2]-0.5*by[1]+0.5*by[0]; 
  q_n[20] = -(0.5*by[3])-0.5*by[2]+0.5*by[1]+0.5*by[0]; 
  q_n[28] = 0.5*by[3]+0.5*by[2]+0.5*by[1]+0.5*by[0]; 
  q_n[5] = 0.5*bz[3]-0.5*bz[2]-0.5*bz[1]+0.5*bz[0]; 
  q_n[13] = -(0.5*bz[3])+0.5*bz[2]-0.5*bz[1]+0.5*bz[0]; 
  q_n[21] = -(0.5*bz[3])-0.5*bz[2]+0.5*bz[1]+0.5*bz[0]; 
  q_n[29] = 0.5*bz[3]+0.5*bz[2]+0.5*bz[1]+0.5*bz[0]; 
  q_n[6] = 0.5*ph[3]-0.5*ph[2]-0.5*ph[1]+0.5*ph[0]; 
  q_n[14] = -(0.5*ph[3])+0.5*ph[2]-0.5*ph[1]+0.5*ph[0]; 
  q_n[22] = -(0.5*ph[3])-0.5*ph[2]+0.5*ph[1]+0.5*ph[0]; 
  q_n[30] = 0.5*ph[3]+0.5*ph[2]+0.5*ph[1]+0.5*ph[0]; 
  q_n[7] = 0.5*ps[3]-0.5*ps[2]-0.5*ps[1]+0.5*ps[0]; 
  q_n[15] = -(0.5*ps[3])+0.5*ps[2]-0.5*ps[1]+0.5*ps[0]; 
  q_n[23] = -(0.5*ps[3])-0.5*ps[2]+0.5*ps[1]+0.5*ps[0]; 
  q_n[31] = 0.5*ps[3]+0.5*ps[2]+0.5*ps[1]+0.5*ps[0]; 

  double flux_n[64]; 
  for (int i = 0; i < 4; ++i) { 
    const struct gkyl_dg_map_vol *map_i = &map[i*map_stride]; 
    double q_i[8]; 
    for (int k = 0; k < 8; ++k) { 
      q_i[k] = map_i->rjac*q_n[8*i + k]; 
    } 
    double f[3][8]; 
    gkyl_maxwell_node_flux(meq->c, meq->chi, meq->gamma, &metric[i*metric_stride], q_i, f); 
    for (int d = 0; d < 2; ++d) { 
      for (int k = 0; k < 8; ++k) { 
        flux_n[(8*d + k)*4 + i] = map_i->jac_dual[d][0]*f[0][k]+map_i->jac_dual[d][1]*f[1][k]; 
      } 
    } 
  } 

  outEx[1] += 0.8660254037844386*(flux_n[3]+flux_n[2]+flux_n[1]+flux_n[0])*rdx_x; 
  outEx[2] += 0.8660254037844386*(flux_n[35]+flux_n[34]+flux_n[33]+flux_n[32])*rdx_y; 
  outEx[3] += (0.8660254037844386*(flux_n[35]+flux_n[34])-0.8660254037844386*(flux_n[33]+flux_n[32]))*rdx_y+(0.8660254037844386*flux_n[3]-0.8660254037844386*flux_n[2]+0.8660254037844386*flux_n[1]-0.8660254037844386*flux_n[0])*rdx_x; 

  outEy[1] += 0.8660254037844386*(flux_n[7]+flux_n[6]+flux_n[5]+flux_n[4])*rdx_x; 
  outEy[2] += 0.8660254037844386*(flux_n[39]+flux_n[38]+flux_n[37]+flux_n[36])*rdx_y; 
  outEy[3] += (0.8660254037844386*(flux_n[39]+flux_n[38])-0.8660254037844386*(flux_n[37]+flux_n[36]))*rdx_y+(0.8660254037844386*flux_n[7]-0.8660254037844386*flux_n[6]+0.8660254037844386*flux_n[5]-0.8660254037844386*flux_n[4])*rdx_x; 

  outEz[1] += 0.8660254037844386*(flux_n[11]+flux_n[10]+flux_n[9]+flux_n[8])*rdx_x; 
  outEz[2] += 0.8660254037844386*(flux_n[43]+flux_n[42]+flux_n[41]+flux_n[40])*rdx_y; 
  outEz[3] += (0.8660254037844386*(flux_n[43]+flux_n[42])-0.8660254037844386*(flux_n[41]+flux_n[40]))*rdx_y+(0.8660254037844386*flux_n[11]-0.8660254037844386*flux_n[10]+0.8660254037844386*flux_n[9]-0.8660254037844386*flux_n[8])*rdx_x; 

  outBx[1] += 0.8660254037844386*(flux_n[15]+flux_n[14]+flux_n[13]+flux_n[12])*rdx_x; 
  outBx[2] += 0.8660254037844386*(flux_n[47]+flux_n[46]+flux_n[45]+flux_n[44])*rdx_y; 
  outBx[3] += (0.8660254037844386*(flux_n[47]+flux_n[46])-0.8660254037844386*(flux_n[45]+flux_n[44]))*rdx_y+(0.8660254037844386*flux_n[15]-0.8660254037844386*flux_n[14]+0.8660254037844386*flux_n[13]-0.8660254037844386*flux_n[12])*rdx_x; 

  outBy[1] += 0.8660254037844386*(flux_n[19]+flux_n[18]+flux_n[17]+flux_n[16])*rdx_x; 
  outBy[2] += 0.8660254037844386*(flux_n[51]+flux_n[50]+flux_n[49]+flux_n[48])*rdx_y; 
  outBy[3] += (0.8660254037844386*(flux_n[51]+flux_n[50])-0.8660254037844386*(flux_n[49]+flux_n[48]))*rdx_y+(0.8660254037844386*flux_n[19]-0.8660254037844386*flux_n[18]+0.8660254037844386*flux_n[17]-0.8660254037844386*flux_n[16])*rdx_x; 

  outBz[1] += 0.8660254037844386*(flux_n[23]+flux_n[22]+flux_n[21]+flux_n[20])*rdx_x; 
  outBz[2] += 0.8660254037844386*(flux_n[55]+flux_n[54]+flux_n[53]+flux_n[52])*rdx_y; 
  outBz[3] += (0.8660254037844386*(flux_n[55]+flux_n[54])-0.8660254037844386*(flux_n[53]+flux_n[52]))*rdx_y+(0.8660254037844386*flux_n[23]-0.8660254037844386*flux_n[22]+0.8660254037844386*flux_n[21]-0.8660254037844386*flux_n[20])*rdx_x; 

  outPh[1] += 0.8660254037844386*(flux_n[27]+flux_n[26]+flux_n[25]+flux_n[24])*rdx_x; 
  outPh[2] += 0.8660254037844386*(flux_n[59]+flux_n[58]+flux_n[57]+flux_n[56])*rdx_y; 
  outPh[3] += (0.8660254037844386*(flux_n[59]+flux_n[58])-0.8660254037844386*(flux_n[57]+flux_n[56]))*rdx_y+(0.8660254037844386*flux_n[27]-0.8660254037844386*flux_n[26]+0.8660254037844386*flux_n[25]-0.8660254037844386*flux_n[24])*rdx_x; 

  outPs[1] += 0.8660254037844386*(flux_n[31]+flux_n[30]+flux_n[29]+flux_n[28])*rdx_x; 
  outPs[2] += 0.8660254037844386*(flux_n[63]+flux_n[62]+flux_n[61]+flux_n[60])*rdx_y; 
  outPs[3] += (0.8660254037844386*(flux_n[63]+flux_n[62])-0.8660254037844386*(flux_n[61]+flux_n[60]))*rdx_y+(0.8660254037844386*flux_n[31]-0.8660254037844386*flux_n[30]+0.8660254037844386*flux_n[29]-0.8660254037844386*flux_n[28])*rdx_x; 

} 
