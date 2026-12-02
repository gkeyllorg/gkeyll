#include <gkyl_vlasov_triad_nodal_kernels.h> 
GKYL_CU_DH void vlasov_triad_nodal_vel_dense_vol_1x1v_ser_p1(const double *w, const double *dxv, const double *vmap,
  const double *jacob_pos, const double *jacob_vel, const double *poisson_tensor_conf, const double *hamil, const double *f,
  const double *f_no_J, double* GKYL_RESTRICT out) 
{ 
  const double dx10 = 2.0/dxv[0]; 
  const double jacob_cx_inv = 1.0/jacob_pos[0]; 
  const double dv1[1] = {2.0/dxv[1]}; 
  const double dv10 = dv1[0]; 
  const double *vmap_vx = &vmap[0]; 
  const double jinv_vx = 1.0/jacob_vel[0]; 
  double tP_vx_0[9]; 
  tP_vx_0[3] = 1.224744871391589*dv10*jinv_vx; 
  tP_vx_0[7] = 2.7386127875258306*dv10*jinv_vx; 
  double tP_vx_1[9]; 
  tP_vx_1[4] = 1.224744871391589*dv10*jinv_vx; 
  tP_vx_1[6] = 2.7386127875258306*dv10*jinv_vx; 
  tP_vx_1[8] = 2.4494897427831783*dv10*jinv_vx; 
  double tP_vx_2[9]; 
  tP_vx_2[5] = 1.224744871391589*dv10*jinv_vx; 
  tP_vx_2[7] = 2.4494897427831783*dv10*jinv_vx; 
  double tQ_vx_1[9]; 
  tQ_vx_1[0] = 1.224744871391589*dv10*jinv_vx; 
  tQ_vx_1[4] = 1.224744871391589*dv10*jinv_vx; 
  tQ_vx_1[8] = 1.224744871391589*dv10*jinv_vx; 
  double tQ_vx_2[9]; 
  tQ_vx_2[1] = 2.7386127875258306*dv10*jinv_vx; 
  tQ_vx_2[3] = 2.7386127875258306*dv10*jinv_vx; 
  tQ_vx_2[5] = 2.4494897427831783*dv10*jinv_vx; 
  tQ_vx_2[7] = 2.4494897427831783*dv10*jinv_vx; 
  for (int q = 0; q < 2; ++q) { 
  const double s0 = ((q >> 0) & 1) ? 1.0 : -1.0; 
  double bcq[2]; 
  bcq[0] = 0.7071067811865475; 
  bcq[1] = 0.7071067811865475*s0; 
  double dbcq_x[2]; 
  dbcq_x[1] = 1.224744871391589; 
  double f_node[3] = {0.0}; 
  const double *pt_node = &poisson_tensor_conf[1*q]; 
  double U[3] = {0.0}; 
  f_node[0] = bcq[1]*f[1]+bcq[0]*f[0]; 
  f_node[1] = bcq[1]*f[3]+bcq[0]*f[2]; 
  f_node[2] = bcq[1]*f[5]+bcq[0]*f[4]; 
  out[0] += U[0]*bcq[0]; 
  out[1] += U[0]*bcq[1]; 
  out[2] += bcq[0]*U[1]; 
  out[3] += U[1]*bcq[1]; 
  out[4] += bcq[0]*U[2]; 
  out[5] += bcq[1]*U[2]; 
  double B[3] = {0.0}; 
  double M_Bx[9]; 
  M_Bx[0] = tQ_vx_1[0]*hamil[1]; 
  M_Bx[1] = tQ_vx_2[1]*hamil[2]; 
  M_Bx[3] = hamil[2]*tQ_vx_2[3]; 
  M_Bx[4] = hamil[1]*tQ_vx_1[4]; 
  M_Bx[5] = hamil[2]*tQ_vx_2[5]; 
  M_Bx[7] = hamil[2]*tQ_vx_2[7]; 
  M_Bx[8] = hamil[1]*tQ_vx_1[8]; 
  B[0] += M_Bx[1]*f_node[1]+M_Bx[0]*f_node[0]; 
  B[1] += f_node[2]*M_Bx[5]+f_node[1]*M_Bx[4]+f_node[0]*M_Bx[3]; 
  B[2] += f_node[2]*M_Bx[8]+f_node[1]*M_Bx[7]; 
  double wgt[2]; 
  wgt[1] = pt_node[0]*dbcq_x[1]*dx10*jacob_cx_inv; 
  out[1] += B[0]*wgt[1]; 
  out[3] += B[1]*wgt[1]; 
  out[5] += wgt[1]*B[2]; 
  } 
} 
