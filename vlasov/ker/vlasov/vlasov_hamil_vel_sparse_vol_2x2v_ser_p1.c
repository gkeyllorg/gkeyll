#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_hamil_vel_sparse_vol_2x2v_ser_p1(const double *w, const double *dxv, const double *vmap,
  const double *jacob_pos, const double *jacob_vel, const double *poisson_tensor_conf, const double *hamil,
  const double *f,
  const double *f_no_J, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[2]; 
  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 
  const double *jacob_cx = &jacob_pos[0]; 
  const double jacob_cx_inv = 1.0/jacob_cx[0]; 
  out[1] += (3.3541019662496847*f[3]*hamil[4]+1.5*f[0]*hamil[1])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[5] += (3.3541019662496847*hamil[4]*f[7]+1.5*hamil[1]*f[2])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[6] += (3.0*hamil[4]*f[11]+3.3541019662496847*f[0]*hamil[4]+1.5*hamil[1]*f[3])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[8] += (3.3541019662496847*hamil[4]*f[10]+1.5*hamil[1]*f[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[13] += (3.0*hamil[4]*f[18]+1.5*hamil[1]*f[7]+3.3541019662496847*f[2]*hamil[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[14] += (3.3541019662496847*hamil[4]*f[16]+1.5*hamil[1]*f[9])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[15] += (3.0*hamil[4]*f[19]+1.5*hamil[1]*f[10]+3.3541019662496847*f[4]*hamil[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[17] += (1.5*hamil[1]*f[11]+3.0*f[3]*hamil[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[20] += (3.3541019662496847*hamil[4]*f[22]+1.5*hamil[1]*f[12])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[23] += (3.0*hamil[4]*f[26]+1.5*hamil[1]*f[16]+3.3541019662496847*hamil[4]*f[9])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[24] += (1.5*hamil[1]*f[18]+3.0*hamil[4]*f[7])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[25] += (1.5*hamil[1]*f[19]+3.0*hamil[4]*f[10])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[27] += (3.3541019662496847*hamil[4]*f[29]+1.5*hamil[1]*f[21])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[28] += (1.5*hamil[1]*f[22]+3.3541019662496847*hamil[4]*f[12])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[30] += (1.5*hamil[1]*f[26]+3.0*hamil[4]*f[16])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[31] += (1.5*hamil[1]*f[29]+3.3541019662496847*hamil[4]*f[21])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 

  double dx11 = 2.0/dxv[1]; 
  double dv11 = 2.0/dxv[3]; 
  const double *jacob_vy = &jacob_vel[3]; 
  const double jacob_vy_inv = 1.0/jacob_vy[0]; 
  const double *jacob_cy = &jacob_pos[2]; 
  const double jacob_cy_inv = 1.0/jacob_cy[0]; 
  out[2] += (3.3541019662496847*f[4]*hamil[5]+1.5*f[0]*hamil[2])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[5] += (3.3541019662496847*hamil[5]*f[8]+1.5*f[1]*hamil[2])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[7] += (3.3541019662496847*hamil[5]*f[10]+1.5*hamil[2]*f[3])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[9] += (3.0*hamil[5]*f[12]+3.3541019662496847*f[0]*hamil[5]+1.5*hamil[2]*f[4])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[13] += (3.3541019662496847*hamil[5]*f[15]+1.5*hamil[2]*f[6])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[14] += (3.0*hamil[5]*f[20]+1.5*hamil[2]*f[8]+3.3541019662496847*f[1]*hamil[5])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[16] += (3.0*hamil[5]*f[22]+1.5*hamil[2]*f[10]+3.3541019662496847*f[3]*hamil[5])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[18] += (3.3541019662496847*hamil[5]*f[19]+1.5*hamil[2]*f[11])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[21] += (1.5*hamil[2]*f[12]+3.0*f[4]*hamil[5])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[23] += (3.0*hamil[5]*f[28]+1.5*hamil[2]*f[15]+3.3541019662496847*hamil[5]*f[6])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[24] += (3.3541019662496847*hamil[5]*f[25]+1.5*hamil[2]*f[17])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[26] += (1.5*hamil[2]*f[19]+3.3541019662496847*hamil[5]*f[11])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[27] += (1.5*hamil[2]*f[20]+3.0*hamil[5]*f[8])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[29] += (1.5*hamil[2]*f[22]+3.0*hamil[5]*f[10])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[30] += (1.5*hamil[2]*f[25]+3.3541019662496847*hamil[5]*f[17])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 
  out[31] += (1.5*hamil[2]*f[28]+3.0*hamil[5]*f[15])*dv11*dx11*jacob_cy_inv*jacob_vy_inv; 

} 
