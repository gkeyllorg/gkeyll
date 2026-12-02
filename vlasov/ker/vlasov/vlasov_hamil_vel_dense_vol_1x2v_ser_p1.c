#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_hamil_vel_dense_vol_1x2v_ser_p1(const double *w, const double *dxv, const double *vmap,
  const double *jacob_pos, const double *jacob_vel, const double *poisson_tensor_conf, const double *hamil,
  const double *f,
  const double *f_no_J, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[1]; 
  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 
  const double *jacob_cx = &jacob_pos[0]; 
  const double jacob_cx_inv = 1.0/jacob_cx[0]; 
  out[1] += (1.5*hamil[7]*f[8]+3.3541019662496843*f[6]*hamil[6]+3.3541019662496847*f[2]*hamil[4]+1.5*f[3]*hamil[3]+1.5*f[0]*hamil[1])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[4] += (1.5*hamil[7]*f[13]+3.0*hamil[6]*f[11]+3.0*hamil[4]*f[7]+3.3541019662496843*f[3]*hamil[6]+1.5*hamil[3]*f[6]+3.3541019662496847*f[0]*hamil[4]+1.5*hamil[1]*f[2])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[5] += (3.0*hamil[6]*f[13]+1.3416407864998738*hamil[3]*f[8]+1.3416407864998738*f[3]*hamil[7]+3.3541019662496843*f[2]*hamil[6]+3.3541019662496847*hamil[4]*f[6]+1.5*f[0]*hamil[3]+1.5*hamil[1]*f[3])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[9] += (1.3416407864998738*hamil[3]*f[13]+3.0*hamil[4]*f[11]+3.0*hamil[6]*f[8]+1.3416407864998738*f[6]*hamil[7]+3.0*hamil[6]*f[7]+3.3541019662496843*f[0]*hamil[6]+1.5*hamil[1]*f[6]+3.3541019662496847*f[3]*hamil[4]+1.5*f[2]*hamil[3])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[10] += (1.5*hamil[3]*f[11]+1.5*hamil[1]*f[7]+3.0*f[6]*hamil[6]+3.0*f[2]*hamil[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[12] += (3.3541019662496847*hamil[4]*f[13]+0.9583148474999099*hamil[7]*f[8]+1.5*hamil[1]*f[8]+1.5*f[0]*hamil[7]+3.0*f[6]*hamil[6]+1.3416407864998738*f[3]*hamil[3])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[14] += (2.6832815729997477*hamil[6]*f[13]+1.3416407864998738*hamil[7]*f[11]+1.5*hamil[1]*f[11]+1.5*hamil[3]*f[7]+3.0*f[2]*hamil[6]+3.0*hamil[4]*f[6])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[15] += (0.9583148474999099*hamil[7]*f[13]+1.5*hamil[1]*f[13]+2.6832815729997477*hamil[6]*f[11]+3.3541019662496847*hamil[4]*f[8]+1.5*f[2]*hamil[7]+3.0*f[3]*hamil[6]+1.3416407864998738*hamil[3]*f[6])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 

} 
