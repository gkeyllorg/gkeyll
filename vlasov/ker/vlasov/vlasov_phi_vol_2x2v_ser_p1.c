#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_phi_vol_2x2v_ser_p1(const double *w, const double *dxv,
  const double *jacob_pos, const double *jacob_vel, const double *phi, const double *f, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[2]; 
  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 
  const double *jacob_cx = &jacob_pos[0]; 
  const double jacob_cx_inv = 1.0/jacob_cx[0]; 
  out[3] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*f[2]*phi[3])-1.5*f[0]*phi[1]); 
  out[6] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[3]*f[5])-1.5*f[1]*phi[1]); 
  out[7] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*f[0]*phi[3])-1.5*phi[1]*f[2]); 
  out[10] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[3]*f[9])-1.5*phi[1]*f[4]); 
  out[11] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496847*phi[3]*f[7])-3.3541019662496847*phi[1]*f[3]); 
  out[13] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[1]*f[5])-1.5*f[1]*phi[3]); 
  out[15] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[3]*f[14])-1.5*phi[1]*f[8]); 
  out[16] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[1]*f[9])-1.5*phi[3]*f[4]); 
  out[17] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496843*phi[3]*f[13])-3.3541019662496843*phi[1]*f[6]); 
  out[18] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496843*phi[1]*f[7])-3.3541019662496843*f[3]*phi[3]); 
  out[19] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496843*phi[3]*f[16])-3.3541019662496843*phi[1]*f[10]); 
  out[22] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[3]*f[21])-1.5*phi[1]*f[12]); 
  out[23] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[1]*f[14])-1.5*phi[3]*f[8]); 
  out[24] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496847*phi[1]*f[13])-3.3541019662496847*phi[3]*f[6]); 
  out[25] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496847*phi[3]*f[23])-3.3541019662496847*phi[1]*f[15]); 
  out[26] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496847*phi[1]*f[16])-3.3541019662496847*phi[3]*f[10]); 
  out[28] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[3]*f[27])-1.5*phi[1]*f[20]); 
  out[29] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[1]*f[21])-1.5*phi[3]*f[12]); 
  out[30] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(3.3541019662496843*phi[1]*f[23])-3.3541019662496843*phi[3]*f[15]); 
  out[31] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(1.5*phi[1]*f[27])-1.5*phi[3]*f[20]); 

  double dx11 = 2.0/dxv[1]; 
  double dv11 = 2.0/dxv[3]; 
  const double *jacob_vy = &jacob_vel[3]; 
  const double jacob_vy_inv = 1.0/jacob_vy[0]; 
  const double *jacob_cy = &jacob_pos[2]; 
  const double jacob_cy_inv = 1.0/jacob_cy[0]; 
  out[4] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*f[1]*phi[3])-1.5*f[0]*phi[2]); 
  out[8] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*f[0]*phi[3])-1.5*f[1]*phi[2]); 
  out[9] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[3]*f[5])-1.5*f[2]*phi[2]); 
  out[10] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[3]*f[6])-1.5*phi[2]*f[3]); 
  out[12] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496847*phi[3]*f[8])-3.3541019662496847*phi[2]*f[4]); 
  out[14] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[2]*f[5])-1.5*f[2]*phi[3]); 
  out[15] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[2]*f[6])-1.5*f[3]*phi[3]); 
  out[16] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[3]*f[13])-1.5*phi[2]*f[7]); 
  out[19] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[3]*f[17])-1.5*phi[2]*f[11]); 
  out[20] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496843*phi[2]*f[8])-3.3541019662496843*phi[3]*f[4]); 
  out[21] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496843*phi[3]*f[14])-3.3541019662496843*phi[2]*f[9]); 
  out[22] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496843*phi[3]*f[15])-3.3541019662496843*phi[2]*f[10]); 
  out[23] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[2]*f[13])-1.5*phi[3]*f[7]); 
  out[25] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[2]*f[17])-1.5*phi[3]*f[11]); 
  out[26] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[3]*f[24])-1.5*phi[2]*f[18]); 
  out[27] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496847*phi[2]*f[14])-3.3541019662496847*phi[3]*f[9]); 
  out[28] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496847*phi[2]*f[15])-3.3541019662496847*phi[3]*f[10]); 
  out[29] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496847*phi[3]*f[23])-3.3541019662496847*phi[2]*f[16]); 
  out[30] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(1.5*phi[2]*f[24])-1.5*phi[3]*f[18]); 
  out[31] += dv11*dx11*jacob_cy_inv*jacob_vy_inv*(-(3.3541019662496843*phi[2]*f[23])-3.3541019662496843*phi[3]*f[16]); 

} 
