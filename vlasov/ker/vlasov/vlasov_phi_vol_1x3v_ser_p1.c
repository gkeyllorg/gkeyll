#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_phi_vol_1x3v_ser_p1(const double *w, const double *dxv,
  const double *jacob_pos, const double *jacob_vel, const double *phi, const double *f, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[1]; 
  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 
  const double *jacob_cx = &jacob_pos[0]; 
  const double jacob_cx_inv = 1.0/jacob_cx[0]; 
  out[2] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*f[0]*phi[1])); 
  out[5] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*f[1]*phi[1])); 
  out[7] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[3])); 
  out[9] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[4])); 
  out[11] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[2])); 
  out[14] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[6])); 
  out[15] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[8])); 
  out[17] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[10])); 
  out[18] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[5])); 
  out[19] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[7])); 
  out[21] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[12])); 
  out[22] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[9])); 
  out[25] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[13])); 
  out[27] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[16])); 
  out[28] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[14])); 
  out[29] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[20])); 
  out[30] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[15])); 
  out[31] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[17])); 
  out[33] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[23])); 
  out[34] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[24])); 
  out[36] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[26])); 
  out[37] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(4.743416490252569*phi[1]*f[27])); 
  out[38] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[32])); 
  out[39] += dv10*dx10*jacob_cx_inv*jacob_vx_inv*(-(2.1213203435596424*phi[1]*f[35])); 

} 
