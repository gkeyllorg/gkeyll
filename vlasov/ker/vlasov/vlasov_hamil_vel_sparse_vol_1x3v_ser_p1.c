#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_hamil_vel_sparse_vol_1x3v_ser_p1(const double *w, const double *dxv, const double *vmap,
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
  out[1] += (2.371708245126284*f[2]*hamil[7]+1.060660171779821*f[0]*hamil[1])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[5] += (2.1213203435596424*hamil[7]*f[11]+2.371708245126284*f[0]*hamil[7]+1.060660171779821*hamil[1]*f[2])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[6] += (2.371708245126284*f[7]*hamil[7]+1.060660171779821*hamil[1]*f[3])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[8] += (2.371708245126284*hamil[7]*f[9]+1.060660171779821*hamil[1]*f[4])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[14] += (2.1213203435596424*hamil[7]*f[19]+2.371708245126284*f[3]*hamil[7]+1.060660171779821*hamil[1]*f[7])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[15] += (2.1213203435596424*hamil[7]*f[22]+1.060660171779821*hamil[1]*f[9]+2.371708245126284*f[4]*hamil[7])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[16] += (2.371708245126284*hamil[7]*f[17]+1.060660171779821*hamil[1]*f[10])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[18] += (1.060660171779821*hamil[1]*f[11]+2.1213203435596424*f[2]*hamil[7])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[20] += (2.371708245126284*hamil[7]*f[21]+1.060660171779821*hamil[1]*f[12])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[24] += (2.371708245126284*hamil[7]*f[25]+1.060660171779821*hamil[1]*f[13])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[27] += (2.1213203435596424*hamil[7]*f[31]+1.060660171779821*hamil[1]*f[17]+2.371708245126284*hamil[7]*f[10])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[28] += (1.060660171779821*hamil[1]*f[19]+2.1213203435596424*f[7]*hamil[7])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[29] += (1.060660171779821*hamil[1]*f[21]+2.371708245126284*hamil[7]*f[12])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[30] += (1.060660171779821*hamil[1]*f[22]+2.1213203435596424*hamil[7]*f[9])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[32] += (2.371708245126284*hamil[7]*f[33]+1.060660171779821*hamil[1]*f[23])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[34] += (1.060660171779821*hamil[1]*f[25]+2.371708245126284*hamil[7]*f[13])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[35] += (2.371708245126284*hamil[7]*f[36]+1.060660171779821*hamil[1]*f[26])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[37] += (1.060660171779821*hamil[1]*f[31]+2.1213203435596424*hamil[7]*f[17])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[38] += (1.060660171779821*hamil[1]*f[33]+2.371708245126284*hamil[7]*f[23])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 
  out[39] += (1.060660171779821*hamil[1]*f[36]+2.371708245126284*hamil[7]*f[26])*dv10*dx10*jacob_cx_inv*jacob_vx_inv; 

} 
