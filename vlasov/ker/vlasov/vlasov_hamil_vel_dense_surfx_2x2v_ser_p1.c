#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH double vlasov_hamil_vel_dense_surfx_2x2v_ser_p1(const double *w, const double *dxv,
  const double *jacob_pos_l, const double *jacob_pos_c, const double *jacob_pos_r, const double *jacob_vel,
  const double *poisson_tensor_conf, const double *hamil,
  const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[2]; 
  double wv = w[2]; 

  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 
  const double *jacob_cx_l = &jacob_pos_l[0]; 
  const double *jacob_cx_c = &jacob_pos_c[0]; 
  const double *jacob_cx_r = &jacob_pos_r[0]; 
  const double jacob_cx_l_inv = 1.0/jacob_cx_l[0]; 
  const double jacob_cx_c_inv = 1.0/jacob_cx_c[0]; 
  const double jacob_cx_r_inv = 1.0/jacob_cx_r[0]; 
  double fUpwind_r[16] = {0.0}; 
  double fUpwind_l[16] = {0.0}; 
  double Ghat_r[16] = {0.0}; 
  double Ghat_l[16] = {0.0}; 
  if (wv>0) { 

  fUpwind_r[0] = (1.224744871391589*fc[1]+0.7071067811865475*fc[0])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[1] = (1.224744871391589*fc[5]+0.7071067811865475*fc[2])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[2] = (1.224744871391589*fc[6]+0.7071067811865475*fc[3])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[3] = (1.224744871391589*fc[8]+0.7071067811865475*fc[4])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[4] = (1.224744871391589*fc[13]+0.7071067811865475*fc[7])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[5] = (1.224744871391589*fc[14]+0.7071067811865475*fc[9])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[6] = (1.224744871391589*fc[15]+0.7071067811865475*fc[10])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[7] = (1.224744871391589*fc[17]+0.7071067811865475*fc[11])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[8] = (1.224744871391589*fc[20]+0.7071067811865475*fc[12])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[9] = (1.224744871391589*fc[23]+0.7071067811865475*fc[16])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[10] = (1.224744871391589*fc[24]+0.7071067811865475*fc[18])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[11] = (1.224744871391589*fc[25]+0.7071067811865475*fc[19])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[12] = (1.224744871391589*fc[27]+0.7071067811865475*fc[21])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[13] = (1.224744871391589*fc[28]+0.7071067811865475*fc[22])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[14] = (1.224744871391589*fc[30]+0.7071067811865475*fc[26])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_r[15] = (1.224744871391589*fc[31]+0.7071067811865475*fc[29])*jacob_cx_c_inv*jacob_vx_inv; 

  fUpwind_l[0] = (1.224744871391589*fl[1]+0.7071067811865475*fl[0])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[1] = (1.224744871391589*fl[5]+0.7071067811865475*fl[2])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[2] = (1.224744871391589*fl[6]+0.7071067811865475*fl[3])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[3] = (1.224744871391589*fl[8]+0.7071067811865475*fl[4])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[4] = (1.224744871391589*fl[13]+0.7071067811865475*fl[7])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[5] = (1.224744871391589*fl[14]+0.7071067811865475*fl[9])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[6] = (1.224744871391589*fl[15]+0.7071067811865475*fl[10])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[7] = (1.224744871391589*fl[17]+0.7071067811865475*fl[11])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[8] = (1.224744871391589*fl[20]+0.7071067811865475*fl[12])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[9] = (1.224744871391589*fl[23]+0.7071067811865475*fl[16])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[10] = (1.224744871391589*fl[24]+0.7071067811865475*fl[18])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[11] = (1.224744871391589*fl[25]+0.7071067811865475*fl[19])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[12] = (1.224744871391589*fl[27]+0.7071067811865475*fl[21])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[13] = (1.224744871391589*fl[28]+0.7071067811865475*fl[22])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[14] = (1.224744871391589*fl[30]+0.7071067811865475*fl[26])*jacob_cx_l_inv*jacob_vx_inv; 
  fUpwind_l[15] = (1.224744871391589*fl[31]+0.7071067811865475*fl[29])*jacob_cx_l_inv*jacob_vx_inv; 

  } else { 

  fUpwind_r[0] = (0.7071067811865475*fr[0]-1.224744871391589*fr[1])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[1] = (0.7071067811865475*fr[2]-1.224744871391589*fr[5])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[2] = (0.7071067811865475*fr[3]-1.224744871391589*fr[6])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[3] = (0.7071067811865475*fr[4]-1.224744871391589*fr[8])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[4] = (0.7071067811865475*fr[7]-1.224744871391589*fr[13])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[5] = (0.7071067811865475*fr[9]-1.224744871391589*fr[14])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[6] = (0.7071067811865475*fr[10]-1.224744871391589*fr[15])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[7] = (0.7071067811865475*fr[11]-1.224744871391589*fr[17])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[8] = (0.7071067811865475*fr[12]-1.224744871391589*fr[20])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[9] = (0.7071067811865475*fr[16]-1.224744871391589*fr[23])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[10] = (0.7071067811865475*fr[18]-1.224744871391589*fr[24])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[11] = (0.7071067811865475*fr[19]-1.224744871391589*fr[25])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[12] = (0.7071067811865475*fr[21]-1.224744871391589*fr[27])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[13] = (0.7071067811865475*fr[22]-1.224744871391589*fr[28])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[14] = (0.7071067811865475*fr[26]-1.224744871391589*fr[30])*jacob_cx_r_inv*jacob_vx_inv; 
  fUpwind_r[15] = (0.7071067811865475*fr[29]-1.224744871391589*fr[31])*jacob_cx_r_inv*jacob_vx_inv; 

  fUpwind_l[0] = (0.7071067811865475*fc[0]-1.224744871391589*fc[1])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[1] = (0.7071067811865475*fc[2]-1.224744871391589*fc[5])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[2] = (0.7071067811865475*fc[3]-1.224744871391589*fc[6])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[3] = (0.7071067811865475*fc[4]-1.224744871391589*fc[8])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[4] = (0.7071067811865475*fc[7]-1.224744871391589*fc[13])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[5] = (0.7071067811865475*fc[9]-1.224744871391589*fc[14])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[6] = (0.7071067811865475*fc[10]-1.224744871391589*fc[15])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[7] = (0.7071067811865475*fc[11]-1.224744871391589*fc[17])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[8] = (0.7071067811865475*fc[12]-1.224744871391589*fc[20])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[9] = (0.7071067811865475*fc[16]-1.224744871391589*fc[23])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[10] = (0.7071067811865475*fc[18]-1.224744871391589*fc[24])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[11] = (0.7071067811865475*fc[19]-1.224744871391589*fc[25])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[12] = (0.7071067811865475*fc[21]-1.224744871391589*fc[27])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[13] = (0.7071067811865475*fc[22]-1.224744871391589*fc[28])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[14] = (0.7071067811865475*fc[26]-1.224744871391589*fc[30])*jacob_cx_c_inv*jacob_vx_inv; 
  fUpwind_l[15] = (0.7071067811865475*fc[29]-1.224744871391589*fc[31])*jacob_cx_c_inv*jacob_vx_inv; 

  } 
  Ghat_l[0] = 0.8660254037844387*hamil[7]*fUpwind_l[8]+1.9364916731037085*(fUpwind_l[6]*hamil[6]+fUpwind_l[2]*hamil[4])+0.8660254037844386*(fUpwind_l[3]*hamil[3]+fUpwind_l[0]*hamil[1]); 
  Ghat_l[1] = 0.8660254037844386*hamil[7]*fUpwind_l[12]+1.9364916731037085*hamil[6]*fUpwind_l[9]+0.8660254037844386*hamil[3]*fUpwind_l[5]+1.9364916731037085*fUpwind_l[4]*hamil[4]+0.8660254037844386*fUpwind_l[1]*hamil[1]; 
  Ghat_l[2] = 0.8660254037844386*hamil[7]*fUpwind_l[13]+1.7320508075688772*(hamil[6]*fUpwind_l[11]+hamil[4]*fUpwind_l[7])+1.9364916731037085*fUpwind_l[3]*hamil[6]+0.8660254037844386*hamil[3]*fUpwind_l[6]+1.9364916731037085*fUpwind_l[0]*hamil[4]+0.8660254037844386*hamil[1]*fUpwind_l[2]; 
  Ghat_l[3] = 1.7320508075688772*hamil[6]*fUpwind_l[13]+0.7745966692414833*hamil[3]*fUpwind_l[8]+0.7745966692414834*fUpwind_l[3]*hamil[7]+1.9364916731037085*(fUpwind_l[2]*hamil[6]+hamil[4]*fUpwind_l[6])+0.8660254037844386*(fUpwind_l[0]*hamil[3]+hamil[1]*fUpwind_l[3]); 
  Ghat_l[4] = 0.8660254037844387*hamil[7]*fUpwind_l[15]+1.7320508075688774*(hamil[6]*fUpwind_l[14]+hamil[4]*fUpwind_l[10])+0.8660254037844386*hamil[3]*fUpwind_l[9]+1.9364916731037085*(fUpwind_l[5]*hamil[6]+fUpwind_l[1]*hamil[4])+0.8660254037844386*hamil[1]*fUpwind_l[4]; 
  Ghat_l[5] = 1.7320508075688774*hamil[6]*fUpwind_l[15]+0.7745966692414834*hamil[3]*fUpwind_l[12]+1.9364916731037085*hamil[4]*fUpwind_l[9]+0.7745966692414834*fUpwind_l[5]*hamil[7]+1.9364916731037085*fUpwind_l[4]*hamil[6]+0.8660254037844386*(hamil[1]*fUpwind_l[5]+fUpwind_l[1]*hamil[3]); 
  Ghat_l[6] = 0.7745966692414834*hamil[3]*fUpwind_l[13]+1.7320508075688774*(hamil[4]*fUpwind_l[11]+hamil[6]*fUpwind_l[8])+0.7745966692414834*fUpwind_l[6]*hamil[7]+hamil[6]*(1.7320508075688774*fUpwind_l[7]+1.9364916731037085*fUpwind_l[0])+0.8660254037844386*hamil[1]*fUpwind_l[6]+1.9364916731037085*fUpwind_l[3]*hamil[4]+0.8660254037844386*fUpwind_l[2]*hamil[3]; 
  Ghat_l[7] = 0.8660254037844387*hamil[3]*fUpwind_l[11]+0.8660254037844386*hamil[1]*fUpwind_l[7]+1.7320508075688774*fUpwind_l[6]*hamil[6]+1.7320508075688772*fUpwind_l[2]*hamil[4]; 
  Ghat_l[8] = 1.9364916731037085*hamil[4]*fUpwind_l[13]+(0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[8]+0.8660254037844387*fUpwind_l[0]*hamil[7]+1.7320508075688774*fUpwind_l[6]*hamil[6]+0.7745966692414833*fUpwind_l[3]*hamil[3]; 
  Ghat_l[9] = 0.7745966692414833*hamil[3]*fUpwind_l[15]+1.7320508075688772*(hamil[4]*fUpwind_l[14]+hamil[6]*(fUpwind_l[12]+fUpwind_l[10]))+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[9]+1.9364916731037085*(fUpwind_l[1]*hamil[6]+hamil[4]*fUpwind_l[5])+0.8660254037844386*hamil[3]*fUpwind_l[4]; 
  Ghat_l[10] = 0.8660254037844387*hamil[3]*fUpwind_l[14]+0.8660254037844386*hamil[1]*fUpwind_l[10]+1.7320508075688772*hamil[6]*fUpwind_l[9]+1.7320508075688774*fUpwind_l[4]*hamil[4]; 
  Ghat_l[11] = 1.5491933384829668*hamil[6]*fUpwind_l[13]+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[11]+0.8660254037844387*hamil[3]*fUpwind_l[7]+1.7320508075688772*fUpwind_l[2]*hamil[6]+1.7320508075688774*hamil[4]*fUpwind_l[6]; 
  Ghat_l[12] = 1.9364916731037085*hamil[4]*fUpwind_l[15]+(0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[12]+1.7320508075688772*hamil[6]*fUpwind_l[9]+0.8660254037844386*fUpwind_l[1]*hamil[7]+0.7745966692414834*hamil[3]*fUpwind_l[5]; 
  Ghat_l[13] = (0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[13]+1.5491933384829668*hamil[6]*fUpwind_l[11]+1.9364916731037085*hamil[4]*fUpwind_l[8]+0.8660254037844386*fUpwind_l[2]*hamil[7]+1.7320508075688772*fUpwind_l[3]*hamil[6]+0.7745966692414834*hamil[3]*fUpwind_l[6]; 
  Ghat_l[14] = 1.5491933384829668*hamil[6]*fUpwind_l[15]+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[14]+0.8660254037844387*hamil[3]*fUpwind_l[10]+1.7320508075688772*hamil[4]*fUpwind_l[9]+1.7320508075688774*fUpwind_l[4]*hamil[6]; 
  Ghat_l[15] = (0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_l[15]+1.5491933384829668*hamil[6]*fUpwind_l[14]+1.9364916731037085*hamil[4]*fUpwind_l[12]+0.7745966692414833*hamil[3]*fUpwind_l[9]+0.8660254037844387*fUpwind_l[4]*hamil[7]+1.7320508075688774*fUpwind_l[5]*hamil[6]; 

  Ghat_r[0] = 0.8660254037844387*hamil[7]*fUpwind_r[8]+1.9364916731037085*(fUpwind_r[6]*hamil[6]+fUpwind_r[2]*hamil[4])+0.8660254037844386*(fUpwind_r[3]*hamil[3]+fUpwind_r[0]*hamil[1]); 
  Ghat_r[1] = 0.8660254037844386*hamil[7]*fUpwind_r[12]+1.9364916731037085*hamil[6]*fUpwind_r[9]+0.8660254037844386*hamil[3]*fUpwind_r[5]+1.9364916731037085*fUpwind_r[4]*hamil[4]+0.8660254037844386*fUpwind_r[1]*hamil[1]; 
  Ghat_r[2] = 0.8660254037844386*hamil[7]*fUpwind_r[13]+1.7320508075688772*(hamil[6]*fUpwind_r[11]+hamil[4]*fUpwind_r[7])+1.9364916731037085*fUpwind_r[3]*hamil[6]+0.8660254037844386*hamil[3]*fUpwind_r[6]+1.9364916731037085*fUpwind_r[0]*hamil[4]+0.8660254037844386*hamil[1]*fUpwind_r[2]; 
  Ghat_r[3] = 1.7320508075688772*hamil[6]*fUpwind_r[13]+0.7745966692414833*hamil[3]*fUpwind_r[8]+0.7745966692414834*fUpwind_r[3]*hamil[7]+1.9364916731037085*(fUpwind_r[2]*hamil[6]+hamil[4]*fUpwind_r[6])+0.8660254037844386*(fUpwind_r[0]*hamil[3]+hamil[1]*fUpwind_r[3]); 
  Ghat_r[4] = 0.8660254037844387*hamil[7]*fUpwind_r[15]+1.7320508075688774*(hamil[6]*fUpwind_r[14]+hamil[4]*fUpwind_r[10])+0.8660254037844386*hamil[3]*fUpwind_r[9]+1.9364916731037085*(fUpwind_r[5]*hamil[6]+fUpwind_r[1]*hamil[4])+0.8660254037844386*hamil[1]*fUpwind_r[4]; 
  Ghat_r[5] = 1.7320508075688774*hamil[6]*fUpwind_r[15]+0.7745966692414834*hamil[3]*fUpwind_r[12]+1.9364916731037085*hamil[4]*fUpwind_r[9]+0.7745966692414834*fUpwind_r[5]*hamil[7]+1.9364916731037085*fUpwind_r[4]*hamil[6]+0.8660254037844386*(hamil[1]*fUpwind_r[5]+fUpwind_r[1]*hamil[3]); 
  Ghat_r[6] = 0.7745966692414834*hamil[3]*fUpwind_r[13]+1.7320508075688774*(hamil[4]*fUpwind_r[11]+hamil[6]*fUpwind_r[8])+0.7745966692414834*fUpwind_r[6]*hamil[7]+hamil[6]*(1.7320508075688774*fUpwind_r[7]+1.9364916731037085*fUpwind_r[0])+0.8660254037844386*hamil[1]*fUpwind_r[6]+1.9364916731037085*fUpwind_r[3]*hamil[4]+0.8660254037844386*fUpwind_r[2]*hamil[3]; 
  Ghat_r[7] = 0.8660254037844387*hamil[3]*fUpwind_r[11]+0.8660254037844386*hamil[1]*fUpwind_r[7]+1.7320508075688774*fUpwind_r[6]*hamil[6]+1.7320508075688772*fUpwind_r[2]*hamil[4]; 
  Ghat_r[8] = 1.9364916731037085*hamil[4]*fUpwind_r[13]+(0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[8]+0.8660254037844387*fUpwind_r[0]*hamil[7]+1.7320508075688774*fUpwind_r[6]*hamil[6]+0.7745966692414833*fUpwind_r[3]*hamil[3]; 
  Ghat_r[9] = 0.7745966692414833*hamil[3]*fUpwind_r[15]+1.7320508075688772*(hamil[4]*fUpwind_r[14]+hamil[6]*(fUpwind_r[12]+fUpwind_r[10]))+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[9]+1.9364916731037085*(fUpwind_r[1]*hamil[6]+hamil[4]*fUpwind_r[5])+0.8660254037844386*hamil[3]*fUpwind_r[4]; 
  Ghat_r[10] = 0.8660254037844387*hamil[3]*fUpwind_r[14]+0.8660254037844386*hamil[1]*fUpwind_r[10]+1.7320508075688772*hamil[6]*fUpwind_r[9]+1.7320508075688774*fUpwind_r[4]*hamil[4]; 
  Ghat_r[11] = 1.5491933384829668*hamil[6]*fUpwind_r[13]+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[11]+0.8660254037844387*hamil[3]*fUpwind_r[7]+1.7320508075688772*fUpwind_r[2]*hamil[6]+1.7320508075688774*hamil[4]*fUpwind_r[6]; 
  Ghat_r[12] = 1.9364916731037085*hamil[4]*fUpwind_r[15]+(0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[12]+1.7320508075688772*hamil[6]*fUpwind_r[9]+0.8660254037844386*fUpwind_r[1]*hamil[7]+0.7745966692414834*hamil[3]*fUpwind_r[5]; 
  Ghat_r[13] = (0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[13]+1.5491933384829668*hamil[6]*fUpwind_r[11]+1.9364916731037085*hamil[4]*fUpwind_r[8]+0.8660254037844386*fUpwind_r[2]*hamil[7]+1.7320508075688772*fUpwind_r[3]*hamil[6]+0.7745966692414834*hamil[3]*fUpwind_r[6]; 
  Ghat_r[14] = 1.5491933384829668*hamil[6]*fUpwind_r[15]+(0.7745966692414834*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[14]+0.8660254037844387*hamil[3]*fUpwind_r[10]+1.7320508075688772*hamil[4]*fUpwind_r[9]+1.7320508075688774*fUpwind_r[4]*hamil[6]; 
  Ghat_r[15] = (0.5532833351724881*hamil[7]+0.8660254037844386*hamil[1])*fUpwind_r[15]+1.5491933384829668*hamil[6]*fUpwind_r[14]+1.9364916731037085*hamil[4]*fUpwind_r[12]+0.7745966692414833*hamil[3]*fUpwind_r[9]+0.8660254037844387*fUpwind_r[4]*hamil[7]+1.7320508075688774*fUpwind_r[5]*hamil[6]; 

  out[0] += (0.7071067811865475*Ghat_l[0]-0.7071067811865475*Ghat_r[0])*dv10*dx10; 
  out[1] += -(1.224744871391589*(Ghat_r[0]+Ghat_l[0])*dv10*dx10); 
  out[2] += (0.7071067811865475*Ghat_l[1]-0.7071067811865475*Ghat_r[1])*dv10*dx10; 
  out[3] += (0.7071067811865475*Ghat_l[2]-0.7071067811865475*Ghat_r[2])*dv10*dx10; 
  out[4] += (0.7071067811865475*Ghat_l[3]-0.7071067811865475*Ghat_r[3])*dv10*dx10; 
  out[5] += -(1.224744871391589*(Ghat_r[1]+Ghat_l[1])*dv10*dx10); 
  out[6] += -(1.224744871391589*(Ghat_r[2]+Ghat_l[2])*dv10*dx10); 
  out[7] += (0.7071067811865475*Ghat_l[4]-0.7071067811865475*Ghat_r[4])*dv10*dx10; 
  out[8] += -(1.224744871391589*(Ghat_r[3]+Ghat_l[3])*dv10*dx10); 
  out[9] += (0.7071067811865475*Ghat_l[5]-0.7071067811865475*Ghat_r[5])*dv10*dx10; 
  out[10] += (0.7071067811865475*Ghat_l[6]-0.7071067811865475*Ghat_r[6])*dv10*dx10; 
  out[11] += (0.7071067811865475*Ghat_l[7]-0.7071067811865475*Ghat_r[7])*dv10*dx10; 
  out[12] += (0.7071067811865475*Ghat_l[8]-0.7071067811865475*Ghat_r[8])*dv10*dx10; 
  out[13] += -(1.224744871391589*(Ghat_r[4]+Ghat_l[4])*dv10*dx10); 
  out[14] += -(1.224744871391589*(Ghat_r[5]+Ghat_l[5])*dv10*dx10); 
  out[15] += -(1.224744871391589*(Ghat_r[6]+Ghat_l[6])*dv10*dx10); 
  out[16] += (0.7071067811865475*Ghat_l[9]-0.7071067811865475*Ghat_r[9])*dv10*dx10; 
  out[17] += -(1.224744871391589*(Ghat_r[7]+Ghat_l[7])*dv10*dx10); 
  out[18] += (0.7071067811865475*Ghat_l[10]-0.7071067811865475*Ghat_r[10])*dv10*dx10; 
  out[19] += (0.7071067811865475*Ghat_l[11]-0.7071067811865475*Ghat_r[11])*dv10*dx10; 
  out[20] += -(1.224744871391589*(Ghat_r[8]+Ghat_l[8])*dv10*dx10); 
  out[21] += (0.7071067811865475*Ghat_l[12]-0.7071067811865475*Ghat_r[12])*dv10*dx10; 
  out[22] += (0.7071067811865475*Ghat_l[13]-0.7071067811865475*Ghat_r[13])*dv10*dx10; 
  out[23] += -(1.224744871391589*(Ghat_r[9]+Ghat_l[9])*dv10*dx10); 
  out[24] += -(1.224744871391589*(Ghat_r[10]+Ghat_l[10])*dv10*dx10); 
  out[25] += -(1.224744871391589*(Ghat_r[11]+Ghat_l[11])*dv10*dx10); 
  out[26] += (0.7071067811865475*Ghat_l[14]-0.7071067811865475*Ghat_r[14])*dv10*dx10; 
  out[27] += -(1.224744871391589*(Ghat_r[12]+Ghat_l[12])*dv10*dx10); 
  out[28] += -(1.224744871391589*(Ghat_r[13]+Ghat_l[13])*dv10*dx10); 
  out[29] += (0.7071067811865475*Ghat_l[15]-0.7071067811865475*Ghat_r[15])*dv10*dx10; 
  out[30] += -(1.224744871391589*(Ghat_r[14]+Ghat_l[14])*dv10*dx10); 
  out[31] += -(1.224744871391589*(Ghat_r[15]+Ghat_l[15])*dv10*dx10); 

  return fabs(0.75*dv10*dx10*jacob_cx_c_inv*(1.7320508075688772*hamil[1]*jacob_vx_inv));

} 
