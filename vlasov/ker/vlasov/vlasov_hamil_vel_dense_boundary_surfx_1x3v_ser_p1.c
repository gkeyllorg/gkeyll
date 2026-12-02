#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH double vlasov_hamil_vel_dense_boundary_surfx_1x3v_ser_p1(const double *w, const double *dxv,
  const double *jacob_pos_edge, const double *jacob_pos_skin, const double *jacob_vel,
  const double *poisson_tensor_conf, const double *hamil,
  const int edge, const double *fedge, const double *fskin, double* GKYL_RESTRICT out) 
{ 
  double dx10 = 2.0/dxv[0]; 
  double dv10 = 2.0/dxv[1]; 
  double wv = w[1]; 

  double fUpwind[20]; 
  double Ghat[20]; 

  const double *jacob_vx = &jacob_vel[0]; 
  const double jacob_vx_inv = 1.0/jacob_vx[0]; 

  const double *jacob_cx_edge = &jacob_pos_edge[0]; 
  const double *jacob_cx_skin = &jacob_pos_skin[0]; 
  const double jacob_cx_edge_inv = 1.0/jacob_cx_edge[0]; 
  const double jacob_cx_skin_inv = 1.0/jacob_cx_skin[0]; 

  if (edge == -1) { 

  if (wv>0) { 

  fUpwind[0] = (1.224744871391589*fskin[1]+0.7071067811865475*fskin[0])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[1] = (1.224744871391589*fskin[5]+0.7071067811865475*fskin[2])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[2] = (1.224744871391589*fskin[6]+0.7071067811865475*fskin[3])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[3] = (1.224744871391589*fskin[8]+0.7071067811865475*fskin[4])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[4] = (1.224744871391589*fskin[14]+0.7071067811865475*fskin[7])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[5] = (1.224744871391589*fskin[15]+0.7071067811865475*fskin[9])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[6] = (1.224744871391589*fskin[16]+0.7071067811865475*fskin[10])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[7] = (1.224744871391589*fskin[18]+0.7071067811865475*fskin[11])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[8] = (1.224744871391589*fskin[20]+0.7071067811865475*fskin[12])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[9] = (1.224744871391589*fskin[24]+0.7071067811865475*fskin[13])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[10] = (1.224744871391589*fskin[27]+0.7071067811865475*fskin[17])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[11] = (1.224744871391589*fskin[28]+0.7071067811865475*fskin[19])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[12] = (1.224744871391589*fskin[29]+0.7071067811865475*fskin[21])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[13] = (1.224744871391589*fskin[30]+0.7071067811865475*fskin[22])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[14] = (1.224744871391589*fskin[32]+0.7071067811865475*fskin[23])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[15] = (1.224744871391589*fskin[34]+0.7071067811865475*fskin[25])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[16] = (1.224744871391589*fskin[35]+0.7071067811865475*fskin[26])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[17] = (1.224744871391589*fskin[37]+0.7071067811865475*fskin[31])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[18] = (1.224744871391589*fskin[38]+0.7071067811865475*fskin[33])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[19] = (1.224744871391589*fskin[39]+0.7071067811865475*fskin[36])*jacob_cx_skin_inv*jacob_vx_inv; 

  } else { 

  fUpwind[0] = (0.7071067811865475*fedge[0]-1.224744871391589*fedge[1])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[1] = (0.7071067811865475*fedge[2]-1.224744871391589*fedge[5])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[2] = (0.7071067811865475*fedge[3]-1.224744871391589*fedge[6])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[3] = (0.7071067811865475*fedge[4]-1.224744871391589*fedge[8])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[4] = (0.7071067811865475*fedge[7]-1.224744871391589*fedge[14])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[5] = (0.7071067811865475*fedge[9]-1.224744871391589*fedge[15])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[6] = (0.7071067811865475*fedge[10]-1.224744871391589*fedge[16])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[7] = (0.7071067811865475*fedge[11]-1.224744871391589*fedge[18])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[8] = (0.7071067811865475*fedge[12]-1.224744871391589*fedge[20])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[9] = (0.7071067811865475*fedge[13]-1.224744871391589*fedge[24])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[10] = (0.7071067811865475*fedge[17]-1.224744871391589*fedge[27])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[11] = (0.7071067811865475*fedge[19]-1.224744871391589*fedge[28])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[12] = (0.7071067811865475*fedge[21]-1.224744871391589*fedge[29])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[13] = (0.7071067811865475*fedge[22]-1.224744871391589*fedge[30])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[14] = (0.7071067811865475*fedge[23]-1.224744871391589*fedge[32])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[15] = (0.7071067811865475*fedge[25]-1.224744871391589*fedge[34])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[16] = (0.7071067811865475*fedge[26]-1.224744871391589*fedge[35])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[17] = (0.7071067811865475*fedge[31]-1.224744871391589*fedge[37])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[18] = (0.7071067811865475*fedge[33]-1.224744871391589*fedge[38])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[19] = (0.7071067811865475*fedge[36]-1.224744871391589*fedge[39])*jacob_cx_edge_inv*jacob_vx_inv; 

  } 
  Ghat[0] = 0.6123724356957944*fUpwind[16]*hamil[19]+0.6123724356957944*fUpwind[14]*hamil[18]+1.369306393762915*fUpwind[10]*hamil[17]+0.6123724356957944*fUpwind[9]*hamil[15]+1.369306393762915*fUpwind[5]*hamil[13]+0.6123724356957944*fUpwind[8]*hamil[12]+1.369306393762915*fUpwind[4]*hamil[11]+0.6123724356957944*fUpwind[6]*hamil[10]+1.369306393762915*fUpwind[1]*hamil[7]+0.6123724356957944*fUpwind[3]*hamil[5]+0.6123724356957944*fUpwind[2]*hamil[4]+0.6123724356957944*fUpwind[0]*hamil[1]; 
  Ghat[1] = 0.6123724356957944*fUpwind[19]*hamil[19]+0.6123724356957944*fUpwind[18]*hamil[18]+1.224744871391589*fUpwind[17]*hamil[17]+1.369306393762915*fUpwind[6]*hamil[17]+0.6123724356957944*fUpwind[15]*hamil[15]+1.224744871391589*fUpwind[13]*hamil[13]+1.369306393762915*fUpwind[3]*hamil[13]+0.6123724356957944*fUpwind[12]*hamil[12]+1.224744871391589*fUpwind[11]*hamil[11]+1.369306393762915*fUpwind[2]*hamil[11]+0.6123724356957944*fUpwind[10]*hamil[10]+1.224744871391589*fUpwind[7]*hamil[7]+1.369306393762915*fUpwind[0]*hamil[7]+0.6123724356957944*fUpwind[5]*hamil[5]+0.6123724356957944*fUpwind[4]*hamil[4]+0.6123724356957944*fUpwind[1]*hamil[1]; 
  Ghat[2] = 0.6123724356957944*fUpwind[9]*hamil[19]+0.5477225575051661*fUpwind[6]*hamil[18]+1.224744871391589*hamil[17]*fUpwind[18]+1.369306393762915*fUpwind[5]*hamil[17]+0.6123724356957944*hamil[15]*fUpwind[16]+0.5477225575051661*hamil[10]*fUpwind[14]+1.369306393762915*fUpwind[10]*hamil[13]+0.5477225575051661*fUpwind[2]*hamil[12]+1.224744871391589*hamil[11]*fUpwind[12]+1.369306393762915*fUpwind[1]*hamil[11]+0.6123724356957944*fUpwind[3]*hamil[10]+0.5477225575051661*hamil[4]*fUpwind[8]+1.369306393762915*fUpwind[4]*hamil[7]+0.6123724356957944*hamil[5]*fUpwind[6]+0.6123724356957944*fUpwind[0]*hamil[4]+0.6123724356957944*hamil[1]*fUpwind[2]; 
  Ghat[3] = 0.5477225575051661*fUpwind[6]*hamil[19]+1.224744871391589*hamil[17]*fUpwind[19]+0.6123724356957944*fUpwind[8]*hamil[18]+1.369306393762915*fUpwind[4]*hamil[17]+0.5477225575051661*hamil[10]*fUpwind[16]+0.5477225575051661*fUpwind[3]*hamil[15]+1.224744871391589*hamil[13]*fUpwind[15]+0.6123724356957944*hamil[12]*fUpwind[14]+1.369306393762915*fUpwind[1]*hamil[13]+1.369306393762915*fUpwind[10]*hamil[11]+0.6123724356957944*fUpwind[2]*hamil[10]+0.5477225575051661*hamil[5]*fUpwind[9]+1.369306393762915*fUpwind[5]*hamil[7]+0.6123724356957944*hamil[4]*fUpwind[6]+0.6123724356957944*fUpwind[0]*hamil[5]+0.6123724356957944*hamil[1]*fUpwind[3]; 
  Ghat[4] = 0.6123724356957944*fUpwind[15]*hamil[19]+0.6123724356957944*hamil[15]*fUpwind[19]+0.5477225575051661*fUpwind[10]*hamil[18]+0.5477225575051661*hamil[10]*fUpwind[18]+1.224744871391589*fUpwind[14]*hamil[17]+1.224744871391589*fUpwind[13]*hamil[17]+1.369306393762915*fUpwind[3]*hamil[17]+1.224744871391589*hamil[13]*fUpwind[17]+1.369306393762915*fUpwind[6]*hamil[13]+0.5477225575051661*fUpwind[4]*hamil[12]+0.5477225575051661*hamil[4]*fUpwind[12]+1.224744871391589*fUpwind[8]*hamil[11]+1.224744871391589*fUpwind[7]*hamil[11]+1.369306393762915*fUpwind[0]*hamil[11]+1.224744871391589*hamil[7]*fUpwind[11]+0.6123724356957944*fUpwind[5]*hamil[10]+0.6123724356957944*hamil[5]*fUpwind[10]+1.369306393762915*fUpwind[2]*hamil[7]+0.6123724356957944*fUpwind[1]*hamil[4]+0.6123724356957944*hamil[1]*fUpwind[4]; 
  Ghat[5] = 0.5477225575051661*fUpwind[10]*hamil[19]+0.5477225575051661*hamil[10]*fUpwind[19]+0.6123724356957944*fUpwind[12]*hamil[18]+0.6123724356957944*hamil[12]*fUpwind[18]+1.224744871391589*fUpwind[16]*hamil[17]+1.224744871391589*fUpwind[11]*hamil[17]+1.369306393762915*fUpwind[2]*hamil[17]+1.224744871391589*hamil[11]*fUpwind[17]+0.5477225575051661*fUpwind[5]*hamil[15]+0.5477225575051661*hamil[5]*fUpwind[15]+1.224744871391589*fUpwind[9]*hamil[13]+1.224744871391589*fUpwind[7]*hamil[13]+1.369306393762915*fUpwind[0]*hamil[13]+1.224744871391589*hamil[7]*fUpwind[13]+1.369306393762915*fUpwind[6]*hamil[11]+0.6123724356957944*fUpwind[4]*hamil[10]+0.6123724356957944*hamil[4]*fUpwind[10]+1.369306393762915*fUpwind[3]*hamil[7]+0.6123724356957944*fUpwind[1]*hamil[5]+0.6123724356957944*hamil[1]*fUpwind[5]; 
  Ghat[6] = 0.4898979485566356*fUpwind[14]*hamil[19]+0.5477225575051661*fUpwind[3]*hamil[19]+1.224744871391589*hamil[13]*fUpwind[19]+0.4898979485566356*fUpwind[16]*hamil[18]+0.5477225575051661*fUpwind[2]*hamil[18]+1.224744871391589*hamil[11]*fUpwind[18]+1.224744871391589*fUpwind[15]*hamil[17]+1.224744871391589*fUpwind[12]*hamil[17]+1.369306393762915*fUpwind[1]*hamil[17]+0.5477225575051661*hamil[5]*fUpwind[16]+0.5477225575051661*fUpwind[6]*hamil[15]+0.5477225575051661*hamil[4]*fUpwind[14]+1.369306393762915*fUpwind[4]*hamil[13]+0.5477225575051661*fUpwind[6]*hamil[12]+1.369306393762915*fUpwind[5]*hamil[11]+0.5477225575051661*fUpwind[9]*hamil[10]+0.5477225575051661*fUpwind[8]*hamil[10]+0.6123724356957944*fUpwind[0]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[10]+0.6123724356957944*hamil[1]*fUpwind[6]+0.6123724356957944*fUpwind[2]*hamil[5]+0.6123724356957944*fUpwind[3]*hamil[4]; 
  Ghat[7] = 1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[10]*fUpwind[17]+1.224744871391589*fUpwind[5]*hamil[13]+0.6123724356957944*hamil[5]*fUpwind[13]+1.224744871391589*fUpwind[4]*hamil[11]+0.6123724356957944*hamil[4]*fUpwind[11]+1.224744871391589*fUpwind[1]*hamil[7]+0.6123724356957944*hamil[1]*fUpwind[7]; 
  Ghat[8] = 0.5477225575051661*fUpwind[16]*hamil[19]+0.39123039821797573*fUpwind[14]*hamil[18]+0.6123724356957944*fUpwind[3]*hamil[18]+1.369306393762915*hamil[13]*fUpwind[18]+1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[5]*fUpwind[14]+0.39123039821797573*fUpwind[8]*hamil[12]+0.6123724356957944*fUpwind[0]*hamil[12]+1.369306393762915*hamil[7]*fUpwind[12]+1.224744871391589*fUpwind[4]*hamil[11]+0.5477225575051661*fUpwind[6]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[8]+0.5477225575051661*fUpwind[2]*hamil[4]; 
  Ghat[9] = 0.39123039821797573*fUpwind[16]*hamil[19]+0.6123724356957944*fUpwind[2]*hamil[19]+1.369306393762915*hamil[11]*fUpwind[19]+0.5477225575051661*fUpwind[14]*hamil[18]+1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[4]*fUpwind[16]+0.39123039821797573*fUpwind[9]*hamil[15]+0.6123724356957944*fUpwind[0]*hamil[15]+1.369306393762915*hamil[7]*fUpwind[15]+1.224744871391589*fUpwind[5]*hamil[13]+0.5477225575051661*fUpwind[6]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[9]+0.5477225575051661*fUpwind[3]*hamil[5]; 
  Ghat[10] = 0.4898979485566357*fUpwind[18]*hamil[19]+0.5477225575051661*fUpwind[5]*hamil[19]+0.4898979485566357*hamil[18]*fUpwind[19]+0.5477225575051661*hamil[5]*fUpwind[19]+0.5477225575051661*fUpwind[4]*hamil[18]+0.5477225575051661*hamil[4]*fUpwind[18]+1.224744871391589*fUpwind[9]*hamil[17]+1.224744871391589*fUpwind[8]*hamil[17]+1.224744871391589*fUpwind[7]*hamil[17]+1.369306393762915*fUpwind[0]*hamil[17]+1.224744871391589*hamil[7]*fUpwind[17]+1.224744871391589*hamil[13]*fUpwind[16]+0.5477225575051661*fUpwind[10]*hamil[15]+0.5477225575051661*hamil[10]*fUpwind[15]+1.224744871391589*hamil[11]*fUpwind[14]+1.224744871391589*fUpwind[11]*hamil[13]+1.369306393762915*fUpwind[2]*hamil[13]+1.224744871391589*hamil[11]*fUpwind[13]+0.5477225575051661*fUpwind[10]*hamil[12]+0.5477225575051661*hamil[10]*fUpwind[12]+1.369306393762915*fUpwind[3]*hamil[11]+0.6123724356957944*fUpwind[1]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[10]+1.369306393762915*fUpwind[6]*hamil[7]+0.6123724356957944*fUpwind[4]*hamil[5]+0.6123724356957944*hamil[4]*fUpwind[5]; 
  Ghat[11] = 0.5477225575051661*fUpwind[17]*hamil[18]+1.0954451150103324*hamil[17]*fUpwind[18]+1.224744871391589*fUpwind[5]*hamil[17]+0.6123724356957944*hamil[5]*fUpwind[17]+1.224744871391589*fUpwind[10]*hamil[13]+0.6123724356957944*hamil[10]*fUpwind[13]+0.5477225575051661*fUpwind[11]*hamil[12]+1.0954451150103324*hamil[11]*fUpwind[12]+1.224744871391589*fUpwind[1]*hamil[11]+0.6123724356957944*hamil[1]*fUpwind[11]+1.224744871391589*fUpwind[4]*hamil[7]+0.6123724356957944*hamil[4]*fUpwind[7]; 
  Ghat[12] = 0.5477225575051661*fUpwind[19]*hamil[19]+0.39123039821797573*fUpwind[18]*hamil[18]+0.6123724356957944*fUpwind[5]*hamil[18]+0.6123724356957944*hamil[5]*fUpwind[18]+1.0954451150103324*fUpwind[17]*hamil[17]+1.224744871391589*fUpwind[6]*hamil[17]+1.369306393762915*hamil[13]*fUpwind[14]+0.39123039821797573*fUpwind[12]*hamil[12]+0.6123724356957944*fUpwind[1]*hamil[12]+0.6123724356957944*hamil[1]*fUpwind[12]+1.0954451150103324*fUpwind[11]*hamil[11]+1.224744871391589*fUpwind[2]*hamil[11]+0.5477225575051661*fUpwind[10]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[8]+0.5477225575051661*fUpwind[4]*hamil[4]; 
  Ghat[13] = 0.5477225575051661*fUpwind[17]*hamil[19]+1.0954451150103324*hamil[17]*fUpwind[19]+1.224744871391589*fUpwind[4]*hamil[17]+0.6123724356957944*hamil[4]*fUpwind[17]+0.5477225575051661*fUpwind[13]*hamil[15]+1.0954451150103324*hamil[13]*fUpwind[15]+1.224744871391589*fUpwind[1]*hamil[13]+0.6123724356957944*hamil[1]*fUpwind[13]+1.224744871391589*fUpwind[10]*hamil[11]+0.6123724356957944*hamil[10]*fUpwind[11]+1.224744871391589*fUpwind[5]*hamil[7]+0.6123724356957944*hamil[5]*fUpwind[7]; 
  Ghat[14] = 0.4898979485566356*fUpwind[6]*hamil[19]+1.0954451150103324*hamil[17]*fUpwind[19]+0.5477225575051661*fUpwind[9]*hamil[18]+0.39123039821797573*fUpwind[8]*hamil[18]+0.6123724356957944*fUpwind[0]*hamil[18]+1.369306393762915*hamil[7]*fUpwind[18]+1.224744871391589*fUpwind[4]*hamil[17]+0.4898979485566357*hamil[10]*fUpwind[16]+0.5477225575051661*fUpwind[14]*hamil[15]+0.39123039821797573*hamil[12]*fUpwind[14]+0.6123724356957944*hamil[1]*fUpwind[14]+1.369306393762915*fUpwind[12]*hamil[13]+0.6123724356957944*fUpwind[3]*hamil[12]+1.224744871391589*fUpwind[10]*hamil[11]+0.5477225575051661*fUpwind[2]*hamil[10]+0.6123724356957944*hamil[5]*fUpwind[8]+0.5477225575051661*hamil[4]*fUpwind[6]; 
  Ghat[15] = 0.39123039821797573*fUpwind[19]*hamil[19]+0.6123724356957944*fUpwind[4]*hamil[19]+0.6123724356957944*hamil[4]*fUpwind[19]+0.5477225575051661*fUpwind[18]*hamil[18]+1.0954451150103324*fUpwind[17]*hamil[17]+1.224744871391589*fUpwind[6]*hamil[17]+1.369306393762915*hamil[11]*fUpwind[16]+0.39123039821797573*fUpwind[15]*hamil[15]+0.6123724356957944*fUpwind[1]*hamil[15]+0.6123724356957944*hamil[1]*fUpwind[15]+1.0954451150103324*fUpwind[13]*hamil[13]+1.224744871391589*fUpwind[3]*hamil[13]+0.5477225575051661*fUpwind[10]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[9]+0.5477225575051661*fUpwind[5]*hamil[5]; 
  Ghat[16] = 0.39123039821797573*fUpwind[9]*hamil[19]+0.5477225575051661*fUpwind[8]*hamil[19]+0.6123724356957944*fUpwind[0]*hamil[19]+1.369306393762915*hamil[7]*fUpwind[19]+0.4898979485566356*fUpwind[6]*hamil[18]+1.0954451150103324*hamil[17]*fUpwind[18]+1.224744871391589*fUpwind[5]*hamil[17]+0.39123039821797573*hamil[15]*fUpwind[16]+0.5477225575051661*hamil[12]*fUpwind[16]+0.6123724356957944*hamil[1]*fUpwind[16]+0.6123724356957944*fUpwind[2]*hamil[15]+1.369306393762915*hamil[11]*fUpwind[15]+0.4898979485566357*hamil[10]*fUpwind[14]+1.224744871391589*fUpwind[10]*hamil[13]+0.5477225575051661*fUpwind[3]*hamil[10]+0.6123724356957944*hamil[4]*fUpwind[9]+0.5477225575051661*hamil[5]*fUpwind[6]; 
  Ghat[17] = 0.5477225575051661*fUpwind[13]*hamil[19]+1.0954451150103324*hamil[13]*fUpwind[19]+0.5477225575051661*fUpwind[11]*hamil[18]+1.0954451150103324*hamil[11]*fUpwind[18]+1.0954451150103324*fUpwind[15]*hamil[17]+1.0954451150103324*fUpwind[12]*hamil[17]+1.224744871391589*fUpwind[1]*hamil[17]+0.5477225575051661*hamil[15]*fUpwind[17]+0.5477225575051661*hamil[12]*fUpwind[17]+0.6123724356957944*hamil[1]*fUpwind[17]+1.224744871391589*fUpwind[4]*hamil[13]+0.6123724356957944*hamil[4]*fUpwind[13]+1.224744871391589*fUpwind[5]*hamil[11]+0.6123724356957944*hamil[5]*fUpwind[11]+0.6123724356957944*fUpwind[7]*hamil[10]+1.224744871391589*hamil[7]*fUpwind[10]; 
  Ghat[18] = 0.4898979485566357*fUpwind[10]*hamil[19]+0.4898979485566357*hamil[10]*fUpwind[19]+0.5477225575051661*fUpwind[15]*hamil[18]+0.39123039821797573*fUpwind[12]*hamil[18]+0.6123724356957944*fUpwind[1]*hamil[18]+0.5477225575051661*hamil[15]*fUpwind[18]+0.39123039821797573*hamil[12]*fUpwind[18]+0.6123724356957944*hamil[1]*fUpwind[18]+1.0954451150103324*fUpwind[16]*hamil[17]+1.0954451150103324*fUpwind[11]*hamil[17]+1.224744871391589*fUpwind[2]*hamil[17]+1.0954451150103324*hamil[11]*fUpwind[17]+1.369306393762915*hamil[7]*fUpwind[14]+1.369306393762915*fUpwind[8]*hamil[13]+0.6123724356957944*fUpwind[5]*hamil[12]+0.6123724356957944*hamil[5]*fUpwind[12]+1.224744871391589*fUpwind[6]*hamil[11]+0.5477225575051661*fUpwind[4]*hamil[10]+0.5477225575051661*hamil[4]*fUpwind[10]; 
  Ghat[19] = 0.39123039821797573*fUpwind[15]*hamil[19]+0.5477225575051661*fUpwind[12]*hamil[19]+0.6123724356957944*fUpwind[1]*hamil[19]+0.39123039821797573*hamil[15]*fUpwind[19]+0.5477225575051661*hamil[12]*fUpwind[19]+0.6123724356957944*hamil[1]*fUpwind[19]+0.4898979485566357*fUpwind[10]*hamil[18]+0.4898979485566357*hamil[10]*fUpwind[18]+1.0954451150103324*fUpwind[14]*hamil[17]+1.0954451150103324*fUpwind[13]*hamil[17]+1.224744871391589*fUpwind[3]*hamil[17]+1.0954451150103324*hamil[13]*fUpwind[17]+1.369306393762915*hamil[7]*fUpwind[16]+0.6123724356957944*fUpwind[4]*hamil[15]+0.6123724356957944*hamil[4]*fUpwind[15]+1.224744871391589*fUpwind[6]*hamil[13]+1.369306393762915*fUpwind[9]*hamil[11]+0.5477225575051661*fUpwind[5]*hamil[10]+0.5477225575051661*hamil[5]*fUpwind[10]; 

  out[0] += -(0.7071067811865475*Ghat[0]*dv10*dx10); 
  out[1] += -(1.224744871391589*Ghat[0]*dv10*dx10); 
  out[2] += -(0.7071067811865475*Ghat[1]*dv10*dx10); 
  out[3] += -(0.7071067811865475*Ghat[2]*dv10*dx10); 
  out[4] += -(0.7071067811865475*Ghat[3]*dv10*dx10); 
  out[5] += -(1.224744871391589*Ghat[1]*dv10*dx10); 
  out[6] += -(1.224744871391589*Ghat[2]*dv10*dx10); 
  out[7] += -(0.7071067811865475*Ghat[4]*dv10*dx10); 
  out[8] += -(1.224744871391589*Ghat[3]*dv10*dx10); 
  out[9] += -(0.7071067811865475*Ghat[5]*dv10*dx10); 
  out[10] += -(0.7071067811865475*Ghat[6]*dv10*dx10); 
  out[11] += -(0.7071067811865475*Ghat[7]*dv10*dx10); 
  out[12] += -(0.7071067811865475*Ghat[8]*dv10*dx10); 
  out[13] += -(0.7071067811865475*Ghat[9]*dv10*dx10); 
  out[14] += -(1.224744871391589*Ghat[4]*dv10*dx10); 
  out[15] += -(1.224744871391589*Ghat[5]*dv10*dx10); 
  out[16] += -(1.224744871391589*Ghat[6]*dv10*dx10); 
  out[17] += -(0.7071067811865475*Ghat[10]*dv10*dx10); 
  out[18] += -(1.224744871391589*Ghat[7]*dv10*dx10); 
  out[19] += -(0.7071067811865475*Ghat[11]*dv10*dx10); 
  out[20] += -(1.224744871391589*Ghat[8]*dv10*dx10); 
  out[21] += -(0.7071067811865475*Ghat[12]*dv10*dx10); 
  out[22] += -(0.7071067811865475*Ghat[13]*dv10*dx10); 
  out[23] += -(0.7071067811865475*Ghat[14]*dv10*dx10); 
  out[24] += -(1.224744871391589*Ghat[9]*dv10*dx10); 
  out[25] += -(0.7071067811865475*Ghat[15]*dv10*dx10); 
  out[26] += -(0.7071067811865475*Ghat[16]*dv10*dx10); 
  out[27] += -(1.224744871391589*Ghat[10]*dv10*dx10); 
  out[28] += -(1.224744871391589*Ghat[11]*dv10*dx10); 
  out[29] += -(1.224744871391589*Ghat[12]*dv10*dx10); 
  out[30] += -(1.224744871391589*Ghat[13]*dv10*dx10); 
  out[31] += -(0.7071067811865475*Ghat[17]*dv10*dx10); 
  out[32] += -(1.224744871391589*Ghat[14]*dv10*dx10); 
  out[33] += -(0.7071067811865475*Ghat[18]*dv10*dx10); 
  out[34] += -(1.224744871391589*Ghat[15]*dv10*dx10); 
  out[35] += -(1.224744871391589*Ghat[16]*dv10*dx10); 
  out[36] += -(0.7071067811865475*Ghat[19]*dv10*dx10); 
  out[37] += -(1.224744871391589*Ghat[17]*dv10*dx10); 
  out[38] += -(1.224744871391589*Ghat[18]*dv10*dx10); 
  out[39] += -(1.224744871391589*Ghat[19]*dv10*dx10); 

  } else { 

  if (wv>0) { 

  fUpwind[0] = (1.224744871391589*fedge[1]+0.7071067811865475*fedge[0])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[1] = (1.224744871391589*fedge[5]+0.7071067811865475*fedge[2])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[2] = (1.224744871391589*fedge[6]+0.7071067811865475*fedge[3])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[3] = (1.224744871391589*fedge[8]+0.7071067811865475*fedge[4])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[4] = (1.224744871391589*fedge[14]+0.7071067811865475*fedge[7])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[5] = (1.224744871391589*fedge[15]+0.7071067811865475*fedge[9])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[6] = (1.224744871391589*fedge[16]+0.7071067811865475*fedge[10])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[7] = (1.224744871391589*fedge[18]+0.7071067811865475*fedge[11])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[8] = (1.224744871391589*fedge[20]+0.7071067811865475*fedge[12])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[9] = (1.224744871391589*fedge[24]+0.7071067811865475*fedge[13])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[10] = (1.224744871391589*fedge[27]+0.7071067811865475*fedge[17])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[11] = (1.224744871391589*fedge[28]+0.7071067811865475*fedge[19])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[12] = (1.224744871391589*fedge[29]+0.7071067811865475*fedge[21])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[13] = (1.224744871391589*fedge[30]+0.7071067811865475*fedge[22])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[14] = (1.224744871391589*fedge[32]+0.7071067811865475*fedge[23])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[15] = (1.224744871391589*fedge[34]+0.7071067811865475*fedge[25])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[16] = (1.224744871391589*fedge[35]+0.7071067811865475*fedge[26])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[17] = (1.224744871391589*fedge[37]+0.7071067811865475*fedge[31])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[18] = (1.224744871391589*fedge[38]+0.7071067811865475*fedge[33])*jacob_cx_edge_inv*jacob_vx_inv; 
  fUpwind[19] = (1.224744871391589*fedge[39]+0.7071067811865475*fedge[36])*jacob_cx_edge_inv*jacob_vx_inv; 

  } else { 

  fUpwind[0] = (0.7071067811865475*fskin[0]-1.224744871391589*fskin[1])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[1] = (0.7071067811865475*fskin[2]-1.224744871391589*fskin[5])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[2] = (0.7071067811865475*fskin[3]-1.224744871391589*fskin[6])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[3] = (0.7071067811865475*fskin[4]-1.224744871391589*fskin[8])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[4] = (0.7071067811865475*fskin[7]-1.224744871391589*fskin[14])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[5] = (0.7071067811865475*fskin[9]-1.224744871391589*fskin[15])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[6] = (0.7071067811865475*fskin[10]-1.224744871391589*fskin[16])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[7] = (0.7071067811865475*fskin[11]-1.224744871391589*fskin[18])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[8] = (0.7071067811865475*fskin[12]-1.224744871391589*fskin[20])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[9] = (0.7071067811865475*fskin[13]-1.224744871391589*fskin[24])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[10] = (0.7071067811865475*fskin[17]-1.224744871391589*fskin[27])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[11] = (0.7071067811865475*fskin[19]-1.224744871391589*fskin[28])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[12] = (0.7071067811865475*fskin[21]-1.224744871391589*fskin[29])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[13] = (0.7071067811865475*fskin[22]-1.224744871391589*fskin[30])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[14] = (0.7071067811865475*fskin[23]-1.224744871391589*fskin[32])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[15] = (0.7071067811865475*fskin[25]-1.224744871391589*fskin[34])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[16] = (0.7071067811865475*fskin[26]-1.224744871391589*fskin[35])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[17] = (0.7071067811865475*fskin[31]-1.224744871391589*fskin[37])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[18] = (0.7071067811865475*fskin[33]-1.224744871391589*fskin[38])*jacob_cx_skin_inv*jacob_vx_inv; 
  fUpwind[19] = (0.7071067811865475*fskin[36]-1.224744871391589*fskin[39])*jacob_cx_skin_inv*jacob_vx_inv; 

  } 
  Ghat[0] = 0.6123724356957944*fUpwind[16]*hamil[19]+0.6123724356957944*fUpwind[14]*hamil[18]+1.369306393762915*fUpwind[10]*hamil[17]+0.6123724356957944*fUpwind[9]*hamil[15]+1.369306393762915*fUpwind[5]*hamil[13]+0.6123724356957944*fUpwind[8]*hamil[12]+1.369306393762915*fUpwind[4]*hamil[11]+0.6123724356957944*fUpwind[6]*hamil[10]+1.369306393762915*fUpwind[1]*hamil[7]+0.6123724356957944*fUpwind[3]*hamil[5]+0.6123724356957944*fUpwind[2]*hamil[4]+0.6123724356957944*fUpwind[0]*hamil[1]; 
  Ghat[1] = 0.6123724356957944*fUpwind[19]*hamil[19]+0.6123724356957944*fUpwind[18]*hamil[18]+1.224744871391589*fUpwind[17]*hamil[17]+1.369306393762915*fUpwind[6]*hamil[17]+0.6123724356957944*fUpwind[15]*hamil[15]+1.224744871391589*fUpwind[13]*hamil[13]+1.369306393762915*fUpwind[3]*hamil[13]+0.6123724356957944*fUpwind[12]*hamil[12]+1.224744871391589*fUpwind[11]*hamil[11]+1.369306393762915*fUpwind[2]*hamil[11]+0.6123724356957944*fUpwind[10]*hamil[10]+1.224744871391589*fUpwind[7]*hamil[7]+1.369306393762915*fUpwind[0]*hamil[7]+0.6123724356957944*fUpwind[5]*hamil[5]+0.6123724356957944*fUpwind[4]*hamil[4]+0.6123724356957944*fUpwind[1]*hamil[1]; 
  Ghat[2] = 0.6123724356957944*fUpwind[9]*hamil[19]+0.5477225575051661*fUpwind[6]*hamil[18]+1.224744871391589*hamil[17]*fUpwind[18]+1.369306393762915*fUpwind[5]*hamil[17]+0.6123724356957944*hamil[15]*fUpwind[16]+0.5477225575051661*hamil[10]*fUpwind[14]+1.369306393762915*fUpwind[10]*hamil[13]+0.5477225575051661*fUpwind[2]*hamil[12]+1.224744871391589*hamil[11]*fUpwind[12]+1.369306393762915*fUpwind[1]*hamil[11]+0.6123724356957944*fUpwind[3]*hamil[10]+0.5477225575051661*hamil[4]*fUpwind[8]+1.369306393762915*fUpwind[4]*hamil[7]+0.6123724356957944*hamil[5]*fUpwind[6]+0.6123724356957944*fUpwind[0]*hamil[4]+0.6123724356957944*hamil[1]*fUpwind[2]; 
  Ghat[3] = 0.5477225575051661*fUpwind[6]*hamil[19]+1.224744871391589*hamil[17]*fUpwind[19]+0.6123724356957944*fUpwind[8]*hamil[18]+1.369306393762915*fUpwind[4]*hamil[17]+0.5477225575051661*hamil[10]*fUpwind[16]+0.5477225575051661*fUpwind[3]*hamil[15]+1.224744871391589*hamil[13]*fUpwind[15]+0.6123724356957944*hamil[12]*fUpwind[14]+1.369306393762915*fUpwind[1]*hamil[13]+1.369306393762915*fUpwind[10]*hamil[11]+0.6123724356957944*fUpwind[2]*hamil[10]+0.5477225575051661*hamil[5]*fUpwind[9]+1.369306393762915*fUpwind[5]*hamil[7]+0.6123724356957944*hamil[4]*fUpwind[6]+0.6123724356957944*fUpwind[0]*hamil[5]+0.6123724356957944*hamil[1]*fUpwind[3]; 
  Ghat[4] = 0.6123724356957944*fUpwind[15]*hamil[19]+0.6123724356957944*hamil[15]*fUpwind[19]+0.5477225575051661*fUpwind[10]*hamil[18]+0.5477225575051661*hamil[10]*fUpwind[18]+1.224744871391589*fUpwind[14]*hamil[17]+1.224744871391589*fUpwind[13]*hamil[17]+1.369306393762915*fUpwind[3]*hamil[17]+1.224744871391589*hamil[13]*fUpwind[17]+1.369306393762915*fUpwind[6]*hamil[13]+0.5477225575051661*fUpwind[4]*hamil[12]+0.5477225575051661*hamil[4]*fUpwind[12]+1.224744871391589*fUpwind[8]*hamil[11]+1.224744871391589*fUpwind[7]*hamil[11]+1.369306393762915*fUpwind[0]*hamil[11]+1.224744871391589*hamil[7]*fUpwind[11]+0.6123724356957944*fUpwind[5]*hamil[10]+0.6123724356957944*hamil[5]*fUpwind[10]+1.369306393762915*fUpwind[2]*hamil[7]+0.6123724356957944*fUpwind[1]*hamil[4]+0.6123724356957944*hamil[1]*fUpwind[4]; 
  Ghat[5] = 0.5477225575051661*fUpwind[10]*hamil[19]+0.5477225575051661*hamil[10]*fUpwind[19]+0.6123724356957944*fUpwind[12]*hamil[18]+0.6123724356957944*hamil[12]*fUpwind[18]+1.224744871391589*fUpwind[16]*hamil[17]+1.224744871391589*fUpwind[11]*hamil[17]+1.369306393762915*fUpwind[2]*hamil[17]+1.224744871391589*hamil[11]*fUpwind[17]+0.5477225575051661*fUpwind[5]*hamil[15]+0.5477225575051661*hamil[5]*fUpwind[15]+1.224744871391589*fUpwind[9]*hamil[13]+1.224744871391589*fUpwind[7]*hamil[13]+1.369306393762915*fUpwind[0]*hamil[13]+1.224744871391589*hamil[7]*fUpwind[13]+1.369306393762915*fUpwind[6]*hamil[11]+0.6123724356957944*fUpwind[4]*hamil[10]+0.6123724356957944*hamil[4]*fUpwind[10]+1.369306393762915*fUpwind[3]*hamil[7]+0.6123724356957944*fUpwind[1]*hamil[5]+0.6123724356957944*hamil[1]*fUpwind[5]; 
  Ghat[6] = 0.4898979485566356*fUpwind[14]*hamil[19]+0.5477225575051661*fUpwind[3]*hamil[19]+1.224744871391589*hamil[13]*fUpwind[19]+0.4898979485566356*fUpwind[16]*hamil[18]+0.5477225575051661*fUpwind[2]*hamil[18]+1.224744871391589*hamil[11]*fUpwind[18]+1.224744871391589*fUpwind[15]*hamil[17]+1.224744871391589*fUpwind[12]*hamil[17]+1.369306393762915*fUpwind[1]*hamil[17]+0.5477225575051661*hamil[5]*fUpwind[16]+0.5477225575051661*fUpwind[6]*hamil[15]+0.5477225575051661*hamil[4]*fUpwind[14]+1.369306393762915*fUpwind[4]*hamil[13]+0.5477225575051661*fUpwind[6]*hamil[12]+1.369306393762915*fUpwind[5]*hamil[11]+0.5477225575051661*fUpwind[9]*hamil[10]+0.5477225575051661*fUpwind[8]*hamil[10]+0.6123724356957944*fUpwind[0]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[10]+0.6123724356957944*hamil[1]*fUpwind[6]+0.6123724356957944*fUpwind[2]*hamil[5]+0.6123724356957944*fUpwind[3]*hamil[4]; 
  Ghat[7] = 1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[10]*fUpwind[17]+1.224744871391589*fUpwind[5]*hamil[13]+0.6123724356957944*hamil[5]*fUpwind[13]+1.224744871391589*fUpwind[4]*hamil[11]+0.6123724356957944*hamil[4]*fUpwind[11]+1.224744871391589*fUpwind[1]*hamil[7]+0.6123724356957944*hamil[1]*fUpwind[7]; 
  Ghat[8] = 0.5477225575051661*fUpwind[16]*hamil[19]+0.39123039821797573*fUpwind[14]*hamil[18]+0.6123724356957944*fUpwind[3]*hamil[18]+1.369306393762915*hamil[13]*fUpwind[18]+1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[5]*fUpwind[14]+0.39123039821797573*fUpwind[8]*hamil[12]+0.6123724356957944*fUpwind[0]*hamil[12]+1.369306393762915*hamil[7]*fUpwind[12]+1.224744871391589*fUpwind[4]*hamil[11]+0.5477225575051661*fUpwind[6]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[8]+0.5477225575051661*fUpwind[2]*hamil[4]; 
  Ghat[9] = 0.39123039821797573*fUpwind[16]*hamil[19]+0.6123724356957944*fUpwind[2]*hamil[19]+1.369306393762915*hamil[11]*fUpwind[19]+0.5477225575051661*fUpwind[14]*hamil[18]+1.224744871391589*fUpwind[10]*hamil[17]+0.6123724356957944*hamil[4]*fUpwind[16]+0.39123039821797573*fUpwind[9]*hamil[15]+0.6123724356957944*fUpwind[0]*hamil[15]+1.369306393762915*hamil[7]*fUpwind[15]+1.224744871391589*fUpwind[5]*hamil[13]+0.5477225575051661*fUpwind[6]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[9]+0.5477225575051661*fUpwind[3]*hamil[5]; 
  Ghat[10] = 0.4898979485566357*fUpwind[18]*hamil[19]+0.5477225575051661*fUpwind[5]*hamil[19]+0.4898979485566357*hamil[18]*fUpwind[19]+0.5477225575051661*hamil[5]*fUpwind[19]+0.5477225575051661*fUpwind[4]*hamil[18]+0.5477225575051661*hamil[4]*fUpwind[18]+1.224744871391589*fUpwind[9]*hamil[17]+1.224744871391589*fUpwind[8]*hamil[17]+1.224744871391589*fUpwind[7]*hamil[17]+1.369306393762915*fUpwind[0]*hamil[17]+1.224744871391589*hamil[7]*fUpwind[17]+1.224744871391589*hamil[13]*fUpwind[16]+0.5477225575051661*fUpwind[10]*hamil[15]+0.5477225575051661*hamil[10]*fUpwind[15]+1.224744871391589*hamil[11]*fUpwind[14]+1.224744871391589*fUpwind[11]*hamil[13]+1.369306393762915*fUpwind[2]*hamil[13]+1.224744871391589*hamil[11]*fUpwind[13]+0.5477225575051661*fUpwind[10]*hamil[12]+0.5477225575051661*hamil[10]*fUpwind[12]+1.369306393762915*fUpwind[3]*hamil[11]+0.6123724356957944*fUpwind[1]*hamil[10]+0.6123724356957944*hamil[1]*fUpwind[10]+1.369306393762915*fUpwind[6]*hamil[7]+0.6123724356957944*fUpwind[4]*hamil[5]+0.6123724356957944*hamil[4]*fUpwind[5]; 
  Ghat[11] = 0.5477225575051661*fUpwind[17]*hamil[18]+1.0954451150103324*hamil[17]*fUpwind[18]+1.224744871391589*fUpwind[5]*hamil[17]+0.6123724356957944*hamil[5]*fUpwind[17]+1.224744871391589*fUpwind[10]*hamil[13]+0.6123724356957944*hamil[10]*fUpwind[13]+0.5477225575051661*fUpwind[11]*hamil[12]+1.0954451150103324*hamil[11]*fUpwind[12]+1.224744871391589*fUpwind[1]*hamil[11]+0.6123724356957944*hamil[1]*fUpwind[11]+1.224744871391589*fUpwind[4]*hamil[7]+0.6123724356957944*hamil[4]*fUpwind[7]; 
  Ghat[12] = 0.5477225575051661*fUpwind[19]*hamil[19]+0.39123039821797573*fUpwind[18]*hamil[18]+0.6123724356957944*fUpwind[5]*hamil[18]+0.6123724356957944*hamil[5]*fUpwind[18]+1.0954451150103324*fUpwind[17]*hamil[17]+1.224744871391589*fUpwind[6]*hamil[17]+1.369306393762915*hamil[13]*fUpwind[14]+0.39123039821797573*fUpwind[12]*hamil[12]+0.6123724356957944*fUpwind[1]*hamil[12]+0.6123724356957944*hamil[1]*fUpwind[12]+1.0954451150103324*fUpwind[11]*hamil[11]+1.224744871391589*fUpwind[2]*hamil[11]+0.5477225575051661*fUpwind[10]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[8]+0.5477225575051661*fUpwind[4]*hamil[4]; 
  Ghat[13] = 0.5477225575051661*fUpwind[17]*hamil[19]+1.0954451150103324*hamil[17]*fUpwind[19]+1.224744871391589*fUpwind[4]*hamil[17]+0.6123724356957944*hamil[4]*fUpwind[17]+0.5477225575051661*fUpwind[13]*hamil[15]+1.0954451150103324*hamil[13]*fUpwind[15]+1.224744871391589*fUpwind[1]*hamil[13]+0.6123724356957944*hamil[1]*fUpwind[13]+1.224744871391589*fUpwind[10]*hamil[11]+0.6123724356957944*hamil[10]*fUpwind[11]+1.224744871391589*fUpwind[5]*hamil[7]+0.6123724356957944*hamil[5]*fUpwind[7]; 
  Ghat[14] = 0.4898979485566356*fUpwind[6]*hamil[19]+1.0954451150103324*hamil[17]*fUpwind[19]+0.5477225575051661*fUpwind[9]*hamil[18]+0.39123039821797573*fUpwind[8]*hamil[18]+0.6123724356957944*fUpwind[0]*hamil[18]+1.369306393762915*hamil[7]*fUpwind[18]+1.224744871391589*fUpwind[4]*hamil[17]+0.4898979485566357*hamil[10]*fUpwind[16]+0.5477225575051661*fUpwind[14]*hamil[15]+0.39123039821797573*hamil[12]*fUpwind[14]+0.6123724356957944*hamil[1]*fUpwind[14]+1.369306393762915*fUpwind[12]*hamil[13]+0.6123724356957944*fUpwind[3]*hamil[12]+1.224744871391589*fUpwind[10]*hamil[11]+0.5477225575051661*fUpwind[2]*hamil[10]+0.6123724356957944*hamil[5]*fUpwind[8]+0.5477225575051661*hamil[4]*fUpwind[6]; 
  Ghat[15] = 0.39123039821797573*fUpwind[19]*hamil[19]+0.6123724356957944*fUpwind[4]*hamil[19]+0.6123724356957944*hamil[4]*fUpwind[19]+0.5477225575051661*fUpwind[18]*hamil[18]+1.0954451150103324*fUpwind[17]*hamil[17]+1.224744871391589*fUpwind[6]*hamil[17]+1.369306393762915*hamil[11]*fUpwind[16]+0.39123039821797573*fUpwind[15]*hamil[15]+0.6123724356957944*fUpwind[1]*hamil[15]+0.6123724356957944*hamil[1]*fUpwind[15]+1.0954451150103324*fUpwind[13]*hamil[13]+1.224744871391589*fUpwind[3]*hamil[13]+0.5477225575051661*fUpwind[10]*hamil[10]+1.369306393762915*hamil[7]*fUpwind[9]+0.5477225575051661*fUpwind[5]*hamil[5]; 
  Ghat[16] = 0.39123039821797573*fUpwind[9]*hamil[19]+0.5477225575051661*fUpwind[8]*hamil[19]+0.6123724356957944*fUpwind[0]*hamil[19]+1.369306393762915*hamil[7]*fUpwind[19]+0.4898979485566356*fUpwind[6]*hamil[18]+1.0954451150103324*hamil[17]*fUpwind[18]+1.224744871391589*fUpwind[5]*hamil[17]+0.39123039821797573*hamil[15]*fUpwind[16]+0.5477225575051661*hamil[12]*fUpwind[16]+0.6123724356957944*hamil[1]*fUpwind[16]+0.6123724356957944*fUpwind[2]*hamil[15]+1.369306393762915*hamil[11]*fUpwind[15]+0.4898979485566357*hamil[10]*fUpwind[14]+1.224744871391589*fUpwind[10]*hamil[13]+0.5477225575051661*fUpwind[3]*hamil[10]+0.6123724356957944*hamil[4]*fUpwind[9]+0.5477225575051661*hamil[5]*fUpwind[6]; 
  Ghat[17] = 0.5477225575051661*fUpwind[13]*hamil[19]+1.0954451150103324*hamil[13]*fUpwind[19]+0.5477225575051661*fUpwind[11]*hamil[18]+1.0954451150103324*hamil[11]*fUpwind[18]+1.0954451150103324*fUpwind[15]*hamil[17]+1.0954451150103324*fUpwind[12]*hamil[17]+1.224744871391589*fUpwind[1]*hamil[17]+0.5477225575051661*hamil[15]*fUpwind[17]+0.5477225575051661*hamil[12]*fUpwind[17]+0.6123724356957944*hamil[1]*fUpwind[17]+1.224744871391589*fUpwind[4]*hamil[13]+0.6123724356957944*hamil[4]*fUpwind[13]+1.224744871391589*fUpwind[5]*hamil[11]+0.6123724356957944*hamil[5]*fUpwind[11]+0.6123724356957944*fUpwind[7]*hamil[10]+1.224744871391589*hamil[7]*fUpwind[10]; 
  Ghat[18] = 0.4898979485566357*fUpwind[10]*hamil[19]+0.4898979485566357*hamil[10]*fUpwind[19]+0.5477225575051661*fUpwind[15]*hamil[18]+0.39123039821797573*fUpwind[12]*hamil[18]+0.6123724356957944*fUpwind[1]*hamil[18]+0.5477225575051661*hamil[15]*fUpwind[18]+0.39123039821797573*hamil[12]*fUpwind[18]+0.6123724356957944*hamil[1]*fUpwind[18]+1.0954451150103324*fUpwind[16]*hamil[17]+1.0954451150103324*fUpwind[11]*hamil[17]+1.224744871391589*fUpwind[2]*hamil[17]+1.0954451150103324*hamil[11]*fUpwind[17]+1.369306393762915*hamil[7]*fUpwind[14]+1.369306393762915*fUpwind[8]*hamil[13]+0.6123724356957944*fUpwind[5]*hamil[12]+0.6123724356957944*hamil[5]*fUpwind[12]+1.224744871391589*fUpwind[6]*hamil[11]+0.5477225575051661*fUpwind[4]*hamil[10]+0.5477225575051661*hamil[4]*fUpwind[10]; 
  Ghat[19] = 0.39123039821797573*fUpwind[15]*hamil[19]+0.5477225575051661*fUpwind[12]*hamil[19]+0.6123724356957944*fUpwind[1]*hamil[19]+0.39123039821797573*hamil[15]*fUpwind[19]+0.5477225575051661*hamil[12]*fUpwind[19]+0.6123724356957944*hamil[1]*fUpwind[19]+0.4898979485566357*fUpwind[10]*hamil[18]+0.4898979485566357*hamil[10]*fUpwind[18]+1.0954451150103324*fUpwind[14]*hamil[17]+1.0954451150103324*fUpwind[13]*hamil[17]+1.224744871391589*fUpwind[3]*hamil[17]+1.0954451150103324*hamil[13]*fUpwind[17]+1.369306393762915*hamil[7]*fUpwind[16]+0.6123724356957944*fUpwind[4]*hamil[15]+0.6123724356957944*hamil[4]*fUpwind[15]+1.224744871391589*fUpwind[6]*hamil[13]+1.369306393762915*fUpwind[9]*hamil[11]+0.5477225575051661*fUpwind[5]*hamil[10]+0.5477225575051661*hamil[5]*fUpwind[10]; 

  out[0] += 0.7071067811865475*Ghat[0]*dv10*dx10; 
  out[1] += -(1.224744871391589*Ghat[0]*dv10*dx10); 
  out[2] += 0.7071067811865475*Ghat[1]*dv10*dx10; 
  out[3] += 0.7071067811865475*Ghat[2]*dv10*dx10; 
  out[4] += 0.7071067811865475*Ghat[3]*dv10*dx10; 
  out[5] += -(1.224744871391589*Ghat[1]*dv10*dx10); 
  out[6] += -(1.224744871391589*Ghat[2]*dv10*dx10); 
  out[7] += 0.7071067811865475*Ghat[4]*dv10*dx10; 
  out[8] += -(1.224744871391589*Ghat[3]*dv10*dx10); 
  out[9] += 0.7071067811865475*Ghat[5]*dv10*dx10; 
  out[10] += 0.7071067811865475*Ghat[6]*dv10*dx10; 
  out[11] += 0.7071067811865475*Ghat[7]*dv10*dx10; 
  out[12] += 0.7071067811865475*Ghat[8]*dv10*dx10; 
  out[13] += 0.7071067811865475*Ghat[9]*dv10*dx10; 
  out[14] += -(1.224744871391589*Ghat[4]*dv10*dx10); 
  out[15] += -(1.224744871391589*Ghat[5]*dv10*dx10); 
  out[16] += -(1.224744871391589*Ghat[6]*dv10*dx10); 
  out[17] += 0.7071067811865475*Ghat[10]*dv10*dx10; 
  out[18] += -(1.224744871391589*Ghat[7]*dv10*dx10); 
  out[19] += 0.7071067811865475*Ghat[11]*dv10*dx10; 
  out[20] += -(1.224744871391589*Ghat[8]*dv10*dx10); 
  out[21] += 0.7071067811865475*Ghat[12]*dv10*dx10; 
  out[22] += 0.7071067811865475*Ghat[13]*dv10*dx10; 
  out[23] += 0.7071067811865475*Ghat[14]*dv10*dx10; 
  out[24] += -(1.224744871391589*Ghat[9]*dv10*dx10); 
  out[25] += 0.7071067811865475*Ghat[15]*dv10*dx10; 
  out[26] += 0.7071067811865475*Ghat[16]*dv10*dx10; 
  out[27] += -(1.224744871391589*Ghat[10]*dv10*dx10); 
  out[28] += -(1.224744871391589*Ghat[11]*dv10*dx10); 
  out[29] += -(1.224744871391589*Ghat[12]*dv10*dx10); 
  out[30] += -(1.224744871391589*Ghat[13]*dv10*dx10); 
  out[31] += 0.7071067811865475*Ghat[17]*dv10*dx10; 
  out[32] += -(1.224744871391589*Ghat[14]*dv10*dx10); 
  out[33] += 0.7071067811865475*Ghat[18]*dv10*dx10; 
  out[34] += -(1.224744871391589*Ghat[15]*dv10*dx10); 
  out[35] += -(1.224744871391589*Ghat[16]*dv10*dx10); 
  out[36] += 0.7071067811865475*Ghat[19]*dv10*dx10; 
  out[37] += -(1.224744871391589*Ghat[17]*dv10*dx10); 
  out[38] += -(1.224744871391589*Ghat[18]*dv10*dx10); 
  out[39] += -(1.224744871391589*Ghat[19]*dv10*dx10); 

  } 
  return 0.0;

} 
