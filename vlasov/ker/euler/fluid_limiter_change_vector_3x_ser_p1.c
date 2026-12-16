#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_vector_3x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // coleg[a][i][n]: reciprocal legs e^a_i of the frame of node n times the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums of coleg over the nodes. 
  // dphys: change of the components of the momentum along the legs, over the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state, whose cell averages are kept. 

  double dn[24]; 
  { 
    const double t0[24] = {dphys[0], dphys[1], dphys[2], dphys[4], dphys[3], dphys[5], dphys[6], dphys[7], dphys[8], dphys[9], dphys[10], dphys[12], dphys[11], dphys[13], dphys[14], dphys[15], dphys[16], dphys[17], dphys[18], dphys[20], dphys[19], dphys[21], dphys[22], dphys[23]};
    const double t1[24] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7], t0[8]-t0[9], t0[8]+t0[9], t0[10]-t0[11], t0[10]+t0[11], t0[12]-t0[13], t0[12]+t0[13], t0[14]-t0[15], t0[14]+t0[15], t0[16]-t0[17], t0[16]+t0[17], t0[18]-t0[19], t0[18]+t0[19], t0[20]-t0[21], t0[20]+t0[21], t0[22]-t0[23], t0[22]+t0[23]};
    const double t2[24] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7], t1[8]-t1[10], t1[9]-t1[11], t1[8]+t1[10], t1[9]+t1[11], t1[12]-t1[14], t1[13]-t1[15], t1[12]+t1[14], t1[13]+t1[15], t1[16]-t1[18], t1[17]-t1[19], t1[16]+t1[18], t1[17]+t1[19], t1[20]-t1[22], t1[21]-t1[23], t1[20]+t1[22], t1[21]+t1[23]};
    const double t3[24] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[8]-t2[12], t2[9]-t2[13], t2[10]-t2[14], t2[11]-t2[15], t2[8]+t2[12], t2[9]+t2[13], t2[10]+t2[14], t2[11]+t2[15], t2[16]-t2[20], t2[17]-t2[21], t2[18]-t2[22], t2[19]-t2[23], t2[16]+t2[20], t2[17]+t2[21], t2[18]+t2[22], t2[19]+t2[23]};
    dn[0] = t3[0]; 
    dn[1] = t3[4]; 
    dn[2] = t3[2]; 
    dn[3] = t3[6]; 
    dn[4] = t3[1]; 
    dn[5] = t3[5]; 
    dn[6] = t3[3]; 
    dn[7] = t3[7]; 
    dn[8] = t3[8]; 
    dn[9] = t3[12]; 
    dn[10] = t3[10]; 
    dn[11] = t3[14]; 
    dn[12] = t3[9]; 
    dn[13] = t3[13]; 
    dn[14] = t3[11]; 
    dn[15] = t3[15]; 
    dn[16] = t3[16]; 
    dn[17] = t3[20]; 
    dn[18] = t3[18]; 
    dn[19] = t3[22]; 
    dn[20] = t3[17]; 
    dn[21] = t3[21]; 
    dn[22] = t3[19]; 
    dn[23] = t3[23]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double sum0 = coleg[0]*dn[0] + coleg[24]*dn[8] + coleg[48]*dn[16] + coleg[1]*dn[1] + coleg[25]*dn[9] + coleg[49]*dn[17] + coleg[2]*dn[2] + coleg[26]*dn[10] + coleg[50]*dn[18] + coleg[3]*dn[3] + coleg[27]*dn[11] + coleg[51]*dn[19] + coleg[4]*dn[4] + coleg[28]*dn[12] + coleg[52]*dn[20] + coleg[5]*dn[5] + coleg[29]*dn[13] + coleg[53]*dn[21] + coleg[6]*dn[6] + coleg[30]*dn[14] + coleg[54]*dn[22] + coleg[7]*dn[7] + coleg[31]*dn[15] + coleg[55]*dn[23]; 
  const double sum1 = coleg[8]*dn[0] + coleg[32]*dn[8] + coleg[56]*dn[16] + coleg[9]*dn[1] + coleg[33]*dn[9] + coleg[57]*dn[17] + coleg[10]*dn[2] + coleg[34]*dn[10] + coleg[58]*dn[18] + coleg[11]*dn[3] + coleg[35]*dn[11] + coleg[59]*dn[19] + coleg[12]*dn[4] + coleg[36]*dn[12] + coleg[60]*dn[20] + coleg[13]*dn[5] + coleg[37]*dn[13] + coleg[61]*dn[21] + coleg[14]*dn[6] + coleg[38]*dn[14] + coleg[62]*dn[22] + coleg[15]*dn[7] + coleg[39]*dn[15] + coleg[63]*dn[23]; 
  const double sum2 = coleg[16]*dn[0] + coleg[40]*dn[8] + coleg[64]*dn[16] + coleg[17]*dn[1] + coleg[41]*dn[9] + coleg[65]*dn[17] + coleg[18]*dn[2] + coleg[42]*dn[10] + coleg[66]*dn[18] + coleg[19]*dn[3] + coleg[43]*dn[11] + coleg[67]*dn[19] + coleg[20]*dn[4] + coleg[44]*dn[12] + coleg[68]*dn[20] + coleg[21]*dn[5] + coleg[45]*dn[13] + coleg[69]*dn[21] + coleg[22]*dn[6] + coleg[46]*dn[14] + coleg[70]*dn[22] + coleg[23]*dn[7] + coleg[47]*dn[15] + coleg[71]*dn[23]; 
  const double beta[3] = {avg_mat[0]*sum0 + avg_mat[1]*sum1 + avg_mat[2]*sum2, avg_mat[3]*sum0 + avg_mat[4]*sum1 + avg_mat[5]*sum2, avg_mat[6]*sum0 + avg_mat[7]*sum1 + avg_mat[8]*sum2};
  const double en[24] = {dn[0] - beta[0], dn[1] - beta[0], dn[2] - beta[0], dn[3] - beta[0], dn[4] - beta[0], dn[5] - beta[0], dn[6] - beta[0], dn[7] - beta[0], dn[8] - beta[1], dn[9] - beta[1], dn[10] - beta[1], dn[11] - beta[1], dn[12] - beta[1], dn[13] - beta[1], dn[14] - beta[1], dn[15] - beta[1], dn[16] - beta[2], dn[17] - beta[2], dn[18] - beta[2], dn[19] - beta[2], dn[20] - beta[2], dn[21] - beta[2], dn[22] - beta[2], dn[23] - beta[2]};

  { 
    const double t0[24] = {coleg[0]*en[0] + coleg[24]*en[8] + coleg[48]*en[16], coleg[4]*en[4] + coleg[28]*en[12] + coleg[52]*en[20], coleg[2]*en[2] + coleg[26]*en[10] + coleg[50]*en[18], coleg[6]*en[6] + coleg[30]*en[14] + coleg[54]*en[22], coleg[1]*en[1] + coleg[25]*en[9] + coleg[49]*en[17], coleg[5]*en[5] + coleg[29]*en[13] + coleg[53]*en[21], coleg[3]*en[3] + coleg[27]*en[11] + coleg[51]*en[19], coleg[7]*en[7] + coleg[31]*en[15] + coleg[55]*en[23], coleg[8]*en[0] + coleg[32]*en[8] + coleg[56]*en[16], coleg[12]*en[4] + coleg[36]*en[12] + coleg[60]*en[20], coleg[10]*en[2] + coleg[34]*en[10] + coleg[58]*en[18], coleg[14]*en[6] + coleg[38]*en[14] + coleg[62]*en[22], coleg[9]*en[1] + coleg[33]*en[9] + coleg[57]*en[17], coleg[13]*en[5] + coleg[37]*en[13] + coleg[61]*en[21], coleg[11]*en[3] + coleg[35]*en[11] + coleg[59]*en[19], coleg[15]*en[7] + coleg[39]*en[15] + coleg[63]*en[23], coleg[16]*en[0] + coleg[40]*en[8] + coleg[64]*en[16], coleg[20]*en[4] + coleg[44]*en[12] + coleg[68]*en[20], coleg[18]*en[2] + coleg[42]*en[10] + coleg[66]*en[18], coleg[22]*en[6] + coleg[46]*en[14] + coleg[70]*en[22], coleg[17]*en[1] + coleg[41]*en[9] + coleg[65]*en[17], coleg[21]*en[5] + coleg[45]*en[13] + coleg[69]*en[21], coleg[19]*en[3] + coleg[43]*en[11] + coleg[67]*en[19], coleg[23]*en[7] + coleg[47]*en[15] + coleg[71]*en[23]};
    const double t1[24] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6], t0[8]+t0[9], t0[9]-t0[8], t0[10]+t0[11], t0[11]-t0[10], t0[12]+t0[13], t0[13]-t0[12], t0[14]+t0[15], t0[15]-t0[14], t0[16]+t0[17], t0[17]-t0[16], t0[18]+t0[19], t0[19]-t0[18], t0[20]+t0[21], t0[21]-t0[20], t0[22]+t0[23], t0[23]-t0[22]};
    const double t2[24] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5], t1[8]+t1[10], t1[9]+t1[11], t1[10]-t1[8], t1[11]-t1[9], t1[12]+t1[14], t1[13]+t1[15], t1[14]-t1[12], t1[15]-t1[13], t1[16]+t1[18], t1[17]+t1[19], t1[18]-t1[16], t1[19]-t1[17], t1[20]+t1[22], t1[21]+t1[23], t1[22]-t1[20], t1[23]-t1[21]};
    const double t3[24] = {t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[4]-t2[0], t2[5]-t2[1], t2[6]-t2[2], t2[7]-t2[3], t2[8]+t2[12], t2[9]+t2[13], t2[10]+t2[14], t2[11]+t2[15], t2[12]-t2[8], t2[13]-t2[9], t2[14]-t2[10], t2[15]-t2[11], t2[16]+t2[20], t2[17]+t2[21], t2[18]+t2[22], t2[19]+t2[23], t2[20]-t2[16], t2[21]-t2[17], t2[22]-t2[18], t2[23]-t2[19]};
    fluid[1] += 0.125*t3[1]; 
    fluid[2] += 0.125*t3[2]; 
    fluid[4] += 0.125*t3[3]; 
    fluid[3] += 0.125*t3[4]; 
    fluid[5] += 0.125*t3[5]; 
    fluid[6] += 0.125*t3[6]; 
    fluid[7] += 0.125*t3[7]; 
    fluid[9] += 0.125*t3[9]; 
    fluid[10] += 0.125*t3[10]; 
    fluid[12] += 0.125*t3[11]; 
    fluid[11] += 0.125*t3[12]; 
    fluid[13] += 0.125*t3[13]; 
    fluid[14] += 0.125*t3[14]; 
    fluid[15] += 0.125*t3[15]; 
    fluid[17] += 0.125*t3[17]; 
    fluid[18] += 0.125*t3[18]; 
    fluid[20] += 0.125*t3[19]; 
    fluid[19] += 0.125*t3[20]; 
    fluid[21] += 0.125*t3[21]; 
    fluid[22] += 0.125*t3[22]; 
    fluid[23] += 0.125*t3[23]; 
  } 
} 
