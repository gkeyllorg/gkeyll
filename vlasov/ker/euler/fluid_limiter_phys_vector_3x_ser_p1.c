#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_vector_3x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // leg[a][i][n]: legs e_a^i of the frame of node n over the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums over the nodes of the 
  //   reciprocal legs e^a_i times the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state (index down). 
  // phys: its components along the legs, over the Jacobian. 

  double fn[24]; 
  { 
    const double t0[24] = {fluid[0], fluid[1], fluid[2], fluid[4], fluid[3], fluid[5], fluid[6], fluid[7], fluid[8], fluid[9], fluid[10], fluid[12], fluid[11], fluid[13], fluid[14], fluid[15], fluid[16], fluid[17], fluid[18], fluid[20], fluid[19], fluid[21], fluid[22], fluid[23]};
    const double t1[24] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7], t0[8]-t0[9], t0[8]+t0[9], t0[10]-t0[11], t0[10]+t0[11], t0[12]-t0[13], t0[12]+t0[13], t0[14]-t0[15], t0[14]+t0[15], t0[16]-t0[17], t0[16]+t0[17], t0[18]-t0[19], t0[18]+t0[19], t0[20]-t0[21], t0[20]+t0[21], t0[22]-t0[23], t0[22]+t0[23]};
    const double t2[24] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7], t1[8]-t1[10], t1[9]-t1[11], t1[8]+t1[10], t1[9]+t1[11], t1[12]-t1[14], t1[13]-t1[15], t1[12]+t1[14], t1[13]+t1[15], t1[16]-t1[18], t1[17]-t1[19], t1[16]+t1[18], t1[17]+t1[19], t1[20]-t1[22], t1[21]-t1[23], t1[20]+t1[22], t1[21]+t1[23]};
    const double t3[24] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[8]-t2[12], t2[9]-t2[13], t2[10]-t2[14], t2[11]-t2[15], t2[8]+t2[12], t2[9]+t2[13], t2[10]+t2[14], t2[11]+t2[15], t2[16]-t2[20], t2[17]-t2[21], t2[18]-t2[22], t2[19]-t2[23], t2[16]+t2[20], t2[17]+t2[21], t2[18]+t2[22], t2[19]+t2[23]};
    fn[0] = t3[0]; 
    fn[1] = t3[4]; 
    fn[2] = t3[2]; 
    fn[3] = t3[6]; 
    fn[4] = t3[1]; 
    fn[5] = t3[5]; 
    fn[6] = t3[3]; 
    fn[7] = t3[7]; 
    fn[8] = t3[8]; 
    fn[9] = t3[12]; 
    fn[10] = t3[10]; 
    fn[11] = t3[14]; 
    fn[12] = t3[9]; 
    fn[13] = t3[13]; 
    fn[14] = t3[11]; 
    fn[15] = t3[15]; 
    fn[16] = t3[16]; 
    fn[17] = t3[20]; 
    fn[18] = t3[18]; 
    fn[19] = t3[22]; 
    fn[20] = t3[17]; 
    fn[21] = t3[21]; 
    fn[22] = t3[19]; 
    fn[23] = t3[23]; 
  } 
  { 
    const double t0[24] = {leg[0]*fn[0] + leg[8]*fn[8] + leg[16]*fn[16], leg[4]*fn[4] + leg[12]*fn[12] + leg[20]*fn[20], leg[2]*fn[2] + leg[10]*fn[10] + leg[18]*fn[18], leg[6]*fn[6] + leg[14]*fn[14] + leg[22]*fn[22], leg[1]*fn[1] + leg[9]*fn[9] + leg[17]*fn[17], leg[5]*fn[5] + leg[13]*fn[13] + leg[21]*fn[21], leg[3]*fn[3] + leg[11]*fn[11] + leg[19]*fn[19], leg[7]*fn[7] + leg[15]*fn[15] + leg[23]*fn[23], leg[24]*fn[0] + leg[32]*fn[8] + leg[40]*fn[16], leg[28]*fn[4] + leg[36]*fn[12] + leg[44]*fn[20], leg[26]*fn[2] + leg[34]*fn[10] + leg[42]*fn[18], leg[30]*fn[6] + leg[38]*fn[14] + leg[46]*fn[22], leg[25]*fn[1] + leg[33]*fn[9] + leg[41]*fn[17], leg[29]*fn[5] + leg[37]*fn[13] + leg[45]*fn[21], leg[27]*fn[3] + leg[35]*fn[11] + leg[43]*fn[19], leg[31]*fn[7] + leg[39]*fn[15] + leg[47]*fn[23], leg[48]*fn[0] + leg[56]*fn[8] + leg[64]*fn[16], leg[52]*fn[4] + leg[60]*fn[12] + leg[68]*fn[20], leg[50]*fn[2] + leg[58]*fn[10] + leg[66]*fn[18], leg[54]*fn[6] + leg[62]*fn[14] + leg[70]*fn[22], leg[49]*fn[1] + leg[57]*fn[9] + leg[65]*fn[17], leg[53]*fn[5] + leg[61]*fn[13] + leg[69]*fn[21], leg[51]*fn[3] + leg[59]*fn[11] + leg[67]*fn[19], leg[55]*fn[7] + leg[63]*fn[15] + leg[71]*fn[23]};
    const double t1[24] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6], t0[8]+t0[9], t0[9]-t0[8], t0[10]+t0[11], t0[11]-t0[10], t0[12]+t0[13], t0[13]-t0[12], t0[14]+t0[15], t0[15]-t0[14], t0[16]+t0[17], t0[17]-t0[16], t0[18]+t0[19], t0[19]-t0[18], t0[20]+t0[21], t0[21]-t0[20], t0[22]+t0[23], t0[23]-t0[22]};
    const double t2[24] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5], t1[8]+t1[10], t1[9]+t1[11], t1[10]-t1[8], t1[11]-t1[9], t1[12]+t1[14], t1[13]+t1[15], t1[14]-t1[12], t1[15]-t1[13], t1[16]+t1[18], t1[17]+t1[19], t1[18]-t1[16], t1[19]-t1[17], t1[20]+t1[22], t1[21]+t1[23], t1[22]-t1[20], t1[23]-t1[21]};
    const double t3[24] = {t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[4]-t2[0], t2[5]-t2[1], t2[6]-t2[2], t2[7]-t2[3], t2[8]+t2[12], t2[9]+t2[13], t2[10]+t2[14], t2[11]+t2[15], t2[12]-t2[8], t2[13]-t2[9], t2[14]-t2[10], t2[15]-t2[11], t2[16]+t2[20], t2[17]+t2[21], t2[18]+t2[22], t2[19]+t2[23], t2[20]-t2[16], t2[21]-t2[17], t2[22]-t2[18], t2[23]-t2[19]};
    phys[1] = 0.125*t3[1]; 
    phys[2] = 0.125*t3[2]; 
    phys[4] = 0.125*t3[3]; 
    phys[3] = 0.125*t3[4]; 
    phys[5] = 0.125*t3[5]; 
    phys[6] = 0.125*t3[6]; 
    phys[7] = 0.125*t3[7]; 
    phys[9] = 0.125*t3[9]; 
    phys[10] = 0.125*t3[10]; 
    phys[12] = 0.125*t3[11]; 
    phys[11] = 0.125*t3[12]; 
    phys[13] = 0.125*t3[13]; 
    phys[14] = 0.125*t3[14]; 
    phys[15] = 0.125*t3[15]; 
    phys[17] = 0.125*t3[17]; 
    phys[18] = 0.125*t3[18]; 
    phys[20] = 0.125*t3[19]; 
    phys[19] = 0.125*t3[20]; 
    phys[21] = 0.125*t3[21]; 
    phys[22] = 0.125*t3[22]; 
    phys[23] = 0.125*t3[23]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 8.0*(avg_mat[0]*fluid[0] + avg_mat[1]*fluid[8] + avg_mat[2]*fluid[16]); 
  phys[8] = 8.0*(avg_mat[3]*fluid[0] + avg_mat[4]*fluid[8] + avg_mat[5]*fluid[16]); 
  phys[16] = 8.0*(avg_mat[6]*fluid[0] + avg_mat[7]*fluid[8] + avg_mat[8]*fluid[16]); 
} 
