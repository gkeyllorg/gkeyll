#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_vector_2x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // coleg[a][i][n]: reciprocal legs e^a_i of the frame of node n times the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums of coleg over the nodes. 
  // dphys: change of the components of the momentum along the legs, over the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state, whose cell averages are kept. 

  double dn[12]; 
  { 
    const double t0[12] = {dphys[0], dphys[1], dphys[2], dphys[3], dphys[4], dphys[5], dphys[6], dphys[7], dphys[8], dphys[9], dphys[10], dphys[11]};
    const double t1[12] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7], t0[8]-t0[9], t0[8]+t0[9], t0[10]-t0[11], t0[10]+t0[11]};
    const double t2[12] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7], t1[8]-t1[10], t1[9]-t1[11], t1[8]+t1[10], t1[9]+t1[11]};
    dn[0] = t2[0]; 
    dn[1] = t2[2]; 
    dn[2] = t2[1]; 
    dn[3] = t2[3]; 
    dn[4] = t2[4]; 
    dn[5] = t2[6]; 
    dn[6] = t2[5]; 
    dn[7] = t2[7]; 
    dn[8] = t2[8]; 
    dn[9] = t2[10]; 
    dn[10] = t2[9]; 
    dn[11] = t2[11]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double sum0 = coleg[0]*dn[0] + coleg[12]*dn[4] + coleg[24]*dn[8] + coleg[1]*dn[1] + coleg[13]*dn[5] + coleg[25]*dn[9] + coleg[2]*dn[2] + coleg[14]*dn[6] + coleg[26]*dn[10] + coleg[3]*dn[3] + coleg[15]*dn[7] + coleg[27]*dn[11]; 
  const double sum1 = coleg[4]*dn[0] + coleg[16]*dn[4] + coleg[28]*dn[8] + coleg[5]*dn[1] + coleg[17]*dn[5] + coleg[29]*dn[9] + coleg[6]*dn[2] + coleg[18]*dn[6] + coleg[30]*dn[10] + coleg[7]*dn[3] + coleg[19]*dn[7] + coleg[31]*dn[11]; 
  const double sum2 = coleg[8]*dn[0] + coleg[20]*dn[4] + coleg[32]*dn[8] + coleg[9]*dn[1] + coleg[21]*dn[5] + coleg[33]*dn[9] + coleg[10]*dn[2] + coleg[22]*dn[6] + coleg[34]*dn[10] + coleg[11]*dn[3] + coleg[23]*dn[7] + coleg[35]*dn[11]; 
  const double beta[3] = {avg_mat[0]*sum0 + avg_mat[1]*sum1 + avg_mat[2]*sum2, avg_mat[3]*sum0 + avg_mat[4]*sum1 + avg_mat[5]*sum2, avg_mat[6]*sum0 + avg_mat[7]*sum1 + avg_mat[8]*sum2};
  const double en[12] = {dn[0] - beta[0], dn[1] - beta[0], dn[2] - beta[0], dn[3] - beta[0], dn[4] - beta[1], dn[5] - beta[1], dn[6] - beta[1], dn[7] - beta[1], dn[8] - beta[2], dn[9] - beta[2], dn[10] - beta[2], dn[11] - beta[2]};

  { 
    const double t0[12] = {coleg[0]*en[0] + coleg[12]*en[4] + coleg[24]*en[8], coleg[2]*en[2] + coleg[14]*en[6] + coleg[26]*en[10], coleg[1]*en[1] + coleg[13]*en[5] + coleg[25]*en[9], coleg[3]*en[3] + coleg[15]*en[7] + coleg[27]*en[11], coleg[4]*en[0] + coleg[16]*en[4] + coleg[28]*en[8], coleg[6]*en[2] + coleg[18]*en[6] + coleg[30]*en[10], coleg[5]*en[1] + coleg[17]*en[5] + coleg[29]*en[9], coleg[7]*en[3] + coleg[19]*en[7] + coleg[31]*en[11], coleg[8]*en[0] + coleg[20]*en[4] + coleg[32]*en[8], coleg[10]*en[2] + coleg[22]*en[6] + coleg[34]*en[10], coleg[9]*en[1] + coleg[21]*en[5] + coleg[33]*en[9], coleg[11]*en[3] + coleg[23]*en[7] + coleg[35]*en[11]};
    const double t1[12] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6], t0[8]+t0[9], t0[9]-t0[8], t0[10]+t0[11], t0[11]-t0[10]};
    const double t2[12] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5], t1[8]+t1[10], t1[9]+t1[11], t1[10]-t1[8], t1[11]-t1[9]};
    fluid[1] += 0.25*t2[1]; 
    fluid[2] += 0.25*t2[2]; 
    fluid[3] += 0.25*t2[3]; 
    fluid[5] += 0.25*t2[5]; 
    fluid[6] += 0.25*t2[6]; 
    fluid[7] += 0.25*t2[7]; 
    fluid[9] += 0.25*t2[9]; 
    fluid[10] += 0.25*t2[10]; 
    fluid[11] += 0.25*t2[11]; 
  } 
} 
