#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_vector_1x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // coleg[a][i][n]: reciprocal legs e^a_i of the frame of node n times the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums of coleg over the nodes. 
  // dphys: change of the components of the momentum along the legs, over the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state, whose cell averages are kept. 

  double dn[6]; 
  { 
    const double t0[6] = {dphys[0], dphys[1], dphys[2], dphys[3], dphys[4], dphys[5]};
    const double t1[6] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5]};
    dn[0] = t1[0]; 
    dn[1] = t1[1]; 
    dn[2] = t1[2]; 
    dn[3] = t1[3]; 
    dn[4] = t1[4]; 
    dn[5] = t1[5]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double sum0 = coleg[0]*dn[0] + coleg[6]*dn[2] + coleg[12]*dn[4] + coleg[1]*dn[1] + coleg[7]*dn[3] + coleg[13]*dn[5]; 
  const double sum1 = coleg[2]*dn[0] + coleg[8]*dn[2] + coleg[14]*dn[4] + coleg[3]*dn[1] + coleg[9]*dn[3] + coleg[15]*dn[5]; 
  const double sum2 = coleg[4]*dn[0] + coleg[10]*dn[2] + coleg[16]*dn[4] + coleg[5]*dn[1] + coleg[11]*dn[3] + coleg[17]*dn[5]; 
  const double beta[3] = {avg_mat[0]*sum0 + avg_mat[1]*sum1 + avg_mat[2]*sum2, avg_mat[3]*sum0 + avg_mat[4]*sum1 + avg_mat[5]*sum2, avg_mat[6]*sum0 + avg_mat[7]*sum1 + avg_mat[8]*sum2};
  const double en[6] = {dn[0] - beta[0], dn[1] - beta[0], dn[2] - beta[1], dn[3] - beta[1], dn[4] - beta[2], dn[5] - beta[2]};

  { 
    const double t0[6] = {coleg[0]*en[0] + coleg[6]*en[2] + coleg[12]*en[4], coleg[1]*en[1] + coleg[7]*en[3] + coleg[13]*en[5], coleg[2]*en[0] + coleg[8]*en[2] + coleg[14]*en[4], coleg[3]*en[1] + coleg[9]*en[3] + coleg[15]*en[5], coleg[4]*en[0] + coleg[10]*en[2] + coleg[16]*en[4], coleg[5]*en[1] + coleg[11]*en[3] + coleg[17]*en[5]};
    const double t1[6] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4]};
    fluid[1] += 0.5*t1[1]; 
    fluid[3] += 0.5*t1[3]; 
    fluid[5] += 0.5*t1[5]; 
  } 
} 
