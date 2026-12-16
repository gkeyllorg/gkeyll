#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_vector_2x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // leg[a][i][n]: legs e_a^i of the frame of node n over the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums over the nodes of the 
  //   reciprocal legs e^a_i times the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state (index down). 
  // phys: its components along the legs, over the Jacobian. 

  double fn[12]; 
  { 
    const double t0[12] = {fluid[0], fluid[1], fluid[2], fluid[3], fluid[4], fluid[5], fluid[6], fluid[7], fluid[8], fluid[9], fluid[10], fluid[11]};
    const double t1[12] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7], t0[8]-t0[9], t0[8]+t0[9], t0[10]-t0[11], t0[10]+t0[11]};
    const double t2[12] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7], t1[8]-t1[10], t1[9]-t1[11], t1[8]+t1[10], t1[9]+t1[11]};
    fn[0] = t2[0]; 
    fn[1] = t2[2]; 
    fn[2] = t2[1]; 
    fn[3] = t2[3]; 
    fn[4] = t2[4]; 
    fn[5] = t2[6]; 
    fn[6] = t2[5]; 
    fn[7] = t2[7]; 
    fn[8] = t2[8]; 
    fn[9] = t2[10]; 
    fn[10] = t2[9]; 
    fn[11] = t2[11]; 
  } 
  { 
    const double t0[12] = {leg[0]*fn[0] + leg[4]*fn[4] + leg[8]*fn[8], leg[2]*fn[2] + leg[6]*fn[6] + leg[10]*fn[10], leg[1]*fn[1] + leg[5]*fn[5] + leg[9]*fn[9], leg[3]*fn[3] + leg[7]*fn[7] + leg[11]*fn[11], leg[12]*fn[0] + leg[16]*fn[4] + leg[20]*fn[8], leg[14]*fn[2] + leg[18]*fn[6] + leg[22]*fn[10], leg[13]*fn[1] + leg[17]*fn[5] + leg[21]*fn[9], leg[15]*fn[3] + leg[19]*fn[7] + leg[23]*fn[11], leg[24]*fn[0] + leg[28]*fn[4] + leg[32]*fn[8], leg[26]*fn[2] + leg[30]*fn[6] + leg[34]*fn[10], leg[25]*fn[1] + leg[29]*fn[5] + leg[33]*fn[9], leg[27]*fn[3] + leg[31]*fn[7] + leg[35]*fn[11]};
    const double t1[12] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6], t0[8]+t0[9], t0[9]-t0[8], t0[10]+t0[11], t0[11]-t0[10]};
    const double t2[12] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5], t1[8]+t1[10], t1[9]+t1[11], t1[10]-t1[8], t1[11]-t1[9]};
    phys[1] = 0.25*t2[1]; 
    phys[2] = 0.25*t2[2]; 
    phys[3] = 0.25*t2[3]; 
    phys[5] = 0.25*t2[5]; 
    phys[6] = 0.25*t2[6]; 
    phys[7] = 0.25*t2[7]; 
    phys[9] = 0.25*t2[9]; 
    phys[10] = 0.25*t2[10]; 
    phys[11] = 0.25*t2[11]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 4.0*(avg_mat[0]*fluid[0] + avg_mat[1]*fluid[4] + avg_mat[2]*fluid[8]); 
  phys[4] = 4.0*(avg_mat[3]*fluid[0] + avg_mat[4]*fluid[4] + avg_mat[5]*fluid[8]); 
  phys[8] = 4.0*(avg_mat[6]*fluid[0] + avg_mat[7]*fluid[4] + avg_mat[8]*fluid[8]); 
} 
