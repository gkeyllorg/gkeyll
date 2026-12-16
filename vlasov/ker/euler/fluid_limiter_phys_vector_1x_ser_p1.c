#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_vector_1x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // leg[a][i][n]: legs e_a^i of the frame of node n over the Jacobian there. 
  // avg_mat[a][i]: reciprocal of the triple of the sums over the nodes of the 
  //   reciprocal legs e^a_i times the Jacobian. 
  // fluid: momentum [S_x, S_y, S_z] of the evolved state (index down). 
  // phys: its components along the legs, over the Jacobian. 

  double fn[6]; 
  { 
    const double t0[6] = {fluid[0], fluid[1], fluid[2], fluid[3], fluid[4], fluid[5]};
    const double t1[6] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5]};
    fn[0] = t1[0]; 
    fn[1] = t1[1]; 
    fn[2] = t1[2]; 
    fn[3] = t1[3]; 
    fn[4] = t1[4]; 
    fn[5] = t1[5]; 
  } 
  { 
    const double t0[6] = {leg[0]*fn[0] + leg[2]*fn[2] + leg[4]*fn[4], leg[1]*fn[1] + leg[3]*fn[3] + leg[5]*fn[5], leg[6]*fn[0] + leg[8]*fn[2] + leg[10]*fn[4], leg[7]*fn[1] + leg[9]*fn[3] + leg[11]*fn[5], leg[12]*fn[0] + leg[14]*fn[2] + leg[16]*fn[4], leg[13]*fn[1] + leg[15]*fn[3] + leg[17]*fn[5]};
    const double t1[6] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4]};
    phys[1] = 0.5*t1[1]; 
    phys[3] = 0.5*t1[3]; 
    phys[5] = 0.5*t1[5]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 2.0*(avg_mat[0]*fluid[0] + avg_mat[1]*fluid[2] + avg_mat[2]*fluid[4]); 
  phys[2] = 2.0*(avg_mat[3]*fluid[0] + avg_mat[4]*fluid[2] + avg_mat[5]*fluid[4]); 
  phys[4] = 2.0*(avg_mat[6]*fluid[0] + avg_mat[7]*fluid[2] + avg_mat[8]*fluid[4]); 
} 
