#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_nodes_3x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals) 
{ 
  // fluid: component of the evolved state. 
  // vals[k]: its values times 2^(3/2), at interior Gauss-Legendre node k for k < 8, then at the 
  //   4 surface Gauss-Legendre nodes of the lower and of the upper face of each direction. 

  { 
    const double t0[8] = {fluid[0], fluid[1], fluid[2], fluid[4], fluid[3], fluid[5], fluid[6], fluid[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    vals[0] = t3[0]; 
    vals[4] = t3[1]; 
    vals[2] = t3[2]; 
    vals[6] = t3[3]; 
    vals[1] = t3[4]; 
    vals[5] = t3[5]; 
    vals[3] = t3[6]; 
    vals[7] = t3[7]; 
  } 
  { 
    const double t0[8] = {fluid[0], 1.7320508075688772*fluid[1], fluid[2], 1.7320508075688772*fluid[4], fluid[3], 1.7320508075688772*fluid[5], fluid[6], 1.7320508075688772*fluid[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    vals[8] = t3[0]; 
    vals[12] = t3[1]; 
    vals[10] = t3[2]; 
    vals[14] = t3[3]; 
    vals[9] = t3[4]; 
    vals[13] = t3[5]; 
    vals[11] = t3[6]; 
    vals[15] = t3[7]; 
  } 
  { 
    const double t0[8] = {fluid[0], fluid[1], 1.7320508075688772*fluid[2], 1.7320508075688772*fluid[4], fluid[3], fluid[5], 1.7320508075688772*fluid[6], 1.7320508075688772*fluid[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    vals[16] = t3[0]; 
    vals[18] = t3[1]; 
    vals[20] = t3[2]; 
    vals[22] = t3[3]; 
    vals[17] = t3[4]; 
    vals[19] = t3[5]; 
    vals[21] = t3[6]; 
    vals[23] = t3[7]; 
  } 
  { 
    const double t0[8] = {fluid[0], fluid[1], fluid[2], fluid[4], 1.7320508075688772*fluid[3], 1.7320508075688772*fluid[5], 1.7320508075688772*fluid[6], 1.7320508075688772*fluid[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    vals[24] = t3[0]; 
    vals[26] = t3[1]; 
    vals[25] = t3[2]; 
    vals[27] = t3[3]; 
    vals[28] = t3[4]; 
    vals[30] = t3[5]; 
    vals[29] = t3[6]; 
    vals[31] = t3[7]; 
  } 
} 
