#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_nodes_2x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals) 
{ 
  // fluid: component of the evolved state. 
  // vals[k]: its values times 2^(2/2), at interior Gauss-Legendre node k for k < 4, then at the 
  //   2 surface Gauss-Legendre nodes of the lower and of the upper face of each direction. 

  { 
    const double t0[4] = {fluid[0], fluid[1], fluid[2], fluid[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    vals[0] = t2[0]; 
    vals[2] = t2[1]; 
    vals[1] = t2[2]; 
    vals[3] = t2[3]; 
  } 
  { 
    const double t0[4] = {fluid[0], 1.7320508075688772*fluid[1], fluid[2], 1.7320508075688772*fluid[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    vals[4] = t2[0]; 
    vals[6] = t2[1]; 
    vals[5] = t2[2]; 
    vals[7] = t2[3]; 
  } 
  { 
    const double t0[4] = {fluid[0], fluid[1], 1.7320508075688772*fluid[2], 1.7320508075688772*fluid[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    vals[8] = t2[0]; 
    vals[9] = t2[1]; 
    vals[10] = t2[2]; 
    vals[11] = t2[3]; 
  } 
} 
