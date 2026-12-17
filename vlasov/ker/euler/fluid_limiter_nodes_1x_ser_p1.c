#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_nodes_1x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals) 
{ 
  // fluid: component of the evolved state. 
  // vals[k]: its values times 2^(1/2), at interior Gauss-Legendre node k for k < 2, then at the 
  //   1 surface Gauss-Legendre nodes of the lower and of the upper face of each direction. 

  { 
    const double t0[2] = {fluid[0], fluid[1]};
    const double t1[2] = {t0[0]-t0[1], t0[0]+t0[1]};
    vals[0] = t1[0]; 
    vals[1] = t1[1]; 
  } 
  { 
    const double t0[2] = {fluid[0], 1.7320508075688772*fluid[1]};
    const double t1[2] = {t0[0]-t0[1], t0[0]+t0[1]};
    vals[2] = t1[0]; 
    vals[3] = t1[1]; 
  } 
} 
