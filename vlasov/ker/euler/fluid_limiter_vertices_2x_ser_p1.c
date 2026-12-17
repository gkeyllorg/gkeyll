#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_vertices_2x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals) 
{ 
  // fluid: component of the evolved state. 
  // vals[k]: its value at vertex k of the cell (row-major), times 2^(2/2). 

  { 
    const double t0[4] = {fluid[0], 1.7320508075688772*fluid[1], 1.7320508075688772*fluid[2], 3.0*fluid[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    vals[0] = t2[0]; 
    vals[2] = t2[1]; 
    vals[1] = t2[2]; 
    vals[3] = t2[3]; 
  } 
} 
