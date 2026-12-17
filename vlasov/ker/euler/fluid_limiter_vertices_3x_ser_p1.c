#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_vertices_3x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals) 
{ 
  // fluid: component of the evolved state. 
  // vals[k]: its value at vertex k of the cell (row-major), times 2^(3/2). 

  { 
    const double t0[8] = {fluid[0], 1.7320508075688772*fluid[1], 1.7320508075688772*fluid[2], 3.0*fluid[4], 1.7320508075688772*fluid[3], 3.0*fluid[5], 3.0*fluid[6], 5.196152422706631*fluid[7]};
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
} 
