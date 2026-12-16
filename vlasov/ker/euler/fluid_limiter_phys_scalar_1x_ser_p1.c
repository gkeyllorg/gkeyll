#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_scalar_1x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // rjac[n]: reciprocal of the Jacobian at node n. 
  // avg_fac: reciprocal of the sum of the Jacobian over the nodes. 
  // fluid: scalar density of the evolved state. 
  // phys: the density over the Jacobian. 

  double fn[2]; 
  { 
    const double t0[2] = {fluid[0], fluid[1]};
    const double t1[2] = {t0[0]-t0[1], t0[0]+t0[1]};
    fn[0] = t1[0]; 
    fn[1] = t1[1]; 
  } 
  { 
    const double t0[2] = {rjac[0]*fn[0], rjac[1]*fn[1]};
    const double t1[2] = {t0[0]+t0[1], t0[1]-t0[0]};
    phys[1] = 0.5*t1[1]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 2.0*avg_fac*fluid[0]; 
} 
