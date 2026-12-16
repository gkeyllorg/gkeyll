#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_scalar_2x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // rjac[n]: reciprocal of the Jacobian at node n. 
  // avg_fac: reciprocal of the sum of the Jacobian over the nodes. 
  // fluid: scalar density of the evolved state. 
  // phys: the density over the Jacobian. 

  double fn[4]; 
  { 
    const double t0[4] = {fluid[0], fluid[1], fluid[2], fluid[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    fn[0] = t2[0]; 
    fn[1] = t2[2]; 
    fn[2] = t2[1]; 
    fn[3] = t2[3]; 
  } 
  { 
    const double t0[4] = {rjac[0]*fn[0], rjac[2]*fn[2], rjac[1]*fn[1], rjac[3]*fn[3]};
    const double t1[4] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2]};
    const double t2[4] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1]};
    phys[1] = 0.25*t2[1]; 
    phys[2] = 0.25*t2[2]; 
    phys[3] = 0.25*t2[3]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 4.0*avg_fac*fluid[0]; 
} 
