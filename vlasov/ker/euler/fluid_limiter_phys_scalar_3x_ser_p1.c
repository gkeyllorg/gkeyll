#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_phys_scalar_3x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys) 
{ 
  // rjac[n]: reciprocal of the Jacobian at node n. 
  // avg_fac: reciprocal of the sum of the Jacobian over the nodes. 
  // fluid: scalar density of the evolved state. 
  // phys: the density over the Jacobian. 

  double fn[8]; 
  { 
    const double t0[8] = {fluid[0], fluid[1], fluid[2], fluid[4], fluid[3], fluid[5], fluid[6], fluid[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    fn[0] = t3[0]; 
    fn[1] = t3[4]; 
    fn[2] = t3[2]; 
    fn[3] = t3[6]; 
    fn[4] = t3[1]; 
    fn[5] = t3[5]; 
    fn[6] = t3[3]; 
    fn[7] = t3[7]; 
  } 
  { 
    const double t0[8] = {rjac[0]*fn[0], rjac[4]*fn[4], rjac[2]*fn[2], rjac[6]*fn[6], rjac[1]*fn[1], rjac[5]*fn[5], rjac[3]*fn[3], rjac[7]*fn[7]};
    const double t1[8] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6]};
    const double t2[8] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5]};
    const double t3[8] = {t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[4]-t2[0], t2[5]-t2[1], t2[6]-t2[2], t2[7]-t2[3]};
    phys[1] = 0.125*t3[1]; 
    phys[2] = 0.125*t3[2]; 
    phys[4] = 0.125*t3[3]; 
    phys[3] = 0.125*t3[4]; 
    phys[5] = 0.125*t3[5]; 
    phys[6] = 0.125*t3[6]; 
    phys[7] = 0.125*t3[7]; 
  } 

  // Constant physical state whose evolved state has the cell average of the cell. 
  phys[0] = 8.0*avg_fac*fluid[0]; 
} 
