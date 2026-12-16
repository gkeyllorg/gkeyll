#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_scalar_3x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // jac[n]: Jacobian at node n. 
  // avg_fac: reciprocal of the sum of jac over the nodes. 
  // dphys: change of the density over the Jacobian. 
  // fluid: scalar density of the evolved state, whose cell average is kept. 

  double dn[8]; 
  { 
    const double t0[8] = {dphys[0], dphys[1], dphys[2], dphys[4], dphys[3], dphys[5], dphys[6], dphys[7]};
    const double t1[8] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3], t0[4]-t0[5], t0[4]+t0[5], t0[6]-t0[7], t0[6]+t0[7]};
    const double t2[8] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3], t1[4]-t1[6], t1[5]-t1[7], t1[4]+t1[6], t1[5]+t1[7]};
    const double t3[8] = {t2[0]-t2[4], t2[1]-t2[5], t2[2]-t2[6], t2[3]-t2[7], t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7]};
    dn[0] = t3[0]; 
    dn[1] = t3[4]; 
    dn[2] = t3[2]; 
    dn[3] = t3[6]; 
    dn[4] = t3[1]; 
    dn[5] = t3[5]; 
    dn[6] = t3[3]; 
    dn[7] = t3[7]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double beta = avg_fac*(jac[0]*dn[0] + jac[1]*dn[1] + jac[2]*dn[2] + jac[3]*dn[3] + jac[4]*dn[4] + jac[5]*dn[5] + jac[6]*dn[6] + jac[7]*dn[7]); 

  { 
    const double t0[8] = {jac[0]*(dn[0] - beta), jac[4]*(dn[4] - beta), jac[2]*(dn[2] - beta), jac[6]*(dn[6] - beta), jac[1]*(dn[1] - beta), jac[5]*(dn[5] - beta), jac[3]*(dn[3] - beta), jac[7]*(dn[7] - beta)};
    const double t1[8] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2], t0[4]+t0[5], t0[5]-t0[4], t0[6]+t0[7], t0[7]-t0[6]};
    const double t2[8] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1], t1[4]+t1[6], t1[5]+t1[7], t1[6]-t1[4], t1[7]-t1[5]};
    const double t3[8] = {t2[0]+t2[4], t2[1]+t2[5], t2[2]+t2[6], t2[3]+t2[7], t2[4]-t2[0], t2[5]-t2[1], t2[6]-t2[2], t2[7]-t2[3]};
    fluid[1] += 0.125*t3[1]; 
    fluid[2] += 0.125*t3[2]; 
    fluid[4] += 0.125*t3[3]; 
    fluid[3] += 0.125*t3[4]; 
    fluid[5] += 0.125*t3[5]; 
    fluid[6] += 0.125*t3[6]; 
    fluid[7] += 0.125*t3[7]; 
  } 
} 
