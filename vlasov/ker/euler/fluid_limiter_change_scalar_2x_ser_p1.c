#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_scalar_2x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // jac[n]: Jacobian at node n. 
  // avg_fac: reciprocal of the sum of jac over the nodes. 
  // dphys: change of the density over the Jacobian. 
  // fluid: scalar density of the evolved state, whose cell average is kept. 

  double dn[4]; 
  { 
    const double t0[4] = {dphys[0], dphys[1], dphys[2], dphys[3]};
    const double t1[4] = {t0[0]-t0[1], t0[0]+t0[1], t0[2]-t0[3], t0[2]+t0[3]};
    const double t2[4] = {t1[0]-t1[2], t1[1]-t1[3], t1[0]+t1[2], t1[1]+t1[3]};
    dn[0] = t2[0]; 
    dn[1] = t2[2]; 
    dn[2] = t2[1]; 
    dn[3] = t2[3]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double beta = avg_fac*(jac[0]*dn[0] + jac[1]*dn[1] + jac[2]*dn[2] + jac[3]*dn[3]); 

  { 
    const double t0[4] = {jac[0]*(dn[0] - beta), jac[2]*(dn[2] - beta), jac[1]*(dn[1] - beta), jac[3]*(dn[3] - beta)};
    const double t1[4] = {t0[0]+t0[1], t0[1]-t0[0], t0[2]+t0[3], t0[3]-t0[2]};
    const double t2[4] = {t1[0]+t1[2], t1[1]+t1[3], t1[2]-t1[0], t1[3]-t1[1]};
    fluid[1] += 0.25*t2[1]; 
    fluid[2] += 0.25*t2[2]; 
    fluid[3] += 0.25*t2[3]; 
  } 
} 
