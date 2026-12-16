#include <gkyl_fluid_limiter_kernels.h> 
GKYL_CU_DH void fluid_limiter_change_scalar_1x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid) 
{ 
  // jac[n]: Jacobian at node n. 
  // avg_fac: reciprocal of the sum of jac over the nodes. 
  // dphys: change of the density over the Jacobian. 
  // fluid: scalar density of the evolved state, whose cell average is kept. 

  double dn[2]; 
  { 
    const double t0[2] = {dphys[0], dphys[1]};
    const double t1[2] = {t0[0]-t0[1], t0[0]+t0[1]};
    dn[0] = t1[0]; 
    dn[1] = t1[1]; 
  } 

  // Constant change of the physical state with the same change of the cell average. 
  const double beta = avg_fac*(jac[0]*dn[0] + jac[1]*dn[1]); 

  { 
    const double t0[2] = {jac[0]*(dn[0] - beta), jac[1]*(dn[1] - beta)};
    const double t1[2] = {t0[0]+t0[1], t0[1]-t0[0]};
    fluid[1] += 0.5*t1[1]; 
  } 
} 
