#include <gkyl_dg_gyrokinetic_kernels.h> 
GKYL_CU_DH double dg_gyrokinetic_deltaf_vol_1x1v_ser_p1(const double *w, const double *dxv, const double *vmap, const double *vmapSq,
    const double q_, const double m_, const double *bmag, const double *phi,
    const double *dualcurlbhatoverB, const double *B3overB, const double *bioverJB,
    const double nonlin_fac, const double *f0, const double *fin, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // vmap: velocity space mapping.
  // vmapSq: velocity space mapping squared.
  // q_,m_: species charge and mass.
  // bmag: magnetic field amplitude.
  // phi: electrostatic potential .
  // nonlin_fac: =1 to include the nonlinear term, =0 for the linearized equation.
  // f0: Background distribution function.
  // fin: Perturbed distribution function.
  // out: output increment.

  double rdx2 = 2.0/dxv[0];
  double rdvpar2 = 2.0/dxv[1];

  double rdvpar2Sq = rdvpar2*rdvpar2;
  double dvparSq = dxv[1]*dxv[1];

  const double *bioverJB_x = &bioverJB[0]; 
  const double *bioverJB_y = &bioverJB[2]; 
  const double *bioverJB_z = &bioverJB[4]; 

  const double *dualcurlbhatoverB_x = &dualcurlbhatoverB[0]; 
  const double *dualcurlbhatoverB_y = &dualcurlbhatoverB[2]; 
  const double *dualcurlbhatoverB_z = &dualcurlbhatoverB[4]; 

  double hamil0[6] = {0.}; 
  hamil0[0] = 0.7071067811865475*vmapSq[0]*m_; 
  hamil0[2] = 0.7071067811865475*vmapSq[1]*m_; 
  hamil0[4] = 0.7071067811865475*vmapSq[2]*m_; 

  double hamil1[6] = {0.}; 
  hamil1[0] = 1.4142135623730951*phi[0]*q_; 
  hamil1[1] = 1.4142135623730951*phi[1]*q_; 

  double vmap2 = vmap[1]*vmap[1]; 

  double hamil2[2] = {0.}; 
  hamil2[0] = hamil0[2]*hamil0[2]; 
  hamil2[1] = hamil0[4]*hamil0[4]; 

  double alpha0x[6] = {0.}; 
  alpha0x[0] = (B3overB[0]*hamil0[2]*rdx2)/(vmap[1]*m_); 
  alpha0x[1] = (B3overB[1]*hamil0[2]*rdx2)/(vmap[1]*m_); 
  alpha0x[2] = (2.23606797749979*B3overB[0]*hamil0[4]*rdx2)/(vmap[1]*m_); 
  alpha0x[3] = (2.23606797749979*B3overB[1]*hamil0[4]*rdx2)/(vmap[1]*m_); 

  double alpha1x[6] = {0.}; 

  double alphax[6] = {0.}; 
  alphax[0] = alpha0x[0]; 
  alphax[1] = alpha0x[1]; 
  alphax[2] = alpha0x[2]; 
  alphax[3] = alpha0x[3]; 


  out[1] += 0.8660254037844386*(alphax[3]*fin[3]+alphax[2]*fin[2]+alphax[1]*fin[1]+alphax[0]*fin[0]); 
  out[3] += 0.7745966692414834*alphax[3]*fin[5]+0.7745966692414833*alphax[2]*fin[4]+0.8660254037844386*(alphax[1]*fin[3]+fin[1]*alphax[3]+alphax[0]*fin[2]+fin[0]*alphax[2]); 
  out[5] += 0.8660254037844386*alphax[1]*fin[5]+0.8660254037844387*alphax[0]*fin[4]+0.7745966692414834*(alphax[3]*fin[3]+alphax[2]*fin[2]); 

  double alpha0vpar[6] = {0.}; 

  double alpha1vpar[6] = {0.}; 
  alpha1vpar[0] = -((1.0*B3overB[0]*hamil1[1]*rdx2)/(vmap[1]*m_)); 
  alpha1vpar[1] = -((1.0*B3overB[1]*hamil1[1]*rdx2)/(vmap[1]*m_)); 

  double alphavpar[6] = {0.}; 
  alphavpar[0] = alpha1vpar[0]*nonlin_fac; 
  alphavpar[1] = alpha1vpar[1]*nonlin_fac; 


  out[2] += 0.8660254037844386*(alphavpar[1]*fin[1]+alpha1vpar[1]*f0[1]+alphavpar[0]*fin[0]+alpha1vpar[0]*f0[0]); 
  out[3] += 0.8660254037844386*(alphavpar[0]*fin[1]+alpha1vpar[0]*f0[1]+fin[0]*alphavpar[1]+f0[0]*alpha1vpar[1]); 
  out[4] += 1.9364916731037085*(alphavpar[1]*fin[3]+alpha1vpar[1]*f0[3]+alphavpar[0]*fin[2]+alpha1vpar[0]*f0[2]); 
  out[5] += 1.9364916731037085*(alphavpar[0]*fin[3]+alpha1vpar[0]*f0[3]+alphavpar[1]*fin[2]+alpha1vpar[1]*f0[2]); 

  return 0.; 
} 
