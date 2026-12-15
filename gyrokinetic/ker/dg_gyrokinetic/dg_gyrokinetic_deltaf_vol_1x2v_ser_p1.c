#include <gkyl_dg_gyrokinetic_kernels.h> 
GKYL_CU_DH double dg_gyrokinetic_deltaf_vol_1x2v_ser_p1(const double *w, const double *dxv, const double *vmap, const double *vmapSq,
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
  double rdmu2 = 2.0/dxv[2];

  double rdvpar2Sq = rdvpar2*rdvpar2;
  double dvparSq = dxv[1]*dxv[1];

  const double *bioverJB_1 = &bioverJB[0]; 
  const double *bioverJB_2 = &bioverJB[2]; 
  const double *bioverJB_3 = &bioverJB[4]; 

  const double *dualcurlbhatoverB_1 = &dualcurlbhatoverB[0]; 
  const double *dualcurlbhatoverB_2 = &dualcurlbhatoverB[2]; 
  const double *dualcurlbhatoverB_3 = &dualcurlbhatoverB[4]; 

  double hamil0[6] = {0.}; 
  hamil0[0] = vmapSq[0]*m_+1.4142135623730951*bmag[0]*vmap[2]; 
  hamil0[1] = 1.4142135623730951*bmag[1]*vmap[2]; 
  hamil0[2] = vmapSq[1]*m_; 
  hamil0[3] = 1.4142135623730951*bmag[0]*vmap[3]; 
  hamil0[4] = 1.4142135623730951*bmag[1]*vmap[3]; 
  hamil0[5] = vmapSq[2]*m_; 

  double hamil1[2] = {0.}; 
  hamil1[0] = 2.0*phi[0]*q_; 
  hamil1[1] = 2.0*phi[1]*q_; 

  double vmap2 = vmap[1]*vmap[1]; 

  double hamil2[2] = {0.}; 
  hamil2[0] = hamil0[2]*hamil0[2]; 
  hamil2[1] = hamil0[5]*hamil0[5]; 

  double alpha0x[4] = {0.}; 
  alpha0x[0] = (B3overB[0]*hamil0[2]*rdx2)/(vmap[1]*m_); 
  alpha0x[1] = (B3overB[1]*hamil0[2]*rdx2)/(vmap[1]*m_); 
  alpha0x[2] = (2.23606797749979*B3overB[0]*hamil0[5]*rdx2)/(vmap[1]*m_); 
  alpha0x[3] = (2.23606797749979*B3overB[1]*hamil0[5]*rdx2)/(vmap[1]*m_); 


  double alphax[4] = {0.}; 
  alphax[0] = alpha0x[0]; 
  alphax[1] = alpha0x[1]; 
  alphax[2] = alpha0x[2]; 
  alphax[3] = alpha0x[3]; 


  out[1] += 0.6123724356957944*(alphax[3]*fin[4]+alphax[2]*fin[2]+alphax[1]*fin[1]+alphax[0]*fin[0]); 
  out[4] += 0.5477225575051661*(alphax[3]*fin[9]+alphax[2]*fin[8])+0.6123724356957944*(alphax[1]*fin[4]+fin[1]*alphax[3]+alphax[0]*fin[2]+fin[0]*alphax[2]); 
  out[5] += 0.6123724356957944*(alphax[3]*fin[7]+alphax[2]*fin[6]+alphax[1]*fin[5]+alphax[0]*fin[3]); 
  out[7] += 0.5477225575051661*(alphax[3]*fin[11]+alphax[2]*fin[10])+0.6123724356957944*(alphax[1]*fin[7]+alphax[0]*fin[6]+alphax[3]*fin[5]+alphax[2]*fin[3]); 
  out[9] += 0.6123724356957944*(alphax[1]*fin[9]+alphax[0]*fin[8])+0.5477225575051661*(alphax[3]*fin[4]+alphax[2]*fin[2]); 
  out[11] += 0.6123724356957944*(alphax[1]*fin[11]+alphax[0]*fin[10])+0.5477225575051661*(alphax[3]*fin[7]+alphax[2]*fin[6]); 

  double alpha0vpar[4] = {0.}; 
  alpha0vpar[0] = -((1.0*B3overB[0]*hamil0[1]*rdx2)/(vmap[1]*m_)); 
  alpha0vpar[1] = -((1.0*B3overB[1]*hamil0[1]*rdx2)/(vmap[1]*m_)); 
  alpha0vpar[2] = -((1.0*B3overB[0]*hamil0[4]*rdx2)/(vmap[1]*m_)); 
  alpha0vpar[3] = -((1.0*B3overB[1]*hamil0[4]*rdx2)/(vmap[1]*m_)); 

  double alpha1vpar[2] = {0.}; 
  alpha1vpar[0] = -((1.0*B3overB[0]*hamil1[1]*rdx2)/(vmap[1]*m_)); 
  alpha1vpar[1] = -((1.0*B3overB[1]*hamil1[1]*rdx2)/(vmap[1]*m_)); 

  double alphavpar[4] = {0.}; 
  alphavpar[0] = alpha1vpar[0]*nonlin_fac+alpha0vpar[0]; 
  alphavpar[1] = alpha1vpar[1]*nonlin_fac+alpha0vpar[1]; 
  alphavpar[2] = alpha0vpar[2]; 
  alphavpar[3] = alpha0vpar[3]; 


  out[2] += 0.6123724356957944*(alphavpar[3]*fin[5]+alphavpar[2]*fin[3]+alphavpar[1]*fin[1]+alpha1vpar[1]*f0[1]+alphavpar[0]*fin[0]+alpha1vpar[0]*f0[0]); 
  out[4] += 0.6123724356957944*(alphavpar[2]*fin[5]+alphavpar[3]*fin[3]+alphavpar[0]*fin[1]+alpha1vpar[0]*f0[1]+fin[0]*alphavpar[1]+f0[0]*alpha1vpar[1]); 
  out[6] += 0.6123724356957944*(alphavpar[1]*fin[5]+alpha1vpar[1]*f0[5]+alphavpar[0]*fin[3]+alpha1vpar[0]*f0[3]+fin[1]*alphavpar[3]+fin[0]*alphavpar[2]); 
  out[7] += 0.6123724356957944*(alphavpar[0]*fin[5]+alpha1vpar[0]*f0[5]+alphavpar[1]*fin[3]+alpha1vpar[1]*f0[3]+fin[0]*alphavpar[3]+fin[1]*alphavpar[2]); 
  out[8] += 1.369306393762915*(alphavpar[3]*fin[7]+alphavpar[2]*fin[6]+alphavpar[1]*fin[4]+alpha1vpar[1]*f0[4]+alphavpar[0]*fin[2]+alpha1vpar[0]*f0[2]); 
  out[9] += 1.369306393762915*(alphavpar[2]*fin[7]+alphavpar[3]*fin[6]+alphavpar[0]*fin[4]+alpha1vpar[0]*f0[4]+alphavpar[1]*fin[2]+alpha1vpar[1]*f0[2]); 
  out[10] += 1.369306393762915*(alphavpar[1]*fin[7]+alpha1vpar[1]*f0[7]+alphavpar[0]*fin[6]+alpha1vpar[0]*f0[6]+alphavpar[3]*fin[4]+alphavpar[2]*fin[2]); 
  out[11] += 1.369306393762915*(alphavpar[0]*fin[7]+alpha1vpar[0]*f0[7]+alphavpar[1]*fin[6]+alpha1vpar[1]*f0[6]+alphavpar[2]*fin[4]+fin[2]*alphavpar[3]); 

  return 0.; 
} 
