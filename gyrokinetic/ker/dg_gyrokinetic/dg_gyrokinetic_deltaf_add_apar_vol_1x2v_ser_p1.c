#include <gkyl_dg_gyrokinetic_kernels.h> 
GKYL_CU_DH double dg_gyrokinetic_deltaf_add_apar_vol_1x2v_ser_p1(const double *w, const double *dxv, const double *vmap, const double *vmapSq,
    const double q_, const double m_, const double *bmag, const double *jacobtot_inv, const double *dualcurlbhatoverB, const double *bioverJB,
    const double *b_i, const double *phi, const double *apar, const double nonlin_fac, const double *f0, const double *fin, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // vmap: velocity space mapping.
  // vmapSq: velocity space mapping squared.
  // q_,m_: species charge and mass.
  // bmag: magnetic field amplitude.
  // jacobtot_inv: reciprocal of the conf-space jacobian time the guiding center coordinate Jacobian.
  // dualcurlbhatoverB: dual curl of bhat over B.
  // bioverJB: b_i over J times B.
  // b_i: covariant components of the field aligned unit vector.
  // apar: parallel component of magnetic vector potential.
  // phi: electrostatic potential .
  // nonlin_fac: =1 to include the nonlinear term, =0 for the linearized equation.
  // f0: Background distribution function.
  // fin: Perturbed distribution function.
  // out: output increment.

  double rdx2 = 2.0/dxv[0];
  double rdvpar2 = 2.0/dxv[1];
  double rdmu2 = 2.0/dxv[2];


  const double *b_1 = &b_i[0];
  const double *b_2 = &b_i[2];
  const double *b_3 = &b_i[4];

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













  return 0.; 
} 
