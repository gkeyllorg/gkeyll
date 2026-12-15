#include <gkyl_gk_collisionless_flux_kernels.h> 
GKYL_CU_DH double gk_collisionless_flux_deltaf_surfvpar_2x2v_ser_p1(
  const double *w, const double *dxv, 
  const double *vmap_prime_l, const double *vmap_prime_r,
  const double *vmap, const double *vmapSq, const double q_, const double m_,
  const struct gkyl_dg_vol_geom *dgv, const struct gkyl_gk_dg_vol_geom *gkdgv,
  const double *bmag, const double *phi, const double *apar, const double *apardot, const double nonlin_fac,
  const double *Jf0L, const double *Jf0R, const double *JfL, const double *JfR,
  double* GKYL_RESTRICT flux_surf) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // vmap_prime_l,vmap_prime_r: velocity space mapping derivative in left and right cells.
  // vmap: velocity space mapping.
  // vmapSq: velocity space mapping squared.
  // q_,m_: species charge and mass.
  // dgv: volume DG geometry.
  // gkdgv: gyrokinetic volume DG geometry.
  // bmag: magnetic field amplitude.
  // phi: electrostatic potential.
  // apar: parallel component of vector potential.
  // apardot: time derivative of parallel component of vector potential.
  // nonlin_fac: =1 to include the nonlinear term, =0 for the linearized equation.
  // Jf0L: background distribution times total jacobian in left cell.
  // Jf0R: background distribution times total jacobian in right cell.
  // JfL: perturbed distribution times total jacobian in left cell.
  // JfR: perturbed distribution times total jacobian in right cell.
  // flux_surf: output surface phase space flux in each direction (cdim + 1 components).
  //            Note: Each cell owns their *lower* edge surface evaluation.

  double rdx2 = 2.0/dxv[0];
  double rdz2 = 2.0/dxv[1];
  double rdvpar2 = 2.0/dxv[2];

  double hamil0[10] = {0.}; 
  hamil0[0] = 1.4142135623730951*(vmapSq[0]*m_+bmag[0]*vmap[2]); 
  hamil0[1] = 1.4142135623730951*bmag[1]*vmap[2]; 
  hamil0[2] = 1.4142135623730951*bmag[2]*vmap[2]; 
  hamil0[3] = 1.4142135623730951*vmapSq[1]*m_; 
  hamil0[4] = 1.4142135623730951*bmag[0]*vmap[3]; 
  hamil0[5] = 1.4142135623730951*vmap[2]*bmag[3]; 
  hamil0[6] = 1.4142135623730951*bmag[1]*vmap[3]; 
  hamil0[7] = 1.4142135623730951*bmag[2]*vmap[3]; 
  hamil0[8] = 1.4142135623730951*bmag[3]*vmap[3]; 
  hamil0[9] = 1.4142135623730951*vmapSq[2]*m_; 

  double hamil1[4] = {0.}; 
  hamil1[0] = 2.0*phi[0]*q_; 
  hamil1[1] = 2.0*phi[1]*q_; 
  hamil1[2] = 2.0*phi[2]*q_; 
  hamil1[3] = 2.0*phi[3]*q_; 


  double gradH0xgradA_2[6] = {0.}; 
  gradH0xgradA_2[0] = (1.5*apar[1]*hamil0[2]-1.5*hamil0[1]*apar[2])*rdx2*rdz2; 
  gradH0xgradA_2[1] = (1.5*apar[1]*hamil0[5]-1.5*hamil0[1]*apar[3])*rdx2*rdz2; 
  gradH0xgradA_2[2] = (1.5*hamil0[2]*apar[3]-1.5*apar[2]*hamil0[5])*rdx2*rdz2; 
  gradH0xgradA_2[3] = (1.5*apar[1]*hamil0[7]-1.5*apar[2]*hamil0[6])*rdx2*rdz2; 
  gradH0xgradA_2[4] = (1.5*apar[1]*hamil0[8]-1.5*apar[3]*hamil0[6])*rdx2*rdz2; 
  gradH0xgradA_2[5] = (1.5*apar[3]*hamil0[7]-1.5*apar[2]*hamil0[8])*rdx2*rdz2; 


  double apargradH0_1[8] = {0.}; 
  apargradH0_1[0] = 0.8660254037844386*(apar[2]*hamil0[5]+apar[0]*hamil0[1])*rdx2; 
  apargradH0_1[1] = 0.8660254037844386*(apar[3]*hamil0[5]+apar[1]*hamil0[1])*rdx2; 
  apargradH0_1[2] = 0.8660254037844386*(apar[0]*hamil0[5]+hamil0[1]*apar[2])*rdx2; 
  apargradH0_1[3] = 0.8660254037844386*(apar[2]*hamil0[8]+apar[0]*hamil0[6])*rdx2; 
  apargradH0_1[4] = 0.8660254037844386*(apar[1]*hamil0[5]+hamil0[1]*apar[3])*rdx2; 
  apargradH0_1[5] = 0.8660254037844386*(apar[3]*hamil0[8]+apar[1]*hamil0[6])*rdx2; 
  apargradH0_1[6] = 0.8660254037844386*(apar[0]*hamil0[8]+apar[2]*hamil0[6])*rdx2; 
  apargradH0_1[7] = 0.8660254037844386*(apar[1]*hamil0[8]+apar[3]*hamil0[6])*rdx2; 


  double apargradH0_3[8] = {0.}; 
  apargradH0_3[0] = 0.8660254037844386*(apar[1]*hamil0[5]+apar[0]*hamil0[2])*rdz2; 
  apargradH0_3[1] = 0.8660254037844386*(apar[0]*hamil0[5]+apar[1]*hamil0[2])*rdz2; 
  apargradH0_3[2] = 0.8660254037844386*(apar[3]*hamil0[5]+apar[2]*hamil0[2])*rdz2; 
  apargradH0_3[3] = 0.8660254037844386*(apar[1]*hamil0[8]+apar[0]*hamil0[7])*rdz2; 
  apargradH0_3[4] = 0.8660254037844386*(apar[2]*hamil0[5]+hamil0[2]*apar[3])*rdz2; 
  apargradH0_3[5] = 0.8660254037844386*(apar[0]*hamil0[8]+apar[1]*hamil0[7])*rdz2; 
  apargradH0_3[6] = 0.8660254037844386*(apar[3]*hamil0[8]+apar[2]*hamil0[7])*rdz2; 
  apargradH0_3[7] = 0.8660254037844386*(apar[2]*hamil0[8]+apar[3]*hamil0[7])*rdz2; 


  double gradH1xgradA_2[3] = {0.}; 
  gradH1xgradA_2[0] = (1.5*apar[1]*hamil1[2]-1.5*hamil1[1]*apar[2])*rdx2*rdz2; 
  gradH1xgradA_2[1] = (1.5*apar[1]*hamil1[3]-1.5*hamil1[1]*apar[3])*rdx2*rdz2; 
  gradH1xgradA_2[2] = (1.5*hamil1[2]*apar[3]-1.5*apar[2]*hamil1[3])*rdx2*rdz2; 


  double apargradH1_1[4] = {0.}; 
  apargradH1_1[0] = 0.8660254037844386*(apar[2]*hamil1[3]+apar[0]*hamil1[1])*rdx2; 
  apargradH1_1[1] = 0.8660254037844386*(apar[3]*hamil1[3]+apar[1]*hamil1[1])*rdx2; 
  apargradH1_1[2] = 0.8660254037844386*(apar[0]*hamil1[3]+hamil1[1]*apar[2])*rdx2; 
  apargradH1_1[3] = 0.8660254037844386*(apar[1]*hamil1[3]+hamil1[1]*apar[3])*rdx2; 


  double apargradH1_3[4] = {0.}; 
  apargradH1_3[0] = 0.8660254037844386*(apar[1]*hamil1[3]+apar[0]*hamil1[2])*rdz2; 
  apargradH1_3[1] = 0.8660254037844386*(apar[0]*hamil1[3]+apar[1]*hamil1[2])*rdz2; 
  apargradH1_3[2] = 0.8660254037844386*(apar[3]*hamil1[3]+apar[2]*hamil1[2])*rdz2; 
  apargradH1_3[3] = 0.8660254037844386*(apar[2]*hamil1[3]+hamil1[2]*apar[3])*rdz2; 

  double *flux_surf_nodal = &flux_surf[24]; 
  double cfl = 0.0; 
  double bmag_quad = 0.0; 
  double B3_quad = 0.0; 
  double dualcurlbhat_quad[3] = {0.0}; 
  double alpha_quad = 0.0; 
  double JfL_quad = 0.0; 
  double JfR_quad = 0.0; 
  double Jfavg_quad = 0.0; 
  double Jfjump_quad = 0.0; 
  double bioverJB_quad[3] = {0.0}; 
  double alpha0_quad = 0.0; 
  double alpha1_quad = 0.0; 
  double alpha2_quad = 0.0; 
  double alphaf0_quad = 0.0; 
  double upw0_quad = 0.0; 
  double Jf0L_quad = 0.0; 
  double Jf0R_quad = 0.0; 
  double Jf0avg_quad = 0.0; 
  double Jf0jump_quad = 0.0; 

  bmag_quad = gkdgv[0].bmag; 
  B3_quad = gkdgv[0].B3; 
  dualcurlbhat_quad[0] = gkdgv[0].dualcurlbhat.x[0]; 
  dualcurlbhat_quad[1] = gkdgv[0].dualcurlbhat.x[1]; 
  dualcurlbhat_quad[2] = gkdgv[0].dualcurlbhat.x[2]; 
  bioverJB_quad[0] = gkdgv[0].bioverJB.x[0]; 
  bioverJB_quad[1] = gkdgv[0].bioverJB.x[1]; 
  bioverJB_quad[2] = gkdgv[0].bioverJB.x[2]; 

  alpha0_quad = -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[6]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[1]-0.4330127018922193*hamil1[3])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH0_1[7])+0.25*apargradH0_1[6]+0.25*apargradH0_1[5]+0.25*apargradH0_1[4]-0.25*apargradH0_1[3]-0.25*apargradH0_1[2]-0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(0.25*gradH0xgradA_2[5]+0.25*gradH0xgradA_2[4]-0.25*gradH0xgradA_2[3]-0.25*gradH0xgradA_2[2]-0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(0.5*apardot[3]-0.5*apardot[2]-0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.25*apargradH1_1[3]-0.25*apargradH1_1[2]-0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH1xgradA_2[2])-0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (-(0.5590169943749476*JfL[23])+0.5590169943749475*JfL[22]+0.5590169943749475*JfL[21]+0.5590169943749475*JfL[20]-0.5590169943749476*JfL[19]-0.5590169943749476*JfL[18]-0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]-0.4330127018922193*JfL[15]+0.4330127018922193*JfL[14]+0.4330127018922193*JfL[13]-0.25*JfL[12]+0.4330127018922193*JfL[11]-0.4330127018922193*JfL[10]+0.25*JfL[9]+0.25*JfL[8]-0.4330127018922193*JfL[7]-0.4330127018922193*JfL[6]+0.25*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[3]-0.25*JfL[2]-0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (-(0.5590169943749476*JfR[23])+0.5590169943749475*JfR[22]+0.5590169943749475*JfR[21]+0.5590169943749475*JfR[20]-0.5590169943749476*JfR[19]-0.5590169943749476*JfR[18]-0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]+0.4330127018922193*JfR[15]-0.4330127018922193*JfR[14]-0.4330127018922193*JfR[13]-0.25*JfR[12]-0.4330127018922193*JfR[11]+0.4330127018922193*JfR[10]+0.25*JfR[9]+0.25*JfR[8]+0.4330127018922193*JfR[7]+0.4330127018922193*JfR[6]+0.25*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[3]-0.25*JfR[2]-0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (-(0.5590169943749476*Jf0L[23])+0.5590169943749475*Jf0L[22]+0.5590169943749475*Jf0L[21]+0.5590169943749475*Jf0L[20]-0.5590169943749476*Jf0L[19]-0.5590169943749476*Jf0L[18]-0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]-0.4330127018922193*Jf0L[15]+0.4330127018922193*Jf0L[14]+0.4330127018922193*Jf0L[13]-0.25*Jf0L[12]+0.4330127018922193*Jf0L[11]-0.4330127018922193*Jf0L[10]+0.25*Jf0L[9]+0.25*Jf0L[8]-0.4330127018922193*Jf0L[7]-0.4330127018922193*Jf0L[6]+0.25*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]-0.25*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (-(0.5590169943749476*Jf0R[23])+0.5590169943749475*Jf0R[22]+0.5590169943749475*Jf0R[21]+0.5590169943749475*Jf0R[20]-0.5590169943749476*Jf0R[19]-0.5590169943749476*Jf0R[18]-0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]+0.4330127018922193*Jf0R[15]-0.4330127018922193*Jf0R[14]-0.4330127018922193*Jf0R[13]-0.25*Jf0R[12]-0.4330127018922193*Jf0R[11]+0.4330127018922193*Jf0R[10]+0.25*Jf0R[9]+0.25*Jf0R[8]+0.4330127018922193*Jf0R[7]+0.4330127018922193*Jf0R[6]+0.25*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]-0.25*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[0] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  alpha0_quad = -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[6]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[1]-0.4330127018922193*hamil1[3])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (0.25*apargradH0_1[7]-0.25*apargradH0_1[6]-0.25*apargradH0_1[5]+0.25*apargradH0_1[4]+0.25*apargradH0_1[3]-0.25*apargradH0_1[2]-0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH0xgradA_2[5])-0.25*gradH0xgradA_2[4]+0.25*gradH0xgradA_2[3]-0.25*gradH0xgradA_2[2]-0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(0.5*apardot[3]-0.5*apardot[2]-0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.25*apargradH1_1[3]-0.25*apargradH1_1[2]-0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH1xgradA_2[2])-0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (0.5590169943749476*JfL[23]-0.5590169943749475*JfL[22]-0.5590169943749475*JfL[21]+0.5590169943749475*JfL[20]+0.5590169943749476*JfL[19]-0.5590169943749476*JfL[18]-0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]+0.4330127018922193*JfL[15]-0.4330127018922193*JfL[14]-0.4330127018922193*JfL[13]+0.25*JfL[12]+0.4330127018922193*JfL[11]+0.4330127018922193*JfL[10]-0.25*JfL[9]-0.25*JfL[8]-0.4330127018922193*JfL[7]-0.4330127018922193*JfL[6]+0.25*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[3]-0.25*JfL[2]-0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (0.5590169943749476*JfR[23]-0.5590169943749475*JfR[22]-0.5590169943749475*JfR[21]+0.5590169943749475*JfR[20]+0.5590169943749476*JfR[19]-0.5590169943749476*JfR[18]-0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]-0.4330127018922193*JfR[15]+0.4330127018922193*JfR[14]+0.4330127018922193*JfR[13]+0.25*JfR[12]-0.4330127018922193*JfR[11]-0.4330127018922193*JfR[10]-0.25*JfR[9]-0.25*JfR[8]+0.4330127018922193*JfR[7]+0.4330127018922193*JfR[6]+0.25*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[3]-0.25*JfR[2]-0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (0.5590169943749476*Jf0L[23]-0.5590169943749475*Jf0L[22]-0.5590169943749475*Jf0L[21]+0.5590169943749475*Jf0L[20]+0.5590169943749476*Jf0L[19]-0.5590169943749476*Jf0L[18]-0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]+0.4330127018922193*Jf0L[15]-0.4330127018922193*Jf0L[14]-0.4330127018922193*Jf0L[13]+0.25*Jf0L[12]+0.4330127018922193*Jf0L[11]+0.4330127018922193*Jf0L[10]-0.25*Jf0L[9]-0.25*Jf0L[8]-0.4330127018922193*Jf0L[7]-0.4330127018922193*Jf0L[6]+0.25*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]-0.25*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (0.5590169943749476*Jf0R[23]-0.5590169943749475*Jf0R[22]-0.5590169943749475*Jf0R[21]+0.5590169943749475*Jf0R[20]+0.5590169943749476*Jf0R[19]-0.5590169943749476*Jf0R[18]-0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]-0.4330127018922193*Jf0R[15]+0.4330127018922193*Jf0R[14]+0.4330127018922193*Jf0R[13]+0.25*Jf0R[12]-0.4330127018922193*Jf0R[11]-0.4330127018922193*Jf0R[10]-0.25*Jf0R[9]-0.25*Jf0R[8]+0.4330127018922193*Jf0R[7]+0.4330127018922193*Jf0R[6]+0.25*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]-0.25*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[1] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  bmag_quad = gkdgv[1].bmag; 
  B3_quad = gkdgv[1].B3; 
  dualcurlbhat_quad[0] = gkdgv[1].dualcurlbhat.x[0]; 
  dualcurlbhat_quad[1] = gkdgv[1].dualcurlbhat.x[1]; 
  dualcurlbhat_quad[2] = gkdgv[1].dualcurlbhat.x[2]; 
  bioverJB_quad[0] = gkdgv[1].bioverJB.x[0]; 
  bioverJB_quad[1] = gkdgv[1].bioverJB.x[1]; 
  bioverJB_quad[2] = gkdgv[1].bioverJB.x[2]; 

  alpha0_quad = -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[6]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (0.25*apargradH0_1[7]-0.25*apargradH0_1[6]+0.25*apargradH0_1[5]-0.25*apargradH0_1[4]-0.25*apargradH0_1[3]+0.25*apargradH0_1[2]-0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH0xgradA_2[5])+0.25*gradH0xgradA_2[4]-0.25*gradH0xgradA_2[3]+0.25*gradH0xgradA_2[2]-0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(-(0.5*apardot[3])+0.5*apardot[2]-0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH1_1[3])+0.25*apargradH1_1[2]-0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(0.25*gradH1xgradA_2[2]-0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (0.5590169943749476*JfL[23]-0.5590169943749475*JfL[22]+0.5590169943749475*JfL[21]-0.5590169943749475*JfL[20]-0.5590169943749476*JfL[19]+0.5590169943749476*JfL[18]-0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]+0.4330127018922193*JfL[15]-0.4330127018922193*JfL[14]+0.4330127018922193*JfL[13]+0.25*JfL[12]-0.4330127018922193*JfL[11]-0.4330127018922193*JfL[10]-0.25*JfL[9]+0.25*JfL[8]+0.4330127018922193*JfL[7]-0.4330127018922193*JfL[6]-0.25*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[3]+0.25*JfL[2]-0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (0.5590169943749476*JfR[23]-0.5590169943749475*JfR[22]+0.5590169943749475*JfR[21]-0.5590169943749475*JfR[20]-0.5590169943749476*JfR[19]+0.5590169943749476*JfR[18]-0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]-0.4330127018922193*JfR[15]+0.4330127018922193*JfR[14]-0.4330127018922193*JfR[13]+0.25*JfR[12]+0.4330127018922193*JfR[11]+0.4330127018922193*JfR[10]-0.25*JfR[9]+0.25*JfR[8]-0.4330127018922193*JfR[7]+0.4330127018922193*JfR[6]-0.25*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[3]+0.25*JfR[2]-0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (0.5590169943749476*Jf0L[23]-0.5590169943749475*Jf0L[22]+0.5590169943749475*Jf0L[21]-0.5590169943749475*Jf0L[20]-0.5590169943749476*Jf0L[19]+0.5590169943749476*Jf0L[18]-0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]+0.4330127018922193*Jf0L[15]-0.4330127018922193*Jf0L[14]+0.4330127018922193*Jf0L[13]+0.25*Jf0L[12]-0.4330127018922193*Jf0L[11]-0.4330127018922193*Jf0L[10]-0.25*Jf0L[9]+0.25*Jf0L[8]+0.4330127018922193*Jf0L[7]-0.4330127018922193*Jf0L[6]-0.25*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]+0.25*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (0.5590169943749476*Jf0R[23]-0.5590169943749475*Jf0R[22]+0.5590169943749475*Jf0R[21]-0.5590169943749475*Jf0R[20]-0.5590169943749476*Jf0R[19]+0.5590169943749476*Jf0R[18]-0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]-0.4330127018922193*Jf0R[15]+0.4330127018922193*Jf0R[14]-0.4330127018922193*Jf0R[13]+0.25*Jf0R[12]+0.4330127018922193*Jf0R[11]+0.4330127018922193*Jf0R[10]-0.25*Jf0R[9]+0.25*Jf0R[8]-0.4330127018922193*Jf0R[7]+0.4330127018922193*Jf0R[6]-0.25*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]+0.25*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[2] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  alpha0_quad = -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[6]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[7]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[2]-0.4330127018922193*hamil1[3])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH0_1[7])+0.25*apargradH0_1[6]-0.25*apargradH0_1[5]-0.25*apargradH0_1[4]+0.25*apargradH0_1[3]+0.25*apargradH0_1[2]-0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(0.25*gradH0xgradA_2[5]-0.25*gradH0xgradA_2[4]+0.25*gradH0xgradA_2[3]+0.25*gradH0xgradA_2[2]-0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(-(0.5*apardot[3])+0.5*apardot[2]-0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH1_1[3])+0.25*apargradH1_1[2]-0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(0.25*gradH1xgradA_2[2]-0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (-(0.5590169943749476*JfL[23])+0.5590169943749475*JfL[22]-0.5590169943749475*JfL[21]-0.5590169943749475*JfL[20]+0.5590169943749476*JfL[19]+0.5590169943749476*JfL[18]-0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]-0.4330127018922193*JfL[15]+0.4330127018922193*JfL[14]-0.4330127018922193*JfL[13]-0.25*JfL[12]-0.4330127018922193*JfL[11]+0.4330127018922193*JfL[10]+0.25*JfL[9]-0.25*JfL[8]+0.4330127018922193*JfL[7]-0.4330127018922193*JfL[6]-0.25*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[3]+0.25*JfL[2]-0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (-(0.5590169943749476*JfR[23])+0.5590169943749475*JfR[22]-0.5590169943749475*JfR[21]-0.5590169943749475*JfR[20]+0.5590169943749476*JfR[19]+0.5590169943749476*JfR[18]-0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]+0.4330127018922193*JfR[15]-0.4330127018922193*JfR[14]+0.4330127018922193*JfR[13]-0.25*JfR[12]+0.4330127018922193*JfR[11]-0.4330127018922193*JfR[10]+0.25*JfR[9]-0.25*JfR[8]-0.4330127018922193*JfR[7]+0.4330127018922193*JfR[6]-0.25*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[3]+0.25*JfR[2]-0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (-(0.5590169943749476*Jf0L[23])+0.5590169943749475*Jf0L[22]-0.5590169943749475*Jf0L[21]-0.5590169943749475*Jf0L[20]+0.5590169943749476*Jf0L[19]+0.5590169943749476*Jf0L[18]-0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]-0.4330127018922193*Jf0L[15]+0.4330127018922193*Jf0L[14]-0.4330127018922193*Jf0L[13]-0.25*Jf0L[12]-0.4330127018922193*Jf0L[11]+0.4330127018922193*Jf0L[10]+0.25*Jf0L[9]-0.25*Jf0L[8]+0.4330127018922193*Jf0L[7]-0.4330127018922193*Jf0L[6]-0.25*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]+0.25*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (-(0.5590169943749476*Jf0R[23])+0.5590169943749475*Jf0R[22]-0.5590169943749475*Jf0R[21]-0.5590169943749475*Jf0R[20]+0.5590169943749476*Jf0R[19]+0.5590169943749476*Jf0R[18]-0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]+0.4330127018922193*Jf0R[15]-0.4330127018922193*Jf0R[14]+0.4330127018922193*Jf0R[13]-0.25*Jf0R[12]+0.4330127018922193*Jf0R[11]-0.4330127018922193*Jf0R[10]+0.25*Jf0R[9]-0.25*Jf0R[8]-0.4330127018922193*Jf0R[7]+0.4330127018922193*Jf0R[6]-0.25*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]+0.25*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[3] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  bmag_quad = gkdgv[2].bmag; 
  B3_quad = gkdgv[2].B3; 
  dualcurlbhat_quad[0] = gkdgv[2].dualcurlbhat.x[0]; 
  dualcurlbhat_quad[1] = gkdgv[2].dualcurlbhat.x[1]; 
  dualcurlbhat_quad[2] = gkdgv[2].dualcurlbhat.x[2]; 
  bioverJB_quad[0] = gkdgv[2].bioverJB.x[0]; 
  bioverJB_quad[1] = gkdgv[2].bioverJB.x[1]; 
  bioverJB_quad[2] = gkdgv[2].bioverJB.x[2]; 

  alpha0_quad = -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((0.4330127018922193*hamil0[8]-0.4330127018922193*hamil0[6]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[1]-0.4330127018922193*hamil1[3])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (0.25*apargradH0_1[7]+0.25*apargradH0_1[6]-0.25*apargradH0_1[5]-0.25*apargradH0_1[4]-0.25*apargradH0_1[3]-0.25*apargradH0_1[2]+0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(0.25*gradH0xgradA_2[5]-0.25*gradH0xgradA_2[4]-0.25*gradH0xgradA_2[3]-0.25*gradH0xgradA_2[2]+0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(-(0.5*apardot[3])-0.5*apardot[2]+0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH1_1[3])-0.25*apargradH1_1[2]+0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH1xgradA_2[2])+0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (0.5590169943749476*JfL[23]+0.5590169943749475*JfL[22]-0.5590169943749475*JfL[21]-0.5590169943749475*JfL[20]-0.5590169943749476*JfL[19]-0.5590169943749476*JfL[18]+0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]+0.4330127018922193*JfL[15]+0.4330127018922193*JfL[14]-0.4330127018922193*JfL[13]+0.25*JfL[12]-0.4330127018922193*JfL[11]-0.4330127018922193*JfL[10]+0.25*JfL[9]-0.25*JfL[8]-0.4330127018922193*JfL[7]+0.4330127018922193*JfL[6]-0.25*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[3]-0.25*JfL[2]+0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (0.5590169943749476*JfR[23]+0.5590169943749475*JfR[22]-0.5590169943749475*JfR[21]-0.5590169943749475*JfR[20]-0.5590169943749476*JfR[19]-0.5590169943749476*JfR[18]+0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]-0.4330127018922193*JfR[15]-0.4330127018922193*JfR[14]+0.4330127018922193*JfR[13]+0.25*JfR[12]+0.4330127018922193*JfR[11]+0.4330127018922193*JfR[10]+0.25*JfR[9]-0.25*JfR[8]+0.4330127018922193*JfR[7]-0.4330127018922193*JfR[6]-0.25*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[3]-0.25*JfR[2]+0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (0.5590169943749476*Jf0L[23]+0.5590169943749475*Jf0L[22]-0.5590169943749475*Jf0L[21]-0.5590169943749475*Jf0L[20]-0.5590169943749476*Jf0L[19]-0.5590169943749476*Jf0L[18]+0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]+0.4330127018922193*Jf0L[15]+0.4330127018922193*Jf0L[14]-0.4330127018922193*Jf0L[13]+0.25*Jf0L[12]-0.4330127018922193*Jf0L[11]-0.4330127018922193*Jf0L[10]+0.25*Jf0L[9]-0.25*Jf0L[8]-0.4330127018922193*Jf0L[7]+0.4330127018922193*Jf0L[6]-0.25*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]-0.25*Jf0L[2]+0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (0.5590169943749476*Jf0R[23]+0.5590169943749475*Jf0R[22]-0.5590169943749475*Jf0R[21]-0.5590169943749475*Jf0R[20]-0.5590169943749476*Jf0R[19]-0.5590169943749476*Jf0R[18]+0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]-0.4330127018922193*Jf0R[15]-0.4330127018922193*Jf0R[14]+0.4330127018922193*Jf0R[13]+0.25*Jf0R[12]+0.4330127018922193*Jf0R[11]+0.4330127018922193*Jf0R[10]+0.25*Jf0R[9]-0.25*Jf0R[8]+0.4330127018922193*Jf0R[7]-0.4330127018922193*Jf0R[6]-0.25*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]-0.25*Jf0R[2]+0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[4] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  alpha0_quad = -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])+0.4330127018922193*hamil0[6]-0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[1]-0.4330127018922193*hamil1[3])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH0_1[7])-0.25*apargradH0_1[6]+0.25*apargradH0_1[5]-0.25*apargradH0_1[4]+0.25*apargradH0_1[3]-0.25*apargradH0_1[2]+0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH0xgradA_2[5])+0.25*gradH0xgradA_2[4]+0.25*gradH0xgradA_2[3]-0.25*gradH0xgradA_2[2]+0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(-(0.5*apardot[3])-0.5*apardot[2]+0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH1_1[3])-0.25*apargradH1_1[2]+0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH1xgradA_2[2])+0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (-(0.5590169943749476*JfL[23])-0.5590169943749475*JfL[22]+0.5590169943749475*JfL[21]-0.5590169943749475*JfL[20]+0.5590169943749476*JfL[19]-0.5590169943749476*JfL[18]+0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]-0.4330127018922193*JfL[15]-0.4330127018922193*JfL[14]+0.4330127018922193*JfL[13]-0.25*JfL[12]-0.4330127018922193*JfL[11]+0.4330127018922193*JfL[10]-0.25*JfL[9]+0.25*JfL[8]-0.4330127018922193*JfL[7]+0.4330127018922193*JfL[6]-0.25*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[3]-0.25*JfL[2]+0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (-(0.5590169943749476*JfR[23])-0.5590169943749475*JfR[22]+0.5590169943749475*JfR[21]-0.5590169943749475*JfR[20]+0.5590169943749476*JfR[19]-0.5590169943749476*JfR[18]+0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]+0.4330127018922193*JfR[15]+0.4330127018922193*JfR[14]-0.4330127018922193*JfR[13]-0.25*JfR[12]+0.4330127018922193*JfR[11]-0.4330127018922193*JfR[10]-0.25*JfR[9]+0.25*JfR[8]+0.4330127018922193*JfR[7]-0.4330127018922193*JfR[6]-0.25*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[3]-0.25*JfR[2]+0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (-(0.5590169943749476*Jf0L[23])-0.5590169943749475*Jf0L[22]+0.5590169943749475*Jf0L[21]-0.5590169943749475*Jf0L[20]+0.5590169943749476*Jf0L[19]-0.5590169943749476*Jf0L[18]+0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]-0.4330127018922193*Jf0L[15]-0.4330127018922193*Jf0L[14]+0.4330127018922193*Jf0L[13]-0.25*Jf0L[12]-0.4330127018922193*Jf0L[11]+0.4330127018922193*Jf0L[10]-0.25*Jf0L[9]+0.25*Jf0L[8]-0.4330127018922193*Jf0L[7]+0.4330127018922193*Jf0L[6]-0.25*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]-0.25*Jf0L[2]+0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (-(0.5590169943749476*Jf0R[23])-0.5590169943749475*Jf0R[22]+0.5590169943749475*Jf0R[21]-0.5590169943749475*Jf0R[20]+0.5590169943749476*Jf0R[19]-0.5590169943749476*Jf0R[18]+0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]+0.4330127018922193*Jf0R[15]+0.4330127018922193*Jf0R[14]-0.4330127018922193*Jf0R[13]-0.25*Jf0R[12]+0.4330127018922193*Jf0R[11]-0.4330127018922193*Jf0R[10]-0.25*Jf0R[9]+0.25*Jf0R[8]+0.4330127018922193*Jf0R[7]-0.4330127018922193*Jf0R[6]-0.25*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]-0.25*Jf0R[2]+0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[5] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  bmag_quad = gkdgv[3].bmag; 
  B3_quad = gkdgv[3].B3; 
  dualcurlbhat_quad[0] = gkdgv[3].dualcurlbhat.x[0]; 
  dualcurlbhat_quad[1] = gkdgv[3].dualcurlbhat.x[1]; 
  dualcurlbhat_quad[2] = gkdgv[3].dualcurlbhat.x[2]; 
  bioverJB_quad[0] = gkdgv[3].bioverJB.x[0]; 
  bioverJB_quad[1] = gkdgv[3].bioverJB.x[1]; 
  bioverJB_quad[2] = gkdgv[3].bioverJB.x[2]; 

  alpha0_quad = -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[6]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((-(0.4330127018922193*hamil0[8])-0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (-(0.25*apargradH0_1[7])-0.25*apargradH0_1[6]-0.25*apargradH0_1[5]+0.25*apargradH0_1[4]-0.25*apargradH0_1[3]+0.25*apargradH0_1[2]+0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(-(0.25*gradH0xgradA_2[5])-0.25*gradH0xgradA_2[4]-0.25*gradH0xgradA_2[3]+0.25*gradH0xgradA_2[2]+0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(0.5*apardot[3]+0.5*apardot[2]+0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.25*apargradH1_1[3]+0.25*apargradH1_1[2]+0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(0.25*gradH1xgradA_2[2]+0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (-(0.5590169943749476*JfL[23])-0.5590169943749475*JfL[22]-0.5590169943749475*JfL[21]+0.5590169943749475*JfL[20]-0.5590169943749476*JfL[19]+0.5590169943749476*JfL[18]+0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]-0.4330127018922193*JfL[15]-0.4330127018922193*JfL[14]-0.4330127018922193*JfL[13]-0.25*JfL[12]+0.4330127018922193*JfL[11]-0.4330127018922193*JfL[10]-0.25*JfL[9]-0.25*JfL[8]+0.4330127018922193*JfL[7]+0.4330127018922193*JfL[6]+0.25*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[3]+0.25*JfL[2]+0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (-(0.5590169943749476*JfR[23])-0.5590169943749475*JfR[22]-0.5590169943749475*JfR[21]+0.5590169943749475*JfR[20]-0.5590169943749476*JfR[19]+0.5590169943749476*JfR[18]+0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]+0.4330127018922193*JfR[15]+0.4330127018922193*JfR[14]+0.4330127018922193*JfR[13]-0.25*JfR[12]-0.4330127018922193*JfR[11]+0.4330127018922193*JfR[10]-0.25*JfR[9]-0.25*JfR[8]-0.4330127018922193*JfR[7]-0.4330127018922193*JfR[6]+0.25*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[3]+0.25*JfR[2]+0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (-(0.5590169943749476*Jf0L[23])-0.5590169943749475*Jf0L[22]-0.5590169943749475*Jf0L[21]+0.5590169943749475*Jf0L[20]-0.5590169943749476*Jf0L[19]+0.5590169943749476*Jf0L[18]+0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]-0.4330127018922193*Jf0L[15]-0.4330127018922193*Jf0L[14]-0.4330127018922193*Jf0L[13]-0.25*Jf0L[12]+0.4330127018922193*Jf0L[11]-0.4330127018922193*Jf0L[10]-0.25*Jf0L[9]-0.25*Jf0L[8]+0.4330127018922193*Jf0L[7]+0.4330127018922193*Jf0L[6]+0.25*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]+0.25*Jf0L[2]+0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (-(0.5590169943749476*Jf0R[23])-0.5590169943749475*Jf0R[22]-0.5590169943749475*Jf0R[21]+0.5590169943749475*Jf0R[20]-0.5590169943749476*Jf0R[19]+0.5590169943749476*Jf0R[18]+0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]+0.4330127018922193*Jf0R[15]+0.4330127018922193*Jf0R[14]+0.4330127018922193*Jf0R[13]-0.25*Jf0R[12]-0.4330127018922193*Jf0R[11]+0.4330127018922193*Jf0R[10]-0.25*Jf0R[9]-0.25*Jf0R[8]-0.4330127018922193*Jf0R[7]-0.4330127018922193*Jf0R[6]+0.25*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]+0.25*Jf0R[2]+0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[6] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  alpha0_quad = -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha0_quad += -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[6]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha0_quad += -((0.4330127018922193*hamil0[8]+0.4330127018922193*hamil0[7]+0.4330127018922193*hamil0[5]+0.4330127018922193*hamil0[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad = -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[1])*rdx2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[0]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -((0.4330127018922193*hamil1[3]+0.4330127018922193*hamil1[2])*rdz2)/m_/bmag_quad * 1/q_*dualcurlbhat_quad[2]*((0.8164965809277261*(0.4330127018922193*hamil0[3]-1.6770509831248424*hamil0[9]))/vmap[1]); 
  alpha1_quad += -1.0/m_/bmag_quad * (0.25*apargradH0_1[7]+0.25*apargradH0_1[6]+0.25*apargradH0_1[5]+0.25*apargradH0_1[4]+0.25*apargradH0_1[3]+0.25*apargradH0_1[2]+0.25*apargradH0_1[1]+0.25*apargradH0_1[0])*dualcurlbhat_quad[0]; 
  alpha1_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha1_quad += -bioverJB_quad[2]/m_ *(0.25*gradH0xgradA_2[5]+0.25*gradH0xgradA_2[4]+0.25*gradH0xgradA_2[3]+0.25*gradH0xgradA_2[2]+0.25*gradH0xgradA_2[1]+0.25*gradH0xgradA_2[0]); 
  alpha1_quad += -q_/m_*(0.5*apardot[3]+0.5*apardot[2]+0.5*apardot[1]+0.5*apardot[0]); 
  alpha2_quad = 0.0; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.25*apargradH1_1[3]+0.25*apargradH1_1[2]+0.25*apargradH1_1[1]+0.25*apargradH1_1[0])*dualcurlbhat_quad[0]; 
  alpha2_quad += -1.0/m_/bmag_quad * (0.0)*dualcurlbhat_quad[2]; 
  alpha2_quad += -bioverJB_quad[2]/m_ *(0.25*gradH1xgradA_2[2]+0.25*gradH1xgradA_2[1]+0.25*gradH1xgradA_2[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*(alpha1_quad + alpha2_quad) ;
  alphaf0_quad = alpha1_quad + nonlin_fac*alpha2_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (0.5590169943749476*JfL[23]+0.5590169943749475*JfL[22]+0.5590169943749475*JfL[21]+0.5590169943749475*JfL[20]+0.5590169943749476*JfL[19]+0.5590169943749476*JfL[18]+0.5590169943749476*JfL[17]+0.5590169943749475*JfL[16]+0.4330127018922193*JfL[15]+0.4330127018922193*JfL[14]+0.4330127018922193*JfL[13]+0.25*JfL[12]+0.4330127018922193*JfL[11]+0.4330127018922193*JfL[10]+0.25*JfL[9]+0.25*JfL[8]+0.4330127018922193*JfL[7]+0.4330127018922193*JfL[6]+0.25*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[3]+0.25*JfL[2]+0.25*JfL[1]+0.25*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (0.5590169943749476*JfR[23]+0.5590169943749475*JfR[22]+0.5590169943749475*JfR[21]+0.5590169943749475*JfR[20]+0.5590169943749476*JfR[19]+0.5590169943749476*JfR[18]+0.5590169943749476*JfR[17]+0.5590169943749475*JfR[16]-0.4330127018922193*JfR[15]-0.4330127018922193*JfR[14]-0.4330127018922193*JfR[13]+0.25*JfR[12]-0.4330127018922193*JfR[11]-0.4330127018922193*JfR[10]+0.25*JfR[9]+0.25*JfR[8]-0.4330127018922193*JfR[7]-0.4330127018922193*JfR[6]+0.25*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[3]+0.25*JfR[2]+0.25*JfR[1]+0.25*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (0.5590169943749476*Jf0L[23]+0.5590169943749475*Jf0L[22]+0.5590169943749475*Jf0L[21]+0.5590169943749475*Jf0L[20]+0.5590169943749476*Jf0L[19]+0.5590169943749476*Jf0L[18]+0.5590169943749476*Jf0L[17]+0.5590169943749475*Jf0L[16]+0.4330127018922193*Jf0L[15]+0.4330127018922193*Jf0L[14]+0.4330127018922193*Jf0L[13]+0.25*Jf0L[12]+0.4330127018922193*Jf0L[11]+0.4330127018922193*Jf0L[10]+0.25*Jf0L[9]+0.25*Jf0L[8]+0.4330127018922193*Jf0L[7]+0.4330127018922193*Jf0L[6]+0.25*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[3]+0.25*Jf0L[2]+0.25*Jf0L[1]+0.25*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (0.5590169943749476*Jf0R[23]+0.5590169943749475*Jf0R[22]+0.5590169943749475*Jf0R[21]+0.5590169943749475*Jf0R[20]+0.5590169943749476*Jf0R[19]+0.5590169943749476*Jf0R[18]+0.5590169943749476*Jf0R[17]+0.5590169943749475*Jf0R[16]-0.4330127018922193*Jf0R[15]-0.4330127018922193*Jf0R[14]-0.4330127018922193*Jf0R[13]+0.25*Jf0R[12]-0.4330127018922193*Jf0R[11]-0.4330127018922193*Jf0R[10]+0.25*Jf0R[9]+0.25*Jf0R[8]-0.4330127018922193*Jf0R[7]-0.4330127018922193*Jf0R[6]+0.25*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[3]+0.25*Jf0R[2]+0.25*Jf0R[1]+0.25*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[7] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;


  double vmap_prime_min = fmin(fabs(vmap_prime_l[0]),fabs(vmap_prime_r[0]));

  return cfl/vmap_prime_min*2.5*rdvpar2; 

} 
