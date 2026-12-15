#include <gkyl_gk_collisionless_flux_kernels.h> 
GKYL_CU_DH double gk_collisionless_flux_deltaf_surfvpar_1x1v_ser_p1(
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
  double rdvpar2 = 2.0/dxv[1];

  double hamil0[3] = {0.}; 
  hamil0[0] = 0.7071067811865475*vmapSq[0]*m_; 
  hamil0[1] = 0.7071067811865475*vmapSq[1]*m_; 
  hamil0[2] = 0.7071067811865475*vmapSq[2]*m_; 

  double hamil1[2] = {0.}; 
  hamil1[0] = 1.4142135623730951*phi[0]*q_; 
  hamil1[1] = 1.4142135623730951*phi[1]*q_; 

  double *flux_surf_nodal = &flux_surf[3]; 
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

  alpha0_quad = -(0.0)/m_/bmag_quad * B3_quad; 
  alpha1_quad = -(0.8660254037844386*hamil1[1]*rdx2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -q_/m_*(0.7071067811865475*apardot[0]-0.7071067811865475*apardot[1]); 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad ;
  alphaf0_quad = alpha1_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (-(1.1180339887498951*JfL[5])+1.118033988749895*JfL[4]-0.8660254037844386*JfL[3]+0.8660254037844386*JfL[2]-0.5*JfL[1]+0.5*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (-(1.1180339887498951*JfR[5])+1.118033988749895*JfR[4]+0.8660254037844386*JfR[3]-0.8660254037844386*JfR[2]-0.5*JfR[1]+0.5*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (-(1.1180339887498951*Jf0L[5])+1.118033988749895*Jf0L[4]-0.8660254037844386*Jf0L[3]+0.8660254037844386*Jf0L[2]-0.5*Jf0L[1]+0.5*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (-(1.1180339887498951*Jf0R[5])+1.118033988749895*Jf0R[4]+0.8660254037844386*Jf0R[3]-0.8660254037844386*Jf0R[2]-0.5*Jf0R[1]+0.5*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[0] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;

  bmag_quad = gkdgv[1].bmag; 
  B3_quad = gkdgv[1].B3; 
  dualcurlbhat_quad[0] = gkdgv[1].dualcurlbhat.x[0]; 
  dualcurlbhat_quad[1] = gkdgv[1].dualcurlbhat.x[1]; 
  dualcurlbhat_quad[2] = gkdgv[1].dualcurlbhat.x[2]; 
  bioverJB_quad[0] = gkdgv[1].bioverJB.x[0]; 
  bioverJB_quad[1] = gkdgv[1].bioverJB.x[1]; 
  bioverJB_quad[2] = gkdgv[1].bioverJB.x[2]; 

  alpha0_quad = -(0.0)/m_/bmag_quad * B3_quad; 
  alpha1_quad = -(0.8660254037844386*hamil1[1]*rdx2)/m_/bmag_quad * B3_quad; 
  alpha1_quad += -q_/m_*(0.7071067811865475*apardot[1]+0.7071067811865475*apardot[0]); 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad ;
  alphaf0_quad = alpha1_quad ;
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad ;

  cfl = fmax(fabs(alpha_quad), fabs(cfl)) ;
  JfL_quad =  (1.1180339887498951*JfL[5]+1.118033988749895*JfL[4]+0.8660254037844386*JfL[3]+0.8660254037844386*JfL[2]+0.5*JfL[1]+0.5*JfL[0])/vmap_prime_l[0];
  JfR_quad =  (1.1180339887498951*JfR[5]+1.118033988749895*JfR[4]-0.8660254037844386*JfR[3]-0.8660254037844386*JfR[2]+0.5*JfR[1]+0.5*JfR[0])/vmap_prime_r[0];
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0 ;
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0 ;
  Jf0L_quad =  (1.1180339887498951*Jf0L[5]+1.118033988749895*Jf0L[4]+0.8660254037844386*Jf0L[3]+0.8660254037844386*Jf0L[2]+0.5*Jf0L[1]+0.5*Jf0L[0])/vmap_prime_l[0];
  Jf0R_quad =  (1.1180339887498951*Jf0R[5]+1.118033988749895*Jf0R[4]-0.8660254037844386*Jf0R[3]-0.8660254037844386*Jf0R[2]+0.5*Jf0R[1]+0.5*Jf0R[0])/vmap_prime_r[0];
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0 ;
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0 ;
  flux_surf_nodal[1] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alphaf0_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad ;


  double vmap_prime_min = fmin(fabs(vmap_prime_l[0]),fabs(vmap_prime_r[0]));

  return cfl/vmap_prime_min*2.5*rdvpar2; 

} 
