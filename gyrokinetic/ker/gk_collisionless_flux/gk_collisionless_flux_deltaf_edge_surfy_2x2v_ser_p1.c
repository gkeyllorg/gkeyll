#include <gkyl_gk_collisionless_flux_kernels.h> 
GKYL_CU_DH double gk_collisionless_flux_deltaf_edge_surfy_2x2v_ser_p1(
    const double *w, const double *dxv,
    const double *vmap, const double *vmapSq, const double q_, const double m_,
    const struct gkyl_dg_surf_geom *dgs, const struct gkyl_gk_dg_surf_geom *gkdgs, 
    const double *bmag, const double *jacobgeo_rat_surfL, const double *jacobgeo_rat_surfR, 
    const double *phi, const double *apar, const double *apardot,
    const double nonlin_fac, const double *Jf0L, const double *Jf0R,
    const double *JfL, const double *JfR, double* GKYL_RESTRICT flux_surf) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // vmap: velocity space mapping.
  // vmapSq: velocity space mapping squared.
  // q_,m_: species charge and mass.
  // dgs: surface DG geometry.
  // gkdgs: gyrokinetic surface DG geometry.
  // bmag: bmag represented on the surface.
  // jacobgeo_rat_surfL: Ratio of surface conf-space Jacobians in left cell.
  // jacobgeo_rat_surfR: Ratio of surface conf-space Jacobians in right cell.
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

  double hamil0[6] = {0.}; 
  hamil0[0] = vmapSq[0]*m_+(1.7320508075688772*bmag[2]+bmag[0])*vmap[2]; 
  hamil0[1] = vmap[2]*(1.7320508075688772*bmag[3]+bmag[1]); 
  hamil0[2] = vmapSq[1]*m_; 
  hamil0[3] = (1.7320508075688772*bmag[2]+bmag[0])*vmap[3]; 
  hamil0[4] = (1.7320508075688772*bmag[3]+bmag[1])*vmap[3]; 
  hamil0[5] = vmapSq[2]*m_; 

  double hamil1[2] = {0.}; 
  hamil1[0] = (2.4494897427831783*phi[2]+1.4142135623730951*phi[0])*q_; 
  hamil1[1] = (2.4494897427831783*phi[3]+1.4142135623730951*phi[1])*q_; 

  double apar_surf[12] = {0.}; 
  apar_surf[0] = 2.4494897427831783*apar[2]+1.4142135623730951*apar[0]; 
  apar_surf[1] = 2.4494897427831783*apar[3]+1.4142135623730951*apar[1]; 

  double *flux_surf_nodal = &flux_surf[12]; 
  double cfl = 0.0; 
  double bmag_quad = 0.0; 
  double Jc_quad = 0.0; 
  double B3_quad = 0.0; 
  double normcurlbhat_quad = 0.0; 
  double area_elem_quad = 0.0; 
  double bhat_quad[3] = {0.0}; 
  double alpha_quad = 0.0; 
  double JfL_quad = 0.0; 
  double JfR_quad = 0.0; 
  double Jfavg_quad = 0.0; 
  double Jfjump_quad = 0.0; 
  double alpha0_quad = 0.0; 
  double alpha1_quad = 0.0; 
  double upw0_quad = 0.0; 
  double Jf0L_quad = 0.0; 
  double Jf0R_quad = 0.0; 
  double Jf0avg_quad = 0.0; 
  double Jf0jump_quad = 0.0; 
  double dHdvpar_quad[3] = {0.0}; 
  dHdvpar_quad[0] = (0.8164965809277261*(0.6123724356957944*hamil0[2]-1.837117307087383*hamil0[5]))/vmap[1]; 
  dHdvpar_quad[1] = (0.49999999999999994*hamil0[2])/vmap[1]; 
  dHdvpar_quad[2] = (0.8164965809277261*(1.837117307087383*hamil0[5]+0.6123724356957944*hamil0[2]))/vmap[1]; 
  double mvparsq_quad[3] = {0.0}; 
  mvparsq_quad[0] = dHdvpar_quad[0]*dHdvpar_quad[0]/m_; 
  mvparsq_quad[1] = dHdvpar_quad[1]*dHdvpar_quad[1]/m_; 
  mvparsq_quad[2] = dHdvpar_quad[2]*dHdvpar_quad[2]/m_; 

  bmag_quad = gkdgs[0].bmag; 
  Jc_quad = gkdgs[0].Jc; 
  B3_quad = gkdgs[0].B3; 
  normcurlbhat_quad = gkdgs[0].normcurlbhat; 
  bhat_quad[0] = gkdgs[0].bhat.x[0]; 
  bhat_quad[1] = gkdgs[0].bhat.x[1]; 
  bhat_quad[2] = gkdgs[0].bhat.x[2]; 
  area_elem_quad = dgs[0].area_elem; 


  alpha0_quad = (dHdvpar_quad[0]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[0]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[0]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[0]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.3872983346207417*JfL[23]-0.38729833462074165*JfL[22]+0.22360679774997896*JfL[21]-0.38729833462074165*JfL[20]-0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]-0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]-0.5809475019311124*JfL[15]+0.5809475019311124*JfL[14]-0.33541019662496846*JfL[13]+0.4330127018922193*JfL[12]+0.5809475019311124*JfL[11]+0.33541019662496846*JfL[10]-0.4330127018922193*JfL[9]+0.25*JfL[8]-0.5809475019311124*JfL[7]+0.33541019662496846*JfL[6]-0.4330127018922193*JfL[5]-0.25*JfL[4]-0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = -(0.3872983346207417*JfR[23])+0.38729833462074165*JfR[22]+0.22360679774997896*JfR[21]+0.38729833462074165*JfR[20]-0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]-0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]+0.5809475019311124*JfR[15]-0.5809475019311124*JfR[14]-0.33541019662496846*JfR[13]-0.4330127018922193*JfR[12]-0.5809475019311124*JfR[11]+0.33541019662496846*JfR[10]+0.4330127018922193*JfR[9]+0.25*JfR[8]+0.5809475019311124*JfR[7]+0.33541019662496846*JfR[6]+0.4330127018922193*JfR[5]-0.25*JfR[4]-0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.3872983346207417*Jf0L[23]-0.38729833462074165*Jf0L[22]+0.22360679774997896*Jf0L[21]-0.38729833462074165*Jf0L[20]-0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]-0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]-0.5809475019311124*Jf0L[15]+0.5809475019311124*Jf0L[14]-0.33541019662496846*Jf0L[13]+0.4330127018922193*Jf0L[12]+0.5809475019311124*Jf0L[11]+0.33541019662496846*Jf0L[10]-0.4330127018922193*Jf0L[9]+0.25*Jf0L[8]-0.5809475019311124*Jf0L[7]+0.33541019662496846*Jf0L[6]-0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]-0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = -(0.3872983346207417*Jf0R[23])+0.38729833462074165*Jf0R[22]+0.22360679774997896*Jf0R[21]+0.38729833462074165*Jf0R[20]-0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]-0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]+0.5809475019311124*Jf0R[15]-0.5809475019311124*Jf0R[14]-0.33541019662496846*Jf0R[13]-0.4330127018922193*Jf0R[12]-0.5809475019311124*Jf0R[11]+0.33541019662496846*Jf0R[10]+0.4330127018922193*Jf0R[9]+0.25*Jf0R[8]+0.5809475019311124*Jf0R[7]+0.33541019662496846*Jf0R[6]+0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]-0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[0] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[1]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[1]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[1]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[1]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.4841229182759271*JfL[23])+0.4841229182759271*JfL[22]-0.2795084971874737*JfL[21]+0.4841229182759271*JfL[20]+0.2795084971874738*JfL[19]-0.4841229182759271*JfL[18]+0.2795084971874738*JfL[17]-0.2795084971874737*JfL[16]+0.4330127018922193*JfL[12]-0.4330127018922193*JfL[9]+0.25*JfL[8]-0.4330127018922193*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = 0.4841229182759271*JfR[23]-0.4841229182759271*JfR[22]-0.2795084971874737*JfR[21]-0.4841229182759271*JfR[20]+0.2795084971874738*JfR[19]+0.4841229182759271*JfR[18]+0.2795084971874738*JfR[17]-0.2795084971874737*JfR[16]-0.4330127018922193*JfR[12]+0.4330127018922193*JfR[9]+0.25*JfR[8]+0.4330127018922193*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.4841229182759271*Jf0L[23])+0.4841229182759271*Jf0L[22]-0.2795084971874737*Jf0L[21]+0.4841229182759271*Jf0L[20]+0.2795084971874738*Jf0L[19]-0.4841229182759271*Jf0L[18]+0.2795084971874738*Jf0L[17]-0.2795084971874737*Jf0L[16]+0.4330127018922193*Jf0L[12]-0.4330127018922193*Jf0L[9]+0.25*Jf0L[8]-0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = 0.4841229182759271*Jf0R[23]-0.4841229182759271*Jf0R[22]-0.2795084971874737*Jf0R[21]-0.4841229182759271*Jf0R[20]+0.2795084971874738*Jf0R[19]+0.4841229182759271*Jf0R[18]+0.2795084971874738*Jf0R[17]-0.2795084971874737*Jf0R[16]-0.4330127018922193*Jf0R[12]+0.4330127018922193*Jf0R[9]+0.25*Jf0R[8]+0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[1] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[2]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[2]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[2]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[2]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.3872983346207417*JfL[23]-0.38729833462074165*JfL[22]+0.22360679774997896*JfL[21]-0.38729833462074165*JfL[20]-0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]-0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]+0.5809475019311124*JfL[15]-0.5809475019311124*JfL[14]+0.33541019662496846*JfL[13]+0.4330127018922193*JfL[12]-0.5809475019311124*JfL[11]-0.33541019662496846*JfL[10]-0.4330127018922193*JfL[9]+0.25*JfL[8]+0.5809475019311124*JfL[7]-0.33541019662496846*JfL[6]-0.4330127018922193*JfL[5]-0.25*JfL[4]+0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = -(0.3872983346207417*JfR[23])+0.38729833462074165*JfR[22]+0.22360679774997896*JfR[21]+0.38729833462074165*JfR[20]-0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]-0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]-0.5809475019311124*JfR[15]+0.5809475019311124*JfR[14]+0.33541019662496846*JfR[13]-0.4330127018922193*JfR[12]+0.5809475019311124*JfR[11]-0.33541019662496846*JfR[10]+0.4330127018922193*JfR[9]+0.25*JfR[8]-0.5809475019311124*JfR[7]-0.33541019662496846*JfR[6]+0.4330127018922193*JfR[5]-0.25*JfR[4]+0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.3872983346207417*Jf0L[23]-0.38729833462074165*Jf0L[22]+0.22360679774997896*Jf0L[21]-0.38729833462074165*Jf0L[20]-0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]-0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]+0.5809475019311124*Jf0L[15]-0.5809475019311124*Jf0L[14]+0.33541019662496846*Jf0L[13]+0.4330127018922193*Jf0L[12]-0.5809475019311124*Jf0L[11]-0.33541019662496846*Jf0L[10]-0.4330127018922193*Jf0L[9]+0.25*Jf0L[8]+0.5809475019311124*Jf0L[7]-0.33541019662496846*Jf0L[6]-0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]+0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = -(0.3872983346207417*Jf0R[23])+0.38729833462074165*Jf0R[22]+0.22360679774997896*Jf0R[21]+0.38729833462074165*Jf0R[20]-0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]-0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]-0.5809475019311124*Jf0R[15]+0.5809475019311124*Jf0R[14]+0.33541019662496846*Jf0R[13]-0.4330127018922193*Jf0R[12]+0.5809475019311124*Jf0R[11]-0.33541019662496846*Jf0R[10]+0.4330127018922193*Jf0R[9]+0.25*Jf0R[8]-0.5809475019311124*Jf0R[7]-0.33541019662496846*Jf0R[6]+0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]+0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[2] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[0]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[0]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[0]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[0]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.3872983346207417*JfL[23])+0.38729833462074165*JfL[22]-0.22360679774997896*JfL[21]-0.38729833462074165*JfL[20]+0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]-0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]+0.5809475019311124*JfL[15]-0.5809475019311124*JfL[14]+0.33541019662496846*JfL[13]-0.4330127018922193*JfL[12]+0.5809475019311124*JfL[11]-0.33541019662496846*JfL[10]+0.4330127018922193*JfL[9]-0.25*JfL[8]-0.5809475019311124*JfL[7]+0.33541019662496846*JfL[6]-0.4330127018922193*JfL[5]+0.25*JfL[4]-0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = 0.3872983346207417*JfR[23]-0.38729833462074165*JfR[22]-0.22360679774997896*JfR[21]+0.38729833462074165*JfR[20]+0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]-0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]-0.5809475019311124*JfR[15]+0.5809475019311124*JfR[14]+0.33541019662496846*JfR[13]+0.4330127018922193*JfR[12]-0.5809475019311124*JfR[11]-0.33541019662496846*JfR[10]-0.4330127018922193*JfR[9]-0.25*JfR[8]+0.5809475019311124*JfR[7]+0.33541019662496846*JfR[6]+0.4330127018922193*JfR[5]+0.25*JfR[4]-0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.3872983346207417*Jf0L[23])+0.38729833462074165*Jf0L[22]-0.22360679774997896*Jf0L[21]-0.38729833462074165*Jf0L[20]+0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]-0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]+0.5809475019311124*Jf0L[15]-0.5809475019311124*Jf0L[14]+0.33541019662496846*Jf0L[13]-0.4330127018922193*Jf0L[12]+0.5809475019311124*Jf0L[11]-0.33541019662496846*Jf0L[10]+0.4330127018922193*Jf0L[9]-0.25*Jf0L[8]-0.5809475019311124*Jf0L[7]+0.33541019662496846*Jf0L[6]-0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]-0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = 0.3872983346207417*Jf0R[23]-0.38729833462074165*Jf0R[22]-0.22360679774997896*Jf0R[21]+0.38729833462074165*Jf0R[20]+0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]-0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]-0.5809475019311124*Jf0R[15]+0.5809475019311124*Jf0R[14]+0.33541019662496846*Jf0R[13]+0.4330127018922193*Jf0R[12]-0.5809475019311124*Jf0R[11]-0.33541019662496846*Jf0R[10]-0.4330127018922193*Jf0R[9]-0.25*Jf0R[8]+0.5809475019311124*Jf0R[7]+0.33541019662496846*Jf0R[6]+0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]-0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[3] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[1]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[1]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[1]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[1]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.4841229182759271*JfL[23]-0.4841229182759271*JfL[22]+0.2795084971874737*JfL[21]+0.4841229182759271*JfL[20]-0.2795084971874738*JfL[19]-0.4841229182759271*JfL[18]+0.2795084971874738*JfL[17]-0.2795084971874737*JfL[16]-0.4330127018922193*JfL[12]+0.4330127018922193*JfL[9]-0.25*JfL[8]-0.4330127018922193*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = -(0.4841229182759271*JfR[23])+0.4841229182759271*JfR[22]+0.2795084971874737*JfR[21]-0.4841229182759271*JfR[20]-0.2795084971874738*JfR[19]+0.4841229182759271*JfR[18]+0.2795084971874738*JfR[17]-0.2795084971874737*JfR[16]+0.4330127018922193*JfR[12]-0.4330127018922193*JfR[9]-0.25*JfR[8]+0.4330127018922193*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.4841229182759271*Jf0L[23]-0.4841229182759271*Jf0L[22]+0.2795084971874737*Jf0L[21]+0.4841229182759271*Jf0L[20]-0.2795084971874738*Jf0L[19]-0.4841229182759271*Jf0L[18]+0.2795084971874738*Jf0L[17]-0.2795084971874737*Jf0L[16]-0.4330127018922193*Jf0L[12]+0.4330127018922193*Jf0L[9]-0.25*Jf0L[8]-0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = -(0.4841229182759271*Jf0R[23])+0.4841229182759271*Jf0R[22]+0.2795084971874737*Jf0R[21]-0.4841229182759271*Jf0R[20]-0.2795084971874738*Jf0R[19]+0.4841229182759271*Jf0R[18]+0.2795084971874738*Jf0R[17]-0.2795084971874737*Jf0R[16]+0.4330127018922193*Jf0R[12]-0.4330127018922193*Jf0R[9]-0.25*Jf0R[8]+0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[4] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[2]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[2]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[0]-0.3535533905932737*apar_surf[1]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[2]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[2]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.3872983346207417*JfL[23])+0.38729833462074165*JfL[22]-0.22360679774997896*JfL[21]-0.38729833462074165*JfL[20]+0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]-0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]-0.5809475019311124*JfL[15]+0.5809475019311124*JfL[14]-0.33541019662496846*JfL[13]-0.4330127018922193*JfL[12]-0.5809475019311124*JfL[11]+0.33541019662496846*JfL[10]+0.4330127018922193*JfL[9]-0.25*JfL[8]+0.5809475019311124*JfL[7]-0.33541019662496846*JfL[6]-0.4330127018922193*JfL[5]+0.25*JfL[4]+0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]-0.25*JfL[1]+0.25*JfL[0]; 
  JfR_quad = 0.3872983346207417*JfR[23]-0.38729833462074165*JfR[22]-0.22360679774997896*JfR[21]+0.38729833462074165*JfR[20]+0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]-0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]+0.5809475019311124*JfR[15]-0.5809475019311124*JfR[14]-0.33541019662496846*JfR[13]+0.4330127018922193*JfR[12]+0.5809475019311124*JfR[11]+0.33541019662496846*JfR[10]-0.4330127018922193*JfR[9]-0.25*JfR[8]-0.5809475019311124*JfR[7]-0.33541019662496846*JfR[6]+0.4330127018922193*JfR[5]+0.25*JfR[4]+0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]-0.25*JfR[1]+0.25*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.3872983346207417*Jf0L[23])+0.38729833462074165*Jf0L[22]-0.22360679774997896*Jf0L[21]-0.38729833462074165*Jf0L[20]+0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]-0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]-0.5809475019311124*Jf0L[15]+0.5809475019311124*Jf0L[14]-0.33541019662496846*Jf0L[13]-0.4330127018922193*Jf0L[12]-0.5809475019311124*Jf0L[11]+0.33541019662496846*Jf0L[10]+0.4330127018922193*Jf0L[9]-0.25*Jf0L[8]+0.5809475019311124*Jf0L[7]-0.33541019662496846*Jf0L[6]-0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]+0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]-0.25*Jf0L[1]+0.25*Jf0L[0]; 
  Jf0R_quad = 0.3872983346207417*Jf0R[23]-0.38729833462074165*Jf0R[22]-0.22360679774997896*Jf0R[21]+0.38729833462074165*Jf0R[20]+0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]-0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]+0.5809475019311124*Jf0R[15]-0.5809475019311124*Jf0R[14]-0.33541019662496846*Jf0R[13]+0.4330127018922193*Jf0R[12]+0.5809475019311124*Jf0R[11]+0.33541019662496846*Jf0R[10]-0.4330127018922193*Jf0R[9]-0.25*Jf0R[8]-0.5809475019311124*Jf0R[7]-0.33541019662496846*Jf0R[6]+0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]+0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]-0.25*Jf0R[1]+0.25*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[5] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  bmag_quad = gkdgs[1].bmag; 
  Jc_quad = gkdgs[1].Jc; 
  B3_quad = gkdgs[1].B3; 
  normcurlbhat_quad = gkdgs[1].normcurlbhat; 
  bhat_quad[0] = gkdgs[1].bhat.x[0]; 
  bhat_quad[1] = gkdgs[1].bhat.x[1]; 
  bhat_quad[2] = gkdgs[1].bhat.x[2]; 
  area_elem_quad = dgs[1].area_elem; 


  alpha0_quad = (dHdvpar_quad[0]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[0]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[0]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[0]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.3872983346207417*JfL[23])-0.38729833462074165*JfL[22]-0.22360679774997896*JfL[21]+0.38729833462074165*JfL[20]-0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]+0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]+0.5809475019311124*(JfL[15]+JfL[14])+0.33541019662496846*JfL[13]-0.4330127018922193*JfL[12]-0.5809475019311124*JfL[11]+0.33541019662496846*JfL[10]-0.4330127018922193*JfL[9]-0.25*JfL[8]-0.5809475019311124*JfL[7]-0.33541019662496846*JfL[6]+0.4330127018922193*JfL[5]-0.25*JfL[4]-0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = 0.3872983346207417*JfR[23]+0.38729833462074165*JfR[22]-0.22360679774997896*JfR[21]-0.38729833462074165*JfR[20]-0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]+0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]-0.5809475019311124*(JfR[15]+JfR[14])+0.33541019662496846*JfR[13]+0.4330127018922193*JfR[12]+0.5809475019311124*JfR[11]+0.33541019662496846*JfR[10]+0.4330127018922193*JfR[9]-0.25*JfR[8]+0.5809475019311124*JfR[7]-0.33541019662496846*JfR[6]-0.4330127018922193*JfR[5]-0.25*JfR[4]-0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.3872983346207417*Jf0L[23])-0.38729833462074165*Jf0L[22]-0.22360679774997896*Jf0L[21]+0.38729833462074165*Jf0L[20]-0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]+0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]+0.5809475019311124*(Jf0L[15]+Jf0L[14])+0.33541019662496846*Jf0L[13]-0.4330127018922193*Jf0L[12]-0.5809475019311124*Jf0L[11]+0.33541019662496846*Jf0L[10]-0.4330127018922193*Jf0L[9]-0.25*Jf0L[8]-0.5809475019311124*Jf0L[7]-0.33541019662496846*Jf0L[6]+0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]-0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = 0.3872983346207417*Jf0R[23]+0.38729833462074165*Jf0R[22]-0.22360679774997896*Jf0R[21]-0.38729833462074165*Jf0R[20]-0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]+0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]-0.5809475019311124*(Jf0R[15]+Jf0R[14])+0.33541019662496846*Jf0R[13]+0.4330127018922193*Jf0R[12]+0.5809475019311124*Jf0R[11]+0.33541019662496846*Jf0R[10]+0.4330127018922193*Jf0R[9]-0.25*Jf0R[8]+0.5809475019311124*Jf0R[7]-0.33541019662496846*Jf0R[6]-0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]-0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[6] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[1]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[1]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[1]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[1]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.4841229182759271*(JfL[23]+JfL[22])+0.2795084971874737*JfL[21]-0.4841229182759271*JfL[20]+0.2795084971874738*JfL[19]-0.4841229182759271*JfL[18]-0.2795084971874738*JfL[17]-0.2795084971874737*JfL[16]-0.4330127018922193*(JfL[12]+JfL[9])-0.25*JfL[8]+0.4330127018922193*JfL[5]-0.25*JfL[4]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = -(0.4841229182759271*(JfR[23]+JfR[22]))+0.2795084971874737*JfR[21]+0.4841229182759271*JfR[20]+0.2795084971874738*JfR[19]+0.4841229182759271*JfR[18]-0.2795084971874738*JfR[17]-0.2795084971874737*JfR[16]+0.4330127018922193*(JfR[12]+JfR[9])-0.25*JfR[8]-0.4330127018922193*JfR[5]-0.25*JfR[4]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.4841229182759271*(Jf0L[23]+Jf0L[22])+0.2795084971874737*Jf0L[21]-0.4841229182759271*Jf0L[20]+0.2795084971874738*Jf0L[19]-0.4841229182759271*Jf0L[18]-0.2795084971874738*Jf0L[17]-0.2795084971874737*Jf0L[16]-0.4330127018922193*(Jf0L[12]+Jf0L[9])-0.25*Jf0L[8]+0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = -(0.4841229182759271*(Jf0R[23]+Jf0R[22]))+0.2795084971874737*Jf0R[21]+0.4841229182759271*Jf0R[20]+0.2795084971874738*Jf0R[19]+0.4841229182759271*Jf0R[18]-0.2795084971874738*Jf0R[17]-0.2795084971874737*Jf0R[16]+0.4330127018922193*(Jf0R[12]+Jf0R[9])-0.25*Jf0R[8]-0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[7] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[2]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[2]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[1]-0.6123724356957944*hamil0[4])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[2]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[2]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.3872983346207417*JfL[23])-0.38729833462074165*JfL[22]-0.22360679774997896*JfL[21]+0.38729833462074165*JfL[20]-0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]+0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]-0.5809475019311124*(JfL[15]+JfL[14])-0.33541019662496846*JfL[13]-0.4330127018922193*JfL[12]+0.5809475019311124*JfL[11]-0.33541019662496846*JfL[10]-0.4330127018922193*JfL[9]-0.25*JfL[8]+0.5809475019311124*JfL[7]+0.33541019662496846*JfL[6]+0.4330127018922193*JfL[5]-0.25*JfL[4]+0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = 0.3872983346207417*JfR[23]+0.38729833462074165*JfR[22]-0.22360679774997896*JfR[21]-0.38729833462074165*JfR[20]-0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]+0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]+0.5809475019311124*(JfR[15]+JfR[14])-0.33541019662496846*JfR[13]+0.4330127018922193*JfR[12]-0.5809475019311124*JfR[11]-0.33541019662496846*JfR[10]+0.4330127018922193*JfR[9]-0.25*JfR[8]-0.5809475019311124*JfR[7]+0.33541019662496846*JfR[6]-0.4330127018922193*JfR[5]-0.25*JfR[4]+0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.3872983346207417*Jf0L[23])-0.38729833462074165*Jf0L[22]-0.22360679774997896*Jf0L[21]+0.38729833462074165*Jf0L[20]-0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]+0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]-0.5809475019311124*(Jf0L[15]+Jf0L[14])-0.33541019662496846*Jf0L[13]-0.4330127018922193*Jf0L[12]+0.5809475019311124*Jf0L[11]-0.33541019662496846*Jf0L[10]-0.4330127018922193*Jf0L[9]-0.25*Jf0L[8]+0.5809475019311124*Jf0L[7]+0.33541019662496846*Jf0L[6]+0.4330127018922193*Jf0L[5]-0.25*Jf0L[4]+0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = 0.3872983346207417*Jf0R[23]+0.38729833462074165*Jf0R[22]-0.22360679774997896*Jf0R[21]-0.38729833462074165*Jf0R[20]-0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]+0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]+0.5809475019311124*(Jf0R[15]+Jf0R[14])-0.33541019662496846*Jf0R[13]+0.4330127018922193*Jf0R[12]-0.5809475019311124*Jf0R[11]-0.33541019662496846*Jf0R[10]+0.4330127018922193*Jf0R[9]-0.25*Jf0R[8]-0.5809475019311124*Jf0R[7]+0.33541019662496846*Jf0R[6]-0.4330127018922193*Jf0R[5]-0.25*Jf0R[4]+0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[8] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[0]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[0]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[0]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[0]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.3872983346207417*JfL[23]+0.38729833462074165*JfL[22]+0.22360679774997896*JfL[21]+0.38729833462074165*JfL[20]+0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]+0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]-0.5809475019311124*(JfL[15]+JfL[14])-0.33541019662496846*JfL[13]+0.4330127018922193*JfL[12]-0.5809475019311124*JfL[11]-0.33541019662496846*JfL[10]+0.4330127018922193*JfL[9]+0.25*JfL[8]-0.5809475019311124*JfL[7]-0.33541019662496846*JfL[6]+0.4330127018922193*JfL[5]+0.25*JfL[4]-0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = -(0.3872983346207417*JfR[23])-0.38729833462074165*JfR[22]+0.22360679774997896*JfR[21]-0.38729833462074165*JfR[20]+0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]+0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]+0.5809475019311124*(JfR[15]+JfR[14])-0.33541019662496846*JfR[13]-0.4330127018922193*JfR[12]+0.5809475019311124*JfR[11]-0.33541019662496846*JfR[10]-0.4330127018922193*JfR[9]+0.25*JfR[8]+0.5809475019311124*JfR[7]-0.33541019662496846*JfR[6]-0.4330127018922193*JfR[5]+0.25*JfR[4]-0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.3872983346207417*Jf0L[23]+0.38729833462074165*Jf0L[22]+0.22360679774997896*Jf0L[21]+0.38729833462074165*Jf0L[20]+0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]+0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]-0.5809475019311124*(Jf0L[15]+Jf0L[14])-0.33541019662496846*Jf0L[13]+0.4330127018922193*Jf0L[12]-0.5809475019311124*Jf0L[11]-0.33541019662496846*Jf0L[10]+0.4330127018922193*Jf0L[9]+0.25*Jf0L[8]-0.5809475019311124*Jf0L[7]-0.33541019662496846*Jf0L[6]+0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]-0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = -(0.3872983346207417*Jf0R[23])-0.38729833462074165*Jf0R[22]+0.22360679774997896*Jf0R[21]-0.38729833462074165*Jf0R[20]+0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]+0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]+0.5809475019311124*(Jf0R[15]+Jf0R[14])-0.33541019662496846*Jf0R[13]-0.4330127018922193*Jf0R[12]+0.5809475019311124*Jf0R[11]-0.33541019662496846*Jf0R[10]-0.4330127018922193*Jf0R[9]+0.25*Jf0R[8]+0.5809475019311124*Jf0R[7]-0.33541019662496846*Jf0R[6]-0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]-0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[9] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[1]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[1]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[1]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[1]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.4841229182759271*(JfL[23]+JfL[22]))-0.2795084971874737*JfL[21]-0.4841229182759271*JfL[20]-0.2795084971874738*JfL[19]-0.4841229182759271*JfL[18]-0.2795084971874738*JfL[17]-0.2795084971874737*JfL[16]+0.4330127018922193*(JfL[12]+JfL[9])+0.25*JfL[8]+0.4330127018922193*JfL[5]+0.25*JfL[4]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = 0.4841229182759271*(JfR[23]+JfR[22])-0.2795084971874737*JfR[21]+0.4841229182759271*JfR[20]-0.2795084971874738*JfR[19]+0.4841229182759271*JfR[18]-0.2795084971874738*JfR[17]-0.2795084971874737*JfR[16]-0.4330127018922193*(JfR[12]+JfR[9])+0.25*JfR[8]-0.4330127018922193*JfR[5]+0.25*JfR[4]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.4841229182759271*(Jf0L[23]+Jf0L[22]))-0.2795084971874737*Jf0L[21]-0.4841229182759271*Jf0L[20]-0.2795084971874738*Jf0L[19]-0.4841229182759271*Jf0L[18]-0.2795084971874738*Jf0L[17]-0.2795084971874737*Jf0L[16]+0.4330127018922193*(Jf0L[12]+Jf0L[9])+0.25*Jf0L[8]+0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = 0.4841229182759271*(Jf0R[23]+Jf0R[22])-0.2795084971874737*Jf0R[21]+0.4841229182759271*Jf0R[20]-0.2795084971874738*Jf0R[19]+0.4841229182759271*Jf0R[18]-0.2795084971874738*Jf0R[17]-0.2795084971874737*Jf0R[16]-0.4330127018922193*(Jf0R[12]+Jf0R[9])+0.25*Jf0R[8]-0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[10] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[2]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad += mvparsq_quad[2]*normcurlbhat_quad/(bmag_quad*q_); 
  alpha0_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*((0.6123724356957944*hamil0[4]+0.6123724356957944*hamil0[1])*rdx2); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad -= 1/(q_*bmag_quad*area_elem_quad) * bhat_quad[1]*(0.6123724356957944*hamil1[1]*rdx2); 
  alpha1_quad += 1/m_ * (0.3535533905932737*apar_surf[1]+0.3535533905932737*apar_surf[0]) * normcurlbhat_quad/bmag_quad * dHdvpar_quad[2]; 
  alpha1_quad += 1/(m_*bmag_quad*area_elem_quad) * (0.6123724356957944*apar_surf[1]*rdx2) * bhat_quad[1] * dHdvpar_quad[2]; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.3872983346207417*JfL[23]+0.38729833462074165*JfL[22]+0.22360679774997896*JfL[21]+0.38729833462074165*JfL[20]+0.22360679774997894*JfL[19]+0.3872983346207417*JfL[18]+0.22360679774997902*JfL[17]+0.22360679774997896*JfL[16]+0.5809475019311124*(JfL[15]+JfL[14])+0.33541019662496846*JfL[13]+0.4330127018922193*JfL[12]+0.5809475019311124*JfL[11]+0.33541019662496846*JfL[10]+0.4330127018922193*JfL[9]+0.25*JfL[8]+0.5809475019311124*JfL[7]+0.33541019662496846*JfL[6]+0.4330127018922193*JfL[5]+0.25*JfL[4]+0.33541019662496846*JfL[3]+0.4330127018922193*JfL[2]+0.25*(JfL[1]+JfL[0]); 
  JfR_quad = -(0.3872983346207417*JfR[23])-0.38729833462074165*JfR[22]+0.22360679774997896*JfR[21]-0.38729833462074165*JfR[20]+0.22360679774997894*JfR[19]-0.3872983346207417*JfR[18]+0.22360679774997902*JfR[17]+0.22360679774997896*JfR[16]-0.5809475019311124*(JfR[15]+JfR[14])+0.33541019662496846*JfR[13]-0.4330127018922193*JfR[12]-0.5809475019311124*JfR[11]+0.33541019662496846*JfR[10]-0.4330127018922193*JfR[9]+0.25*JfR[8]-0.5809475019311124*JfR[7]+0.33541019662496846*JfR[6]-0.4330127018922193*JfR[5]+0.25*JfR[4]+0.33541019662496846*JfR[3]-0.4330127018922193*JfR[2]+0.25*(JfR[1]+JfR[0]); 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.3872983346207417*Jf0L[23]+0.38729833462074165*Jf0L[22]+0.22360679774997896*Jf0L[21]+0.38729833462074165*Jf0L[20]+0.22360679774997894*Jf0L[19]+0.3872983346207417*Jf0L[18]+0.22360679774997902*Jf0L[17]+0.22360679774997896*Jf0L[16]+0.5809475019311124*(Jf0L[15]+Jf0L[14])+0.33541019662496846*Jf0L[13]+0.4330127018922193*Jf0L[12]+0.5809475019311124*Jf0L[11]+0.33541019662496846*Jf0L[10]+0.4330127018922193*Jf0L[9]+0.25*Jf0L[8]+0.5809475019311124*Jf0L[7]+0.33541019662496846*Jf0L[6]+0.4330127018922193*Jf0L[5]+0.25*Jf0L[4]+0.33541019662496846*Jf0L[3]+0.4330127018922193*Jf0L[2]+0.25*(Jf0L[1]+Jf0L[0]); 
  Jf0R_quad = -(0.3872983346207417*Jf0R[23])-0.38729833462074165*Jf0R[22]+0.22360679774997896*Jf0R[21]-0.38729833462074165*Jf0R[20]+0.22360679774997894*Jf0R[19]-0.3872983346207417*Jf0R[18]+0.22360679774997902*Jf0R[17]+0.22360679774997896*Jf0R[16]-0.5809475019311124*(Jf0R[15]+Jf0R[14])+0.33541019662496846*Jf0R[13]-0.4330127018922193*Jf0R[12]-0.5809475019311124*Jf0R[11]+0.33541019662496846*Jf0R[10]-0.4330127018922193*Jf0R[9]+0.25*Jf0R[8]-0.5809475019311124*Jf0R[7]+0.33541019662496846*Jf0R[6]-0.4330127018922193*Jf0R[5]+0.25*Jf0R[4]+0.33541019662496846*Jf0R[3]-0.4330127018922193*Jf0R[2]+0.25*(Jf0R[1]+Jf0R[0]); 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[11] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 


  return cfl*1.5*rdz2; 

} 
