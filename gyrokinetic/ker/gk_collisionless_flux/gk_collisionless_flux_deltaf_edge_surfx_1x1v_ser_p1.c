#include <gkyl_gk_collisionless_flux_kernels.h> 
GKYL_CU_DH double gk_collisionless_flux_deltaf_edge_surfx_1x1v_ser_p1(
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
  double rdvpar2 = 2.0/dxv[1];

  double hamil0[3] = {0.}; 
  hamil0[0] = 0.5*vmapSq[0]*m_; 
  hamil0[1] = 0.5*vmapSq[1]*m_; 
  hamil0[2] = 0.5*vmapSq[2]*m_; 

  double hamil1[1] = {0.}; 
  hamil1[0] = (1.7320508075688772*phi[1]+phi[0])*q_; 

  double apar_surf[3] = {0.}; 
  apar_surf[0] = 1.7320508075688772*apar[1]+apar[0]; 

  double *flux_surf_nodal = &flux_surf[0]; 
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
  dHdvpar_quad[0] = (0.8164965809277261*(1.224744871391589*hamil0[1]-3.6742346141747664*hamil0[2]))/vmap[1]; 
  dHdvpar_quad[1] = (1.0*hamil0[1])/vmap[1]; 
  dHdvpar_quad[2] = (0.8164965809277261*(3.6742346141747664*hamil0[2]+1.224744871391589*hamil0[1]))/vmap[1]; 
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
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.7745966692414834*JfL[5]+0.4472135954999579*JfL[4]-1.1618950038622249*JfL[3]-0.6708203932499369*JfL[2]+0.8660254037844386*JfL[1]+0.5*JfL[0]; 
  JfR_quad = -(0.7745966692414834*JfR[5])+0.4472135954999579*JfR[4]+1.1618950038622249*JfR[3]-0.6708203932499369*JfR[2]-0.8660254037844386*JfR[1]+0.5*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.7745966692414834*Jf0L[5]+0.4472135954999579*Jf0L[4]-1.1618950038622249*Jf0L[3]-0.6708203932499369*Jf0L[2]+0.8660254037844386*Jf0L[1]+0.5*Jf0L[0]; 
  Jf0R_quad = -(0.7745966692414834*Jf0R[5])+0.4472135954999579*Jf0R[4]+1.1618950038622249*Jf0R[3]-0.6708203932499369*Jf0R[2]-0.8660254037844386*Jf0R[1]+0.5*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[0] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[1]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = -(0.9682458365518543*JfL[5])-0.5590169943749475*JfL[4]+0.8660254037844386*JfL[1]+0.5*JfL[0]; 
  JfR_quad = 0.9682458365518543*JfR[5]-0.5590169943749475*JfR[4]-0.8660254037844386*JfR[1]+0.5*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = -(0.9682458365518543*Jf0L[5])-0.5590169943749475*Jf0L[4]+0.8660254037844386*Jf0L[1]+0.5*Jf0L[0]; 
  Jf0R_quad = 0.9682458365518543*Jf0R[5]-0.5590169943749475*Jf0R[4]-0.8660254037844386*Jf0R[1]+0.5*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[1] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 

  alpha0_quad = (dHdvpar_quad[2]*B3_quad/(m_*bmag_quad)); 
  alpha0_quad = alpha0_quad * area_elem_quad/Jc_quad; 
  alpha1_quad = 0.0; 
  alpha1_quad = alpha1_quad * area_elem_quad/Jc_quad; 
  alpha_quad = alpha0_quad + nonlin_fac*alpha1_quad; 
  upw0_quad = nonlin_fac*(fabs(alpha_quad) - fabs(alpha0_quad)) + (1.0 - nonlin_fac)*((alpha0_quad > 0.0) - (alpha0_quad < 0.0))*alpha1_quad; 

  cfl = fmax(fabs(alpha_quad), fabs(cfl)); 
  JfL_quad = 0.7745966692414834*JfL[5]+0.4472135954999579*JfL[4]+1.1618950038622249*JfL[3]+0.6708203932499369*JfL[2]+0.8660254037844386*JfL[1]+0.5*JfL[0]; 
  JfR_quad = -(0.7745966692414834*JfR[5])+0.4472135954999579*JfR[4]-1.1618950038622249*JfR[3]+0.6708203932499369*JfR[2]-0.8660254037844386*JfR[1]+0.5*JfR[0]; 
  Jfavg_quad = (JfL_quad + JfR_quad)/2.0; 
  Jfjump_quad = (JfR_quad - JfL_quad)/2.0; 
  Jf0L_quad = 0.7745966692414834*Jf0L[5]+0.4472135954999579*Jf0L[4]+1.1618950038622249*Jf0L[3]+0.6708203932499369*Jf0L[2]+0.8660254037844386*Jf0L[1]+0.5*Jf0L[0]; 
  Jf0R_quad = -(0.7745966692414834*Jf0R[5])+0.4472135954999579*Jf0R[4]-1.1618950038622249*Jf0R[3]+0.6708203932499369*Jf0R[2]-0.8660254037844386*Jf0R[1]+0.5*Jf0R[0]; 
  Jf0avg_quad = (Jf0L_quad + Jf0R_quad)/2.0; 
  Jf0jump_quad = (Jf0R_quad - Jf0L_quad)/2.0; 
  flux_surf_nodal[2] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad + alpha1_quad*Jf0avg_quad - upw0_quad*Jf0jump_quad; 


  return cfl*1.5*rdx2; 

} 
