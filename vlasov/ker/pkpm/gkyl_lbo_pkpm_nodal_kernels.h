#pragma once 

// Generated (gkylcas/pkpm/pkpm/pkpm-lbo-nodal.mac): the Lenard Bernstein operator of the PKPM 
// distributions at one configuration-space node, in the parallel velocity alone (p=2), on a 
// velocity grid mapped cell by cell (the stored distributions carry the Jacobian of the map). 
#include <gkyl_util.h> 

EXTERN_C_BEG 

// Weights of the stored modes [3 of the cell below, 3 of the cell above] in the value (rv) and in 
// the slope in w (rs), at the face the two cells share, of the polynomial recovered from the 
// distributions of the two cells (the stored modes over the Jacobian of their cell). dw_lo and 
// dw_up are the physical widths of the cells, jlo_inv and jup_inv one over their Jacobians. 
GKYL_CU_DH static inline void 
lbo_pkpm_nodal_recovery_1v_p2(double dw_lo, double dw_up, double jlo_inv, double jup_inv, double *rv, double *rs) 
{ 
  const double rsum = 1.0/(dw_lo + dw_up); 
  const double tf = dw_lo*rsum, uf = dw_up*rsum; 
  const double tf2 = tf*tf, uf2 = uf*uf; 
  const double tf3 = tf2*tf, uf3 = uf2*uf; 
  const double slo = jlo_inv/dw_lo, sup = jup_inv/dw_up; 
  rv[0] = jlo_inv*(0.7071067811865475*uf3*(uf2+5.0*tf*uf+10.0*tf2)); 
  rv[1] = jlo_inv*(1.224744871391589*uf3*(uf2+5.0*tf*uf+7.0*tf2)); 
  rv[2] = jlo_inv*(0.31622776601683794*uf3*(5.0*uf2+16.0*tf*uf+14.0*tf2)); 
  rv[3] = jup_inv*(0.7071067811865475*tf3*(10.0*uf2+5.0*tf*uf+tf2)); 
  rv[4] = jup_inv*(-(1.224744871391589*tf3*(7.0*uf2+5.0*tf*uf+tf2))); 
  rv[5] = jup_inv*(0.31622776601683794*tf3*(14.0*uf2+16.0*tf*uf+5.0*tf2)); 
  rs[0] = slo*(-(84.85281374238573*tf3*uf2)); 
  rs[1] = slo*(2.449489742783178*uf2*(uf+3.0*tf)*(uf2+2.0*tf*uf-14.0*tf2)); 
  rs[2] = slo*(1.8973665961010278*uf2*(5.0*uf3+7.0*tf*uf2-16.0*tf2*uf-28.0*tf3)); 
  rs[3] = sup*(84.85281374238573*tf2*uf3); 
  rs[4] = sup*(-(2.449489742783178*tf2*(3.0*uf+tf)*(14.0*uf2-2.0*tf*uf-1.0*tf2))); 
  rs[5] = sup*(1.8973665961010278*tf2*(28.0*uf3+16.0*tf*uf2-7.0*tf2*uf-5.0*tf3)); 
} 

GKYL_CU_DH void lbo_pkpm_nodal_vol_1v_p2(const double *w, const double *dxv, const double *vmap, double nu, double nu_u, double nu_vtsq, int stride, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void lbo_pkpm_nodal_surfvpar_1v_p2(const double *w, const double *dxv, const double *vmap_l, const double *vmap_c, const double *vmap_r, const double *jacob_vel_l, const double *jacob_vel_c, const double *jacob_vel_r, double nu, double nu_u, double nu_vtsq, int stride, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH void lbo_pkpm_nodal_boundary_surfvpar_1v_p2(const double *w, const double *dxv, const double *vmap_edge, const double *vmap_skin, const double *jacob_vel_edge, const double *jacob_vel_skin, double nu, double nu_u, double nu_vtsq, int stride, int edge, const double *fedge, const double *fskin, double* GKYL_RESTRICT out); 

EXTERN_C_END 
