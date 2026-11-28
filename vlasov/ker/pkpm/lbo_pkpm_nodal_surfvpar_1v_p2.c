#include <gkyl_lbo_pkpm_nodal_kernels.h> 
GKYL_CU_DH void lbo_pkpm_nodal_surfvpar_1v_p2(const double *w, const double *dxv, const double *vmap_l, const double *vmap_c, const double *vmap_r, const double *jacob_vel_l, const double *jacob_vel_c, const double *jacob_vel_r, double nu, double nu_u, double nu_vtsq, int stride, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out) 
{ 
  // w[1]:    Computational velocity cell centre. 
  // dxv[1]:  Computational velocity cell width. 
  // vmap_l/vmap_c/vmap_r, jacob_vel_l/jacob_vel_c/jacob_vel_r: Velocity map and its Jacobian (constant in a cell) in the cell below, the cell and the cell above. 
  // nu:      Collision frequency at the node. 
  // nu_u:    Collision frequency times the drag velocity at the node. 
  // nu_vtsq: Collision frequency times the thermal speed squared at the node. 
  // stride:  Offset between the blocks [F_0, G_1, M0_perp (3), N_perp (3)] of a cell (stored with the velocity Jacobian). 
  // fl/fc/fr: Velocity expansions of the blocks at the node in the cell below, the cell and the cell above. 
  // out:     Incremented output in the cell. 
  const double dw_l = 2.449489742783178*vmap_l[1], dw_c = 2.449489742783178*vmap_c[1], dw_r = 2.449489742783178*vmap_r[1]; 
  const double jl_inv = 1.0/jacob_vel_l[0], jc_inv = 1.0/jacob_vel_c[0], jr_inv = 1.0/jacob_vel_r[0]; 
  // rdx is the Jacobian of the cell times 2 over its physical width. 
  const double rdx = 2.0/dxv[0], rdv = 2.0/dw_c; 
  const double d1 = nu_vtsq*rdx, d2 = d1*rdv; 
  // Drag speed at the lower and upper faces; the upwind cell is the one above a face where it is >= 0. 
  const double af_l = nu*(0.7071067811865475*vmap_c[0] - 1.224744871391589*vmap_c[1]) - nu_u; 
  const double af_r = nu*(0.7071067811865475*vmap_c[0] + 1.224744871391589*vmap_c[1]) - nu_u; 
  const double *fu_l = af_l < 0.0 ? fl : fc; 
  const double su_l = af_l < 0.0 ? 1.224744871391589 : -1.224744871391589; 
  const double au_l = rdx*af_l*(af_l < 0.0 ? jl_inv : jc_inv); 
  const double *fu_r = af_r < 0.0 ? fc : fr; 
  const double su_r = af_r < 0.0 ? 1.224744871391589 : -1.224744871391589; 
  const double au_r = rdx*af_r*(af_r < 0.0 ? jc_inv : jr_inv); 
  double rv_l[6], rs_l[6], rv_r[6], rs_r[6]; 
  lbo_pkpm_nodal_recovery_1v_p2(dw_l, dw_c, jl_inv, jc_inv, rv_l, rs_l); 
  lbo_pkpm_nodal_recovery_1v_p2(dw_c, dw_r, jc_inv, jr_inv, rv_r, rs_r); 
  for (int b = 0; b < 8; ++b) { 
    const double *hl = &fl[b*stride]; 
    const double *hc = &fc[b*stride]; 
    const double *hr = &fr[b*stride]; 
    const double *hu_l = &fu_l[b*stride]; 
    const double *hu_r = &fu_r[b*stride]; 
    double *o = &out[b*stride]; 
    const double r0_l = d2*(rv_l[0]*hl[0] + rv_l[1]*hl[1] + rv_l[2]*hl[2] + rv_l[3]*hc[0] + rv_l[4]*hc[1] + rv_l[5]*hc[2]); 
    const double r1_l = au_l*(0.7071067811865475*hu_l[0] + su_l*hu_l[1] + 1.5811388300841895*hu_l[2]) 
      + d1*(rs_l[0]*hl[0] + rs_l[1]*hl[1] + rs_l[2]*hl[2] + rs_l[3]*hc[0] + rs_l[4]*hc[1] + rs_l[5]*hc[2]); 
    const double r0_r = d2*(rv_r[0]*hc[0] + rv_r[1]*hc[1] + rv_r[2]*hc[2] + rv_r[3]*hr[0] + rv_r[4]*hr[1] + rv_r[5]*hr[2]); 
    const double r1_r = au_r*(0.7071067811865475*hu_r[0] + su_r*hu_r[1] + 1.5811388300841895*hu_r[2]) 
      + d1*(rs_r[0]*hc[0] + rs_r[1]*hc[1] + rs_r[2]*hc[2] + rs_r[3]*hr[0] + rs_r[4]*hr[1] + rs_r[5]*hr[2]); 
    o[0] += -0.7071067811865475*r1_l + 0.7071067811865475*r1_r; 
    o[1] += 1.224744871391589*r1_l + 1.224744871391589*r0_l + 1.224744871391589*r1_r - 1.224744871391589*r0_r; 
    o[2] += -1.5811388300841895*r1_l - 4.743416490252569*r0_l + 1.5811388300841895*r1_r - 4.743416490252569*r0_r; 
  } 
} 
