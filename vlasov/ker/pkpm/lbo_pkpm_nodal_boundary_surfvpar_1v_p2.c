#include <gkyl_lbo_pkpm_nodal_kernels.h> 
GKYL_CU_DH void lbo_pkpm_nodal_boundary_surfvpar_1v_p2(const double *w, const double *dxv, const double *vmap_edge, const double *vmap_skin, const double *jacob_vel_edge, const double *jacob_vel_skin, double nu, double nu_u, double nu_vtsq, int stride, int edge, const double *fedge, const double *fskin, double* GKYL_RESTRICT out) 
{ 
  // w[1]:    Computational velocity cell centre. 
  // dxv[1]:  Computational velocity cell width. 
  // vmap_edge/vmap_skin, jacob_vel_edge/jacob_vel_skin: Velocity map and its Jacobian (constant in a cell) in the interior neighbour and in the cell. 
  // nu:      Collision frequency at the node. 
  // nu_u:    Collision frequency times the drag velocity at the node. 
  // nu_vtsq: Collision frequency times the thermal speed squared at the node. 
  // stride:  Offset between the blocks [F_0, G_1, M0_perp (3), N_perp (3)] of a cell (stored with the velocity Jacobian). 
  // edge:    -1 for the cell at the lower end of the velocity grid, 1 for the cell at the upper end. 
  // fedge/fskin: Velocity expansions of the blocks at the node in the interior neighbour and in the cell (w, dxv are the cell's). 
  // out:     Incremented output in the cell. 
  const double dw_e = 2.449489742783178*vmap_edge[1], dw_s = 2.449489742783178*vmap_skin[1]; 
  const double je_inv = 1.0/jacob_vel_edge[0], js_inv = 1.0/jacob_vel_skin[0]; 
  // rdx is the Jacobian of the cell times 2 over its physical width. 
  const double rdx = 2.0/dxv[0], rdv = 2.0/dw_s; 
  const double d1 = nu_vtsq*rdx, d2 = d1*rdv, d2_s = nu_vtsq*rdv*rdv; 
  double rv[6], rs[6]; 
  if (edge == -1) { 
  const double af = nu*(0.7071067811865475*vmap_skin[0] + 1.224744871391589*vmap_skin[1]) - nu_u; 
  const double *fu = af < 0.0 ? fskin : fedge; 
  const double su = af < 0.0 ? 1.224744871391589 : -1.224744871391589; 
  const double au = rdx*af*(af < 0.0 ? js_inv : je_inv); 
  lbo_pkpm_nodal_recovery_1v_p2(dw_s, dw_e, js_inv, je_inv, rv, rs); 
  for (int b = 0; b < 8; ++b) { 
    const double *he = &fedge[b*stride]; 
    const double *hs = &fskin[b*stride]; 
    const double *hu = &fu[b*stride]; 
    double *o = &out[b*stride]; 
    const double r0 = d2*(rv[0]*hs[0] + rv[1]*hs[1] + rv[2]*hs[2] + rv[3]*he[0] + rv[4]*he[1] + rv[5]*he[2]); 
    const double r1 = au*(0.7071067811865475*hu[0] + su*hu[1] + 1.5811388300841895*hu[2]) 
      + d1*(rs[0]*hs[0] + rs[1]*hs[1] + rs[2]*hs[2] + rs[3]*he[0] + rs[4]*he[1] + rs[5]*he[2]); 
    const double hw = d2_s*(0.7071067811865475*hs[0] - 1.224744871391589*hs[1] + 1.5811388300841895*hs[2]); 
    o[0] += 0.7071067811865475*r1; 
    o[1] += 1.224744871391589*r1 - 1.224744871391589*r0 + 1.224744871391589*hw; 
    o[2] += 1.5811388300841895*r1 - 4.743416490252569*r0 - 4.743416490252569*hw; 
  } 
  } else { 
  const double af = nu*(0.7071067811865475*vmap_skin[0] - 1.224744871391589*vmap_skin[1]) - nu_u; 
  const double *fu = af < 0.0 ? fedge : fskin; 
  const double su = af < 0.0 ? 1.224744871391589 : -1.224744871391589; 
  const double au = rdx*af*(af < 0.0 ? je_inv : js_inv); 
  lbo_pkpm_nodal_recovery_1v_p2(dw_e, dw_s, je_inv, js_inv, rv, rs); 
  for (int b = 0; b < 8; ++b) { 
    const double *he = &fedge[b*stride]; 
    const double *hs = &fskin[b*stride]; 
    const double *hu = &fu[b*stride]; 
    double *o = &out[b*stride]; 
    const double r0 = d2*(rv[0]*he[0] + rv[1]*he[1] + rv[2]*he[2] + rv[3]*hs[0] + rv[4]*hs[1] + rv[5]*hs[2]); 
    const double r1 = au*(0.7071067811865475*hu[0] + su*hu[1] + 1.5811388300841895*hu[2]) 
      + d1*(rs[0]*he[0] + rs[1]*he[1] + rs[2]*he[2] + rs[3]*hs[0] + rs[4]*hs[1] + rs[5]*hs[2]); 
    const double hw = d2_s*(0.7071067811865475*hs[0] + 1.224744871391589*hs[1] + 1.5811388300841895*hs[2]); 
    o[0] += -0.7071067811865475*r1; 
    o[1] += 1.224744871391589*r1 + 1.224744871391589*r0 - 1.224744871391589*hw; 
    o[2] += -1.5811388300841895*r1 - 4.743416490252569*r0 - 4.743416490252569*hw; 
  } 
  } 
} 
