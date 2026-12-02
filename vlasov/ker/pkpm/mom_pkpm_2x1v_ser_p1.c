#include <gkyl_mom_pkpm_kernels.h> 
GKYL_CU_DH void mom_pkpm_constraint_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[2]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[12]; 
  const double *M0x = &f[24]; 
  const double *M0y = &f[36]; 
  const double *M0z = &f[48]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[4]*mass*volFact; 
  out[4] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[3]*dvpar*wvpar+0.10540925533894596*F_0[7]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[5] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[5]*dvpar*wvpar+0.105409255338946*F_0[9]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[6] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[6]*dvpar*wvpar+0.105409255338946*F_0[10]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[7] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[4]*dvpar_sq); 
  out[8] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[9] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[10] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[11] += 1.4142135623730951*G_1[4]*mass*volFact; 
  out[12] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[3]*dvpar); 
  out[13] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[5]*dvpar); 
  out[14] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[6]*dvpar); 
  out[15] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[16] += 1.4142135623730951*M0x[0]*mass*volFact; 
  out[17] += 1.4142135623730951*M0x[1]*mass*volFact; 
  out[18] += 1.4142135623730951*M0x[2]*mass*volFact; 
  out[19] += 1.4142135623730951*M0x[4]*mass*volFact; 
  out[20] += 1.4142135623730951*M0y[0]*mass*volFact; 
  out[21] += 1.4142135623730951*M0y[1]*mass*volFact; 
  out[22] += 1.4142135623730951*M0y[2]*mass*volFact; 
  out[23] += 1.4142135623730951*M0y[4]*mass*volFact; 
  out[24] += 1.4142135623730951*M0z[0]*mass*volFact; 
  out[25] += 1.4142135623730951*M0z[1]*mass*volFact; 
  out[26] += 1.4142135623730951*M0z[2]*mass*volFact; 
  out[27] += 1.4142135623730951*M0z[4]*mass*volFact; 
} 
GKYL_CU_DH void mom_pkpm_update_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[2]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 
  const double wvpar_cu = wvpar*wvpar*wvpar, dvpar_cu = dvpar*dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[12]; 
  const double *M0x = &f[24]; 
  const double *M0y = &f[36]; 
  const double *M0z = &f[48]; 
  const double *Nx = &f[60]; 
  const double *Ny = &f[72]; 
  const double *Nz = &f[84]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[4]*mass*volFact; 
  out[4] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[3]*dvpar*wvpar+0.10540925533894596*F_0[7]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[5] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[5]*dvpar*wvpar+0.105409255338946*F_0[9]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[6] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[6]*dvpar*wvpar+0.105409255338946*F_0[10]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[7] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[4]*dvpar_sq); 
  out[8] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[9] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[10] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[11] += 1.4142135623730951*G_1[4]*mass*volFact; 
  out[12] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[3]*dvpar); 
  out[13] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[5]*dvpar); 
  out[14] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[6]*dvpar); 
  out[15] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[16] += 1.4142135623730951*M0x[0]*mass*volFact; 
  out[17] += 1.4142135623730951*M0x[1]*mass*volFact; 
  out[18] += 1.4142135623730951*M0x[2]*mass*volFact; 
  out[19] += 1.4142135623730951*M0x[4]*mass*volFact; 
  out[20] += 1.4142135623730951*M0y[0]*mass*volFact; 
  out[21] += 1.4142135623730951*M0y[1]*mass*volFact; 
  out[22] += 1.4142135623730951*M0y[2]*mass*volFact; 
  out[23] += 1.4142135623730951*M0y[4]*mass*volFact; 
  out[24] += 1.4142135623730951*M0z[0]*mass*volFact; 
  out[25] += 1.4142135623730951*M0z[1]*mass*volFact; 
  out[26] += 1.4142135623730951*M0z[2]*mass*volFact; 
  out[27] += 1.4142135623730951*M0z[4]*mass*volFact; 
  out[28] += mass*volFact*(1.224744871391589*F_0[3]*dvpar*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_cu+0.3162277660168379*F_0[7]*dvpar_sq*wvpar+0.3535533905932737*F_0[0]*dvpar_sq*wvpar+0.06123724356957942*F_0[3]*dvpar_cu); 
  out[29] += mass*volFact*(1.224744871391589*F_0[5]*dvpar*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_cu+0.31622776601683794*F_0[9]*dvpar_sq*wvpar+0.3535533905932737*F_0[1]*dvpar_sq*wvpar+0.06123724356957942*F_0[5]*dvpar_cu); 
  out[30] += mass*volFact*(1.224744871391589*F_0[6]*dvpar*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_cu+0.31622776601683794*F_0[10]*dvpar_sq*wvpar+0.3535533905932737*F_0[2]*dvpar_sq*wvpar+0.06123724356957942*F_0[6]*dvpar_cu); 
  out[31] += mass*volFact*(1.224744871391589*F_0[8]*dvpar*wvpar_sq+1.4142135623730951*F_0[4]*wvpar_cu+0.3162277660168379*F_0[11]*dvpar_sq*wvpar+0.3535533905932737*F_0[4]*dvpar_sq*wvpar+0.06123724356957942*F_0[8]*dvpar_cu); 
  out[32] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar+0.408248290463863*G_1[3]*dvpar); 
  out[33] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar+0.408248290463863*G_1[5]*dvpar); 
  out[34] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar+0.408248290463863*G_1[6]*dvpar); 
  out[35] += mass*volFact*(1.4142135623730951*G_1[4]*wvpar+0.408248290463863*G_1[8]*dvpar); 
  out[36] += mass*volFact*(1.4142135623730951*M0x[0]*wvpar+0.408248290463863*M0x[3]*dvpar); 
  out[37] += mass*volFact*(1.4142135623730951*M0x[1]*wvpar+0.408248290463863*M0x[5]*dvpar); 
  out[38] += mass*volFact*(1.4142135623730951*M0x[2]*wvpar+0.408248290463863*M0x[6]*dvpar); 
  out[39] += mass*volFact*(1.4142135623730951*M0x[4]*wvpar+0.408248290463863*M0x[8]*dvpar); 
  out[40] += mass*volFact*(1.4142135623730951*M0y[0]*wvpar+0.408248290463863*M0y[3]*dvpar); 
  out[41] += mass*volFact*(1.4142135623730951*M0y[1]*wvpar+0.408248290463863*M0y[5]*dvpar); 
  out[42] += mass*volFact*(1.4142135623730951*M0y[2]*wvpar+0.408248290463863*M0y[6]*dvpar); 
  out[43] += mass*volFact*(1.4142135623730951*M0y[4]*wvpar+0.408248290463863*M0y[8]*dvpar); 
  out[44] += mass*volFact*(1.4142135623730951*M0z[0]*wvpar+0.408248290463863*M0z[3]*dvpar); 
  out[45] += mass*volFact*(1.4142135623730951*M0z[1]*wvpar+0.408248290463863*M0z[5]*dvpar); 
  out[46] += mass*volFact*(1.4142135623730951*M0z[2]*wvpar+0.408248290463863*M0z[6]*dvpar); 
  out[47] += mass*volFact*(1.4142135623730951*M0z[4]*wvpar+0.408248290463863*M0z[8]*dvpar); 
  out[48] += mass*volFact*(0.7071067811865475*M0x[0]*wvpar_sq+0.408248290463863*M0x[3]*dvpar*wvpar+0.052704627669472974*M0x[7]*dvpar_sq+0.05892556509887893*M0x[0]*dvpar_sq+1.4142135623730951*Nx[0]); 
  out[49] += mass*volFact*(0.7071067811865475*M0x[1]*wvpar_sq+0.408248290463863*M0x[5]*dvpar*wvpar+0.052704627669472995*M0x[9]*dvpar_sq+0.05892556509887893*M0x[1]*dvpar_sq+1.4142135623730951*Nx[1]); 
  out[50] += mass*volFact*(0.7071067811865475*M0x[2]*wvpar_sq+0.408248290463863*M0x[6]*dvpar*wvpar+0.052704627669472995*M0x[10]*dvpar_sq+0.05892556509887893*M0x[2]*dvpar_sq+1.4142135623730951*Nx[2]); 
  out[51] += mass*volFact*(0.7071067811865475*M0x[4]*wvpar_sq+0.408248290463863*M0x[8]*dvpar*wvpar+0.052704627669472974*M0x[11]*dvpar_sq+0.05892556509887893*M0x[4]*dvpar_sq+1.4142135623730951*Nx[4]); 
  out[52] += mass*volFact*(0.7071067811865475*M0y[0]*wvpar_sq+0.408248290463863*M0y[3]*dvpar*wvpar+0.052704627669472974*M0y[7]*dvpar_sq+0.05892556509887893*M0y[0]*dvpar_sq+1.4142135623730951*Ny[0]); 
  out[53] += mass*volFact*(0.7071067811865475*M0y[1]*wvpar_sq+0.408248290463863*M0y[5]*dvpar*wvpar+0.052704627669472995*M0y[9]*dvpar_sq+0.05892556509887893*M0y[1]*dvpar_sq+1.4142135623730951*Ny[1]); 
  out[54] += mass*volFact*(0.7071067811865475*M0y[2]*wvpar_sq+0.408248290463863*M0y[6]*dvpar*wvpar+0.052704627669472995*M0y[10]*dvpar_sq+0.05892556509887893*M0y[2]*dvpar_sq+1.4142135623730951*Ny[2]); 
  out[55] += mass*volFact*(0.7071067811865475*M0y[4]*wvpar_sq+0.408248290463863*M0y[8]*dvpar*wvpar+0.052704627669472974*M0y[11]*dvpar_sq+0.05892556509887893*M0y[4]*dvpar_sq+1.4142135623730951*Ny[4]); 
  out[56] += mass*volFact*(0.7071067811865475*M0z[0]*wvpar_sq+0.408248290463863*M0z[3]*dvpar*wvpar+0.052704627669472974*M0z[7]*dvpar_sq+0.05892556509887893*M0z[0]*dvpar_sq+1.4142135623730951*Nz[0]); 
  out[57] += mass*volFact*(0.7071067811865475*M0z[1]*wvpar_sq+0.408248290463863*M0z[5]*dvpar*wvpar+0.052704627669472995*M0z[9]*dvpar_sq+0.05892556509887893*M0z[1]*dvpar_sq+1.4142135623730951*Nz[1]); 
  out[58] += mass*volFact*(0.7071067811865475*M0z[2]*wvpar_sq+0.408248290463863*M0z[6]*dvpar*wvpar+0.052704627669472995*M0z[10]*dvpar_sq+0.05892556509887893*M0z[2]*dvpar_sq+1.4142135623730951*Nz[2]); 
  out[59] += mass*volFact*(0.7071067811865475*M0z[4]*wvpar_sq+0.408248290463863*M0z[8]*dvpar*wvpar+0.052704627669472974*M0z[11]*dvpar_sq+0.05892556509887893*M0z[4]*dvpar_sq+1.4142135623730951*Nz[4]); 
} 
GKYL_CU_DH void mom_pkpm_diag_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[2]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 
  const double wvpar_cu = wvpar*wvpar*wvpar, dvpar_cu = dvpar*dvpar*dvpar; 
  const double wvpar_qu = wvpar*wvpar*wvpar*wvpar, dvpar_qu = dvpar*dvpar*dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[12]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[4]*mass*volFact; 
  out[4] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[3]*dvpar); 
  out[5] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[5]*dvpar); 
  out[6] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[6]*dvpar); 
  out[7] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[8] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[3]*dvpar*wvpar+0.10540925533894596*F_0[7]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[9] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[5]*dvpar*wvpar+0.105409255338946*F_0[9]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[10] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[6]*dvpar*wvpar+0.105409255338946*F_0[10]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[11] += mass*volFact*(1.4142135623730951*F_0[4]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[4]*dvpar_sq); 
  out[12] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[13] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[14] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[15] += 1.4142135623730951*G_1[4]*mass*volFact; 
  out[16] += mass*volFact*(1.224744871391589*F_0[3]*dvpar*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_cu+0.3162277660168379*F_0[7]*dvpar_sq*wvpar+0.3535533905932737*F_0[0]*dvpar_sq*wvpar+0.06123724356957942*F_0[3]*dvpar_cu); 
  out[17] += mass*volFact*(1.224744871391589*F_0[5]*dvpar*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_cu+0.31622776601683794*F_0[9]*dvpar_sq*wvpar+0.3535533905932737*F_0[1]*dvpar_sq*wvpar+0.06123724356957942*F_0[5]*dvpar_cu); 
  out[18] += mass*volFact*(1.224744871391589*F_0[6]*dvpar*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_cu+0.31622776601683794*F_0[10]*dvpar_sq*wvpar+0.3535533905932737*F_0[2]*dvpar_sq*wvpar+0.06123724356957942*F_0[6]*dvpar_cu); 
  out[19] += mass*volFact*(1.224744871391589*F_0[8]*dvpar*wvpar_sq+1.4142135623730951*F_0[4]*wvpar_cu+0.3162277660168379*F_0[11]*dvpar_sq*wvpar+0.3535533905932737*F_0[4]*dvpar_sq*wvpar+0.06123724356957942*F_0[8]*dvpar_cu); 
  out[20] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar+0.408248290463863*G_1[3]*dvpar); 
  out[21] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar+0.408248290463863*G_1[5]*dvpar); 
  out[22] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar+0.408248290463863*G_1[6]*dvpar); 
  out[23] += mass*volFact*(1.4142135623730951*G_1[4]*wvpar+0.408248290463863*G_1[8]*dvpar); 
  out[24] += mass*volFact*(0.6324555320336759*F_0[7]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[0]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_qu+1.6329931618554527*F_0[3]*dvpar*wvpar_cu+0.2449489742783178*F_0[3]*dvpar_cu*wvpar+0.022587697572631273*F_0[7]*dvpar_qu+0.01767766952966368*F_0[0]*dvpar_qu); 
  out[25] += mass*volFact*(0.632455532033676*F_0[9]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[1]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_qu+1.6329931618554527*F_0[5]*dvpar*wvpar_cu+0.2449489742783178*F_0[5]*dvpar_cu*wvpar+0.02258769757263128*F_0[9]*dvpar_qu+0.01767766952966368*F_0[1]*dvpar_qu); 
  out[26] += mass*volFact*(0.632455532033676*F_0[10]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[2]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_qu+1.6329931618554527*F_0[6]*dvpar*wvpar_cu+0.2449489742783178*F_0[6]*dvpar_cu*wvpar+0.02258769757263128*F_0[10]*dvpar_qu+0.01767766952966368*F_0[2]*dvpar_qu); 
  out[27] += mass*volFact*(0.6324555320336759*F_0[11]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[4]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[4]*wvpar_qu+1.6329931618554527*F_0[8]*dvpar*wvpar_cu+0.2449489742783178*F_0[8]*dvpar_cu*wvpar+0.022587697572631273*F_0[11]*dvpar_qu+0.01767766952966368*F_0[4]*dvpar_qu); 
  out[28] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar_sq+0.8164965809277261*G_1[3]*dvpar*wvpar+0.10540925533894596*G_1[7]*dvpar_sq+0.11785113019775789*G_1[0]*dvpar_sq); 
  out[29] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar_sq+0.8164965809277261*G_1[5]*dvpar*wvpar+0.105409255338946*G_1[9]*dvpar_sq+0.11785113019775789*G_1[1]*dvpar_sq); 
  out[30] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar_sq+0.8164965809277261*G_1[6]*dvpar*wvpar+0.105409255338946*G_1[10]*dvpar_sq+0.11785113019775789*G_1[2]*dvpar_sq); 
  out[31] += mass*volFact*(1.4142135623730951*G_1[4]*wvpar_sq+0.8164965809277261*G_1[8]*dvpar*wvpar+0.10540925533894596*G_1[11]*dvpar_sq+0.11785113019775789*G_1[4]*dvpar_sq); 
} 
